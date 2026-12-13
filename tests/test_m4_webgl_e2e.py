"""M4 — three-way pixel parity and the gold-path E2E.

The browser is the third engine. These tests start the real FastAPI server, open
the real studio in Chromium through Playwright, push a real hardware table into
the WebGL2 shader, and compare the canvas against :mod:`core.isp_numpy` and the
C golden oracle at 8-bit precision.

Thresholds (HANDOFF §4, M4):
  * WebGL2 vs Python: max single-channel error <= 1/255, >= 99.9 % of pixels
    identical, zero console errors / uncaught exceptions;
  * the full workflow (cube upload -> diagnose -> fit -> edit -> export ->
    re-import) runs in the browser and every artifact validates.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import cube_io, isp_numpy, isp_params as K, jft_codec, oracle, paths  # noqa: E402
from fitter import benchmarks, optimizer  # noqa: E402

playwright = pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

BROWSERS = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
LAUNCH_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--disable-gpu-sandbox", "--no-sandbox", "--no-proxy-server"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    env = dict(os.environ)
    proc = subprocess.Popen([sys.executable, "-m", "server", "--port", str(port)],
                            cwd=str(ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("server exited: " + proc.stdout.read().decode(errors="replace"))
        try:
            with opener.open(url + "/api/health", timeout=1) as res:
                if res.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        output = out.decode(errors="replace")
        print(output)
        raise RuntimeError(f"server did not start\n{output}")
    yield url
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="module")
def browser():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=LAUNCH_ARGS)
        yield browser
        browser.close()


@pytest.fixture(scope="module")
def page(server, browser):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    console_errors: list[str] = []
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda exc: console_errors.append(str(exc)))
    page.goto(server + "/?e2e=1", wait_until="load")
    page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
    page.evaluate("() => window.__sigma.ready")
    page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)
    page._sigma_errors = console_errors
    yield page
    context.close()


def _random_hw(seed: int, knee: bool = False) -> dict:
    """A quantised hardware table the fp L rules accept."""
    rng = np.random.default_rng(seed)
    from core import synth
    P = synth.random_legal_params(rng, knee=knee)
    hw = K.quantise(P, K.linear_base_tone())
    return hw


def _hw_json(hw: dict) -> dict:
    return dict(shift=int(hw["shift"]), m2=[int(v) for v in hw["m2"]],
                m1=[int(v) for v in hw["m1"]], ycmat=[int(v) for v in hw["ycmat"]],
                ceq=[[int(v) for v in plane] for plane in hw["ceq"]],
                ygam=[int(v) for v in hw["ygam"]],
                tone=[int(v) for v in np.asarray(hw["tone"]).reshape(-1)],
                knee=None if not hw.get("knee") else [int(v) for v in hw["knee"]])


def _b64_floats(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, np.float32).tobytes()).decode("ascii")


def _push(page, hw: dict, xs: np.ndarray, width: int, height: int) -> None:
    page.evaluate("""async ({b64, w, h, hw}) => {
        await window.__sigma.setImageFloatB64(b64, w, h);
        await window.__sigma.setHw(hw);
    }""", {"b64": _b64_floats(xs), "w": width, "h": height, "hw": _hw_json(hw)})


def _canvas_rgba(page, width: int, height: int, amount: float = 1.0) -> np.ndarray:
    result = page.evaluate("""async ({w, h, a}) => window.__sigma.renderOffscreen(w, h, 0, a)""",
                           {"w": width, "h": height, "a": amount})
    data = np.frombuffer(base64.b64decode(result["b64"]), np.uint8)
    # renderOffscreen already returns top-down rows
    return data.reshape(height, width, 4)


def _python_codes(hw: dict, xs: np.ndarray) -> np.ndarray:
    P, tone = K.params_from_payload(K.payload(hw))
    return np.clip(isp_numpy.code_rgb(xs.reshape(-1, 3), P, tone), 0.0, 1.0)


def test_webgl2_matches_python_and_oracle(page):
    """The hard M4 threshold: <= 1/255, >= 99.9 % identical, no console errors."""
    rng = np.random.default_rng(2026)
    width, height = 64, 48
    xs = rng.random((height * width, 3)).astype(np.float32)
    failing = []
    for seed, knee in ((1, False), (2, True), (3, False)):
        hw = _random_hw(seed, knee=knee)
        _push(page, hw, xs, width, height)
        canvas = _canvas_rgba(page, width, height)
        expected = _python_codes(hw, xs).reshape(height, width, 3)
        want = np.clip(np.floor(expected * 255 + 0.5), 0, 255).astype(int)
        got = canvas[:, :, :3].astype(int)
        diff = np.abs(got - want)
        identical = float(np.mean(np.all(diff <= 0, axis=-1)))
        worst = int(diff.max())
        # the C oracle, for the same hardware tables
        pay = K.payload(hw)
        oracle_lab = oracle.default().packed_lab(pay, xs)
        py_lab = isp_numpy.lab(xs, *K.params_from_payload(pay))
        lab_gap = float(np.abs(oracle_lab - py_lab).max())
        failing.append((seed, worst, identical, lab_gap, diff.mean()))
        assert worst <= 1, f"seed {seed}: max channel error {worst} > 1/255"
        assert identical >= 0.999, f"seed {seed}: only {identical:.4%} pixels identical"
        assert lab_gap < 5e-3
    assert page._sigma_errors == [], f"console errors: {page._sigma_errors[:3]}"


def test_amount_zero_is_the_original(page):
    hw = _random_hw(11)
    rng = np.random.default_rng(5)
    xs = rng.random((8 * 8, 3)).astype(np.float32)
    _push(page, hw, xs, 8, 8)
    for encoding, gamma in (("srgb-g22", 2.2), ("rec709-gamma24", 2.4)):
        page.evaluate("enc => window.__sigma.setIspOutput(enc)", encoding)
        canvas = _canvas_rgba(page, 8, 8, amount=0.0)
        original = np.clip(xs.reshape(8, 8, 3).astype(np.float64), 0, 1) ** (1 / gamma)
        want = np.clip(np.floor(original * 255 + 0.5), 0, 255).astype(int)
        assert np.abs(canvas[:, :, :3].astype(int) - want).max() <= 1, encoding
    page.evaluate("() => window.__sigma.setIspOutput('srgb-g22')")


def test_full_workflow_in_the_browser(page, server, tmp_path):
    """cube -> diagnose -> fit -> export -> importer accept -> re-import."""
    # a real .cube, written the way a grading app would
    cube = benchmarks.make("film")
    lines = [f'TITLE "film"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    cube_path = tmp_path / "film.cube"
    cube_path.write_text("\n".join(lines) + "\n")

    page.set_input_files("#cubeFile", str(cube_path))
    page.wait_for_function("() => !document.getElementById('fitBtn').disabled", timeout=20000)
    assert "film" in page.inner_text("#cubeMeta")
    assert page.input_value("#cubeColorMatrix") == "standard"

    page.click("#fitBtn")
    page.wait_for_function("() => document.getElementById('status').textContent.includes('拟合完成')",
                           timeout=180000)
    fit_meta = page.inner_text("#fitMeta")
    assert "ΔE00" in fit_meta and "standard" in fit_meta

    with page.expect_download(timeout=120000) as download:
        page.click("#exportBtn")
    jft_path = tmp_path / "exported.JFT"
    download.value.save_as(str(jft_path))
    data = jft_path.read_bytes()
    assert len(data) == 12856
    parsed = jft_codec.decode(data)
    assert parsed["chart"] is not None and jft_codec.fp_l_issues(parsed["hw"]) == []

    res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(jft_path), str(tmp_path / "t")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # re-import and check the画面 came back the same
    before = _canvas_rgba(page, 16, 12)
    page.set_input_files("#jftFile", str(jft_path))
    page.wait_for_function("() => document.getElementById('exportMeta').textContent.includes('已导入')",
                           timeout=20000)
    after = _canvas_rgba(page, 16, 12)
    assert np.abs(before.astype(int) - after.astype(int)).max() <= 1
    assert page._sigma_errors == []


def test_sd_export_zip(page, server, tmp_path):
    """Self-contained: a sourced look exports a scored JFT; a lost source does not."""
    cube = benchmarks.make("film")
    lines = [f'TITLE "film"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    cube_path = tmp_path / "sd_film.cube"
    cube_path.write_text("\n".join(lines) + "\n")
    page.set_input_files("#cubeFile", str(cube_path))
    page.wait_for_function("() => !document.getElementById('fitBtn').disabled", timeout=20000)
    # the default output is 2.2 (Studio package); select an equivalent 2.4
    # definition so this case exercises the camera auto-rebuild layout
    page.select_option("#cubeSourceOutput", "rec709-gamma24")
    page.select_option("#ispOutput", "rec709-gamma24")
    page.click("#fitBtn")
    page.wait_for_function("() => document.getElementById('status').textContent.includes('拟合完成')",
                           timeout=180000)

    with page.expect_download(timeout=120000) as download:
        page.click("#exportSdBtn")
    zip_path = tmp_path / "sd.zip"
    download.value.save_as(str(zip_path))
    import zipfile
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert any(n.startswith("fpSup/LUTDATA/") and n.endswith(".JFT") for n in names)
        assert any(n.startswith("fpSup/LUT/") for n in names)
        assert not any(n.startswith("studio/") for n in names)
        jft = zf.read([n for n in names if n.endswith(".JFT")][0])
        decoded = jft_codec.decode(jft)
        assert decoded["chart"] is not None
        assert decoded["stats"][0] > 0
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["scoring"] == "scored"
        assert manifest["package"] == "camera"

    # a 2.2 target must produce a Studio package, not an SD card pack
    page.select_option("#ispOutput", "srgb-g22")
    page.wait_for_function(
        "() => document.getElementById('exportPathPreview').textContent.includes('studio/')",
        timeout=15000)
    with page.expect_download(timeout=120000) as download_studio:
        page.click("#exportSdBtn")
    studio_zip = tmp_path / "studio.zip"
    download_studio.value.save_as(str(studio_zip))
    with zipfile.ZipFile(studio_zip) as zf:
        names = zf.namelist()
        assert any(n.startswith("studio/") and n.endswith(".cube") for n in names)
        assert not any(n.startswith("fpSup/") for n in names)
        studio_manifest = json.loads(zf.read("manifest.json"))
        assert studio_manifest["package"] == "studio"
        assert studio_manifest["camera_auto_rebuild"] is False

    # loading an independent JFT clears the source association; a scored export
    # is refused and the unscored path yields a hardware preset, never a zero JFT
    page.set_input_files("#jftFile", str(_write_exported_jft(page, tmp_path)))
    page.wait_for_function("() => document.getElementById('exportMeta').textContent.includes('已导入')",
                           timeout=30000)
    page.click("#exportSdBtn")
    page.wait_for_function(
        "() => document.getElementById('status').textContent.includes('未评估')", timeout=20000)
    with page.expect_download(timeout=120000) as download2:
        page.click("#exportUnscoredBtn")
    preset_zip = tmp_path / "hw.zip"
    download2.value.save_as(str(preset_zip))
    with zipfile.ZipFile(preset_zip) as zf2:
        names2 = zf2.namelist()
        assert not any(n.endswith(".JFT") for n in names2)
        assert any(n.endswith(".hw.json") for n in names2)


def _write_exported_jft(page, tmp_path):
    with page.expect_download(timeout=120000) as download:
        page.click("#exportBtn")
    path = tmp_path / "exported.JFT"
    download.value.save_as(str(path))
    return path


def test_js_and_python_ygam_encoder_agree(page):
    """The only maths the browser re-implements; it must match Python exactly."""
    rng = np.random.default_rng(7)
    cases = []
    for _ in range(6):
        points = np.sort(rng.integers(0, 4096, 17))
        points[-1] = max(points[-1], points[-2])
        cases.append(points.tolist())
    js = page.evaluate("""(cases) => cases.map((p) => {
        const w = (function ygamWords(points){
          const cdiv=(a,b)=>(a>=0)===(b>0)?Math.floor(Math.abs(a)/Math.abs(b)):-Math.floor(Math.abs(a)/Math.abs(b));
          const cl=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
          const p=points.map(v=>Math.round(v)); const y0=Math.min(p[0],0xfff);
          const sl=[cl(cdiv((p[1]-p[0])*0x80+0x80,256),0,0x3ff)];
          sl.push(cl(cdiv((p[2]-p[0])*0x80+0x100,512),0,0x3ff));
          for(let i=3;i<17;i++) sl.push(cl(cdiv((p[i]-p[i-2])*0x80+0x100,512),0,0x3ff));
          const knots=[]; let prev=y0;
          for(let i=0;i<15;i++){prev=cl(prev+sl[i]+sl[i+1],0,0xfff);knots.push(prev);}
          const last=cl(p[16]-(knots[14]+sl[15])+1,0,0x3ff);
          const w=[1|(y0<<16)]; const seq=knots.concat([0x1000]);
          for(let i=0;i<16;i+=2) w.push(seq[i]|(seq[i+1]<<16));
          for(let i=0;i<16;i+=2) w.push(sl[i]|(sl[i+1]<<16));
          w.push(last); return w;
        })(p);
        return w.map((v)=>v>>>0);
    })""", cases)
    for points, js_words in zip(cases, js):
        py_words = [int(v) & 0xFFFFFFFF for v in K.ygam_words(points)]
        assert [int(v) for v in js_words] == py_words


def test_ceq_degrees_match_python(page):
    """The CEQ words -> degrees conversion the wheel uses."""
    hw = _random_hw(21, knee=True)
    got = page.evaluate("""(words) => words.map((w, a) => {
        const org = Math.trunc(a * 2730.6667 + 0.5);
        const d = (((w - org + 32768) & 0xffff) - 32768);
        return d * 0.0054931640625;
    })""", [int(v) for v in hw["ceq"][2]])
    P, _ = K.params_from_payload(K.payload(hw))
    want = list(P[51:75])
    assert np.abs(np.array(got) - np.array(want)).max() < 1e-12


def test_calibration_preset_applies_before_the_chain(page):
    """The sensor matrix (uCal) must reach the shader identically to Python."""
    hw = _random_hw(31)
    rng = np.random.default_rng(9)
    xs = rng.random((8 * 6, 3)).astype(np.float32)
    matrix = [[1.12, -0.09, -0.03], [-0.06, 1.10, -0.04], [0.01, -0.13, 1.12]]
    _push(page, hw, xs, 8, 6)
    page.evaluate("(m) => window.__sigma.setCalib(m)", [v for row in matrix for v in row])
    canvas = _canvas_rgba(page, 8, 6)

    calibrated = (xs.astype(np.float64) @ np.asarray(matrix).T).astype(np.float32)
    expected = _python_codes(hw, calibrated).reshape(6, 8, 3)
    want = np.clip(np.floor(expected * 255 + 0.5), 0, 255).astype(int)
    diff = np.abs(canvas[:, :, :3].astype(int) - want)
    assert diff.max() <= 1
    assert float(np.mean(np.all(diff == 0, axis=-1))) >= 0.999

    page.evaluate("(m) => window.__sigma.setCalib(m)", [1, 0, 0, 0, 1, 0, 0, 0, 1])
    assert page.evaluate("() => window.__sigma.getCalib()") == [1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_pre_exposure_and_wb_gain_match_python(page):
    """uExposure and uWbGain multiply linear camera RGB before uCal and the ISP chain."""
    hw = _random_hw(41)
    rng = np.random.default_rng(17)
    xs = (rng.random((8 * 6, 3)) * 0.4).astype(np.float32)
    ev = 1.0
    wb_gain = [1.2, 0.95, 0.8]
    _push(page, hw, xs, 8, 6)
    page.evaluate("({ev, g}) => { window.__sigma.setExposure(ev); window.__sigma.setWbGain(g); }",
                  {"ev": ev, "g": wb_gain})
    canvas = _canvas_rgba(page, 8, 6)

    pre = xs * (np.asarray(wb_gain, np.float32) * np.float32(2.0 ** ev))
    expected = _python_codes(hw, pre).reshape(6, 8, 3)
    want = np.clip(np.floor(expected * 255 + 0.5), 0, 255).astype(int)
    diff = np.abs(canvas[:, :, :3].astype(int) - want)
    assert diff.max() <= 1
    assert float(np.mean(np.all(diff == 0, axis=-1))) >= 0.999

    page.click("#resetPreBtn")
    assert page.evaluate("() => document.getElementById('exposureEv').value") == "0"
    assert page.evaluate("() => document.getElementById('wbTemp').value") == "0"
    assert page.evaluate("() => document.getElementById('wbTint').value") == "0"


def test_cube_color_management_selectors_and_bmd_linking(page, tmp_path):
    """Uploading a tagged .cube populates the 4 selectors; BMD auto-links BMD Film; SD export matches."""
    cube = benchmarks.make("identity")
    lines = [
        'TITLE "bmd_test"',
        "# FPSUP_INPUT_COLOR_SPACE blackmagic-design",
        "# FPSUP_INPUT_GAMMA blackmagic-film",
        "# FPSUP_COLOR_MATRIX standard",
        "# FPSUP_INPUT_RANGE fp",
        f"LUT_3D_SIZE {cube.size3d}",
    ]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    cube_path = tmp_path / "bmd_test.cube"
    cube_path.write_text("\n".join(lines) + "\n")

    page.set_input_files("#cubeFile", str(cube_path))
    page.wait_for_function("() => document.getElementById('cubeColorSpace').value === 'blackmagic-design'",
                           timeout=15000)
    assert page.input_value("#cubeInputGamma") == "blackmagic-film"
    assert page.input_value("#cubeColorMatrix") == "standard"
    assert page.input_value("#cubeInputRange") == "fp"

    # Switching to Rec.709 automatically moves away from BMD Film; switching back to BMD auto-selects it
    page.select_option("#cubeColorSpace", "rec709")
    assert page.input_value("#cubeInputGamma") == "gamma24"
    page.select_option("#cubeColorSpace", "blackmagic-design")
    assert page.input_value("#cubeInputGamma") == "blackmagic-film"

    with page.expect_download(timeout=120000) as download:
        page.click("#exportSdBtn")
    zip_path = tmp_path / "bmd_sd.zip"
    download.value.save_as(str(zip_path))
    import zipfile
    with zipfile.ZipFile(zip_path) as zf:
        jft_names = [n for n in zf.namelist() if n.endswith("_fp.JFT")]
        assert len(jft_names) == 1
        decoded = jft_codec.decode(zf.read(jft_names[0]))
        exp_color, exp_gamma, exp_matrix, _ = jft_codec.map_camera_enums(
            "blackmagic-design", "blackmagic-film", "standard", "fp"
        )
        assert decoded["key"][1:] == (exp_color, exp_gamma, 100, exp_matrix)


def test_viewer_display_fallback_and_float_eyedropper(page):
    """M8.3: requested vs effective display mode, fallback everywhere, float pick."""
    page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)
    info = page.evaluate("() => window.__sigma.getDisplayModeInfo()")
    assert info["effective"] == "srgb22" and info["requested"] == "srgb22"
    assert info["activeButton"] == "srgb22"

    # requesting P3 either works end-to-end or falls back everywhere
    page.evaluate("() => window.__sigma.setDisplayMode('p3_22')")
    info = page.evaluate("() => window.__sigma.getDisplayModeInfo()")
    assert info["requested"] == "p3_22"
    assert info["effective"] in ("p3_22", "srgb22")
    assert info["activeButton"] == info["effective"]
    assert (info["canvasColorSpace"] == "display-p3") == (info["effective"] == "p3_22")

    # a throwing colour-space setter must fall back to sRGB, not leave a P3 label
    page.evaluate("""() => {
        const gl = document.getElementById('view').getContext('webgl2');
        Object.defineProperty(gl, 'drawingBufferColorSpace', {
            configurable: true,
            get() { return 'srgb'; },
            set() { throw new Error('synthetic rejection'); },
        });
    }""")
    page.evaluate("() => window.__sigma.setDisplayMode('p3_22')")
    info = page.evaluate("() => window.__sigma.getDisplayModeInfo()")
    assert info["effective"] == "srgb22"
    assert info["activeButton"] == "srgb22"
    assert info["canvasColorSpace"] == "srgb"
    page.evaluate("""() => {
        const gl = document.getElementById('view').getContext('webgl2');
        delete gl.drawingBufferColorSpace;
    }""")

    # eyedropper reads the pre-display float result when the float FBO is available
    box = page.locator("#view").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
    page.wait_for_function("() => !document.getElementById('pixelReadout').hidden", timeout=5000)
    lab = page.inner_text("#prLab")
    assert lab.startswith("Lab ")
    if info["floatPick"]:
        assert "8-bit 回退" not in lab
    assert page._sigma_errors == []


def test_stale_fit_cannot_overwrite_after_a_transform_change(page, tmp_path):
    """Acceptance D: a fit in flight must not write after source/output changes."""
    cube = benchmarks.make("film")
    lines = [f'TITLE "film"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    path = tmp_path / "stale.cube"
    path.write_text("\n".join(lines) + "\n")
    page.set_input_files("#cubeFile", str(path))
    page.wait_for_function("() => !document.getElementById('fitBtn').disabled", timeout=20000)
    page.select_option("#fitProfile", "balanced")
    before = page.evaluate("() => window.__sigma.hwSummary().m2.slice()")
    fp_before = page.evaluate("() => window.__sigma.getTransformFingerprint()")
    page.click("#fitBtn")
    page.evaluate("() => window.__sigma.setIspOutput('rec709-gamma24')")
    fp_after = page.evaluate("() => window.__sigma.getTransformFingerprint()")
    assert fp_before != fp_after
    page.wait_for_function("() => !document.getElementById('fitBtn').disabled", timeout=180000)
    after = page.evaluate("() => window.__sigma.hwSummary().m2.slice()")
    assert after == before, "a stale fit response overwrote the new state"
    assert page.evaluate("() => window.__sigma.getFitStats()") is None
    assert page.evaluate("() => window.__sigma.getIspOutput()") == "rec709-gamma24"


def test_output_switch_refreshes_direct_cube_and_invalidates_scores(page, tmp_path):
    """R5: switching encoding refreshes reference A and clears stale results."""
    cube = benchmarks.make("identity")
    text = ("# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA gamma24\n"
            "# FPSUP_OUTPUT_COLOR_SPACE rec709\n# FPSUP_OUTPUT_GAMMA gamma24\n"
            "# FPSUP_COLOR_MATRIX standard\n# FPSUP_INPUT_RANGE unit\n" + cube.to_text())
    path = tmp_path / "tagged.cube"
    path.write_text(text)
    page.set_input_files("#cubeFile", str(path))
    page.wait_for_function("() => !document.getElementById('cubeSourceOutput').disabled", timeout=20000)
    assert page.evaluate("() => window.__sigma.getIspOutput()") == "srgb-g22"
    assert page.evaluate("() => document.getElementById('cubeSourceOutput').value") == "rec709-gamma24"

    page.click("#cubeDirectCompareBtn")
    page.wait_for_function("() => window.__sigma.getCompareMode()?.isCubeDirect === true",
                           timeout=30000)
    fp_before = page.evaluate("() => window.__sigma.getTransformFingerprint()")

    with page.expect_request("**/api/cube/preview", timeout=30000) as request_info:
        page.evaluate("() => window.__sigma.setIspOutput('rec709-gamma24')")
    body = json.loads(request_info.value.post_data)
    assert body["isp_output"] == "rec709-gamma24"
    assert body["source_output"] == "rec709-gamma24"
    fp_after = page.evaluate("() => window.__sigma.getTransformFingerprint()")
    assert fp_before != fp_after
    assert page.evaluate("() => window.__sigma.getFitStats()") is None
    assert "编码已变更" in page.inner_text("#fitMeta")
    assert "编码已变更" in page.inner_text("#exportMeta")
    assert page.evaluate("() => window.__sigma.getCompareMode()?.isCubeDirect === true")
    page.evaluate("() => window.__sigma.setIspOutput('srgb-g22')")
