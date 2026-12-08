"""M6 — Local look library persistence (/api/looks) & 4-mode A/B compare E2E."""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import colorspace, cube_io, isp_numpy, isp_params as K, jft_codec, look_library, native_controls as NC, paths, synth  # noqa: E402

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from server.app import _hw_to_json, app  # noqa: E402

client = TestClient(app)


def _sample_hw_json(seed: int = 10, knee: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    P = synth.random_legal_params(rng, knee=knee)
    hw = K.quantise(P, K.linear_base_tone())
    return _hw_to_json(hw)


# ------------------------------------------------------------------ REST API & persistence
def test_looks_api_crud_lifecycle(monkeypatch, tmp_path):
    looks_dir = tmp_path / "looks"
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(looks_dir))

    # Empty initially (without creating stray files)
    res = client.get("/api/looks")
    assert res.status_code == 200
    assert res.json() == {"looks": [], "count": 0}
    assert not looks_dir.exists()

    # Create look #1
    hw1 = _sample_hw_json(seed=1, knee=True)
    res1 = client.post(
        "/api/looks",
        json={
            "name": "Kodak Portra 400",
            "source": "cube-fit",
            "source_cube_name": "portra400.cube",
            "stats": {"match": 97, "de00_mean": 0.65, "de00_p95": 1.42},
            "color_mgmt": {
                "input_space": "rec709",
                "input_gamma": "gamma24",
                "color_matrix": "standard",
                "input_range": "unit",
            },
            "hw": hw1,
        },
    )
    assert res1.status_code == 200
    look1 = res1.json()
    id1 = look1["id"]
    assert look1["name"] == "Kodak Portra 400"
    assert look1["source"] == "cube-fit"
    assert look1["source_cube_name"] == "portra400.cube"
    assert look1["stats"]["match"] == 97
    assert look1["color_mgmt"]["input_space"] == "rec709"
    assert look1["hw"] == hw1
    assert (looks_dir / f"{id1}.json").is_file()

    # Create look #2 with explicit safe ID
    hw2 = _sample_hw_json(seed=2, knee=False)
    res2 = client.post(
        "/api/looks",
        json={
            "id": "cinema-custom-01",
            "name": "Cinema Custom",
            "source": "stock-edit",
            "hw": hw2,
        },
    )
    assert res2.status_code == 200
    look2 = res2.json()
    assert look2["id"] == "cinema-custom-01"
    assert (looks_dir / "cinema-custom-01.json").is_file()

    # List returns updated_at descending (look2 first, then look1)
    listed = client.get("/api/looks").json()
    assert listed["count"] == 2
    assert [item["id"] for item in listed["looks"]] == ["cinema-custom-01", id1]
    assert "hw" not in listed["looks"][0]
    assert listed["looks"][0]["summary"]["knee"] is False
    assert listed["looks"][1]["summary"]["knee"] is True

    # GET detail includes full hw
    detail = client.get(f"/api/looks/{id1}").json()
    assert detail["hw"] == hw1

    # POST with existing ID overwrites while preserving created_at
    hw2_updated = _sample_hw_json(seed=3, knee=True)
    res_upd = client.post(
        "/api/looks",
        json={
            "id": "cinema-custom-01",
            "name": "Cinema Custom v2",
            "source": "manual",
            "hw": hw2_updated,
        },
    )
    assert res_upd.status_code == 200
    upd = res_upd.json()
    assert upd["created_at"] == look2["created_at"]
    assert upd["updated_at"] >= look2["updated_at"]
    assert upd["name"] == "Cinema Custom v2"
    assert upd["hw"] == hw2_updated

    # PATCH renames and bumps updated_at
    res_patch = client.patch(f"/api/looks/{id1}", json={"name": "Portra 400 Warm"})
    assert res_patch.status_code == 200
    patched = res_patch.json()
    assert patched["name"] == "Portra 400 Warm"
    assert patched["created_at"] == look1["created_at"]
    assert patched["updated_at"] >= look1["updated_at"]
    assert patched["hw"] == hw1

    # After patching id1, id1 should now be first in GET /api/looks
    listed_after = client.get("/api/looks").json()
    assert [item["id"] for item in listed_after["looks"]] == [id1, "cinema-custom-01"]

    # DELETE removes the file
    res_del = client.delete(f"/api/looks/{id1}")
    assert res_del.status_code == 200
    assert res_del.json() == {"ok": True, "id": id1}
    assert not (looks_dir / f"{id1}.json").exists()
    assert client.get(f"/api/looks/{id1}").status_code == 404


def test_looks_api_rejects_invalid_ids_and_payloads(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    hw = _sample_hw_json(seed=4)

    # Path traversal and invalid IDs rejected
    assert client.get("/api/looks/..").status_code in (400, 404)
    for bad_id in ("%2e%2e", "..foo", "bad.id", "bad$id", "a.json", "-leading-dash"):
        assert client.get(f"/api/looks/{bad_id}").status_code == 400
        assert client.patch(f"/api/looks/{bad_id}", json={"name": "x"}).status_code == 400
        assert client.delete(f"/api/looks/{bad_id}").status_code == 400
        assert client.post("/api/looks", json={"id": bad_id, "name": "x", "hw": hw}).status_code == 400

    assert client.post("/api/looks", json={"id": "../escape", "name": "x", "hw": hw}).status_code == 400
    assert client.post("/api/looks", json={"id": "dir/sub", "name": "x", "hw": hw}).status_code == 400

    # Nonexistent valid ID -> 404
    assert client.get("/api/looks/does_not_exist").status_code == 404
    assert client.patch("/api/looks/does_not_exist", json={"name": "x"}).status_code == 404
    assert client.delete("/api/looks/does_not_exist").status_code == 404

    # Invalid hw rejected
    bad_hw = dict(hw)
    bad_hw["tone"] = base64.b64encode(b"\x00" * 16).decode("ascii")
    assert client.post("/api/looks", json={"name": "Bad Tone", "hw": bad_hw}).status_code == 400

    missing_m2 = dict(hw)
    missing_m2.pop("m2")
    assert client.post("/api/looks", json={"name": "Missing M2", "hw": missing_m2}).status_code == 400

    # Blank name rejected
    assert client.post("/api/looks", json={"name": "   ", "hw": hw}).status_code == 400

    # Unit helper also rejects traversal directly
    with pytest.raises(look_library.LookValidationError):
        look_library.validate_look_id("../evil")


def test_export_all_custom_looks_to_dated_sd_zip(monkeypatch, tmp_path):
    looks_dir = tmp_path / "looks"
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(looks_dir))

    # Empty library -> 400
    empty_res = client.post("/api/looks/export-sd")
    assert empty_res.status_code == 400
    assert "风格库为空" in empty_res.json()["detail"]

    # Save 2 looks with case-colliding names & distinct color_mgmt settings
    hw1 = _sample_hw_json(seed=11, knee=True)
    hw2 = _sample_hw_json(seed=22, knee=False)
    r1 = client.post(
        "/api/looks",
        json={
            "name": "Portra Film",
            "source": "cube-fit",
            "color_mgmt": {
                "input_space": "rec709",
                "input_gamma": "gamma24",
                "color_matrix": "standard",
                "input_range": "unit",
            },
            "hw": hw1,
        },
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/api/looks",
        json={
            "name": "portra film",
            "source": "manual",
            "color_mgmt": {
                "input_space": "p3-d65",
                "input_gamma": "srgb",
                "color_matrix": "off",
                "input_range": "fp",
            },
            "hw": hw2,
        },
    )
    assert r2.status_code == 200

    today = datetime.now().strftime("%Y%m%d")
    expected_folder = f"sigma-fpl-sd-{today}"
    res = client.post("/api/looks/export-sd")
    assert res.status_code == 200
    assert f'filename="{expected_folder}.zip"' in res.headers["content-disposition"]
    assert res.headers["x-export-count"] == "2"
    assert res.headers["x-export-folder"] == expected_folder

    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert all(n.startswith(f"{expected_folder}/") for n in names), names

        cube_entries = sorted(
            n for n in names if n.startswith(f"{expected_folder}/fpSup/LUT/") and n.endswith(".cube")
        )
        jft_entries = sorted(
            n for n in names if n.startswith(f"{expected_folder}/fpSup/LUTDATA/") and n.endswith(".JFT")
        )
        assert len(cube_entries) == 2
        assert len(jft_entries) == 2
        assert len({Path(c).name.lower() for c in cube_entries}) == 2
        assert any(Path(c).stem.endswith("_2") for c in cube_entries)

        assert f"{expected_folder}/manifest.json" in names
        assert f"{expected_folder}/README.txt" in names

        manifest = json.loads(zf.read(f"{expected_folder}/manifest.json").decode("utf-8"))
        assert manifest["folder"] == expected_folder
        assert manifest["count"] == 2
        assert manifest["exported_at"]
        assert len(manifest["looks"]) == 2

        readme = zf.read(f"{expected_folder}/README.txt").decode("utf-8")
        assert "fpSup/LUT/" in readme
        assert "fpSup/LUTDATA/" in readme
        assert "切勿整文件夹替换" in readme

        for idx, entry in enumerate(manifest["looks"]):
            cube_arc = f"{expected_folder}/{entry['cube_path']}"
            jft_arc = f"{expected_folder}/{entry['jft_path']}"
            assert cube_arc in cube_entries
            assert jft_arc in jft_entries

            cube_bytes = zf.read(cube_arc)
            parsed_cube = cube_io.Cube.parse(cube_bytes)
            assert parsed_cube.size3d == 2
            cm = entry["color_mgmt"]
            assert parsed_cube.metadata["input_space"] == cm["input_space"]
            assert parsed_cube.metadata["input_gamma"] == cm["input_gamma"]
            assert parsed_cube.metadata["color_matrix"] == cm["color_matrix"]
            assert parsed_cube.metadata["input_range"] == cm["input_range"]

            cube_filename = Path(cube_arc).name
            cam_sha = jft_codec.camera_identity(cube_filename, len(cube_bytes))
            exp_color, exp_gamma, exp_matrix, exp_fp = jft_codec.map_camera_enums(
                cm["input_space"], cm["input_gamma"], cm["color_matrix"], cm["input_range"]
            )
            expected_jft_rel = jft_codec.sd_path(cam_sha.hex(), fp=exp_fp)
            assert entry["jft_path"] == expected_jft_rel
            assert Path(jft_arc).name == Path(expected_jft_rel).name

            jft_bytes = zf.read(jft_arc)
            decoded = jft_codec.decode(jft_bytes)
            assert decoded["chart"] is not None
            assert decoded["key"] == (cam_sha[:8], exp_color, exp_gamma, 100, exp_matrix)
            assert entry["cam1_sha_prefix"] == cam_sha[:8].hex()

            out_dir = tmp_path / f"import_check_{idx}"
            jft_path = tmp_path / f"check_{idx}.JFT"
            jft_path.write_bytes(jft_bytes)
            proc = subprocess.run(
                [sys.executable, str(paths.IMPORT_JFT_PY), str(jft_path), str(out_dir)],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stderr
            receipt = json.loads((out_dir / "lut-import.json").read_text())
            assert len(receipt["files"]) == 6

    # Non-compliant look (tone > 8190) -> 422 naming the offending look and issue
    bad_hw = dict(hw1)
    tone_arr = np.frombuffer(base64.b64decode(bad_hw["tone"]), "<u2").copy()
    tone_arr[0] = 8191
    bad_hw["tone"] = base64.b64encode(tone_arr.tobytes()).decode("ascii")
    r_bad = client.post("/api/looks", json={"name": "Illegal Tone Look", "hw": bad_hw})
    assert r_bad.status_code == 200
    bad_res = client.post("/api/looks/export-sd")
    assert bad_res.status_code == 422
    assert "Illegal Tone Look" in bad_res.json()["detail"]
    assert "8190" in bad_res.json()["detail"]


# ------------------------------------------------------------------ Browser E2E
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _quadrant_image_b64(width: int = 64, height: int = 48) -> str:
    """4 saturated quadrants in linear RGB: TL=Red, TR=Green, BL=Blue, BR=Yellow."""
    img = np.zeros((height, width, 3), dtype=np.float32)
    half_y, half_x = height // 2, width // 2
    img[:half_y, :half_x] = [0.80, 0.04, 0.04]       # TL Red
    img[:half_y, half_x:] = [0.04, 0.80, 0.04]       # TR Green
    img[half_y:, :half_x] = [0.04, 0.04, 0.80]       # BL Blue
    img[half_y:, half_x:] = [0.80, 0.80, 0.04]       # BR Yellow
    return base64.b64encode(np.ascontiguousarray(img, np.float32).tobytes()).decode("ascii")


def _grab_canvas(page) -> np.ndarray:
    from PIL import Image
    data_url = page.evaluate("() => document.getElementById('view').toDataURL('image/png')")
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))))


def _is_grey(px: np.ndarray, tol: int = 3) -> bool:
    rgb = px[:3].astype(int)
    return int(np.max(np.abs(rgb - rgb.mean()))) <= tol


def test_browser_default_standard_and_four_compare_modes(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    has_fw = NC.find_main_image() is not None and NC.find_data_image() is not None
    if not has_fw:
        pytest.skip("fp L 3.02 MAIN/DATA firmware images not configured ($FPL_MAIN/$FPL_DATA)")

    looks_dir = tmp_path / "looks"
    port = _free_port()
    env = dict(os.environ)
    env["SIGMA_LOOKS_DIR"] = str(looks_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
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
            raise RuntimeError("server did not start")

        browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
        launch_args = [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            "--no-proxy-server",
        ]
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=launch_args)
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = context.new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(url + "/?e2e=1", wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)

            # 1. Default compare mode is automatically set to stock Standard
            cmp_mode = page.evaluate("() => window.__sigma.getCompareMode()")
            assert cmp_mode is not None
            assert cmp_mode["id"] == "standard"
            assert cmp_mode["name"] == "Standard"
            assert "原厂 Standard" in page.inner_text("#badge")

            # 2. saveCurrentLook helper persists to isolated $SIGMA_LOOKS_DIR
            saved = page.evaluate("() => window.__sigma.saveCurrentLook('Studio Default Look')")
            assert saved["name"] == "Studio Default Look"
            assert (looks_dir / f"{saved['id']}.json").is_file()
            with opener.open(url + "/api/looks", timeout=5) as res:
                api_looks = json.loads(res.read().decode("utf-8"))
            assert api_looks["count"] == 1
            assert api_looks["looks"][0]["id"] == saved["id"]

            # 3. Push 4-quadrant test image & set compare A = Monochrome (B stays neutral vivid color)
            w, h = 64, 48
            page.evaluate(
                "({b64, w, h}) => window.__sigma.setImageFloatB64(b64, w, h)",
                {"b64": _quadrant_image_b64(w, h), "w": w, "h": h},
            )
            page.evaluate("() => window.__sigma.setCompareMode('monochrome')")

            # --- Mode A: uView == 2 (Wipe H) ---
            page.click('.views button[data-view="2"]')
            assert page.evaluate("() => window.__sigma.getView()") == 2
            assert page.is_visible("#splitHandle")
            assert not page.eval_on_selector("#splitHandle", "el => el.classList.contains('is-horizontal')")
            assert page.is_hidden("#abCornerBadges")

            img2 = _grab_canvas(page)
            assert _is_grey(img2[12, 16]), f"Wipe H left should be monochrome, got {img2[12, 16]}"
            assert int(img2[12, 48, 1]) - int(img2[12, 48, 0]) > 80, f"Wipe H right-top should be green, got {img2[12, 48]}"

            # --- Mode B: uView == 8 (Wipe V) ---
            page.click('.views button[data-view="8"]')
            assert page.evaluate("() => window.__sigma.getView()") == 8
            assert page.is_visible("#splitHandle")
            assert page.eval_on_selector("#splitHandle", "el => el.classList.contains('is-horizontal')")
            assert page.is_visible("#resetSplitBtn")
            assert page.is_hidden("#abCornerBadges")

            img8 = _grab_canvas(page)
            assert _is_grey(img8[12, 16]), f"Wipe V top-left should be monochrome A, got {img8[12, 16]}"
            assert _is_grey(img8[12, 48]), f"Wipe V top-right should be monochrome A, got {img8[12, 48]}"
            assert int(img8[36, 16, 2]) - int(img8[36, 16, 0]) > 80, f"Wipe V bottom-left should be blue B, got {img8[36, 16]}"
            assert int(img8[36, 48, 0]) - int(img8[36, 48, 2]) > 80, f"Wipe V bottom-right should be yellow B, got {img8[36, 48]}"

            # Drag horizontal split handle down to 75% height (split ~ 0.25) -> y=30 becomes top A (grey)
            box = page.locator("#view").bounding_box()
            handle_box = page.locator("#splitHandle").bounding_box()
            hx = handle_box["x"] + handle_box["width"] / 2
            hy = handle_box["y"] + handle_box["height"] / 2
            page.mouse.move(hx, hy)
            page.mouse.down()
            page.mouse.move(hx, box["y"] + box["height"] * 0.75)
            page.mouse.up()
            img8_dragged = _grab_canvas(page)
            assert _is_grey(img8_dragged[30, 16]), f"After dragging Wipe V down, y=30 should be A, got {img8_dragged[30, 16]}"
            page.click("#resetSplitBtn")

            # --- Mode C: uView == 9 (Side-by-Side, 2W x H) ---
            page.click('.views button[data-view="9"]')
            assert page.evaluate("() => window.__sigma.getView()") == 9
            assert page.is_hidden("#splitHandle")
            assert page.is_visible("#abCornerBadges")
            assert "A: 原厂 Monochrome" in page.inner_text("#abBadgeA")
            assert "B:" in page.inner_text("#abBadgeB")

            img9 = _grab_canvas(page)
            assert img9.shape[:2] == (h, w * 2), f"SBS canvas should be 2W x H ({w * 2}x{h}), got {img9.shape[:2]}"
            # Left half (0..63) has full image in Monochrome
            assert _is_grey(img9[12, 16]) and _is_grey(img9[12, 48])
            assert _is_grey(img9[36, 16]) and _is_grey(img9[36, 48])
            # Right half (64..127) has full 4-quadrant image in vivid color
            assert int(img9[12, 80, 0]) - int(img9[12, 80, 1]) > 80, f"SBS right-TL should be red, got {img9[12, 80]}"
            assert int(img9[12, 112, 1]) - int(img9[12, 112, 0]) > 80, f"SBS right-TR should be green, got {img9[12, 112]}"
            assert int(img9[36, 80, 2]) - int(img9[36, 80, 0]) > 80, f"SBS right-BL should be blue, got {img9[36, 80]}"
            assert int(img9[36, 112, 0]) - int(img9[36, 112, 2]) > 80, f"SBS right-BR should be yellow, got {img9[36, 112]}"

            # --- Mode D: uView == 10 (Butterfly, 2W x H) ---
            page.click('.views button[data-view="10"]')
            assert page.evaluate("() => window.__sigma.getView()") == 10
            assert page.is_hidden("#splitHandle")
            assert page.is_visible("#abCornerBadges")

            img10 = _grab_canvas(page)
            assert img10.shape[:2] == (h, w * 2), f"Butterfly canvas should be 2W x H ({w * 2}x{h}), got {img10.shape[:2]}"
            # Left half (0..63) = monochrome full A; Right half (64..127) = horizontally mirrored full B (TR=Green & BR=Yellow near seam, TL=Red & BL=Blue far right)
            assert _is_grey(img10[12, 16]) and _is_grey(img10[12, 48])
            assert _is_grey(img10[36, 16]) and _is_grey(img10[36, 48])
            assert int(img10[12, 76, 1]) - int(img10[12, 76, 0]) > 80, f"Butterfly near-seam top should mirror TR Green, got {img10[12, 76]}"
            assert int(img10[36, 76, 0]) - int(img10[36, 76, 2]) > 80, f"Butterfly near-seam bottom should mirror BR Yellow, got {img10[36, 76]}"
            assert int(img10[12, 116, 0]) - int(img10[12, 116, 1]) > 80, f"Butterfly far-right top should mirror TL Red, got {img10[12, 116]}"
            assert int(img10[36, 116, 2]) - int(img10[36, 116, 0]) > 80, f"Butterfly far-right bottom should mirror BL Blue, got {img10[36, 116]}"

            # --- Hold to view A (#holdCompareBtn) ---
            page.dispatch_event("#holdCompareBtn", "pointerdown")
            assert page.evaluate("() => window.__sigma.getView()") == 1
            img_hold = _grab_canvas(page)
            assert _is_grey(img_hold[12, 56]), "Holding A should show Monochrome across whole canvas"
            page.evaluate("() => window.dispatchEvent(new PointerEvent('pointerup'))")
            assert page.evaluate("() => window.__sigma.getView()") == 10

            # --- Swap A/B (#swapAbBtn) ---
            page.click('.views button[data-view="2"]')
            page.click("#swapAbBtn")
            img_swapped = _grab_canvas(page)
            # Now A (left) is vivid Red, and B (right) is Monochrome!
            assert int(img_swapped[12, 16, 0]) - int(img_swapped[12, 16, 1]) > 80, f"Swapped left should be Red, got {img_swapped[12, 16]}"
            assert _is_grey(img_swapped[12, 48]), f"Swapped right should be monochrome, got {img_swapped[12, 48]}"
            page.click("#swapAbBtn")

            # --- Explicit setCompareMode(null) restores Original ---
            page.evaluate("() => window.__sigma.setCompareMode(null)")
            assert page.evaluate("() => window.__sigma.getCompareMode()") is None

            assert console_errors == [], f"console errors: {console_errors}"
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_browser_master_stress_chart_and_2w_dual_compare(tmp_path):
    """E2E: default 960x640 Master Stress Chart, 2W x H Side-by-Side & Butterfly aspect/mirror/eyedropper."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    looks_dir = tmp_path / "looks"
    port = _free_port()
    env = dict(os.environ)
    env["SIGMA_LOOKS_DIR"] = str(looks_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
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
            raise RuntimeError("server did not start")

        browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
        launch_args = [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            "--no-proxy-server",
        ]
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=launch_args)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(url + "/?e2e=1", wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)

            # 1. Default test chart is 960x640 Master Stress Chart
            st = page.evaluate("() => window.__sigma.state()")
            assert st["width"] == 960 and st["height"] == 640
            assert page.eval_on_selector('#testSegmented button[data-test="stress"]', "el => el.classList.contains('active')")
            assert "综合压力图" in page.inner_text("#sampleFilePill")

            # Verify rich color gamut + greyscale ramp/zones on stress chart (Single view = 0)
            page.evaluate("() => window.__sigma.setView(0)")
            stress_img = _grab_canvas(page)
            assert stress_img.shape[:2] == (640, 960)
            # 18% grey background around (480, 150) -> neutral R≈G≈B
            assert _is_grey(stress_img[150, 480], tol=2), f"background should be neutral 18% grey, got {stress_img[150, 480]}"
            # Zone 1 ColorChecker Cyan patch (row 2 col 5: x~420, y~180) vs Red patch (row 2 col 2: x~200, y~180)
            cc_red = stress_img[180, 200, :3].astype(int)
            cc_cyan = stress_img[180, 420, :3].astype(int)
            assert cc_red[0] - cc_red[2] > 60, f"ColorChecker red patch expected, got {cc_red}"
            assert cc_cyan[2] - cc_cyan[0] > 60, f"ColorChecker cyan patch expected, got {cc_cyan}"
            # Zone 2 Color Wheel outer rim (center 716, 154; angle 0° is Red at x=828, y=154; angle 120° is Green at x=660, y=250)
            wheel_red = stress_img[154, 828, :3].astype(int)
            wheel_green = stress_img[250, 660, :3].astype(int)
            assert wheel_red[0] - wheel_red[1] > 120, f"Wheel 0° should be saturated red, got {wheel_red}"
            assert wheel_green[1] - wheel_green[0] > 120, f"Wheel 120° should be saturated green, got {wheel_green}"
            # Zone 4 11-stop zone wedge: black 0% at x=30,y=515 vs 100% white at x=455,y=515
            assert int(stress_img[515, 30, :3].max()) <= 3, f"0% zone should be black, got {stress_img[515, 30]}"
            assert int(stress_img[515, 455, :3].min()) >= 248, f"100% zone should be white, got {stress_img[515, 455]}"

            # 2. Switch to Side-by-Side (9): canvas becomes 1920x640 (2W x H) with 3:1 aspect ratio
            page.click('.views button[data-view="9"]')
            dbg9 = page.evaluate("() => window.__sigma.debug()")
            assert dbg9["canvas"] == [1920, 640], f"Side-by-Side canvas should be [1920, 640], got {dbg9['canvas']}"
            box9 = page.locator("#view").bounding_box()
            aspect9 = box9["width"] / box9["height"]
            assert abs(aspect9 - 3.0) < 0.05, f"2W x H aspect ratio should be ~3.0 (unsquashed), got {aspect9:.3f}"

            # 3. Switch to Butterfly (10): canvas stays 1920x640, right side is full horizontal mirror of B
            page.click('.views button[data-view="10"]')
            dbg10 = page.evaluate("() => window.__sigma.debug()")
            assert dbg10["canvas"] == [1920, 640], f"Butterfly canvas should be [1920, 640], got {dbg10['canvas']}"
            box10 = page.locator("#view").bounding_box()
            aspect10 = box10["width"] / box10["height"]
            assert abs(aspect10 - 3.0) < 0.05, f"Butterfly 2W x H aspect ratio should be ~3.0, got {aspect10:.3f}"

            bf_img = _grab_canvas(page)
            assert bf_img.shape[:2] == (640, 1920)
            # In Butterfly on stress chart: Zone 1 (ColorChecker) is at x=200 on A (left half),
            # and mirrored to x = 1920 - 1 - 200 = 1719 on B (right half)!
            # Check ColorChecker red patch (orig x=200, y=180) vs mirrored right half (x=1719, y=180)
            bf_right_cc_red = bf_img[180, 1719, :3].astype(int)
            assert bf_right_cc_red[0] - bf_right_cc_red[2] > 60, (
                f"Butterfly right half at mirrored ColorChecker red should be red, got {bf_right_cc_red}"
            )
            # Check Color Wheel 0° Red (orig x=828, y=154) mirrored to x = 1920 - 1 - 828 = 1091
            bf_right_wheel_red = bf_img[154, 1091, :3].astype(int)
            assert bf_right_wheel_red[0] - bf_right_wheel_red[1] > 100, (
                f"Butterfly right half at mirrored wheel 0° should be red, got {bf_right_wheel_red}"
            )

            # 4. Eyedropper coordinates in 2W x H Butterfly mode map to A (x, y) on left and mirrored B (x, y) on right
            hx_left = box10["x"] + box10["width"] * (200.5 / 1920.0)
            hy_mid = box10["y"] + box10["height"] * (180.5 / 640.0)
            page.mouse.move(hx_left, hy_mid)
            page.wait_for_function("() => !document.getElementById('pixelReadout').hidden", timeout=5000)
            coords_left = page.inner_text("#prCoords")
            assert coords_left.startswith("A ("), f"Left half eyedropper should show 'A (x, y)', got {coords_left}"
            lx = int(coords_left.split("(")[1].split(",")[0])
            assert abs(lx - 200) <= 2, f"Left eyedropper x should be ~200, got {coords_left}"

            hx_right = box10["x"] + box10["width"] * (1719.5 / 1920.0)
            page.mouse.move(hx_right, hy_mid)
            coords_right = page.inner_text("#prCoords")
            assert coords_right.startswith("B ("), f"Right half eyedropper should show 'B (x, y)', got {coords_right}"
            rx = int(coords_right.split("(")[1].split(",")[0])
            assert abs(rx - 200) <= 2, f"Mirrored right eyedropper x should map back to ~200, got {coords_right}"

            # 5. Switching back to Wipe H (2) restores single-image 960x640 canvas
            page.click('.views button[data-view="2"]')
            dbg2 = page.evaluate("() => window.__sigma.debug()")
            assert dbg2["canvas"] == [960, 640], f"Single-width view should restore [960, 640], got {dbg2['canvas']}"

            assert console_errors == [], f"console errors: {console_errors}"
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_browser_look_filmstrip_thumbnails_and_crud(tmp_path):
    """Step 2 E2E: 16 stock WebGL2 thumbnails, EDIT/REF selection, save/filter/rename/delete & reload persistence."""
    playwright = pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    has_fw = NC.find_main_image() is not None and NC.find_data_image() is not None
    if not has_fw:
        pytest.skip("fp L 3.02 MAIN/DATA firmware images not configured ($FPL_MAIN/$FPL_DATA)")

    looks_dir = tmp_path / "looks"
    port = _free_port()
    env = dict(os.environ)
    env["SIGMA_LOOKS_DIR"] = str(looks_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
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
            raise RuntimeError("server did not start")

        browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
        launch_args = [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            "--no-proxy-server",
        ]
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=launch_args)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(url + "/?e2e=1", wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function(
                "() => document.querySelectorAll('#lookTrack .look-card[data-kind=\"stock\"]').length === 16",
                timeout=20000,
            )
            page.wait_for_function(
                "() => [...document.querySelectorAll('#lookTrack .look-card[data-kind=\"stock\"] .look-thumb-canvas')]"
                ".every(c => c.dataset.renderedGen !== undefined)",
                timeout=20000,
            )

            # 1. All 16 stock thumbnail canvases have real non-black rendered pixels
            thumb_stats = page.evaluate("""() => {
                const out = {};
                for (const card of document.querySelectorAll('#lookTrack .look-card[data-kind="stock"]')) {
                    const c = card.querySelector('.look-thumb-canvas');
                    const ctx = c.getContext('2d');
                    const d = ctx.getImageData(0, 0, c.width, c.height).data;
                    let maxVal = 0;
                    let maxChroma = 0;
                    for (let i = 0; i < d.length; i += 4) {
                        const r = d[i], g = d[i + 1], b = d[i + 2];
                        maxVal = Math.max(maxVal, r, g, b);
                        maxChroma = Math.max(maxChroma, Math.abs(r - g), Math.abs(g - b), Math.abs(r - b));
                    }
                    out[card.dataset.id] = { maxVal, maxChroma };
                }
                return out;
            }""")
            assert len(thumb_stats) == 16
            for mode_id, st in thumb_stats.items():
                assert st["maxVal"] > 100, f"{mode_id} thumbnail appears black: {st}"
            assert thumb_stats["monochrome"]["maxChroma"] <= 2, f"monochrome thumbnail should be grey: {thumb_stats['monochrome']}"
            assert thumb_stats["teal_orange"]["maxChroma"] > 60, f"teal_orange thumbnail should be colorful: {thumb_stats['teal_orange']}"

            # 2. Click Teal & Orange card -> EDIT; click REF button on Monochrome -> REF
            page.click('#lookTrack .look-card[data-kind="stock"][data-id="teal_orange"]')
            page.wait_for_function(
                "() => window.__sigma.hwSummary().m2[0] === 767",
                timeout=15000,
            )
            assert page.eval_on_selector(
                '#lookTrack .look-card[data-kind="stock"][data-id="teal_orange"]',
                "el => el.classList.contains('is-edit')",
            )
            assert page.input_value("#stockModeSelect") == "teal_orange"

            page.click('#lookTrack .look-card[data-kind="stock"][data-id="monochrome"] .is-ref-btn')
            page.wait_for_function(
                "() => window.__sigma.getCompareMode()?.id === 'monochrome'",
                timeout=15000,
            )
            assert page.eval_on_selector(
                '#lookTrack .look-card[data-kind="stock"][data-id="monochrome"]',
                "el => el.classList.contains('is-ref')",
            )
            assert page.eval_on_selector(
                '#lookTrack .look-card[data-kind="stock"][data-id="teal_orange"]',
                "el => el.classList.contains('is-edit')",
            )

            # 3. Save current look via "+ 保存当前到风格库"
            assert page.is_disabled("#exportAllLooksSdBtn")
            assert page.is_disabled("#stripExportAllBtn")
            assert "0" in page.inner_text("#exportAllLooksSdBtn")

            page.click("#saveLookBtn")
            page.wait_for_function(
                "() => document.getElementById('customLookCount').textContent === '1' && "
                "document.querySelectorAll('#lookTrack .look-card[data-kind=\"custom\"]').length === 1",
                timeout=15000,
            )
            custom_id = page.get_attribute('#lookTrack .look-card[data-kind="custom"]', "data-id")
            assert custom_id and (looks_dir / f"{custom_id}.json").is_file()
            assert not page.is_disabled("#exportAllLooksSdBtn")
            assert not page.is_disabled("#stripExportAllBtn")
            assert "(1)" in page.inner_text("#exportAllLooksSdBtn")
            assert "(1)" in page.inner_text("#stripExportAllBtn")

            with page.expect_download() as dl_info:
                page.click("#stripExportAllBtn")
            dl = dl_info.value
            assert dl.suggested_filename == f"sigma-fpl-sd-{datetime.now().strftime('%Y%m%d')}.zip"

            # 4. Filter to "我的风格库" and verify custom card thumbnail is rendered
            page.click('#lookFilterSeg button[data-filter="custom"]')
            assert page.locator('#lookTrack .look-card[data-kind="stock"]').count() == 0
            assert page.locator('#lookTrack .look-card[data-kind="custom"]').count() == 1
            page.wait_for_function(
                "() => document.querySelector('#lookTrack .look-card[data-kind=\"custom\"] .look-thumb-canvas')?.dataset.renderedGen !== undefined",
                timeout=15000,
            )
            custom_max = page.evaluate("""() => {
                const c = document.querySelector('#lookTrack .look-card[data-kind="custom"] .look-thumb-canvas');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let m = 0;
                for (let i = 0; i < d.length; i += 4) m = Math.max(m, d[i], d[i+1], d[i+2]);
                return m;
            }""")
            assert custom_max > 100

            # 5. Inline rename via pencil button
            page.hover(f'#lookTrack .look-card[data-kind="custom"][data-id="{custom_id}"]')
            page.click(f'#lookTrack .look-card[data-kind="custom"][data-id="{custom_id}"] .look-action-rename')
            page.fill(".look-rename-input", "My Teal Cinema")
            page.press(".look-rename-input", "Enter")
            page.wait_for_function(
                f"() => document.querySelector('#lookTrack .look-card[data-id=\"{custom_id}\"] .look-card-name')?.textContent === 'My Teal Cinema'",
                timeout=15000,
            )

            # 6. Reload page and verify persistence in library
            page.reload(wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function(
                f"() => document.getElementById('customLookCount').textContent === '1' && "
                f"document.querySelector('#lookTrack .look-card[data-id=\"{custom_id}\"] .look-card-name')?.textContent === 'My Teal Cinema'",
                timeout=20000,
            )

            # 7. Delete custom look via × button
            page.hover(f'#lookTrack .look-card[data-kind="custom"][data-id="{custom_id}"]')
            page.click(f'#lookTrack .look-card[data-kind="custom"][data-id="{custom_id}"] .look-action-delete')
            page.wait_for_function(
                "() => document.getElementById('customLookCount').textContent === '0' && "
                "document.querySelectorAll('#lookTrack .look-card[data-kind=\"custom\"]').length === 0",
                timeout=15000,
            )
            assert not (looks_dir / f"{custom_id}.json").exists()
            assert page.is_disabled("#exportAllLooksSdBtn")
            assert page.is_disabled("#stripExportAllBtn")
            assert "(0)" in page.inner_text("#exportAllLooksSdBtn")

            # 8. Collapse and expand look strip
            page.click("#toggleLookStripBtn")
            assert page.eval_on_selector("#lookStrip", "el => el.classList.contains('is-collapsed')")
            page.click("#collapseLookStripBtn")
            assert not page.eval_on_selector("#lookStrip", "el => el.classList.contains('is-collapsed')")

            assert console_errors == [], f"console errors: {console_errors}"
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_browser_master_stress_chart_and_2w_dual_compare(tmp_path):
    """E2E: default 960x640 Master Stress Chart, 2W x H Side-by-Side & Butterfly aspect/mirror/eyedropper."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    looks_dir = tmp_path / "looks"
    port = _free_port()
    env = dict(os.environ)
    env["SIGMA_LOOKS_DIR"] = str(looks_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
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
            raise RuntimeError("server did not start")

        browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
        launch_args = [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            "--no-proxy-server",
        ]
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=launch_args)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(url + "/?e2e=1", wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)

            # 1. Default test chart is 960x640 Master Stress Chart
            st = page.evaluate("() => window.__sigma.state()")
            assert st["width"] == 960 and st["height"] == 640
            assert page.eval_on_selector('#testSegmented button[data-test="stress"]', "el => el.classList.contains('active')")
            assert "综合压力图" in page.inner_text("#sampleFilePill")

            # Verify rich color gamut + greyscale ramp/zones on stress chart (Single view = 0)
            page.evaluate("() => window.__sigma.setView(0)")
            stress_img = _grab_canvas(page)
            assert stress_img.shape[:2] == (640, 960)
            # 18% grey background around (480, 150) -> neutral R≈G≈B
            assert _is_grey(stress_img[150, 480], tol=2), f"background should be neutral 18% grey, got {stress_img[150, 480]}"
            # Zone 1 ColorChecker Cyan patch (row 2 col 5: x~420, y~180) vs Red patch (row 2 col 2: x~200, y~180)
            cc_red = stress_img[180, 200, :3].astype(int)
            cc_cyan = stress_img[180, 420, :3].astype(int)
            assert cc_red[0] - cc_red[2] > 60, f"ColorChecker red patch expected, got {cc_red}"
            assert cc_cyan[2] - cc_cyan[0] > 60, f"ColorChecker cyan patch expected, got {cc_cyan}"
            # Zone 2 Color Wheel outer rim (center 716, 154; angle 0° is Red at x=828, y=154; angle 120° is Green at x=660, y=250)
            wheel_red = stress_img[154, 828, :3].astype(int)
            wheel_green = stress_img[250, 660, :3].astype(int)
            assert wheel_red[0] - wheel_red[1] > 120, f"Wheel 0° should be saturated red, got {wheel_red}"
            assert wheel_green[1] - wheel_green[0] > 120, f"Wheel 120° should be saturated green, got {wheel_green}"
            # Zone 4 11-stop zone wedge: black 0% at x=30,y=515 vs 100% white at x=455,y=515
            assert int(stress_img[515, 30, :3].max()) <= 3, f"0% zone should be black, got {stress_img[515, 30]}"
            assert int(stress_img[515, 455, :3].min()) >= 248, f"100% zone should be white, got {stress_img[515, 455]}"

            # 2. Switch to Side-by-Side (9): canvas becomes 1920x640 (2W x H) with 3:1 aspect ratio
            page.click('.views button[data-view="9"]')
            dbg9 = page.evaluate("() => window.__sigma.debug()")
            assert dbg9["canvas"] == [1920, 640], f"Side-by-Side canvas should be [1920, 640], got {dbg9['canvas']}"
            box9 = page.locator("#view").bounding_box()
            aspect9 = box9["width"] / box9["height"]
            assert abs(aspect9 - 3.0) < 0.05, f"2W x H aspect ratio should be ~3.0 (unsquashed), got {aspect9:.3f}"

            # 3. Switch to Butterfly (10): canvas stays 1920x640, right side is full horizontal mirror of B
            page.click('.views button[data-view="10"]')
            dbg10 = page.evaluate("() => window.__sigma.debug()")
            assert dbg10["canvas"] == [1920, 640], f"Butterfly canvas should be [1920, 640], got {dbg10['canvas']}"
            box10 = page.locator("#view").bounding_box()
            aspect10 = box10["width"] / box10["height"]
            assert abs(aspect10 - 3.0) < 0.05, f"Butterfly 2W x H aspect ratio should be ~3.0, got {aspect10:.3f}"

            bf_img = _grab_canvas(page)
            assert bf_img.shape[:2] == (640, 1920)
            # In Butterfly on stress chart: Zone 1 (ColorChecker) is at x=200 on A (left half),
            # and mirrored to x = 1920 - 1 - 200 = 1719 on B (right half)!
            # Check ColorChecker red patch (orig x=200, y=180) vs mirrored right half (x=1719, y=180)
            bf_right_cc_red = bf_img[180, 1719, :3].astype(int)
            assert bf_right_cc_red[0] - bf_right_cc_red[2] > 60, (
                f"Butterfly right half at mirrored ColorChecker red should be red, got {bf_right_cc_red}"
            )
            # Check Color Wheel 0° Red (orig x=828, y=154) mirrored to x = 1920 - 1 - 828 = 1091
            bf_right_wheel_red = bf_img[154, 1091, :3].astype(int)
            assert bf_right_wheel_red[0] - bf_right_wheel_red[1] > 100, (
                f"Butterfly right half at mirrored wheel 0° should be red, got {bf_right_wheel_red}"
            )

            # 4. Eyedropper coordinates in 2W x H Butterfly mode map to A (x, y) on left and mirrored B (x, y) on right
            hx_left = box10["x"] + box10["width"] * (200.5 / 1920.0)
            hy_mid = box10["y"] + box10["height"] * (180.5 / 640.0)
            page.mouse.move(hx_left, hy_mid)
            page.wait_for_function("() => !document.getElementById('pixelReadout').hidden", timeout=5000)
            coords_left = page.inner_text("#prCoords")
            assert coords_left.startswith("A ("), f"Left half eyedropper should show 'A (x, y)', got {coords_left}"
            lx = int(coords_left.split("(")[1].split(",")[0])
            assert abs(lx - 200) <= 2, f"Left eyedropper x should be ~200, got {coords_left}"

            hx_right = box10["x"] + box10["width"] * (1719.5 / 1920.0)
            page.mouse.move(hx_right, hy_mid)
            coords_right = page.inner_text("#prCoords")
            assert coords_right.startswith("B ("), f"Right half eyedropper should show 'B (x, y)', got {coords_right}"
            rx = int(coords_right.split("(")[1].split(",")[0])
            assert abs(rx - 200) <= 2, f"Mirrored right eyedropper x should map back to ~200, got {coords_right}"

            # 5. Switching back to Wipe H (2) restores single-image 960x640 canvas
            page.click('.views button[data-view="2"]')
            dbg2 = page.evaluate("() => window.__sigma.debug()")
            assert dbg2["canvas"] == [960, 640], f"Single-width view should restore [960, 640], got {dbg2['canvas']}"

            assert console_errors == [], f"console errors: {console_errors}"
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_browser_viewer_color_management_modes(tmp_path):
    """E2E: srgb22 vs p3_22 viewer switching, shader math parity (<=1/255), offscreen invariance, eyedropper & thumbnails."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    looks_dir = tmp_path / "looks"
    port = _free_port()
    env = dict(os.environ)
    env["SIGMA_LOOKS_DIR"] = str(looks_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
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
            raise RuntimeError("server did not start")

        browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
        launch_args = [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            "--no-proxy-server",
        ]
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=launch_args)
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = context.new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(url + "/?e2e=1", wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)

            # Default mode is srgb22
            assert page.evaluate("() => window.__sigma.getDisplayMode()") == "srgb22"
            assert page.eval_on_selector(
                '#viewerCsSeg button[data-display="srgb22"]',
                "el => el.classList.contains('active')",
            )
            assert "Viewer: 709→sRGB(2.2)" in page.inner_text("#badge")
            assert page.evaluate("() => document.getElementById('view').getContext('webgl2').drawingBufferColorSpace") == "srgb"

            # Wait for initial thumbnails if stock modes loaded
            has_fw = NC.find_main_image() is not None and NC.find_data_image() is not None
            if has_fw:
                page.wait_for_function(
                    "() => document.querySelectorAll('#lookTrack .look-card[data-kind=\"stock\"] .look-thumb-canvas').length === 16 && "
                    "[...document.querySelectorAll('#lookTrack .look-card[data-kind=\"stock\"] .look-thumb-canvas')].every(c => c.dataset.renderedGen !== undefined)",
                    timeout=20000,
                )

            # Push a rich random linear test image with neutral hw in single-screen view (uView = 0)
            w, h = 64, 48
            rng = np.random.default_rng(1234)
            xs = rng.random((h, w, 3), dtype=np.float32)
            # Put a uniform colored patch in top-left (16x16) so eyedropper hover is deterministic
            xs[:16, :16] = [0.65, 0.40, 0.25]
            hw = K.quantise(K.neutral_params(), K.linear_base_tone())
            hw_json = {
                "shift": int(hw["shift"]),
                "m2": [int(v) for v in hw["m2"]],
                "m1": [int(v) for v in hw["m1"]],
                "ycmat": [int(v) for v in hw["ycmat"]],
                "ceq": [[int(v) for v in plane] for plane in hw["ceq"]],
                "ygam": [int(v) for v in hw["ygam"]],
                "tone": [int(v) for v in np.asarray(hw["tone"]).reshape(-1)],
                "knee": None,
            }
            b64 = base64.b64encode(np.ascontiguousarray(xs, np.float32).tobytes()).decode("ascii")
            page.evaluate(
                """async ({b64, w, h, hw}) => {
                    await window.__sigma.setImageFloatB64(b64, w, h);
                    await window.__sigma.setHw(hw);
                    window.__sigma.setCompareMode(null);
                    window.__sigma.setView(0);
                    window.__sigma.setAmount(1.0);
                }""",
                {"b64": b64, "w": w, "h": h, "hw": hw_json},
            )

            # Python reference Rec.709 2.4 code from the ISP engine
            P, tone = K.params_from_payload(K.payload(hw))
            ref_709 = np.clip(isp_numpy.code_rgb(xs.reshape(-1, 3), P, tone), 0.0, 1.0).reshape(h, w, 3)
            want_off = np.clip(np.floor(ref_709 * 255 + 0.5), 0, 255).astype(int)

            # Offscreen render in srgb22 must be raw Rec.709 2.4
            off_res_srgb = page.evaluate("({w, h}) => window.__sigma.renderOffscreen(w, h, 0, 1.0)", {"w": w, "h": h})
            off_srgb = np.frombuffer(base64.b64decode(off_res_srgb["b64"]), np.uint8).reshape(h, w, 4)[:, :, :3].astype(int)
            assert int(np.abs(off_srgb - want_off).max()) <= 1

            # On-screen canvas in srgb22: pow(code, 2.4 / 2.2)
            screen_srgb = _grab_canvas(page)[:, :, :3].astype(int)
            ref_srgb22 = np.clip(ref_709, 0.0, 1.0) ** (2.4 / 2.2)
            want_srgb22 = np.clip(np.floor(ref_srgb22 * 255 + 0.5), 0, 255).astype(int)
            diff_srgb22 = np.abs(screen_srgb - want_srgb22)
            assert int(diff_srgb22.max()) <= 1, f"srgb22 max error {diff_srgb22.max()} > 1/255"

            # Hover over top-left uniform patch (8, 8) and record eyedropper RGB/Lab in srgb22
            view_box = page.locator("#view").bounding_box()
            hx = view_box["x"] + view_box["width"] * (8.5 / w)
            hy = view_box["y"] + view_box["height"] * (8.5 / h)
            page.mouse.move(hx, hy)
            page.wait_for_function("() => !document.getElementById('pixelReadout').hidden", timeout=5000)
            pr_rgb_srgb = page.inner_text("#prRgb")
            pr_lab_srgb = page.inner_text("#prLab")
            thumb_before = None
            thumb_gen_before = None
            if has_fw:
                page.wait_for_function(
                    "() => [...document.querySelectorAll('#lookTrack .look-card[data-kind=\"stock\"] .look-thumb-canvas')].every(c => c.dataset.renderedGen !== undefined)",
                    timeout=15000,
                )
                thumb_gen_before, thumb_before = page.evaluate("""() => {
                    const c = document.querySelector('#lookTrack .look-card[data-id="teal_orange"] .look-thumb-canvas');
                    return [c.dataset.renderedGen, Array.from(c.getContext('2d').getImageData(0, 0, c.width, c.height).data)];
                }""")

            # Switch to P3 (2.2) via UI segmented button
            page.click('#viewerCsSeg button[data-display="p3_22"]')
            assert page.evaluate("() => window.__sigma.getDisplayMode()") == "p3_22"
            assert page.eval_on_selector(
                '#viewerCsSeg button[data-display="p3_22"]',
                "el => el.classList.contains('active')",
            )
            assert "Viewer: 709→P3(2.2)" in page.inner_text("#badge")
            assert page.evaluate("() => document.getElementById('view').getContext('webgl2').drawingBufferColorSpace") == "display-p3"

            # Offscreen render MUST remain unaffected (exact Rec.709 2.4 match with srgb22 offscreen)
            off_res_p3 = page.evaluate("({w, h}) => window.__sigma.renderOffscreen(w, h, 0, 1.0)", {"w": w, "h": h})
            off_p3 = np.frombuffer(base64.b64decode(off_res_p3["b64"]), np.uint8).reshape(h, w, 4)[:, :, :3].astype(int)
            assert np.array_equal(off_p3, off_srgb), "renderOffscreen must not change with viewer displayMode"

            # On-screen canvas in p3_22: pow(2.4) -> M_709_TO_P3 -> pow(1/2.2)
            screen_p3 = _grab_canvas(page)[:, :, :3].astype(int)
            M_709_to_p3 = colorspace.from_xyz_matrix("p3d65") @ colorspace.to_xyz_matrix("709")
            lin709 = np.clip(ref_709, 0.0, 1.0) ** 2.4
            linP3 = np.clip(lin709 @ M_709_to_p3.T, 0.0, 1.0)
            ref_p3_22 = linP3 ** (1.0 / 2.2)
            want_p3_22 = np.clip(np.floor(ref_p3_22 * 255 + 0.5), 0, 255).astype(int)
            diff_p3_22 = np.abs(screen_p3 - want_p3_22)
            assert int(diff_p3_22.max()) <= 1, f"p3_22 max error {diff_p3_22.max()} > 1/255"

            # Eyedropper in p3_22 must still report the same Rec.709 RGB/Lab (within <= 1 code rounding)
            page.mouse.move(hx, hy)
            pr_rgb_p3 = page.inner_text("#prRgb")
            pr_lab_p3 = page.inner_text("#prLab")
            rgb_a = [int(v) for v in pr_rgb_srgb.replace("RGB ", "").split(",")]
            rgb_b = [int(v) for v in pr_rgb_p3.replace("RGB ", "").split(",")]
            assert max(abs(a - b) for a, b in zip(rgb_a, rgb_b)) <= 1, f"eyedropper drifted: {pr_rgb_srgb} vs {pr_rgb_p3}"
            lab_a = [float(v) for v in pr_lab_srgb.replace("Lab ", "").split(",")]
            lab_b = [float(v) for v in pr_lab_p3.replace("Lab ", "").split(",")]
            assert max(abs(a - b) for a, b in zip(lab_a, lab_b)) <= 1.0, f"eyedropper Lab drifted: {pr_lab_srgb} vs {pr_lab_p3}"

            # Look thumbnails also updated when switching displayMode
            if has_fw and thumb_before is not None:
                page.wait_for_function(
                    "(prev) => document.querySelector('#lookTrack .look-card[data-id=\"teal_orange\"] .look-thumb-canvas')?.dataset.renderedGen !== prev",
                    arg=thumb_gen_before,
                    timeout=15000,
                )
                thumb_after = page.evaluate("""() => {
                    const c = document.querySelector('#lookTrack .look-card[data-id="teal_orange"] .look-thumb-canvas');
                    return Array.from(c.getContext('2d').getImageData(0, 0, c.width, c.height).data);
                }""")
                assert thumb_before != thumb_after, "Look strip thumbnails should update on displayMode change"

            # Debug probe view (uView == 4: vec3(0.25, 0.5, 0.75)) must NOT be affected by uDisplayMode
            page.evaluate("() => window.__sigma.setView(4)")
            dbg = _grab_canvas(page)[0, 0, :3].astype(int)
            assert np.all(np.abs(dbg - np.array([64, 128, 191])) <= 1), f"debug view affected by uDisplayMode: {dbg}"

            # Switch back via window.__sigma.setDisplayMode('srgb22')
            page.evaluate("() => window.__sigma.setDisplayMode('srgb22')")
            assert page.evaluate("() => window.__sigma.getDisplayMode()") == "srgb22"
            assert page.evaluate("() => document.getElementById('view').getContext('webgl2').drawingBufferColorSpace") == "srgb"

            assert console_errors == [], f"console errors: {console_errors}"
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_browser_master_stress_chart_and_2w_dual_compare(tmp_path):
    """E2E: default 960x640 Master Stress Chart, 2W x H Side-by-Side & Butterfly aspect/mirror/eyedropper."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    looks_dir = tmp_path / "looks"
    port = _free_port()
    env = dict(os.environ)
    env["SIGMA_LOOKS_DIR"] = str(looks_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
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
            raise RuntimeError("server did not start")

        browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
        launch_args = [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            "--no-proxy-server",
        ]
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=launch_args)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(url + "/?e2e=1", wait_until="load")
            page.wait_for_function("() => window.__sigma !== undefined", timeout=30000)
            page.evaluate("() => window.__sigma.ready")
            page.wait_for_function("() => window.__sigma.state().hasSample", timeout=30000)

            # 1. Default test chart is 960x640 Master Stress Chart
            st = page.evaluate("() => window.__sigma.state()")
            assert st["width"] == 960 and st["height"] == 640
            assert page.eval_on_selector('#testSegmented button[data-test="stress"]', "el => el.classList.contains('active')")
            assert "综合压力图" in page.inner_text("#sampleFilePill")

            # Verify rich color gamut + greyscale ramp/zones on stress chart (Single view = 0)
            page.evaluate("() => window.__sigma.setView(0)")
            stress_img = _grab_canvas(page)
            assert stress_img.shape[:2] == (640, 960)
            # 18% grey background around (480, 150) -> neutral R≈G≈B
            assert _is_grey(stress_img[150, 480], tol=2), f"background should be neutral 18% grey, got {stress_img[150, 480]}"
            # Zone 1 ColorChecker Cyan patch (row 2 col 5: x~420, y~180) vs Red patch (row 2 col 2: x~200, y~180)
            cc_red = stress_img[180, 200, :3].astype(int)
            cc_cyan = stress_img[180, 420, :3].astype(int)
            assert cc_red[0] - cc_red[2] > 60, f"ColorChecker red patch expected, got {cc_red}"
            assert cc_cyan[2] - cc_cyan[0] > 60, f"ColorChecker cyan patch expected, got {cc_cyan}"
            # Zone 2 Color Wheel outer rim (center 716, 154; angle 0° is Red at x=828, y=154; angle 120° is Green at x=660, y=250)
            wheel_red = stress_img[154, 828, :3].astype(int)
            wheel_green = stress_img[250, 660, :3].astype(int)
            assert wheel_red[0] - wheel_red[1] > 120, f"Wheel 0° should be saturated red, got {wheel_red}"
            assert wheel_green[1] - wheel_green[0] > 120, f"Wheel 120° should be saturated green, got {wheel_green}"
            # Zone 4 11-stop zone wedge: black 0% at x=30,y=515 vs 100% white at x=455,y=515
            assert int(stress_img[515, 30, :3].max()) <= 3, f"0% zone should be black, got {stress_img[515, 30]}"
            assert int(stress_img[515, 455, :3].min()) >= 248, f"100% zone should be white, got {stress_img[515, 455]}"

            # 2. Switch to Side-by-Side (9): canvas becomes 1920x640 (2W x H) with 3:1 aspect ratio
            page.click('.views button[data-view="9"]')
            dbg9 = page.evaluate("() => window.__sigma.debug()")
            assert dbg9["canvas"] == [1920, 640], f"Side-by-Side canvas should be [1920, 640], got {dbg9['canvas']}"
            box9 = page.locator("#view").bounding_box()
            aspect9 = box9["width"] / box9["height"]
            assert abs(aspect9 - 3.0) < 0.05, f"2W x H aspect ratio should be ~3.0 (unsquashed), got {aspect9:.3f}"

            # 3. Switch to Butterfly (10): canvas stays 1920x640, right side is full horizontal mirror of B
            page.click('.views button[data-view="10"]')
            dbg10 = page.evaluate("() => window.__sigma.debug()")
            assert dbg10["canvas"] == [1920, 640], f"Butterfly canvas should be [1920, 640], got {dbg10['canvas']}"
            box10 = page.locator("#view").bounding_box()
            aspect10 = box10["width"] / box10["height"]
            assert abs(aspect10 - 3.0) < 0.05, f"Butterfly 2W x H aspect ratio should be ~3.0, got {aspect10:.3f}"

            bf_img = _grab_canvas(page)
            assert bf_img.shape[:2] == (640, 1920)
            # In Butterfly on stress chart: Zone 1 (ColorChecker) is at x=200 on A (left half),
            # and mirrored to x = 1920 - 1 - 200 = 1719 on B (right half)!
            # Check ColorChecker red patch (orig x=200, y=180) vs mirrored right half (x=1719, y=180)
            bf_right_cc_red = bf_img[180, 1719, :3].astype(int)
            assert bf_right_cc_red[0] - bf_right_cc_red[2] > 60, (
                f"Butterfly right half at mirrored ColorChecker red should be red, got {bf_right_cc_red}"
            )
            # Check Color Wheel 0° Red (orig x=828, y=154) mirrored to x = 1920 - 1 - 828 = 1091
            bf_right_wheel_red = bf_img[154, 1091, :3].astype(int)
            assert bf_right_wheel_red[0] - bf_right_wheel_red[1] > 100, (
                f"Butterfly right half at mirrored wheel 0° should be red, got {bf_right_wheel_red}"
            )

            # 4. Eyedropper coordinates in 2W x H Butterfly mode map to A (x, y) on left and mirrored B (x, y) on right
            hx_left = box10["x"] + box10["width"] * (200.5 / 1920.0)
            hy_mid = box10["y"] + box10["height"] * (180.5 / 640.0)
            page.mouse.move(hx_left, hy_mid)
            page.wait_for_function("() => !document.getElementById('pixelReadout').hidden", timeout=5000)
            coords_left = page.inner_text("#prCoords")
            assert coords_left.startswith("A ("), f"Left half eyedropper should show 'A (x, y)', got {coords_left}"
            lx = int(coords_left.split("(")[1].split(",")[0])
            assert abs(lx - 200) <= 2, f"Left eyedropper x should be ~200, got {coords_left}"

            hx_right = box10["x"] + box10["width"] * (1719.5 / 1920.0)
            page.mouse.move(hx_right, hy_mid)
            coords_right = page.inner_text("#prCoords")
            assert coords_right.startswith("B ("), f"Right half eyedropper should show 'B (x, y)', got {coords_right}"
            rx = int(coords_right.split("(")[1].split(",")[0])
            assert abs(rx - 200) <= 2, f"Mirrored right eyedropper x should map back to ~200, got {coords_right}"

            # 5. Switching back to Wipe H (2) restores single-image 960x640 canvas
            page.click('.views button[data-view="2"]')
            dbg2 = page.evaluate("() => window.__sigma.debug()")
            assert dbg2["canvas"] == [960, 640], f"Single-width view should restore [960, 640], got {dbg2['canvas']}"

            assert console_errors == [], f"console errors: {console_errors}"
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
