"""M5 — fp L 3.02 stock Color Mode extraction, API endpoints, and Studio UI compare E2E."""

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
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import isp_numpy, isp_params as K, jft_codec, native_controls as NC, stock_modes as SM  # noqa: E402

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from server.app import app  # noqa: E402

client = TestClient(app)


# ------------------------------------------------------------------ unit & firmware
def test_find_main_and_data_images_graceful_fallback(monkeypatch, tmp_path):
    missing = tmp_path / "does_not_exist.bin"
    monkeypatch.setenv("FPL_MAIN", str(missing))
    monkeypatch.setenv("FPL_DATA", str(missing))
    monkeypatch.setattr(NC, "DEFAULT_MAIN_CANDIDATES", ())
    monkeypatch.setattr(NC, "DEFAULT_DATA_CANDIDATES", ())
    assert NC.find_main_image() is None
    assert NC.find_data_image() is None


def test_parse_isp_tables_rejects_invalid_bytes():
    with pytest.raises(SM.StockModesError):
        SM.parse_isp_tables(b"\x00" * 1024, b"\x00" * 1024)


def test_extract_stock_modes_from_real_firmware():
    main_path = NC.find_main_image()
    data_path = NC.find_data_image()
    if main_path is None or data_path is None:
        pytest.skip("fp L 3.02 MAIN/DATA firmware images not configured ($FPL_MAIN/$FPL_DATA)")

    modes = SM.load_stock_modes(main_path, data_path)
    assert modes is not None
    assert len(modes) == 16

    by_id = {m["id"]: m for m in modes}
    assert by_id["standard"]["isp_key"] == 0
    assert by_id["vivid"]["isp_key"] == 3
    assert by_id["neutral"]["isp_key"] == 5
    assert by_id["portrait"]["isp_key"] == 6
    assert by_id["landscape"]["isp_key"] == 7
    assert by_id["cinema"]["isp_key"] == 8
    assert by_id["warm_gold"]["isp_key"] == 9
    assert by_id["teal_orange"]["isp_key"] == 10
    assert by_id["sunset_red"]["isp_key"] == 11
    assert by_id["forest_green"]["isp_key"] == 12
    assert by_id["powder_blue"]["isp_key"] == 13
    assert by_id["fov_classic_blue"]["isp_key"] == 14
    assert by_id["fov_classic_yellow"]["isp_key"] == 15
    assert by_id["duotone"]["isp_key"] == 24
    assert by_id["monochrome"]["isp_key"] == 1
    assert by_id["off"]["isp_key"] == 36

    # Verify structural characteristics of key modes
    off = by_id["off"]
    assert off["summary"]["m1_eq_m2"] is True
    assert off["hw"]["m2"] == [512, 0, 0, 512, 0, 0, 512, 0, 0]
    assert off["summary"]["fp_l_issues"] == []

    mono = by_id["monochrome"]
    assert mono["summary"]["m1_eq_m2"] is True
    assert mono["summary"]["ceq_sat_range"] == [0.0, 0.0]
    assert mono["summary"]["fp_l_issues"] == []

    tao = by_id["teal_orange"]
    assert tao["summary"]["m1_eq_m2"] is False
    assert tao["summary"]["ceq_org_standard"] is False
    assert tao["summary"]["ceq_org_sat_base"] == 1024
    assert tao["summary"]["fp_l_issues"] == []

    wg = by_id["warm_gold"]
    assert wg["summary"]["three_channel_curve"] is True
    assert wg["summary"]["m1_eq_m2"] is False

    duo = by_id["duotone"]
    assert duo["summary"]["three_channel_curve"] is True
    assert duo["summary"]["m1_eq_m2"] is True

    # Every mode (plus all 36 ISP keys) must yield valid hw and finite code_rgb output
    rng = np.random.default_rng(123)
    xs = rng.random((32, 3), dtype=np.float64)

    all_keys = SM.extract_all_isp_keys(main_path.read_bytes(), data_path.read_bytes())
    assert len(all_keys) == 36

    for entry in modes + all_keys:
        hw = entry["hw"]
        assert hw["shift"] == 0
        assert len(hw["m2"]) == 9 and len(hw["m1"]) == 9
        assert hw["tone"].shape == (3, K.NTONE)
        assert len(hw["ycmat"]) == 7
        assert sum(hw["ycmat"][:3]) == 4096
        assert [len(p) for p in hw["ceq"]] == [24, 24, 24]
        assert len(hw["ygam"]) == 18
        assert hw["knee"] is None

        pay = K.payload(hw)
        P, tone = K.params_from_payload(pay)
        rgb = isp_numpy.code_rgb(xs, P, tone)
        assert rgb.shape == xs.shape
        assert np.all(np.isfinite(rgb))


# ------------------------------------------------------------------ FastAPI
def test_api_stock_modes_list_and_detail_and_sd_export():
    if NC.find_main_image() is None or NC.find_data_image() is None:
        pytest.skip("fp L 3.02 MAIN/DATA firmware images not configured ($FPL_MAIN/$FPL_DATA)")
    res = client.get("/api/stock-modes")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert len(body["modes"]) == 16
    ids = {m["id"] for m in body["modes"]}
    assert {"standard", "teal_orange", "monochrome", "off"} <= ids

    detail_res = client.get("/api/stock-modes/teal_orange")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["isp_key"] == 10
    hw = detail["hw"]
    assert len(hw["m2"]) == 9 and len(hw["m1"]) == 9
    assert len(hw["ycmat"]) == 7 and len(hw["ygam"]) == 18
    assert [len(p) for p in hw["ceq"]] == [24, 24, 24]
    tone = np.frombuffer(base64.b64decode(hw["tone"]), "<u2")
    assert tone.size == 3 * K.NTONE

    # Tweak and export an unscored hardware preset ZIP directly from the loaded stock mode
    tweaked = dict(hw)
    tweaked["m2"] = list(hw["m2"])
    tweaked["m2"][0] = int(tweaked["m2"][0]) - 5
    sd = client.post(
        "/api/export-sd",
        json={
            "hw": tweaked,
            "chart": True,
            "cube_name": "fpl_teal_orange_mod",
            "isp_output": "rec709-gamma24",
            "require_score": False,
        },
    )
    assert sd.status_code == 200
    assert sd.headers["X-Scoring"] == "unscored"
    with zipfile.ZipFile(io.BytesIO(sd.content)) as zf:
        names = zf.namelist()
        assert not any(n.endswith(".JFT") for n in names)
        presets = [n for n in names if n.endswith(".hw.json")]
        assert len(presets) == 1
        preset = json.loads(zf.read(presets[0]))
        assert preset["scoring"] == "unscored"
        assert preset["fp_l_issues"] == []

    assert client.get("/api/stock-modes/nonexistent_mode").status_code == 404


def test_api_stock_modes_when_firmware_missing(monkeypatch):
    monkeypatch.setattr(SM, "load_stock_modes", lambda: None)
    res = client.get("/api/stock-modes")
    assert res.status_code == 200
    assert res.json() == {"available": False, "modes": []}
    assert client.get("/api/stock-modes/standard").status_code == 409


# ------------------------------------------------------------------ Browser E2E
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_browser_stock_mode_load_and_split_compare():
    if NC.find_main_image() is None or NC.find_data_image() is None:
        pytest.skip("fp L 3.02 MAIN/DATA firmware images not configured ($FPL_MAIN/$FPL_DATA)")
    playwright = pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/tmp/pw-browsers")
    launch_args = [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--disable-gpu-sandbox",
        "--no-sandbox",
        "--no-proxy-server",
    ]
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "server", "--port", str(port)],
        cwd=str(ROOT),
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
            page.wait_for_function(
                "() => !document.getElementById('stockModeSelect').disabled && "
                "document.getElementById('stockModeSelect').options.length === 16",
                timeout=20000,
            )

            # Switch to ColorChecker 24 chart (default initial pattern is now Master Stress Chart)
            page.click('#testSegmented button[data-test="chart"]')
            page.wait_for_function("() => window.__sigma.state().width === 576 && window.__sigma.state().height === 384", timeout=10000)

            # 1. Select Monochrome as compare baseline while current HW is neutral
            page.select_option("#stockModeSelect", "monochrome")
            assert "Key 1" in page.inner_text("#stockModeSummary")
            page.click("#stockCompareBtn")
            page.wait_for_function(
                "() => document.getElementById('badge').textContent.includes('左侧: 原厂 Monochrome | 右侧: 当前 LUT')",
                timeout=15000,
            )
            assert "分屏 原厂 | 当前" in page.inner_text('.views button[data-view="2"]')

            # Left half of split canvas should be desaturated (Monochrome), right half colored (neutral LUT on ColorChecker)
            canvas_b64 = page.evaluate("""() => document.getElementById('view').toDataURL('image/png')""")
            from PIL import Image
            img = np.asarray(Image.open(io.BytesIO(base64.b64decode(canvas_b64.split(",", 1)[1]))))
            # Check patch row 0, col 0 (left side = brown patch in Monochrome -> R≈G≈B) vs col 5 (right side = cyan patch -> B>>R)
            left_px = img[48, 48, :3].astype(int)
            right_px = img[48, img.shape[1] - 48, :3].astype(int)
            assert np.max(np.abs(left_px - left_px.mean())) <= 2, f"left should be monochrome, got {left_px}"
            assert int(right_px[2]) - int(right_px[0]) > 40, f"right should be colored cyan, got {right_px}"

            # 2. Load Teal & Orange into editor and verify state updates
            page.select_option("#stockModeSelect", "teal_orange")
            page.click("#stockLoadBtn")
            page.wait_for_function(
                "() => window.__sigma.hwSummary().m2[0] === 767",
                timeout=15000,
            )
            summary = page.evaluate("() => window.__sigma.hwSummary()")
            assert summary["m2"][0] == 767 and summary["m1"][0] == 512

            # 3. Toggle compare off on Monochrome
            page.select_option("#stockModeSelect", "monochrome")
            page.click("#stockCompareBtn")
            page.wait_for_function(
                "() => !document.getElementById('badge').textContent.includes('左侧: 原厂')",
                timeout=15000,
            )
            assert "分屏 Original | ISP" in page.inner_text('.views button[data-view="2"]')
            assert console_errors == []
            context.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
