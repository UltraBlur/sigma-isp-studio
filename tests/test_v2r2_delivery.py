"""Round-2 P0 — R1 package round-trip and R3 delivered-transform scoring."""

import base64
import io
import json
import zipfile

import numpy as np
import pytest

from core import cube_io, isp_params as K, jft_codec, synth
from fitter import benchmarks, cli


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _identity_bytes():
    return benchmarks.make("identity").to_text().encode()


def _ident_hw_payload():
    hw = synth.identity_hardware()
    return hw, K.payload(hw)


def test_cli_rescores_against_the_delivered_definition(tmp_path, capsys):
    """R3: untagged identity -> mismatched definition is refused; matching 2.4 definition exports to fpSup/."""
    cube_path = tmp_path / "id.cube"
    cube_path.write_bytes(_identity_bytes())
    _, payload = _ident_hw_payload()
    jft = tmp_path / "look.JFT"
    jft.write_bytes(jft_codec.encode(payload, (bytes.fromhex("11" * 8), 3, 2, 100, 0)))
    out_refused = tmp_path / "SD_REFUSED"
    assert cli.main(["export-sd", str(jft), "--cube", str(cube_path), "--out", str(out_refused)]) == 1
    assert "refusing camera package" in capsys.readouterr().err
    assert not (out_refused / "studio").exists()
    assert not (out_refused / "fpSup").exists()

    out = tmp_path / "SD"
    assert cli.main(["export-sd", str(jft), "--cube", str(cube_path), "--out", str(out),
                     "--color-matrix", "off", "--source-input-space", "rec709-gamma24",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24"]) == 0
    text = capsys.readouterr().out
    assert "package     camera" in text and "binding_equivalent=True" in text
    produced = next((out / "fpSup" / "LUTDATA").glob("*.JFT"))
    parsed = jft_codec.decode(produced.read_bytes())
    # the acceptance reference for rec709-gamma24/off delivered scoring
    assert parsed["stats"] == pytest.approx((30.58, 36.60, 41.38), abs=0.011)
    assert (out / "fpSup" / "LUT" / "id.cube").is_file()
    assert not (out / "studio").exists()


def test_camera_package_cube_round_trips_and_studio_package_is_rejected(tmp_path):
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    hw = client.post("/api/fit", json={
        "cube_token": token, "adam": 2, "lbfgs": 0,
        "input_space": "rec709-gamma24", "color_matrix": "off",
        "source_output": "srgb-g22", "isp_output": "rec709-gamma24"}).json()["hw"]
    # 2.2 delivery is explicitly refused (no studio/ fallback)
    refused = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "id.cube",
        "input_space": "rec709", "input_gamma": "gamma24", "color_matrix": "off",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "srgb-g22"})
    assert refused.status_code == 409
    # explicit studio package option is no longer accepted
    invalid_pkg = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "id.cube",
        "package": "studio"})
    assert invalid_pkg.status_code == 422

    res = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "id.cube",
        "input_space": "rec709", "input_gamma": "gamma24", "color_matrix": "off",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "srgb-g22", "isp_output": "rec709-gamma24",
        "override_metadata": True})
    assert res.status_code == 200
    assert res.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        cube_name = next(n for n in names if n.endswith(".cube"))
        cube_bytes = zf.read(cube_name)
        manifest = json.loads(zf.read("manifest.json"))
    again = client.post("/api/cube", files={"file": ("own.cube", cube_bytes, "text/plain")})
    assert again.status_code == 200, again.text
    parsed_cube = cube_io.Cube.parse(cube_bytes)
    assert parsed_cube.metadata["output_gamma"] == "gamma24"
    assert manifest["package"] == "camera" and manifest["camera_auto_rebuild"] is True
    assert manifest["binding_equivalent"] is True


def test_camera_package_is_refused_when_not_equivalent():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    hw = client.post("/api/fit", json={"cube_token": token, "adam": 2, "lbfgs": 0}).json()["hw"]
    res = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "id.cube",
        "isp_output": "srgb-g22", "package": "camera"})
    assert res.status_code == 409
    detail = res.json()["detail"]
    assert "camera auto-rebuild" in detail["error"]
    assert "alternative" not in detail


def test_camera_package_works_for_an_equivalent_24_definition():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    hw = client.post("/api/fit", json={
        "cube_token": token, "adam": 2, "lbfgs": 0,
        "input_space": "rec709-gamma24", "color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24"}).json()["hw"]
    res = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "cam.cube",
        "input_space": "rec709", "input_gamma": "gamma24", "color_matrix": "off",
        "input_range": "unit", "source_output": "rec709-gamma24",
        "isp_output": "rec709-gamma24", "package": "camera",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off"})
    assert res.status_code == 200
    assert res.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        assert any(n.startswith("fpSup/LUT/") for n in zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
        decoded = jft_codec.decode(zf.read(next(n for n in zf.namelist() if n.endswith(".JFT"))))
    assert manifest["camera_auto_rebuild"] is True
    assert manifest["binding_equivalent"] is True
    # delivered and requested protocol scores agree because the definitions match
    assert decoded["stats"] == pytest.approx(
        (manifest["protocol"]["de76_mean"], manifest["protocol"]["de76_p95"],
         manifest["protocol"]["de76_max"]), abs=0.011)


def test_cli_delivered_header_and_jfc1_are_independently_reproducible(tmp_path):
    """R3: re-parse the ZIP and recompute the target codes without evaluation.py."""
    import numpy as np
    from core import checker
    from fitter import sampler

    cube_path = tmp_path / "id.cube"
    cube_path.write_bytes(_identity_bytes())
    _, payload = _ident_hw_payload()
    jft = tmp_path / "look.JFT"
    jft.write_bytes(jft_codec.encode(payload, (bytes.fromhex("11" * 8), 3, 2, 100, 0)))
    out = tmp_path / "SD"
    assert cli.main(["export-sd", str(jft), "--cube", str(cube_path), "--out", str(out),
                     "--color-matrix", "off", "--source-input-space", "rec709-gamma24",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24"]) == 0
    shipped_cube = cube_io.Cube.parse((out / "fpSup" / "LUT" / "id.cube").read_bytes())
    produced = next((out / "fpSup" / "LUTDATA").glob("*.JFT"))
    parsed = jft_codec.decode(produced.read_bytes())
    # independent target: shipped cube, delivered definition rec709/gamma24 ->
    # rec709-gamma24 (targets are read from the cube, not from evaluation.py)
    render = sampler.render_target(shipped_cube, checker.chart(), "rec709-gamma24", "off",
                                   source_output="rec709-gamma24", isp_output="rec709-gamma24")
    assert parsed["stats"] == pytest.approx((30.58, 36.60, 41.38), abs=0.011)
    first_target = parsed["chart"]["patches"][0]
    q = np.floor(np.clip(render.codes[24], 0, 1) * 255 + 0.5).astype(int)
    assert first_target == ((q[0] << 24) | (q[1] << 16) | (q[2] << 8) | 0xFF)
    assert parsed["chart"]["match"] == jft_codec.match_percent(
        parsed["stats"][0] / 1.0)  # header mean -> camera match rule (quantised)
