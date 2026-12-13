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
    """R3: untagged identity -> delivered rec709/gamma24/off must drive the header."""
    cube_path = tmp_path / "id.cube"
    cube_path.write_bytes(_identity_bytes())
    hw, payload = _ident_hw_payload()
    jft = tmp_path / "look.JFT"
    jft.write_bytes(jft_codec.encode(payload, (bytes.fromhex("11" * 8), 3, 2, 100, 0)))
    out = tmp_path / "SD"
    assert cli.main(["export-sd", str(jft), "--cube", str(cube_path), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "package     studio" in text and "binding_equivalent=False" in text
    produced = next((out / "studio").glob("*.JFT"))
    parsed = jft_codec.decode(produced.read_bytes())
    # the acceptance reference for rec709-gamma24/off delivered scoring
    assert parsed["stats"] == pytest.approx((30.58, 36.60, 41.38), abs=0.011)
    assert not (out / "fpSup" / "LUT").exists()


def test_studio_package_cube_round_trips_through_the_studio_parser(tmp_path):
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    hw = client.post("/api/fit", json={
        "cube_token": token, "adam": 2, "lbfgs": 0}).json()["hw"]
    res = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "id.cube",
        "source_output": "rec709-gamma24", "isp_output": "srgb-g22",
        "override_metadata": True})
    assert res.status_code == 200
    assert res.headers["X-Package"] == "studio"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        cube_name = next(n for n in names if n.endswith(".cube"))
        cube_bytes = zf.read(cube_name)
        jft_name = next(n for n in names if n.endswith(".JFT"))
        manifest = json.loads(zf.read("manifest.json"))
    # Studio can re-read its own 2.2 output declaration
    again = client.post("/api/cube", files={"file": ("own.cube", cube_bytes, "text/plain")})
    assert again.status_code == 200, again.text
    parsed_cube = cube_io.Cube.parse(cube_bytes)
    assert parsed_cube.metadata["output_gamma"] == "gamma22"
    assert manifest["package"] == "studio" and manifest["camera_auto_rebuild"] is False
    assert manifest["binding_equivalent"] is False


def test_camera_package_is_refused_when_not_equivalent_and_offers_studio():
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
    assert detail["alternative"].startswith("package=studio")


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
    assert cli.main(["export-sd", str(jft), "--cube", str(cube_path), "--out", str(out)]) == 0
    shipped_cube = cube_io.Cube.parse((out / "studio" / "id.cube").read_bytes())
    produced = next((out / "studio").glob("*.JFT"))
    parsed = jft_codec.decode(produced.read_bytes())
    # independent target: shipped cube, delivered definition rec709/gamma24 ->
    # srgb-g22 (targets are read from the cube, not from evaluation.py)
    render = sampler.render_target(shipped_cube, checker.chart(), "rec709-gamma24", "off",
                                   source_output="srgb-g22", isp_output="srgb-g22")
    assert parsed["stats"] == pytest.approx((30.58, 36.60, 41.38), abs=0.011)
    first_target = parsed["chart"]["patches"][0]
    q = np.floor(np.clip(render.codes[24], 0, 1) * 255 + 0.5).astype(int)
    assert first_target == ((q[0] << 24) | (q[1] << 16) | (q[2] << 8) | 0xFF)
    assert parsed["chart"]["match"] == jft_codec.match_percent(
        parsed["stats"][0] / 1.0)  # header mean -> camera match rule (quantised)
