"""Acceptance A/C — the API must honour and echo source/isp output + config."""

import base64

import numpy as np
import pytest


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _cube_bytes(name):
    from fitter import benchmarks
    c = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {c.size3d}"]
    for b in range(c.size3d):
        for g in range(c.size3d):
            for r in range(c.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in c.lut3d[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def test_api_honours_isp_output_and_echoes_the_resolved_config():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("film.cube", _cube_bytes("film"), "text/plain")}).json()["token"]
    a = client.post("/api/fit", json={"cube_token": token, "adam": 3, "lbfgs": 0,
                                      "isp_output": "srgb-g22"})
    b = client.post("/api/fit", json={"cube_token": token, "adam": 3, "lbfgs": 0,
                                      "isp_output": "rec709-gamma24"})
    assert a.status_code == 200 and b.status_code == 200
    assert a.json()["config"]["isp_output"] == "srgb-g22"
    assert b.json()["config"]["isp_output"] == "rec709-gamma24"
    assert a.json()["isp_output"] == "srgb-g22"
    assert a.json()["evaluation"]["transform"]["isp_output"] == "srgb-g22"
    assert a.json()["config_sha256"] != b.json()["config_sha256"]
    assert a.json()["hw"] != b.json()["hw"]


def test_api_rejects_unknown_outputs_instead_of_ignoring_them():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _cube_bytes("identity"), "text/plain")}).json()["token"]
    res = client.post("/api/fit", json={"cube_token": token, "isp_output": "gamma2.4"})
    assert res.status_code == 422
    assert "output encoding" in res.json()["detail"]


def test_api_fit_returns_profile_final_and_gate_data():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("twist.cube", _cube_bytes("hue-twist"), "text/plain")}).json()["token"]
    res = client.post("/api/fit", json={
        "cube_token": token, "profile": "balanced", "objective_version": "v2",
        "seed": 302, "adam": 3, "lbfgs": 0})
    assert res.status_code == 200
    info = res.json()
    assert info["profile"] == "balanced"
    assert info["profile_final"] in ("balanced", "legacy")
    assert info["config"]["objective_version"] == "v2"
    assert info["selection"]["selection"]["overlap"]["remaining"] == 0


def test_cube_preview_renders_in_the_requested_output_and_reports_it():
    client = _client()
    raw = _cube_bytes("identity")
    token = client.post("/api/cube", files={
        "file": ("id.cube", raw, "text/plain")}).token if False else \
        client.post("/api/cube", files={"file": ("id.cube", raw, "text/plain")}).json()["token"]
    import numpy as np
    xs = np.full((2, 2, 3), 0.5, np.float32)
    body = {"cube_token": token, "image_b64": __import__("base64").b64encode(
        np.ascontiguousarray(xs).tobytes()).decode(), "width": 2, "height": 2,
        "input_space": "camera-linear", "color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "srgb-g22"}
    res = client.post("/api/cube/preview", json=body)
    assert res.status_code == 200
    assert res.headers["X-Source-Output"] == "rec709-gamma24"
    assert res.headers["X-Isp-Output"] == "srgb-g22"
    pixels = np.frombuffer(res.content, np.float32).reshape(2, 2, 4)
    assert pixels[0, 0, 0] == pytest.approx(0.5 ** (2.4 / 2.2), abs=1e-6)


def test_uploaded_jft_reports_that_its_output_encoding_is_unknown():
    import base64
    from core import jft_codec, isp_params as K, synth
    client = _client()
    data = jft_codec.encode(K.payload(synth.identity_hardware()),
                            (bytes.fromhex("00" * 8), 6, 1, 100, 1))
    res = client.post("/api/jft", files={
        "file": ("x.JFT", data, "application/octet-stream")})
    assert res.status_code == 200
    info = res.json()
    assert info["output_encoding"] is None
    assert info["encoding_declared"] is False
    assert "not an output encoding" in info["encoding_note"]


def test_sd_export_bakes_the_companion_cube_to_the_target_encoding(tmp_path):
    import io
    import zipfile
    import numpy as np
    from core import cube_io
    from fitter import benchmarks
    client = _client()
    raw = _cube_bytes("identity")
    token = client.post("/api/cube", files={
        "file": ("id.cube", raw, "text/plain")}).json()["token"]
    hw = client.post("/api/fit", json={
        "cube_token": token, "adam": 2, "lbfgs": 0,
        "input_space": "rec709-gamma24", "color_matrix": "off",
        "source_output": "srgb-g22", "isp_output": "rec709-gamma24"}).json()["hw"]
    res = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "baked.cube",
        "input_space": "rec709", "input_gamma": "gamma24", "color_matrix": "off",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "srgb-g22", "isp_output": "rec709-gamma24",
        "override_metadata": True})
    assert res.status_code == 200, res.text
    assert res.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        shipped = cube_io.Cube.parse(zf.read("fpSup/LUT/baked.cube"))
        manifest = __import__("json").loads(zf.read("manifest.json"))
    probes = np.linspace(0.0, 1.0, 257)[:, None].repeat(3, axis=1)
    assert np.abs(shipped.apply(probes) - np.power(probes, 2.2 / 2.4)).max() <= 2e-3
    assert shipped.metadata.get("output_space") == "rec709"
    assert shipped.metadata.get("output_gamma") == "gamma24"
    assert manifest["transform"]["source_output"] == "srgb-g22"
    assert manifest["transform"]["isp_output"] == "rec709-gamma24"

    refused = client.post("/api/export-sd", json={
        "hw": hw, "chart": True, "cube_token": token, "cube_name": "baked.cube",
        "input_space": "rec709", "input_gamma": "gamma24", "color_matrix": "off",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "srgb-g22",
        "override_metadata": True})
    assert refused.status_code == 409
