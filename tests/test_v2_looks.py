"""Acceptance B3 — saved Looks keep a verifiable source; no zero-stat JFT."""

import io
import json
import zipfile

import numpy as np
import pytest

from core import jft_codec
from fitter import benchmarks


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _cube_bytes(name):
    c = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {c.size3d}"]
    for b in range(c.size3d):
        for g in range(c.size3d):
            for r in range(c.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in c.lut3d[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def _fit_hw(client, token):
    res = client.post("/api/fit", json={"cube_token": token, "adam": 3, "lbfgs": 0})
    assert res.status_code == 200
    return res.json()["hw"]


def test_look_with_source_is_saved_privately_and_rescored(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    client = _client()
    raw = _cube_bytes("film")
    token = client.post("/api/cube", files={"file": ("film.cube", raw, "text/plain")}).json()["token"]
    hw = _fit_hw(client, token)
    saved = client.post("/api/looks", json={
        "name": "with source", "hw": hw, "source": "cube-fit",
        "source_cube_name": "film.cube", "source_cube_token": token,
        "color_mgmt": {"input_space": "rec709", "input_gamma": "gamma24",
                       "color_matrix": "standard", "input_range": "unit"}})
    assert saved.status_code == 200
    look = saved.json()
    assert look["source_cube_sha256"]
    listed = client.get("/api/looks").json()["looks"]
    entry = next(x for x in listed if x["id"] == look["id"])
    assert entry["summary"]["has_source"] is True
    # bytes are stored privately, not in the API payload
    assert "source_cube_file" in look and "source_cube_b64" not in json.dumps(look)
    src = tmp_path / "looks" / look["source_cube_file"]
    assert src.is_file() and src.read_bytes() == raw


def test_batch_export_scores_sourced_look_and_never_writes_zero_jft(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    client = _client()
    raw = _cube_bytes("film")
    token = client.post("/api/cube", files={"file": ("film.cube", raw, "text/plain")}).json()["token"]
    hw = _fit_hw(client, token)
    saved = client.post("/api/looks", json={
        "name": "sourced", "hw": hw, "source": "cube-fit",
        "source_cube_name": "film.cube", "source_cube_token": token,
        "source_config": {"input_space": "rec709-gamma24", "color_matrix": "standard",
                          "source_output": "srgb-g22", "isp_output": "rec709-gamma24"},
        "color_mgmt": {"input_space": "rec709", "input_gamma": "gamma24",
                       "color_matrix": "standard", "input_range": "unit"}}).json()
    assert saved["source_config"]["source_output"] == "srgb-g22"
    assert client.get(f"/api/looks/{saved['id']}").json()["source_config"]["isp_output"] == "rec709-gamma24"
    # an unsourced look: hardware preset only
    client.post("/api/looks", json={"name": "manual", "hw": hw, "source": "manual"})
    res = client.post("/api/looks/export-sd")
    assert res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert not any("/studio/" in n for n in names)
        manifest = json.loads(zf.read(next(n for n in names if n.endswith("manifest.json"))))
        jfts = [n for n in names if n.endswith(".JFT")]
        presets = [n for n in names if n.endswith(".hw.json")]
        assert len(jfts) == 1 and len(presets) == 1
        parsed = jft_codec.decode(zf.read(jfts[0]))
        assert parsed["chart"] is not None
        assert parsed["stats"][0] > 0
        by_name = {entry["name"]: entry for entry in manifest["looks"]}
        assert by_name["sourced"]["scoring"] == "scored"
        assert by_name["sourced"]["package"] == "camera"
        assert by_name["manual"]["scoring"] == "unscored"
        assert by_name["manual"]["kind"] == "hardware_preset"
        # the companion cube must be independently re-readable by the Studio
        cube_name = next(n for n in names if n.endswith(".cube"))
        again = client.post("/api/cube", files={
            "file": ("batch.cube", zf.read(cube_name), "text/plain")})
        assert again.status_code == 200, again.text


def test_unscored_web_export_returns_a_hardware_preset_not_a_zero_jft():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _cube_bytes("identity"), "text/plain")}).json()["token"]
    hw = _fit_hw(client, token)
    res = client.post("/api/export", json={"hw": hw, "chart": True, "require_score": False})
    assert res.status_code == 200
    info = res.json()
    assert info["scoring"] == "unscored"
    assert "jft" not in info
    assert info["preset"]["scoring"] == "unscored"
    assert "warning" in info["preset"]


def test_batch_export_defaults_legacy_look_without_isp_output_to_camera(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    client = _client()
    raw = _cube_bytes("film")
    token = client.post("/api/cube", files={"file": ("film.cube", raw, "text/plain")}).json()["token"]
    hw = _fit_hw(client, token)
    saved = client.post("/api/looks", json={
        "name": "legacy look", "hw": hw, "source": "cube-fit",
        "source_cube_name": "film.cube", "source_cube_token": token,
        "source_config": {"input_space": "rec709-gamma24", "color_matrix": "standard"},
        "color_mgmt": {"input_space": "rec709", "input_gamma": "gamma24",
                       "color_matrix": "standard", "input_range": "unit"}})
    assert saved.status_code == 200
    res = client.post("/api/looks/export-sd")
    assert res.status_code == 200, res.text
    assert res.headers["X-Export-Camera"] == "1"
    assert "X-Export-Studio" not in res.headers
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read(next(n for n in names if n.endswith("manifest.json"))))
        assert manifest["looks"][0]["package"] == "camera"
        assert any("/fpSup/LUT/" in n for n in names)
        assert any("/fpSup/LUTDATA/" in n for n in names)


def test_batch_export_camera_linear_and_override_metadata_stay_in_fpsup(tmp_path, monkeypatch):
    """camera-linear maps to rec709/linear (gamma=3), and override_metadata=True replaces stale tags."""
    from core import jft_codec
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    client = _client()
    # Stale FPSUP tags on the source cube (wrong space/gamma/matrix)
    stale = (b"# FPSUP_INPUT_COLOR_SPACE p3-d65\n# FPSUP_INPUT_GAMMA gamma26\n"
             b"# FPSUP_COLOR_MATRIX off\n# FPSUP_INPUT_RANGE unit\n" + _cube_bytes("identity"))
    token = client.post("/api/cube", files={"file": ("lin.cube", stale, "text/plain")}).json()["token"]
    hw = _fit_hw(client, token)
    saved = client.post("/api/looks", json={
        "name": "cam lin", "hw": hw, "source": "cube-fit",
        "source_cube_name": "lin.cube", "source_cube_token": token,
        "source_config": {"input_space": "camera-linear", "color_matrix": "standard",
                          "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
                          "fit_input_range": "unit"},
        "color_mgmt": {"input_space": "camera-linear", "input_gamma": "gamma24",
                       "color_matrix": "standard", "input_range": "unit",
                       "override_metadata": True}})
    assert saved.status_code == 200
    res = client.post("/api/looks/export-sd")
    assert res.status_code == 200, res.text
    assert res.headers["X-Export-Camera"] == "1"
    assert "X-Export-Studio" not in res.headers
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert not any("/studio/" in n for n in names)
        jft_name = next(n for n in names if "/fpSup/LUTDATA/" in n and n.endswith(".JFT"))
        cube_name = next(n for n in names if "/fpSup/LUT/" in n and n.endswith(".cube"))
        parsed_jft = jft_codec.decode(zf.read(jft_name))
        # rec709=6, linear=3, amount=100, standard=0
        assert parsed_jft["key"][1:] == (6, 3, 100, 0)
        head = zf.read(cube_name)[:400].decode("utf-8")
        assert "# FPSUP_INPUT_COLOR_SPACE rec709" in head
        assert "# FPSUP_INPUT_GAMMA linear" in head
        assert "# FPSUP_COLOR_MATRIX standard" in head
