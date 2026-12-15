"""M7.1/M7.4 — one evaluation on every export surface.

The same source LUT, input transform and payload must produce the same header
statistics and the same JFC1 block through the CLI, ``/api/export`` and
``/api/export-sd``.  A mutation of any of them must change the numbers; a
missing target must produce nulls, not a 100 % self-score.
"""

import base64
import io
import json
import zipfile

import numpy as np
import pytest

from core import cube_io, isp_params as K, jft_codec, synth
from fitter import benchmarks, cli, evaluation
from server import app as server_app

def _cube_bytes(name: str) -> bytes:
    cube = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def _hw_json(hw):
    return server_app._hw_to_json(hw)


def test_cli_web_and_sd_agree_for_the_same_source_and_payload(tmp_path, capsys, monkeypatch):
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    raw = (b"# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA gamma24\n"
           b"# FPSUP_COLOR_MATRIX off\n# FPSUP_INPUT_RANGE unit\n" + _cube_bytes("film"))
    up = client.post("/api/cube", files={"file": ("film.cube", raw, "text/plain")})
    assert up.status_code == 200
    token = up.json()["token"]
    hw = synth.identity_hardware()
    hw_json = _hw_json(hw)
    ev = evaluation.evaluate_export(
        K.payload(hw), evaluation.EvaluationSource.from_cube(cube_io.Cube.parse(raw)),
        transform=evaluation.Transform("rec709-gamma24", "off",
                                       "rec709-gamma24", "rec709-gamma24"),
        include_chart=True)

    web = client.post("/api/export", json={
        "hw": hw_json, "chart": True, "cube_token": token,
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24"}).json()
    web_parsed = jft_codec.decode(base64.b64decode(web["jft"]))
    assert web["stats"] == pytest.approx(list(evaluation.header_stats(ev)), abs=1e-9)
    assert tuple(web_parsed["stats"]) == _header_quantised(ev)
    assert web_parsed["chart"] == ev.chart
    assert web["evaluation"]["target_status"] == "evaluated"

    sd = client.post("/api/export-sd", json={
        "hw": hw_json, "chart": True, "cube_token": token, "cube_name": "film.cube",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
        "input_space": "rec709", "input_gamma": "gamma24", "color_matrix": "off",
        "input_range": "unit"})
    assert sd.status_code == 200
    with zipfile.ZipFile(io.BytesIO(sd.content)) as zf:
        jft_name = next(n for n in zf.namelist() if n.endswith(".JFT"))
        sd_parsed = jft_codec.decode(zf.read(jft_name))
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["package"] == "camera"
    assert sd_parsed["chart"] == ev.chart
    assert tuple(sd_parsed["stats"]) == _header_quantised(ev)
    assert manifest["protocol"] == ev.protocol

    # the CLI re-export path (payload + chart already fixed) must agree too
    (tmp_path / "film.cube").write_bytes(raw)
    src = tmp_path / "in.JFT"
    payload = K.payload(hw)
    src.write_bytes(jft_codec.encode(payload, (bytes.fromhex(ev.source["source_sha256"][:16]), 3, 2, 100, 0),
                                     stats=evaluation.header_stats(ev), chart=ev.chart))
    assert cli.main(["export-sd", str(src), "--cube", str(tmp_path / "film.cube"),
                     "--out", str(tmp_path / "SD"),
                     "--source-output", "rec709-gamma24",
                     "--isp-output", "rec709-gamma24"]) == 0
    capsys.readouterr()
    cli_jft = next((tmp_path / "SD" / "fpSup" / "LUTDATA").glob("*.JFT"))
    cli_parsed = jft_codec.decode(cli_jft.read_bytes())
    assert cli_parsed["chart"] == ev.chart
    assert tuple(cli_parsed["stats"]) == _header_quantised(ev)


def _header_quantised(ev) -> tuple:
    return tuple(jft_codec.round_half_up(100 * v) / 100 for v in evaluation.header_stats(ev))


def sampler_space(cube_info: dict) -> str:
    return cube_info["input_space"]


def test_cli_fit_header_uses_the_protocol_not_the_training_stats(tmp_path, capsys):
    cube = benchmarks.make("s-curve")
    path = tmp_path / "s.cube"
    lines = ['TITLE "s"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    path.write_text("\n".join(lines) + "\n")
    out = tmp_path / "out"
    assert cli.main(["fit", str(path), "-o", str(out), "--adam", "5", "--lbfgs", "0"]) == 0
    text = capsys.readouterr().out
    assert "protocol" in text and "validation" in text and "training" in text
    receipt = json.loads((out / "fit.json").read_text())
    ev = receipt["evaluation"]
    parsed = jft_codec.decode((out / "s.JFT").read_bytes())
    expected = tuple(jft_codec.round_half_up(100 * v) / 100 for v in (
        ev["protocol"]["de76_mean"], ev["protocol"]["de76_p95"], ev["protocol"]["de76_max"]))
    assert tuple(parsed["stats"]) == expected
    # the training set and the protocol set are different metrics, never the same number
    assert receipt["stats"]["kind"] == "train"
    assert parsed["chart"]["match"] == ev["protocol"]["match"]


def test_web_export_refuses_an_unscored_export_and_labels_the_opt_in():
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    hw = _hw_json(synth.identity_hardware())
    refused = client.post("/api/export", json={"hw": hw, "chart": True})
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["target_status"] == "no_reference_lut" and "not evaluated" in detail["error"]
    allowed = client.post("/api/export", json={"hw": hw, "chart": True, "require_score": False})
    assert allowed.status_code == 200
    info = allowed.json()
    assert info["scoring"] == "unscored"
    assert info["evaluation"]["protocol"] is None
    # no zero-statistics JFT: the explicit path returns a hardware preset
    assert "jft" not in info
    assert info["preset"]["scoring"] == "unscored"
    assert info["preset"]["warning"]


def test_edited_table_changes_the_numbers_and_same_table_is_reproducible(tmp_path):
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    raw = _cube_bytes("hue-twist")
    token = client.post("/api/cube", files={"file": ("twist.cube", raw, "text/plain")}).json()["token"]
    hw = _hw_json(synth.identity_hardware())
    a = client.post("/api/export", json={"hw": hw, "chart": True, "cube_token": token}).json()
    b = client.post("/api/export", json={"hw": hw, "chart": True, "cube_token": token}).json()
    assert a["evaluation"]["payload_sha256"] == b["evaluation"]["payload_sha256"]
    assert a["stats"] == b["stats"]
    edited = dict(hw)
    edited["m2"] = list(hw["m2"])
    edited["m2"][0] += 8
    c = client.post("/api/export", json={"hw": edited, "chart": True, "cube_token": token}).json()
    assert c["evaluation"]["payload_sha256"] != a["evaluation"]["payload_sha256"]
    assert c["evaluation"]["protocol"]["de76_mean"] != a["evaluation"]["protocol"]["de76_mean"]


def test_unrelated_hardware_table_reports_a_real_error():
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    # strong cast LUT + a neutral table that is not its fit
    cube = benchmarks.make("saturated")
    raw = _cube_bytes("saturated")
    token = client.post("/api/cube", files={"file": ("sat.cube", raw, "text/plain")}).json()["token"]
    info = client.post("/api/export", json={
        "hw": _hw_json(synth.identity_hardware()), "chart": True, "cube_token": token}).json()
    assert info["evaluation"]["protocol"]["de76_mean"] > 0.5
    target = np.asarray(info["evaluation"]["per_sample"]["target_codes"])
    fit = np.asarray(info["evaluation"]["per_sample"]["fit_codes"])
    assert np.abs(target - fit).max() > 0.01
    assert info["evaluation"]["validation"]["de00_p99"] >= info["evaluation"]["validation"]["de00_p95"]


def test_api_rejects_adaptive_without_images_and_conflicting_samples():
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    raw = _cube_bytes("film")
    token = client.post("/api/cube", files={"file": ("film.cube", raw, "text/plain")}).json()["token"]
    res = client.post("/api/fit", json={"cube_token": token, "profile": "adaptive",
                                        "adam": 1, "lbfgs": 0})
    assert res.status_code == 422
    assert "requires at least one" in res.json()["detail"]
    conflict = client.post("/api/fit", json={"cube_token": token, "profile": "balanced",
                                             "samples": "chart", "sample_tokens": ["x"]})
    assert conflict.status_code == 422
    assert "either sample_tokens or samples" in conflict.json()["detail"]
