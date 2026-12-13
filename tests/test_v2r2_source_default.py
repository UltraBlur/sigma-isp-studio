"""Round-2 P1 R4 — a declared source output must drive the defaults."""

import pytest

from core import cube_io, isp_params as K, jft_codec, synth
from fitter import benchmarks, cli


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _tagged_cube():
    body = benchmarks.make("identity").to_text().encode()
    return (b"# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA gamma24\n"
            b"# FPSUP_OUTPUT_COLOR_SPACE rec709\n# FPSUP_OUTPUT_GAMMA gamma24\n"
            b"# FPSUP_COLOR_MATRIX standard\n# FPSUP_INPUT_RANGE unit\n" + body)


def test_api_fit_uses_the_declared_source_output_when_omitted():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("tagged.cube", _tagged_cube(), "text/plain")}).json()["token"]
    info = client.post("/api/fit", json={"cube_token": token, "adam": 2, "lbfgs": 0}).json()
    assert info["config"]["source_output"] == "rec709-gamma24"
    assert info["source_output"] == "rec709-gamma24"
    assert info["evaluation"]["transform"]["source_output"] == "rec709-gamma24"


def test_api_fit_prefers_an_explicit_override():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("tagged.cube", _tagged_cube(), "text/plain")}).json()["token"]
    info = client.post("/api/fit", json={"cube_token": token, "adam": 2, "lbfgs": 0,
                                         "source_output": "srgb-g22"}).json()
    assert info["config"]["source_output"] == "srgb-g22"


def test_cli_fit_uses_the_declared_source_output(tmp_path, capsys):
    path = tmp_path / "tagged.cube"
    path.write_bytes(_tagged_cube())
    out = tmp_path / "out"
    assert cli.main(["fit", str(path), "-o", str(out), "--adam", "2", "--lbfgs", "0"]) == 0
    text = capsys.readouterr().out
    assert "source rec709-gamma24" in text
    receipt = __import__("json").loads((out / "fit.json").read_text())
    assert receipt["source_output"] == "rec709-gamma24"


def test_preview_and_export_read_the_same_declared_source():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("tagged.cube", _tagged_cube(), "text/plain")}).json()["token"]
    import base64
    import numpy as np
    xs = np.full((2, 2, 3), 0.5, np.float32)
    body = {"cube_token": token, "image_b64": base64.b64encode(xs.tobytes()).decode(),
            "width": 2, "height": 2, "input_space": "camera-linear",
            "color_matrix": "standard"}
    res = client.post("/api/cube/preview", json=body)
    assert res.status_code == 200
    assert res.headers["X-Source-Output"] == "rec709-gamma24"
