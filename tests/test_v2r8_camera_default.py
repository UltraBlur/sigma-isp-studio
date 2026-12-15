"""Round-8 — the page's default delivery must be a camera-usable package.

Two root causes are pinned here:

* ``camera-linear`` was relabelled ``rec709/gamma24`` for the camera, but the
  camera menu expresses it exactly as **Rec.709 + Linear** (no curve, no
  matrix), which is the same transform the Studio calls ``camera-linear``.
* the page defaulted to ``srgb-g22``, which can only ever produce a ``studio/``
  package; the camera contract is Rec.709 / Gamma 2.4.

The fix: label Camera Linear as ``rec709/linear``, treat it as equivalent to
``linear-709`` when scoring, and default the page's source/fit output to
``rec709-gamma24`` so "导出交付包" yields ``fpSup/`` + a CAM1 JFT.
"""

import io
import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from core import cube_io, isp_params as K, jft_codec, paths, synth
from fitter import benchmarks, cli, exporting, sampler


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def test_camera_linear_is_the_camera_menu_s_rec709_linear():
    assert cli._fpsup_defaults_for_input_space("camera-linear") == ("rec709", "linear", None)
    # the enum pair really exists and maps to the Linear gamma slot
    assert jft_codec.map_camera_enums("rec709", "linear", "standard", "unit") == (6, 3, 0, False)
    # and it is numerically the same input transform the fit used
    xs = np.array([[0.18, 0.18, 0.18], [0.6, 0.3, 0.1], [1.0, 0.9, 0.8]])
    for matrix in ("off", "standard"):
        a = sampler.cube_input(xs, "camera-linear", matrix)
        b = sampler.cube_input(xs, "linear-709", matrix)
        assert np.abs(a - b).max() < 1e-5
    assert exporting._same_input_space("camera-linear", "linear-709")
    assert not exporting._same_input_space("camera-linear", "rec709-gamma24")
    # a re-imported export reads back as linear-709, not as some 2.4 space
    raw = (b"# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA linear\n"
           b"# FPSUP_COLOR_MATRIX standard\n# FPSUP_INPUT_RANGE unit\n"
           + benchmarks.make("identity").to_text().encode())
    assert sampler.default_input_space(cube_io.Cube.parse(raw)) == "linear-709"


def test_default_page_flow_produces_a_camera_package():
    """Fit camera-linear at 2.4 and export exactly what the page now sends."""
    import torch
    torch.set_num_threads(1)
    client = _client()
    raw = benchmarks.make("film").to_text().encode()
    token = client.post("/api/cube", files={
        "file": ("film.cube", raw, "text/plain")}).json()["token"]
    fit = client.post("/api/fit", json={
        "cube_token": token, "input_space": "camera-linear", "color_matrix": "standard",
        "profile": "balanced", "seed": 302, "objective_version": "v2",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
        "input_range": "unit", "adam": 150, "lbfgs": 40})
    assert fit.status_code == 200, fit.text
    res = client.post("/api/export-sd", json={
        "hw": fit.json()["hw"], "chart": True, "cube_token": token, "cube_name": "film",
        "input_space": "rec709", "input_gamma": "linear", "color_matrix": "standard",
        "input_range": "unit", "override_metadata": True,
        "source_input_space": "camera-linear", "source_color_matrix": "standard",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
        "fit_input_range": "unit", "package": "auto"})
    assert res.status_code == 200, res.text
    assert res.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert any(n.startswith("fpSup/LUT/") for n in names)
        cube = zf.read(next(n for n in names if n.startswith("fpSup/LUT/") and n.endswith(".cube")))
        jft_name = next(n for n in names if n.startswith("fpSup/LUTDATA/"))
        jft = zf.read(jft_name)
        manifest = json.loads(zf.read("manifest.json"))
    tags = cube_io.Cube.parse(cube).metadata
    assert tags["input_space"] == "rec709" and tags["input_gamma"] == "linear"
    parsed = jft_codec.decode(jft)
    # color 6 (Rec.709), gamma 3 (Linear), 100 %, standard matrix
    assert parsed["key"][1:] == (6, 3, 100, 0)
    assert parsed["axis"] == 1 and parsed["jfit_version"] == 8
    assert manifest["binding_equivalent"] is True
    assert manifest["delivered_transform"]["input_space"] == "linear-709"
    # the identity the camera derives from the shipped cube names this cache
    sha = jft_codec.camera_identity("film.cube", len(cube))
    assert jft_name.endswith("/") is False
    assert parsed["key"][0] == sha[:8]
    assert jft_name.endswith(f"{sha[4:8].hex()}{sha[20:24].hex()}.JFT")
    # and the fp L importer still accepts it
    with __import__("tempfile").TemporaryDirectory() as tmp:
        p = paths.STUDIO / ".cache"
        p.mkdir(exist_ok=True)
        src = p / "r8_check.JFT"
        src.write_bytes(jft)
        out = p / "r8_out"
        res2 = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(src), str(out)],
                              capture_output=True, text=True)
        assert res2.returncode == 0, res2.stderr
        src.unlink(missing_ok=True)
        for f in out.glob("*"):
            f.unlink()
        out.rmdir()


def test_web_defaults_are_camera_ready():
    html = (paths.STUDIO / "web" / "index.html").read_text()
    js = (paths.STUDIO / "web" / "app.js").read_text()
    # the source default is the camera target; the delivery target is fixed
    assert html.count('<option value="rec709-gamma24" selected>') == 1
    assert 'id="ispOutput"' not in html
    assert "Rec.709 / Gamma 2.4（固定）" in html
    assert 'state.ispOutput = "rec709-gamma24"' in js
    # Camera Linear is exported as Rec.709 + Linear
    assert 'input_gamma: isNative ? "linear" : gamma' in js
    # an undeclared author output must not drag the page back to 2.2
    assert 'info.source_output_declared !== false' in js
    assert "Rec.709 / Linear" in js
    # the preview always promises fpSup/ with no studio/ fallback
    preview = js.split("function updateExportPathPreview", 1)[1].split("\n}", 1)[0]
    assert "fpSup/LUT/" in preview and "fpSup/LUTDATA/" in preview and "studio/" not in preview


def test_missing_matrix_and_range_tags_are_written_for_the_camera():
    """A cube with space+gamma but no matrix/range must not rely on camera defaults."""
    base = (b"# FPSUP_INPUT_COLOR_SPACE p3-d65\n# FPSUP_INPUT_GAMMA gamma26\n"
            + benchmarks.make("identity").to_text().encode())
    out, meta = cube_io.ensure_fpsup_comments(
        base, title="t", color_matrix="standard", input_range="unit")
    parsed = cube_io.Cube.parse(out)
    assert parsed.metadata["color_matrix"] == "standard"
    assert parsed.metadata["input_range"] == "unit"
    assert meta["matrix"] == 0 and meta["input_range"] == "unit"
    # the fp reading is now explicit 0-1, not the camera's default fp latitude
    assert cube_io.fp_applies(out) is False
    # a fully tagged file is still passed through byte-for-byte
    full = base.replace(
        b"LUT_3D_SIZE",
        b"# FPSUP_COLOR_MATRIX standard\n# FPSUP_INPUT_RANGE unit\nLUT_3D_SIZE", 1)
    out2, meta2 = cube_io.ensure_fpsup_comments(
        full, title="t", color_matrix="standard", input_range="unit")
    assert out2 == full and meta2["modified"] is False
