"""Round-5 P0 — the fp input range must change the target, the score and the package.

The reference for every number here is the upstream reader itself:
``fpSup/fpSup/lut/fp_range.py`` (``head_word`` / ``fp`` / ``finish``) plus the
upstream ``cube.Cube``.  ``fp_range.finish`` rewrites a plain 0..1 3D cube into
what the camera evaluates with "fp latitude" on: a 3D input range of the
gamma's ends, or (Linear) a 4096-point shaper.  A 0.5 grey therefore stops
being 0.5 — it becomes ``0.15025061…`` for Gamma 2.4.
"""

import contextlib
import io
import json
import sys
import zipfile

import numpy as np
import pytest

from core import checker, colorspace, cube_io, isp_numpy, isp_params as K, jft_codec, paths, synth
from fitter import benchmarks, cli, sampler


# ------------------------------------------------------------------ upstream
@contextlib.contextmanager
def _upstream():
    sys.path.insert(0, str(paths.FPSUP / "fpSup" / "lut"))
    try:
        import cube as upstream_cube
        import fp_range as upstream_fp
        yield upstream_cube, upstream_fp
    finally:
        sys.path.pop(0)


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _hw_to_json(obj):
    from server.app import _hw_to_json as convert
    return convert(obj)


def _hw_from_json(obj):
    from server.app import _hw_from_json as convert
    return convert(obj)


def _tagged(raw: bytes, tag: str) -> bytes:
    return raw.replace(b"LUT_3D_SIZE", f"# FPSUP_INPUT_RANGE {tag}\nLUT_3D_SIZE".encode(), 1)


def _identity_raw() -> bytes:
    return benchmarks.make("identity").to_text().encode()


def _one_d_plus_3d_raw() -> bytes:
    n = 5
    grid = np.linspace(0.0, 1.0, n)
    lut = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)[..., ::-1]
    # all headers precede the rows, as the upstream parser requires
    lines = ['TITLE "combo"', "# FPSUP_INPUT_RANGE fp", "LUT_1D_SIZE 3",
             f"LUT_3D_SIZE {n}", "0 0 0", "0.5 0.5 0.5", "1 1 1"]
    for b in range(n):
        for g in range(n):
            for r in range(n):
                lines.append(" ".join(f"{v:.6f}" for v in lut[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


# ------------------------------------------------------------- policy + cube
def test_fp_policy_follows_the_upstream_head_word():
    raw = _identity_raw()
    with _upstream() as (_, fp_range):
        assert fp_range.fp(fp_range.head_word(_tagged(raw, "fp")), 0) is True
        assert fp_range.fp(fp_range.head_word(_tagged(raw, "unit")), 0) is False

    plain = cube_io.fp_policy(_tagged(raw, "fp"))
    assert plain["applies"] is True and plain["plain"] is True
    assert cube_io.fp_policy(_tagged(raw, "unit"))["applies"] is False

    # a file with its own range or a 1D stage is read as written, never remapped
    own = _tagged(raw, "fp").replace(b"LUT_3D_SIZE",
                                     b"LUT_3D_INPUT_RANGE 0 2\nLUT_3D_SIZE", 1)
    assert cube_io.fp_policy(own)["applies"] is False
    assert cube_io.fp_policy(_one_d_plus_3d_raw())["applies"] is False


def test_fp_effective_cube_matches_upstream_finish_gamma24():
    raw = _tagged(_identity_raw(), "fp")
    cube = cube_io.Cube.parse(raw)
    effective, info = cube_io.effective_input_cube(cube, input_range="fp", gamma_key="gamma24")
    assert info["applied"] is True
    with _upstream() as (upstream_cube, fp_range):
        upstream = upstream_cube.Cube.parse(fp_range.finish(raw, "gamma24").encode())
    probes = np.array([[0.5, 0.5, 0.5], [0.1, 0.2, 0.3], [1.0, 1.0, 1.0],
                       [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    assert np.allclose(effective.apply(probes), upstream.apply(probes), atol=1e-10)
    # 0.5 grey is the acceptance's concrete value
    assert effective.apply(np.array([[0.5, 0.5, 0.5]]))[0][0] == pytest.approx(
        0.15025061344887822, abs=1e-12)
    # the raw cube and its evaluation copy are separate objects
    assert cube.apply(np.array([[0.5, 0.5, 0.5]]))[0][0] == pytest.approx(0.5)


def test_fp_effective_cube_linear_adds_the_upstream_shaper():
    raw = _tagged(_identity_raw(), "fp")
    effective, info = cube_io.effective_input_cube(
        cube_io.Cube.parse(raw), input_range="fp", gamma_key="linear")
    assert info["applied"] is True
    assert effective.size1d == 4096 and effective.size3d == 17
    assert effective.input_range_1d == pytest.approx((0.0, 16.0))
    with _upstream() as (upstream_cube, fp_range):
        upstream = upstream_cube.Cube.parse(fp_range.finish(raw, "linear").encode())
    probes = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [4.0, 4.0, 4.0],
                       [12.0, 8.0, 2.0], [16.0, 16.0, 16.0]])
    assert np.allclose(effective.apply(probes), upstream.apply(probes), atol=1e-10)


def test_non_plain_files_are_never_remapped():
    own = _tagged(_identity_raw().replace(b"DOMAIN_MAX 1 1 1", b"DOMAIN_MAX 2 2 2"), "fp")
    cube = cube_io.Cube.parse(own)
    effective, info = cube_io.effective_input_cube(cube, input_range="fp", gamma_key="gamma24")
    assert info["applied"] is False
    probes = np.array([[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]])
    assert np.allclose(effective.apply(probes), cube.apply(probes))

    combo = cube_io.Cube.parse(_one_d_plus_3d_raw())
    effective, info = cube_io.effective_input_cube(combo, input_range="fp", gamma_key="gamma24")
    assert info["applied"] is False
    assert np.allclose(effective.apply(probes), combo.apply(probes))


# -------------------------------------------------------------- server repro
def _fit_identity(client):
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_raw(), "text/plain")}).json()["token"]
    fit = client.post("/api/fit", json={
        "cube_token": token, "adam": 100, "lbfgs": 20,
        "input_space": "rec709-gamma24", "color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24"})
    assert fit.status_code == 200, fit.text
    return token, fit.json()


def _export(client, token, hw, input_range, *, package="auto", fit_input_range=None):
    body = {"hw": hw, "chart": True, "cube_token": token, "cube_name": "identity.cube",
            "input_space": "rec709", "input_gamma": "gamma24",
            "color_matrix": "off", "input_range": input_range,
            "override_metadata": True,
            "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
            "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
            "package": package}
    if fit_input_range is not None:
        body["fit_input_range"] = fit_input_range
    return client.post("/api/export-sd", json=body)


def test_fp_export_is_scored_against_the_camera_reading():
    """The acceptance repro: same fitted hw, unit and fp deliveries."""
    client = _client()
    token, fit = _fit_identity(client)
    hw = fit["hw"]
    payload = K.payload(_hw_from_json(hw))

    unit = _export(client, token, hw, "unit")
    assert unit.status_code == 200, unit.text
    assert unit.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(unit.content)) as zf:
        unit_cube = zf.read(next(n for n in zf.namelist() if n.endswith(".cube")))
        unit_jft = zf.read(next(n for n in zf.namelist() if n.endswith(".JFT")))
        assert not next(n for n in zf.namelist() if n.endswith(".JFT")).endswith("_fp.JFT")
    unit_stats = jft_codec.decode(unit_jft)["stats"]
    assert unit_stats[0] == pytest.approx(0.05, abs=0.02)
    assert jft_codec.match_percent(unit_stats[0]) == 99

    # Without fit_input_range="fp", an fp export is explicitly refused (no studio/ fallback)
    fp_refused = _export(client, token, hw, "fp")
    assert fp_refused.status_code == 409, fp_refused.text
    assert "fp" in json.dumps(fp_refused.json(), ensure_ascii=False).lower()

    fp = _export(client, token, hw, "fp", fit_input_range="fp")
    assert fp.status_code == 200, fp.text
    assert fp.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(fp.content)) as zf:
        names = zf.namelist()
        fp_cube = zf.read(next(n for n in names if n.endswith(".cube")))
        fp_name = next(n for n in names if n.endswith(".JFT"))
        manifest = json.loads(zf.read("manifest.json"))
    assert fp_name.endswith("_fp.JFT")
    assert any(n.startswith("fpSup/LUT/") for n in names)
    assert not any(n.startswith("studio/") for n in names)
    assert manifest["camera_auto_rebuild"] is True
    fp_stats = jft_codec.decode(zf_read(fp.content, fp_name))["stats"]

    # independent: the upstream reader applies fp_range.finish to the shipped bytes
    with _upstream() as (upstream_cube, fp_range):
        assert fp_range.fp(fp_range.head_word(fp_cube), 0) is True
        effective = upstream_cube.Cube.parse(fp_range.finish(fp_cube, "gamma24").encode())
        assert effective.apply(np.array([[0.5, 0.5, 0.5]]))[0][0] == pytest.approx(
            0.15025062, abs=1e-8)
    xs = checker.chart()
    code_in = sampler.cube_input(xs, "rec709-gamma24", "off")
    target = np.clip(effective.apply(code_in), 0, 1)
    fit_codes = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(payload)), 0, 1)
    de = np.sqrt(np.sum((isp_numpy.lab709(fit_codes) - isp_numpy.lab709(target)) ** 2, axis=-1))
    assert fp_stats[0] == pytest.approx(float(de.mean()), abs=0.011)
    assert float(de.mean()) == pytest.approx(46.58689, abs=0.01)
    assert fp_stats[0] == pytest.approx(46.59, abs=0.02)
    assert jft_codec.match_percent(float(de.mean())) == 0

    # an explicit camera request without matching fit_input_range is also refused
    refused = _export(client, token, hw, "fp", package="camera")
    assert refused.status_code == 409, refused.text
    assert "fp" in json.dumps(refused.json(), ensure_ascii=False).lower()


def zf_read(content: bytes, name: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        return zf.read(name)


def test_fit_with_fp_range_makes_the_delivery_honest():
    """A fit performed for fp latitude yields a camera-valid _fp delivery."""
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_raw(), "text/plain")}).json()["token"]
    fit = client.post("/api/fit", json={
        "cube_token": token, "adam": 100, "lbfgs": 50,
        "input_space": "rec709-gamma24", "color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
        "input_range": "fp"})
    assert fit.status_code == 200, fit.text
    body = fit.json()
    assert body["input_range"] == "fp"
    assert body["effective_input"]["applied"] is True
    # the fit is scored against the camera's reading, not the raw table
    assert body["stats"]["de00_mean"] < 0.2
    assert body["evaluation"]["protocol"]["de76_mean"] < 1.0

    res = _export(client, token, body["hw"], "fp", fit_input_range="fp")
    assert res.status_code == 200, res.text
    assert res.headers["X-Package"] == "camera"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert any(n.startswith("fpSup/LUT/") for n in names)
        assert next(n for n in names if n.endswith(".JFT")).endswith("_fp.JFT")
        manifest = json.loads(zf.read("manifest.json"))
        stats = jft_codec.decode(zf.read(next(n for n in names if n.endswith(".JFT"))))["stats"]
    assert manifest["delivered_transform"]["input_range"] == "fp"
    assert manifest["binding_equivalent"] is True
    # the shipped header is the fit's own protocol score, not a raw-table score
    assert stats[0] == pytest.approx(body["evaluation"]["protocol"]["de76_mean"], abs=0.011)
    assert stats[0] < 1.0


def test_a_fp_delivery_without_a_matching_fit_is_never_camera_valid():
    client = _client()
    token, fit = _fit_identity(client)
    # the fit is unit; the fp export claims a camera package -> refusal
    res = _export(client, token, fit["hw"], "fp", package="camera", fit_input_range="unit")
    assert res.status_code == 409
    # and an unknown fit range is treated the same way (no studio/ downgrade)
    res = _export(client, token, fit["hw"], "fp", package="auto")
    assert res.status_code == 409


# ------------------------------------------------------------------- CLI/Web
def test_cli_fit_and_export_carry_the_fp_range(tmp_path, capsys):
    path = tmp_path / "id.cube"
    path.write_bytes(_identity_raw())
    out = tmp_path / "out"
    code = cli.main(["fit", str(path), "-o", str(out), "--adam", "100", "--lbfgs", "20",
                     "--input-space", "rec709-gamma24", "--color-matrix", "off",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24",
                     "--input-range", "fp", "--export-sd", str(tmp_path / "SD")])
    assert code == 0, capsys.readouterr().err
    text = capsys.readouterr().out
    assert "package     camera" in text
    produced = list((tmp_path / "SD" / "fpSup" / "LUTDATA").glob("*.JFT"))
    assert len(produced) == 1 and produced[0].name.endswith("_fp.JFT")
    parsed = jft_codec.decode(produced[0].read_bytes())
    assert parsed["stats"][0] < 1.0
    receipt = json.loads((out / "fit.json").read_text())
    assert receipt["input_range"] == "fp"
    assert receipt["effective_input"]["applied"] is True


def test_cli_standalone_fp_export_is_refused_for_camera_without_a_fit_range(tmp_path, capsys):
    path = tmp_path / "id.cube"
    path.write_bytes(_identity_raw())
    hw = synth.identity_hardware()
    src = tmp_path / "look.JFT"
    src.write_bytes(jft_codec.encode(K.payload(hw), (bytes.fromhex("44" * 8), 3, 2, 100, 0)))
    code = cli.main(["export-sd", str(src), "--cube", str(path), "--out", str(tmp_path / "SD"),
                     "--input-space", "rec709", "--input-gamma", "gamma24",
                     "--color-matrix", "off", "--input-range", "fp",
                     "--source-input-space", "rec709-gamma24",
                     "--source-color-matrix", "off",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24",
                     "--package", "camera"])
    assert code == 1
    assert "fp" in capsys.readouterr().err.lower()
    assert not (tmp_path / "SD" / "fpSup").exists()


def test_web_sends_the_range_to_the_fit_and_invalidates_on_change():
    source = (paths.STUDIO / "web" / "app.js").read_text()
    assert "input_range: selectedFitInputRange()" in source
    assert "fit_input_range:" in source
    assert "function selectedFitInputRange" in source
    # changing the range must invalidate old fits/scores, not just the path text
    assert 'el("cubeInputRange").addEventListener("change"' in source
    block = source.split('el("cubeInputRange").addEventListener("change"', 1)[1].split("});", 1)[0]
    assert "invalidateEvaluation" in block or "invalidateFitSeq" in block


def test_shipped_bytes_stay_raw_while_the_score_uses_the_camera_copy():
    """The delivered file is never rewritten for fp; only the evaluation copy is."""
    client = _client()
    token, fit = _fit_identity(client)
    res = _export(client, token, fit["hw"], "fp", fit_input_range="fp")
    assert res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        raw = zf.read(next(n for n in zf.namelist() if n.endswith(".cube")))
    shipped = cube_io.Cube.parse(raw)
    assert shipped.apply(np.array([[0.5, 0.5, 0.5]]))[0][0] == pytest.approx(0.5)
    effective, info = cube_io.effective_input_cube(
        shipped, input_range="fp", gamma_key="gamma24")
    assert info["applied"] is True
    assert effective.apply(np.array([[0.5, 0.5, 0.5]]))[0][0] == pytest.approx(0.15025061, abs=1e-8)


def test_linear_fp_delivery_uses_the_upstream_shaper():
    """Linear + fp is a 4096-point shaper for scoring, and SD export refuses it explicitly."""
    import base64

    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_raw(), "text/plain")}).json()["token"]
    hw = _hw_to_json(synth.identity_hardware())
    body = {"hw": hw, "chart": True, "cube_token": token, "cube_name": "lin.cube",
            "input_space": "rec709", "input_gamma": "linear",
            "color_matrix": "off", "input_range": "fp", "override_metadata": True,
            "source_input_space": "linear-709", "source_color_matrix": "off",
            "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
            "package": "auto"}
    sd_res = client.post("/api/export-sd", json=body)
    assert sd_res.status_code == 409, sd_res.text

    # Standalone JFT export still scores using the upstream 4096-point shaper
    res = client.post("/api/export", json=body)
    assert res.status_code == 200, res.text
    stats = jft_codec.decode(base64.b64decode(res.json()["jft"]))["stats"]
    raw_tagged, _ = cube_io.ensure_fpsup_comments(
        _identity_raw(), title="lin", input_space="rec709", input_gamma="linear",
        color_matrix="off", input_range="fp", override_metadata=True)
    with _upstream() as (upstream_cube, fp_range):
        assert fp_range.fp(fp_range.head_word(raw_tagged), 0) is True
        effective = upstream_cube.Cube.parse(fp_range.finish(raw_tagged, "linear").encode())
    assert len(effective.table1d) == 4096
    xs = checker.chart()
    code_in = sampler.cube_input(xs, "linear-709", "off")
    target = np.clip(effective.apply(code_in), 0, 1)
    fit_codes = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(K.payload(_hw_from_json(hw)))), 0, 1)
    de = np.sqrt(np.sum((isp_numpy.lab709(fit_codes) - isp_numpy.lab709(target)) ** 2, axis=-1))
    assert stats[0] == pytest.approx(float(de.mean()), abs=0.011)


def test_non_plain_cubes_deliver_identically_for_unit_and_fp():
    """A file with its own range or 1D stage is read as written: fp is a no-op."""
    client = _client()
    combo = _one_d_plus_3d_raw().replace(b"# FPSUP_INPUT_RANGE fp\n", b"")
    token = client.post("/api/cube", files={
        "file": ("combo.cube", combo, "text/plain")}).json()["token"]
    hw = _hw_to_json(synth.identity_hardware())
    bodies = []
    for rng in ("unit", "fp"):
        bodies.append(client.post("/api/export-sd", json={
            "hw": hw, "chart": True, "cube_token": token, "cube_name": "combo.cube",
            "input_space": "rec709", "input_gamma": "gamma24",
            "color_matrix": "off", "input_range": rng, "override_metadata": True,
            "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
            "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24"}))
    unit, fp = bodies
    assert unit.status_code == 200 and fp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(unit.content)) as a, \
            zipfile.ZipFile(io.BytesIO(fp.content)) as b:
        ua = a.namelist(), a.read(next(n for n in a.namelist() if n.endswith(".JFT")))
        fb = b.namelist(), b.read(next(n for n in b.namelist() if n.endswith(".JFT")))
    # both are read as written: same header, no fp remap, no _fp cache name
    assert jft_codec.decode(ua[1])["stats"] == jft_codec.decode(fb[1])["stats"]
    assert not any(n.endswith("_fp.JFT") for n in ua[0] + fb[0])
    assert cube_io.fp_policy(combo)["applies"] is False


def test_linear_fp_is_never_a_camera_package():
    """The wide (8x) axis is rejected by the fp L .JFT importer."""
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_raw(), "text/plain")}).json()["token"]
    hw = _hw_to_json(synth.identity_hardware())
    body = {"hw": hw, "chart": True, "cube_token": token, "cube_name": "lin.cube",
            "input_space": "rec709", "input_gamma": "linear",
            "color_matrix": "off", "input_range": "fp", "override_metadata": True,
            "source_input_space": "linear-709", "source_color_matrix": "off",
            "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
            "package": "camera", "fit_input_range": "fp"}
    res = client.post("/api/export-sd", json=body)
    assert res.status_code == 409, res.text
    detail = json.dumps(res.json(), ensure_ascii=False).lower()
    assert "wide" in detail and "axis" in detail


@pytest.mark.parametrize("fit_range", ["unit", "fp"])
def test_standalone_fp_export_resolves_metadata_before_scoring(fit_range):
    import base64

    client = _client()
    raw = (b"# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA gamma24\n"
           b"# FPSUP_COLOR_MATRIX off\n# FPSUP_INPUT_RANGE fp\n" + _identity_raw())
    token = client.post("/api/cube", files={"file": ("id.cube", raw, "text/plain")}).json()["token"]
    space = "rec709-gamma24"
    common = dict(cube_token=token, color_matrix="off", source_output=space, isp_output=space)
    fit = client.post("/api/fit", json=dict(common, input_space=space, adam=100,
                                            lbfgs=20, input_range=fit_range))
    assert fit.status_code == 200, fit.text
    body = dict(common, hw=fit.json()["hw"], chart=True, input_range="fp",
                input_space="rec709", input_gamma="gamma24", source_color_matrix="off",
                fit_input_range=fit_range)
    with _upstream() as (reader, fr):
        effective = reader.Cube.parse(fr.finish(raw, "gamma24").encode())
    xs = checker.chart()
    target = effective.apply(sampler.cube_input(xs, space, "off")).clip(0, 1)
    for extra in ({}, {"source_input_space": space}):
        response = client.post("/api/export", json={**body, **extra})
        assert response.status_code == 200, response.text
        h = jft_codec.decode(base64.b64decode(response.json()["jft"]))
        actual = isp_numpy.code_rgb(xs, *K.params_from_payload(h["payload"])).clip(0, 1)
        de = np.linalg.norm(isp_numpy.lab709(actual) - isp_numpy.lab709(target), axis=1)
        assert h["stats"] == pytest.approx((de.mean(), np.percentile(de, 95), de.max()), abs=.0051)
        assert h["chart"] == jft_codec.chart_values(target[24:48], actual[24:48], de.mean())
