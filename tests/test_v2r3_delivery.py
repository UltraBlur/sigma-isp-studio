"""Round-3 P0-1 / P0-2 — score the shipped bytes, and prove the camera can read them.

The acceptance table (``ACCEPTANCE_ISP_V2_ROUND3.md``) uses a 17^3 identity cube,
``synth.identity_hardware()`` and the native 72-point chart.  Every expected
number below is recomputed here from the *shipped* cube with
``checker.chart()`` -> ``sampler.cube_input`` -> ``Cube.apply`` ->
``isp_numpy.lab709``; ``score_delivery``/``render_target`` are never used as the
only reference.
"""

import base64
import io
import json
import zipfile

import numpy as np
import pytest

from core import checker, colorspace, cube_io, isp_numpy, isp_params as K, jft_codec, synth
from fitter import benchmarks, exporting, sampler


# ------------------------------------------------------------------ helpers
def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _identity_bytes(**tags):
    cube = benchmarks.make("identity")
    lines = [f'TITLE "{cube.title}"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    for key, value in tags.items():
        lines.insert(0, f"# {key} {value}")
    return ("\n".join(lines) + "\n").encode()


def _independent_header(cube_bytes, *, input_space, matrix, shipped_output, isp_output,
                        payload):
    """Header statistics from the shipped bytes, without evaluation.py."""
    cube = cube_io.Cube.parse(cube_bytes)
    xs = checker.chart()
    code_in = sampler.cube_input(xs, input_space, color_matrix=matrix)
    rendered = np.clip(cube.apply(code_in), 0.0, 1.0)
    if shipped_output != isp_output:
        rendered = colorspace.convert_output_code(rendered, shipped_output, isp_output)
    fit = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(payload)), 0.0, 1.0)
    de = np.sqrt(np.sum((isp_numpy.lab709(fit) - isp_numpy.lab709(rendered)) ** 2, axis=-1))
    ordered = np.sort(de)
    p95 = ordered[67] + 0.45 * (ordered[68] - ordered[67])
    return (float(de.mean()), float(p95), float(de.max())), rendered, fit


def _fit_hw(client, token, **extra):
    body = {"cube_token": token, "adam": 3, "lbfgs": 0, **extra}
    res = client.post("/api/fit", json=body)
    assert res.status_code == 200, res.text
    return res.json()["hw"]


def _sd_zip(res):
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        cube_name = next(n for n in names if n.endswith(".cube"))
        jft_name = next(n for n in names if n.endswith(".JFT"))
        return (zf.read(cube_name), zf.read(jft_name),
                json.loads(zf.read("manifest.json")), names)


#: (source_output, isp_output, shipped effective encoding, expected header)
#: expected values are the acceptance table's "independent recompute" column
CASES = [
    ("rec709-gamma24", "rec709-gamma24", "rec709-gamma24", (30.58, 36.60, 41.38)),
    ("srgb-g22", "rec709-gamma24", "rec709-gamma24", (33.41, 40.16, 45.04)),
]


@pytest.mark.parametrize("source,isp,shipped,expected", CASES)
def test_web_delivered_header_is_recomputable_from_the_zip(source, isp, shipped, expected):
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    identity = synth.identity_hardware()
    res = client.post("/api/export-sd", json={
        "hw": _hw_to_json(identity), "chart": True, "cube_token": token,
        "cube_name": "id.cube",
        "input_space": "rec709", "input_gamma": "gamma24",
        "color_matrix": "off", "input_range": "unit",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": source, "isp_output": isp})
    assert res.status_code == 200, res.text
    cube_bytes, jft_bytes, manifest, _ = _sd_zip(res)
    parsed = jft_codec.decode(jft_bytes)
    payload = K.payload(identity)
    independent, rendered, fit = _independent_header(
        cube_bytes, input_space="rec709-gamma24", matrix="off",
        shipped_output=shipped, isp_output=isp, payload=payload)

    # 1. the three header words are the shipped transform, not a second conversion
    assert tuple(parsed["stats"]) == pytest.approx(expected, abs=0.011)
    # 2. the same numbers can be recomputed from the ZIP alone
    quantised = tuple(jft_codec.round_half_up(100 * v) / 100 for v in independent)
    assert tuple(parsed["stats"]) == quantised
    assert manifest["protocol"]["de76_mean"] == pytest.approx(independent[0], abs=1e-9)
    assert manifest["protocol"]["de76_p95"] == pytest.approx(independent[1], abs=1e-9)
    assert manifest["protocol"]["de76_max"] == pytest.approx(independent[2], abs=1e-9)
    # 3. the delivered evaluation declares the shipped encoding, not the fit source
    assert manifest["delivered_transform"]["source_output"] == shipped
    # 4. JFC1 preview block: all 48 RGBA values (24 target + 24 fit) and Match
    lo, hi = checker.CHART_PREVIEW
    qt = np.floor(np.clip(rendered[lo:hi], 0, 1) * 255 + 0.5).astype(int)
    qf = np.floor(np.clip(fit[lo:hi], 0, 1) * 255 + 0.5).astype(int)
    want = []
    for target_row, fit_row in zip(qt, qf):
        for row in (target_row, fit_row):
            want.append((int(row[0]) << 24) | (int(row[1]) << 16)
                        | (int(row[2]) << 8) | 0xFF)
    assert parsed["chart"]["patches"] == want
    assert parsed["chart"]["match"] == jft_codec.match_percent(parsed["stats"][0])


def _hw_to_json(obj):
    from server.app import _hw_to_json as convert
    return convert(obj)


def test_pure_one_d_source_is_baked_and_scored_like_a_table():
    client = _client()
    one_d = ('TITLE "one"\n# FPSUP_OUTPUT_COLOR_SPACE srgb\n'
             '# FPSUP_OUTPUT_GAMMA gamma22\nLUT_1D_SIZE 3\n0 0 0\n0.5 0.5 0.5\n1 1 1\n')
    token = client.post("/api/cube", files={
        "file": ("one.cube", one_d.encode(), "text/plain")}).json()["token"]
    identity = synth.identity_hardware()
    res = client.post("/api/export-sd", json={
        "hw": _hw_to_json(identity), "chart": True, "cube_token": token,
        "cube_name": "one.cube",
        "input_space": "rec709", "input_gamma": "gamma24",
        "color_matrix": "off", "input_range": "unit",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "srgb-g22", "isp_output": "rec709-gamma24"})
    assert res.status_code == 200, res.text
    cube_bytes, jft_bytes, manifest, _ = _sd_zip(res)
    shipped = cube_io.Cube.parse(cube_bytes)
    assert shipped.size3d > 0, "a 1D source must not ship as an un-converted 1D table"
    parsed = jft_codec.decode(jft_bytes)
    payload = K.payload(identity)
    independent, _, _fit = _independent_header(
        cube_bytes, input_space="rec709-gamma24", matrix="off",
        shipped_output="rec709-gamma24", isp_output="rec709-gamma24", payload=payload)
    assert tuple(parsed["stats"]) == pytest.approx((33.41, 40.16, 45.04), abs=0.011)
    assert parsed["stats"][0] == pytest.approx(independent[0], abs=0.01)


def test_web_sd_export_refuses_non_camera_22_output():
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    identity = synth.identity_hardware()
    res = client.post("/api/export-sd", json={
        "hw": _hw_to_json(identity), "chart": True, "cube_token": token,
        "cube_name": "id.cube",
        "input_space": "rec709", "input_gamma": "gamma24",
        "color_matrix": "off", "input_range": "unit",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "srgb-g22"})
    assert res.status_code == 409, res.text
    assert "Gamma 2.4" in json.dumps(res.json(), ensure_ascii=False)


# ---------------------------------------------------------------- P0-2 camera
def test_camera_refuses_bytes_the_upstream_library_rejects():
    """A 2.2 declaration must not become a camera package via label override."""
    client = _client()
    tagged = ('TITLE "id"\n# FPSUP_OUTPUT_COLOR_SPACE srgb\n'
              '# FPSUP_OUTPUT_GAMMA gamma22\nLUT_3D_SIZE 2\n' + "0.5 0.5 0.5\n" * 8)
    token = client.post("/api/cube", files={
        "file": ("own22.cube", tagged.encode(), "text/plain")}).json()["token"]
    hw = _fit_hw(client, token)
    base = {"hw": hw, "chart": True, "cube_token": token, "cube_name": "own22.cube",
            "input_space": "rec709", "input_gamma": "gamma24",
            "color_matrix": "off", "input_range": "unit",
            "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
            "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24"}
    res = client.post("/api/export-sd", json={**base, "package": "camera"})
    assert res.status_code in (409, 422), res.text
    detail = res.json()["detail"]
    text = json.dumps(detail, ensure_ascii=False)
    assert "camera" in text.lower()
    # the refusal names the real reason, not just "input definition differs"
    assert "Rec.709" in text or "Gamma 2.4" in text or "gamma22" in text

    auto = client.post("/api/export-sd", json={**base, "package": "auto"})
    assert auto.status_code == 409, auto.text
    auto_text = json.dumps(auto.json()["detail"], ensure_ascii=False)
    assert "Rec.709" in auto_text or "Gamma 2.4" in auto_text or "gamma22" in auto_text


def test_camera_refuses_a_refined_grid_above_the_upstream_limit():
    """camera_compat rejects any cube whose LUT_3D_SIZE exceeds the camera's 65 limit."""
    raw = benchmarks.make("identity").to_text().encode()
    cube = cube_io.Cube.parse(raw)
    baked = cube_io.bake_output_encoding(cube, "srgb-g22", "rec709-gamma24", size=66)
    assert baked is not None and baked.size3d > 65
    ok, reason, detail = exporting.camera_compat(
        baked.to_text().encode(), isp_output="rec709-gamma24",
        delivered_output="rec709-gamma24", binding_equivalent=True)
    assert ok is False
    assert "65" in reason or "LUT_3D_SIZE" in reason
    assert detail["upstream"] == "rejected"


def test_camera_refuses_an_oversized_cube_without_a_500():
    ok, reason, detail = exporting.camera_compat(
        b"x" * (16 * 1024 * 1024 + 1), isp_output="rec709-gamma24",
        delivered_output="rec709-gamma24", binding_equivalent=True)
    assert ok is False
    assert "16 MiB" in reason
    assert detail["upstream"] == "not parsed"


def test_camera_accepts_a_cube_the_upstream_library_reads():
    raw = ('TITLE "cam"\n# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA gamma24\n'
           '# FPSUP_COLOR_MATRIX off\n# FPSUP_INPUT_RANGE unit\n'
           '# FPSUP_OUTPUT_COLOR_SPACE rec709\n# FPSUP_OUTPUT_GAMMA gamma24\n'
           'LUT_3D_SIZE 2\n' + "0.5 0.5 0.5\n" * 8)
    ok, reason, detail = exporting.camera_compat(
        raw.encode(), isp_output="rec709-gamma24",
        delivered_output="rec709-gamma24", binding_equivalent=True)
    assert ok is True, reason
    assert detail["author"]["output_gamma"] == "gamma24"


def test_choose_package_uses_the_upstream_verdict_not_only_the_scalar_flags():
    chosen, refusal = exporting.choose_package(
        "auto", binding_equivalent=True, isp_output="rec709-gamma24",
        camera_ok=False, camera_reason="upstream rejects the shipped bytes")
    assert chosen == "camera" and "upstream rejects" in refusal
    chosen, refusal = exporting.choose_package(
        "camera", binding_equivalent=True, isp_output="rec709-gamma24",
        camera_ok=False, camera_reason="upstream rejects the shipped bytes")
    assert chosen == "camera" and "upstream rejects" in refusal
    with pytest.raises(ValueError, match="unknown package"):
        exporting.choose_package("studio", binding_equivalent=True, isp_output="rec709-gamma24")


def test_override_metadata_cannot_relabel_a_22_cube_into_a_camera_package():
    """P0-2: changing the tags alone must not make the bytes camera-compatible."""
    client = _client()
    tagged = ('TITLE "id"\n# FPSUP_OUTPUT_COLOR_SPACE srgb\n'
              '# FPSUP_OUTPUT_GAMMA gamma22\nLUT_3D_SIZE 2\n' + "0.5 0.5 0.5\n" * 8)
    token = client.post("/api/cube", files={
        "file": ("own22.cube", tagged.encode(), "text/plain")}).json()["token"]
    identity = synth.identity_hardware()
    res = client.post("/api/export-sd", json={
        "hw": _hw_to_json(identity), "chart": True, "cube_token": token,
        "cube_name": "own22.cube", "input_space": "rec709", "input_gamma": "gamma24",
        "color_matrix": "off", "input_range": "unit", "override_metadata": True,
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        "source_output": "rec709-gamma24", "isp_output": "rec709-gamma24",
        "package": "camera"})
    assert res.status_code in (409, 422), res.text
    assert res.headers.get("X-Package") != "camera"


def test_an_unserialisable_bake_is_a_422_not_a_500():
    """A curved source that cannot meet the error budget must be refused clearly."""
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    identity = synth.identity_hardware()
    res = client.post("/api/export-sd", json={
        "hw": _hw_to_json(identity), "chart": True, "cube_token": token,
        "cube_name": "id.cube", "input_space": "rec709", "input_gamma": "gamma24",
        "color_matrix": "off", "input_range": "unit",
        "source_input_space": "rec709-gamma24", "source_color_matrix": "off",
        # piecewise sRGB -> pure 2.2 needs a grid beyond the 129 limit
        "source_output": "srgb", "isp_output": "srgb-g22"})
    assert res.status_code == 422, res.text
    assert "re-encode" in json.dumps(res.json(), ensure_ascii=False)


def test_batch_look_export_scores_the_shipped_bytes(tmp_path, monkeypatch):
    """P0-1 through the batch Look surface: the manifest equals the ZIP (no studio/ fallback)."""
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    client = _client()
    identity = synth.identity_hardware()
    token = client.post("/api/cube", files={
        "file": ("film.cube", _identity_bytes(), "text/plain")}).json()["token"]
    saved = client.post("/api/looks", json={
        "name": "batch 24", "hw": _hw_to_json(identity), "source": "cube-fit",
        "source_cube_name": "film.cube", "source_cube_token": token,
        "color_mgmt": {"input_space": "rec709", "input_gamma": "gamma24",
                       "color_matrix": "off", "input_range": "unit"},
        "source_config": {"input_space": "rec709-gamma24", "color_matrix": "off",
                          "source_output": "srgb-g22",
                          "isp_output": "rec709-gamma24"}})
    assert saved.status_code == 200, saved.text
    res = client.post("/api/looks/export-sd")
    assert res.status_code == 200, res.text
    assert res.headers["X-Export-Camera"] == "1"
    assert "X-Export-Studio" not in res.headers
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read(next(n for n in names if n.endswith("manifest.json"))))
        cube_name = next(n for n in names if n.endswith(".cube"))
        jft_name = next(n for n in names if n.endswith(".JFT"))
        cube_bytes = zf.read(cube_name)
        stats = jft_codec.decode(zf.read(jft_name))["stats"]
        readme = zf.read(next(n for n in names if n.endswith("README.txt"))).decode()
    entry = manifest["looks"][0]
    assert entry["package"] == "camera"
    assert "/fpSup/LUT/" in "/" + entry["cube_path"]
    assert not any("/studio/" in n for n in names)
    assert manifest["packages"] == {"camera": 1, "hardware_preset": 0}
    independent, _, _fit = _independent_header(
        cube_bytes, input_space="rec709-gamma24", matrix="off",
        shipped_output="rec709-gamma24", isp_output="rec709-gamma24",
        payload=K.payload(identity))
    assert tuple(stats) == pytest.approx((33.41, 40.16, 45.04), abs=0.011)
    assert entry["protocol"]["de76_mean"] == pytest.approx(independent[0], abs=1e-9)
    assert "fpSup/" in entry["cube_path"]
    assert "Studio" not in readme and "studio/" not in readme


def test_shipped_output_encoding_handles_undeclared_and_conflicting_tags():
    """P0-1: undeclared, user-overridden and conflicting metadata are explicit."""
    plain = benchmarks.make("identity")
    # 1. unchanged, untagged bytes: the fit's declaration applies
    encoding, declared, why, conflict = exporting.shipped_output_encoding(
        plain, source_output="rec709-gamma24", isp_output="rec709-gamma24")
    assert (encoding, declared, conflict) == ("rec709-gamma24", False, False)
    assert "no output tag" in why
    # 2. untagged bytes that were supposedly re-encoded cannot be trusted
    encoding, declared, why, conflict = exporting.shipped_output_encoding(
        plain, source_output="rec709-gamma24", isp_output="srgb-g22")
    assert conflict is True and declared is False
    assert encoding == "rec709-gamma24"
    # 3. a shipped 2.2 tag while the fit target is 2.4 is a conflict, not a relabel
    tagged = cube_io.Cube.parse(
        ('# FPSUP_OUTPUT_COLOR_SPACE srgb\n# FPSUP_OUTPUT_GAMMA gamma22\n'
         'LUT_3D_SIZE 2\n' + "0.5 0.5 0.5\n" * 8).encode())
    encoding, declared, why, conflict = exporting.shipped_output_encoding(
        tagged, source_output="rec709-gamma24", isp_output="rec709-gamma24")
    assert (encoding, declared, conflict) == ("srgb-g22", True, True)
    assert "2.2" not in why  # the encoding name is used, not a guessed label
    assert "srgb-g22" in why and "rec709-gamma24" in why


def test_batch_mixed_packages_are_counted_and_refuses_22_looks(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_LOOKS_DIR", str(tmp_path / "looks"))
    client = _client()
    identity = synth.identity_hardware()
    token = client.post("/api/cube", files={
        "file": ("id.cube", _identity_bytes(), "text/plain")}).json()["token"]
    common = {"hw": _hw_to_json(identity), "source": "cube-fit",
              "source_cube_name": "id.cube", "source_cube_token": token,
              "color_mgmt": {"input_space": "rec709", "input_gamma": "gamma24",
                             "color_matrix": "off", "input_range": "unit"}}
    cam = client.post("/api/looks", json={
        **common, "name": "cam look",
        "source_config": {"input_space": "rec709-gamma24", "color_matrix": "off",
                          "source_output": "rec709-gamma24",
                          "isp_output": "rec709-gamma24"}})
    assert cam.status_code == 200, cam.text
    preset = client.post("/api/looks", json={
        "name": "manual preset", "hw": _hw_to_json(identity), "source": "manual"})
    assert preset.status_code == 200, preset.text
    res = client.post("/api/looks/export-sd")
    assert res.status_code == 200, res.text
    assert res.headers["X-Export-Camera"] == "1"
    assert res.headers["X-Export-Presets"] == "1"
    assert "X-Export-Studio" not in res.headers
    assert res.headers["X-Package"] == "mixed"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read(next(n for n in names if n.endswith("manifest.json"))))
        readme = zf.read(next(n for n in names if n.endswith("README.txt"))).decode()
    by_name = {entry["name"]: entry for entry in manifest["looks"]}
    assert by_name["cam look"]["package"] == "camera"
    assert by_name["manual preset"]["kind"] == "hardware_preset"
    assert manifest["packages"] == {"camera": 1, "hardware_preset": 1}
    assert any("/fpSup/LUT/" in n for n in names)
    assert any("/presets/" in n for n in names)
    assert not any("/studio/" in n for n in names)
    assert "相机包" in readme and "Studio" not in readme

    # Adding a 2.2 look must make batch export fail explicitly instead of silently writing studio/
    bad = client.post("/api/looks", json={
        **common, "name": "bad 22 look",
        "source_config": {"input_space": "rec709-gamma24", "color_matrix": "off",
                          "source_output": "rec709-gamma24",
                          "isp_output": "srgb-g22"}})
    assert bad.status_code == 200, bad.text
    refused = client.post("/api/looks/export-sd")
    assert refused.status_code == 409
    assert "bad 22 look" in refused.json()["detail"]
    assert "无法导出为相机包" in refused.json()["detail"]
