"""Round-3 P0-3 / P1 — per-channel DOMAIN, and the CLI/Web delivery surface.

The asymmetry reference is the upstream ``fpSup/fpSup/lut/cube.py`` evaluator:
``DOMAIN_MAX 1 2 4`` maps the input ``(0.5, 0.5, 0.5)`` to
``(0.5, 0.25, 0.125)``.  Every assertion here compares against that parser
directly, not against another Studio method.
"""

import contextlib
import io
import json
import sys
import zipfile

import numpy as np
import pytest

from core import checker, colorspace, cube_io, isp_numpy, isp_params as K, jft_codec, paths, synth
from fitter import sampler
from fitter import benchmarks, cli


@contextlib.contextmanager
def _upstream():
    sys.path.insert(0, str(paths.FPSUP / "fpSup" / "lut"))
    try:
        import cube as upstream_cube
        import library as upstream_library
        yield upstream_cube, upstream_library
    finally:
        sys.path.pop(0)


def _identity_table(n=17, *, domain=(0.0, 1.0), extra=""):
    grid = np.linspace(0.0, 1.0, n)
    # node value is (r, g, b): the table is indexed [b, g, r, channel]
    lut = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)[..., ::-1]
    lines = ['TITLE "asym"', extra.strip()] if extra else ['TITLE "asym"']
    lines.append(f"LUT_3D_SIZE {n}")
    for b in range(n):
        for g in range(n):
            for r in range(n):
                lines.append(" ".join(f"{v:.6f}" for v in lut[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


# ------------------------------------------------------------- P0-3 DOMAIN
def test_asymmetric_domain_matches_the_upstream_evaluator():
    text = _identity_table(extra="DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 2 4")
    ours = cube_io.Cube.parse(text)
    with _upstream() as (upstream_cube, _):
        theirs = upstream_cube.Cube.parse(text)
    probes = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.25, 1.0, 2.0],
                       [0.0, 0.0, 0.0], [1.0, 2.0, 4.0]])
    got = ours.apply(probes)
    want = theirs.apply(probes)
    assert np.allclose(got, want, atol=1e-12)
    # the acceptance's concrete value, spelled out
    assert got[0] == pytest.approx([0.5, 0.25, 0.125], abs=1e-12)


def test_asymmetric_domain_survives_cube_text_and_is_read_by_upstream():
    text = _identity_table(extra="DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 2 4")
    ours = cube_io.Cube.parse(text)
    again = cube_io.Cube.parse(ours.to_text().encode())
    assert again.domain_max == pytest.approx([1, 2, 4])
    probes = np.array([[0.5, 0.5, 0.5], [0.9, 1.7, 3.1], [0.1, 0.2, 0.3]])
    with _upstream() as (upstream_cube, _):
        upstream = upstream_cube.Cube.parse(ours.to_text().encode())
    assert np.allclose(again.apply(probes), upstream.apply(probes), atol=1e-12)


def test_asymmetric_domain_bakes_per_channel():
    text = _identity_table(17, extra="DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 2 4")
    cube = cube_io.Cube.parse(text)
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    assert baked is not None
    probes = np.array([[0.5, 0.5, 0.5], [0.25, 1.0, 2.0], [1.0, 2.0, 4.0]])
    expected = colorspace.convert_output_code(cube.apply(probes), "rec709-gamma24", "srgb-g22")
    assert np.abs(baked.apply(probes) - expected).max() <= 1e-3
    # a single scalar range would send (0.5, 0.5, 0.5) to the same value in all
    # three channels; per-channel normalisation must not do that
    got = baked.apply(np.array([[0.5, 0.5, 0.5]]))[0]
    assert len(set(np.round(got, 6))) == 3


def test_combined_shaper_and_domain_is_rejected_like_upstream():
    lines = ['TITLE "mix"', "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1",
             "LUT_1D_SIZE 2", "LUT_3D_SIZE 2", "0 0 0", "1 1 1"]
    lines += ["0.5 0.5 0.5"] * 8
    with pytest.raises(ValueError, match="INPUT_RANGE"):
        cube_io.Cube.parse(("\n".join(lines) + "\n").encode())


def test_domain_and_input_range_cannot_be_mixed():
    lines = ['TITLE "mix"', "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1",
             "LUT_3D_INPUT_RANGE 0 2", "LUT_3D_SIZE 2"]
    lines += ["0.5 0.5 0.5"] * 8
    with pytest.raises(ValueError, match="cannot be mixed"):
        cube_io.Cube.parse(("\n".join(lines) + "\n").encode())


# ---------------------------------------------------------------- P1 CLI
def _identity_path(tmp_path):
    path = tmp_path / "id.cube"
    path.write_bytes(benchmarks.make("identity").to_text().encode())
    return path


def test_fit_export_sd_hash_name_runs_and_shares_the_export_path(tmp_path, capsys):
    path = _identity_path(tmp_path)
    out = tmp_path / "fit-out"
    code = cli.main(["fit", str(path), "-o", str(out), "--adam", "3", "--lbfgs", "0",
                     "--input-space", "rec709-gamma24", "--color-matrix", "off",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24",
                     "--export-sd", str(tmp_path / "SD"), "--hash-name"])
    assert code == 0, capsys.readouterr().err
    text = capsys.readouterr().out
    assert "NameError" not in text
    produced = list((tmp_path / "SD").rglob("*.JFT"))
    assert len(produced) == 1
    assert list(out.glob("*.JFT")), "the fitted JFT must exist next to fit.json"


def test_fit_export_sd_package_camera_uses_the_fit_input_definition(tmp_path, capsys):
    """P1-2: an untagged cube fitted as rec709-gamma24/off must not fall back
    to the source file's camera-linear/standard defaults."""
    path = _identity_path(tmp_path)
    out = tmp_path / "fit-out"
    code = cli.main(["fit", str(path), "-o", str(out), "--adam", "3", "--lbfgs", "0",
                     "--input-space", "rec709-gamma24", "--color-matrix", "off",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24",
                     "--export-sd", str(tmp_path / "SD2"), "--package", "camera"])
    assert code == 0, capsys.readouterr().err
    text = capsys.readouterr().out
    assert "input definition differs" not in text
    assert "package     camera" in text
    assert list((tmp_path / "SD2" / "fpSup" / "LUT").glob("*.cube"))


def test_standalone_export_and_fit_export_agree(tmp_path, capsys):
    path = _identity_path(tmp_path)
    fit_dir = tmp_path / "fit"
    code = cli.main(["fit", str(path), "-o", str(fit_dir), "--adam", "3", "--lbfgs", "0",
                     "--input-space", "rec709-gamma24", "--color-matrix", "off",
                     "--source-output", "rec709-gamma24", "--isp-output", "srgb-g22"])
    assert code == 0, capsys.readouterr().err
    capsys.readouterr()
    fitted = next(fit_dir.glob("*.JFT"))
    assert fitted.is_file()
    # the same JFT through the standalone entry point, with the resolved
    # definition passed explicitly (the untagged cube cannot imply it)
    assert cli.main(["export-sd", str(fitted), "--cube", str(path),
                     "--out", str(tmp_path / "standalone"),
                     "--input-space", "rec709", "--input-gamma", "gamma24",
                     "--color-matrix", "off", "--input-range", "unit",
                     "--source-input-space", "rec709-gamma24",
                     "--source-color-matrix", "off",
                     "--source-output", "rec709-gamma24", "--isp-output", "srgb-g22"]) == 0
    capsys.readouterr()
    # and the fit built its own package from the same payload
    assert cli.main(["fit", str(path), "-o", str(tmp_path / "fit2"), "--adam", "3",
                     "--lbfgs", "0", "--input-space", "rec709-gamma24",
                     "--color-matrix", "off", "--source-output", "rec709-gamma24",
                     "--isp-output", "srgb-g22",
                     "--export-sd", str(tmp_path / "fitSD")]) == 0
    capsys.readouterr()
    a = next((tmp_path / "standalone" / "studio").glob("*.JFT")).read_bytes()
    b = next((tmp_path / "fitSD" / "studio").glob("*.JFT")).read_bytes()
    assert jft_codec.decode(a)["stats"] == jft_codec.decode(b)["stats"]
    assert next((tmp_path / "standalone" / "studio").glob("*.cube")).read_bytes() == \
        next((tmp_path / "fitSD" / "studio").glob("*.cube")).read_bytes()


# ---------------------------------------------------------------- P1 web
def test_web_reads_x_package_and_does_not_promise_fpsup_always():
    source = (paths.STUDIO / "web" / "app.js").read_text()
    assert 'res.headers.get("X-Package")' in source
    assert 'pkg === "camera"' in source
    # a Studio package must not be announced as an SD card pack
    assert "Studio 包" in source and "fpSup/" in source
    # the preview is driven by the fit output encoding, not hard-coded fpSup/
    assert "function updateExportPathPreview" in source
    preview = source.split("function updateExportPathPreview", 1)[1].split("\n}", 1)[0]
    assert "selectedIspOutput()" in preview
    assert "studio/" in preview and "fpSup/LUT/" in preview
    # batch export reports the real package mixture
    assert 'X-Export-Camera' in source and 'X-Export-Studio' in source


# ------------------------------------------------- P0-1 through the CLI
CLI_CASES = [
    # source, isp, shipped tag pair, expected header (acceptance table)
    ("rec709-gamma24", "srgb-g22", ("srgb", "gamma22"), (27.68, 33.37, 37.58)),
    ("srgb-g22", "rec709-gamma24", ("rec709", "gamma24"), (33.41, 40.16, 45.04)),
]


@pytest.mark.parametrize("source,isp,tags,expected", CLI_CASES)
def test_cli_cross_gamma_header_matches_the_shipped_bytes(tmp_path, capsys, source, isp,
                                                          tags, expected):
    path = _identity_path(tmp_path)
    hw = synth.identity_hardware()
    payload = K.payload(hw)
    src = tmp_path / "look.JFT"
    src.write_bytes(jft_codec.encode(payload, (bytes.fromhex("33" * 8), 3, 2, 100, 0)))
    out = tmp_path / "SD"
    assert cli.main(["export-sd", str(src), "--cube", str(path), "--out", str(out),
                     "--input-space", "rec709", "--input-gamma", "gamma24",
                     "--color-matrix", "off", "--input-range", "unit",
                     "--source-input-space", "rec709-gamma24",
                     "--source-color-matrix", "off",
                     "--source-output", source, "--isp-output", isp]) == 0
    capsys.readouterr()
    parsed = jft_codec.decode(next((out / "studio").glob("*.JFT")).read_bytes())
    shipped_cube = cube_io.Cube.parse(next((out / "studio").glob("*.cube")).read_bytes())
    assert (shipped_cube.metadata.get("output_space"),
            shipped_cube.metadata.get("output_gamma")) == tags
    assert tuple(parsed["stats"]) == pytest.approx(expected, abs=0.011)

    # independent target: checker -> input transform -> shipped cube -> payload
    xs = checker.chart()
    rendered = np.clip(shipped_cube.apply(
        sampler.cube_input(xs, "rec709-gamma24", "off")), 0, 1)
    if tags[0] == "srgb":
        shipped_encoding = "srgb-g22"
    else:
        shipped_encoding = "rec709-gamma24"
    if shipped_encoding != isp:
        rendered = colorspace.convert_output_code(rendered, shipped_encoding, isp)
    fit = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(payload)), 0, 1)
    de = np.sqrt(np.sum((isp_numpy.lab709(fit) - isp_numpy.lab709(rendered)) ** 2, axis=-1))
    ordered = np.sort(de)
    independent = (float(de.mean()),
                   float(ordered[67] + 0.45 * (ordered[68] - ordered[67])),
                   float(de.max()))
    assert tuple(parsed["stats"]) == tuple(
        jft_codec.round_half_up(100 * v) / 100 for v in independent)

    # JFC1: all 48 RGBA words come from the shipped target / payload
    lo, hi = checker.CHART_PREVIEW
    qt = np.floor(np.clip(rendered[lo:hi], 0, 1) * 255 + 0.5).astype(int)
    qf = np.floor(np.clip(fit[lo:hi], 0, 1) * 255 + 0.5).astype(int)
    want = []
    for target_row, fit_row in zip(qt, qf):
        for row in (target_row, fit_row):
            want.append((int(row[0]) << 24) | (int(row[1]) << 16)
                        | (int(row[2]) << 8) | 0xFF)
    assert parsed["chart"]["patches"] == want
