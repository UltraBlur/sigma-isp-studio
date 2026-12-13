"""Round-2 P0 R1/R2 — Studio's own output tags and lossless bake."""

import io
import zipfile

import numpy as np
import pytest

from core import colorspace, cube_io
from fitter import benchmarks


def _cube_text(lut3d, *, domain=(0.0, 1.0), extra=""):
    n = lut3d.shape[0]
    lines = ['TITLE "x"', extra.strip()] if extra else ['TITLE "x"']
    lines.append(f"LUT_3D_SIZE {n}")
    for b in range(n):
        for g in range(n):
            for r in range(n):
                lines.append(" ".join(f"{v:.6f}" for v in lut3d[b, g, r]))
    return "\n".join(lines) + "\n"


def _one_d_text(values):
    lines = ['TITLE "one"', f"LUT_1D_SIZE {len(values)}"]
    for v in values:
        lines.append(f"{v} {v} {v}")
    return "\n".join(lines) + "\n"


def test_studio_accepts_its_own_output_tags():
    # R1: the exported 2.2 declaration must be readable by the Studio parser
    text = 'TITLE "x"\n# FPSUP_OUTPUT_COLOR_SPACE srgb\n# FPSUP_OUTPUT_GAMMA gamma22\nLUT_3D_SIZE 2\n'
    text += "\n".join("0.5 0.5 0.5" for _ in range(8)) + "\n"
    cube = cube_io.Cube.parse(text.encode())
    assert cube.metadata["output_space"] == "srgb"
    assert cube.metadata["output_gamma"] == "gamma22"
    diags = cube_io.diagnose(cube)
    assert not [d for d in diags if d.code == "OUTPUT_SPACE" and d.severity == "error"]


def test_unknown_output_tag_is_still_rejected():
    text = 'TITLE "x"\n# FPSUP_OUTPUT_GAMMA gamma99\nLUT_3D_SIZE 2\n'
    text += "\n".join("0.5 0.5 0.5" for _ in range(8)) + "\n"
    cube = cube_io.Cube.parse(text.encode())
    diags = cube_io.diagnose(cube)
    assert any(d.code == "OUTPUT_SPACE" and d.severity == "error" for d in diags)


def test_to_text_preserves_one_d_input_range_and_domain():
    # R2: a 1D cube must serialise its 1D table and ranges, not become 3D-only
    # DOMAIN is the per-channel form; DOMAIN and INPUT_RANGE cannot be mixed
    text = ('TITLE "one"\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n'
            'LUT_1D_SIZE 3\n0 0 0\n0.5 0.5 0.5\n1 1 1\n')
    cube = cube_io.Cube.parse(text.encode())
    again = cube_io.Cube.parse(cube.to_text().encode())
    assert again.size1d == 3 and again.size3d == 0
    assert again.input_range_1d == pytest.approx((0.0, 2.0))
    assert again.domain_max == pytest.approx([2, 2, 2])
    probes = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.9, 1.0, 0.3]])
    assert np.allclose(again.apply(probes), cube.apply(probes))


def test_bake_preserves_non_unit_input_range_and_domain():
    # R2: 17^3 identity with LUT_3D_INPUT_RANGE 0 2; 0.5 must map to 0.25^...,
    # not to 0.5^... (the old bake used 0..1)
    n = 17
    grid = np.linspace(0.0, 1.0, n)
    lut = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    text = _cube_text(lut, extra="DOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2")
    cube = cube_io.Cube.parse(text.encode())
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    assert baked is not None
    assert baked.input_range_3d == pytest.approx((0.0, 2.0))
    assert baked.domain_max == pytest.approx([2, 2, 2])
    # input 0.5 -> normalized 0.25 -> identity output 0.25 -> 2.2 target
    # 0.25^(2.4/2.2) = 0.220398 (the round-2 acceptance reference value)
    got = baked.apply(np.array([[0.5, 0.5, 0.5]]))[0]
    assert got[0] == pytest.approx(0.25 ** (2.4 / 2.2), abs=2e-4)
    again = cube_io.Cube.parse(baked.to_text().encode())
    assert again.input_range_3d == pytest.approx((0.0, 2.0))
    assert np.allclose(again.apply(np.array([[1.3, 1.3, 1.3]])),
                       baked.apply(np.array([[1.3, 1.3, 1.3]])), atol=1e-6)


def test_bake_handles_pure_one_d_cubes_instead_of_returning_none():
    # R1/R2: a 1D-only source must be converted (resampled), never copied unchanged
    cube = cube_io.Cube.parse(_one_d_text([0.0, 0.5, 1.0]).encode())
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    assert baked is not None and baked.size3d > 0
    for x in (0.0, 0.25, 0.5, 0.9, 1.0):
        expected = colorspace.convert_output_code(
            cube.apply(np.array([[x] * 3]))[0], "rec709-gamma24", "srgb-g22")
        assert baked.apply(np.array([[x] * 3]))[0] == pytest.approx(expected, abs=2e-4)


def test_bake_shaper_plus_3d_meets_the_declared_error_budget():
    n = 17
    grid = np.linspace(0.0, 1.0, n)
    lut = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    shaper = [0.0, 0.1, 1.0]
    lines = ['TITLE "combo"', "LUT_1D_SIZE 3", "LUT_3D_SIZE 17"]
    lines += [f"{v} {v} {v}" for v in shaper]
    for b in range(n):
        for g in range(n):
            for r in range(n):
                lines.append(" ".join(f"{v:.6f}" for v in lut[b, g, r]))
    cube = cube_io.Cube.parse(("\n".join(lines) + "\n").encode())
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    xs = np.linspace(0.0, 1.0, 1001)
    probes = np.stack([xs, xs * 0.73, 1 - xs], axis=-1)
    expected = colorspace.convert_output_code(cube.apply(probes), "rec709-gamma24", "srgb-g22")
    got = baked.apply(probes)
    assert np.abs(got - expected).max() <= 1e-3
    parsed = cube_io.Cube.parse(baked.to_text().encode())
    assert np.abs(parsed.apply(probes) - expected).max() <= 1.5e-3


def test_upstream_contract_reads_a_camera_cube_and_rejects_the_22_declaration():
    """The companion-cube consumer is tested, not just the JFT importer."""
    import sys
    from core import paths
    sys.path.insert(0, str(paths.FPSUP / "fpSup" / "lut"))
    try:
        import cube as upstream_cube
        import library as upstream_library
    finally:
        sys.path.pop(0)
    # a camera-compatible export (Rec.709 / Gamma 2.4) is accepted upstream
    good = cube_io.Cube.parse(
        ('# FPSUP_INPUT_COLOR_SPACE rec709\n# FPSUP_INPUT_GAMMA gamma24\n'
         '# FPSUP_OUTPUT_COLOR_SPACE rec709\n# FPSUP_OUTPUT_GAMMA gamma24\n'
         '# FPSUP_COLOR_MATRIX standard\n# FPSUP_INPUT_RANGE unit\n'
         'LUT_3D_SIZE 2\n' + "0.5 0.5 0.5\n" * 8).encode())
    good_bytes = good.to_text().encode()
    author = upstream_library.author_settings(upstream_cube.Cube.parse(good_bytes))
    assert author["output_gamma"] == "gamma24"
    # the Studio 2.2 declaration is readable by the Studio but outside that contract
    bad = cube_io.Cube.parse(
        ('# FPSUP_OUTPUT_COLOR_SPACE srgb\n# FPSUP_OUTPUT_GAMMA gamma22\n'
         'LUT_3D_SIZE 2\n' + "0.5 0.5 0.5\n" * 8).encode())
    with pytest.raises(ValueError, match="Rec.709 / Gamma 2.4"):
        upstream_library.author_settings(upstream_cube.Cube.parse(bad.to_text().encode()))


def test_bake_preserves_asymmetric_domain_and_steep_shadow_curve():
    n = 33
    grid = np.linspace(0.0, 1.0, n)
    # steep near-black curve + over-white sample
    lut = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    lut = np.clip(lut ** 2.6 * 1.4, -0.1, 1.4)
    text = ('TITLE "asym"\nDOMAIN_MIN -0.1 0.0 0.0\nDOMAIN_MAX 1.4 1.4 1.4\n'
            f'LUT_3D_SIZE {n}\n')
    for b in range(n):
        for g in range(n):
            for r in range(n):
                text += " ".join(f"{v:.6f}" for v in lut[b, g, r]) + "\n"
    cube = cube_io.Cube.parse(text.encode())
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    assert baked is not None
    assert baked.domain_min == pytest.approx([-0.1, 0.0, 0.0])
    assert baked.domain_max == pytest.approx([1.4, 1.4, 1.4])
    probes = np.array([[-0.1, 0.0, 0.5], [0.002, 0.003, 0.004],
                       [1.399, 1.2, 0.0], [0.9, 0.9, 0.9]])
    expected = colorspace.convert_output_code(cube.apply(probes), "rec709-gamma24", "srgb-g22")
    assert np.abs(baked.apply(probes) - expected).max() <= 1e-3
    again = cube_io.Cube.parse(baked.to_text().encode())
    assert again.domain_min == pytest.approx([-0.1, 0.0, 0.0])
    assert again.domain_max == pytest.approx([1.4, 1.4, 1.4])
