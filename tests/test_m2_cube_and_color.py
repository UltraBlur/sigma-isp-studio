"""M2 (part 1) — .cube import, tetrahedral interpolation, colours and ΔE00.

These are the pieces the fitter must be able to trust before it optimises
anything: a wrong interpolation or a wrong colour space would be invisible in
the final numbers.
"""

import numpy as np
import pytest

from core import colorspace as CS, cube_io, deltae
from fitter import sampler
from fitter import benchmarks


# ------------------------------------------------------------------ .cube I/O
def _cube_text(table, size, header=""):
    lines = ([header] if header else []) + [f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(" ".join(f"{v:.8f}" for v in table[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def test_parse_and_summary():
    cube = benchmarks.make("identity")
    assert cube.size3d == 17 and cube.size1d == 0
    assert cube.title == "identity"
    assert cube.metadata == {}
    assert cube.source_sha256 == benchmarks.make("identity").source_sha256
    assert cube.summary()["shaper"] is False


def test_rejections():
    with pytest.raises(ValueError):
        cube_io.Cube.parse(b"LUT_3D_SIZE 2\n0 0 0\n1 1 1\n")
    with pytest.raises(ValueError):
        cube_io.Cube.parse(b"LUT_3D_SIZE 4\n" + b"0 0 0\n" * 10)
    with pytest.raises(ValueError):
        cube_io.Cube.parse(b"LUT_3D_SIZE 2\n" + b"0 0 0\n" * 9)
    with pytest.raises(ValueError):
        cube_io.Cube.parse(b"DOMAIN_MIN 1 1 1\nDOMAIN_MAX 0 0 0\nLUT_3D_SIZE 2\n" + b"0 0 0\n" * 8)


def test_tetrahedral_matches_the_canonical_loop():
    size = 7
    table = np.random.default_rng(1).random((size, size, size, 3))
    cube = cube_io.Cube.parse(_cube_text(table, size))
    table = cube.lut3d                     # compare against the parsed table exactly
    x = np.random.default_rng(2).random((300, 3))

    def reference(v):
        t = np.clip(v, 0, 1) * (size - 1)
        i = np.minimum(np.floor(t).astype(int), size - 2)
        f = t - i
        order = np.argsort(-f)
        f1, f2, f3 = f[order]
        pts, acc = [i.copy()], i.copy()
        for k in order:
            acc = acc.copy()
            acc[k] += 1
            pts.append(acc.copy())
        weights = [1 - f1, f1 - f2, f2 - f3, f3]
        return sum(w * table[p[2], p[1], p[0]] for w, p in zip(weights, pts))

    slow = np.array([reference(v) for v in x])
    assert np.abs(cube.apply(x) - slow).max() < 1e-12


@pytest.mark.parametrize("fn", [lambda v: v, lambda v: 0.15 + 0.7 * v, lambda v: v[..., ::-1]])
def test_affine_maps_are_exact(fn):
    size = 9
    table = np.array([[[fn(np.array([r, g, b]) / (size - 1))
                        for r in range(size)] for g in range(size)] for b in range(size)])
    cube = cube_io.Cube.parse(_cube_text(table, size))
    x = np.random.default_rng(3).random((500, 3))
    assert np.abs(cube.apply(x) - fn(x)).max() < 1e-6


def test_1d_shaper_then_3d():
    size = 5
    # 1D: gamma 2.0 encode; 3D: a mild channel swap
    lines = [f"LUT_1D_SIZE {size}", f"LUT_3D_SIZE {size}"]
    for i in range(size):
        v = (i / (size - 1)) ** (1 / 2.0)
        lines.append(f"{v:.8f} {v:.8f} {v:.8f}")
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(f"{g / (size - 1):.8f} {r / (size - 1):.8f} {b / (size - 1):.8f}")
    cube = cube_io.Cube.parse(("\n".join(lines) + "\n").encode())
    assert cube.shaper and cube.size1d == size
    # use exact table nodes: a 5-entry 1D table is piecewise linear between them
    x = np.array([[0.25, 0.5, 0.75], [0.0, 1.0, 0.5]])
    shaped = np.sqrt(x)
    out = cube.apply(x)
    assert np.abs(out - shaped[:, [1, 0, 2]]).max() < 1e-6


def test_domain_min_max():
    size = 3
    table = np.array([[[np.array([r, g, b]) / (size - 1)
                        for r in range(size)] for g in range(size)] for b in range(size)])
    text = b"DOMAIN_MIN -0.5 -0.5 -0.5\nDOMAIN_MAX 0.5 0.5 0.5\n" + _cube_text(table, size)
    cube = cube_io.Cube.parse(text)
    x = np.array([[-0.5, 0.0, 0.5]])
    assert np.abs(cube.apply(x) - np.array([[0.0, 0.5, 1.0]])).max() < 1e-9


# ------------------------------------------------------------------ diagnostics
def _codes(diags):
    return {d.code for d in diags}


def test_diagnostics_identity():
    assert _codes(cube_io.diagnose(benchmarks.make("identity"))) == {"IDENTITY"}


def test_diagnostics_legal_range_trap():
    codes = _codes(cube_io.diagnose(benchmarks.make("legal-range")))
    assert "LEGAL_RANGE_BLACK" in codes and "LEGAL_RANGE_WHITE" in codes


def test_diagnostics_low_saturation():
    size = 9
    def wash(v):
        lum = float(v @ np.array([0.2126, 0.7152, 0.0722]))
        return np.array([lum, lum, lum]) * 0.9 + v * 0.1
    table = np.array([[[wash(np.array([r, g, b]) / (size - 1))
                        for r in range(size)] for g in range(size)] for b in range(size)])
    cube = cube_io.Cube.parse(_cube_text(table, size))
    assert "LOW_SATURATION" in _codes(cube_io.diagnose(cube))


def test_studio_reads_declared_22_output_and_rejects_unknown():
    size = 2
    table = np.zeros((size, size, size, 3))
    # a Studio-declared 2.2 output is readable (info, not an error)
    ok = cube_io.Cube.parse(b'# FPSUP_OUTPUT_GAMMA "gamma22"\n' + _cube_text(table, size))
    diags = {d.code: d.severity for d in cube_io.diagnose(ok)}
    assert diags.get("STUDIO_OUTPUT") == "info" and "OUTPUT_SPACE" not in diags
    # an unknown declaration is still an error
    bad = cube_io.Cube.parse(b'# FPSUP_OUTPUT_GAMMA "gamma99"\n' + _cube_text(table, size))
    diags_bad = {d.code: d.severity for d in cube_io.diagnose(bad)}
    assert diags_bad.get("OUTPUT_SPACE") == "error"


# ------------------------------------------------------------------ colours
SHARMA = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
    ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0009), 7.1792),
    ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0010), 7.1792),
    ((50.0, -0.001, 2.49), (50.0, 0.0009, -2.49), 4.8045),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize("lab1,lab2,want", SHARMA)
def test_ciede2000_golden_pairs(lab1, lab2, want):
    got = float(deltae.delta_e2000(np.array(lab1), np.array(lab2)))
    assert abs(got - want) < 1e-3
    back = float(deltae.delta_e2000(np.array(lab2), np.array(lab1)))
    assert abs(back - got) < 1e-9


def test_ciede2000_torch_matches_numpy():
    import torch
    rng = np.random.default_rng(0)
    a = np.stack([rng.uniform(20, 80, 500), rng.uniform(-60, 60, 500), rng.uniform(-60, 60, 500)], -1)
    b = a + rng.normal(0, 3, a.shape)
    np_val = deltae.delta_e2000(a, b)
    th_val = deltae.delta_e2000(torch.tensor(a), torch.tensor(b)).numpy()
    assert np.abs(np_val - th_val).max() < 1e-10


def test_upstream_colour_module_is_pinned():
    assert CS._upstream() is CS._upstream()          # cached, loaded once
    assert len(CS.gamuts()) >= 13
    with pytest.raises(ValueError):
        CS.transfer(np.array([0.5]), "not-a-curve")


def test_acescct_roundtrip():
    x = np.array([0.0, 0.001, 0.0078125, 0.18, 1.0, 8.0])
    code = CS.encode(x, "acescct")
    back = CS.decode(code, "acescct")
    assert np.abs(back - x).max() < 1e-12
    assert abs(CS.encode(np.array([0.18]), "acescct").item() - 0.41358840) < 1e-6


def test_space_conversion_neutral_is_neutral():
    grey = np.array([[0.18, 0.18, 0.18]])
    for space in ("p3d65", "linear-2020", "davinci-intermediate", "arri-logc4"):
        out = CS.convert(grey, "linear-709", space)
        back = CS.convert(out, space, "linear-709")
        assert np.abs(back - grey).max() < 1e-9
        assert np.abs(out[0] - out[0].mean()).max() < 1e-9   # a neutral stays neutral


def test_sample_sets_are_sane():
    set_ = sampler.samples("chart+dense")
    assert len(set_) > 3000
    assert set_.xs.min() >= -0.2 and set_.xs.max() < 1.6
    assert np.all(set_.weights > 0)
    assert set_.groups()["dense"] == 2720 + 340 + 297


def test_default_input_space_honours_metadata():
    size = 2
    cube = cube_io.Cube.parse(_cube_text(np.zeros((size, size, size, 3)), size)
                              .replace(b"LUT_3D_SIZE", b'# FPSUP_INPUT_GAMMA "linear"\nLUT_3D_SIZE'))
    assert sampler.default_input_space(cube) == "linear-709"


def test_camera_to_xyz_matrix_rules():
    assert np.array_equal(CS.camera_to_xyz_matrix("standard"), CS.CAM_TO_XYZ_STD)
    assert np.array_equal(CS.camera_to_xyz_matrix("off"), CS.CAM_TO_XYZ_OFF)
    # fp-sensor (Blackmagic Design) always uses CAM_TO_XYZ_STD (lvb.c L322-324)
    assert np.array_equal(CS.camera_to_xyz_matrix("off", gamut="fp-sensor"), CS.CAM_TO_XYZ_STD)
    assert np.array_equal(CS.camera_to_xyz_matrix("standard", gamut="fp-sensor"), CS.CAM_TO_XYZ_STD)
    with pytest.raises(ValueError):
        CS.camera_to_xyz_matrix("bogus")


def test_default_color_matrix_and_cube_input():
    size = 2
    raw = _cube_text(np.zeros((size, size, size, 3)), size)
    assert sampler.default_color_matrix(cube_io.Cube.parse(raw)) == "standard"
    cube_off = cube_io.Cube.parse(raw.replace(b"LUT_3D_SIZE", b'# FPSUP_COLOR_MATRIX "off"\nLUT_3D_SIZE'))
    assert sampler.default_color_matrix(cube_off) == "off"

    xs = np.array([[0.5, 0.25, 0.1]])
    assert np.allclose(sampler.cube_input(xs, sampler.CAMERA_LINEAR, color_matrix="off"), xs)
    std_709 = sampler.cube_input(xs, sampler.CAMERA_LINEAR, color_matrix="standard")
    want_709 = (xs @ CS.CAM_TO_XYZ_STD.T) @ CS.from_xyz_matrix("709").T
    assert np.allclose(std_709, want_709)
    # BMD path cancels CAM_TO_XYZ_STD regardless of color_matrix
    bmd_off = sampler.cube_input(xs, "blackmagic-design", color_matrix="off")
    bmd_std = sampler.cube_input(xs, "blackmagic-design", color_matrix="standard")
    assert np.allclose(bmd_off, bmd_std)
    assert np.allclose(bmd_std, CS.transfer(xs, "bmd-film"))


def test_identity_fit_with_standard_color_matrix_recovers_sensor_correction():
    from fitter import optimizer
    from core import isp_numpy
    cube = benchmarks.make("identity")
    res_std = optimizer.fit(cube, color_matrix="standard", adam=80, lbfgs=30, polish_rounds=1,
                            source_output="rec709-gamma24", isp_output="rec709-gamma24",
                            log=lambda *_: None)
    res_off = optimizer.fit(cube, color_matrix="off", adam=80, lbfgs=30, polish_rounds=1,
                            source_output="rec709-gamma24", isp_output="rec709-gamma24",
                            log=lambda *_: None)
    # Row-major Matrix 2 (normalised per row to factor out tone-table headroom scaling)
    # should closely recover inv(M709) @ CAM_TO_XYZ_STD (diagonal > 1.2).
    from_tbl = [0, 1, 2, 4, 3, 5, 7, 8, 6]
    m2_std = np.array([res_std.hw["m2"][i] for i in from_tbl], np.float64).reshape(3, 3) / 512.0
    m2_off = np.array([res_off.hw["m2"][i] for i in from_tbl], np.float64).reshape(3, 3) / 512.0
    m2_std_norm = m2_std / m2_std.sum(axis=1, keepdims=True)
    m2_off_norm = m2_off / m2_off.sum(axis=1, keepdims=True)
    assert np.all(np.diag(m2_std_norm) > 1.2), f"expected normalised diagonal > 1.2, got {np.diag(m2_std_norm)}"
    assert np.allclose(m2_off_norm, np.eye(3), atol=0.05), f"expected ~I for OFF matrix, got {m2_off_norm}"
    want = CS.from_xyz_matrix("709") @ CS.CAM_TO_XYZ_STD
    assert np.allclose(m2_std_norm, want, atol=0.02), f"m2_std_norm=\n{m2_std_norm}\nwant=\n{want}"
    assert res_std.stats.de00_mean < 0.15

    # On true sensor RGB targets, the Standard fit restores accurate colour while the OFF fit drifts severely
    set_ = sampler.samples("chart+dense")
    want_lab = sampler.target_lab(cube, set_.xs, color_matrix="standard",
                                  source_output="rec709-gamma24",
                                  isp_output="rec709-gamma24")
    de_std = float(deltae.delta_e2000(isp_numpy.packed_lab(res_std.payload, set_.xs), want_lab).mean())
    de_off = float(deltae.delta_e2000(isp_numpy.packed_lab(res_off.payload, set_.xs), want_lab).mean())
    assert de_std < 0.15 and de_off > 4.0
