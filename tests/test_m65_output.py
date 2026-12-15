"""M6.5 — the output encoding architecture (sRGB primaries, pure Gamma 2.2).

These tests are written against the hand-off table 6.5.3 *before* the
implementation exists.  The legacy Rec.709/Gamma 2.4 path stays available and
is pinned by the existing C-alignment tests; it is not the default anymore.
"""

import numpy as np
import pytest

from core import colorspace


def test_pure_gamma22_encode_018_and_code_05():
    # 0.18^(1/2.2) = 0.45865645..., 8-bit ~117
    assert colorspace.encode_output([0.18], "srgb-g22")[0] == pytest.approx(0.45865645, abs=1e-8)
    assert round(0.45865645 * 255) == 117
    # 0.5^2.2 = 0.21763764; the legacy 2.4 decode is 0.18946457
    assert colorspace.decode_output([0.5], "srgb-g22")[0] == pytest.approx(0.21763764, abs=1e-8)
    assert colorspace.decode_output([0.5], "rec709-gamma24")[0] == pytest.approx(0.18946457, abs=1e-8)


def test_22_codes_pass_through_the_srgb_viewer_and_24_converts_once():
    # a target 2.2 code shown on the sRGB-primaries / pure-2.2 viewer stays itself
    assert colorspace.display_code([0.5], "srgb-g22", "srgb")[0] == pytest.approx(0.5, abs=1e-12)
    # 709/2.4 code 0.5 -> 2.2 target -> the same viewer: 0.46946546, no second conversion
    target = colorspace.convert_output_code([0.5], "rec709-gamma24", "srgb-g22")[0]
    assert target == pytest.approx(0.46946546, abs=1e-8)
    assert colorspace.display_code([target], "srgb-g22", "srgb")[0] == pytest.approx(0.46946546, abs=1e-8)


def test_same_linear_colour_survives_each_encoding_definition():
    linear = np.array([0.0, 0.001, 0.18, 0.5, 1.0])
    for encoding in ("srgb-g22", "rec709-gamma24", "srgb"):
        codes = colorspace.encode_output(linear, encoding)
        back = colorspace.decode_output(codes, encoding)
        assert np.allclose(back, linear, rtol=1e-12, atol=1e-15), encoding


def test_standard_srgb_keeps_the_piecewise_curve():
    # the standard sRGB preset must not be rewritten as a pure power curve
    assert colorspace.decode_output([0.04045], "srgb")[0] == pytest.approx(0.0031308, abs=1e-7)
    assert colorspace.decode_output([0.5], "srgb")[0] == pytest.approx(0.21404114, abs=1e-8)
    assert colorspace.encode_output([0.0031308], "srgb")[0] == pytest.approx(0.04045, abs=1e-7)


def test_unknown_output_encoding_is_rejected():
    with pytest.raises(ValueError, match="output encoding"):
        colorspace.encode_output([0.5], "srgb-g24")
    with pytest.raises(ValueError, match="output encoding"):
        colorspace.decode_output([0.5], "gamma24")


def test_display_code_p3_is_a_single_22_round_trip():
    # 2.2 code -> linear 709 -> P3 linear -> 2.2 code, one conversion each way
    code = np.array([0.5, 0.25, 0.8])
    p3 = colorspace.display_code(code, "srgb-g22", "display-p3")
    back = colorspace.display_code(p3, "srgb-g22", "display-p3", inverse=True)
    assert np.allclose(back, code, rtol=1e-10, atol=1e-10)
    # and the P3 value is not a pure per-channel power of the input (matrix involved)
    assert not np.allclose(p3, code)


def test_output_code_to_lab_is_encoding_consistent():
    from core import isp_numpy
    lin = np.array([[0.18, 0.18, 0.18], [0.5, 0.2, 0.05], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    code22 = colorspace.encode_output(lin, "srgb-g22")
    code24 = colorspace.encode_output(lin, "rec709-gamma24")
    lab22 = isp_numpy.output_code_to_lab(code22, "srgb-g22")
    lab24 = isp_numpy.output_code_to_lab(code24, "rec709-gamma24")
    assert np.allclose(lab22, lab24, atol=1e-9)
    # 0.5 on the pure 2.2 definition is L* 53.7755 (the old 2.4 function: 50.6244)
    probe = isp_numpy.output_code_to_lab(np.array([[0.5] * 3]), "srgb-g22")[0, 0]
    assert probe == pytest.approx(53.7755, abs=0.001)
    assert isp_numpy.lab709(np.array([[0.5] * 3]))[0, 0] == pytest.approx(50.6244, abs=0.001)


def test_torch_output_lab_matches_numpy_and_has_finite_gradients():
    import torch
    from core import isp_numpy, isp_torch
    rng = np.random.default_rng(5)
    codes = rng.random((16, 3))
    torch_codes = torch.as_tensor(codes, dtype=torch.float64).requires_grad_(True)
    torch_lab = isp_torch.output_code_to_lab(torch_codes, "srgb-g22")
    np_lab = isp_numpy.output_code_to_lab(codes, "srgb-g22")
    assert np.allclose(torch_lab.detach().numpy(), np_lab, atol=1e-12)
    torch_lab.sum().backward()
    assert torch.isfinite(torch_codes.grad).all()


def test_shader_and_front_end_carry_the_output_configuration():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    frag = (root / "web/shaders/sigma_isp.frag").read_text()
    assert "uniform int uOutputEncoding" in frag
    # the sRGB canvas only applies the legacy power ratio for a 2.4 output
    assert "if (uOutputEncoding == 1)" in frag
    assert "safe_pow3(code, 2.4)" not in frag.split("uDisplayMode == 2")[1].split("}")[0]
    js = (root / "web/app.js").read_text()
    for token in ("source_output:", "isp_output:", "objective_version:",
                  "uOutputEncoding", "getIspOutput", "getTransformFingerprint"):
        assert token in js, token
    html = (root / "web/index.html").read_text()
    assert 'id="cubeSourceOutput"' in html
    # the delivery target is fixed to the camera contract: no 2.2 selector
    assert 'id="ispOutput"' not in html
    assert 'Rec.709 / Gamma 2.4（固定）' in html
    assert 'const FIT_OBJECTIVE = "v2"' in js
    assert 'state.ispOutput = "rec709-gamma24"' in js
