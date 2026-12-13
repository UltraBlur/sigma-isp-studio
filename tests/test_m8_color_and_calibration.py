"""M8 — colour definitions (ACES) and calibration domain correctness."""

import numpy as np
import pytest

from core import colorspace, isp_numpy
from fitter import calibrate_fpl as CAL, cli


# ------------------------------------------------------------------ M8.1 ACES
def test_ap0_to_ap1_matches_the_official_matrix_via_xyz():
    # both gamuts go through the upstream XYZ-D65 interface, so the D60
    # adaptation cancels and the result must be the published matrix.
    got = colorspace.from_xyz_matrix("aces-ap1") @ colorspace.to_xyz_matrix("aces-ap0")
    assert got == pytest.approx(colorspace.AP0_TO_AP1, abs=1e-9)
    assert np.allclose(got.sum(axis=1), 1.0)


def test_acescct_preset_is_ap1_not_ap0():
    assert colorspace.SPACES["acescct"] == ("aces-ap1", "acescct")
    # ACES2065-1 stays AP0: only the log preset changes
    assert colorspace.SPACES["linear-aces-ap0"] == ("aces-ap0", "linear")


def test_non_neutral_colour_sees_the_ap0_ap1_difference():
    # a saturated AP1 colour; treating it as AP0 changes it by a large amount
    ap1_linear = np.array([[0.30, 0.05, 0.02], [0.02, 0.30, 0.02], [0.02, 0.02, 0.30]])
    as_ap1 = colorspace.from_xyz(colorspace.to_xyz(ap1_linear, "linear-aces-ap0"), "xyz-d65")
    # identity trip via XYZ keeps codes only if the gamut is declared right
    xyz_from_ap1 = ap1_linear @ colorspace.to_xyz_matrix("aces-ap1").T
    codes_ap1 = xyz_from_ap1 @ colorspace.from_xyz_matrix("aces-ap1").T
    codes_ap0 = xyz_from_ap1 @ colorspace.from_xyz_matrix("aces-ap0").T
    assert np.abs(codes_ap1 - ap1_linear).max() < 1e-12
    assert np.abs(codes_ap0 - ap1_linear).max() > 0.05
    assert as_ap1.shape == ap1_linear.shape


def test_acescct_curve_roundtrips_independently_of_any_gamut():
    linear = np.array([0.0, 1e-4, 0.001, 0.0078125, 0.01, 0.18, 0.5, 1.0, 4.0])
    codes = colorspace.transfer(linear, "acescct")
    back = colorspace.transfer(codes, "acescct", inverse=True)
    assert np.allclose(back, linear, rtol=1e-12, atol=1e-15)
    # below the ACEScct break the curve is the published linear segment
    assert codes[0] == pytest.approx(0.0729055341958355)


def test_camera_enums_cannot_express_acescct_or_ap1():
    from core import jft_codec
    with pytest.raises(ValueError):
        jft_codec.map_camera_enums("aces", "acescct")
    with pytest.raises(ValueError):
        jft_codec.map_camera_enums("aces-ap1", "linear")
    # a plain ACES AP0 linear LUT is still expressible and keeps its identity
    assert jft_codec.map_camera_enums("aces", "linear") == (0, 3, 1, False)
    with pytest.raises(ValueError, match="cannot be expressed"):
        cli._fpsup_defaults_for_input_space("acescct")
    assert cli._fpsup_defaults_for_input_space("linear-aces-ap0")[:2] == ("aces", "linear")


# ------------------------------------------------------------------ M8.2 calibration
def test_linear_mid_grey_and_the_018_020_delta():
    lab018 = isp_numpy.linear709_to_lab(np.array([[0.18, 0.18, 0.18]]))[0]
    lab020 = isp_numpy.linear709_to_lab(np.array([[0.20, 0.20, 0.20]]))[0]
    assert lab018[0] == pytest.approx(49.496, abs=0.01)
    # the old bug: gamma-code interpretation gives L* 13.42
    assert isp_numpy.lab709(np.array([[0.18, 0.18, 0.18]]))[0, 0] == pytest.approx(13.422, abs=0.01)
    from core import deltae
    de = float(deltae.delta_e2000(lab018[None, :], lab020[None, :])[0])
    assert de == pytest.approx(2.3377, abs=0.005)


def test_calibration_stats_use_the_linear_domain_for_black_white_and_colour():
    cases = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.18, 0.18, 0.18],
                      [0.30, 0.05, 0.02]])
    identity = np.eye(3)
    stats = CAL.evaluate(identity, cases, cases)
    assert stats["before"]["de00_mean"] == pytest.approx(0.0, abs=1e-9)
    assert stats["after"]["de00_mean"] == pytest.approx(0.0, abs=1e-9)
    M = np.array([[1.1, -0.05, -0.05], [-0.04, 1.08, -0.04], [0.0, -0.08, 1.08]])
    changed = CAL.evaluate(M, cases @ np.linalg.inv(M).T, cases)
    assert changed["after"]["de00_mean"] < 1e-6
    assert changed["before"]["de00_mean"] > 0.4


def test_patch_means_happen_in_linear_light():
    """A box split between two codes must average linear light, not code."""
    codes = np.zeros((1, 8, 3))
    codes[:, :4] = 0.2
    codes[:, 4:] = 0.8
    linear = colorspace.decode(codes, "gamma24")
    box = [(0, 0, 8, 1)]
    mean_linear = CAL.patch_means(linear, box)[0, 0]
    expected = 0.5 * (0.2 ** 2.4 + 0.8 ** 2.4)
    assert mean_linear == pytest.approx(expected, abs=1e-12)
    assert not np.isclose(mean_linear, ((0.2 + 0.8) / 2) ** 2.4)


def _chart_image(patches) -> np.ndarray:
    image = np.zeros((160, 240, 3))
    for i, colour in enumerate(patches):
        row, col = divmod(i, 6)
        image[row * 40:(row + 1) * 40, col * 40:(col + 1) * 40] = colour
    return image


def test_reference_encoding_choice_is_explicit_and_changes_the_fit():
    from fitter import sampler
    camera = _chart_image(sampler.chart_linear())
    codes = colorspace.encode(camera, "gamma24")
    as_gamma24 = CAL.calibrate(camera, codes, reference_encoding="gamma24")
    as_srgb = CAL.calibrate(camera, codes, reference_encoding="srgb")
    assert as_gamma24["stats"]["after"]["de00_mean"] == pytest.approx(0.0, abs=1e-3)
    assert as_srgb["stats"]["after"]["de00_mean"] > 1.0
    assert as_gamma24["reference_encoding"] != as_srgb["reference_encoding"]


def test_unknown_reference_encoding_is_rejected():
    with pytest.raises(ValueError, match="unknown reference_encoding"):
        CAL.calibrate(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), reference_encoding="rec709")


# ------------------------------------------------------------------ M8.4 RAW paths
def test_decode_rejects_unknown_raw_and_exposure_modes():
    from server import decode
    with pytest.raises(ValueError, match="raw_mode"):
        decode.decode(b"", "x.dng", raw_mode="aces")
    with pytest.raises(ValueError, match="exposure_mode"):
        decode.decode(b"", "x.dng", exposure_mode="magic")


def test_color_managed_without_white_balance_is_refused():
    from server import decode, app as server_app
    sample_path = server_app.SAMPLES_DIR / "FPL00349.DNG"
    if not sample_path.is_file():
        pytest.skip("library/samples/FPL00349.DNG is not present")
    with pytest.raises(ValueError, match="cannot be combined"):
        decode.decode(sample_path.read_bytes(), sample_path.name,
                      wb_mode="none", raw_mode="color-managed")


def test_raw_native_and_color_managed_are_distinct_paths():
    from server import decode, app as server_app
    sample_path = server_app.SAMPLES_DIR / "FPL00349.DNG"
    if not sample_path.is_file():
        pytest.skip("library/samples/FPL00349.DNG is not present")
    data = sample_path.read_bytes()
    managed = decode.decode(data, sample_path.name, raw_mode="color-managed")
    native = decode.decode(data, sample_path.name, raw_mode="native")
    assert managed.decode_path == "raw-color-managed"
    assert native.decode_path == "raw-native"
    assert managed.exposure_strategy in ("thumb", "baseline", "none")
    # the thumb alignment is only meaningful on the colour-managed path; the
    # native path falls back to the DNG BaselineExposure (or none)
    assert native.exposure_strategy in ("baseline", "none")
    assert not np.allclose(managed.rgb, native.rgb)

    no_gain = decode.decode(data, sample_path.name, raw_mode="color-managed",
                            exposure_mode="none")
    assert no_gain.exposure_strategy == "none"
    assert no_gain.rgb.max() != pytest.approx(managed.rgb.max(), rel=1e-6)
