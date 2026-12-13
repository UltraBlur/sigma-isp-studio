"""M7.2/M7.3 — the native Q20 chart and the unified evaluation service.

These tests pin the two things the old export path got wrong:

* the target must be the camera's own 72 Q20 samples (not the classic sRGB
  ColorChecker);
* the evaluated target and the exported prediction must be different objects,
  and the header statistics must be the camera's ΔE76 protocol (with its own
  95th-percentile rule and half-up rounding), not a value reconstructed from a
  self-comparison.
"""

import numpy as np
import pytest

from core import checker, cube_io, isp_numpy, isp_params as K, jft_codec, paths, synth
from fitter import benchmarks, evaluation, sampler


def test_native_checker_file_is_the_pinned_one():
    cs = checker.load()
    assert cs.chart.shape == (72, 3) and cs.grey.shape == (168, 3)
    assert cs.sha256 == checker.CHECKER_Q20_SHA256
    assert np.allclose(cs.chart[24], (0.15204811, 0.08753967, 0.06311989), atol=5e-9)
    assert float(cs.chart.max()) == pytest.approx(1.7938909530639648, rel=1e-12)
    # 5 of the 72 camera samples are above 1.0: the chart must not be clipped on entry
    assert int((cs.chart.max(axis=1) > 1).sum()) == 5


def test_native_checker_differs_from_the_classic_srgb_chart():
    classic = sampler.chart_linear()                 # 24 sRGB-decoded patches
    native = checker.load().chart[24:48]
    assert np.abs(classic - native).max() > 0.1


def test_missing_or_changed_checker_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CHECKER_Q20", tmp_path / "absent.bin")
    with pytest.raises(FileNotFoundError):
        checker.load()
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\0" * checker.CHECKER_Q20_BYTES)
    monkeypatch.setattr(paths, "CHECKER_Q20", bad)
    with pytest.raises(ValueError, match="changed|bytes, expected"):
        checker.load()


def test_protocol_p95_is_the_camera_rule():
    values = np.arange(72, dtype=np.float64)          # d[67] = 67, d[68] = 68
    assert evaluation.protocol_p95(values) == pytest.approx(67.45)
    assert evaluation.protocol_p95(values[::-1]) == pytest.approx(67.45)
    assert evaluation.protocol_p95(np.array([5.0])) == pytest.approx(5.0)
    assert evaluation.protocol_p95(np.arange(10, dtype=np.float64)) == pytest.approx(8.55)


def test_half_up_rounding_matches_the_camera_not_python():
    # conv.c conv_round: non-negative half away from zero
    assert jft_codec.round_half_up(0.5) == 1
    assert jft_codec.round_half_up(1.5) == 2
    assert jft_codec.round_half_up(2.5) == 3        # Python's round(2.5) == 2
    assert round(2.5) == 2
    assert jft_codec.round_half_up(0.0) == 0
    for value in (0.005, 0.015, 0.025):
        assert jft_codec.round_half_up(100 * value) == int(np.floor(100 * value + 0.5))


def _payload_from_cube_like():
    # a deliberately unrelated table: identity hardware against a hue-twisted LUT
    return synth.identity_payload()


def test_evaluation_shows_a_real_error_and_an_independent_reference():
    cube = benchmarks.make("hue-twist")
    source = evaluation.EvaluationSource.from_cube(cube)
    transform = evaluation.Transform("camera-linear", "off")
    payload = _payload_from_cube_like()
    ev = evaluation.evaluate_export(payload, source, transform=transform, include_chart=True)

    assert ev.target_status == "evaluated"
    assert ev.protocol["de76_mean"] > 1.0
    assert ev.protocol["match"] < 100
    assert ev.validation["de00_mean"] > 1.0
    # target and prediction are actually different colours
    t = np.asarray(ev.per_sample["target_codes"])
    f = np.asarray(ev.per_sample["fit_codes"])
    assert np.abs(t - f).max() > 0.05

    # independent recomputation of the protocol metric
    xs = checker.chart()
    want = np.clip(cube.apply(xs), 0, 1)
    fit_codes = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(payload)), 0, 1)
    d76 = np.sqrt(np.sum((isp_numpy.lab709(fit_codes) - isp_numpy.lab709(want)) ** 2, axis=-1))
    assert ev.protocol["de76_mean"] == pytest.approx(float(d76.mean()), abs=1e-12)
    assert ev.protocol["de76_p95"] == pytest.approx(evaluation.protocol_p95(d76), abs=1e-12)
    assert ev.protocol["match"] == jft_codec.match_percent(float(d76.mean()))


def test_jfc1_is_the_middle_24_and_only_optional():
    cube = benchmarks.make("saturated")
    payload = _payload_from_cube_like()
    with_chart = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                             include_chart=True)
    without = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                         include_chart=False)
    assert without.chart is None
    assert with_chart.protocol == without.protocol
    patches = with_chart.chart["patches"]
    assert len(patches) == 48
    t = np.asarray(with_chart.per_sample["target_codes"])[24:48]
    f = np.asarray(with_chart.per_sample["fit_codes"])[24:48]
    for i, word in enumerate(patches):
        expected = t[i // 2] if i % 2 == 0 else f[i // 2]
        q = np.floor(np.clip(expected, 0, 1) * 255 + 0.5).astype(int)
        assert word == ((q[0] << 24) | (q[1] << 16) | (q[2] << 8) | 0xFF)
    assert with_chart.chart["match"] == with_chart.protocol["match"]


def test_no_reference_lut_means_no_metrics_and_no_chart():
    ev = evaluation.evaluate_export(synth.identity_payload(),
                                    evaluation.EvaluationSource.none("placeholder identity cube"),
                                    include_chart=True)
    assert ev.target_status == "no_reference_lut"
    assert ev.protocol is None and ev.validation is None and ev.chart is None
    assert evaluation.header_stats(ev) == (0.0, 0.0, 0.0)
    assert "not evaluated" in ev.reason


def test_stale_source_bytes_are_rejected():
    cube = benchmarks.make("film")
    payload = _payload_from_cube_like()
    with pytest.raises(ValueError, match="source LUT bytes changed"):
        evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                   source_bytes=b"TITLE nope\nLUT_3D_SIZE 2\n")


def test_transform_changes_the_target_and_is_recorded():
    cube = benchmarks.make("identity")
    payload = _payload_from_cube_like()
    a = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                   transform=evaluation.Transform("camera-linear", "off"))
    b = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                   transform=evaluation.Transform("rec709-gamma24", "standard"))
    assert a.transform != b.transform
    assert a.protocol["de76_mean"] != b.protocol["de76_mean"]
    assert a.transform["input_space"] == "camera-linear"
    assert b.transform["color_matrix"] == "standard"


def test_validation_groups_cover_72_and_over_white():
    cube = benchmarks.make("film")
    ev = evaluation.evaluate_export(_payload_from_cube_like(),
                                    evaluation.EvaluationSource.from_cube(cube))
    groups = {g["group"]: g for g in ev.validation["groups"]}
    assert groups["chart-ev-1"]["n"] == groups["chart-ev0"]["n"] == groups["chart-ev+1"]["n"] == 24
    assert groups["over-white"]["n"] == 5
    assert sum(g["n"] for g in ev.validation["groups"] if g["group"] != "over-white") == 72


def test_q20_exposure_groups_are_half_double_and_keep_sub_code_error():
    cs = checker.load()
    group = cs.chart.reshape(3, 24, 3)
    # rows 0..23 = -1 EV, 24..47 = 0 EV, 48..71 = +1 EV, quantised to Q20
    assert np.allclose(group[1], group[0] * 2.0, atol=2 / (1 << 20))
    assert np.allclose(group[2], group[1] * 2.0, atol=2 / (1 << 20))
    assert np.allclose(group[2], group[0] * 4.0, atol=4 / (1 << 20))


def test_over_white_inputs_reach_the_cube_unclipped():
    from fitter import benchmarks
    cube = benchmarks.make("identity")
    ev = evaluation.evaluate_export(
        synth.identity_payload(), evaluation.EvaluationSource.from_cube(cube),
        include_chart=True)
    # the 1.794 peak enters the transform unclipped (never clamped to 1 or 1.2)
    assert ev.clip["input_max"] > 1.7
    assert ev.clip["inputs_above_one"] >= 5
    # the .cube's own 0..1 domain is the camera's behaviour, not our pre-clip
    assert ev.clip["target_out_of_unit"] == 0


def test_protocol_match_rounds_to_100_for_a_tiny_real_error():
    # 0.004 mean dE76 -> m100 = 0 -> match 100; it is not artificially capped
    assert jft_codec.match_percent(0.004) == 100
    assert jft_codec.match_percent(0.06) == 99
    assert jft_codec.match_percent(1.0) == 90
