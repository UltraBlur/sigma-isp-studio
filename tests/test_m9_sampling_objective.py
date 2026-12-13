"""M9.2/M9.4 — multi-distribution sampling, the weighted objective and safe inputs."""

import numpy as np
import pytest
import torch

from core import checker, oracle, synth
from fitter import benchmarks, objective, optimizer, sampler


@pytest.fixture(scope="module")
def balanced():
    return sampler.build(sampler.SamplingConfig(profile="balanced", seed=302), orc=oracle.default())


def test_balanced_budgets_and_group_weights(balanced):
    assert len(balanced) == 8805
    assert balanced.groups() == {
        "dense": 3357, "uniform": 2048, "exposure": 1024, "highlight": 1024,
        "grey": 256, "chart": 72, "skin": 512, "gamut": 512,
    }
    assert float(balanced.weights.sum()) == pytest.approx(1.0, abs=1e-12)
    gw = balanced.summary()["group_weights"]
    # balanced (no real images) divides the other budgets by 0.90
    assert gw["dense"] == pytest.approx(0.25 / 0.90, rel=1e-6)
    assert gw["chart"] == pytest.approx(0.08 / 0.90, rel=1e-6)
    assert "real" not in gw


def test_group_geometry(balanced):
    by = {g: balanced.xs[[n == g for n in balanced.names]] for g in balanced.groups()}
    assert np.all((by["uniform"] >= 0) & (by["uniform"] <= 1))
    assert np.all(np.abs(by["chart"] - checker.chart()) < 1e-12)
    assert by["grey"].min() == 0.0
    # exposure: peak = 0.18 * 2^EV, EV in -8..+2 (plus jitter)
    peaks = by["exposure"].max(axis=1)
    assert peaks.max() <= 0.18 * 2 ** 2 * 1.2
    assert peaks.min() >= 0.18 * 2 ** -8 * 0.5
    # highlights: both single- and multi-channel, above 1 and up to ~4
    hl = by["highlight"]
    single = np.sum((hl > 0.99).sum(axis=1) == 1)
    multi = np.sum((hl > 0.99).sum(axis=1) > 1)
    assert single > 100 and multi > 100
    assert hl.max() > 3.5
    gamut = by["gamut"]
    assert np.isclose(gamut.max(), 1.0, atol=1e-6)


def test_seed_is_stable_and_matters():
    a = sampler.build(sampler.SamplingConfig(profile="balanced", seed=7), orc=oracle.default())
    b = sampler.build(sampler.SamplingConfig(profile="balanced", seed=7), orc=oracle.default())
    c = sampler.build(sampler.SamplingConfig(profile="balanced", seed=8), orc=oracle.default())
    assert np.array_equal(a.xs, b.xs)
    assert a.index_digest == b.index_digest
    assert not np.array_equal(a.xs, c.xs)


def test_adaptive_requires_images_and_weights_scenes_equally():
    with pytest.raises(sampler.SamplingError, match="requires at least one"):
        sampler.build(sampler.SamplingConfig(profile="adaptive"))
    rng = np.random.default_rng(4)
    img1 = rng.random((5000, 3))
    img2 = rng.random((5000, 3)) * 0.5
    config = sampler.SamplingConfig(profile="adaptive", seed=11, images=(img1, img2),
                                    counts={"real": 1000})
    set_ = sampler.build(config, orc=oracle.default())
    real = np.array([n == "real" for n in set_.names])
    assert real.sum() == 1000
    sources = set_.summary()["meta"]["real"]["sources"]
    assert [s["n"] for s in sources] == [500, 500]
    assert abs(float(set_.weights.sum()) - 1.0) < 1e-12


def test_invalid_images_are_rejected():
    bad = np.full((100, 3), np.nan)
    with pytest.raises(sampler.SamplingError, match="non-finite"):
        sampler.build(sampler.SamplingConfig(profile="adaptive", images=(bad,)))
    tiny = np.ones((4, 3))
    with pytest.raises(sampler.SamplingError, match="too small"):
        sampler.build(sampler.SamplingConfig(profile="adaptive", images=(tiny,)))
    black = np.zeros((100, 3))
    with pytest.raises(sampler.SamplingError, match="all-black"):
        sampler.build(sampler.SamplingConfig(profile="adaptive", images=(black,)))
    with pytest.raises(sampler.SamplingError, match="empty"):
        sampler.build(sampler.SamplingConfig(profile="balanced",
                                             counts={"uniform": 0}))


def test_audit_reports_duplicates_and_range():
    xs = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [2.0, 0.5, 0.5]])
    set_ = sampler.SampleSet(xs=xs, names=["a", "a", "a"], weights=np.ones(3))
    report = sampler.audit(set_)
    assert report["duplicates"] == {"a": 1}
    assert report["over_white"] == 1
    assert report["issues"] == []


def test_numpy_objective_terms_and_group_switches():
    de = np.array([0.1, 0.2, 0.3, 2.0, 1.0])
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    lab_delta = np.array([[0.1, 0.05, 0.0], [0, 0, 0], [0, 0, 0], [1, 0.5, 0.5], [0.2, 0, 0]])
    neutral = np.array([True, False, False, False, False])
    skin = np.array([False, True, False, False, False])
    on = objective.color_terms(de, w, lab_delta=lab_delta, neutral_mask=neutral,
                               skin_mask=skin)
    off = objective.color_terms(de, w, lab_delta=lab_delta, neutral_mask=neutral,
                                skin_mask=skin,
                                config=objective.LossConfig(use_neutral=False, use_skin=False))
    assert on["base"] == pytest.approx(np.mean(de ** 2))
    assert on["neutral"] == pytest.approx(0.01125)
    assert on["skin"] == pytest.approx(0.04)
    assert on["color"] != off["color"]
    assert on["threshold"] == pytest.approx(objective._weighted_quantile(de ** 2, w, 0.95))


def test_torch_and_numpy_objective_agree():
    rng = np.random.default_rng(3)
    de = rng.random(50) * 2
    w = rng.random(50)
    w = w / w.sum()
    ld = rng.random((50, 3))
    nm = np.zeros(50, bool)
    nm[:5] = True
    sm = np.zeros(50, bool)
    sm[5:9] = True
    cfg = objective.LossConfig()
    n = objective.color_terms(de, w, lab_delta=ld, neutral_mask=nm, skin_mask=sm, config=cfg)
    t = objective.color_terms_torch(torch.as_tensor(de), torch.as_tensor(w),
                                    lab_delta=torch.as_tensor(ld),
                                    neutral_mask=torch.as_tensor(nm),
                                    skin_mask=torch.as_tensor(sm), config=cfg)
    for key in ("base", "tail", "neutral", "skin", "color"):
        assert float(t[key]) == pytest.approx(n[key], rel=1e-10, abs=1e-12)


def test_v2_fit_runs_and_keeps_the_legacy_candidate_pool():
    cube = benchmarks.make("s-curve")
    set_ = sampler.build(sampler.SamplingConfig(
        profile="balanced", seed=302, counts={"real": 0, "uniform": 256, "exposure": 128,
                                              "highlight": 128, "grey": 32, "skin": 64,
                                              "gamut": 64, "dense": 600}),
        orc=oracle.default())
    result = optimizer.fit(cube, adam=5, lbfgs=0, polish_rounds=0,
                           objective_version="v2", sample_set=set_, log=lambda *_: None)
    assert result.objective_version == "v2"
    assert result.selection["chosen"] in [c["name"] for c in result.selection["candidates"]]
    assert result.stats.de00_mean >= 0
    assert result.payload and len(result.payload) == 12580
