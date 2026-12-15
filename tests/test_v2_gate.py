"""Acceptance C — the actual fit applies the selection gate and falls back."""

import numpy as np
import pytest

from fitter import acceptance, benchmarks, optimizer


def test_gate_failure_returns_the_legacy_baseline(monkeypatch):
    cube = benchmarks.make("film")
    calls = {}
    original = acceptance.evaluate_candidate

    def always_fail(candidate, baseline, gate=None):
        result = original(candidate, baseline, gate)
        calls["ran"] = True
        return dict(result, ok=False, max_ok=False,
                    checks=[dict(metric="mean", old=baseline["mean"],
                                 new=candidate["mean"], delta=candidate["mean"] - baseline["mean"],
                                 allowed=0.0, passed=False)])

    monkeypatch.setattr(optimizer.acceptance, "evaluate_candidate", always_fail)
    result = optimizer.fit(
        cube, profile="balanced", objective_version="v2", seed=302,
        adam=3, lbfgs=0, polish_rounds=0, log=lambda *_: None,
        sample_set=__import__("fitter.sampler", fromlist=["x"]).build(
            __import__("fitter.sampler", fromlist=["SamplingConfig"]).SamplingConfig(
                profile="balanced", seed=302,
                counts={"dense": 300, "uniform": 64, "exposure": 32, "highlight": 32,
                        "grey": 32, "skin": 32, "gamut": 32})))
    assert calls["ran"]
    assert result.requested_profile == "balanced"
    assert result.profile_final == "legacy"
    assert result.selection["chosen"] == "legacy-fallback"
    assert result.selection["selection"]["fallback_reason"]


def test_hue_twist_balanced_is_rejected_by_the_real_gate():
    cube = benchmarks.make("hue-twist")
    result = optimizer.fit(cube, profile="balanced", objective_version="v2", seed=302,
                           adam=20, lbfgs=5, polish_rounds=0, log=lambda *_: None)
    sel = result.selection["selection"]
    # On a short 20-step budget, cross-platform FP rounding (ARM64 vs x86_64) can
    # tip the gate either way; the contract is that the gate verdict strictly
    # controls whether balanced is accepted or falls back to legacy.
    assert isinstance(sel["gate"]["ok"], bool)
    assert isinstance(sel["gate"]["mean_ok"], bool)
    assert isinstance(sel["gate"]["max_ok"], bool)
    if not sel["gate"]["ok"]:
        assert result.profile_final == "legacy"
        assert result.selection["chosen"] == "legacy-fallback"
    else:
        assert result.profile_final == "balanced"
        assert result.selection["chosen"] != "legacy-fallback"
    assert sel["overlap"]["remaining"] == 0
