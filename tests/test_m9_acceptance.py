"""M9.5 — the candidate gate never upgrades on a regression."""

import pytest

from fitter import acceptance


BASE = dict(mean=0.20, p95=0.40, max=0.90, over_white_p95=0.50, grey_p95=0.30)


def test_improvement_passes_and_is_chosen():
    cand = dict(mean=0.15, p95=0.30, max=0.95)
    result = acceptance.evaluate_candidate(cand, BASE)
    assert result["ok"]
    choice = acceptance.choose({"new": cand, "worse": dict(BASE, mean=0.5)}, BASE)
    assert choice["chosen"] == "new"


def test_small_regressions_within_the_tolerance_pass():
    cand = dict(mean=0.21, p95=0.42, max=1.0)
    assert acceptance.evaluate_candidate(cand, BASE)["ok"]
    # relative 5 % / 10 %: 0.02 mean delta is exactly the allowance
    cand = dict(mean=0.220001, p95=0.44, max=1.0)
    assert not acceptance.evaluate_candidate(cand, BASE)["ok"]


def test_max_only_regression_is_flagged_and_blocks_upgrade():
    cand = dict(mean=0.15, p95=0.30, max=1.5)
    result = acceptance.evaluate_candidate(cand, BASE)
    assert result["mean_ok"] and not result["max_ok"] and not result["ok"]
    assert acceptance.choose({"new": cand}, BASE)["chosen"] is None


def test_tail_groups_use_their_own_thresholds():
    cand = dict(mean=0.15, p95=0.30, max=0.9, over_white_p95=0.60, grey_p95=0.34)
    result = acceptance.evaluate_candidate(cand, BASE)
    # over-white 0.10 > max(0.05, 0.05) -> fails; grey 0.04 <= 0.05 -> passes
    over = next(c for c in result["checks"] if c["metric"] == "over_white_p95")
    grey = next(c for c in result["checks"] if c["metric"] == "grey_p95")
    assert not over["passed"] and grey["passed"]


def test_all_failing_returns_the_baseline_with_a_reason():
    choice = acceptance.choose({"bad": dict(BASE, mean=9.0)}, BASE)
    assert choice["chosen"] is None and choice["fallback"] == "baseline"
    assert "keeping the old baseline" in choice["reason"]
