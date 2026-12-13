"""Candidate gating for profile upgrades (M9.5).

A new sampling/loss profile may replace the old default only when its
*selection* metrics do not degrade beyond these engineering thresholds::

    mean / P95 increment <= max(0.02 dE00, old * 5 %)
    over-white / grey P95 increment <= max(0.05 dE00, old * 10 %)
    max increment <= max(0.5 dE00, old * 20 %)

The thresholds are a starting point, not a validation of the camera: a single
image is neither a cross-scene nor a camera measurement.  The raw table is
always kept so the thresholds can be re-derived.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Gate:
    mean_abs: float = 0.02
    mean_rel: float = 0.05
    tail_abs: float = 0.05
    tail_rel: float = 0.10
    max_abs: float = 0.50
    max_rel: float = 0.20

    def as_dict(self) -> dict:
        return dict(mean_abs=self.mean_abs, mean_rel=self.mean_rel,
                    tail_abs=self.tail_abs, tail_rel=self.tail_rel,
                    max_abs=self.max_abs, max_rel=self.max_rel)


def _allowed(old: float, absolute: float, relative: float) -> float:
    return max(absolute, abs(old) * relative)


def evaluate_candidate(candidate: dict, baseline: dict, gate: Gate | None = None) -> dict:
    """Compare two metric dicts (mean / p95 / max, optionally over_white_p95 /
    grey_p95) and decide whether the candidate may replace the baseline.

    ``candidate`` and ``baseline`` use the keys ``mean``, ``p95``, ``max``;
    ``over_white_p95`` and ``grey_p95`` are optional tails.
    """
    g = gate or Gate()
    checks = []
    ok = True
    for key, absolute, relative in (("mean", g.mean_abs, g.mean_rel),
                                    ("p95", g.mean_abs, g.mean_rel)):
        old, new = float(baseline[key]), float(candidate[key])
        allowed = _allowed(old, absolute, relative)
        passed = (new - old) <= allowed
        ok = ok and passed
        checks.append(dict(metric=key, old=old, new=new, delta=new - old,
                           allowed=allowed, passed=passed))
    for key in ("over_white_p95", "grey_p95"):
        if key not in baseline or key not in candidate:
            continue
        old, new = float(baseline[key]), float(candidate[key])
        allowed = _allowed(old, g.tail_abs, g.tail_rel)
        passed = (new - old) <= allowed
        ok = ok and passed
        checks.append(dict(metric=key, old=old, new=new, delta=new - old,
                           allowed=allowed, passed=passed))
    old_max, new_max = float(baseline["max"]), float(candidate["max"])
    allowed = _allowed(old_max, g.max_abs, g.max_rel)
    max_passed = (new_max - old_max) <= allowed
    # a max regression flags the worst point but does not by itself upgrade
    checks.append(dict(metric="max", old=old_max, new=new_max, delta=new_max - old_max,
                       allowed=allowed, passed=max_passed))
    return dict(ok=ok and max_passed, mean_ok=ok, max_ok=max_passed,
                checks=checks, gate=g.as_dict(),
                note=("single-image engineering gate, not cross-scene or camera validation"))


def choose(candidates: dict, baseline: dict, gate: Gate | None = None) -> dict:
    """Pick the lowest-mean candidate that passes the gate; else keep the baseline.

    ``candidates`` maps name -> metric dict.  The baseline itself is always a
    fallback, so a failed experiment returns the legal old table with a reason.
    """
    table = {}
    passed = []
    for name, metrics in candidates.items():
        result = evaluate_candidate(metrics, baseline, gate)
        table[name] = result
        if result["ok"]:
            passed.append((float(metrics["mean"]), name))
    if not passed:
        return dict(chosen=None, fallback="baseline", table=table,
                    reason="no candidate passed the selection gate; keeping the old baseline")
    passed.sort()
    return dict(chosen=passed[0][1], fallback=None, table=table,
                reason=f"lowest selection mean among {len(passed)} passing candidates")
