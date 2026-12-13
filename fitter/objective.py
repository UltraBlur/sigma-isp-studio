"""The M9 colour objective (first version), shared by the fitter and reports.

All terms are relative to the original LUT, so a deliberately non-neutral grey
or skin tone in the look is preserved rather than "corrected".  Weights are
normalised (sum = 1) for the colour terms; the hardware regularisers keep their
own explicit scale (``1 / 3437`` for the old N=3437 baseline) so they do not
weaken automatically when the sample count grows.

    base   = sum(w_i d_i^2)
    tail   = t + sum(w_i max(d_i^2 - t, 0)) / 0.05      # weighted CVaR
    neutral= mean((dL*)^2 + 0.5 ((da*)^2 + (db*)^2))    # grey group
    skin   = mean(d_i^2)                                # skin proxy group
    color  = 0.85 base + 0.10 tail + 0.03 neutral + 0.02 skin
    total  = color + regularization

``tail`` is a training surrogate; the reported P95 / max are still the real
quantiles of the unweighted per-sample ΔE00.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VERSION = "v2"
LEGACY_N = 3437


@dataclass(frozen=True)
class LossConfig:
    base: float = 0.85
    tail: float = 0.10
    neutral: float = 0.03
    skin: float = 0.02
    tail_fraction: float = 0.95
    tail_scale: float = 0.05
    regularization_scale: float = 1.0 / LEGACY_N
    use_neutral: bool = True
    use_skin: bool = True
    version: str = VERSION

    def as_dict(self) -> dict:
        return dict(base=self.base, tail=self.tail, neutral=self.neutral,
                    skin=self.skin, tail_fraction=self.tail_fraction,
                    tail_scale=self.tail_scale,
                    regularization_scale=self.regularization_scale,
                    use_neutral=self.use_neutral, use_skin=self.use_skin,
                    version=self.version)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """``np.percentile`` analogue on sorted values with cumulative weights.

    Ties keep their sorted order (``searchsorted`` with ``side="left"``), matching
    the Torch implementation's ``detach`` threshold.
    """
    order = np.argsort(values, kind="stable")
    v = np.asarray(values, np.float64)[order]
    w = np.asarray(weights, np.float64)[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.percentile(v, 100 * q))
    target = q * cw[-1]
    idx = int(np.searchsorted(cw, target, side="left"))
    return float(v[min(idx, len(v) - 1)])


def color_terms(de00: np.ndarray, weights: np.ndarray, *,
                lab_delta: np.ndarray | None = None,
                neutral_mask: np.ndarray | None = None,
                skin_mask: np.ndarray | None = None,
                config: LossConfig | None = None) -> dict:
    """NumPy colour objective; used for tests, reports and the bench tool."""
    cfg = config or LossConfig()
    de = np.asarray(de00, np.float64).reshape(-1)
    w = np.asarray(weights, np.float64).reshape(-1)
    if de.shape != w.shape:
        raise ValueError("de00 and weights must have the same length")
    total = w.sum()
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    w = w / total
    d2 = de * de
    base = float(np.sum(w * d2))
    threshold = _weighted_quantile(d2, w, cfg.tail_fraction)
    tail = float(threshold + np.sum(w * np.maximum(d2 - threshold, 0.0)) / cfg.tail_scale)
    neutral = None
    if cfg.use_neutral and neutral_mask is not None and np.any(neutral_mask):
        if lab_delta is None:
            raise ValueError("neutral term needs the Lab deltas")
        ld = np.asarray(lab_delta, np.float64)[neutral_mask]
        neutral = float(np.mean(ld[:, 0] ** 2 + 0.5 * (ld[:, 1] ** 2 + ld[:, 2] ** 2)))
    skin = None
    if cfg.use_skin and skin_mask is not None and np.any(skin_mask):
        skin = float(np.mean(d2[skin_mask]))
    color = cfg.base * base + cfg.tail * tail
    if neutral is not None:
        color += cfg.neutral * neutral
    if skin is not None:
        color += cfg.skin * skin
    return dict(version=cfg.version, base=base, tail=tail, threshold=threshold,
                neutral=neutral, skin=skin, color=color,
                regularization_scale=cfg.regularization_scale)


def total(color: dict, regularization: float) -> float:
    return float(color["color"] + regularization * color["regularization_scale"])


def color_terms_torch(de, weights, *, lab_delta=None, neutral_mask=None,
                      skin_mask=None, config: LossConfig | None = None) -> dict:
    """Differentiable mirror of :func:`color_terms` for the PyTorch fitter."""
    import torch

    cfg = config or LossConfig()
    w = weights / weights.sum()
    d2 = de * de
    base = (w * d2).sum()

    order = torch.argsort(d2, stable=True)
    sorted_d2 = d2[order]
    sorted_w = w[order]
    cw = torch.cumsum(sorted_w, dim=0)
    target = torch.as_tensor(cfg.tail_fraction, dtype=cw.dtype) * cw[-1]
    idx = torch.clamp(torch.searchsorted(cw, target, right=False), 0, len(cw) - 1)
    threshold = sorted_d2[idx].detach()
    tail = threshold + (w * torch.clamp(d2 - threshold, min=0.0)).sum() / cfg.tail_scale

    neutral = None
    if cfg.use_neutral and neutral_mask is not None and bool(neutral_mask.any()):
        ld = lab_delta[neutral_mask]
        neutral = (ld[:, 0] ** 2 + 0.5 * (ld[:, 1] ** 2 + ld[:, 2] ** 2)).mean()
    skin = None
    if cfg.use_skin and skin_mask is not None and bool(skin_mask.any()):
        skin = d2[skin_mask].mean()

    color = cfg.base * base + cfg.tail * tail
    if neutral is not None:
        color = color + cfg.neutral * neutral
    if skin is not None:
        color = color + cfg.skin * skin
    return dict(base=base, tail=tail, threshold=threshold, neutral=neutral,
                skin=skin, color=color, regularization_scale=cfg.regularization_scale)
