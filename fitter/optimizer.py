"""Offline high-precision ``.cube`` -> ``.JFT`` fitter.

Three stages, per HANDOFF §4 / M2:

1. **Hot start from the camera's own fit.**  ``jf_host_untied`` (the C golden
   oracle) is run on exactly the samples the fitter uses, so the result can
   never be worse than what the camera itself would produce.
2. **PyTorch ΔE2000 refinement.**  All 148 parameters are optimised with
   autograd (Adam, then L-BFGS) on ΔE00² plus the hardware's own regularisers:
   CEQ hue-order hinge, CEQ smoothness, curve-edit cost and box bounds.
3. **Quantisation-aware polish.**  The continuous result is quantised to the
   hardware integers, then the discrete fields (matrices, YCbCr, CEQ L/S) are
   searched ±1 with the *real packed* chain as the cost, and the CKNEE is kept
   only when it lowers that cost.

Everything the fitter decides is reported; nothing is silently clamped.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from core import cube_io, deltae, isp_numpy, isp_params as K, jft_codec, oracle
from core import isp_torch
from . import sampler

DT = torch.float64


@dataclass
class Stats:
    de00_mean: float
    de00_p95: float
    de00_max: float
    de76_mean: float
    match: int

    def as_dict(self) -> dict:
        return dict(de00_mean=round(self.de00_mean, 4), de00_p95=round(self.de00_p95, 4),
                    de00_max=round(self.de00_max, 4), de76_mean=round(self.de76_mean, 4),
                    match=self.match)


@dataclass
class FitResult:
    cube: cube_io.Cube
    hw: dict
    payload: bytes
    stats: Stats
    baseline: Stats
    input_space: str
    samples: dict
    log: list[str] = field(default_factory=list)
    seconds: float = 0.0
    sample_de00: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sample_names: list[str] = field(default_factory=list)
    color_matrix: str = "off"

    def receipt(self) -> dict:
        return dict(format="sigma-isp-jft-v1", cube=self.cube.summary(),
                    input_space=self.input_space, color_matrix=self.color_matrix,
                    samples=self.samples,
                    stats=self.stats.as_dict(), camera_baseline=self.baseline.as_dict(),
                    knee=bool(self.hw.get("knee")), shift=self.hw["shift"],
                    fp_l_issues=jft_codec.fp_l_issues(self.hw),
                    payload_sha256=jft_codec.sha_prefix(self.payload),
                    seconds=round(self.seconds, 2), log=self.log)


# ------------------------------------------------------------------ utilities
def _stats(pred_lab: np.ndarray, want_lab: np.ndarray, w) -> Stats:
    de00 = deltae.delta_e2000(pred_lab, want_lab)
    de76 = np.sqrt(np.sum((pred_lab - want_lab) ** 2, axis=-1))
    return Stats(float(de00.mean()), float(np.percentile(de00, 95)), float(de00.max()),
                 float(de76.mean()), jft_codec.match_percent(float(de76.mean())))


def _bounds() -> tuple[np.ndarray, np.ndarray]:
    lo = np.full(K.NP, -np.inf)
    hi = np.full(K.NP, np.inf)
    # fp L 3.02 runs matrix shift 0 only, so the bound *is* the signed 11-bit
    # Q9 range: rounding inside it can never push the quantiser to another shift.
    lo[:18], hi[:18] = -1024 / 512, 1023 / 512
    lo[18:45], hi[18:45] = -0.6, 0.6
    lo[45], hi[45] = 0.0, 4095 / 4096
    lo[46], hi[46] = 0.0, 4095 / 4096
    lo[47], hi[47] = -511 / 512, 511 / 512
    lo[48], hi[48] = 0.0, 1023 / 512
    lo[49], hi[49] = 0.0, 1023 / 512
    lo[50], hi[50] = -511 / 512, 511 / 512
    lo[51:75], hi[51:75] = -90.0, 90.0
    lo[75:99], hi[75:99] = 0.0, 4.0
    lo[99:123], hi[99:123] = 0.0, 4.0
    lo[123:140], hi[123:140] = 0.0, 1.0
    lo[K.NK:K.NK + 8:2], hi[K.NK:K.NK + 8:2] = 0.0, K.KMAX     # the four knees
    lo[K.NK + 1:K.NK + 8:2], hi[K.NK + 1:K.NK + 8:2] = 0.0, K.SMAX  # the four slopes
    return lo, hi


def _loss(P, xs, want, w, bt, *, w_mono=10.0):
    """The camera fitter's cost structure (jfit.c jf_resid + jf_tail), with ΔE00.

    ``jfit.c`` sums the squared residuals: 3n data terms, then 72 CEQ
    smoothness, 27 curve-edit and 24 hue-order hinge terms.  Keeping *sums*
    (not means) is what makes the regularisers weigh the same as they do on the
    camera; using means quietly multiplies every tail term by the sample count.
    """
    pred = isp_torch.lab_from_params(xs, P, bt)
    de = deltae.delta_e2000(pred, want)
    data = (w * de * de).sum()

    dh, gs, gl = P[51:75], P[75:99], P[99:123]

    # 72: CEQ smoothness (hue weight 0.02, saturation / luma 2.0 -- jf_tail)
    smooth = 0.02 * ((dh - torch.roll(dh, -1)) ** 2).sum()
    smooth = smooth + 2.0 * ((gs - torch.roll(gs, -1)) ** 2).sum()
    smooth = smooth + 2.0 * ((gl - torch.roll(gl, -1)) ** 2).sum()

    # 27: curve edits (2.0 per knot) plus a light second-difference smoothness
    knots = P[18:45].reshape(3, K.KFIT_KN)
    curve = 2.0 * (knots * knots).sum()
    curve = curve + 0.05 * ((knots[:, 2:] - 2 * knots[:, 1:-1] + knots[:, :-2]) ** 2).sum()

    # 24: the hue-order hinge (1 deg short costs w_mono)
    gap = 15.0 + torch.roll(dh, -1) - dh
    hinge = torch.clamp(K.HUE_FIT - gap, min=0.0) * w_mono
    hinge = (hinge * hinge).sum()

    lo, hi = _bounds()
    lo_t = torch.as_tensor(lo, dtype=DT)
    hi_t = torch.as_tensor(hi, dtype=DT)
    over = torch.clamp(P - hi_t, min=0.0) + torch.clamp(lo_t - P, min=0.0)
    # yr and yb are individually bounded but must also leave room for yg:
    # the quantiser states YCMAT Y as yr + yg + yb == 4096, so yr + yb <= 4095
    over = over + torch.clamp(P[45] + P[46] - 4095.0 / 4096.0, min=0.0).reshape(1)
    box = 1e6 * (over * over).sum()

    # Dividing the whole cost by the sample count leaves the optimum unchanged
    # (every term scales together) but keeps the optimiser's steps in a sane range.
    total = data + smooth + curve + hinge + box
    return total / xs.shape[0], de.detach()


def _packed_lab(pay: bytes, xs) -> np.ndarray:
    return isp_numpy.packed_lab(pay, xs)


def _packed_stats(hw, xs, want) -> tuple[Stats, bytes]:
    pay = K.payload(hw)
    return _stats(_packed_lab(pay, xs), want, None), pay


def _project_params(P: np.ndarray) -> np.ndarray:
    """Project a continuous parameter vector onto the hardware's legal set.

    The optimiser's box penalty is soft, so a run can end a hair outside; the
    quantiser must never be asked to pack an illegal table.  Only the two
    joints the camera actually couples are touched (the YCMAT sum and the box).
    """
    had_knee = K.knee_on(P)
    lo, hi = _bounds()
    P = np.clip(np.asarray(P, np.float64), lo, hi).copy()
    P[45] = min(P[45], 4095.0 / 4096.0)
    P[46] = min(P[46], 4095.0 / 4096.0 - P[45])
    if not had_knee:
        P[K.NK:] = [K.KNEE_OFF, 1.0] * 4
    return P


# ------------------------------------------------------------------ the fit
def fit(cube: cube_io.Cube, *, input_space: str | None = None,
        color_matrix: str = "off", kind: str = "chart+dense",
        adam: int = 200, lbfgs: int = 60, polish_rounds: int = 2, orc=None,
        log=print) -> FitResult:
    if color_matrix not in ("standard", "off"):
        raise ValueError(f"unknown color_matrix {color_matrix!r}; expected 'standard' or 'off'")
    t0 = time.perf_counter()
    orc = orc or oracle.default()
    space = input_space or sampler.default_input_space(cube)
    bt = sampler.cube_base_tone(cube, space, color_matrix=color_matrix)
    set_ = sampler.samples(kind, orc=orc)
    want, code_out, code_in = sampler.measure(cube, set_, space, color_matrix=color_matrix)

    xs_np = set_.xs
    w_np = set_.weights
    xs = torch.as_tensor(xs_np, dtype=DT)
    want_t = torch.as_tensor(want, dtype=DT)
    w_t = torch.as_tensor(w_np / w_np.mean(), dtype=DT)
    bt_t = torch.as_tensor(bt, dtype=DT)
    lines: list[str] = [f"samples: {len(set_)} {set_.groups()}",
                        f"input space: {space}", f"color matrix: {color_matrix}"]

    # ---- stage 1: the camera's own fit as the hot start
    P0 = K.neutral_params()
    try:
        _, P1, evals = orc.untied(P0, bt, xs_np, want, np.sqrt(w_np), iters=40, knee=False)
        lines.append(f"stage 1: jf_host_untied -> evals {evals[0]}, steps {evals[1]}")
    except Exception as exc:                    # pragma: no cover - defensive
        lines.append(f"stage 1: oracle fit failed ({exc}); starting neutral")
        P1 = P0.copy()
    P1_proj = _project_params(P1)
    if not np.allclose(P1_proj[:18], P1[:18]):
        lines.append("stage 1: projected oracle matrices to fp L shift=0 11-bit range before refinement")
    P1 = P1_proj
    base_hw = K.quantise(P1, bt)
    if base_hw["shift"] != 0:
        raise ValueError(f"quantiser chose matrix shift {base_hw['shift']}; the bounds should forbid it")
    baseline_stats, _ = _packed_stats(base_hw, xs_np, want)
    lines.append(f"camera baseline: ΔE00 mean {baseline_stats.de00_mean:.4f} "
                 f"p95 {baseline_stats.de00_p95:.4f} match {baseline_stats.match}%")

    # ---- stage 2: ΔE00 autograd refinement
    P = torch.tensor(P1, dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([P], lr=0.002)
    best = (float("inf"), P.detach().clone())
    for step in range(adam):
        opt.zero_grad()
        loss, _ = _loss(P, xs, want_t, w_t, bt_t)
        if not torch.isfinite(loss):
            lines.append(f"  adam {step + 1}: non-finite loss, stopping and keeping the last good point")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([P], 1e3)
        opt.step()
        with torch.no_grad():
            value = float(loss)
            if value < best[0]:
                best = (value, P.detach().clone())
        if step % 50 == 49:
            lines.append(f"  adam {step + 1}: loss {value:.5f}")
    P = best[1].clone().detach().requires_grad_(True)
    lines.append(f"stage 2a: adam {adam} steps -> loss {best[0]:.5f}")

    if lbfgs:
        start = best[1].clone()
        opt2 = torch.optim.LBFGS([P], lr=0.5, max_iter=lbfgs, history_size=20,
                                 tolerance_grad=1e-10, tolerance_change=1e-12,
                                 line_search_fn="strong_wolfe")

        def closure():
            opt2.zero_grad()
            loss, _ = _loss(P, xs, want_t, w_t, bt_t)
            loss.backward()
            return loss

        try:
            opt2.step(closure)
            with torch.no_grad():
                final_loss, _ = _loss(P, xs, want_t, w_t, bt_t)
            if not bool(torch.isfinite(final_loss)) or not bool(torch.isfinite(P).all()):
                raise RuntimeError("non-finite L-BFGS result")
            best = (float(final_loss), P.detach().clone())
            lines.append(f"stage 2b: lbfgs -> loss {float(final_loss):.6f}")
        except Exception as exc:              # keep the Adam result instead
            P = start.clone().requires_grad_(True)
            lines.append(f"stage 2b: lbfgs rejected ({exc}); keeping the Adam result")

    P_cont = np.asarray(best[1].numpy(), dtype=np.float64)
    if not np.isfinite(P_cont).all():
        lines.append("stage 2: non-finite parameters, falling back to the camera fit")
        P_cont = np.asarray(P1, dtype=np.float64)
    P_cont = _project_params(P_cont)

    # ---- stage 3: quantise, then discrete polish on the real packed chain.
    # The camera's own quantised result stays in the pool, so a fit can never
    # come out worse than the baseline it is compared against.
    candidates = [(_polish(base_hw, xs_np, want, w_np, rounds=polish_rounds), None)]
    for knee in (False, True):
        Pk = P_cont.copy()
        if knee:
            Pk[K.NK:K.NK + 8] = [0.12, 0.8] * 4
        else:
            Pk[K.NK:] = [K.KNEE_OFF, 1.0] * 4
        hw = K.quantise(Pk, bt)
        if hw["shift"] != 0:
            raise ValueError(f"quantiser chose matrix shift {hw['shift']} (P matrices "
                             f"{Pk[:18].min():.4f}..{Pk[:18].max():.4f}); the bounds should forbid it")
        candidates.append((_polish(hw, xs_np, want, w_np, rounds=polish_rounds), knee))
        lines.append(f"stage 3: knee={knee} -> ΔE00 mean "
                     f"{_packed_stats(candidates[-1][0], xs_np, want)[0].de00_mean:.4f}")
    hw, knee = min(candidates, key=lambda item: _packed_stats(item[0], xs_np, want)[0].de00_mean)
    stats, payload = _packed_stats(hw, xs_np, want)

    issues = jft_codec.fp_l_issues(hw)
    if issues:
        lines.append("fp L issues: " + "; ".join(issues))
    lines.append(f"final: ΔE00 mean {stats.de00_mean:.4f} p95 {stats.de00_p95:.4f} "
                 f"match {stats.match}%  ({'better' if stats.de00_mean < baseline_stats.de00_mean else 'not better'} "
                 f"than the camera baseline)")

    de_per_sample = deltae.delta_e2000(_packed_lab(payload, xs_np), want)
    return FitResult(cube=cube, hw=hw, payload=payload, stats=stats, baseline=baseline_stats,
                     input_space=space, samples=dict(total=len(set_), groups=set_.groups()),
                     log=lines, seconds=time.perf_counter() - t0,
                     sample_de00=de_per_sample, sample_names=set_.names,
                     color_matrix=color_matrix)


# ------------------------------------------------------------------ polish
def _score(hw, xs, want) -> float:
    pay = K.payload(hw)
    lab = isp_numpy.packed_lab(pay, xs)
    return float(deltae.delta_e2000(lab, want).mean())


#: hardware limits the discrete polish must never leave (fplsup/lut/import_jft.py)
YC_LIMITS = {0: (0, 4095), 1: (0, 4095), 2: (0, 4095),
             3: (-511, 511), 4: (0, 1023), 5: (0, 1023), 6: (-511, 511)}


def _hw_violations(hw: dict) -> list[str]:
    """Every integer field outside the limits ``fplsup/lut/import_jft.py`` enforces."""
    bad = []
    for name in ("m1", "m2"):
        for i, value in enumerate(hw[name]):
            if not -1024 <= int(value) <= 1023:
                bad.append(f"{name}[{i}]={value} outside signed 11-bit")
    for index, value in enumerate(hw["ycmat"]):
        low, high = YC_LIMITS[index]
        if not low <= int(value) <= high:
            bad.append(f"ycmat[{index}]={value} outside [{low}, {high}]")
    if sum(int(v) for v in hw["ycmat"][:3]) != 4096:
        bad.append("ycmat Y weights do not sum to 4096")
    for plane, values in enumerate(hw["ceq"][:2]):
        for i, word in enumerate(values):
            if not 0 <= int(word) <= 65535:
                bad.append(f"ceq[{plane}][{i}]={word} outside 16-bit")
    knee = hw.get("knee")
    if knee is not None:
        for i in range(8):
            top = 511 if i % 2 == 0 else 24
            if not 0 <= int(knee[i]) <= top:
                bad.append(f"knee[{i}]={knee[i]} outside [0, {top}]")
    return bad


def _in_hw_limits(hw: dict) -> bool:
    return not _hw_violations(hw)


def _polish(hw: dict, xs, want, w, *, rounds: int = 2) -> dict:
    """±1 integer search on the discrete fields, scored by the real packed chain.

    Every candidate is validated against the hardware limits *before* it is
    scored, and a rejected candidate is rolled back wholesale, so the returned
    table is always one the fp L importer would accept.
    """
    import copy

    hw = copy.deepcopy(hw)
    best = _score(hw, xs, want)

    def attempt(mutation) -> bool:
        nonlocal best
        snapshot = copy.deepcopy(hw)
        mutation()
        if not _in_hw_limits(hw):
            hw.clear()
            hw.update(snapshot)
            return False
        score = _score(hw, xs, want)
        if score < best - 1e-9:
            best = score
            return True
        hw.clear()
        hw.update(snapshot)
        return False

    for _ in range(rounds):
        improved = False
        # 18 matrix coefficients, payload order, signed 11-bit
        for name in ("m2", "m1"):
            for i in range(9):
                for delta in (-1, 1):
                    def bump(name=name, i=i, delta=delta):
                        hw[name][i] += delta
                    improved |= attempt(bump)
        # YCMAT: moving yr / yb re-derives yg so the 4096 sum always holds
        for i in (0, 1, 3, 4, 5, 6):
            for delta in (-1, 1):
                def bump(i=i, delta=delta):
                    hw["ycmat"][i] += delta
                    if i in (0, 1):
                        hw["ycmat"][2] = 4096 - hw["ycmat"][0] - hw["ycmat"][1]
                improved |= attempt(bump)
        # CEQ luma (0) and saturation (1) planes, one word at a time
        for plane in (0, 1):
            for i in range(24):
                for delta in (-1, 1):
                    def bump(plane=plane, i=i, delta=delta):
                        hw["ceq"][plane][i] += delta
                    improved |= attempt(bump)
        if not improved:
            break
    if not _in_hw_limits(hw):
        raise ValueError("polish left the hardware limits: " + "; ".join(_hw_violations(hw)))
    return hw
