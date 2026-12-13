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

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from core import colorspace, cube_io, deltae, isp_numpy, isp_params as K, jft_codec, oracle
from core import isp_torch
from . import acceptance, objective, sampler

DT = torch.float64

# Non-uniform 33-knot positions (denser in shadows 0..512, exact endpoints 0 and 2047)
# used to refine the full 3 x 2048 hardware tone tables beyond jfit.c's 9 coarse knots.
_FINE_KX = np.unique(np.round(np.concatenate([
    np.linspace(0, 256, 11),
    np.linspace(256, 1024, 13),
    np.linspace(1024, K.NTONE - 1, 11),
])).astype(np.float64))
_FINE_AX = np.arange(K.NTONE, dtype=np.float64)


def _apply_fine_tone(bt_base: torch.Tensor, delta_knots: torch.Tensor) -> torch.Tensor:
    """Apply 33-knot piecewise-linear offset to ``bt_base`` (3 x 2048), differentiable."""
    kx = torch.as_tensor(_FINE_KX, dtype=DT)
    ax = torch.as_tensor(_FINE_AX, dtype=DT)
    idx = torch.clamp(torch.searchsorted(kx, ax, right=True) - 1, 0, len(_FINE_KX) - 2)
    x0 = kx[idx]
    x1 = kx[idx + 1]
    t = (ax - x0) / (x1 - x0)
    y0 = delta_knots[:, idx]
    y1 = delta_knots[:, idx + 1]
    return torch.clamp(bt_base + y0 + (y1 - y0) * t, 0.0, 1.0)


@dataclass
class Stats:
    de00_mean: float
    de00_p95: float
    de00_max: float
    de76_mean: float
    match: int
    kind: str = "train"          # "train" | "selection" | "test": never a protocol score

    def as_dict(self) -> dict:
        return dict(kind=self.kind, de00_mean=round(self.de00_mean, 4),
                    de00_p95=round(self.de00_p95, 4), de00_max=round(self.de00_max, 4),
                    de76_mean=round(self.de76_mean, 4), match=self.match)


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
    requested_profile: str = "legacy"
    profile_final: str = "legacy"
    source_output: str = "srgb-g22"
    isp_output: str = "srgb-g22"
    input_range: str = "unit"
    effective_input: dict | None = None
    profile: str = "legacy"
    objective_version: str = "v1"
    evaluation: dict | None = None
    selection: dict | None = None

    def receipt(self) -> dict:
        return dict(format="sigma-isp-jft-v1", cube=self.cube.summary(),
                    input_space=self.input_space, color_matrix=self.color_matrix,
                    profile=self.profile, requested_profile=self.requested_profile,
                    profile_final=self.profile_final,
                    objective_version=self.objective_version,
                    source_output=self.source_output, isp_output=self.isp_output,
                    input_range=self.input_range, effective_input=self.effective_input,
                    samples=self.samples, evaluation=self.evaluation,
                    selection=self.selection,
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


def _loss(P, xs, want, w, bt, *, w_mono=10.0, dk=None, obj_config=None,
          neutral_mask=None, skin_mask=None, encoding: str = "srgb-g22"):
    """The camera fitter's cost structure (jfit.c jf_resid + jf_tail), with ΔE00.

    ``jfit.c`` sums the squared residuals: 3n data terms, then 72 CEQ
    smoothness, 27 curve-edit and 24 hue-order hinge terms.  Keeping *sums*
    (not means) is what makes the regularisers weigh the same as they do on the
    camera; using means quietly multiplies every tail term by the sample count.
    """
    bt_eff = _apply_fine_tone(bt, dk) if dk is not None else bt
    pred = isp_torch.lab_from_params(xs, P, bt_eff, encoding=encoding)
    de = deltae.delta_e2000(pred, want)
    if obj_config is None:
        data = (w * de * de).sum()
    else:
        terms = objective.color_terms_torch(
            de, w, lab_delta=pred - want, neutral_mask=neutral_mask,
            skin_mask=skin_mask, config=obj_config)
        data = terms["color"]

    dh, gs, gl = P[51:75], P[75:99], P[99:123]

    # 72: CEQ smoothness (hue weight 0.015, saturation / luma 1.2)
    smooth = 0.015 * ((dh - torch.roll(dh, -1)) ** 2).sum()
    smooth = smooth + 1.2 * ((gs - torch.roll(gs, -1)) ** 2).sum()
    smooth = smooth + 1.2 * ((gl - torch.roll(gl, -1)) ** 2).sum()

    # 27: curve edits plus fine 33-knot smoothness and monotonicity penalty
    knots = P[18:45].reshape(3, K.KFIT_KN)
    curve = 1.0 * (knots * knots).sum()
    curve = curve + 0.05 * ((knots[:, 2:] - 2 * knots[:, 1:-1] + knots[:, :-2]) ** 2).sum()
    if dk is not None:
        curve = curve + 0.5 * (dk * dk).sum()
        curve = curve + 0.2 * ((dk[:, 2:] - 2 * dk[:, 1:-1] + dk[:, :-2]) ** 2).sum()
        mono_viol = torch.clamp(bt_eff[:, :-1] - bt_eff[:, 1:], min=0.0)
        curve = curve + 1e5 * (mono_viol * mono_viol).sum()

    # 24: the hue-order hinge (1 deg short costs w_mono)
    gap = 15.0 + torch.roll(dh, -1) - dh
    hinge = torch.clamp(K.HUE_FIT - gap, min=0.0) * w_mono
    hinge = (hinge * hinge).sum()

    lo, hi = _bounds()
    lo_t = torch.as_tensor(lo, dtype=DT)
    hi_t = torch.as_tensor(hi, dtype=DT)
    over = torch.clamp(P - hi_t, min=0.0) + torch.clamp(lo_t - P, min=0.0)
    # yr and yb are individually bounded but must also leave room for yg:
    # the quantiser states YCMAT Y as yr + yg + yb == 4096, so yr + yb <= 4095.
    # This used to be broadcast over the whole `over` vector, multiplying the
    # penalty by the parameter count; it is a single independent squared term.
    joint = torch.clamp(P[45] + P[46] - 4095.0 / 4096.0, min=0.0)
    box = 1e6 * ((over * over).sum() + joint * joint)

    # Dividing the whole cost by the sample count leaves the optimum unchanged
    # (every term scales together) but keeps the optimiser's steps in a sane range.
    if obj_config is None:
        total = data + smooth + curve + hinge + box
        return total / xs.shape[0], de.detach()
    regularization = smooth + curve + hinge + box
    total = data + regularization * obj_config.regularization_scale
    return total, de.detach()


def _gradients_are_finite(grads) -> bool:
    """An optimiser step with a NaN/Inf gradient is skipped, not trusted."""
    return all(bool(torch.isfinite(g).all()) for g in grads if g is not None)


def _packed_lab(pay: bytes, xs, encoding: str = "srgb-g22") -> np.ndarray:
    return isp_numpy.packed_output_lab(pay, xs, encoding)


def _packed_stats(hw, xs, want, encoding: str = "srgb-g22") -> tuple[Stats, bytes]:
    pay = K.payload(hw)
    return _stats(_packed_lab(pay, xs, encoding), want, None), pay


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
        profile: str = "legacy", seed: int | None = None,
        sample_images=None, objective_version: str = "v1",
        source_output: str = colorspace.DEFAULT_OUTPUT,
        isp_output: str = colorspace.DEFAULT_OUTPUT,
        input_range: str = "unit",
        eval_cube: cube_io.Cube | None = None,
        effective_input: dict | None = None,
        selection_seed: int | None = None,
        sample_set=None, log=print) -> FitResult:
    if color_matrix not in ("standard", "off"):
        raise ValueError(f"unknown color_matrix {color_matrix!r}; expected 'standard' or 'off'")
    if profile not in ("legacy", "balanced", "adaptive"):
        raise ValueError(f"unknown profile {profile!r}; expected legacy, balanced or adaptive")
    if objective_version not in ("v1", "v2"):
        raise ValueError(f"unknown objective_version {objective_version!r}")
    colorspace.decode_output([0.0], source_output)
    colorspace.decode_output([0.0], isp_output)
    if profile == "legacy" and (sample_images or seed is not None):
        if sample_images:
            raise ValueError("sample images require profile='adaptive' (or 'balanced'), not legacy")
    t0 = time.perf_counter()
    orc = orc or oracle.default()
    space = input_space or sampler.default_input_space(cube)
    # ``eval_cube`` is the *effective* input reading (fp latitude applied); the
    # shipped file and the JFT identity stay bound to the raw ``cube``.
    ecube = eval_cube or cube
    bt = sampler.cube_base_tone(ecube, space, color_matrix=color_matrix,
                                source_output=source_output, isp_output=isp_output)
    set_ = sample_set if sample_set is not None else _build_sample_set(
        profile=profile, kind=kind, orc=orc, seed=seed, sample_images=sample_images)
    render = sampler.render_target(ecube, set_.xs, space, color_matrix=color_matrix,
                                   source_output=source_output, isp_output=isp_output)
    want = isp_numpy.output_code_to_lab(render.codes, isp_output)

    xs_np = set_.xs
    w_np = np.asarray(set_.weights, np.float64)
    xs = torch.as_tensor(xs_np, dtype=DT)
    want_t = torch.as_tensor(want, dtype=DT)
    obj_config = objective.LossConfig() if objective_version == "v2" else None
    if obj_config is None:
        w_t = torch.as_tensor(w_np / w_np.mean(), dtype=DT)
    else:
        w_t = torch.as_tensor(w_np / w_np.sum(), dtype=DT)
    neutral_mask = skin_mask = None
    if obj_config is not None:
        neutral_mask = torch.as_tensor(np.array([n == "grey" for n in set_.names]), dtype=torch.bool)
        skin_mask = torch.as_tensor(np.array([n == "skin" for n in set_.names]), dtype=torch.bool)
    bt_t = torch.as_tensor(bt, dtype=DT)
    lines: list[str] = [f"samples: {len(set_)} {set_.groups()}",
                        f"input space: {space}", f"color matrix: {color_matrix}",
                        f"source output: {source_output} (converted={render.converted}, "
                        f"declared={render.source_declared})",
                        f"isp output: {isp_output}", f"objective: {objective_version}"]

    # ---- stage 1: the camera's own fit as the hot start (try knee=False and knee=True).
    # The C fitter's 45 iterations are tuned for the legacy 3437-point set; on a
    # much larger multi-distribution set it converges far worse (2.3 vs 0.9 mean
    # ΔE00 on the same points).  New profiles therefore hot-start on the legacy
    # set and only then refine on their own distribution.
    if profile != "legacy" and set_ is not None:
        hot = sampler.samples("chart+dense", orc=orc)
        hot_render = sampler.render_target(ecube, hot.xs, space, color_matrix=color_matrix,
                                           source_output=source_output, isp_output=isp_output)
        # the C fitter evaluates its own chain with jf_rgb_lab (709/2.4).  Feed it
        # the *same* target codes scored under that 2.4 rule, never a 2.2 Lab.
        hot_want = isp_numpy.lab709(hot_render.codes)
        hot_xs, hot_w, hot_want_np = hot.xs, hot.weights, hot_want
    else:
        hot_xs, hot_w, hot_want_np = xs_np, w_np, isp_numpy.lab709(render.codes)
    P0 = K.neutral_params()
    P1 = P0.copy()
    base_hw = None
    baseline_stats = None
    for use_knee in (False, True):
        try:
            _, Pc, evals = orc.untied(P0, bt, hot_xs, hot_want_np, np.sqrt(hot_w), iters=45, knee=use_knee)
            Pc_proj = _project_params(Pc)
            hw_c = K.quantise(Pc_proj, bt)
            if hw_c["shift"] != 0:
                continue
            st_c, _ = _packed_stats(hw_c, xs_np, want, isp_output)
            lines.append(f"stage 1 (knee={use_knee}): jf_host_untied -> evals {evals[0]}, "
                         f"ΔE00 {st_c.de00_mean:.4f}")
            if baseline_stats is None or st_c.de00_mean < baseline_stats.de00_mean:
                P1, base_hw, baseline_stats = Pc_proj, hw_c, st_c
        except Exception as exc:                # pragma: no cover - defensive
            lines.append(f"stage 1 (knee={use_knee}): oracle fit failed ({exc})")
    if base_hw is None:
        P1 = _project_params(P0)
        base_hw = K.quantise(P1, bt)
        baseline_stats, _ = _packed_stats(base_hw, xs_np, want, isp_output)
    lines.append(f"camera baseline: ΔE00 mean {baseline_stats.de00_mean:.4f} "
                 f"p95 {baseline_stats.de00_p95:.4f} match {baseline_stats.match}%")

    # ---- stage 2: ΔE00 autograd refinement with natural parameter scaling,
    # active CKNEE seeding, and 33-knot shadow-dense fine tone refinement.
    P_seed = P1.copy()
    if not K.knee_on(P_seed):
        P_seed[K.NK:] = [0.35, 0.85] * 4
    scale = np.ones(K.NP, dtype=np.float64)
    scale[51:75] = 15.0  # CEQ dh is in degrees while other fields are ~0..1
    scale_t = torch.as_tensor(scale, dtype=DT)

    def loss_value():
        return _loss(u * scale_t, xs, want_t, w_t, bt_t, w_mono=12.0, dk=dk,
                     obj_config=obj_config, neutral_mask=neutral_mask, skin_mask=skin_mask,
                     encoding=isp_output)

    u = torch.tensor(P_seed / scale, dtype=DT, requires_grad=True)
    dk = torch.zeros((3, len(_FINE_KX)), dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [u], "lr": 0.012},
        {"params": [dk], "lr": 0.004},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, adam), eta_min=5e-4,
    )
    best = (float("inf"), u.detach().clone(), dk.detach().clone())
    if adam == 0:
        with torch.no_grad():
            value, _ = loss_value()
        best = (float(value), u.detach().clone(), dk.detach().clone())
    for step in range(adam):
        opt.zero_grad()
        loss, _ = loss_value()
        if not torch.isfinite(loss):
            lines.append(f"  adam {step + 1}: non-finite loss, stopping and keeping the last good point")
            break
        loss.backward()
        grads = [t.grad for t in (u, dk) if t.grad is not None]
        if not _gradients_are_finite(grads):
            lines.append(f"  adam {step + 1}: non-finite gradient, skipping the step")
            opt.zero_grad()
            continue
        torch.nn.utils.clip_grad_norm_([u, dk], 50.0)
        opt.step()
        sched.step()
        # the saved loss must belong to the saved parameters: Adam's state was
        # computed before the update, so evaluate the same point again
        with torch.no_grad():
            value, _ = loss_value()
            value = float(value)
        if value < best[0] and np.isfinite(value):
            best = (value, u.detach().clone(), dk.detach().clone())
        if step % 50 == 49:
            lines.append(f"  adam {step + 1}: loss {value:.5f}")
    adam_best = (best[0], best[1].clone(), best[2].clone())
    u = best[1].clone().detach().requires_grad_(True)
    dk = best[2].clone().detach().requires_grad_(True)
    lines.append(f"stage 2a: adam {adam} steps -> loss {best[0]:.5f}")

    if lbfgs:
        start_u, start_dk = best[1].clone(), best[2].clone()
        opt2 = torch.optim.LBFGS([u, dk], lr=0.6, max_iter=lbfgs, history_size=25,
                                 tolerance_grad=1e-10, tolerance_change=1e-12,
                                 line_search_fn="strong_wolfe")

        def closure():
            opt2.zero_grad()
            loss, _ = loss_value()
            loss.backward()
            return loss

        try:
            opt2.step(closure)
            with torch.no_grad():
                final_loss, _ = loss_value()
            if (not bool(torch.isfinite(final_loss)) or not bool(torch.isfinite(u).all())
                    or not bool(torch.isfinite(dk).all())):
                raise RuntimeError("non-finite L-BFGS result")
            if float(final_loss) < best[0]:
                best = (float(final_loss), u.detach().clone(), dk.detach().clone())
            lines.append(f"stage 2b: lbfgs -> loss {float(final_loss):.6f}")
        except Exception as exc:              # keep the Adam result instead
            u = start_u.clone().requires_grad_(True)
            dk = start_dk.clone().requires_grad_(True)
            lines.append(f"stage 2b: lbfgs rejected ({exc}); keeping the Adam result")

    with torch.no_grad():
        P_cont = np.asarray((best[1] * scale_t).numpy(), dtype=np.float64)
        bt_fin = _apply_fine_tone(bt_t, best[2]).numpy()
    if not np.isfinite(P_cont).all() or not np.isfinite(bt_fin).all():
        lines.append("stage 2: non-finite parameters, falling back to the camera fit")
        P_cont = np.asarray(P1, dtype=np.float64)
        bt_fin = bt.copy()
    else:
        bt_fin = np.maximum.accumulate(np.clip(bt_fin, 0.0, 1.0), axis=1)
    P_cont = _project_params(P_cont)

    # ---- stage 3: quantise, then discrete polish on the real packed chain.
    # The camera's own quantised result stays in the pool, so a fit can never
    # come out worse than the baseline it is compared against.
    candidates = [(copy.deepcopy(base_hw), None, "c-baseline-unpolished"),
                  (_polish(base_hw, xs_np, want, w_np, rounds=polish_rounds,
                           config=obj_config, names=set_.names, encoding=isp_output),
                   None, "c-baseline")]
    # the Adam point, before L-BFGS, is a real candidate: L-BFGS can accept a
    # worse point on a noisy objective
    P_adam = _project_params(np.asarray((adam_best[1] * scale_t).numpy(), np.float64))
    bt_adam = _apply_fine_tone(bt_t, adam_best[2]).numpy()
    bt_adam = np.maximum.accumulate(np.clip(bt_adam, 0.0, 1.0), axis=1)
    hw_adam = K.quantise(P_adam, bt_adam)
    if hw_adam["shift"] == 0 and not jft_codec.fp_l_issues(hw_adam):
        candidates.append((hw_adam, K.knee_on(P_adam), "adam-best"))
    for knee in (False, True):
        Pk = P_cont.copy()
        if not knee:
            Pk[K.NK:] = [K.KNEE_OFF, 1.0] * 4
        elif not K.knee_on(Pk):
            Pk[K.NK:K.NK + 8] = [0.12, 0.8] * 4
        hw = K.quantise(Pk, bt_fin)
        if hw["shift"] != 0:
            raise ValueError(f"quantiser chose matrix shift {hw['shift']} (P matrices "
                             f"{Pk[:18].min():.4f}..{Pk[:18].max():.4f}); the bounds should forbid it")
        polished = _polish(hw, xs_np, want, w_np, rounds=polish_rounds,
                           config=obj_config, names=set_.names, encoding=isp_output)
        if not jft_codec.fp_l_issues(polished):
            candidates.append((polished, knee, f"lbfgs-knee-{knee}"))
            lines.append(f"stage 3: knee={knee} -> ΔE00 mean "
                         f"{_packed_stats(polished, xs_np, want, isp_output)[0].de00_mean:.4f}")
    def _cand_score(item):
        return _score(item[0], xs_np, want, w_np, config=obj_config,
                      names=set_.names, encoding=isp_output)

    def _cand_report(item):
        hw_i = item[0]
        rep = objective_numpy(K.payload(hw_i), xs_np, want, w_np, set_.names,
                              config=obj_config, encoding=isp_output)
        return dict(name=item[2], weighted_de00=float(rep["mean"]),
                    color_objective=float(rep["color"]),
                    unweighted_de00=unweighted_score(hw_i, xs_np, want, encoding=isp_output))
    hw, knee, chosen = min(candidates, key=_cand_score)
    lines.append(f"stage 3: chose {chosen} (objective {_cand_score((hw,)):.4f}, "
                 f"unweighted {unweighted_score(hw, xs_np, want, encoding=isp_output):.4f})")
    result_selection = dict(chosen=chosen,
                            candidates=[_cand_report(item) for item in candidates])

    # ---- stage 4: independent selection gate and fallback (M9.5 / acceptance C).
    # New profiles must beat the *legacy* candidate on a validation set that
    # contains no training row; otherwise the legal same-output baseline is
    # returned with the reason.  The legacy profile itself is the baseline.
    profile_final = profile
    if profile != "legacy":
        sel_seed = 1302 if selection_seed is None else int(selection_seed)
        legacy_set = sampler.samples("chart+dense", orc=orc)
        combined_exclude = sampler.SampleSet(
            xs=np.vstack([set_.xs, legacy_set.xs]),
            names=["train"] * (len(set_) + len(legacy_set)),
            weights=np.ones(len(set_) + len(legacy_set)))
        selection = sampler.validation_set(seed=sel_seed, exclude=combined_exclude)
        sel_render = sampler.render_target(ecube, selection.xs, space,
                                           color_matrix=color_matrix,
                                           source_output=source_output,
                                           isp_output=isp_output)
        sel_want = isp_numpy.output_code_to_lab(sel_render.codes, isp_output)
        # The baseline must be the *legacy-profile fit*, not merely the polished
        # C start: comparing against a weak baseline let candidates through that
        # were worse than the real old result (acceptance C, hue-twist).
        try:
            legacy_result = fit(cube, input_space=space, color_matrix=color_matrix,
                                input_range=input_range, eval_cube=ecube,
                                kind=kind, profile="legacy", seed=seed, orc=orc,
                                objective_version="v1",
                                source_output=source_output, isp_output=isp_output,
                                adam=adam, lbfgs=lbfgs, polish_rounds=polish_rounds,
                                log=lambda *_: None)
            legacy_hw = legacy_result.hw
        except Exception as exc:                     # pragma: no cover - defensive
            lines.append(f"stage 4: legacy baseline fit failed ({exc}); using the polished C start")
            legacy_render = sampler.render_target(ecube, legacy_set.xs, space,
                                                 color_matrix=color_matrix,
                                                 source_output=source_output,
                                                 isp_output=isp_output)
            legacy_want = isp_numpy.output_code_to_lab(legacy_render.codes, isp_output)
            legacy_hw = _polish(copy.deepcopy(base_hw), legacy_set.xs, legacy_want,
                                legacy_set.weights, rounds=polish_rounds,
                                encoding=isp_output)

        def _selection_metrics(hw_i):
            lab = isp_numpy.packed_output_lab(K.payload(hw_i), selection.xs, isp_output)
            de = np.asarray(colorspace.delta_e2000(lab, sel_want), np.float64)
            mx = selection.xs.max(axis=1)
            grey = np.asarray(selection.names) == "grey"
            over = mx > 1.0
            metrics = dict(mean=float(de.mean()), p95=float(np.percentile(de, 95)),
                           max=float(de.max()))
            if over.any():
                metrics["over_white_p95"] = float(np.percentile(de[over], 95))
            if grey.any():
                metrics["grey_p95"] = float(np.percentile(de[grey], 95))
            return metrics

        base_metrics = _selection_metrics(legacy_hw)
        cand_metrics = _selection_metrics(hw)
        gate = acceptance.evaluate_candidate(cand_metrics, base_metrics)
        if not gate["ok"]:
            lines.append(f"stage 4: selection gate FAILED ({[c['metric'] for c in gate['checks'] if not c['passed']]}); "
                         "falling back to the legacy baseline in the same output setting")
            hw, knee, chosen = legacy_hw, None, "legacy-fallback"
            result_selection["chosen"] = chosen
            profile_final = "legacy"
        else:
            lines.append("stage 4: selection gate passed")
        result_selection["selection"] = dict(
            seed=sel_seed, n=int(len(selection)),
            overlap=selection.meta.get("overlap"),
            baseline=base_metrics, candidate=cand_metrics, gate=gate,
            fallback_reason=None if gate["ok"] else
            "candidate failed the selection gate; legacy baseline returned")
        result_selection["profile_final"] = profile_final
    stats, payload = _packed_stats(hw, xs_np, want, isp_output)

    issues = jft_codec.fp_l_issues(hw)
    if issues:
        lines.append("fp L issues: " + "; ".join(issues))
    lines.append(f"final: ΔE00 mean {stats.de00_mean:.4f} p95 {stats.de00_p95:.4f} "
                 f"match {stats.match}%  ({'better' if stats.de00_mean < baseline_stats.de00_mean else 'not better'} "
                 f"than the camera baseline)")

    de_per_sample = np.asarray(colorspace.delta_e2000(_packed_lab(payload, xs_np, isp_output), want))
    return FitResult(cube=cube, hw=hw, payload=payload, stats=stats, baseline=baseline_stats,
                     input_space=space, samples=set_.summary() if hasattr(set_, "summary") else
                     dict(total=len(set_), groups=set_.groups()),
                     log=lines, seconds=time.perf_counter() - t0,
                     sample_de00=de_per_sample, sample_names=set_.names,
                     color_matrix=color_matrix, source_output=source_output,
                     isp_output=isp_output, input_range=input_range,
                     effective_input=effective_input, profile=profile,
                     requested_profile=profile, profile_final=profile_final,
                     objective_version=objective_version, selection=result_selection)


def _build_sample_set(*, profile: str, kind: str, orc, seed: int | None, sample_images):
    """Sample-set construction; legacy is byte-for-byte the old path."""
    if profile == "legacy":
        return sampler.samples(kind, orc=orc)
    config = sampler.SamplingConfig(profile=profile, seed=302 if seed is None else int(seed),
                                    images=tuple(sample_images or ()))
    return sampler.build(config, orc=orc)


# ------------------------------------------------------------------ polish
def objective_numpy(payload: bytes, xs, want, w, names=None, *,
                    config=None, encoding: str = "srgb-g22") -> dict:
    """NumPy twin of the v2 colour objective on a real packed payload.

    ``config=None`` falls back to the legacy weighted mean ΔE00 (v1), which is
    also the objective reported as ``mean`` in every receipt.
    """
    lab = isp_numpy.packed_output_lab(payload, xs, encoding)
    de = np.asarray(colorspace.delta_e2000(lab, want), np.float64)
    weights = np.asarray(w, np.float64).reshape(-1)
    if weights.sum() <= 0:
        raise ValueError("weights must sum to a positive value")
    base_terms = dict(mean=float(np.sum(weights * de) / weights.sum()))
    if config is None:
        return dict(color=base_terms["mean"], **base_terms)
    neutral = skin = None
    if names is not None:
        names = np.asarray(names)
        neutral = names == "grey"
        skin = names == "skin"
    terms = objective.color_terms(de, weights, lab_delta=lab - want,
                                  neutral_mask=neutral, skin_mask=skin, config=config)
    terms["mean"] = base_terms["mean"]
    return terms


def _score(hw, xs, want, w=None, *, config=None, names=None,
           encoding: str = "srgb-g22") -> float:
    """Selection score: the v2 colour objective when configured, else weighted mean."""
    return float(objective_numpy(K.payload(hw), xs, want,
                                 np.ones(len(xs)) if w is None else w,
                                 names, config=config, encoding=encoding)["color"])


def unweighted_score(hw, xs, want, *, encoding: str = "srgb-g22") -> float:
    """Objective, unweighted report score (never used to select candidates)."""
    lab = isp_numpy.packed_output_lab(K.payload(hw), xs, encoding)
    return float(np.asarray(colorspace.delta_e2000(lab, want)).mean())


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


def _polish(hw: dict, xs, want, w, *, rounds: int = 2, config=None, names=None,
            encoding: str = "srgb-g22") -> dict:
    """±1 integer search on the discrete fields, scored by the real packed chain.

    Every candidate is validated against the hardware limits *before* it is
    scored, and a rejected candidate is rolled back wholesale, so the returned
    table is always one the fp L importer would accept.
    """
    import copy

    hw = copy.deepcopy(hw)
    weights = np.ones(len(xs)) if w is None else np.asarray(w, np.float64).reshape(-1)
    best = _score(hw, xs, want, weights, config=config, names=names, encoding=encoding)

    def attempt(mutation) -> bool:
        nonlocal best
        snapshot = copy.deepcopy(hw)
        mutation()
        if not _in_hw_limits(hw):
            hw.clear()
            hw.update(snapshot)
            return False
        score = _score(hw, xs, want, weights, config=config, names=names,
                       encoding=encoding)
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
