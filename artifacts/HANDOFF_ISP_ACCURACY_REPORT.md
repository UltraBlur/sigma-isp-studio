# HANDOFF_ISP_ACCURACY — implementation report (v1: 709/2.4 default)

> **Superseded default:** HANDOFF v2 (M6.5) changes the Studio default output to
> sRGB primaries / pure Gamma 2.2. The numbers here are the historical 2.4
> configuration and are kept only as a reproduction baseline. See
> [`ACCEPTANCE_ISP_V2_REPORT.md`](ACCEPTANCE_ISP_V2_REPORT.md) for the 2.2
> architecture, the remediation of the v2 acceptance findings, and the new
> accuracy tables.

Base: `main / 4490661` + the pre-existing uncommitted work (preserved; nothing was
reset and no private RAW was committed). This report covers M7 → M10.

## What changed (by milestone)

### M7 — one export, one chart, one evaluation
* `core/checker.py` + `core/paths.CHECKER_Q20`: the camera's native Q20
  ColorChecker (72 camera-RGB samples, SHA-256 pinned to
  `18f666aa…283b`). Missing/changed file raises; it never falls back to the
  classic sRGB chart. The 0 EV block starts at `(0.15204811, 0.08753967,
  0.06311989)` and the maximum input is `1.79389` (not clipped).
* `fitter/evaluation.py`: the single evaluation service. It stores the source
  LUT hash, transform, payload hash, chart source and metrics version; scores
  the target (`sampler.cube_input → Cube.apply → Rec.709 2.4 clamp`) against the
  exported payload on all 72 points; reports the camera protocol ΔE76
  (mean / `d[67] + 0.45 (d[68] - d[67])` / max, match via `conv_pct`) and the
  Studio validation ΔE00 (mean / p95 / p99 / max + EV/over-white groups); the
  JFC1 block is indices 24:48 only and is optional.
* `core/jft_codec.round_half_up`: the header/match now use the camera's
  non-negative half-up rounding, not Python's banker's rounding.
* `server/app.py`: removed `_chart_from_hw` / `_stats_from_hw` (self-compare and
  match→statistics inversion). `/api/fit`, `/api/export`, `/api/export-sd` and
  the batch Look export all call the same service. The standalone `.JFT`
  identity fields now follow the requested FPSUP metadata instead of being
  hard-coded `(3, 2, 100, 0)`.
* `fitter/diagnostics.py`: `chart_block` scores 72 and previews 24; the report
  separates protocol / validation / training numbers.
* `fitter/cli.py`: the header gets protocol ΔE76; validation ΔE00 is stored
  separately in `fit.json`; `verify` prints both.
* `fitter/optimizer.Stats.kind = "train"`: training means are never presented as
  the machine match.
* No-target exports: `/api/export` and `/api/export-sd` return **409** with
  `target_status=no_reference_lut`; the explicit unscored path
  (`require_score=false`, UI button `无评分导出（仅硬件参数）`) omits JFC1 and
  marks `scoring=unscored` in the receipt/manifest/README. Batch Look exports
  are unscored and labelled (they carry no source LUT bytes).
* Web: `exportJft`/`exportSd` share one request builder, pass `cube_token` and
  the evaluation transform, show the protocol/validation numbers, invalidate
  stale numbers when the table changes, and clear the source association when an
  imported `.JFT`, a stock Color Mode or a saved Look is loaded.

### M8 — colour definitions, calibration, display
* ACES: the menu is labelled `ACES (AP0)`; `acescct` is now bound to **AP1**
  (local AP1/D60 matrix with the upstream Bradford D60→D65 adaptation), verified
  against the official AP0→AP1 matrix (max error 4.8e-11). The ACEScct curve is
  still usable standalone. The camera enum still cannot express AP1/ACEScct;
  the export path errors instead of silently substituting Rec.709.
* Calibration: `isp_numpy.linear709_to_lab` + `_stats` now treat the inputs as
  **linear** light (0.18 → L* 49.496, not 13.42; 0.18 vs 0.20 → ΔE00 2.338).
  Patch means are taken in the linear domain. `reference_encoding`
  (`srgb` / `gamma24` / `linear`) is explicit in `calibrate`, `read_pair`,
  `calibrate_files` and `/api/calibrate`; the raster decoder gained
  `raster_curve`.
* Viewer: `requestedDisplayMode` vs `effectiveDisplayMode`; a rejected/throwing
  P3 request falls back on the canvas, shader mode, buttons, labels, thumbnails
  and eyedropper. Thumbnails are uniformly converted to sRGB codes (the default
  2D canvas label), never raw P3 numbers. The eyedropper reads a pre-display
  RGBA32F target and falls back to RGBA8 with an `8-bit 回退` note. Direct-.cube
  compare now uses the same pixel size as the viewer and is invalidated on
  image/compare changes.
* RAW: `raw_mode` (`auto` / `color-managed` / `native`) and `exposure_mode`
  (`auto` / `thumb` / `baseline` / `none`) are explicit, recorded in
  `Sample.decode_path` / `exposure_strategy` and the note; the default behaviour
  is unchanged (compat mode). No RAW decode change was mixed into the fit A/B.

### M9 — sampling, objective, optimiser
* `fitter/sampler`: `SamplingConfig`, `build()` for `balanced`/`adaptive`,
  groups dense 3357 / uniform 2048 (Sobol) / exposure 1024 / highlight 1024 /
  grey 256 / chart 72 / skin 512 / gamut 512 / real 1024, group budgets
  0.25/0.15/0.10/0.12/0.10/0.08/0.06/0.04/0.10 (balanced divides the rest by
  0.90), `audit()` and `validation_set()`. Adaptive without images raises.
* `fitter/objective.py`: weighted base + CVaR tail (detached threshold) +
  optional neutral/skin terms, `0.85/0.10/0.03/0.02`, regularisation scaled by
  `1/3437` at v2. Torch and NumPy implementations agree to 1e-10.
* Optimiser fixes: Adam stores the loss at the parameters it saves (re-evaluated
  after the step); the `yr+yb` joint penalty is one squared term instead of
  being broadcast over every parameter; `_score`/`_polish`/candidate selection
  are weighted (unweighted score still reported); the candidate pool keeps the
  unpolished C baseline, the polished C baseline, the Adam best point and the
  L-BFGS knee on/off points; non-finite gradients are skipped, `adam=0` /
  `lbfgs=0` / L-BFGS failure are tested.
* New profiles hot-start on the legacy chart+dense set (the C fitter's 45
  iterations degrade badly on 8.8k points), then refine on their own
  distribution.

### M10 — architecture and regression
* `tests/test_m6_looks_and_compare.py`: the three identical
  `test_browser_master_stress_chart_and_2w_dual_compare` definitions (first two
  shadowed) are reduced to one; the duplicate bodies were byte-identical.
* `server/app.py`: `BudgetedLRU` byte-budget caches for samples, sources, cubes,
  cube bytes, fits and builtin samples; LRU eviction, pinning during a fit,
  structured **410** with the reason, `GET /api/cache/status`. Decoding moved
  off the event loop with `run_in_threadpool`; a duplicate identical fit returns
  409 while one is in flight. Client-side `fitSeq` prevents stale fit writes.
* This report + `PROGRESS.md` + README updates.

## Baseline A/B/C experiment (M9.1)

Command (fixed seeds 302–305, `torch.set_num_threads(1)`, Adam 150, L-BFGS 40,
polish 2, `input_space=rec709-gamma24`, `color_matrix=standard`,
`library/samples/FPL00349.DNG`, thumb-EV +1.20):

```sh
.venv/bin/python tools/bench_accuracy.py --ablation-only \
  --sample library/samples/FPL00349.DNG --output artifacts/accuracy
```

Held-out real pixels (32768; 5834 with max(R,G,B) > 1):

| cube | set | mean / p95 (measured) | hand-off reference |
|---|---|---:|---:|
| film | A | 0.2129 / 0.3781 | 0.1953 / 0.3356 |
| film | B | 0.1589 / 0.2781 | 0.1589 / 0.2772 |
| film | C | 0.1207 / 0.2569 | 0.1208 / 0.2572 |
| saturated | A | 0.4377 / 0.9606 | 0.4415 / 0.9641 |
| saturated | B | 0.9173 / 7.3046 | 0.9171 / 7.3011 |
| saturated | C | 0.2082 / 0.5120 | 0.2071 / 0.5119 |
| hue-twist | A | 0.8927 / 2.2176 | 0.9000 / 2.2170 |
| hue-twist | B | 0.7891 / 1.5977 | 0.7913 / 1.5996 |
| hue-twist | C | 0.2610 / 0.8016 | 0.2572 / 0.8016 |

Independent random RGB (8192): film A/B/C 0.1957/0.4840, 0.1382/0.3415,
0.1502/0.3921; saturated 0.5274/1.4967, 0.3127/0.8692, 0.4243/1.1903;
hue-twist 1.0966/2.8551, 0.9369/2.2785, 0.3701/0.9536.

Over-white real group (5834): saturated A/B/C 0.9344 / 4.0977 / 0.2065
(reference 0.9392 / 4.0958 / 0.2032). Max: film 0.945 → 1.485 (C),
saturated 3.832 → 3.373, hue-twist 6.779 → 8.072 (reference 0.710/3.831/6.801
→ 1.485/3.342/8.072).

The only material deviation is film A (0.2129 vs 0.1953), explained by the M9.3
selection fix: the old candidate choice ignored weights and did not keep the
unpolished/Adam-best candidates, so it picked a different table. B/C reproduce
within ~1 %.

## Neutral/skin term ablation (M9.4)

`artifacts/accuracy/neutral_skin_ablation.json`, balanced set, v2, seeds 302:
selection-set ΔE00 mean / p95 / max.

| cube | all terms | no neutral | no skin | base+tail only |
|---|---|---|---|---|
| film | 0.1539 / 0.3964 / 1.0752 | 0.1577 / 0.4195 / 0.9548 | 0.1597 / 0.4045 / 1.1056 | 0.1626 / 0.4219 / 0.9572 |
| saturated | 0.2716 / 0.7186 / 5.1582 | 0.2532 / 0.6227 / 5.4367 | 0.2799 / 0.7313 / 5.2511 | 0.2765 / 0.7188 / 5.6961 |

The neutral term helps the film look but costs mean on the saturated look; the
skin term helps both means. Both are switchable (`LossConfig.use_neutral` /
`use_skin`) and are not claimed to be universally beneficial.

## Profile bench (M9.5 / M9.2)

```sh
.venv/bin/python tools/bench_accuracy.py --profiles legacy balanced adaptive \
  --sample library/samples/FPL00349.DNG --seed 302 --output artifacts/accuracy
```

Seven looks (the six synthetic benchmarks + a local highlight-rolloff stress
LUT), same target/transform/budgets/threads. Selection-set ΔE00 mean
(gate source):

| look | legacy | balanced | adaptive | gate choice |
|---|---:|---:|---:|---|
| identity | 0.0392 | 0.0353 | 0.0356 | **none** (max regressed 0.93 → 1.46) |
| s-curve | 0.0185 | 0.0183 | 0.0182 | adaptive |
| film | 0.2445 | 0.1622 | 0.1635 | balanced |
| saturated | 0.8319 | 0.3404 | 0.5942 | balanced |
| legal-range | 0.0594 | 0.0586 | 0.0578 | adaptive |
| hue-twist | 1.4577 | 1.6005 | 1.5653 | **none** (mean +8–10 %) |
| highlight-rolloff | 0.1404 | 0.1249 | 0.1173 | adaptive |

Locked test-real means show the trap the gate cannot see: adaptive passes the
generic selection set for `saturated` but its held-out real mean is 0.7749 vs
the legacy 0.4364 (p95 5.61 vs 0.95). The gate is a selection-set engineering
check, not cross-scene validation, so no profile is promoted to the default;
`legacy` remains the default for every LUT and the new profiles stay opt-in.
The 302/304 seeds were used during development; `results.json` records the
reproduction seeds.

Group CSV (`groups.csv`) carries all / over-white / near-black / mid-grey /
gamut-boundary / grey / skin / 24 hue sectors, plus `target_clip_rate` and the
worst point (RGB, target Lab, predicted Lab) in `results.json`.

## Stage ablation (M9.5)

`artifacts/accuracy/stages.json`, film look, independent random RGB test seed
2026 (one look only; not cross-scene):

| stage | test mean / p95 / max | chosen candidate |
|---|---|---|
| 1 baseline (legacy set, v1, polish 2) | 0.1935 / 0.4646 / 0.9341 | c-baseline |
| 2 sampling only (balanced set, v1) | **0.1220** / 0.2901 / 0.9038 | lbfgs-knee-True |
| 3 loss only (legacy set, v2) | 0.1723 / 0.3732 / 0.9141 | lbfgs-knee-True |
| 4 joint (balanced + v2) | 0.1375 / 0.3292 / 0.8893 | lbfgs-knee-True |
| 5 joint without discrete polish | 0.1543 / 0.3137 / 1.1113 | adam-best |

Sampling is the dominant gain here; the v2 loss helps on its own; joint is
slightly worse than sampling-only on this look, and the discrete polish lowers
the mean but raises the max. The "Adam-fix only" and "constraint-only" stages
were not isolated: those fixes landed before this experiment, so stage 1 is the
post-fix baseline.

## New vs old scoring example

Artifacts in `artifacts/scoring_example/`:

| file | what |
|---|---|
| `strong_lut_unrelated_table.JFT` + `.evaluation.json` | a hue-twist LUT scored with an unrelated neutral table: protocol ΔE76 **35.1714** / p95 **59.1350** / max **68.7070**, match **0 %**; validation ΔE00 mean **24.8874** / p95 **39.0748** — a real error is visible |
| `old_self_compare.json` | what the pre-M7 Web export wrote for the same payload (target = its own render): ΔE76 = 0, match = 100 %. Marked **unverified / unreproducible**; it cannot be recomputed without the original source LUT |
| `no_target_unscored.JFT` + `no_target_receipt.json` | the labelled unscored preset: 12 644 bytes, `chart=None`, header stats `(0,0,0)`, `scoring=unscored`, with the explicit "camera shows 100 %, not evidence" warning |

`tests/test_m7_evaluation.py` asserts the new metrics match an independent
recomputation and are non-zero on an unrelated table.

A no-target export example: `POST /api/export {"hw": …}` →
409 `target_status=no_reference_lut`; with `require_score=false` → a 12644-byte
JFT with `chart=None`, header stats `(0,0,0)` and `scoring=unscored`, which the
camera would show as 100 % — explicitly documented as *not* evidence.

## Reproduce

```sh
.venv/bin/python -m pytest --collect-only -q
.venv/bin/python -m pytest -o addopts= -q --ignore=tests/test_m4_webgl_e2e.py -k 'not test_browser'
.venv/bin/python -m pytest -o addopts= -q -rs
git diff --check
.venv/bin/python tools/bench_accuracy.py --profiles legacy balanced adaptive \
  --sample library/samples/FPL00349.DNG --seed 302 --output artifacts/accuracy
```

## Executed / not executed

Executed: the non-browser subset (**208 passed, 2 skipped, 5 deselected**) and
the full run (**208 passed, 5 skipped, 2 failed, 10 errors**). Every browser
failure is the same environment condition: this Chromium (headless shell 1255)
reports `WebGL2 is not available`, so `initGL` throws before any assertion; the
other 5 skips are the missing fp L firmware images. A WebGL2-capable Chromium
was not available in this sandbox (several swiftshader/ANGLE launch variants
were probed; all returned no WebGL2).
Not executed: real-camera acceptance (`CAMERA_ACCEPTANCE.md`), physical display
EOTF measurement, cross-scene validation, quantisation-aware training, integer
CEQ hue search and CKNEE neighbourhood search, and an isolated "Adam-fix only"
ablation (the Adam/broadcast fixes landed before the profile experiment, so the
A/B/C table is the post-fix baseline).

## Rollback

* M7: `git checkout -- fitter/evaluation.py core/checker.py` (new files) and
  revert the server/CLI/diagnostics hunks; the evaluation is opt-in through the
  new endpoints, so reverting those hunks restores the old behaviour, but old
  exported self-compare numbers stay unverified (no source LUT to recompute).
* M8: revert `core/colorspace.py` (AP1), `fitter/calibrate_fpl.py`,
  `server/decode.py`/`app.py` calibration options, `web/app.js` viewer helpers.
* M9: `--profile legacy`/`--objective v1` reproduce the old path; the new
  modules (`fitter/objective.py`, sampling additions) are inert unless selected.
* M10: the cache class wraps the old dicts; `SIGMA_*_CACHE_MB` can be set very
  large to emulate unbounded caching.

## Unresolved

* Balanced/adaptive hurt the extreme hue-twist LUT; the gate rejects them there.
  The highlight group's 0.133 budget can dominate an out-of-gamut rotation.
* The fitter still uses one LUT family for validation; no multi-scene or camera
  test exists.
* Browser tests could not bind localhost in this sandbox; run them where
  Chromium and a free port are available.
* `web/app.js` was not split into display/sampling/export/state modules: the
  browser suite cannot run in this sandbox, so that refactor would be unverified.
  The shared surfaces that *could* be extracted safely were (one export request
  builder, one evaluation service, one `/api/spaces` table checked against the JS
  maps by `tests/test_m10_spaces.py`).
* The `.JFT` header has no "unscored" flag: the camera will show 100 % for an
  unscored export. The UI labels it, but the file itself cannot carry the mark.
