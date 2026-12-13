# ACCEPTANCE_ISP_V2 — remediation report

2026-12-13 · HANDOFF_ISP_ACCURACY.md **v2** (M6.5 → M10) · response to
`ACCEPTANCE_ISP_V2.md` items A → E.

Every item below has a failing test committed before the fix. Browser items are
implemented and covered by Playwright tests, but this sandbox's Chromium still
has no WebGL2, so they are **not runtime-verified here** (same environment block
as the previous round; see §E).

---

## A. M6.5 — output definition (was missing)

Default output is now **sRGB primaries, D65, pure Gamma 2.2**, normalized full
range. Legacy 709/2.4 remains an explicit, pinned compatibility encoding and is
never the new default.

### Implemented

| Layer | Change |
|---|---|
| `core/colorspace.py` | `OUTPUT_ENCODINGS = (srgb-g22, rec709-gamma24, srgb)`, `DEFAULT_OUTPUT="srgb-g22"`; `encode_output` / `decode_output` (L=V^2.2, V=L^(1/2.2)); `convert_output_code` (one conversion); `display_code` (sRGB canvas pass-through, P3 linear matrix + 2.2); standard piecewise `srgb` untouched |
| `fitter/sampler.py` | `render_target(cube, xs, …)` is the single target path: input transform → `Cube.apply` → clip record → **one** source→ISP output conversion; `target_lab` decodes with the ISP EOTF; `cube_base_tone` converts the neutral axis; `default_source_output` honours `FPSUP_OUTPUT_*`, flags an undeclared source |
| `core/isp_numpy.py` | `output_code_to_lab`, `lab_output`, `packed_output_lab` (configured EOTF); `lab709` / `packed_lab` unchanged for C parity |
| `core/isp_torch.py` | differentiable `output_code_to_lab`; `lab` / `lab_from_params` take `encoding=` |
| `fitter/optimizer.py` | target, `_loss`, `_packed_stats`, `_score`, polish and candidate selection all use the configured output; C hot start feeds `jf_rgb_lab(target_codes)` (2.4) and every returned candidate is re-scored under the Studio encoding |
| `fitter/evaluation.py` | metrics v3; transform records `source_output`/`isp_output`; protocol ΔE76 keeps the codes and uses the upstream 2.4 Lab; validation ΔE00 uses `output_code_to_lab(isp_output)`; JFC1 carries the target codes |
| API / CLI / bench | `source_output` / `isp_output` on FitRequest, ExportRequest, CubePreviewRequest; `--source-output`, `--isp-output`; `GET /api/cube` reports the declared source output; `/api/spaces` exposes the Python table |
| Web | `源 LUT 输出` and `拟合输出` selectors, `uOutputEncoding` shader uniform, sRGB canvas pass-through for 2.2, P3 path decode(2.2)→linear→matrix→encode(2.2), legacy ratio only for 2.4; Lab, eyedropper, thumbnails and the waveform 18 % line follow the encoding |
| Companion cube (§7) | `cube_io.bake_output_encoding` bakes the exported `.cube` into the target encoding (one conversion, metadata/tags preserved/updated); used by server SD and CLI exports, so a camera re-conversion reads the same code space as the JFT | `test_v2_cube_bake.py`, `test_sd_export_bakes_the_companion_cube_to_the_target_encoding` |
| Diagnostics / receipts | report shows `source → ISP`; fit receipt and SD manifest carry both encodings and `metrics_version` |

### Numeric evidence (`tests/test_m65_output.py`)

| probe | expected | measured |
|---|---|---|
| 0.18 linear → 2.2 code | 0.45865645 (≈117/255) | 0.45865645 |
| 0.5 code → linear (2.2) | 0.21763764 | 0.21763764 |
| 0.5 code → linear (legacy 2.4) | 0.18946457 | 0.18946457 |
| 2.2 target 0.5 on sRGB canvas | 0.5 | 0.5 |
| 709/2.4 source 0.5 → 2.2 target | 0.46946546 | 0.46946546 |
| same linear colour via 2.2 and 2.4 decode | equal Lab | ≤1e-9 |
| P3 round trip | identity | ≤1e-10 |
| 0.5 code L* under 2.2 | 53.7755 | 53.7755 |

`tests/test_m65_render_target.py`, `test_m65_evaluation.py`,
`test_m65_optimizer.py` and the static shader/UI test pin the single
conversion, the output-aware loss and the front-end wiring.

Failure → pass evidence (the new tests were run before each implementation and
failed on the missing behaviour): `test_v2_cli_export.py` failed with the black
header copied to the white cube; `test_v2_looks.py` failed with `KeyError: jft`;
`test_v2_validation.py` failed on the missing `validation_set(exclude=)`;
`test_v2_gate.py` and `test_v2_memory.py` failed on the missing gate/helper;
`test_m65_output.py` failed with `AttributeError: encode_output`. All pass in
the final run.

---

## B. Scoring and source identity

1. **One Match value.** The result card, Look strip and saved Look now read
   `evaluation.protocol.match` only; the training mean is shown separately and
   labelled “训练”. A saved Look carries `stats.kind="protocol"` and
   `metrics_version>=3`; older looks display “未验证”. `invalidateEvaluation`
   hides the result card and clears `lastFitStats` when the table, source or
   transform changes.
2. **CLI re-export re-scores the cube it ships.** `cmd_export_sd` no longer
   copies `parsed.stats` / `parsed.chart`. With `--cube` it evaluates the
   payload against that cube (and its transform) and writes fresh header
   statistics and JFC1. Regression (`tests/test_v2_cli_export.py`): a black-target
   JFT re-exported with a white cube now reports **81.39 / 99.73 / 107.05**
   instead of the black 42.05 / 103.13 / 129.80. `--hash-name` rebinds the SHA
   identity and reports the source change. Without `--cube` a scored export is
   refused.
3. **No zero-stat JFT.** The explicit unscored path is now a
   `*.hw.json` hardware-parameter preset
   (`format=sigma-isp-hardware-preset-v1`, `scoring=unscored`, warning, no
   JFC1, no header). `/api/export` returns the preset JSON; `/api/export-sd`
   returns a ZIP with only the preset. Saved Looks retain their source cube
   **privately** (`library/looks/sources/<sha16>.cube`); the batch SD export
   re-scores those Looks and writes a preset only for Looks without a source
   (`tests/test_v2_looks.py`).

---

## C. Web fit vs bench

* `fitter/config.py` is the single resolver: profile→objective default
  (legacy v1, balanced/adaptive v2), seed 302, `srgb-g22` outputs, conflict and
  unknown-value rejection. Server, CLI, Web and `bench_accuracy.py` all use it;
  receipts carry `config`, `config_sha256`, `requested_profile`,
  `profile_final`.
* Web sends `profile`, `seed`, `objective_version` (auto/v1/v2 selector),
  `source_output`, `isp_output` and the transform.
* **Consistency proof**: `artifacts/accuracy-gamma22/web_bench_consistency.json`
  (generated by `tools/prove_web_bench_consistency.py`) shows the same request
  body, the same resolved config SHA-256 and the same final payload SHA-256 for
  the Web call and the bench fit. `tests/test_v2_web_bench.py` asserts it.
* **Loss consistency**: `objective_numpy` is the shared colour objective;
  `_score`, `_polish` and candidate selection use it when `objective_version=v2`
  (weighted base + detached CVaR tail + neutral/skin), while an unweighted mean
  is still reported. A real-candidate test asserts NumPy and Torch rank the same.
* **Gate inside the actual fit**: new profiles run a full **legacy-profile fit**
  in the same output setting as the baseline, build an independent selection set
  (excluding both training sets), and apply `fitter/acceptance.py`. Failure
  returns the legacy payload with `profile_final="legacy"`, the requested
  profile, per-check status and the fallback reason. Thresholds are now
  mean/P95 `max(0.02, old×5%)`; only over-white and grey P95 keep
  `max(0.05, old×10%)`; max `max(0.5, old×20%)`.
* **Overlap removed**: `sampler.validation_set(exclude=…)` removes every exact
  training row; the chart block is labelled and excluded from the gate;
  `sampler.overlap_report` exposes `exact_rgb_overlap` (0) and chart rows.
  The bench uses one shared selection set excluding the union of all profiles'
  training sets (`selection_overlap.remaining == 0`).

---

## D. Async and memory

* `hardwareFingerprint` now includes the source token, cube SHA, input space,
  matrix, source output and ISP output; `invalidateFitSeq()` runs on cube load,
  association clear, output/transform change. A stale fit response is dropped
  (Playwright test `test_stale_fit_cannot_overwrite_after_a_transform_change`).
* `server/app.py::_decimate_to_float64` selects rows on the float32 array before
  converting; the peak-RSS subprocess test stays under 220 MB for a
  4000×4000×3 frame (the old full float64 copy is 1.5 GiB for a 61 MP frame).

---

## E. Regression status

Non-browser suite: **257 passed, 2 skipped, 5 deselected**.
Full run: **257 passed, 5 skipped, 2 failed, 11 errors** — every browser failure
is `WebGL2 is not available` at `initGL` (headless shell 1255, same sandbox
limitation as the previous round); 5 skips are missing fp L firmware images.
`git diff --check` clean.

The SD Playwright test is now self-contained (own cube/fit/scored export, then
an imported JFT clears the source and the unscored path is checked); the
amount=0 test covers both 2.2 and legacy 2.4. Browser/real-camera/physical EOTF
remain unverified.

---

## Gamma 2.2 accuracy comparison (new default)

`artifacts/accuracy-gamma22/` — command:

```sh
.venv/bin/python tools/bench_accuracy.py --profiles legacy balanced adaptive \
  --source-output srgb-g22 --isp-output srgb-g22 \
  --sample library/samples/FPL00349.DNG --seed 302 --output artifacts/accuracy-gamma22
```

Shared selection set (no training row), ΔE00 mean / P95 / max:

| look | legacy | balanced | adaptive | final choice |
|---|---|---|---|---|
| identity | 0.0428 / 0.0997 / 0.8596 | 0.0414 / 0.0936 / 0.4928 | 0.0449 / 0.1026 / 0.5854 | balanced |
| s-curve | 0.0197 / 0.0500 / 0.3178 | 0.0191 / 0.0465 / 0.2986 | 0.0195 / 0.0467 / 0.3096 | balanced |
| film | 0.3342 / 1.4348 / 2.3738 | **0.1639 / 0.4054 / 0.7772** | 0.1760 / 0.4491 / 0.9266 | balanced |
| saturated | 0.8387 / 2.3695 / 20.41 | 0.5287 / 2.1098 / 5.2396 — rejected (grey P95 2.9763 vs baseline **1.3044**, allowed +0.1304) | 0.5086 / 2.0331 / 4.1133 — rejected (grey P95) | legacy fallback |
| legal-range | 0.0699 / 0.1379 / 1.8273 | 0.0770 / 0.1101 / 1.8192 | 0.0770 / 0.1226 / 1.8313 | adaptive (Δ0.0071 < 0.02) |
| hue-twist | 1.4689 / 5.0235 / 29.74 | 1.6468 / 4.6574 / 21.7058 — rejected (mean +12 %; grey P95 2.7437 vs baseline 2.3819) | 1.6446 / 4.8201 / 19.0968 — rejected (mean) | legacy fallback |
| highlight-rolloff | 0.1283 / 0.3061 / 2.9032 | 0.1338 / 0.2631 / 1.1398 | 0.1493 (rejected) | balanced |

Fallback example: `artifacts/accuracy-gamma22/fallback_example.json` (hue-twist /
balanced): candidate selection mean 1.6468 vs baseline 1.4689, allowed
increment 0.0734 (max(0.02, 1.4689×5%)) → rejected; the returned payload and all
selection scores equal the legacy profile.

Locked real-image test tails (mean / P95 / over-white P95) are in
`summary.md`: e.g. film legacy 0.4320 / 1.9253 / 1.9729 vs balanced
0.1441 / 0.2717 / 0.1276; saturated and hue-twist rows equal the legacy
fallback. The historical 709/2.4 A/B/C reproduction is in
`baseline_abc.json` (A/B/C same seeds; unchanged conclusions). Per the
hand-off, 2.4 and 2.2 numbers are not compared as algorithm gains. Round-2 note: the
saturated gate's grey-axis baseline is **1.3044** (the overall P95 is 2.3695);
the earlier report used the wrong tail. Round-2 fixes are in
`ACCEPTANCE_ISP_V2_ROUND2_REPORT.md`.

---

## Unresolved / not executed

* Browser pixel tests, real-camera acceptance and physical display EOTF.
* Balanced/adaptive remain opt-in; saturated/hue-twist are rejected by the gate
  in the 2.2 experiment (grey-P95 and mean respectively).
* `_ablation` remains an explicit 2.4 historical reproduction; the new baseline
  is the 2.2 bench above.
