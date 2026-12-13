# ACCEPTANCE_ISP_V2_ROUND5 — fp input range remediation report

2026-12-13 · working tree on `main 4490661` · answers
`ACCEPTANCE_ISP_V2_ROUND5.md`. No upstream file (`../fpSup`, `../fplsup`) was
modified. Test-first: `tests/test_v2r5_fp_range.py` (14 cases) was failing before
the change.

Conclusion: the fp input range now participates in the fit, the preview, the
delivery score, the package decision, the batch export, the Web and the CLI.
The sRGB / pure Gamma 2.2 default target is unchanged.

## What was wrong

The camera's "fp latitude" setting (`FPSUP_INPUT_RANGE fp`) does not read a
plain 0..1 3D cube as written. Through the upstream `fp_range.finish`, the
camera evaluates it over the gamma's fp ends — for Gamma 2.4 a 3D input range of
`0.02704802 .. 3.17480210`, so a 0.5 grey becomes **0.15025061344887822** — or,
for Linear, through a 4096-point shaper mapping linear 0..16.

The Studio stored the tag but never applied the transform: the fit trained
against the raw table, the delivery score compared the payload with the raw
table, `camera_compat` only parsed labels, and the `_fp.JFT` name was taken from
the request. In the acceptance repro the unit fit writes 0.05 / 99 %, while the
camera's actual target for the same payload scores **46.58689 / 0 %**.

`FitRequest` had no `input_range` at all, and the Web's range selector only
refreshed the path preview.

## Fix

**One effective input transform.** `core/cube_io.fp_policy()` asks the upstream
`fp_range.head_word`/`fp` about the exact bytes, and
`cube_io.effective_input_cube()` builds the evaluation copy the camera would use:
the gamma's fp 3D input range, or the Linear 4096-point shaper. The shipped file
is never rewritten — the raw bytes keep 0.5 at 0.5 and only the evaluation copy
sees 0.15025, so "delivered file" and "upstream evaluation copy" stay separate.
A file with its own range or a 1D stage is read as written (the upstream PLAIN
rule), so nothing is applied twice.

**Threaded through every surface.**

| Surface | Change |
|---|---|
| `FitConfig.resolve` / `FitRequest` | new `input_range` (`unit`/`fp`), part of the config hash so caches/fingerprints invalidate |
| `optimizer.fit` | new `eval_cube`/`input_range`/`effective_input`; base tone, targets, selection and the legacy-baseline fit all use the effective copy; `fit.json` records range + effective input |
| `/api/fit` | builds the effective cube, returns `input_range` and `effective_input`, and its evaluation uses the same copy |
| `/api/cube/preview` | `input_range` request field; the direct-cube preview renders the effective copy |
| `exporting.score_delivery` | delivered side always the camera's reading; `fit_input_range` (provenance) decides equivalence; fp mismatch is not equivalent even when the spaces/matrices match |
| `exporting.camera_compat` | fp-specific refusal naming the range mismatch |
| `build_package` | `_fp` cache name comes from the upstream verdict on the shipped bytes, not the request |
| `/api/export-sd`, batch Looks | `fit_input_range` from the request / the saved look's `source_config` |
| CLI `fit` / `export-sd` | `--input-range`; `export-sd --fit-input-range`; `fit --export-sd` passes the fit's own range |
| Web | `input_range` in the fit and preview requests, `fit_input_range` in every export, saved in the look's `source_config`; changing the selector invalidates the fit/scores and clears the cards |

## Measured results

Acceptance repro (17³ identity, fit 2.4→2.4, same hw, `override_metadata=true`):

| delivery | package | header ΔE76 mean/p95/max | Match | independent (upstream `finish`) |
|---|---|---|---|---|
| `unit` | camera, no `_fp` | 0.05 / 0.12 / 0.14 | 99 % | 0.05052 |
| `fp` (unit fit) | **studio** (`fpSup/` absent) | 46.59 / 68.36 / 73.39 | 0 % | **46.58689** |
| `fp` explicit `package=camera` | **409** | – | – | – |
| `fp` after a **fit with `input_range=fp`** | camera, `_fp.JFT` | 0.24 / … | 98 % | equals the fit's protocol |

0.5 grey: raw shipped cube 0.5, upstream `finish(raw, "gamma24")` 0.15025061344887822.

Linear + fp: a 4096-point 1D shaper over 0..16, identical to
`Cube.parse(fp_range.finish(raw, "linear"))`; the header matches the independent
recompute. It is **never** a camera package: the Linear wide (8x) axis is
rejected by the fp L `.JFT` importer (`no axis metadata`), so `camera` is 409
and `auto` stays `studio/`. Non-unit DOMAIN and 1D+3D files: `fp` is a no-op and the unit/fp
deliveries are byte-identical in statistics and cache name.

## Verification

```
.venv/bin/python -m pytest -o addopts= -q tests/test_v2r5_fp_range.py      # 13 passed
.venv/bin/python -m pytest -o addopts= -q --ignore=tests/test_m4_webgl_e2e.py -k 'not test_browser'
```

Non-browser suite: **313 passed / 2 skipped / 5 deselected** (round 3: 299).
`node --check web/app.js` and `git diff --check` pass.
Full run: **313 passed / 5 skipped / 2 failed / 12 errors** — the failures and
errors are the sandbox Chromium (`MachPortRendezvousServer` / no WebGL2), the
skips are missing fp L firmware.
`artifacts/accuracy-gamma22/web_bench_consistency.json` regenerated
(`same_config`/`same_payload` true; the resolved config now includes
`input_range: unit`).

## Behaviour that intentionally stays conservative

* A remapping delivery without a matching fit range is **never** presented as a
  camera score. `auto` packages it as `studio/` with the honest effective
  header and a `camera_refusal`; explicit `camera` is 409. The old unit score is
  not reused.
* `fit_input_range` unknown (`null`) is treated like `unit`: a non-remapping
  delivery keeps working, a remapping one cannot be camera-valid.
* No real camera, browser pixel or physical-EOTF verification was performed;
  the upstream `fp_range`/`cube` readers are a contract check, not a camera
  measurement.
