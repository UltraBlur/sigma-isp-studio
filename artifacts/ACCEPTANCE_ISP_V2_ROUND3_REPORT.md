# ACCEPTANCE_ISP_V2_ROUND3 — remediation report

2026-12-13 · working tree on `main 4490661` · answers
`ACCEPTANCE_ISP_V2_ROUND3.md`. No upstream file (`../fpSup`, `../fplsup`) was
modified. Every item below started with a failing test
(`tests/test_v2r3_delivery.py`, `tests/test_v2r3_domain_cli.py`).

Conclusion: P0-1, P0-2, P0-3 and P1-1…P1-3 are fixed. The verified Gamma 2.2
pipeline, the C-compatible 2.4 scoring and the legacy fallback are unchanged.
The camera delivery feature stays **withheld for a 2.2 target** (that is the
upstream contract, now enforced from the actual bytes).

## P0-1 · the baked LUT was converted a second time when scored

**Cause.** `exporting.score_delivery` parsed the final cube but scored it with
the *fit's* `source_output`. After `bake_output_encoding` the shipped file is
already in `isp_output`, so the output power curve was applied twice. The
manifest, the header and JFC1 inherited the wrong target.

**Fix.** `shipped_output_encoding()` resolves the effective output of the bytes
that will ship before scoring:

1. a tag written by the bake wins;
2. an untagged cube whose bytes are unchanged is read under the fit's declared
   output (this is the `2.4 → 2.4` identity case);
3. an untagged cube after a requested re-encoding is a conflict;
4. a declared output different from `isp_output` is a conflict, not a relabel.

Both sides are then decoded with the protocol 2.4 Lab (`isp_numpy.lab709`), and
`binding_equivalent`, the manifest, the header and JFC1 are recomputed from the
same delivered evaluation. `manifest.transform` is the requested transform;
`manifest.delivered_transform` records input space, matrix, delivered output,
`output_declared`, `output_source` and `output_conflict`.

**Result** (17³ identity, `synth.identity_hardware()`, native 72, matrix off,
unit range; expected = acceptance table's independent column):

| source → target | header before | header now | recomputed from the ZIP |
|---|---|---|---|
| 2.4 → 2.4 | 30.58 / 36.60 / 41.38 | **30.58 / 36.60 / 41.38** | 30.58 / 36.60 / 41.38 |
| 2.4 → 2.2 | 24.73 / 30.45 / 33.63 | **27.68 / 33.37 / 37.58** | 27.68 / 33.37 / 37.58 |
| 2.2 → 2.4 | 36.17 / 43.61 / 48.53 | **33.41 / 40.16 / 45.04** | 33.41 / 40.16 / 45.04 |
| pure 1D, 2.4 → 2.2 | 24.73 / 30.45 / 33.63 | **27.68 / 33.37 / 37.58** | 27.68 / 33.37 / 37.58 |

All 48 JFC1 RGBA words and the Match word are now reproduced independently from
`checker.chart()` → `sampler.cube_input` → shipped `Cube.apply` → payload
`code_rgb`. Covered through Web (`/api/export-sd`), CLI (`fit --export-sd` and
`export-sd`) and batch Look (`/api/looks/export-sd`), in both cross-Gamma
directions.

## P0-2 · the camera package is validated with the upstream readers

`exporting.camera_compat()` runs before `choose_package`:

* file size ≤ 16 MiB;
* the upstream `fpSup/fpSup/lut/cube.py` `Cube.parse` (3D size ≤ 65³,
  DOMAIN/INPUT_RANGE rules, finite values);
* the upstream `library.author_settings` contract (Rec.709 / Gamma 2.4 output,
  input space/gamma, matrix and `fp`/`unit` range rules);
* delivered output equals `isp_output` and the input definition is
  binding-equivalent.

The refusal reason is the upstream message, not a generic flag. Explicit
`package=camera` returns 409 with `alternative: package=studio`; `auto`
downgrades to `studio/` and records `camera_refusal` + `camera_check` in the
manifest. The P0-2 repro (a cube tagged `srgb`/`gamma22`, override to 2.4) now
returns 409 — *"the camera's author contract rejects the shipped bytes:
monitoring library requires Rec.709 / Gamma 2.4 output"* — and the auto export
writes `studio/` only.

Size/refinement paths are hard errors with an actionable message (422), never a
500: a 17³ identity reverse-converted to 2.4 refines to 68³ and is refused for
the camera; a piecewise-sRGB → 2.2 bake that cannot meet the 8e-4 budget inside
129³ returns 422 "cannot re-encode the companion .cube".

## P0-3 · per-channel DOMAIN

`Cube` now stores `range_1d` / `range_3d` as `(2, 3)` per-channel arrays; the
scalar `input_range_1d` / `input_range_3d` properties exist only for a range
that is equal on all three channels (and raise otherwise). Normalisation,
grid generation, clipping and probe sampling are per channel in `_interp1d`,
`_interp3d` and `bake_output_encoding`. Serialisation writes `DOMAIN_MIN/MAX`
for a single table and the two scalar `INPUT_RANGE` headers for a combined
shaper+3D table; mixing the two declarations, or a combined table with a
per-channel DOMAIN, is rejected at import with the upstream messages.

Acceptance case (17³ identity, `DOMAIN_MAX 1 2 4`, input `(0.5, 0.5, 0.5)`):
Studio **0.5 / 0.25 / 0.125**, upstream `cube.py` **0.5 / 0.25 / 0.125** — the
previous Studio result was `0.5 / 0.5 / 0.5`.

## P1 · CLI and front-end delivery

1. Both CLI entry points call the same `exporting.build_package()` as the Web
   server. `fit … --export-sd … --hash-name` no longer raises `NameError`; the
   hash-named branch writes the cube and the JFT through the same builder.
2. `fit --export-sd` passes the *resolved* fit definition
   (`source_input_space=cfg.input_space`, `source_color_matrix=cfg.color_matrix`)
   instead of the source file's `camera-linear`/`standard` defaults. The P1
   command now exits 0 with `package camera`; the standalone `export-sd` gained
   `--source-input-space` / `--source-color-matrix` so the three surfaces agree.
3. `web/app.js` reads `X-Package` and branches: camera → copy `fpSup/` to the
   card; Studio → `studio/`, "do not put it in `fpSup/`". The path preview is
   driven by the selected fit output (2.2 shows `studio/`, 2.4 shows the camera
   layout plus the equivalence caveat) and reports the last actual package.
   Batch export reads `X-Export-Camera` / `X-Export-Studio` /
   `X-Export-Presets`, the manifest gains `packages`, and the batch README no
   longer promises an `fpSup/` directory for every look.

## Verification

Non-browser suite:

```
.venv/bin/python -m pytest -o addopts= -q --ignore=tests/test_m4_webgl_e2e.py -k 'not test_browser'
```

New regression files: `tests/test_v2r3_delivery.py` (14 tests: Web, batch,
mixed-package batch, camera gate, 16 MiB/65³/un-bakeable limits, encoding
states) and `tests/test_v2r3_domain_cli.py` (11 tests: upstream asymmetry
comparison, parser rules, CLI hash/camera/three-way agreement, Web contract). The two round-2 bake tests that themselves mixed `DOMAIN_*` with
`LUT_*_INPUT_RANGE` were corrected to a construct upstream accepts.

Non-browser result: **299 passed / 2 skipped / 5 deselected** (round 2: 274).
Full run: **299 passed / 5 skipped / 2 failed / 12 errors** — the failures and
errors are the sandbox Chromium (`WebGL2 is not available` / bootstrap), the
skips are missing fp L firmware. `git diff --check` is clean. `artifacts/accuracy-gamma22/web_bench_consistency.json`
was regenerated (`same_config=true`, `same_payload=true`); the accuracy bench
numbers are unchanged because this round only changes delivery scoring.

## Not verified here

* Real browser pixels / WebGL2 (this sandbox's Chromium fails to start) and the
  physical display EOTF.
* A real camera reading the packaged cube/JFT. The upstream Python readers are a
  contract check, not a camera measurement.
* The 65³ camera limit is the upstream parser's limit; the JFT importer limits
  are unchanged.
