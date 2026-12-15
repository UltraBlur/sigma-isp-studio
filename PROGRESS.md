# SIGMA ISP Studio — PROGRESS

Single source of truth for milestone state and measured numbers.
Reference inputs are read-only: `../fpSup/` and `../fplsup/` are never modified.

Environment: `.venv` (Python 3.12.7, numpy 1.26.4, torch 2.15.0, scipy 1.18.1,
pytest 9.2.0), Apple clang 17 for the C oracle.

## M0 — C Golden Oracle harness ✅

| Item | Result |
|---|---|
| `core/oracle.py` compiles `fpSup/fpSup/lut/native/host/jfit_host.c` (unmodified, `#include`s `jfit.c`) into `.cache/jfit_host-<sha16>.dylib` | ok |
| All 10 `jf_host_*` entry points bound via ctypes (`packed_lab`, `packed_cost`, `lab`, `fit`, `direct`, `untied(_k)`, `normal`, `hsv`, `dense_samples`) | ok |
| `jf_host_ndx()` | 3357 (= 2720 + 340 + 297) |
| Neutral P + linear base tone, 4 000 random camera RGB: `isp_hw` vs oracle, max abs Lab | **8.8e-5** (< 1e-4 DoD) |
| Same, identity code-RGB round trip, max abs code | 2.9e-7 |
| Exact-math engine vs oracle (documented floor of the camera's VFP polynomials) | 4.6e-3 |

The last row is the important design finding: `jf_exp2`/`jf_pow24` are a
5-term Taylor with ~1e-4 relative error, so **no** mathematically exact
simulator can agree with the camera better than ~5e-3 in Lab. The engines
therefore evaluate the camera's own polynomials (float64), which reproduces the
camera's systematic error instead of fighting it; `isp_hw` additionally keeps
the float32 rounding for the last digits.

Tests: `tests/test_m0_oracle.py` — 5 passed.

## M1 — bit-exact forward ISP engine + JFT1/JFC1 codec ✅

Engines (all four agree by construction):

| Module | Role |
|---|---|
| `core/isp_numpy.py` | float64, camera polynomials (`core/hwmath.py`); `exact=True` switches to true libm maths |
| `core/isp_torch.py` | float64 autograd twin, same polynomials |
| `core/isp_hw.py` | float32 twin: same rounding as the VFP code |
| `core/isp_params.py` | 148-parameter layout, table order, `ygam_words`, CEQ safety, CKNEE codes, `quantise`, payload pack/unpack |
| `core/jft_codec.py` | JFT1/JFC1 + FNV-1a, fp L acceptance diagnostics, SD cache path |

### Parity vs the C Golden Oracle (10 000 camera RGB points per payload)

| payload | numpy max \|ΔLab\| | numpy mean ΔE76 | hw max \|ΔLab\| | hw mean ΔE76 | numpy 10k |
|---|---:|---:|---:|---:|---:|
| neutral (identity) | 8.8e-5 | 1.60e-5 | 1.07e-4 | 1.34e-5 | 1.7 ms |
| M1 = M2 (tied) | 1.00e-4 | 1.74e-5 | 1.20e-4 | 1.50e-5 | 1.6 ms |
| M1 ≠ M2 (decoupled luma) | 1.06e-4 | 1.75e-5 | 9.5e-5 | 1.50e-5 | 1.9 ms |
| CKNEE on | 8.0e-5 | 1.64e-5 | 1.37e-4 | 1.45e-5 | 1.4 ms |
| CEQ extreme (13°, ±0.12 matrices) | 1.01e-4 | 1.71e-5 | 1.20e-4 | 1.52e-5 | 1.7 ms |

DoD was max < 5e-3 and mean ΔE76 < 1e-4 — met by ~50× and ~6× respectively.
`artifacts/m1_parity.json` holds the raw numbers.

* torch vs numpy: **2.7e-13** max abs Lab (DoD < 1e-5)
* all 148 parameters: finite gradients; directional central-difference check
  (4 random unit directions, eps 1e-6) within 1e-4 relative
  — note `M1 == M2` is a genuine discontinuity (`jf_split` compares exactly),
  so the gradient test stays on the decoupled side
* torch throughput: 10 000 pixels ≈ 3 ms (CPU, float64, one chain pass)

### JFT1 / JFC1

* `encode(decode(x))` byte-identical (SHA-256) for all payloads, with and
  without the JFC1 chart; lengths 12 644 / 12 856 bytes
* corruption at header, checksum, payload and chart offsets is rejected
* `python3 ../fplsup/lut/import_jft.py <our.JFT> <dir>` returns 0 for all four
  payloads and writes the six fp L 3.02 tables at 88 / 12 288 / 1 348 / 96 /
  72 / 16 bytes; the CKNEE table is zero-filled unless the payload enables it
* `fp_l_issues()` reports wide-axis, `shift != 0`, JFIT < 7, out-of-order CEQ
  hue words and out-of-range CKNEE codes instead of silently repairing them

Tests: `tests/test_m1_isp_parity.py` (17), `tests/test_m1_jft_roundtrip.py` (20)
— full suite at the end of M1: 41 passed, 0 failed, 0 skipped.

Reproduce: `.venv/bin/python -m pytest -q` and
`.venv/bin/python tools/bench_m1.py`.

## Patch round before M2 (user-requested) ✅

| Item | Fix | Evidence |
|---|---|---|
| NaN gradient on the neutral grey axis | `ch = sqrt(cb² + cr² + 1e-30)`: `sqrt(0)` has an infinite derivative, so a grey pixel (cb = cr = 0) poisoned all 148 gradients. The floor is 15 orders below one code value; forward output unchanged to 1e-9 | `test_neutral_grey_backward_is_finite` (both neutral and de-tuned chains) |
| `build_tone` dead variables / clamp order | removed the unused grid, made clamp → `cummax` → clamp explicit with the `jf_build_tone` reference | suite |
| duplicated CEQ check in `fp_l_issues` | one `hue_in_order` check (steps >= 683 words **and** exactly one turn) | `test_fp_l_compliance_flags` |

Two camera properties found while writing the grey test, both now documented in
the tests rather than papered over:

* `jf_log2` splits the mantissa in [1, 2), so its series is ~2.7e-6 *less*
  accurate just below a power of two than exactly on one. A 1 ulp wobble in a
  code value can therefore move Lab by up to ~3e-5 there.
* the same branch makes `jf_exp2` discontinuous in its last digit at power-of-two
  code values; strict forward comparisons stay off those points.

## M2 — offline .cube → .JFT fitter ✅

New modules: `core/cube_io.py` (parse + tetrahedral + diagnostics),
`core/colorspace.py` (upstream-pinned gamuts/curves + ACEScct + CIEDE2000),
`core/deltae.py` (torch ΔE00), `fitter/{sampler,optimizer,diagnostics,benchmarks,cli}.py`.

Design decisions worth knowing:

* **Cube input = the camera's own path.** By default the table is looked up at
  the camera RGB itself (white = 1.0), exactly as `lvb_render` feeds it; the
  output is read as Rec.709 / Gamma 2.4 and converted with the camera's
  `jf_rgb_lab`. `FPSUP_INPUT_*` metadata or `--input-space` switches to a
  declared encoding/gamut.
* **The loss keeps the camera's cost structure**: sums of squares (3n data
  terms + 72 CEQ smoothness + 27 curve + 24 hue-order hinge), only with ΔE00
  instead of Lab residuals. Using *means* silently multiplies every regulariser
  by the sample count and made the fit worse than the camera's own.
* **The camera's own quantised fit stays in the candidate pool**, so a fit can
  never come out worse than the baseline it is measured against.
* **Quantisation-aware polish** searches the integer fields (18 matrix, 7 YCbCr,
  48 CEQ L/S words) ±1 with the real packed chain as the cost, and picks CKNEE
  on/off by that same cost.

### Benchmark (`tools/bench_m2.py`, 6 synthetic 17³ cubes, 15.2 s total)

| cube | ours ΔE00 mean | ours p95 | camera baseline mean | match | verdict |
|---|---:|---:|---:|---:|---|
| identity | **0.0224** | 0.0613 | 0.0285 | 99 % | better |
| S-curve | **0.0876** | 0.2559 | 0.1010 | 98 % | better |
| film | **0.1676** | 0.4236 | 0.1909 | 96 % | better |
| saturated | **0.0294** | 0.0996 | 0.0515 | 99 % | better |
| legal-range trap | **0.0900** | 0.3664 | 0.1251 | 98 % | better |
| hue twist 25° | **0.0676** | 0.3046 | 0.1282 | 99 % | better |

DoD: identity ΔE00 mean 0.0224 (< 0.15) with match 99 % (>= 99) ✅; all six beat
the in-camera baseline (needed 4) ✅; every output passes
`fplsup/lut/import_jft.py` ✅; the legal-range trap is diagnosed ✅.
`artifacts/m2_benchmark.json` holds the raw numbers, `artifacts/report-film.html`
an example report.

### CLI

```
sigma-isp inspect look.cube [--json]
sigma-isp fit look.cube -o out/ [--report] [--png] [--export-sd SD/]
sigma-isp verify out/look.JFT [--against look.cube]
sigma-isp compare a.JFT b.JFT
sigma-isp export-sd out/look.JFT --cube look.cube --out SD/
```

(`python -m fitter.cli …` works without installing the entry point.)

Tests: `tests/test_m2_cube_and_color.py` (29), `test_m2_fitter_benchmark.py` (13),
`test_m2_cli.py` (5) — **full suite 89 passed**, 0 failed, 0 skipped, 22 s.

### Known limits

* Nothing here has been on a camera. `.JFT` files are accepted by the offline
  fp L importer, which is not the same as being used by the ISP.
* ACEScct uses the published ACES constants; unlike the upstream curves it has
  no Resolve measurement behind it.
* The legal-range and wide-gamut diagnostics are heuristic (black/white point,
  mean chroma ratio) and say so in their wording.
* `.JFT` identity fields (color / gamma / amount / matrix) default to the stock
  values 3 / 2 / 100 / 0; the CLI exposes them but nothing verifies them against
  the cube's companion settings.

## Phase 0 audit patch (user-requested) ✅

| Item | Fix | Test |
|---|---|---|
| `_bounds()` knee slices | `lo[K.NK:K.NK:2]` was **empty** (stop == start), so the CKNEE was never bounded; now `K.NK:K.NK+8:2` for the knees and slopes | `test_knee_bounds_are_populated` |
| fp L matrix bound | `[-1024/512, 1023/512]`, i.e. the signed 11-bit Q9 range itself, so the quantiser can never pick another shift. Both post-hoc `hw["shift"] = 0` overwrites removed; a non-zero shift is now an error | `test_matrix_bounds_are_the_fp_l_q9_range`, `test_quantiser_never_needs_another_shift`, `test_fit_output_never_overwrites_the_shift` |
| `_polish` hardware limits | ycmat (0..4095 / ±511 / 0..1023, Y sum == 4096) and CEQ L/S (0..65535) validated **before** a candidate is scored; rejected candidates roll back wholesale, and the final table is re-checked | `test_polish_respects_limits_at_the_edges`, `test_polish_rejects_an_out_of_range_start` |
| CLI JFC1 block | `fit` now embeds the 0 EV chart (`chart_values`) — 12 856-byte files with a valid chart | `test_fit_verify_export` (asserts 12 856 B + 48 patches) |
| ΔE00 gradient singularity | `sqrt`/`hypot` floors (1e-30, subtracted back so ΔE(x,x) is exactly 0) in both the NumPy and torch implementations | `test_deltae_self_is_exactly_zero`, `test_deltae_neutral_axis_gradient_is_finite` |

The audit also surfaced a real coupling bug the box penalty had missed: `yr` and
`yb` were bounded individually but their **sum** was not, so a run could ask the
quantiser for `yg < 0` (`YCMAT Y beyond 12 bits: 961,3471,-336`). Fixed with a
coupling penalty in the loss and a hard projection before quantisation; the
server fit endpoint is covered by `test_fit_returns_tables_the_importer_accepts`.

## M3 — SIGMA ISP Studio (web colour station) ✅

| Piece | What |
|---|---|
| `server/decode.py` | JPEG/PNG (sRGB → linear), 16-bit TIFF, float32 `.npy`, `.DNG` via `rawpy` (`ColorSpace.raw` + `use_camera_wb`, white-level normalised) |
| `server/app.py` | FastAPI: sample upload/float32/preview, `.cube` upload + diagnostics, `/api/fit`, `/api/jft`, `/api/export`, `/api/export-sd`, `/api/native/contrast`, `/api/native/tone`, `/api/calibrate` |
| `core/native_controls.py` | fp L stock Contrast (−5..+5, integer map ported line by line) and native TONE composition; curves read from the real MAIN image at `0xC09A6D44` with the profile's own verification |
| `web/shaders/sigma_isp.frag` | all 7 hardware stages in GLSL ES 3.00 with the camera's own polynomials (`floatBitsToInt` log2/exp2; `frexp`/`ldexp` are not available) |
| `web/app.js` + `index.html` + `style.css` | dark grading UI: split view, RGB curves, Matrix 1/2 with link + 11-bit warning, YCMAT, 24-node CEQ wheel with fold warnings, CKNEE, YGAM, RGB histogram / waveform / vectorscope, amount slider |

API timing: a full 17³-cube fit through `POST /api/fit` (adam 150 + L-BFGS 40 +
quantisation polish) is **2.8 s**, returning ΔE00 0.1698 / p95 0.4296 / match 96 %
for the `film` benchmark.

Tests: `tests/test_m3_server_native.py` (16) — sample round-trip, cube
diagnostics and error state, fit → export → importer accept, illegal-table
rejection, SD ZIP layout, JFT re-import, native contrast/tone endpoints, and the
native-controls ports (synthetic image + the real firmware when present).

## M4 — three-way pixel parity and E2E ✅

`tests/test_m4_webgl_e2e.py` (7) starts the real server, opens the real studio in
headless Chromium (SwiftShader WebGL2 via Playwright) and compares the canvas
against `core.isp_numpy` and the C oracle for 3 072-pixel images:

| payload | max channel error | pixels identical | console errors |
|---|---:|---:|---:|
| random, CKNEE off | **0** | **100.000 %** | 0 |
| random, CKNEE on | **1 / 255** | **99.935 %** | 0 |
| random, CKNEE off (triangulated luma) | **1 / 255** | **99.967 %** | 0 |

Plus: `uAmount = 0` reproduces the original within 1 code; the sensor
calibration matrix (`uCal`) matches Python exactly; the browser's YGAM encoder
and its CEQ word→degrees conversion match Python to the last bit; and the full
workflow (cube → diagnostics → fit → edit → export → `import_jft.py` accept →
re-import) runs end to end with the picture coming back unchanged.

## M5 — fp L sensor baseline + camera hand-off ✅

`fitter/calibrate_fpl.py`: a chart pair (RAW/`.npy`/16-bit + the camera's own
JPEG) becomes a 3×3 input matrix, fitted by weighted least squares with a
white-preserving constraint, reported with per-patch ΔE00 before/after.

* synthetic recovery of a known matrix: **max error 3.3e-15**
* ΔE00 before 1.644 → after 0.000 on the noiseless chart; with 2 % noise the
  residual is reported rather than hidden
* presets round-trip through JSON (`save_preset` / `load_preset`) and reach the
  shader as `uCal` (verified pixel-exact in the M4 suite)
* `POST /api/calibrate` does the same from two uploads; `GET /api/calibrate/identity`
  returns the neutral preset
* [`CAMERA_ACCEPTANCE.md`](CAMERA_ACCEPTANCE.md) is the card-deployment and
  shooting checklist, including what each failure mode means

## Acceptance fix round ✅

| Item | Fix | Verification |
|---|---|---|
| M4 E2E server startup probe | Replaced default `urllib.request.urlopen` (which routed `127.0.0.1` through the macOS system proxy and returned HTTP 400) with `urllib.request.build_opener(urllib.request.ProxyHandler({}))`, prints `proc.stdout` on timeout, and passes `--no-proxy-server` to Chromium | `tests/test_m4_webgl_e2e.py` — 7 passed |
| `/api/export-sd` path security & `.cube` naming | Removed arbitrary disk read `Path(request.cube_name).read_bytes()`; `/api/cube` retains uploaded bytes in `_cube_bytes[token]`, `ExportRequest` accepts `cube_token`, and `_safe_cube_stem` strips directories and repeated `.cube` extensions | `test_export_sd_blocks_arbitrary_file_read_and_sanitizes_name`, `test_export_sd_uses_uploaded_cube_bytes_via_token` |
| Matrix panel layout | Stacked **Matrix 2 (Chroma)** and **Matrix 1 (Luma)** as two 3×3 grids with full-width numeric inputs (`-1024..1023` unclipped) and dimmed/disabled M1 sync when `M1 = M2 (联锁)` is checked | Verified in headless Chromium (input width 92 px, `-1024` unclipped, M1 disabled/synced) |
| Bottom scopes bar | Switched `#scopes` to a 3-column equal grid (`RGB 直方图`, `波形图`, `矢量示波器`), increased vectorscope margin (`r = size / 2 - 14`) inside a bounded square frame to prevent bottom clipping, and moved `scopeMeta` to a compact corner badge | Verified in headless Chromium (3 equal cards, `168.7×168.7` vectorscope inside `204 px` bar) |
| `sigma_isp.frag` comment | Fixed line 26 `uYcmat[7]` comment from `// yr yg yb cbr cbb crr crb` to `// yr yb yg cbr cbb crr crb` to match `web/app.js` uniform order | `web/shaders/sigma_isp.frag#L26` |

## CAM1 direct SD export round ✅

| Item | Change | Verification |
|---|---|---|
| `core/jft_codec.py` | Added `camera_identity(cube_filename, cube_size)`, `camera_jft_key(...)`, `map_camera_enums(...)`, and `is_plain_3d_cube(...)` aligned byte-for-byte with `fpSup` `import.c` (`imp_identity`/`imp_author`), `lvb.c` (`lvb_jpath`/`lvb_jft_in`), and `library.py` | `test_camera_identity_and_sd_path_byte_exact`, `test_map_camera_enums_and_ensure_fpsup_comments` |
| `core/cube_io.py` | Added `ensure_fpsup_comments(...)`: synthesises a 2×2×2 identity placeholder `.cube` with 4 `# FPSUP_*` comments when `cube_bytes` is `None`, preserves existing `.cube` untouched when `FPSUP_INPUT_COLOR_SPACE` & `FPSUP_INPUT_GAMMA` are present, and prepends missing `# FPSUP_*` lines otherwise (BOM-safe) | `test_map_camera_enums_and_ensure_fpsup_comments` |
| `server/app.py` (`POST /api/export-sd`) | Switched default SD ZIP export to `CAM1` direct camera mode using finalized `.cube` bytes + length/filename for `CAM1` identity, `sd_path(..., fp=is_fp_range)`, `.JFT` header `(sha[0:8], color, gamma, 100, matrix)`, and `_import_check()` gate | `test_export_sd_zip_layout`, `test_export_sd_blocks_arbitrary_file_read_and_sanitizes_name`, `test_export_sd_uses_uploaded_cube_bytes_via_token` |
| `fitter/cli.py` & `CAMERA_ACCEPTANCE.md` | Updated `_export_sd` and `cmd_export_sd` to default to `CAM1` mode (with `--hash-name` preserving legacy SHA-256 naming) and documented `CAM1` card layout and naming in `CAMERA_ACCEPTANCE.md` | `test_fit_verify_export` |

## DNG decode fix, linear pre-controls & color-management UI round ✅

| Item | Change | Verification |
|---|---|---|
| `server/decode.py` & `server/app.py` (DNG fix + redecode) | Fixed `_decode_raw` 16-bit normalization to divide by `65535.0` instead of `raw.white_level` (preventing 4x overexposure on 12/14-bit raw files); added `wb_mode` (`camera` / `auto` / `none`) and `highlight_mode` (`clip` / `blend` / `rebuild`) options to `decode()`, `_decode_raw()`, and `POST /api/sample`; retained raw upload bytes in `_sample_sources` and added `POST /api/sample/{token}/redecode` | `test_decode_raw_normalizes_by_65535_and_honors_options`, `test_sample_redecode_and_validation` |
| `web/shaders/sigma_isp.frag` & `web/app.js` / `index.html` / `style.css` (linear pre-controls) | Added `uExposure` (`2^ev`) and `uWbGain` (`vec3`) uniforms before `uCal` in `sigma_isp.frag` (`uCal * (texture(uImage, uv).rgb * uWbGain * uExposure)`); added EV (`-3.0..+3.0`), WB Temp/Tint sliders with dblclick/one-click reset, and DNG-only RAW WB & highlight redecode selectors | `test_pre_exposure_and_wb_gain_match_python` + existing `test_m4_webgl_e2e.py` parity suite |
| `core/colorspace.py`, `core/cube_io.py`, `fitter/{sampler,cli}.py`, `web/*` (`.cube` color management) | Added `resolve_space` / `<fpsup_space>/<fpsup_gamma>` support so every valid `(FPSUP_INPUT_COLOR_SPACE, FPSUP_INPUT_GAMMA)` pair fits cleanly; exposed Color Space (incl. Camera Linear), Gamma (auto-linking `blackmagic-design` ↔ `blackmagic-film`), Color Matrix (`off`/`standard`), and Input Range (`unit`/`fp`) in the `.cube` panel; auto-populated from `/api/cube`, passed to `/api/fit` and `/api/export-sd` (`override_metadata` when user edits) | `test_export_sd_custom_color_management_matches_cube_and_jft_header`, `test_cube_color_management_selectors_and_bmd_linking` |

## Standard Color Matrix (`lvb_c2x_std`) fitting fix round ✅

| Item | Change | Verification |
|---|---|---|
| `core/colorspace.py` & `fitter/sampler.py` | Added exact Q20 `CAM_TO_XYZ_STD` / `CAM_TO_XYZ_OFF` from `fpSup/fpSup/lut/native/lvb.c` L286–291 and `camera_to_xyz_matrix(color_matrix, gamut=...)` matching `lvb_c2x` (`fp-sensor` always uses `CAM_TO_XYZ_STD`); wired `color_matrix` into `cube_input`, `target_lab`, and `measure` (converting `camera-linear` + `"standard"` via `CAM_TO_XYZ_STD` → Rec.709), plus `default_color_matrix(cube)` defaulting to `"standard"` | `test_camera_to_xyz_matrix_rules`, `test_default_color_matrix_and_cube_input`, `test_identity_fit_with_standard_color_matrix_recovers_sensor_correction` |
| `fitter/{optimizer,diagnostics,cli}.py` | Added `color_matrix` parameter (default `"off"` for M2 benchmark compatibility) and `FitResult.color_matrix`; updated `diagnostics` (`analyse`, `chart_block`, `report`) to evaluate with `result.color_matrix`; added `--color-matrix {standard,off}` (default `"standard"`) to `cli.py fit`, writing `matrix` (`standard -> 0`, `off -> 1`) into `.JFT` header and forwarding to `_export_sd` / `verify` | `test_fit_verify_export`, `test_fit_color_matrix_off_sets_header_matrix_one` |
| `server/app.py`, `web/index.html`, `web/app.js` | Added `color_matrix: Literal["standard","off"] = "standard"` to `FitRequest` and returned `color_matrix` from `/api/cube` and `/api/fit`; defaulted UI selector to `Standard（常规 LUT / 真机推荐）` with `OFF（仅用于 Color Mode OFF 拍的素材）` note, sent `color_matrix` to `/api/fit`, and synced fitted `color_matrix` into `/api/export-sd` | `test_fit_and_export_sd_respect_color_matrix_standard_vs_off`, `test_full_workflow_in_the_browser`, `test_sd_export_zip` |

## SIGMA ISP Studio Web UI Refactoring (Phase A / B / C) ✅

| Phase | Scope | Key Improvements |
|---|---|---|
| **Phase A** (Left Workflow & Design System) | `web/index.html`, `web/style.css`, `web/app.js` | Neutral dark grading studio theme (`#111214`/`#17181b`); collapsible numbered workflow accordions (`01 素材输入` / `02 LUT 导入与拟合` / `03 导出与机内预览`); drag-and-drop dropzones with file-name pills; segmented built-in test switcher (`24色卡` / `色轮` / `灰阶`); tinted EV / Temp / Tint sliders with center ticks & dblclick reset; inline `?` color-management tooltips; live `fp L 3.02 合规` pill, `fpSup/` SD path preview, fit result chips, and non-blocking toast notifications |
| **Phase B** (Right 6-Stage ISP Pipeline Panels) | `web/index.html`, `web/style.css`, `web/app.js` | Numbered `1..6` pipeline tabs with live amber modification dots; per-module `按住对比` (momentary bypass without mutating `state.hw`) and `重置本级` toolbars; Matrix Q9 integer ↔ float gain dual-mode + `SIGMA Standard` (`inv(M709)·CAM_TO_XYZ_STD`) preset; Curves Lightroom/Resolve channel pills + inactive curve overlay + real-time input/output histogram underlay + hover readout; YCMAT `Yr + Yg + Yb = 4096` lock & global saturation macro; CKNEE 4-axis semantic color cards (`+Cb / -Cb / +Cr / -Cr`) with curve highlight; CEQ dual view (**Polar Wheel** + **Horizontal Hue vs X** with continuous `0°..360°` spectrum bar) & node readout; YGAM output luma histogram underlay + `线性拉直` / `轻柔 S 曲线` / `电影暗部微抬` presets |
| **Phase C** (Broadcast Scopes + Stage Zoom/Pan/Eyedropper) | `web/index.html`, `web/style.css`, `web/app.js` | Resizable (`160px–360px` via `.scopes-resizer`) and collapsible (`#toggleScopesBtn` / `#collapseScopesBtn`) bottom `#scopes` bar; **RGB Histogram** upgraded to smooth Bezier area fill (`lighter` additive RGB + white overlap + Luma contour), `0%/25%/50%/75%/100%` dashed grid, and real-time shadow/highlight clip badge (`黑 X% · 白 Y%` with amber/red warning); **Waveform** upgraded with `Parade | RGB | Luma` mode switcher, `0/20/40/50/60/80/100 IRE` dashed graticule + `18%` mid-gray hairline, and high-density `ImageData` phosphor accumulation; **Rec.709 Vectorscope** upgraded with `1× | 2×` zoom, `25%/50%/75%/100%` rings, 75% `R/Mg/B/Cy/G/Yl` target boxes, `123°` Skin-Tone I-Line, and true-RGB colored density heat splatting; **Central `#stage`** enhanced with floating `适配 (Fit) | 100% | 200%` zoom + drag-pan wrapper (preserving `#view` WebGL2 texture resolution & Fit pixel parity), `重置分屏 50%` & UV-locked `#splitHandle`, and live `#pixelReadout` eyedropper (`(x, y)`, swatch, Rec.709 RGB, CIE Lab) via single-pixel `gl.readPixels` |

Verified end-to-end at `1440×900` in headless Chromium (`artifacts/studio-pro-ui.png`) alongside the full 149-test suite with zero console errors.

## fp L 3.02 Stock Color Mode Extraction, Analysis & Studio Integration ✅

| Item | Change | Verification |
|---|---|---|
| `core/native_controls.py` | Added `$FPL_MAIN` / `$FPL_DATA` lookup and `find_data_image()` with graceful `None` fallback when local firmware images are absent | `test_find_main_and_data_images_graceful_fallback` |
| `core/stock_modes.py` | Implemented full fp L 3.02 ISP root (`0xC2F28ECC`) parser across all 6 tables (`matrix_2`, `matrix_1`, `ycmat` with boot `[1224,2403,469]` init, `curve_multiplier_keys`, 6-plane `ceq`, `curve_mode` + `0xC09A6D44` curve directory), boot fallbacks (`0xC0B6E6D8` for `Standard` Key 0 and `Warm Gold` M1), verified ISP Key ↔ Color Mode mapping (`0xC02CE270` / `0xC02C5D88` / `0xC2E50F34`), standard Studio `hw` builder, and structured recipe summary | `test_extract_stock_modes_from_real_firmware` (all 16 modes + all 36 `curve_mode` keys verified with `isp_numpy.code_rgb`) |
| `tools/extract_stock_modes.py` & `artifacts/FPL302_STOCK_MODES_ANALYSIS.md` | CLI extractor generating detailed Markdown comparison report across all 16 official fp L 3.02 Color Modes + full 36-key catalogue (M1≠M2, 3ch curves, shared Slot 16 family, Cinema/Teal&Orange `ORG_S=1024`, boundary `8191`/`682` analysis) | `artifacts/FPL302_STOCK_MODES_ANALYSIS.md` |
| `server/app.py` | Added `GET /api/stock-modes` (graceful `{available: false, modes: []}` when absent) and `GET /api/stock-modes/{mode_id}` returning full Studio `hw` JSON + `summary` | `test_api_stock_modes_list_and_detail_and_sd_export`, `test_api_stock_modes_when_firmware_missing` |
| `web/` (`index.html`, `style.css`, `app.js`, `shaders/sigma_isp.frag`) | Added `fp L 3.02 原厂 Color Mode 预设库` card (16-mode selector, `载入编辑`, `设为分屏对比基准` toggle, compact recipe summary, and one-click `修正边界` for `8191`/`682` stock edge cases); added `uCompare`/`uUseCompare` offscreen FBO compare pass in `sigma_isp.frag` + `app.js` switching split view to `分屏 原厂 | 当前` (`左侧: 原厂 <模式名> | 右侧: 当前 LUT`) while keeping `uView == 0/1/2` zero-regression | `test_browser_stock_mode_load_and_split_compare`, `test_m4_webgl_e2e.py` |

## Look Library, 4-Mode Compare & Live Look Filmstrip (M6 Step 1 + Step 2) ✅

| Item | Change | Verification |
|---|---|---|
| `core/look_library.py` & `server/app.py` (Step 1) | Implemented atomic JSON look library under `library/looks/` (`$SIGMA_LOOKS_DIR` override) with `GET/POST/PATCH/DELETE /api/looks` CRUD, strict ID validation, and `default=Standard` + 4 compare modes (`uView = 2` Wipe H, `8` Wipe V, `9` Side-by-Side, `10` Butterfly) + `交换 A/B` / `按住看 A` | `test_looks_api_crud_lifecycle`, `test_looks_api_rejects_invalid_ids_and_payloads`, `test_browser_default_standard_and_four_compare_modes` |
| `web/` (`index.html`, `style.css`, `app.js`) (Step 2) | Added collapsible top Look Filmstrip (`#lookStrip` + `#toggleLookStripBtn`) with category filter (`全部` / `fp L 原厂 (16)` / `我的风格库 (N)`), `+ 保存当前到风格库` + fit-result `★ 保存到我的风格库` button, `EDIT`/`REF` badges, quick `REF` / Shift+Click / Right-Click compare assignment, inline `✎` rename & `×` delete, two-way sync with `#stockModeSelect`, and shared `160×106` WebGL2 FBO batch thumbnail renderer (debounced refresh on sample / EV / WB / calibration / library edits) | `test_browser_look_filmstrip_thumbnails_and_crud`, `artifacts/studio-gallery-compare.png` (1440×900) |

## Viewer Color Management & Input ICC Profile Auto-Conversion ✅

| Item | Change | Verification |
|---|---|---|
| `web/shaders/sigma_isp.frag` | Added `uniform int uDisplayMode` (`0` = raw Rec.709 2.4 for offscreen scopes / `uCompare` FBO / M4 parity; `1` = `Rec.709 2.4 → sRGB (EOTF 2.2)` via `pow(code, 2.4 / 2.2)`; `2` = `Rec.709 2.4 → Display P3 (EOTF 2.2)` via `pow(2.4) → M_709_TO_P3 → pow(1/2.2)` verified against `colorspace.from_xyz_matrix("p3d65") @ colorspace.to_xyz_matrix("709")`), leaving `uView == 3..7` debug probes unaffected | `test_browser_viewer_color_management_modes`, `test_m4_webgl_e2e.py` (max error ≤ 1/255) |
| `web/` (`index.html`, `style.css`, `app.js`) | Added `#viewerCsSeg` (`sRGB (2.2)` / `P3 (2.2)`) segmented switcher in header, `gl.drawingBufferColorSpace` switching (`"srgb"` / `"display-p3"`) with `try/catch` + toast fallback, `#badge` Viewer tag readout, synchronized Look Filmstrip thumbnail re-rendering (`renderHwThumbnailToCanvas`), inverse-compensated `#pixelReadout` eyedropper (keeping Rec.709 2.4 RGB & Lab invariant across Viewer modes), and `window.__sigma.{setDisplayMode,getDisplayMode}` hooks | `test_browser_viewer_color_management_modes` |
| `server/decode.py` | Added embedded `icc_profile` detection and `PIL.ImageCms.profileToProfile` conversion to sRGB (`RELATIVE_COLORIMETRIC`) in `_decode_raster()` before linearization, recording the source ICC description in `Sample.note` with safe fallback on corrupt profiles (leaving `.DNG` `ColorSpace.raw` untouched) | `test_decode_raster_converts_embedded_display_p3_icc` |

## Master Stress Chart & 2W×H Dual Compare Upgrade ✅

| Item | Change | Verification |
|---|---|---|
| `web/app.js`, `web/index.html`, `web/style.css` (`stress` chart) | Added 960×640 3:2 linear-RGB (`0.18` grey background) **Master Stress Chart** (`testPatterns.stress()`) with 6 precision zones: ColorChecker 24, 360° Hue×Saturation Wheel with 24-sector ticks, 6-row Skin Tone Matrix (`-2.5..+2.0 EV`), Continuous Grey Ramp + 11-Stop Zone Wedge (`0%..100%`), R/Y/G/C/B/M Highlight/Shadow Sweeps, and Near-Black Chroma (`0.015..0.075`) + B&W resolution targets; updated `#testSegmented` to `综合压力图 \| 24色卡 \| 色轮 \| 灰阶` with `stress` as default initial chart | `test_browser_master_stress_chart_and_2w_dual_compare` |
| `web/app.js` & `web/shaders/sigma_isp.frag` (`2W × H` dual compare) | Upgraded `Side-by-Side (uView == 9)` and `Butterfly (uView == 10)` to dynamic `2W × H` canvas sizing (`syncCanvasSize()` + `applyStageTransform()`/`syncSplitHandlePosition()`) so both A and full/mirrored B render at exact 1:1 original aspect ratio with a 1–2px neutral dark center divider; updated `#pixelReadout` eyedropper in `2W × H` mode to map left half to `A (x, y)` and right half to `B (x, y)` (inverse-mirrored `2W - 1 - ix` in Butterfly) | `test_browser_default_standard_and_four_compare_modes`, `test_browser_master_stress_chart_and_2w_dual_compare`, `artifacts/studio-stress-butterfly.png` (1440×900) |

## Batch Export All Custom Looks to Dated SD Card Package ✅

| Item | Change | Verification |
|---|---|---|
| `server/app.py` (`POST /api/looks/export-sd`) | Extracted shared `_build_sd_look_files` helper and added `POST /api/looks/export-sd`: returns 400 when library is empty; validates every saved look (`_hw_from_json` + `fp_l_issues`, returning 422 with look name & reason on violations); case-insensitively deduplicates safe `.cube` stems (`_2`, `_3`, ...); generates 2×2×2 `# FPSUP_*` placeholder `.cube` + 0 EV `JFC1` CAM1 `.JFT` verified by `fplsup/lut/import_jft.py`; packages under `sigma-fpl-sd-YYYYMMDD/{fpSup/LUT,fpSup/LUTDATA,manifest.json,README.txt}` with `Content-Disposition`, `X-Export-Count`, and `X-Export-Folder` headers | `test_export_all_custom_looks_to_dated_sd_zip` |
| `web/` (`index.html`, `style.css`, `app.js`) | Added `#exportAllLooksSdBtn` (`导出全部风格到 SD (N)`) in `03 导出与机内预览` and compact `#stripExportAllBtn` (`导出全部 SD`) beside `#saveLookBtn` in `#lookStrip`, auto-updating counts & disabled states on library CRUD and triggering dated ZIP download + toast summary | `test_browser_look_filmstrip_thumbnails_and_crud` |

## Final state

`PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers .venv/bin/python -m pytest -v tests`

| file | tests | covers |
|---|---:|---|
| `test_m0_oracle.py` | 5 | C oracle build/load, identity, packed parity |
| `test_m1_isp_parity.py` | 17 | 5 payload classes × (numpy, float32 twin, torch), gradients, grey axis |
| `test_m1_jft_roundtrip.py` | 22 | byte-exact codec, corruption, CAM1 identity/enums, import_jft acceptance |
| `test_m2_audit.py` | 10 | the phase-0 fixes |
| `test_m2_cli.py` | 6 | inspect/fit/verify/compare/export-sd (CAM1 + `--hash-name` + `--color-matrix`) |
| `test_m2_cube_and_color.py` | 32 | cube parsing/tetrahedral/diagnostics, spaces, `CAM_TO_XYZ_STD`/`OFF` & Standard fit, ΔE00 golden pairs |
| `test_m2_fitter_benchmark.py` | 13 | six-look benchmark vs the camera's own fit |
| `test_m3_server_native.py` | 26 | FastAPI endpoints, DNG 65535 norm & redecode, embedded ICC → sRGB raster decode, `color_matrix` fit/export, CAM1 SD export + custom metadata + import_jft, native Contrast/TONE |
| `test_m4_webgl_e2e.py` | 9 | three-way pixel parity, amount, calibration, `uExposure`/`uWbGain`, `.cube` color-mgmt UI, full workflow |
| `test_m5_calibrate.py` | 10 | sensor matrix recovery, presets, API |
| `test_m5_stock_modes.py` | 6 | fp L 3.02 stock Color Mode extraction, API endpoints, CAM1 SD export, WebGL2 load & split-compare E2E |
| `test_m6_looks_and_compare.py` | 7 | `/api/looks` CRUD & validation, `POST /api/looks/export-sd` dated batch SD ZIP + `import_jft.py` acceptance, default `Standard` + 4 compare modes (`2W×H` Side-by-Side & Butterfly), Look Filmstrip WebGL2 thumbnails & library CRUD + batch export E2E, Viewer color-management (`srgb22`/`p3_22`) E2E, Master Stress Chart & `2W×H` eyedropper E2E |

Everything is offline: no camera was touched, no card was written, and the two
reference repositories are untouched.

### Run it

```sh
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers .venv/bin/python -m pytest -v tests
.venv/bin/python -m server --port 8791      # http://127.0.0.1:8791
.venv/bin/python -m fitter.cli fit look.cube -o out/ --report --export-sd SD/
```

Artifacts: `artifacts/m1_parity.json`, `artifacts/m2_benchmark.json`,
`artifacts/report-film.{html,png,json}`, `artifacts/studio-film-fit.png`
(a real fit loaded into the studio, amount 82 %), `artifacts/studio-pro-ui.png`
(Phase A/B/C refactored Studio UI at 1440×900 with Parade waveform, Rec.709 vectorscope, CEQ Hue-vs-X, and live eyedropper), `artifacts/FPL302_STOCK_MODES_ANALYSIS.md`
(fp L 3.02 stock Color Mode hardware extraction & comparison report), `artifacts/studio-gallery-compare.png`
(Look Filmstrip + Side-by-Side Standard vs Teal & Orange compare + fit-saved custom look at 1440×900),
`artifacts/studio-stress-butterfly.png`
(Master Stress Chart 960×640 + 2W×H Butterfly Standard vs Teal & Orange compare + Look Filmstrip + CEQ wheel + Broadcast Scopes at 1440×900).

## HANDOFF_ISP_ACCURACY M7–M10 ✅ (2026-12-12/13)

Full detail: `artifacts/HANDOFF_ISP_ACCURACY_REPORT.md`. Baseline before work:
147 passed / 2 skipped / 5 deselected; after: **208 passed / 2 skipped /
5 deselected** (non-browser subset) with 7 new test modules/tests.

### M7 — unified export, chart and evaluation

| Item | Change | Verification |
|---|---|---|
| Native chart | `core/checker.py` reads the pinned `checker_q20.bin` (SHA-256 `18f666aa…283b`), 72 camera-RGB samples + 168 grey rows, explicit error on missing/changed file | `test_m7_evaluation.py::test_native_checker_*` |
| Evaluation service | `fitter/evaluation.py`: source/payload hashes, transform, 72-point ΔE76 protocol (camera p95 rule, half-up match), ΔE00 validation (p95/p99/max + groups), optional JFC1 24:48 | `test_m7_evaluation.py` (6 tests) |
| Server export | Removed `_chart_from_hw`/`_stats_from_hw` self-compare; `/api/fit`, `/api/export`, `/api/export-sd`, batch Looks share one evaluation; standalone JFT identity follows FPSUP metadata | `test_m7_export_paths.py` (5 tests), updated `test_m3_server_native.py` |
| No-target | 409 `no_reference_lut` for scored exports; explicit `require_score=false` unscored path (no JFC1, `scoring=unscored` in receipt/manifest/README) | `test_web_export_refuses_an_unscored_export_and_labels_the_opt_in` |
| Training labels | `Stats.kind="train"`; CLI header writes protocol ΔE76, `fit.json` keeps validation ΔE00; diagnostics separate protocol/validation/train | `test_cli_fit_header_uses_the_protocol_not_the_training_stats` |
| Web | shared export request builder + `cube_token`; evaluation display; stale-number invalidation; association cleared on JFT/stock/Look load | JS syntax + browser suite (see M10 note) |

### M8 — colour, calibration, display

| Item | Change | Verification |
|---|---|---|
| ACES | `ACES (AP0)` label; `acescct` → AP1/D60 via local matrix + upstream Bradford adaptation; official AP0→AP1 matrix matched to 4.8e-11; camera enum rejection instead of Rec.709 substitution | `test_m8_color_and_calibration.py` (ACES 5 tests) |
| Calibration | `linear709_to_lab` (0.18 → L* 49.496; 0.18 vs 0.20 → 2.338 ΔE00); linear-domain patch means; explicit `reference_encoding` + `raster_curve` | M8 calibration tests, updated `test_m5_calibrate.py` |
| Viewer | requested/effective display mode with full fallback; thumbnails converted to sRGB; float eyedropper with 8-bit fallback note; direct-.cube compare shares sample size and invalidates | `test_viewer_display_fallback_and_float_eyedropper` (browser) |
| RAW | `raw_mode` / `exposure_mode` are explicit and logged; default compat path unchanged | `test_raw_native_and_color_managed_are_distinct_paths` |

### M9 — sampling, objective, optimiser

| Item | Change | Verification |
|---|---|---|
| Baseline | A/B/C re-measured with fixed seeds and the real DNG; B/C reproduce the hand-off within ~1 %, film A differs (0.2129 vs 0.1953) because the M9.3 weighted candidate selection is applied | `artifacts/accuracy/baseline_abc.json`, report table |
| Sampling | `SamplingConfig`/`build()` balanced & adaptive, 8–9 groups with budgets, Sobol exposure/highlight/grey/skin/gamut/real generators, audit, validation set | `test_m9_sampling_objective.py` (9 tests) |
| Objective | v2 weighted base + CVaR tail + neutral/skin, `1/3437` regularisation scale | NumPy/Torch agreement test |
| Optimiser | Adam same-point loss, `yr+yb` broadcast fix, weighted polish/candidates, candidate pool incl. unpolished C baseline & Adam best, NaN-gradient/LBFGS guards | `test_m9_optimizer.py` (7 tests) |
| Gate | `fitter/acceptance.py` mean/p95/tail/max thresholds; all-fail → old baseline | `test_m9_acceptance.py` (5 tests) |

### M10 — architecture and regression

| Item | Change |
|---|---|
| Duplicate tests | The three identical `test_browser_master_stress_chart_and_2w_dual_compare` bodies (two shadowed) collapsed to one |
| Caches | `BudgetedLRU` for samples/sources/cubes/cube_bytes/fits/builtin with LRU, pinning during fits, structured 410, `/api/cache/status` |
| Concurrency | decode in `run_in_threadpool`, duplicate identical fit → 409, client `fitSeq` guard |
| Spaces | `GET /api/spaces` exposes the Python colour-space table; `tests/test_m10_spaces.py` parses `web/app.js` and fails if the JS maps drift |
| Docs | README (EN/ZH) accuracy + profile/bench sections; this record; consolidated report |

Full run (`pytest -o addopts= -q -rs`): **208 passed, 5 skipped, 2 failed,
10 errors** — every failure/error is the environment's `WebGL2 is not
available` at `initGL`; the 5 skips are missing fp L firmware images.

Known unresolved: balanced/adaptive regress the extreme hue-twist look (gate
rejects them, legacy stays default); no camera or multi-scene validation; the
browser suite needs a WebGL2-capable Chromium (this sandbox's headless shell
1255 returns no WebGL2, so 10 browser cases error at `initGL` and 2 fail). Pre-M7 self-compare export scores are marked **unverified** and
cannot be recomputed without their source LUTs.

## HANDOFF_ISP_ACCURACY v2 — M6.5 + ACCEPTANCE_ISP_V2 remediation ✅ (2026-12-13)

Full detail: `artifacts/ACCEPTANCE_ISP_V2_REPORT.md`; 2.2 accuracy data in
`artifacts/accuracy-gamma22/`; web/bench proof in
`web_bench_consistency.json`.

| Item | Change | Verification |
|---|---|---|
| M6.5 outputs | `srgb-g22` default (sRGB primaries/D65/pure 2.2), `rec709-gamma24` and piecewise `srgb` explicit; `render_target` single conversion; output-aware NumPy/Torch Lab; C hot start still 2.4-compatible and re-scored under 2.2 | `test_m65_output.py`, `test_m65_render_target.py`, `test_m65_evaluation.py`, `test_m65_optimizer.py` |
| Output plumbing | `source_output`/`isp_output` on FitRequest/ExportRequest/CubePreviewRequest, CLI flags, config receipt, diagnostics, SD manifest, Web selectors, shader uniform and P3/2.2 math; exported companion `.cube` baked into the target encoding | `test_m65_output.py`, `test_v2_server_outputs.py`, `test_v2_cube_bake.py` |
| B1 scoring | result cards / Look tags / saved Looks use protocol Match only; legacy saved scores show “未验证”; stale cards cleared on edit/source/transform | JS + browser suite (env-blocked) |
| B2 CLI | `export-sd` re-scores against the shipped cube; black→white regression now 81.39/99.73/107.05; hash re-export rebinds and warns; no-cube scored export refused | `test_v2_cli_export.py` |
| B3 no-source | explicit path writes `*.hw.json` hardware presets only; saved Looks retain source privately and batch export re-scores them | `test_v2_looks.py` |
| C config | one `fitter/config.py` resolver for Web/CLI/server/bench; web request isp_output honoured; `config_sha256` in receipts | `test_v2_web_bench.py`, `artifacts/accuracy-gamma22/web_bench_consistency.json` |
| C loss | v2 objective used by polish and candidate selection; NumPy/Torch rank real candidates identically | `test_m65_optimizer.py` |
| C gate | actual fit runs a full legacy baseline fit, independent selection set (no training row), per-check gate and legacy fallback; thresholds mean/P95 0.02/5%, tails 0.05/10% | `test_v2_gate.py`, `test_v2_validation.py`, `test_m9_acceptance.py` |
| D | fingerprint includes source/transform/output; fitSeq invalidated on changes; decimate before float64 (peak-RSS test) | `test_v2_memory.py` + Playwright stale-fit test |
| E | SD browser test self-contained with sourced/unscored cases; amount=0 covers 2.2 and 2.4 | `tests/test_m4_webgl_e2e.py` |

Tests: non-browser **257 passed / 2 skipped / 5 deselected**; full run
**257 passed / 5 skipped / 2 failed / 11 errors**, all browser cases failing at
`initGL` because this sandbox's Chromium has no WebGL2. `git diff --check` clean.

## ACCEPTANCE_ISP_V2_ROUND2 remediation ✅ (2026-12-13)

Full detail: `artifacts/ACCEPTANCE_ISP_V2_ROUND2_REPORT.md`. P0/P1 issues fixed
after failing tests; existing Gamma 2.2 / C-compatibility / fallback behaviour
kept.

| Item | Change | Verification |
|---|---|---|
| R1 Studio reads own 2.2 tags | output tags decoded by the Studio (info), unknown still error; camera package only when `rec709-gamma24` + binding-equivalent, otherwise `studio/` package; explicit camera refusal 409 with studio alternative; upstream `library.author_settings` contract tested | `test_v2r2_cube_roundtrip.py`, `test_v2r2_delivery.py`, updated m3 |
| R2 bake | resample whole pipeline over the real input range; preserve DOMAIN/INPUT_RANGE, 1D + combined shaper, asymmetric domain; declared 8e-4 budget with grid refinement or refusal | `test_v2r2_cube_roundtrip.py` |
| R3 delivered score | score the final shipped cube; header 30.58/36.60/41.38 for the acceptance case; original and delivered scores + `binding_equivalent` in manifest; independent JFC1 recompute | `test_v2r2_delivery.py` |
| R4 source defaults | API/CLI fit use declared output when omitted; explicit override wins | `test_v2r2_source_default.py` |
| R5 refresh | encoding switch cancels stale direct-cube/fit, clears cards/meta, refreshes A, updates labels; “原生色卡 ΔE00” separate from selection/test | Playwright `test_output_switch_refreshes_direct_cube_and_invalidates_scores` |
| E | viewer browser expectations split into default 2.2 + explicit 2.4 with independent formulas; SD test self-contained | `test_m6_looks_and_compare.py`, `test_m4_webgl_e2e.py` |

Non-browser: **274 passed / 2 skipped / 5 deselected**. Full: **274 passed /
5 skipped / 2 failed / 12 errors**, all browser cases at Chromium startup /
no WebGL2.

Delivery note: 2.2 output is no longer packaged as a camera auto-rebuild
package; `studio/` packages carry the scored JFT and Studio cube. The camera
contract (Rec.709 / Gamma 2.4 output) is documented and enforced rather than
bypassed.

## ACCEPTANCE_ISP_V2_ROUND3 remediation ✅ (2026-12-13)

Full detail: `artifacts/ACCEPTANCE_ISP_V2_ROUND3_REPORT.md`. Test-first: the
two new files contain the failing cases that drove each fix.

| Item | Change | Verification |
|---|---|---|
| P0-1 double conversion | `shipped_output_encoding()` resolves the output of the final bytes (bake tag → declared → unchanged-fit declaration → conflict) before scoring; manifest `transform` = requested, new `delivered_transform` records the shipped output and any conflict; header/JFC1/`binding_equivalent` all come from the delivered evaluation | `test_v2r3_delivery.py` (Web, batch, all 48 JFC1 words), `test_v2r3_domain_cli.py` (CLI both directions) |
| P0-2 camera gate | `camera_compat()` parses the exact bytes with upstream `cube.py` + `library.author_settings`, checks 16 MiB / 65³ / delivered output / binding equivalence; explicit camera → 409 with the upstream reason, auto → `studio/` with `camera_refusal`; oversized or un-bakeable requests → 422, never 500 | `test_v2r3_delivery.py` (2.2 relabel, 68³ refinement, 16 MiB, piecewise-sRGB 129³) |
| P0-3 asymmetric DOMAIN | `Cube.range_1d/3d` are `(2,3)` per-channel arrays used by `_interp1d`, `_interp3d` and the bake (grid, probes, clipping); `DOMAIN_*`/`INPUT_RANGE` mixing and combined-shaper DOMAIN are rejected at import; serialisation uses the form upstream accepts | `test_v2r3_domain_cli.py` (upstream `(0.5, 0.25, 0.125)`, text round-trip, bake) |
| P1-1/P1-2 CLI | `fitter/exporting.build_package()` is the one builder for Web, `fit --export-sd` and `export-sd`; the `--hash-name` branch no longer references undefined locals; the fit passes its resolved input space/matrix instead of the source-file defaults; `export-sd` gained `--source-input-space/--source-color-matrix` | `test_v2r3_domain_cli.py` (hash-name runs, camera package exit 0, three-way header/cube agreement) |
| P1-3 Web | `exportSd` reads `X-Package`; the preview branches on the selected fit output; batch reads `X-Export-Camera/Studio/Presets`; manifest `packages`; batch README labels each look and no longer promises `fpSup/` | `test_v2r3_domain_cli.py` (app.js contract), `test_v2r3_delivery.py` (mixed batch counts/README) |

Non-browser: **299 passed / 2 skipped / 5 deselected** (round 3 adds 25).
`web_bench_consistency.json` regenerated (`same_config`/`same_payload` true).
Delivery note unchanged: a 2.2 target ships as a `studio/` package; camera
packages are only produced for an upstream-validated Rec.709 / Gamma 2.4
definition.

## ACCEPTANCE_ISP_V2_ROUND5 remediation ✅ (2026-12-13)

Full detail: `artifacts/ACCEPTANCE_ISP_V2_ROUND5_REPORT.md`. The fp input range
is now part of the effective input transform everywhere; test-first in
`tests/test_v2r5_fp_range.py` (14 cases).

| Item | Change | Verification |
|---|---|---|
| P0 fp range | `cube_io.fp_policy` asks the upstream `fp_range.head_word/fp` about the shipped bytes; `effective_input_cube` builds the evaluation copy (Gamma 2.4 fp 3D range `0.02704802..3.17480210`, Linear 4096-point shaper). Raw and evaluation copies stay separate; own-range/1D-stage files are read as written | `test_v2r5_fp_range.py` (upstream `finish` comparison, 0.5 grey 0.15025061) |
| Fit / preview | `FitConfig`/`FitRequest.input_range`, `optimizer.fit(eval_cube=…)`, `/api/fit` returns `input_range`+`effective_input`, `/api/cube/preview.input_range` | fit-with-fp test, CLI fit, preview path |
| Score / package | `score_delivery(fit_input_range=…)` scores the camera reading and never calls an fp mismatch equivalent; `camera_compat` names it; `_fp` cache name comes from the upstream verdict on the shipped bytes | unit 0.05/99 % camera vs fp 46.58689/0 % studio; explicit camera 409 |
| CLI / batch / Web | `fit --input-range`, `export-sd --fit-input-range`; `fit --export-sd` passes its own range; batch looks read `source_config.fit_input_range`; Web sends the range to fit/preview/export, stores it in saved looks, and invalidates fits/scores on change | CLI tests, mixed batch, app.js contract test |

Acceptance repro: unit delivery 0.05/0.12/0.14 (99 %, camera); same hw delivered
as fp 46.59/68.36/73.39 (0 %, `studio/`, `camera_refusal`); a fit performed with
`input_range=fp` then delivers a camera-valid `_fp.JFT` whose header equals its
own protocol score. Linear + fp uses the upstream shaper but is never a camera package
(wide 8x axis rejected by the fp L importer); non-unit DOMAIN and 1D+3D files
are byte-identical for unit/fp.

Non-browser: **313 passed / 2 skipped / 5 deselected** (round 3: 299).
`web_bench_consistency.json` regenerated with `input_range: unit` in the resolved
config. Delivery policy unchanged: a 2.2 target is a `studio/` package.

## UI simplification ✅ (2026-12-13)

The page now exposes one fitting method and folds the hardware tools away
without deleting them. Static contract: `tests/test_v2r7_ui_simplified.py`.

| Item | Change | Verification |
|---|---|---|
| One fit method | removed the 采样模式 / 随机种子 / 目标函数 selectors; every page fit sends `profile=balanced`, `objective_version=v2`, `seed=302` (the CLI still reproduces `--profile legacy --objective v1`) | page request captured in Chrome: `{profile:"balanced", seed:302, objective_version:"v2"}`, result card shows “balanced 采样” |
| Advanced fold | header `高级 ▾` toggles `body.advanced-on`; the Matrix/Curves/YCMAT/CKNEE/CEQ/YGAM panel, the stock Color-Mode library and the RAW decoder switches are hidden by default, the stage widens 636→992 px; preference kept in `localStorage` | Chrome: panels 隐藏/显示、stage 宽度、Tab 切换与曲线画布均正常，0 page error |
| Compatibility | every advanced element stays in the DOM, so exports, looks and hardware editing are untouched; `test_m65_output` updated for the removed objective selector | non-browser: **320 passed / 2 skipped / 5 deselected** |

## Camera-ready default delivery ✅ (2026-12-13)

Symptom: an exported `.JFT` was not used by the fp L ("enable → it re-converts").
Two causes: the page default produced a `studio/` package (2.2 target, which the
camera's author contract rejects), and a Camera-Linear source was relabelled
`rec709/gamma24` instead of the camera menu's real pair `Rec.709 + Linear`.
Static/API contract: `tests/test_v2r8_camera_default.py`.

| Item | Change | Verification |
|---|---|---|
| Camera-ready default | page source/fit output default to `rec709-gamma24`; an undeclared author output no longer drags the selector back to 2.2; "导出交付包" yields `fpSup/LUT/*.cube` + CAM1 JFT | Chrome click-through: camera package, `binding_equivalent=true`, cube tags `rec709/linear`, JFT key `(CAM1, 6, 3, 100, 0)` |
| Camera Linear label | `_fpsup_defaults_for_input_space("camera-linear")` → `("rec709","linear")`; `selectedExportMetadata` writes `input_gamma=linear`; `exporting._same_input_space` treats `camera-linear` ≡ `linear-709` | enum test, input-transform equivalence (≤1e-5), end-to-end camera package |
| Safety | `library/looks/sources/` (private saved LUT bytes) added to `.gitignore` | `git status` clean of it |

Non-browser: **323 passed / 2 skipped / 5 deselected**. The fp L importer still
accepts the package; real-camera cache hit is for the user to confirm
(LUT strength must stay 100 %, and both folders copied).

## Delivery is camera-only (2026-12-14)

The page no longer offers a 2.2 delivery: the fit output is fixed to
`rec709-gamma24`, the selector is gone, and `selectedIspOutput()` / the debug
hook refuse anything else. 2.2-authored cubes still ship by setting the *source*
output to `srgb-g22` (baked to 2.4, ≤8e-4). Old 2.2 looks warn on load and must
be re-fitted + re-saved before a batch export can produce camera packages.
Also fixed on the way: `syncOutputConfigUI` used the wrong compare-mode field
(`isDirectCube`) so a transform switch never refreshed the direct-cube preview;
the transform fingerprint now includes `input_range`.

Non-browser: **324 passed / 2 skipped / 5 deselected**. Chrome: no `#ispOutput`,
fixed label “Rec.709 / Gamma 2.4（固定）”, fit request carries
`isp_output=rec709-gamma24`, export ZIP is `fpSup/` + `package=camera`.
