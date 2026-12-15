# SIGMA ISP Studio

[简体中文](README.zh-CN.md)

Bit-exact **SIGMA fp L (firmware 3.02)** ISP simulation, an offline `.cube` → `.JFT` fitter, and
a real-time grading station in the browser — one engine, three checkable surfaces
(Python, PyTorch, WebGL2) held against the upstream C implementation.

> **Note**: Currently developed and tested only for **SIGMA fp L (3.02)** with [fpLSup](https://github.com/kxms/fplsup). SIGMA fp has not been tested.

Status: **274 non-browser tests passing, 2 skipped, 5 browser tests deselected in this sandbox** (see `PROGRESS.md`).

![SIGMA ISP Studio Overview](artifacts/studio-stress-butterfly.png)

**Live Look Gallery & Compare Controls**
![Look Gallery](artifacts/screenshots/look-gallery.png)

**LUT Stress Chart & Butterfly Mirror Compare (2W × H)**
![Butterfly Compare](artifacts/screenshots/butterfly-compare.png)

**24-Node CEQ (Polar Wheel & Hue-vs-X Curve)**
![CEQ Panels](artifacts/screenshots/ceq-panels.png)

**Scopes (Histogram, RGB Parade Waveform, Rec.709 Vectorscope)**
![Scopes](artifacts/screenshots/scopes.png)

## Prerequisites (Camera Setup)

Stock SIGMA fp L firmware cannot load custom `.cube` / `.JFT` LUTs on its own. Before deploying files exported by this studio to your camera:

1. Ensure your camera is running **SIGMA fp L firmware 3.02**.
2. Go to **[kxms/fplsup](https://github.com/kxms/fplsup)** and follow its instructions to set up `fplsup` on your SD card (this studio only handles PC-side fitting, grading, and LUT export).
3. Verify that `System → fpSup → LUT Manager` opens on your camera before copying exported `fpSup/LUT/` and `fpSup/LUTDATA/` files onto the card.

## Quick Start

```sh
# 1. install (Python 3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy torch pytest fastapi uvicorn \
    python-multipart rawpy pillow httpx playwright
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers .venv/bin/python -m playwright install chromium

# 2. verify everything
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers .venv/bin/python -m pytest -v tests

# 3. start the studio
.venv/bin/python -m server --port 8791      # then open http://127.0.0.1:8791

# 4. or stay on the command line
.venv/bin/python -m fitter.cli inspect look.cube
.venv/bin/python -m fitter.cli fit look.cube -o out/ --report --export-sd SD/
```

The reference checkouts must sit next to this directory:

```
FPL_SUP/
├── fpSup/     # ijigen/fpSup  (jfit.c, jft.py, color.py …)   read-only
├── fplsup/    # kxms/fplsup   (import_jft.py, native_*.h …)  read-only
└── sigma-isp-studio/
```

## What it does

```
                 ┌──────────────────────────────────────────────┐
 cube ──────────▶│ fitter: jf_host hot start → ΔE00 autograd →  │──▶ .JFT (12 856 B)
 (.cube)         │         quantisation-aware ±1 polish         │      + JFC1 chart
                 └──────────────────────────────────────────────┘      + SD layout
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
        core/isp_numpy + core/isp_torch            server/ + web/ (WebGL2)
        pixel-exact, differentiable              60 fps grading station
```

## Precision (all measured, all in `PROGRESS.md`)

| Surface | Against | Result |
|---|---|---|
| `core/isp_numpy` (float64, camera polynomials) | C oracle `jfit_host.c` | max \|ΔLab\| 8e-5 … 1.1e-4, mean ΔE76 ≈ 1.7e-5 |
| `core/isp_hw` (float32 twin) | C oracle | max \|ΔLab\| 9.5e-5 … 1.4e-4 |
| `core/isp_torch` | `core/isp_numpy` | 2.7e-13 |
| WebGL2 shader | `core/isp_numpy` + C oracle | max 1/255, ≥ 99.93 % pixels identical, 0 console errors |
| fitter | the camera's own fit (`jf_host_untied`) | better on all 6 benchmark looks (identity 0.0224 vs 0.0285 ΔE00) |
| sensor calibration | a known 3×3 | recovered to 3.3e-15 |

## Output encoding (M6.5)

The **page delivers only Rec.709 / Gamma 2.4** (the camera contract): the fit
output is fixed, there is no 2.2 delivery option, and "导出交付包" always
produces `fpSup/LUT/*.cube` + a CAM1 `fpSup/LUTDATA/*.JFT`. A 2.2-authored cube
is still supported — select `srgb-g22` as the *source* output and the Studio
bakes it to 2.4 within the 8e-4 budget. Camera Linear is labelled
**Rec.709 + Linear** (the camera menu's own pair), not relabelled to 2.4.
The API/CLI keep `srgb-g22` as an explicit option for archival/legacy work.
A 2.2 delivery is a **Studio package** (`studio/<name>.cube` + scored
`studio/<name>.JFT`), not a camera auto-rebuild package: the camera's author
contract only accepts Rec.709 / Gamma 2.4 output. Use `--package camera` only
with an equivalent 2.4 definition; otherwise the CLI/API refuse with a 409 and
point at the Studio package.
The camera's `FPSUP_INPUT_RANGE` is part of the effective input transform: with
`fp` the camera reads a plain 0..1 3D cube over the gamma's fp latitude
(0.5 grey → 0.15025061 for Gamma 2.4) or, for Linear, through a 4096-point
shaper. The Studio applies exactly that reading in the fit, the preview, the
delivery score, the batch export, the CLI and the UI (`--input-range`,
`saved look source_config.fit_input_range`). The shipped `.cube` stays the raw
file; only the evaluation copy is remapped. A delivery that remaps while the
reference fit used another range is never called a camera score: it is packaged
as `studio/` with the honest effective header (or refused with 409 for an
explicit `camera` request).

The package decision is not a label check: the exact bytes are parsed by the
upstream `fpSup/fpSup/lut/cube.py` and `library.author_settings`, so a refined
grid above 65³, a cube over 16 MiB or a 2.2 declaration is refused (409 for an
explicit camera request, an honest `studio/` package with the reason recorded
for `auto`).
`rec709-gamma24` and standard piecewise `srgb` remain explicit options and the
legacy 2.4 path keeps its C-parity tests. The source LUT output and the ISP
output are separate fields (`--source-output`, `--isp-output`; UI selectors); a
709/2.4 source is converted to 2.2 exactly once. The Viewer target is pure 2.2
on an `srgb` or `display-p3` canvas label; the Viewer never enters a fit or an
export. See `artifacts/ACCEPTANCE_ISP_V2_REPORT.md` for the 6.5.3 probe table.

## Scoring and sampling (M7–M9)

Every export is scored by one service against the camera's **native 72-point Q20
ColorChecker** (`core/checker.py`, SHA-256 pinned), not against itself:

* *protocol* — ΔE76 mean / P95 (`d[67] + 0.45 (d[68] - d[67])`) / max and the
  camera's `match` (`conv_pct`), written to the `.JFT` header;
* *validation* — ΔE00 mean / P95 / P99 / max plus EV and over-white groups;
* *JFC1* — the optional 24-patch 0 EV preview, never the source of the header
  numbers.

An export with no associated reference LUT is refused (HTTP 409,
`target_status=no_reference_lut`); the explicitly labelled unscored preset
(`require_score=false`, UI button `无评分导出（仅硬件参数）`) carries zero header
statistics and **the camera will display 100 % — that is not evidence**.

Sampling profiles (deterministic seeds):

```sh
# legacy = the old chart+dense baseline; balanced = multi-distribution;
# adaptive = balanced + selected images (needs --sample-image)
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile balanced --seed 302
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile adaptive \
  --sample-image library/samples/FPL00349.DNG
```

The accuracy bench fits legacy/balanced/adaptive on identical targets, gates the
new profiles on a selection set and evaluates on locked random + held-out real
pixels, writing `results.json`, `groups.csv` and `summary.md`:

```sh
.venv/bin/python tools/bench_accuracy.py --profiles legacy balanced adaptive \
  --sample library/samples/FPL00349.DNG --seed 302 --output artifacts/accuracy
```

Measured on one image, balanced improved the normal-range looks but regressed an
extreme hue-twist LUT, so the gate keeps `legacy` as the default. See
[the implementation report](artifacts/HANDOFF_ISP_ACCURACY_REPORT.md).

## Layout

| Path | What |
|---|---|
| `core/oracle.py` | C Golden Oracle: compiles `jfit_host.c`, binds every `jf_host_*` |
| `core/isp_params.py` | 148-parameter model, table order, `ygam_words`, CEQ safety, CKNEE, `quantise`, payload |
| `core/hwmath.py`, `core/isp_hw.py` | the camera's own polynomials in float64 / float32 |
| `core/isp_numpy.py`, `core/isp_torch.py` | the reference chain and its differentiable twin |
| `core/jft_codec.py` | JFT1 + JFC1 codec, FNV-1a, fp L acceptance diagnostics |
| `core/colorspace.py`, `core/deltae.py` | gamuts/curves pinned to upstream `color.py`, ACEScct, CIEDE2000 (numpy + torch) |
| `core/cube_io.py` | `.cube` parser, tetrahedral interpolation, import diagnostics |
| `core/native_controls.py` | fp L stock Contrast (−5..+5) and native TONE |
| `fitter/` | sampler, three-stage optimizer, HTML diagnostics, benchmarks, CLI, `calibrate_fpl` |
| `server/` | FastAPI backend (samples, cubes, fit, export, native controls, calibration) |
| `web/` | the studio: WebGL2 shader + six hardware panels + scopes |
| `fitter/evaluation.py`, `core/checker.py` | one 72-point export evaluation, native Q20 chart |
| `fitter/objective.py`, `fitter/acceptance.py` | M9 weighted objective and candidate gate |
| `tools/` | `bench_m1.py`, `bench_m2.py`, `bench_accuracy.py`, `extract_stock_modes.py` |
| `tests/` | 274 non-browser tests across M0–M10 + the browser suite |

## The one design decision worth knowing

The camera does not call libm: `jf_log2`/`jf_exp2`/`jf_atan01`/`jf_cbrt` are its
own polynomials, good to ~1e-4 relative. A simulator using exact `pow`/`atan2`
therefore *cannot* agree with the camera better than ~5e-3 in Lab. Every engine
here evaluates the camera's polynomials instead, which reproduces the systematic
error rather than fighting it — and that is why the browser can land inside one
code value of the C implementation.

The fitter keeps the camera's *sum-of-squares* cost structure for the same
reason: using means quietly multiplies every regulariser by the sample count.

## Camera work

Nothing has been validated on a camera. See
[`CAMERA_ACCEPTANCE.md`](CAMERA_ACCEPTANCE.md) for the card-deployment and
shooting checklist, the failure-mode table, and the fields to record.
