# SIGMA ISP Studio

[![CI](https://github.com/UltraBlur/sigma-isp-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/UltraBlur/sigma-isp-studio/actions/workflows/ci.yml)

[简体中文](README.zh-CN.md)

Bit-exact **SIGMA fp L (firmware 3.02)** ISP simulation, an offline `.cube` → `.JFT` fitter, and
a real-time grading station in the browser — one engine, three checkable surfaces
(Python, PyTorch, WebGL2) held against the upstream C implementation.

> **Note**: Currently developed and tested only for **SIGMA fp L (3.02)** with [fpLSup](https://github.com/kxms/fplsup). SIGMA fp has not been tested.

Status: **v1.0.0** — all non-browser tests passing.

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

1. Clone this repository alongside its two read-only sibling reference checkouts:

```sh
mkdir FPL_SUP && cd FPL_SUP
git clone https://github.com/ijigen/fpSup
git clone https://github.com/kxms/fplsup
git clone https://github.com/UltraBlur/sigma-isp-studio
cd sigma-isp-studio
```

```text
FPL_SUP/
├── fpSup/     # ijigen/fpSup  (jfit.c, jft.py, color.py …)   read-only
├── fplsup/    # kxms/fplsup   (import_jft.py, native_*.h …)  read-only
└── sigma-isp-studio/
```

If `fpSup/` or `fplsup/` live elsewhere, set `FPSUP_DIR` and `FPLSUP_DIR`:

```sh
export FPSUP_DIR=/path/to/fpSup
export FPLSUP_DIR=/path/to/fplsup
```

2. Install and start (Python 3.12):

```sh
# install
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,raw,e2e]"
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers .venv/bin/python -m playwright install chromium

# verify everything
PLAYWRIGHT_BROWSERS_PATH=/tmp/pw-browsers .venv/bin/python -m pytest -v tests

# start the studio (either form)
.venv/bin/python -m server --port 8792      # then open http://127.0.0.1:8792
.venv/bin/sigma-isp-web --port 8792

# or stay on the command line
.venv/bin/python -m fitter.cli inspect look.cube
.venv/bin/python -m fitter.cli fit look.cube -o out/ --report --export-sd SD/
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

## Precision

| Surface | Against | Result |
|---|---|---|
| `core/isp_numpy` (float64, camera polynomials) | C oracle `jfit_host.c` | max \|ΔLab\| 8e-5 … 1.1e-4, mean ΔE76 ≈ 1.7e-5 |
| `core/isp_hw` (float32 twin) | C oracle | max \|ΔLab\| 9.5e-5 … 1.4e-4 |
| `core/isp_torch` | `core/isp_numpy` | 2.7e-13 |
| WebGL2 shader | `core/isp_numpy` + C oracle | max 1/255, ≥ 99.93 % pixels identical, 0 console errors |
| fitter | the camera's own fit (`jf_host_untied`) | better on all 6 benchmark looks (identity 0.0224 vs 0.0285 ΔE00) |
| sensor calibration | a known 3×3 | recovered to 3.3e-15 |

## Output encoding & Camera SD delivery

SD card exports deliver **Rec.709 / Gamma 2.4** (`fpSup/LUT/*.cube` + CAM1 `fpSup/LUTDATA/*.JFT`), matching the SIGMA fp / fp L camera contract:

- **2.2-authored LUTs**: select `srgb-g22` as the *source* output and Studio bakes it to 2.4 at up to `65³` (camera maximum, safely under `16 MiB`).
- **Camera Linear**: mapped directly to `Rec.709 + Linear` (the camera menu's native pair).
- **`FPSUP_INPUT_RANGE` (`unit` / `fp`)**: applied consistently across fitting, preview, delivery scoring, and export; the shipped `.cube` stays untouched while evaluation uses the camera's effective range reading.
- **Strict camera validation**: every exported `.cube` is validated against upstream `fpSup/fpSup/lut/cube.py` and `library.author_settings`, and every `.JFT` against `fplsup/lut/import_jft.py`. Incompatible settings fail explicitly (HTTP 409/422) rather than emitting unusable packages.
- **Viewer**: targets pure Gamma 2.2 on `srgb` or `display-p3` canvas tags and never alters fit or export values.

## Scoring and sampling

Every export is scored against the camera's **native 72-point Q20 ColorChecker** (`core/checker.py`, SHA-256 pinned):

* *protocol* — ΔE76 mean / P95 / max and camera `match` (`conv_pct`), written to the `.JFT` header;
* *validation* — ΔE00 mean / P95 / P99 / max plus EV and over-white groups;
* *JFC1* — optional 24-patch 0 EV preview block.

Web fits use the `balanced` multi-distribution sampler + `v2` objective (weighted ΔE00² + 5% CVaR tail + neutral/skin terms, seed `302`). CLI also supports `--profile legacy|balanced|adaptive`:

```sh
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile balanced --seed 302
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile adaptive \
  --sample-image library/samples/FPL00349.DNG
```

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
