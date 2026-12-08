# SIGMA fp L — card deployment and camera acceptance checklist

This is the part no automated test can do: putting the `.JFT` on a real SD card
and looking at a real camera. Everything below is deliberately manual, and every
step says what to record so the result is evidence rather than an impression.

Read [SUP_BUILD_RULES.md](../fpSup/SUP_BUILD_RULES.md) before touching the card
loader; this document only covers LUT delivery, not the firmware chain.

---

## 0. What you need

| Item | Notes |
|---|---|
| SIGMA fp L, firmware **3.02** | the LUT path and the `import_jft.py` acceptance rules are pinned to this version |
| One SD card you can wipe | back it up first; the card must be FAT/exFAT as the camera writes it |
| The Studio export | `sigma-isp fit look.cube -o out/ --report --export-sd SD/` |
| A laptop with the SD reader | to copy `fpSup/` to the card root |
| A 24-patch chart (X-Rite ColorChecker or equivalent) | for the M5 sensor calibration |
| A tripod and a fixed light source | the chart pair must be shot identically |

> **Card layout the Studio writes (CAM1 direct camera mode)**
>
> ```
> SD/
> └── fpSup/
>     ├── LUT/<name>.cube                  # carries # FPSUP_* author tags for camera auto-config
>     └── LUTDATA/<size8><fnv8>[_fp].JFT   # pre-converted CAM1 cache; directly loaded on fp L
> ```
>
> **How CAM1 direct recognition works (`fpSup` `import.c` / `lvb.c`):**
> * When the camera scans `fpSup/LUT/<name>.cube`, it builds a 32-byte `CAM1` identity:
>   `sha[0:4] = "CAM1"`, `sha[4:8] = uint32_le(len(cube_bytes))`,
>   `sha[20:24] = uint32_le(fnv1a("<name>.cube"))`, other bytes zero (dates are ignored by `.JFT` lookup).
> * The `.cube` carries `# FPSUP_INPUT_COLOR_SPACE`, `# FPSUP_INPUT_GAMMA`, `# FPSUP_COLOR_MATRIX`,
>   and `# FPSUP_INPUT_RANGE` in its first 4 KiB (synthesised as a 2×2×2 identity placeholder when
>   exporting without an uploaded `.cube`), so the camera auto-configures the row without manual
>   prompts and matches the `.JFT` header `(sha[0:8], color, gamma, amount=100, matrix)` 100%.
> * The `.JFT` filename in `fpSup/LUTDATA/` is `<sha[4:8] hex><sha[20:24] hex>.JFT`
>   (or `..._fp.JFT` when `FPSUP_INPUT_RANGE` resolves to `fp` on a plain 0..1 3D `.cube`).
>   Never edit or re-save the `.cube` after export without re-exporting its `.JFT`, as any byte-length
>   or filename change invalidates the `CAM1` key.
> * Legacy SHA-256 naming remains available via CLI `--hash-name` if needed.

---

## 1. Copy to the card

1. Back up the card (the camera's own folders included).
2. Unzip/copy so that `fpSup/` lands **at the card root** (`SD/fpSup/...`), keeping both
   `fpSup/LUT/<name>.cube` and `fpSup/LUTDATA/<size8><fnv8>[_fp].JFT` intact.
3. Eject safely, put the card in the camera, power on with the card inserted.
4. On the camera: `SYSTEM → fpSup → LUT Manager`.
   * The camera scans `fpSup/LUT/<name>.cube`, resolves `# FPSUP_*`, and immediately matches the
     `CAM1` `.JFT` in `fpSup/LUTDATA/` as a ready look (no conversion progress bar, no in-camera re-fit).
   * If the manager shows *Not converted* or offers to convert, check that:
     - the `.cube` file in `fpSup/LUT/` was not modified or renamed after export (its exact byte size
       and filename determine the `CAM1` ID),
     - the `.JFT` sits in `fpSup/LUTDATA/` with the matching 16 lowercase hex chars (plus `_fp` if `fp` range), and
     - the `# FPSUP_*` comments at the top of `<name>.cube` match the `.JFT` header enums.
5. Enable the LUT in `LUT Manager` and select it with `COLOR`, then adjust `TONE` / the COLOR detail page
   (contrast, sharpness, saturation) as usual — the new LUT keeps those per look.

Record: camera serial, firmware, card name, `.JFT` SHA-256, and the manager
screenshot.

---

## 2. Visual acceptance (no instruments)

Shoot the same scene twice on a tripod, once with the LUT off and once on:

| Shot | Setting | What to look at |
|---|---|---|
| A | LUT off, RAW+JPEG | the reference |
| B | LUT on, RAW+JPEG | skin, sky, foliage, a saturated red object |
| C | LUT on, EV −1 / 0 / +1 | shadows do not lift (legal-range bug) and highlights do not crush |

What a *failure* looks like, and what it usually means:

* **Greens turn magenta in a smooth gradient** — the CEQ destination hue order
  folded. The Studio's `fp_l_issues` refuses such tables, so this should only
  happen with a hand-edited file.
* **Black is lifted, white is grey** — the cube was exported in video/legal range.
  The Studio's import diagnostics flag this (`LEGAL_RANGE_BLACK/WHITE`); re-export
  the cube as full/data range.
* **Everything is desaturated** — the cube was authored in P3/ACES/DWG. Re-fit it
  with `--input-space` of the authoring space, or export a 709 version.
* **The LUT looks stronger/weaker than on the computer** — check the `AMOUNT`
  setting in `LUT Manager` (the Studio writes 100 %) and the camera's own
  contrast/tone.

---

## 3. Instrumented acceptance (the number that matters)

1. Put the 24-patch chart under a stable light, fill the frame with it.
2. Shoot `RAW+JPEG` at 0 EV, and −1/+1 EV for the tone check.
3. On the computer:
   ```sh
   # how far is the camera from the LUT's target?
   sigma-isp verify out/look.JFT --against look.cube
   ```
   The Studio's own fit reports the same number for the same sample set, so a
   large disagreement means the camera is doing something the model does not
   (report it — that is exactly what the golden oracle is for).
4. Sensor baseline (M5):
   ```sh
   .venv/bin/python -c "from fitter import calibrate_fpl as C; \
     print(C.calibrate_files('chart.DNG', 'chart.JPG', out='fpl-l-calib.json')['stats'])"
   ```
   The camera's own JPEG is the target; the preset is the 3×3 input matrix that
   makes the sensor match it. Load it into the Studio (`传感器标定预设`), then
   re-run the fit: the LUT should now sit on a sensor that already matches the
   camera's own look.

| Metric | Where it comes from | Acceptance |
|---|---|---|
| ΔE00 mean / p95 on the chart | `sigma-isp verify` | ≤ the value the fit reported (+0.2 tolerance for the camera's own rounding) |
| legal-range lift | shot C, waveform | black stays ≤ 3 % of the code range |
| CEQ fold | gradient shot | no magenta band in greens |
| sensor matrix ΔE00 after | `calibrate_fpl` | lower than before; record both |

---

## 4. What is *not* validated by this checklist

* The firmware loader chain (`fplsup/`) — separate project, separate rules.
* Whether the camera applies the LUT identically in video mode.
* Long-run stability (card corruption, cache invalidation after a firmware
  update): the `.JFT` is keyed by the cube's hash, not by the firmware version,
  so a firmware update should re-convert. Not tested here.

Fill in and keep with the card:

```
date:              camera serial:        firmware:
cube:              cube sha256:
jft:               jft sha256:           bytes:
fit report:        ΔE00 mean / p95 / match:
verify --against:  ΔE00 mean / p95 / max:
sensor preset:     before ΔE00 / after ΔE00:
shots:             A [ ]  B [ ]  C [ ]
notes:
```
