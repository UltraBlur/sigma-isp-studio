# ACCEPTANCE_ISP_V2_ROUND2 — remediation report

2026-12-13 · response to `ACCEPTANCE_ISP_V2_ROUND2.md` (R1–R5 + E), on top of
the M6.5/Gamma-2.2 work. P0 first, then P1; every item has a failing test first.

## P0 R1 — Studio can read its own 2.2 files; camera package is separated

* `core/cube_io.diagnose`: `FPSUP_OUTPUT_COLOR_SPACE` / `FPSUP_OUTPUT_GAMMA`
  declarations that the Studio can decode (`gamma22`, piecewise `srgb`, …) are
  now an **info** diagnostic (`STUDIO_OUTPUT`), not the old `OUTPUT_SPACE`
  error. Unknown declarations (`gamma99`) remain errors.
* `Cube.to_text` emits a Studio-readable cube with its output declaration, and
  the parser round-trips it; `POST /api/cube` accepts a studio-exported cube.
* **Package split** (`fitter/exporting.py`): a camera auto-rebuild package is
  only produced when the fit output is `rec709-gamma24` **and** the shipped
  cube's input definition equals the fit target (`binding_equivalent`). Every
  other delivery is a **Studio package**:
  ```
  studio/<name>.cube     # output encoding baked, Studio tags
  studio/<name>.JFT      # scored against the shipped cube
  manifest.json          # package=studio, camera_auto_rebuild=false
  README.txt             # explicitly not a camera auto-rebuild package
  ```
  `package="camera"` with a 2.2/non-equivalent definition returns **409** with
  `alternative: package=studio`. Default `package="auto"` chooses the honest
  layout. CLI: `--package {auto,camera,studio}`. Batch Looks follow the same
  decision per look.
* The upstream consumer is tested independently: `fpSup/.../library.py
  author_settings` accepts a Rec.709/Gamma 2.4 cube and **rejects** the 2.2
  declaration with its own message. This is reported as a contract limit, not
  hidden behind the JFT importer. Studio reading, SD ZIP, batch Look, CLI and
  the upstream parser each have their own test.

## P0 R2 — the bake preserves input domain, shaper and 1D tables

`cube_io.bake_output_encoding` now resamples the **whole source pipeline**
(1D shaper + 3D table) onto a new 3D grid over the LUT's overall input range:

* `LUT_1D_INPUT_RANGE` / `LUT_3D_INPUT_RANGE` / `DOMAIN_MIN/MAX` survive
  (`to_text` serialises 1D + 3D + ranges; DOMAIN and INPUT_RANGE are never
  mixed, matching the upstream parser rule).
* pure 1D cubes are converted (resampled to 3D), never returned unchanged.
* combined shaper+3D is resampled, not "fold the shaper in and drop it".
* a declared error budget (`error_budget=8e-4`) is measured against the
  converted source on 257 grey levels + 1024 random probes; the grid is refined
  (up to 129) or the export raises. The original 17³ identity needed 34³
  (`resample_error` stored in metadata).
* regression values: `LUT_3D_INPUT_RANGE 0 2` + identity, input 0.5 →
  **0.220398**; pure 1D identity, input 0.5 → **0.469465**; asymmetric
  `DOMAIN_MIN -0.1 0 0 / MAX 1.4 1.4 1.4` preserved; steep shadow curve and
  over-white covered.

## P0 R3 — the header describes the bytes that are shipped

`fitter/exporting.score_delivery` re-parses the **final cube bytes**, derives
the delivered input space/matrix from its FPSUP tags, and evaluates the payload
twice: against the requested target and against the shipped target. The JFT
header/JFC1 come from the delivered score; both scores, `binding_equivalent`
and the max target-code delta go into the receipt/manifest.

Acceptance reproduction (untagged 17³ identity, `identity_hardware` payload):

| quantity | value |
|---|---|
| old (requested camera-linear/standard) | 8.48 / 24.24 / 31.60 |
| delivered (package tags rec709/gamma24/off) | **30.58 / 36.60 / 41.38** |
| independent JFC1 target | matches `render_target(shipped cube)` code rounded to 8-bit |
| package | `studio`, `binding_equivalent=false`, no false camera binding |

The CLI, server, SD ZIP and batch all use the same helper. Tests re-parse the
ZIP and recompute the target independently rather than calling the same
evaluation function as the only reference.

## P1 R4 — declared source encoding drives the defaults

* `/api/fit` and `cli fit` now use `source_output = explicit or
  cube.declared_output or srgb-g22`. A cube tagged `rec709/gamma24` therefore
  fits, previews, exports and reloads with `source_output=rec709-gamma24`
  unless the caller explicitly overrides it.
* `GET /api/cube` returns the declared output/declaration flag; preview and
  export already read it. Piecewise `srgb` and pure `srgb-g22` stay distinct.
* Tests: API default, explicit override, CLI receipt, preview header.

## P1 R5 — switching encoding refreshes the reference and clears scores

* `syncOutputConfigUI` now invalidates the in-flight fit sequence, cancels an
  old direct-cube request, clears `fitResult` / `fitMeta` / `exportMeta` with an
  explicit “编码已变更” message, refreshes thumbnails and redraws. When a direct
  `.cube` is the compare reference it schedules a regeneration with the new
  output fields (`isp_output`/`source_output` visible in the request body).
* Input-space / gamma / matrix changes route through the same function.
* The studio validation block is labelled **原生色卡 ΔE00** everywhere
  (JSON label `native-chart`, `independent_validation=false`); selection/test
  metrics remain separate and are not presented as machine results.
* Playwright test: switches the output while A is a direct `.cube`, asserts the
  preview request carries the new encoding, the fingerprint changed, the stale
  cards are cleared and A is still the direct reference. The 0.5 → 0.469465
  conversion is asserted independently by the preview API test.

## E — regression and browser expectations

* `tests/test_m6_looks_and_compare.py` viewer checks are split into a default
  2.2 pass and an explicit legacy 2.4 pass; the expected sRGB/P3 values are
  computed from an independent formula (not from the shader), offscreen raw
  codes stay unchanged, and eyedropper/thumbnails are covered in both.
* `tests/test_m4_webgl_e2e.py`: the SD test is self-contained (own cube/fit),
  the amount=0 test covers 2.2 and 2.4, and the new output-switch test covers
  R5.
* Non-browser suite: **274 passed, 2 skipped, 5 deselected**. Full run still
  stops at Chromium startup (`MachPortRendezvousServer bootstrap_check_in`
  Permission denied in this sandbox, no WebGL2); browser/real camera/physical
  EOTF remain unverified. `git diff --check` clean.

## Compatibility notes for the user

* A 2.2 delivery can no longer be a camera auto-rebuild package. Use the
  Studio package (`studio/`) for inspection/archival, or fit with
  `rec709-gamma24` output and a camera-expressible input transform when a
  camera-rebuildable package is required.
* The camera's `library.py` contract is reported, not bypassed; do not copy a
  `studio/` cube into `fpSup/` expecting automatic conversion.
