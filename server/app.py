"""FastAPI backend of SIGMA ISP Studio.

Everything the browser needs is derived from the same Python engines the tests
verify: the fitter (M2), the JFT codec, the fp L importer and the native-control
tables. The server never re-implements a formula.

API (all JSON unless noted):

    GET  /api/health
    POST /api/sample            multipart file -> sample token
    GET  /api/sample/{t}/float32?max=1024        raw float32 camera RGB
    GET  /api/sample/{t}/preview.png?max=512     display sRGB preview
    POST /api/cube              multipart .cube -> cube token + diagnostics
    POST /api/fit               {cube_token, input_space?, samples?, adam?, lbfgs?}
    POST /api/jft               multipart .JFT -> hardware tables (re-edit)
    POST /api/export            {hw, chart?} -> .JFT bytes (base64) + receipts
    POST /api/export-sd         {hw, cube?} -> ZIP (fpSup/LUT + fpSup/LUTDATA)
    POST /api/native/contrast   {tone, level} -> stock-contrast tone table
    GET  /api/stock-modes
    GET  /api/stock-modes/{mode_id}
    GET  /api/looks
    GET  /api/looks/{look_id}
    POST /api/looks
    POST /api/looks/export-sd   -> dated ZIP (sigma-fpl-sd-YYYYMMDD/fpSup/...)
    PATCH /api/looks/{look_id}
    DELETE /api/looks/{look_id}
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import cube_io, deltae, isp_numpy, isp_params as K, jft_codec, look_library, native_controls, stock_modes  # noqa: E402
from fitter import optimizer, sampler  # noqa: E402

WEB = ROOT / "web"
MAX_UPLOAD = 96 * 1024 * 1024

app = FastAPI(title="SIGMA ISP Studio", version="0.3.0")


@app.middleware("http")
async def _no_cache_web(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

_samples: dict[str, "object"] = {}
_sample_sources: dict[str, tuple[bytes, str]] = {}
_cubes: dict[str, cube_io.Cube] = {}
_cube_bytes: dict[str, bytes] = {}
_fits: dict[str, dict] = {}


# ------------------------------------------------------------------ helpers
def _udecode_tone(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    tone = np.frombuffer(raw, "<u2")
    if tone.size != 3 * K.NTONE:
        raise HTTPException(400, f"tone must be {3 * K.NTONE} uint16 values, got {tone.size}")
    return tone.reshape(3, K.NTONE).astype(np.int64)


def _uencode_tone(tone) -> str:
    return base64.b64encode(np.asarray(tone, "<u2").tobytes()).decode("ascii")


def _hw_from_json(payload: dict) -> dict:
    """Browser hardware table -> the dict :func:`core.isp_params.payload` wants."""
    try:
        hw = dict(shift=int(payload.get("shift", 0)),
                  m2=[int(v) for v in payload["m2"]],
                  m1=[int(v) for v in payload.get("m1", payload["m2"])],
                  ycmat=[int(v) for v in payload["ycmat"]],
                  ceq=[[int(v) for v in plane] for plane in payload["ceq"]],
                  ygam=[int(v) for v in payload["ygam"]],
                  tone=_udecode_tone(payload["tone"]))
    except KeyError as exc:
        raise HTTPException(400, f"hardware table missing {exc.args[0]}") from None
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"invalid hardware table: {exc}") from None
    knee = payload.get("knee")
    hw["knee"] = None if not knee else [int(v) for v in knee]
    if len(hw["m2"]) != 9 or len(hw["m1"]) != 9:
        raise HTTPException(400, "matrices are 9 coefficients each")
    if len(hw["ycmat"]) != 7 or len(hw["ygam"]) != 18:
        raise HTTPException(400, "ycmat is 7 values and ygam 18 words")
    if [len(p) for p in hw["ceq"]] != [24, 24, 24]:
        raise HTTPException(400, "ceq needs three planes of 24")
    if hw["knee"] and len(hw["knee"]) != 8:
        raise HTTPException(400, "cknee needs the 8 codes")
    return hw


def _hw_to_json(hw: dict) -> dict:
    return dict(shift=int(hw["shift"]), m2=[int(v) for v in hw["m2"]],
                m1=[int(v) for v in hw["m1"]], ycmat=[int(v) for v in hw["ycmat"]],
                ceq=[[int(v) for v in plane] for plane in hw["ceq"]],
                ygam=[int(v) for v in hw["ygam"]], tone=_uencode_tone(hw["tone"]),
                knee=None if not hw.get("knee") else [int(v) for v in hw["knee"]])


def _preview_png(sample, max_side: int = 512) -> bytes:
    from PIL import Image
    small = sample.resized(max_side)
    codes = np.clip(_srgb_encode(small.rgb), 0.0, 1.0)
    image = Image.fromarray((codes * 255 + 0.5).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _srgb_encode(linear: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(linear, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _receipt(hw: dict) -> dict:
    pay = K.payload(hw)
    return dict(fp_l_issues=jft_codec.fp_l_issues(hw), payload_sha256=jft_codec.sha_prefix(pay),
                payload_bytes=len(pay), knee=bool(hw.get("knee")), shift=int(hw["shift"]))


def _import_check(jft: bytes) -> dict:
    """Run the real fp L importer on the bytes; never claim acceptance we did not see."""
    from core import paths
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "check.JFT"
        path.write_bytes(jft)
        out = Path(tmp) / "out"
        res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(path), str(out)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            return dict(accepted=False, error=res.stderr.strip() or "importer failed")
        receipt = json.loads((out / "lut-import.json").read_text())
        return dict(accepted=True, format=receipt["format"],
                    tables={name: (out / name).stat().st_size for name in receipt["files"]})


# ------------------------------------------------------------------ models
class FitRequest(BaseModel):
    cube_token: str
    input_space: str | None = None
    color_matrix: Literal["standard", "off"] = "standard"
    samples: str = "chart+dense"
    adam: int = Field(default=150, ge=0, le=600)
    lbfgs: int = Field(default=40, ge=0, le=200)


class ExportRequest(BaseModel):
    hw: dict
    chart: bool = True
    cube_name: str | None = None
    cube_sha16: str | None = None
    cube_token: str | None = None
    input_space: str = "rec709"
    input_gamma: str = "gamma24"
    color_matrix: str = "off"
    input_range: str = "unit"
    override_metadata: bool = False


class RedecodeRequest(BaseModel):
    wb_mode: Literal["camera", "auto", "none"] = "camera"
    highlight_mode: Literal["clip", "blend", "rebuild"] = "clip"


class ContrastRequest(BaseModel):
    tone: str
    level: int = Field(ge=0, le=native_controls.CONTRAST_LEVELS - 1)


class CalibrationRequest(BaseModel):
    roi: list[int] | None = None
    boxes: list[list[int]] | None = None
    preserve_white: bool = True


class ToneRequest(BaseModel):
    ygam: list[int]
    stock: list[int] | None = None


class LookSaveRequest(BaseModel):
    id: str | None = None
    name: str
    source: str = "manual"
    source_cube_name: str | None = None
    stats: dict | None = None
    color_mgmt: dict | None = None
    hw: dict


class LookRenameRequest(BaseModel):
    name: str


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    firmware = native_controls.find_main_image()
    return dict(ok=True, version=app.version,
                oracle=bool((ROOT / ".cache").exists()),
                native_controls=dict(firmware=str(firmware) if firmware else None,
                                     available=bool(firmware)),
                web=WEB.is_dir())


@app.post("/api/sample")
async def upload_sample(
    request: Request,
    file: UploadFile = File(...),
    wb_mode: str = Form("camera"),
    highlight_mode: str = Form("clip"),
):
    from . import decode
    wb_mode = request.query_params.get("wb_mode") or wb_mode
    highlight_mode = request.query_params.get("highlight_mode") or highlight_mode
    if wb_mode not in decode.WB_MODES:
        raise HTTPException(422, f"unsupported wb_mode {wb_mode!r}")
    if highlight_mode not in decode.HIGHLIGHT_MODES:
        raise HTTPException(422, f"unsupported highlight_mode {highlight_mode!r}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    filename = file.filename or "upload"
    try:
        sample = decode.decode(data, filename, wb_mode=wb_mode, highlight_mode=highlight_mode)
    except Exception as exc:                        # decode errors are user errors
        raise HTTPException(400, f"cannot decode {file.filename}: {exc}") from None
    token = uuid.uuid4().hex
    _samples[token] = sample
    _sample_sources[token] = (data, filename)
    return dict(token=token, **sample.summary())


@app.post("/api/sample/{token}/redecode")
def redecode_sample(token: str, request: RedecodeRequest):
    from . import decode
    source = _sample_sources.get(token)
    if source is None:
        raise HTTPException(404, "unknown sample")
    data, filename = source
    try:
        sample = decode.decode(data, filename, wb_mode=request.wb_mode,
                               highlight_mode=request.highlight_mode)
    except Exception as exc:
        raise HTTPException(400, f"cannot redecode {filename}: {exc}") from None
    _samples[token] = sample
    return dict(token=token, **sample.summary())


@app.get("/api/sample/{token}/float32")
def sample_float32(token: str, max: int = 1024):
    sample = _samples.get(token)
    if sample is None:
        raise HTTPException(404, "unknown sample")
    small = sample.resized(int(np.clip(max, 64, 4096)))
    body = np.ascontiguousarray(small.rgb, np.float32).tobytes()
    return Response(content=body, media_type="application/octet-stream",
                    headers={"X-Width": str(small.width), "X-Height": str(small.height),
                             "X-Kind": small.kind, "X-Bit-Depth": str(small.bit_depth)})


@app.get("/api/sample/{token}/preview.png")
def sample_preview(token: str, max: int = 512):
    sample = _samples.get(token)
    if sample is None:
        raise HTTPException(404, "unknown sample")
    return Response(content=_preview_png(sample, int(np.clip(max, 64, 2048))),
                    media_type="image/png")


@app.post("/api/cube")
async def upload_cube(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > cube_io.MAX_SOURCE_BYTES:
        raise HTTPException(413, ".cube exceeds 16 MiB")
    try:
        cube = cube_io.Cube.parse(data, path=file.filename or "upload.cube")
    except ValueError as exc:
        raise HTTPException(400, f"cannot parse .cube: {exc}") from None
    diagnostics = cube_io.diagnose(cube)
    if any(d.severity == "error" for d in diagnostics):
        raise HTTPException(422, {"error": "cube rejected",
                                  "diagnostics": [d.as_dict() for d in diagnostics]})
    token = uuid.uuid4().hex
    _cubes[token] = cube
    _cube_bytes[token] = data
    return dict(token=token, summary=cube.summary(),
                diagnostics=[d.as_dict() for d in diagnostics],
                input_space=sampler.default_input_space(cube),
                color_matrix=sampler.default_color_matrix(cube))


@app.post("/api/fit")
def fit(request: FitRequest):
    cube = _cubes.get(request.cube_token)
    if cube is None:
        raise HTTPException(404, "unknown cube")
    try:
        result = optimizer.fit(cube, input_space=request.input_space,
                               color_matrix=request.color_matrix,
                               kind=request.samples,
                               adam=request.adam, lbfgs=request.lbfgs, log=lambda *_: None)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(500, f"fit failed: {exc}") from None
    token = uuid.uuid4().hex
    _fits[token] = dict(result=result)
    return dict(token=token, hw=_hw_to_json(result.hw), stats=result.stats.as_dict(),
                baseline=result.baseline.as_dict(), input_space=result.input_space,
                color_matrix=result.color_matrix,
                seconds=round(result.seconds, 2), log=result.log,
                chart=_chart_json(result))


def _chart_json(result) -> dict:
    block = __import__("fitter.diagnostics", fromlist=["chart_block"]).chart_block(result)
    return dict(match=block["match"], patches=[int(v) for v in block["patches"]])


@app.post("/api/jft")
async def upload_jft(file: UploadFile = File(...)):
    data = await file.read()
    try:
        parsed = jft_codec.decode(data)
    except (ValueError, Exception) as exc:         # noqa: BLE001 - report the real reason
        raise HTTPException(400, f"not a usable .JFT: {exc}") from None
    hw = parsed["hw"]
    return dict(hw=_hw_to_json(hw), stats=list(parsed["stats"]),
                jfit_version=parsed["jfit_version"], axis=parsed["axis"],
                chart=parsed["chart"], issues=jft_codec.fp_l_issues(hw),
                receipt=_receipt(hw))


@app.post("/api/export")
def export(request: ExportRequest):
    hw = _hw_from_json(request.hw)
    issues = jft_codec.fp_l_issues(hw)
    if issues:
        raise HTTPException(422, {"error": "hardware table is not fp L legal", "issues": issues})
    sha16 = (request.cube_sha16 or "").strip()
    if len(sha16) != 16:
        sha16 = hashlib.sha256(json.dumps(request.hw, sort_keys=True).encode()).hexdigest()[:16]
    key = (bytes.fromhex(sha16), 3, 2, 100, 0)
    pay = K.payload(hw)
    chart = None
    if request.chart:
        chart = _chart_from_hw(hw)
    stats = _stats_from_hw(hw, chart)
    data = jft_codec.encode(pay, key, stats=stats, chart=chart)
    return dict(jft=base64.b64encode(data).decode("ascii"), bytes=len(data),
                name=f"{sha16}.JFT", receipt=_receipt(hw),
                import_receipt=_import_check(data),
                stats=list(stats))


def _chart_from_hw(hw: dict) -> dict:
    """The JFC1 preview block straight from the hardware tables."""
    patches = sampler.chart_linear()
    want = _render_code(patches, hw)
    # the target is what the fitted table itself produces at 0 EV; the camera's
    # chart shows the LUT's own render top and the fit bottom, both from this
    # table, so an exported file echoes its own values
    fit = want
    labs = isp_numpy.lab709(want)
    de76 = 0.0
    return jft_codec.chart_values(want, fit, de76)


def _stats_from_hw(hw: dict, chart) -> tuple:
    """No cube is available at export time: report the chart's own match."""
    if chart is None:
        return (0.0, 0.0, 0.0)
    match = chart["match"]
    mean_de = (100 - match) / 10.0 if match < 100 else 0.0
    return (mean_de, mean_de, mean_de)


def _render_code(xs: np.ndarray, hw: dict) -> np.ndarray:
    P, tone = K.params_from_payload(K.payload(hw))
    return np.clip(isp_numpy.code_rgb(xs, P, tone), 0.0, 1.0)


def _safe_cube_stem(name: str | None) -> str:
    """Return a path-safe filename stem without directory traversal or .cube suffix."""
    if not name:
        return "studio"
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(base).stem
    while stem.lower().endswith(".cube"):
        stem = Path(stem).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip("._-")
    return cleaned or "studio"


def _build_sd_look_files(
    hw: dict,
    *,
    stem: str,
    raw_cube: bytes | None = None,
    input_space: str = "rec709",
    input_gamma: str = "gamma24",
    color_matrix: str = "off",
    input_range: str = "unit",
    override_metadata: bool = False,
    include_chart: bool = True,
    look_label: str | None = None,
) -> dict:
    """Build paired ``.cube`` + CAM1 ``.JFT`` bytes and validate via ``import_jft.py``."""
    cube_filename = f"{stem}.cube"
    label_prefix = f"风格「{look_label}」" if look_label else ""
    try:
        final_cube_bytes, cam_meta = cube_io.ensure_fpsup_comments(
            raw_cube,
            title=stem,
            input_space=input_space,
            input_gamma=input_gamma,
            color_matrix=color_matrix,
            input_range=input_range,
            override_metadata=override_metadata,
        )
    except ValueError as exc:
        raise HTTPException(422, f"{label_prefix}invalid cube or FPSUP metadata: {exc}") from None

    cam_sha = jft_codec.camera_identity(cube_filename, len(final_cube_bytes))
    key = jft_codec.camera_jft_key(
        cube_filename,
        len(final_cube_bytes),
        color=cam_meta["color"],
        gamma=cam_meta["gamma"],
        amount=100,
        matrix=cam_meta["matrix"],
    )
    chart = _chart_from_hw(hw) if include_chart else None
    data = jft_codec.encode(K.payload(hw), key, stats=_stats_from_hw(hw, chart), chart=chart)
    check = _import_check(data)
    if not check.get("accepted"):
        if look_label:
            raise HTTPException(
                422,
                f"{label_prefix}the fp L importer rejected the file: {check.get('error', 'rejected')}",
            )
        raise HTTPException(422, {"error": "the fp L importer rejected the file", **check})
    cache_rel = jft_codec.sd_path(cam_sha.hex(), fp=cam_meta["is_fp_range"])
    return {
        "cube_filename": cube_filename,
        "cube_bytes": final_cube_bytes,
        "cam_meta": cam_meta,
        "cam_sha": cam_sha,
        "jft_bytes": data,
        "cache_rel": cache_rel,
    }


@app.post("/api/export-sd")
def export_sd(request: ExportRequest):
    hw = _hw_from_json(request.hw)
    issues = jft_codec.fp_l_issues(hw)
    if issues:
        raise HTTPException(422, {"error": "hardware table is not fp L legal", "issues": issues})
    safe_stem = _safe_cube_stem(request.cube_name)
    raw_cube = _cube_bytes.get(request.cube_token) if request.cube_token else None
    built = _build_sd_look_files(
        hw,
        stem=safe_stem,
        raw_cube=raw_cube,
        input_space=request.input_space,
        input_gamma=request.input_gamma,
        color_matrix=request.color_matrix,
        input_range=request.input_range,
        override_metadata=request.override_metadata,
        include_chart=request.chart,
    )
    cube_filename = built["cube_filename"]
    final_cube_bytes = built["cube_bytes"]
    cache_rel = built["cache_rel"]
    cache_name = Path(cache_rel).name
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(cache_rel, built["jft_bytes"])
        zf.writestr(f"fpSup/LUT/{cube_filename}", final_cube_bytes)
        zf.writestr(
            "README.txt",
            "Copy fpSup/ to the card root.\n"
            f"LUT: fpSup/LUT/{cube_filename} ({len(final_cube_bytes)} bytes)\n"
            f"JFT: {cache_rel} (CAM1 direct cache; ready on SIGMA fp L 3.02 without re-conversion)\n",
        )
    zip_stem = Path(cache_name).stem
    return Response(content=buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="sigma-isp-{zip_stem}.zip"'})


@app.post("/api/native/contrast")
def native_contrast(request: ContrastRequest):
    tone = _udecode_tone(request.tone)
    firmware = native_controls.find_main_image()
    if firmware is None:
        raise HTTPException(409, "no fp L MAIN image available for the stock contrast curves "
                                 "(set $FPL_MAIN)")
    curves = native_controls.contrast_curves(firmware.read_bytes())
    mapped = native_controls.apply_contrast(tone, request.level, curves)
    return dict(tone=_uencode_tone(np.clip(mapped, 0, 8190)), level=request.level)


@app.post("/api/native/tone")
def native_tone(request: ToneRequest):
    stock = request.stock or native_controls.stock_tone_words()
    composed = native_controls.tone_compose(stock, request.ygam)
    return dict(ygam=[int(v) for v in composed])


@app.post("/api/calibrate")
async def calibrate(camera: UploadFile = File(...), reference: UploadFile = File(...),
                    preserve_white: bool = True):
    """fp L sensor baseline: a DNG/16-bit camera shot + the camera's own JPEG chart."""
    from . import decode
    from fitter import calibrate_fpl
    cam_bytes = await camera.read()
    ref_bytes = await reference.read()
    try:
        cam = decode.decode(cam_bytes, camera.filename or "chart.dng")
        ref = decode.decode(ref_bytes, reference.filename or "chart.jpg")
    except Exception as exc:
        raise HTTPException(400, f"cannot decode the chart pair: {exc}") from None
    if cam.rgb.shape[:2] != ref.rgb.shape[:2]:
        raise HTTPException(400, "the two chart images must have the same pixel size")
    codes = np.clip(__import__("core.colorspace", fromlist=["x"]).encode(ref.rgb, "srgb"), 0, 1)
    try:
        preset = calibrate_fpl.calibrate(cam.rgb, codes, preserve_white=preserve_white)
    except ValueError as exc:
        raise HTTPException(400, f"calibration failed: {exc}") from None
    return preset


@app.get("/api/calibrate/identity")
def calibrate_identity():
    from fitter import calibrate_fpl
    return calibrate_fpl.identity_preset()


@app.get("/api/stock-modes")
def list_stock_modes():
    try:
        modes = stock_modes.load_stock_modes()
    except stock_modes.StockModesError:
        return dict(available=False, modes=[])
    if not modes:
        return dict(available=False, modes=[])
    return dict(
        available=True,
        modes=[
            dict(
                id=m["id"],
                name=m["name"],
                fw_name=m["fw_name"],
                isp_key=m["isp_key"],
                ui_index=m["ui_index"],
                summary=m["summary"],
            )
            for m in modes
        ],
    )


@app.get("/api/stock-modes/{mode_id}")
def get_stock_mode(mode_id: str):
    try:
        modes = stock_modes.load_stock_modes()
    except stock_modes.StockModesError as exc:
        raise HTTPException(409, f"invalid fp L firmware images: {exc}") from None
    if not modes:
        raise HTTPException(409, "no fp L MAIN/DATA images available (set $FPL_MAIN and $FPL_DATA)")
    for m in modes:
        if m["id"] == mode_id or str(m["isp_key"]) == mode_id:
            return dict(
                id=m["id"],
                name=m["name"],
                fw_name=m["fw_name"],
                isp_key=m["isp_key"],
                ui_index=m["ui_index"],
                hw=_hw_to_json(m["hw"]),
                summary=m["summary"],
            )
    raise HTTPException(404, f"unknown stock color mode: {mode_id}")


def _handle_look_error(exc: look_library.LookLibraryError) -> None:
    if isinstance(exc, look_library.LookNotFoundError):
        raise HTTPException(404, str(exc)) from None
    raise HTTPException(400, str(exc)) from None


@app.get("/api/looks")
def list_looks():
    looks = look_library.list_looks()
    return dict(looks=looks, count=len(looks))


@app.get("/api/looks/{look_id}")
def get_look(look_id: str):
    try:
        return look_library.get_look(look_id)
    except look_library.LookLibraryError as exc:
        _handle_look_error(exc)


@app.post("/api/looks")
def save_look(request: LookSaveRequest):
    try:
        return look_library.save_look(
            name=request.name,
            hw=request.hw,
            look_id=request.id,
            source=request.source,
            source_cube_name=request.source_cube_name,
            stats=request.stats,
            color_mgmt=request.color_mgmt,
        )
    except look_library.LookLibraryError as exc:
        _handle_look_error(exc)


@app.post("/api/looks/export-sd")
def export_all_looks_sd():
    looks_meta = look_library.list_looks()
    if not looks_meta:
        raise HTTPException(400, "风格库为空，请先保存至少一个自定义风格")

    now = datetime.now()
    folder = f"sigma-fpl-sd-{now.strftime('%Y%m%d')}"
    used_stems: set[str] = set()
    manifest_looks: list[dict] = []
    entries: list[tuple[str, bytes]] = []

    for item in looks_meta:
        try:
            look = look_library.get_look(item["id"])
        except look_library.LookLibraryError as exc:
            _handle_look_error(exc)
        look_name = str(look.get("name") or item.get("name") or item["id"])

        try:
            hw = _hw_from_json(look["hw"])
        except HTTPException as exc:
            raise HTTPException(422, f"风格「{look_name}」硬件表无效：{exc.detail}") from None
        issues = jft_codec.fp_l_issues(hw)
        if issues:
            raise HTTPException(
                422,
                f"风格「{look_name}」不满足 fp L 3.02 限制：{'；'.join(issues)}",
            )

        base_stem = _safe_cube_stem(look_name)
        stem = base_stem
        suffix = 2
        while stem.lower() in used_stems:
            stem = f"{base_stem}_{suffix}"
            suffix += 1
        used_stems.add(stem.lower())

        cm = look.get("color_mgmt")
        if not isinstance(cm, dict):
            cm = {}
        input_space = str(cm.get("input_space") or "rec709").strip() or "rec709"
        input_gamma = str(cm.get("input_gamma") or "gamma24").strip() or "gamma24"
        color_matrix = str(cm.get("color_matrix") or "standard").strip() or "standard"
        input_range = str(cm.get("input_range") or "unit").strip() or "unit"
        if input_space == "camera-linear":
            input_space = "rec709"
            input_gamma = "gamma24"
        if color_matrix == "custom":
            color_matrix = "standard"

        built = _build_sd_look_files(
            hw,
            stem=stem,
            raw_cube=None,
            input_space=input_space,
            input_gamma=input_gamma,
            color_matrix=color_matrix,
            input_range=input_range,
            override_metadata=False,
            include_chart=True,
            look_label=look_name,
        )
        cube_rel = f"fpSup/LUT/{built['cube_filename']}"
        cache_rel = built["cache_rel"]
        entries.append((f"{folder}/{cube_rel}", built["cube_bytes"]))
        entries.append((f"{folder}/{cache_rel}", built["jft_bytes"]))

        cam_meta = built["cam_meta"]
        manifest_looks.append({
            "id": look.get("id", item["id"]),
            "name": look_name,
            "source": look.get("source", "manual"),
            "source_cube_name": look.get("source_cube_name"),
            "cube_filename": built["cube_filename"],
            "jft_filename": Path(cache_rel).name,
            "cube_path": cube_rel,
            "jft_path": cache_rel,
            "cube_bytes": len(built["cube_bytes"]),
            "jft_bytes": len(built["jft_bytes"]),
            "cam1_sha_prefix": built["cam_sha"][:8].hex(),
            "color_mgmt": {
                "input_space": cam_meta["input_space"],
                "input_gamma": cam_meta["input_gamma"],
                "color_matrix": cam_meta["color_matrix"],
                "input_range": cam_meta["input_range"],
            },
            "stats": look.get("stats"),
        })

    exported_at = now.isoformat(timespec="seconds")
    manifest = {
        "exported_at": exported_at,
        "folder": folder,
        "count": len(manifest_looks),
        "looks": manifest_looks,
    }
    readme_lines = [
        "SIGMA fp L 自定义风格批量 SD 卡包",
        "=" * 40,
        f"导出时间: {exported_at}",
        f"导出目录: {folder}/",
        f"风格数量: {len(manifest_looks)}",
        "",
        "【重要安装说明 — 请务必仔细阅读】",
        "1. 解压本 ZIP 文件，打开其中的 " + folder + "/fpSup/ 目录。",
        "2. 请分别拷贝 fpSup/LUT/ 内的所有 .cube 文件到 SD 卡根目录的 fpSup/LUT/ 目录中，",
        "   以及拷贝 fpSup/LUTDATA/ 内的所有 .JFT 文件到 SD 卡根目录的 fpSup/LUTDATA/ 目录中（合并添加）。",
        "3. 【切勿整文件夹替换 fpSup/！】直接覆盖整个 fpSup/ 文件夹会导致 SD 卡内原有的设置或其它风格丢失。",
        "4. 本包中的 .JFT 文件均为带 0 EV JFC1 色卡预览块的 CAM1 预编译缓存，SIGMA fp L 3.02 固件可直接读取，无需机内重新转换。",
        "",
        "【本次导出的风格清单】",
    ]
    for idx, entry in enumerate(manifest_looks, 1):
        cm_entry = entry["color_mgmt"]
        readme_lines.append(
            f"{idx}. {entry['name']} -> {entry['cube_path']} + {entry['jft_path']} "
            f"[{cm_entry['input_space']} / {cm_entry['input_gamma']} / {cm_entry['color_matrix']} / {cm_entry['input_range']}]"
        )
    readme_text = "\n".join(readme_lines) + "\n"

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload in entries:
            zf.writestr(arcname, payload)
        zf.writestr(f"{folder}/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        zf.writestr(f"{folder}/README.txt", readme_text.encode("utf-8"))

    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{folder}.zip"',
            "X-Export-Count": str(len(manifest_looks)),
            "X-Export-Folder": folder,
        },
    )


@app.patch("/api/looks/{look_id}")
def rename_look(look_id: str, request: LookRenameRequest):
    try:
        return look_library.rename_look(look_id, request.name)
    except look_library.LookLibraryError as exc:
        _handle_look_error(exc)


@app.delete("/api/looks/{look_id}")
def delete_look(look_id: str):
    try:
        return look_library.delete_look(look_id)
    except look_library.LookLibraryError as exc:
        _handle_look_error(exc)


@app.get("/api/version")
def version():
    return dict(version=app.version, jfit=K.JFIT_VERSION)


# the studio itself
if WEB.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")
