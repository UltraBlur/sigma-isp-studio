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
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import colorspace, cube_io, deltae, isp_numpy, isp_params as K, jft_codec, look_library, native_controls, stock_modes, upstream  # noqa: E402
from fitter import config as fit_config, evaluation, exporting, optimizer, sampler  # noqa: E402

WEB = ROOT / "web"
MAX_UPLOAD = 96 * 1024 * 1024

app = FastAPI(title="SIGMA ISP Studio", version="0.3.0")


@app.middleware("http")
async def _no_cache_web(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

class BudgetedLRU:
    """A byte-budget LRU cache with pinning and eviction notifications.

    One 6344 x 9536 RGB float32 sample is ~692 MiB, so an unbounded global dict
    is not acceptable: entries are evicted least-recently-used first, pinned
    entries are never evicted, and a caller that asks for an evicted token gets
    a structured 410 instead of a silent KeyError.  Low-resolution previews and
    the sampled data live in their own caches, so evicting a full RAW does not
    throw away what the UI still needs.
    """

    def __init__(self, name: str, budget_bytes: int, size_of):
        self.name = name
        self.budget = int(budget_bytes)
        self.size_of = size_of
        self._items: OrderedDict = OrderedDict()
        self._sizes: dict = {}
        self._pins: dict = {}
        self._evictions: list[dict] = []
        self._lock = threading.RLock()

    def __len__(self):
        return len(self._items)

    def __contains__(self, key):
        return key in self._items

    def __getitem__(self, key):
        with self._lock:
            self._items.move_to_end(key)
            return self._items[key]

    def get(self, key, default=None):
        with self._lock:
            if key not in self._items:
                return default
            self._items.move_to_end(key)
            return self._items[key]

    def __setitem__(self, key, value):
        self.put(key, value)

    def put(self, key, value, *, size: int | None = None) -> None:
        with self._lock:
            self._items[key] = value
            self._sizes[key] = int(size if size is not None else self.size_of(value))
            self._items.move_to_end(key)
            self._evict()

    def _evict(self) -> None:
        total = sum(self._sizes.values())
        for key in list(self._items.keys()):
            if total <= self.budget:
                break
            if self._pins.get(key, 0) > 0:
                continue
            total -= self._sizes.pop(key, 0)
            self._items.pop(key, None)
            self._evictions.append(dict(cache=self.name, key=key, at=time.time(),
                                        reason="byte budget exceeded"))
            del self._evictions[:-50]

    def pin(self, key) -> None:
        with self._lock:
            self._pins[key] = self._pins.get(key, 0) + 1

    def unpin(self, key) -> None:
        with self._lock:
            if self._pins.get(key, 0) > 0:
                self._pins[key] -= 1

    def pop(self, key, default=None):
        with self._lock:
            self._sizes.pop(key, None)
            return self._items.pop(key, default)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._sizes.clear()
            self._pins.clear()

    def status(self) -> dict:
        with self._lock:
            return dict(name=self.name, entries=len(self._items),
                        bytes=sum(self._sizes.values()), budget=self.budget,
                        pinned=sum(1 for v in self._pins.values() if v > 0),
                        last_evictions=self._evictions[-5:])


def _mb(name: str, default: int) -> int:
    return int(float(os.environ.get(name, default)) * 1024 * 1024)


_samples = BudgetedLRU("samples", _mb("SIGMA_SAMPLE_CACHE_MB", 2048),
                       lambda s: int(getattr(getattr(s, "rgb", None), "nbytes", 4096)))
_sample_sources = BudgetedLRU("sample_sources", _mb("SIGMA_SOURCE_CACHE_MB", 512),
                              lambda t: len(t[0]))
_cubes = BudgetedLRU("cubes", _mb("SIGMA_CUBE_CACHE_MB", 128),
                     lambda c: int((c.lut3d.nbytes if c.lut3d is not None else 0)
                                   + (c.lut1d.nbytes if c.lut1d is not None else 0)))
_cube_bytes = BudgetedLRU("cube_bytes", _mb("SIGMA_CUBE_CACHE_MB", 128), lambda b: len(b))
_fits = BudgetedLRU("fits", _mb("SIGMA_FIT_CACHE_MB", 64),
                    lambda f: len(getattr(f.get("result"), "payload", b"")) + 4096)
_builtin_sample_cache = BudgetedLRU(
    "builtin_samples", _mb("SIGMA_SAMPLE_CACHE_MB", 2048),
    lambda s: int(getattr(getattr(s, "rgb", None), "nbytes", 4096)))
_fit_inflight: dict = {}
_fit_lock = threading.Lock()
SAMPLES_DIR = ROOT / "library" / "samples"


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


def _require(kind: str, cache: BudgetedLRU, token: str):
    value = cache.get(token)
    if value is None:
        raise HTTPException(410, {
            "error": f"{kind} is no longer available (evicted from the byte-budget cache)",
            "kind": kind, "token": token,
            "hint": "reload the file; the cache keeps LRU entries and pins only during a fit",
        })
    return value


# ------------------------------------------------------------------ models
class FitRequest(BaseModel):
    cube_token: str
    input_space: str | None = None
    color_matrix: Literal["standard", "off"] = "standard"
    samples: str = "chart+dense"
    profile: str = "legacy"
    seed: int | None = None
    sample_tokens: list[str] = []
    objective_version: str | None = None
    source_output: str | None = None
    isp_output: str | None = None
    #: the camera's FPSUP_INPUT_RANGE reading of the source cube
    input_range: Literal["unit", "fp"] = "unit"
    selection_seed: int | None = None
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
    # the *evaluation* transform (studio space names), which is not the same
    # thing as the camera's FPSUP_* identification labels above
    source_input_space: str | None = None
    source_color_matrix: Literal["standard", "off"] | None = None
    source_output: str | None = None
    isp_output: str | None = None
    #: the range the reference fit used; ``None`` = unknown (a remapping
    #: delivery is then never presented as a camera-valid score)
    fit_input_range: Literal["unit", "fp"] | None = None
    package: Literal["auto", "camera", "studio"] = "auto"
    require_score: bool = True


class RedecodeRequest(BaseModel):
    wb_mode: Literal["camera", "auto", "none"] = "camera"
    highlight_mode: Literal["clip", "blend", "rebuild"] = "clip"
    raw_mode: Literal["auto", "color-managed", "native"] = "auto"
    exposure_mode: Literal["auto", "thumb", "baseline", "none"] = "auto"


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
    source_cube_token: str | None = None
    source_config: dict | None = None
    stats: dict | None = None
    color_mgmt: dict | None = None
    hw: dict


class LookRenameRequest(BaseModel):
    name: str


class CubePreviewRequest(BaseModel):
    cube_token: str
    sample_token: str | None = None
    image_b64: str | None = None
    width: int | None = None
    height: int | None = None
    input_space: str | None = None
    color_matrix: str = "standard"
    source_output: str | None = None
    isp_output: str | None = None
    input_range: Literal["unit", "fp"] = "unit"
    exposure_ev: float = 0.0
    wb_gain: list[float] = [1.0, 1.0, 1.0]
    calib: list[float] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    max_side: int = 1024


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    firmware = native_controls.find_main_image()
    return dict(ok=True, version=app.version,
                oracle=bool((ROOT / ".cache").exists()),
                native_controls=dict(firmware=str(firmware) if firmware else None,
                                     available=bool(firmware)),
                web=WEB.is_dir())


def _builtin_sample_files() -> list[Path]:
    if not SAMPLES_DIR.is_dir():
        return []
    return [
        p for p in sorted(SAMPLES_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in (".dng", ".tif", ".tiff", ".jpg", ".jpeg", ".png")
    ]


@app.get("/api/sample/builtins")
def list_builtin_samples():
    return dict(samples=[
        dict(name=p.name, size=p.stat().st_size, ext=p.suffix.lower().lstrip("."))
        for p in _builtin_sample_files()
    ])


@app.post("/api/sample/builtin/{name}")
def load_builtin_sample(name: str, wb_mode: str = "camera", highlight_mode: str = "clip",
                        raw_mode: str = "auto", exposure_mode: str = "auto"):
    from . import decode
    if wb_mode not in decode.WB_MODES:
        raise HTTPException(422, f"unsupported wb_mode {wb_mode!r}")
    if highlight_mode not in decode.HIGHLIGHT_MODES:
        raise HTTPException(422, f"unsupported highlight_mode {highlight_mode!r}")
    if raw_mode not in decode.RAW_MODES:
        raise HTTPException(422, f"unsupported raw_mode {raw_mode!r}")
    if exposure_mode not in decode.EXPOSURE_MODES:
        raise HTTPException(422, f"unsupported exposure_mode {exposure_mode!r}")
    matches = [p for p in _builtin_sample_files() if p.name == name]
    if not matches:
        raise HTTPException(404, f"unknown builtin sample {name!r}")
    path = matches[0]
    cache_key = (path.name, wb_mode, highlight_mode, raw_mode, exposure_mode)
    sample = _builtin_sample_cache.get(cache_key)
    data = path.read_bytes()
    if sample is None:
        try:
            sample = decode.decode(data, path.name, wb_mode=wb_mode, highlight_mode=highlight_mode,
                                   raw_mode=raw_mode, exposure_mode=exposure_mode)
        except Exception as exc:
            raise HTTPException(400, f"cannot decode {path.name}: {exc}") from None
        _builtin_sample_cache[cache_key] = sample
    token = uuid.uuid4().hex
    _samples[token] = sample
    _sample_sources[token] = (data, path.name)
    return dict(token=token, raw_mode=raw_mode, exposure_mode=exposure_mode,
                **sample.summary())


@app.post("/api/sample")
async def upload_sample(
    request: Request,
    file: UploadFile = File(...),
    wb_mode: str = Form("camera"),
    highlight_mode: str = Form("clip"),
    raw_mode: str = Form("auto"),
    exposure_mode: str = Form("auto"),
):
    from . import decode
    wb_mode = request.query_params.get("wb_mode") or wb_mode
    highlight_mode = request.query_params.get("highlight_mode") or highlight_mode
    raw_mode = request.query_params.get("raw_mode") or raw_mode
    exposure_mode = request.query_params.get("exposure_mode") or exposure_mode
    if wb_mode not in decode.WB_MODES:
        raise HTTPException(422, f"unsupported wb_mode {wb_mode!r}")
    if highlight_mode not in decode.HIGHLIGHT_MODES:
        raise HTTPException(422, f"unsupported highlight_mode {highlight_mode!r}")
    if raw_mode not in decode.RAW_MODES:
        raise HTTPException(422, f"unsupported raw_mode {raw_mode!r}")
    if exposure_mode not in decode.EXPOSURE_MODES:
        raise HTTPException(422, f"unsupported exposure_mode {exposure_mode!r}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    filename = file.filename or "upload"
    try:
        sample = await run_in_threadpool(
            decode.decode, data, filename, wb_mode=wb_mode,
            highlight_mode=highlight_mode, raw_mode=raw_mode,
            exposure_mode=exposure_mode)
    except Exception as exc:                        # decode errors are user errors
        raise HTTPException(400, f"cannot decode {file.filename}: {exc}") from None
    token = uuid.uuid4().hex
    _samples[token] = sample
    _sample_sources[token] = (data, filename)
    return dict(token=token, raw_mode=raw_mode, exposure_mode=exposure_mode,
                **sample.summary())


@app.post("/api/sample/{token}/redecode")
def redecode_sample(token: str, request: RedecodeRequest):
    from . import decode
    source = _require("sample source", _sample_sources, token)
    data, filename = source
    try:
        sample = decode.decode(data, filename, wb_mode=request.wb_mode,
                               highlight_mode=request.highlight_mode,
                               raw_mode=request.raw_mode, exposure_mode=request.exposure_mode)
    except Exception as exc:
        raise HTTPException(400, f"cannot redecode {filename}: {exc}") from None
    _samples[token] = sample
    return dict(token=token, raw_mode=request.raw_mode,
                exposure_mode=request.exposure_mode, **sample.summary())


@app.get("/api/sample/{token}/float32")
def sample_float32(token: str, max: int = 1024):
    sample = _require("sample", _samples, token)
    small = sample.resized(int(np.clip(max, 64, 4096)))
    body = np.ascontiguousarray(small.rgb, np.float32).tobytes()
    return Response(content=body, media_type="application/octet-stream",
                    headers={"X-Width": str(small.width), "X-Height": str(small.height),
                             "X-Kind": small.kind, "X-Bit-Depth": str(small.bit_depth)})


@app.get("/api/sample/{token}/preview.png")
def sample_preview(token: str, max: int = 512):
    sample = _require("sample", _samples, token)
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
    src_out, src_declared, src_reason = sampler.default_source_output(cube)
    return dict(token=token, summary=cube.summary(),
                diagnostics=[d.as_dict() for d in diagnostics],
                input_space=sampler.default_input_space(cube),
                color_matrix=sampler.default_color_matrix(cube),
                source_output=src_out, source_output_declared=src_declared,
                source_output_reason=src_reason)


@app.post("/api/cube/preview")
def preview_cube_direct(request: CubePreviewRequest):
    """Apply the exact 3D .cube directly (with input color transform) to the current sample.

    Returns float32 RGB (row-major, bottom-to-top to match WebGL FBO ``uCompare``) in
    Rec.709 2.4 code space, so the browser can A/B compare direct 3D .cube vs fitted .JFT
    under all four compare modes and Viewer color management.
    """
    cube = _require("cube", _cubes, request.cube_token)

    if request.sample_token:
        sample = _require("sample", _samples, request.sample_token)
        small = sample.resized(int(np.clip(request.max_side, 64, 2048)))
        cam = np.asarray(small.rgb, np.float64)
        h, w = small.height, small.width
    elif request.image_b64 and request.width and request.height:
        w, h = int(request.width), int(request.height)
        if w <= 0 or h <= 0 or w * h > 2048 * 2048:
            raise HTTPException(400, "invalid preview image dimensions")
        raw_bytes = base64.b64decode(request.image_b64)
        arr = np.frombuffer(raw_bytes, dtype=np.float32)
        if arr.size != w * h * 3:
            raise HTTPException(400, f"expected {w * h * 3} float32 values, got {arr.size}")
        cam = arr.reshape(h, w, 3).astype(np.float64)
    else:
        raise HTTPException(400, "provide either sample_token or image_b64 + width + height")

    wb = np.asarray(request.wb_gain, np.float64)
    if wb.shape != (3,):
        raise HTTPException(422, "wb_gain must have 3 floats")
    cal = np.asarray(request.calib, np.float64)
    if cal.shape != (9,):
        raise HTTPException(422, "calib must have 9 floats")
    cal_m = cal.reshape(3, 3)

    # Mirror sigma_isp.frag L252: uCal * (cam * uWbGain * uExposure)
    ev_gain = float(2.0 ** float(np.clip(request.exposure_ev, -6.0, 6.0)))
    cam_adj = (cam * (wb * ev_gain)) @ cal_m.T

    space = request.input_space or sampler.default_input_space(cube)
    cm = request.color_matrix if request.color_matrix in ("standard", "off") else "standard"
    src_out = request.source_output or sampler.default_source_output(cube)[0]
    isp_out = request.isp_output or colorspace.DEFAULT_OUTPUT
    # the same effective reading the fit and the export use (fp latitude)
    eval_cube, _eff = cube_io.effective_input_cube(
        cube, input_range=request.input_range,
        gamma_key=upstream.fp_gamma_key(space))
    try:
        flat = cam_adj.reshape(-1, 3)
        render = sampler.render_target(eval_cube, flat, space, cm,
                                       source_output=src_out, isp_output=isp_out)
        code_out = render.codes.reshape(h, w, 3)
    except ValueError as exc:
        raise HTTPException(422, f"invalid cube color transform: {exc}") from None

    # Flip vertically to match WebGL FBO uCompare orientation (vUv.y = 0 is bottom)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = code_out[::-1, :, :].astype(np.float32)
    body = np.ascontiguousarray(rgba).tobytes()
    return Response(
        content=body,
        media_type="application/octet-stream",
        headers={
            "X-Width": str(w),
            "X-Height": str(h),
            "X-Input-Space": space,
            "X-Color-Matrix": cm,
            "X-Source-Output": src_out,
            "X-Isp-Output": isp_out,
        },
    )


@app.post("/api/fit")
def fit(request: FitRequest):
    cube = _require("cube", _cubes, request.cube_token)
    try:
        cfg = fit_config.resolve(
            profile=request.profile, seed=request.seed,
            objective_version=request.objective_version,
            input_space=request.input_space, color_matrix=request.color_matrix,
            source_output=request.source_output or sampler.default_source_output(cube)[0],
            isp_output=request.isp_output, input_range=request.input_range,
            samples=request.samples, sample_tokens=request.sample_tokens,
            adam=request.adam, lbfgs=request.lbfgs)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    raw_bytes = _require("cube bytes", _cube_bytes, request.cube_token)
    eval_space = cfg.input_space or sampler.default_input_space(cube)
    eval_cube, eff_info = cube_io.effective_input_cube(
        cube, input_range=cfg.input_range,
        gamma_key=upstream.fp_gamma_key(eval_space))
    inflight_key = (request.cube_token, cfg.sha256())
    with _fit_lock:
        if inflight_key in _fit_inflight:
            raise HTTPException(409, {
                "error": "the same fit is already running",
                "hint": "wait for the in-flight result instead of submitting it again",
            })
        _fit_inflight[inflight_key] = time.time()
    pinned = [("samples", t) for t in request.sample_tokens]
    _cubes.pin(request.cube_token)
    for _, token in pinned:
        _samples.pin(token)
    try:
        images = [_sample_arrays(t) for t in request.sample_tokens]
        result = optimizer.fit(cube, input_space=cfg.input_space,
                               color_matrix=cfg.color_matrix,
                               kind=cfg.samples,
                               adam=cfg.adam, lbfgs=cfg.lbfgs,
                               profile=cfg.profile, seed=cfg.seed,
                               sample_images=images or None,
                               objective_version=cfg.objective_version,
                               source_output=cfg.source_output,
                               isp_output=cfg.isp_output,
                               input_range=cfg.input_range,
                               eval_cube=eval_cube, effective_input=eff_info,
                               selection_seed=request.selection_seed,
                               log=lambda *_: None)
    except sampler.SamplingError as exc:
        raise HTTPException(422, f"invalid sample set: {exc}") from None
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(500, f"fit failed: {exc}") from None
    finally:
        for _, token in pinned:
            _samples.unpin(token)
        _cubes.unpin(request.cube_token)
        with _fit_lock:
            _fit_inflight.pop(inflight_key, None)
    token = uuid.uuid4().hex
    _fits[token] = dict(result=result, cube_token=request.cube_token)
    ev = _evaluate_hw(cube, result.hw, include_chart=True,
                      input_space=result.input_space, color_matrix=result.color_matrix,
                      source_output=result.source_output, isp_output=result.isp_output,
                      input_range=result.input_range, eval_cube=eval_cube)
    return dict(token=token, hw=_hw_to_json(result.hw),
                config=cfg.as_dict(), config_sha256=cfg.sha256(),
                stats=result.stats.as_dict(),          # training-set numbers, labelled "train"
                train=result.stats.as_dict(),
                baseline=result.baseline.as_dict(), input_space=result.input_space,
                color_matrix=result.color_matrix, profile=result.profile,
                requested_profile=result.requested_profile,
                profile_final=result.profile_final,
                selection=result.selection,
                objective_version=result.objective_version,
                source_output=result.source_output, isp_output=result.isp_output,
                input_range=result.input_range, effective_input=result.effective_input,
                sample_groups=result.samples.get("groups"),
                images=len(request.sample_tokens),
                seconds=round(result.seconds, 2), log=result.log,
                chart=ev.chart, evaluation=ev.as_dict())


def _decimate_to_float64(rgb, limit: int = 262144) -> np.ndarray:
    """Select rows on the float32 array *first*, then convert only the subset.

    A 6344x9536 RGB float32 frame is ~692 MiB; ``np.asarray(rgb, float64)``
    allocates a second ~1.35 GiB array before any decimation.  Reshaping is a
    view, indexing copies only ``limit`` rows, and the float64 copy is therefore
    proportional to the sample budget, not to the RAW.
    """
    flat = np.asarray(rgb).reshape(-1, 3)
    if len(flat) > limit:
        idx = np.linspace(0, len(flat) - 1, int(limit)).astype(np.int64)
        flat = flat[idx]
    return np.array(flat, dtype=np.float64, copy=True)


def _sample_arrays(token: str) -> np.ndarray:
    """A sample's linear camera RGB, flattened and decimated for the new sampler."""
    sample = _require("sample", _samples, token)
    return _decimate_to_float64(sample.rgb)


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
                output_encoding=None, encoding_declared=False,
                encoding_note="the JFT1 file stores hardware tables, not an output encoding; "
                              "the Studio interprets it with the currently selected isp_output",
                receipt=_receipt(hw))


def _evaluate_hw(cube, hw: dict, *, include_chart: bool, input_space: str | None = None,
                 color_matrix: str | None = None,
                 source_output: str | None = None, isp_output: str | None = None,
                 input_range: str = "unit", eval_cube=None,
                 reason: str = "") -> evaluation.Evaluation:
    """Score ``hw`` against ``cube`` on the shared 72-point protocol chart.

    ``cube=None`` is the honest "no reference LUT" case: no metrics, and no
    JFC1 block, because there is nothing truthful to show in it.
    """
    if cube is None:
        source = evaluation.EvaluationSource.none(reason or "no reference LUT is associated with this export")
        space, matrix = input_space or sampler.CAMERA_LINEAR, color_matrix or "off"
    else:
        source = evaluation.EvaluationSource.from_cube(cube)
        space = input_space or sampler.default_input_space(cube)
        # Resolve metadata before applying fp latitude. Fits already supply their evaluation copy.
        if eval_cube is None:
            eval_cube, _ = cube_io.effective_input_cube(
                cube, input_range=input_range, gamma_key=upstream.fp_gamma_key(space))
        matrix = color_matrix or sampler.default_color_matrix(cube)
        if source_output is None:
            source_output = sampler.default_source_output(cube)[0]
        isp_output = isp_output or colorspace.DEFAULT_OUTPUT
    return evaluation.evaluate_export(
        K.payload(hw), source,
        transform=evaluation.Transform(space, matrix, source_output,
                                       isp_output or colorspace.DEFAULT_OUTPUT,
                                       input_range),
        include_chart=include_chart and cube is not None,
        eval_cube=eval_cube,
    )


def _scoring_gate(ev: evaluation.Evaluation, require_score: bool, cube_name: str | None) -> None:
    """Refuse a *scored* export with no real target instead of shipping a fake 100 %.

    The fixed JFT header has no "unscored" flag and the camera derives its match
    from ``stats[0]``; zeros would display as 100 %.  So this entry point stops
    unless the caller explicitly asks for an unscored hardware-parameter export.
    """
    if require_score and ev.target_status != "evaluated":
        raise HTTPException(409, {
            "error": "no reference LUT is associated with this export; not evaluated",
            "target_status": ev.target_status,
            "reason": ev.reason,
            "hint": "re-associate the original .cube, or request an explicitly labelled "
                    "unscored export (require_score=false) which the camera will show as 100 %",
            "cube_name": cube_name,
        })


@app.post("/api/export")
def export(request: ExportRequest):
    hw = _hw_from_json(request.hw)
    issues = jft_codec.fp_l_issues(hw)
    if issues:
        raise HTTPException(422, {"error": "hardware table is not fp L legal", "issues": issues})
    cube = _require("cube", _cubes, request.cube_token) if request.cube_token else None
    ev = _evaluate_hw(cube, hw, include_chart=request.chart,
                      input_space=request.source_input_space,
                      color_matrix=request.source_color_matrix,
                      source_output=request.source_output,
                      isp_output=request.isp_output,
                      input_range=request.input_range)
    if ev.target_status != "evaluated":
        _scoring_gate(ev, request.require_score, request.cube_name)
        preset = _hardware_preset(
            hw, reason=ev.reason,
            config=dict(source_output=request.source_output or colorspace.DEFAULT_OUTPUT,
                        isp_output=request.isp_output or colorspace.DEFAULT_OUTPUT,
                        input_space=request.input_space, input_gamma=request.input_gamma,
                        color_matrix=request.color_matrix, input_range=request.input_range))
        return dict(scoring="unscored", preset=preset, evaluation=ev.as_dict())
    sha16 = (request.cube_sha16 or "").strip()
    if cube is not None:
        sha16 = cube.source_sha256[:16]
    if len(sha16) != 16:
        sha16 = hashlib.sha256(json.dumps(request.hw, sort_keys=True).encode()).hexdigest()[:16]
    # the companion identity fields follow the requested FPSUP_* metadata
    color, gamma_idx, matrix_idx, _ = jft_codec.map_camera_enums(
        request.input_space, request.input_gamma, request.color_matrix, request.input_range)
    key = (bytes.fromhex(sha16), color, gamma_idx, 100, matrix_idx)
    pay = K.payload(hw)
    chart = ev.chart
    stats = evaluation.header_stats(ev)
    data = jft_codec.encode(pay, key, stats=stats, chart=chart)
    receipt = _receipt(hw)
    receipt["evaluation"] = ev.as_dict()
    receipt["scoring"] = "scored" if ev.target_status == "evaluated" else "unscored"
    return dict(jft=base64.b64encode(data).decode("ascii"), bytes=len(data),
                name=f"{sha16}.JFT", receipt=receipt,
                import_receipt=_import_check(data),
                stats=list(stats), evaluation=ev.as_dict(),
                scoring=receipt["scoring"])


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


def _hardware_preset(hw: dict, *, reason: str, config: dict | None = None) -> dict:
    """The only no-source export: hardware parameters with no accuracy claim."""
    return dict(format="sigma-isp-hardware-preset-v1", scoring="unscored",
                warning=("no reference LUT is attached, so no accuracy score exists; "
                         "this preset contains hardware tables only and any match the "
                         "camera displays is not evidence"),
                reason=reason,
                config=config or {},
                **_hw_to_json(hw),
                fp_l_issues=jft_codec.fp_l_issues(hw))


def _build_sd_look_files(
    hw: dict,
    *,
    stem: str,
    raw_cube: bytes | None = None,
    cube=None,
    input_space: str = "rec709",
    input_gamma: str = "gamma24",
    color_matrix: str = "off",
    input_range: str = "unit",
    override_metadata: bool = False,
    include_chart: bool = True,
    look_label: str | None = None,
    source_input_space: str | None = None,
    source_color_matrix: str | None = None,
    source_output: str | None = None,
    isp_output: str | None = None,
    fit_input_range: str | None = None,
    require_score: bool = True,
    package: str = "auto",
) -> dict:
    """Build paired ``.cube`` + ``.JFT`` bytes and validate via ``import_jft.py``.

    Delegates the bake, the delivered-definition score and the package decision
    to :func:`fitter.exporting.build_package`, which the CLI uses as well: the
    Web, ``fit --export-sd`` and ``export-sd`` cannot drift apart.
    """
    label_prefix = f"风格「{look_label}」" if look_label else ""
    if cube is None:
        ev = _evaluate_hw(None, hw, include_chart=include_chart,
                          source_output=source_output, isp_output=isp_output,
                          reason="this look has no retained reference LUT")
        _scoring_gate(ev, require_score, look_label or stem)
        raise HTTPException(409, {"error": "a cube is required for a scored package"})
    try:
        built = exporting.build_package(
            K.payload(hw), stem=stem, source_cube=cube, raw_cube=raw_cube,
            input_space=input_space, input_gamma=input_gamma,
            color_matrix=color_matrix, input_range=input_range,
            override_metadata=override_metadata,
            source_input_space=source_input_space,
            source_color_matrix=source_color_matrix,
            source_output=source_output, isp_output=isp_output,
            fit_input_range=fit_input_range,
            include_chart=include_chart, package=package,
            amount=100, require_score=require_score)
    except exporting.ExportRejected as exc:
        detail = dict(exc.detail or {})
        detail.setdefault("error", f"{label_prefix}{exc.message}")
        raise HTTPException(exc.status, detail) from None
    check = _import_check(built.jft_bytes)
    if not check.get("accepted"):
        if look_label:
            raise HTTPException(
                422,
                f"{label_prefix}the fp L importer rejected the file: "
                f"{check.get('error', 'rejected')}",
            )
        raise HTTPException(422, {"error": "the fp L importer rejected the file", **check})
    return {
        "cube_filename": built.cube_filename,
        "cube_bytes": built.cube_bytes,
        "cam_meta": built.cam_meta,
        "cam_sha": built.cam_sha,
        "jft_bytes": built.jft_bytes,
        "cache_rel": built.jft_rel,
        "evaluation": built.delivery.delivered,
        "original_evaluation": built.delivery.original,
        "delivery": built.delivery,
        "package": built.package,
        "camera_check": built.camera_check,
        "camera_refusal": built.refusal,
        "scoring": built.scoring,
        "import_receipt": check,
    }


@app.post("/api/export-sd")
def export_sd(request: ExportRequest):
    hw = _hw_from_json(request.hw)
    issues = jft_codec.fp_l_issues(hw)
    if issues:
        raise HTTPException(422, {"error": "hardware table is not fp L legal", "issues": issues})
    safe_stem = _safe_cube_stem(request.cube_name)
    raw_cube = _require("cube bytes", _cube_bytes, request.cube_token) if request.cube_token else None
    cube = _require("cube", _cubes, request.cube_token) if request.cube_token else None
    if cube is None and not request.require_score:
        preset = _hardware_preset(
            hw, reason="no reference LUT supplied to the SD export",
            config=dict(source_output=request.source_output or colorspace.DEFAULT_OUTPUT,
                        isp_output=request.isp_output or colorspace.DEFAULT_OUTPUT,
                        input_space=request.input_space, input_gamma=request.input_gamma,
                        color_matrix=request.color_matrix, input_range=request.input_range))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{safe_stem}.hw.json", json.dumps(preset, indent=2) + "\n")
            zf.writestr("README.txt",
                        "UNSCORED hardware-parameter preset. No JFT is included and no\n"
                        "accuracy number exists. Apply the tables in the Studio or convert\n"
                        "locally after attaching the original .cube.\n")
        return Response(content=buffer.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition":
                                 f'attachment; filename="sigma-isp-{safe_stem}-hw.zip"',
                                 "X-Scoring": "unscored",
                                 "X-Target-Status": "no_reference_lut"})
    built = _build_sd_look_files(
        hw,
        stem=safe_stem,
        raw_cube=raw_cube,
        cube=cube,
        input_space=request.input_space,
        input_gamma=request.input_gamma,
        color_matrix=request.color_matrix,
        input_range=request.input_range,
        override_metadata=request.override_metadata,
        include_chart=request.chart,
        source_input_space=request.source_input_space,
        source_color_matrix=request.source_color_matrix,
        source_output=request.source_output,
        isp_output=request.isp_output,
        fit_input_range=request.fit_input_range,
        require_score=request.require_score,
        package=request.package,
    )
    cube_filename = built["cube_filename"]
    final_cube_bytes = built["cube_bytes"]
    cache_rel = built["cache_rel"]
    cache_name = Path(cache_rel).name
    ev = built["evaluation"]
    package = built["package"]
    delivery = built["delivery"]
    if package == "camera":
        cube_path = f"fpSup/LUT/{cube_filename}"
        jft_path = cache_rel
    else:
        cube_path = f"studio/{cube_filename}"
        jft_path = f"studio/{cache_name}"
    manifest = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "package": package,
        "camera_auto_rebuild": package == "camera",
        "cube": cube_path,
        "jft": jft_path,
        "scoring": built["scoring"],
        "target_status": ev.target_status,
        "reason": ev.reason,
        "source_sha256": ev.source.get("source_sha256"),
        "payload_sha256": ev.payload_sha256,
        "transform": (delivery.original.transform if delivery.original else ev.transform),
        "delivered_transform": {
            "input_space": delivery.delivered_input_space,
            "color_matrix": delivery.delivered_color_matrix,
            "source_output": delivery.delivered_output,
            "isp_output": delivery.delivered.transform.get("isp_output"),
            "input_range": delivery.delivered_input_range,
            "effective_input": delivery.delivered_input_info,
            "output_declared": delivery.delivered_output_declared,
            "output_source": delivery.output_source,
            "output_conflict": delivery.output_conflict,
        },
        "chart_source": ev.chart_source,
        "metrics_version": ev.metrics_version,
        "protocol": ev.protocol,
        "validation": ev.validation,
        "binding_equivalent": delivery.binding_equivalent,
        "delivery_reason": delivery.reason,
        "original_protocol": (delivery.original.protocol if delivery.original else None),
        "camera_check": built.get("camera_check"),
        "camera_refusal": built.get("camera_refusal"),
        "color_mgmt": {
            "input_space": built["cam_meta"]["input_space"],
            "input_gamma": built["cam_meta"]["input_gamma"],
            "color_matrix": built["cam_meta"]["color_matrix"],
            "input_range": built["cam_meta"]["input_range"],
        },
    }
    if package == "camera":
        readme = (
            "Copy fpSup/ to the card root.\n"
            f"LUT: {cube_path} ({len(final_cube_bytes)} bytes)\n"
            f"JFT: {jft_path} (CAM1 direct cache; ready on SIGMA fp L 3.02 without re-conversion)\n"
            f"scoring: {built['scoring']} (target_status={ev.target_status})\n"
            "The shipped input definition equals the fit target "
            f"(binding_equivalent={delivery.binding_equivalent}).\n")
    else:
        readme = (
            "STUDIO PACKAGE - NOT a camera auto-rebuild package.\n"
            f"cube: {cube_path} (Studio output declaration baked in)\n"
            f"jft:  {jft_path} (scored with the shipped cube definition)\n"
            f"scoring: {built['scoring']}, binding_equivalent={delivery.binding_equivalent}\n"
            f"reason: {delivery.reason}\n"
            "The camera's author contract only accepts Rec.709 / Gamma 2.4 output, so this\n"
            "2.2 (or otherwise non-equivalent) definition cannot be re-converted by the camera.\n"
            "Do not copy it into fpSup/ expecting an automatic rebuild.\n")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(jft_path, built["jft_bytes"])
        zf.writestr(cube_path, final_cube_bytes)
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        zf.writestr("README.txt", readme)
    zip_stem = Path(cache_name).stem
    return Response(content=buffer.getvalue(), media_type="application/zip",
                    headers={
                        "Content-Disposition": f'attachment; filename="sigma-isp-{zip_stem}.zip"',
                        "X-Scoring": built["scoring"],
                        "X-Target-Status": ev.target_status,
                        "X-Package": package,
                    })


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
                    preserve_white: bool = True, reference_encoding: str = "srgb"):
    """fp L sensor baseline: a DNG/16-bit camera shot + the camera's own JPEG chart.

    ``reference_encoding`` declares how the *reference file's code values* are
    encoded: ``srgb`` (ICC-managed JPEG), ``gamma24`` (the camera's own
    Rec.709 2.4 chart tone) or ``linear`` (already linear).  It is explicit
    because decoding sRGB codes as Gamma 2.4 shifts every calibration patch.
    """
    from . import decode
    from fitter import calibrate_fpl
    if reference_encoding not in ("srgb", "gamma24", "linear"):
        raise HTTPException(422, f"unknown reference_encoding {reference_encoding!r}")
    cam_bytes = await camera.read()
    ref_bytes = await reference.read()
    curve = "srgb" if reference_encoding == "srgb" else (
        "gamma24" if reference_encoding == "gamma24" else "srgb")
    try:
        cam = await run_in_threadpool(decode.decode, cam_bytes, camera.filename or "chart.dng")
        ref = await run_in_threadpool(decode.decode, ref_bytes,
                                      reference.filename or "chart.jpg", raster_curve=curve)
    except Exception as exc:
        raise HTTPException(400, f"cannot decode the chart pair: {exc}") from None
    if cam.rgb.shape[:2] != ref.rgb.shape[:2]:
        raise HTTPException(400, "the two chart images must have the same pixel size")
    try:
        preset = calibrate_fpl.calibrate(cam.rgb, ref.rgb, reference_encoding="linear",
                                         preserve_white=preserve_white)
    except ValueError as exc:
        raise HTTPException(400, f"calibration failed: {exc}") from None
    preset["reference_encoding"] = reference_encoding
    preset["reference_note"] = ref.note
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
        source_cube = (_require("cube bytes", _cube_bytes, request.source_cube_token)
                       if request.source_cube_token else None)
        return look_library.save_look(
            name=request.name,
            hw=request.hw,
            look_id=request.id,
            source=request.source,
            source_cube_name=request.source_cube_name,
            stats=request.stats,
            color_mgmt=request.color_mgmt,
            source_cube=source_cube,
            source_config=request.source_config,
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
        fallback_note = None
        if input_space == "camera-linear":
            # The camera enum cannot express "camera-linear": this is an
            # identification label only. Keep it visible in the manifest.
            fallback_note = "camera-linear relabelled rec709/gamma24 for the camera enum only"
            input_space = "rec709"
            input_gamma = "gamma24"

        source_bytes = look_library.get_source_cube(look)
        if source_bytes is not None:
            source_cube = cube_io.Cube.parse(source_bytes, path=str(look.get("source_cube_name") or stem))
            src_cfg = look.get("source_config") if isinstance(look.get("source_config"), dict) else {}
            src_space = src_cfg.get("input_space")
            try:
                colorspace.resolve_space(src_space)
            except (ValueError, TypeError):
                src_space = sampler.default_input_space(source_cube)
            src_matrix = src_cfg.get("color_matrix")
            if src_matrix not in ("standard", "off"):
                src_matrix = sampler.default_color_matrix(source_cube)
            built = _build_sd_look_files(
                hw,
                stem=stem,
                raw_cube=source_bytes,
                cube=source_cube,
                input_space=input_space,
                input_gamma=input_gamma,
                color_matrix=color_matrix,
                input_range=input_range,
                override_metadata=False,
                include_chart=True,
                look_label=look_name,
                source_input_space=src_space,
                source_color_matrix=src_matrix,
                source_output=src_cfg.get("source_output") or None,
                isp_output=src_cfg.get("isp_output") or None,
                fit_input_range=src_cfg.get("fit_input_range") or None,
                require_score=True,
            )
            pkg = built["package"]
            if pkg == "camera":
                cube_rel = f"fpSup/LUT/{built['cube_filename']}"
                cache_rel = built["cache_rel"]
            else:
                cube_rel = f"studio/{built['cube_filename']}"
                cache_rel = f"studio/{Path(built['cache_rel']).name}"
            entries.append((f"{folder}/{cube_rel}", built["cube_bytes"]))
            entries.append((f"{folder}/{cache_rel}", built["jft_bytes"]))
            cam_meta = built["cam_meta"]
            ev = built["evaluation"]
            manifest_looks.append({
                "id": look.get("id", item["id"]),
                "name": look_name,
                "kind": "scored_jft",
                "package": pkg,
                "binding_equivalent": built["delivery"].binding_equivalent,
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
                "scoring": built["scoring"],
                "target_status": ev.target_status,
                "evaluation_reason": ev.reason,
                "source_sha256": ev.source.get("source_sha256"),
                "payload_sha256": ev.payload_sha256,
                "transform": ev.transform,
                "chart_source": ev.chart_source,
                "metrics_version": ev.metrics_version,
                "protocol": ev.protocol,
                "validation": ev.validation,
                "identification_fallback": fallback_note,
            })
        else:
            # No retained source: write a labelled hardware preset, never a
            # zero-statistics JFT that the camera would display as 100 %.
            preset = _hardware_preset(
                hw, reason="this saved look has no retained source LUT",
                config=dict(source_output=(look.get("source_config") or {}).get(
                                "source_output", colorspace.DEFAULT_OUTPUT),
                            isp_output=(look.get("source_config") or {}).get(
                                "isp_output", colorspace.DEFAULT_OUTPUT),
                            input_space=input_space, input_gamma=input_gamma,
                            color_matrix=color_matrix, input_range=input_range))
            rel = f"presets/{stem}.hw.json"
            entries.append((f"{folder}/{rel}", (json.dumps(preset, indent=2) + "\n").encode("utf-8")))
            manifest_looks.append({
                "id": look.get("id", item["id"]),
                "name": look_name,
                "kind": "hardware_preset",
                "source": look.get("source", "manual"),
                "source_cube_name": look.get("source_cube_name"),
                "preset_path": rel,
                "scoring": "unscored",
                "target_status": "no_reference_lut",
                "evaluation_reason": preset["reason"],
                "warning": preset["warning"],
                "stats": look.get("stats"),
                "color_mgmt": {"input_space": input_space, "input_gamma": input_gamma,
                               "color_matrix": color_matrix, "input_range": input_range},
                "identification_fallback": fallback_note,
            })

    exported_at = now.isoformat(timespec="seconds")
    scored = sum(1 for item in manifest_looks if item["scoring"] == "scored")
    packages = {name: sum(1 for item in manifest_looks if item.get("package") == name)
                for name in ("camera", "studio")}
    manifests_only = sum(1 for item in manifest_looks if item.get("kind") == "hardware_preset")
    manifest = {
        "exported_at": exported_at,
        "folder": folder,
        "count": len(manifest_looks),
        "scored": scored,
        "unscored": len(manifest_looks) - scored,
        "packages": {**packages, "hardware_preset": manifests_only},
        "scoring_note": ("unscored looks carry zero header statistics: the camera will show "
                         "100 % match, which is not evidence of accuracy"),
        "looks": manifest_looks,
    }
    readme_lines = [
        "SIGMA fp L 自定义风格批量包（相机包 + Studio 包）",
        "=" * 40,
        f"导出时间: {exported_at}",
        f"导出目录: {folder}/",
        f"风格数量: {len(manifest_looks)}",
        f"包类型: 相机 {packages['camera']} 个，Studio {packages['studio']} 个，"
        f"硬件参数预设 {manifests_only} 个",
        "",
        "【重要安装说明 — 请务必仔细阅读】",
        "1. 解压本 ZIP 文件，打开其中的 " + folder + "/ 目录。",
        f"2. 只有本包内确实存在 fpSup/ 目录时（本次 {packages['camera']} 个相机包），",
        "   才把 fpSup/LUT/ 内的 .cube 拷到 SD 卡根目录 fpSup/LUT/，",
        "   把 fpSup/LUTDATA/ 内的 .JFT 拷到 fpSup/LUTDATA/（合并添加）。",
        f"3. Studio 包位于 studio/（本次 {packages['studio']} 个）：其中的 .cube 带 Studio 输出声明，",
        "   .JFT 按交付定义评分。相机只能自动重建 Rec.709 / Gamma 2.4 的等价定义，",
        "   因此 studio/ 内的文件不要放入 fpSup/ 期待自动重建。",
        "4. 【切勿整文件夹替换 fpSup/！】直接覆盖整个 fpSup/ 文件夹会导致 SD 卡内原有的设置或其它风格丢失。",
        "5. 相机包中的 .JFT 为 CAM1 预编译缓存，SIGMA fp L 3.02 固件可直接读取，无需机内重新转换。",
        "6. 【评分说明】保留源 LUT 关联的风格会重新评分并导出 .JFT；",
        "   没有源关联的风格只导出 presets/*.hw.json 硬件参数预设，不写零占位 JFT，",
        "   因此不会在机内显示一个假的 100% match。",
        "",
        "【本次导出的风格清单】",
    ]
    for idx, entry in enumerate(manifest_looks, 1):
        cm_entry = entry["color_mgmt"]
        if entry.get("kind") == "hardware_preset":
            readme_lines.append(
                f"{idx}. {entry['name']} -> {entry['preset_path']} [未评分硬件参数预设] "
                f"[{cm_entry['input_space']} / {cm_entry['input_gamma']} / {cm_entry['color_matrix']} / {cm_entry['input_range']}]"
            )
        else:
            pkg_label = "相机包" if entry.get("package") == "camera" else "Studio 包（勿放入 fpSup/）"
            readme_lines.append(
                f"{idx}. {entry['name']} -> {entry['cube_path']} + {entry['jft_path']} "
                f"[{pkg_label}] "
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
            "X-Export-Camera": str(packages["camera"]),
            "X-Export-Studio": str(packages["studio"]),
            "X-Export-Presets": str(manifests_only),
            "X-Package": ("camera" if packages["camera"] and not packages["studio"]
                          and not manifests_only else
                          "studio" if packages["studio"] and not packages["camera"]
                          and not manifests_only else "mixed"),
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


@app.get("/api/cache/status")
def cache_status():
    return dict(caches=[c.status() for c in (_samples, _sample_sources, _cubes,
                                              _cube_bytes, _fits, _builtin_sample_cache)],
                fit_inflight=len(_fit_inflight))


@app.get("/api/spaces")
def spaces():
    """The single Python colour-space table (the JS/GLSL maps are checked against it)."""
    return dict(spaces={name: list(pair) for name, pair in colorspace.SPACES.items()},
                fpsup_gamuts=dict(colorspace.FPSUP_GAMUTS),
                fpsup_curves=dict(colorspace.FPSUP_CURVES))


@app.get("/api/version")
def version():
    return dict(version=app.version, jfit=K.JFIT_VERSION)


# the studio itself
if WEB.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")
