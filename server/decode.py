"""Image decoding for the studio: everything becomes linear camera RGB.

The single rule: the array that reaches the shader is *white-balanced camera
RGB*, white = 1.0, exactly what the ISP chain consumes (``jfit.c``'s ``xs``).

* ``.DNG`` — ``rawpy`` with ``output_color=ColorSpace.raw`` (no camera matrix,
  no colour transform), configurable white balance (``use_camera_wb`` /
  ``use_auto_wb`` / ``user_wb=(1,1,1,1)``) and highlight mode, ``gamma=(1, 1)``,
  ``output_bps=16`` and ``no_auto_bright``. Because ``rawpy`` stretches 16-bit
  output to ``0..65535``, the samples are divided by ``65535.0`` (never
  ``raw.white_level``, which would overexpose 12/14-bit raw files).
* 16-bit TIFF — ``Pillow`` reads the samples as-is; they are divided by 65535.
* 8-bit JPEG / PNG — decoded to sRGB codes, whose *inverse* transfer gives
  linear light (Rec.709 primaries, D65). That is the only interpretation that
  keeps a display code meaningful as camera RGB input.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np


WB_MODES = ("camera", "auto", "none")
HIGHLIGHT_MODES = ("clip", "blend", "rebuild")
#: how a raw file's samples reach the chain.
#: ``color-managed`` = rawpy sRGB (embedded ColorMatrix applied) -> cam_std;
#: ``native`` = rawpy ColorSpace.raw, no camera matrix; ``auto`` keeps the
#: historical behaviour (color-managed when rawpy exposes it).
RAW_MODES = ("auto", "color-managed", "native")
#: how the decoded exposure is aligned to the camera's own rendering.
EXPOSURE_MODES = ("auto", "thumb", "baseline", "none")
#: how an 8-bit raster's code values are interpreted before linearisation.
#: ``srgb`` is right for an ICC-managed file (the decoder converts to sRGB
#: first); ``gamma24`` is right when the file really is Rec.709 Gamma 2.4 code
#: (e.g. the camera's own chart JPEG for sensor calibration).
RASTER_CURVES = ("srgb", "gamma24")


def _validate_raw_options(wb_mode: str, highlight_mode: str,
                          raw_mode: str = "auto", exposure_mode: str = "auto") -> None:
    if wb_mode not in WB_MODES:
        raise ValueError(f"unsupported wb_mode {wb_mode!r}; expected one of {WB_MODES}")
    if highlight_mode not in HIGHLIGHT_MODES:
        raise ValueError(f"unsupported highlight_mode {highlight_mode!r}; expected one of {HIGHLIGHT_MODES}")
    if raw_mode not in RAW_MODES:
        raise ValueError(f"unsupported raw_mode {raw_mode!r}; expected one of {RAW_MODES}")
    if exposure_mode not in EXPOSURE_MODES:
        raise ValueError(f"unsupported exposure_mode {exposure_mode!r}; expected one of {EXPOSURE_MODES}")


@dataclass
class Sample:
    rgb: np.ndarray            # H x W x 3 float32, linear camera RGB, white = 1.0
    source: str                # file name
    kind: str                  # "dng" | "tiff16" | "srgb8"
    note: str = ""
    bit_depth: int = 8
    wb_mode: str = "camera"
    highlight_mode: str = "clip"
    decode_path: str = ""        # "raw-color-managed" | "raw-native" | "raster-srgb" ...
    exposure_strategy: str = ""  # "thumb" | "baseline" | "none"

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    def summary(self) -> dict:
        return dict(source=self.source, kind=self.kind, width=self.width,
                    height=self.height, bit_depth=self.bit_depth, note=self.note,
                    wb_mode=self.wb_mode, highlight_mode=self.highlight_mode,
                    decode_path=self.decode_path, exposure_strategy=self.exposure_strategy,
                    min=float(self.rgb.min()), max=float(self.rgb.max()),
                    mean=float(self.rgb.mean()))

    def resized(self, max_side: int) -> "Sample":
        """Nearest-neighbour-free box downscale (mean of each block)."""
        h, w = self.height, self.width
        if max(h, w) <= max_side:
            return self
        step = int(np.ceil(max(h, w) / max_side))
        h2, w2 = h // step, w // step
        trimmed = self.rgb[: h2 * step, : w2 * step]
        reduced = trimmed.reshape(h2, step, w2, step, 3).mean(axis=(1, 3))
        return Sample(rgb=reduced.astype(np.float32), source=self.source, kind=self.kind,
                      note=self.note + f" (downscaled x{step})", bit_depth=self.bit_depth,
                      wb_mode=self.wb_mode, highlight_mode=self.highlight_mode,
                      decode_path=self.decode_path, exposure_strategy=self.exposure_strategy)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4)


def decode(
    data: bytes,
    filename: str = "",
    wb_mode: str = "camera",
    highlight_mode: str = "clip",
    raster_curve: str = "srgb",
    raw_mode: str = "auto",
    exposure_mode: str = "auto",
) -> Sample:
    _validate_raw_options(wb_mode, highlight_mode, raw_mode, exposure_mode)
    if raster_curve not in RASTER_CURVES:
        raise ValueError(f"unsupported raster_curve {raster_curve!r}; expected {RASTER_CURVES}")
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix in ("npy", "raw32"):
        return _decode_npy(data, filename)
    if suffix in ("dng", "nef", "cr2", "arw", "raf", "orf", "rw2", "pef"):
        return _decode_raw(data, filename, wb_mode=wb_mode, highlight_mode=highlight_mode,
                           raw_mode=raw_mode, exposure_mode=exposure_mode)
    if suffix in ("tif", "tiff"):
        return _decode_tiff(data, filename)
    if suffix in ("jpg", "jpeg", "png", "webp", "bmp"):
        return _decode_raster(data, filename)
    # last resort: let Pillow identify it
    return _decode_raster(data, filename, curve=raster_curve)


def _decode_npy(data: bytes, filename: str) -> Sample:
    """A float32 linear camera-RGB array (H x W x 3 or 3 x H x W).

    This is the bridge for anything that already produced sensor-linear data
    (a DNG conversion pipeline, an instrument capture), and it is what the
    calibration tests use instead of inventing a raw file.
    """
    array = np.load(io.BytesIO(data), allow_pickle=False)
    if array.ndim != 3 or array.shape[2] != 3:
        if array.ndim == 3 and array.shape[0] == 3:
            array = np.transpose(array, (1, 2, 0))
        else:
            raise ValueError("expected an H x W x 3 float array")
    return Sample(rgb=np.clip(np.asarray(array, np.float32), 0.0, 4.0), source=filename,
                  kind="npy32", note="float32 linear camera RGB array", bit_depth=32)


def _r2c_std_matrix() -> np.ndarray:
    """Linear Rec.709 -> SIGMA cam_std matrix (inverse of C2R = inv(M709) @ CAM_TO_XYZ_STD).

    Row sums are 1.0, so D65 neutral greys are unchanged. Applying this after
    ``rawpy.ColorSpace.sRGB`` lets any DNG use its own embedded ``ColorMatrix1/2``
    while still landing in the ``cam_std`` space expected by ``Standard`` fits
    and stock Color Modes.
    """
    from core import colorspace
    return np.linalg.solve(colorspace.CAM_TO_XYZ_STD, colorspace.CAM_TO_XYZ_OFF).astype(np.float32)


def _estimate_thumb_exposure_gain(raw, srgb_lin: np.ndarray) -> float | None:
    """Estimate linear exposure gain to align rawpy linear sRGB with the DNG's embedded camera preview."""
    extract = getattr(raw, "extract_thumb", None)
    if not callable(extract):
        return None
    try:
        from PIL import Image
        thumb = extract()
        data = getattr(thumb, "data", None)
        if not data:
            return None
        with Image.open(io.BytesIO(data)) as img:
            t_rgb = np.asarray(img.convert("RGB"), np.float64) / 255.0
    except Exception:
        return None
    if t_rgb.ndim != 3 or t_rgb.shape[2] < 3 or t_rgb.size == 0:
        return None
    t_lin = np.power(np.clip(t_rgb[..., :3], 0.0, 1.0), 2.4)
    y_th = 0.2126 * t_lin[..., 0] + 0.7152 * t_lin[..., 1] + 0.0722 * t_lin[..., 2]
    # Stride raw array to keep percentile calculation instant even on 61MP frames
    step = max(1, max(srgb_lin.shape[0], srgb_lin.shape[1]) // 512)
    sub = srgb_lin[::step, ::step]
    y_raw = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
    ratios = []
    for pct in (50, 65, 75, 85):
        a = float(np.percentile(y_th, pct))
        b = float(np.percentile(y_raw, pct))
        if 0.015 < a < 0.92 and b > 1e-4:
            ratios.append(a / b)
    if not ratios:
        return None
    return float(np.clip(np.median(ratios), 0.5, 4.0))


def _decode_raw(
    data: bytes,
    filename: str,
    wb_mode: str = "camera",
    highlight_mode: str = "clip",
    raw_mode: str = "auto",
    exposure_mode: str = "auto",
) -> Sample:
    _validate_raw_options(wb_mode, highlight_mode, raw_mode, exposure_mode)
    try:
        import rawpy
    except ImportError as exc:                      # pragma: no cover - optional
        raise ValueError("rawpy is required to decode camera raw files") from exc
    hl_map = {
        "clip": rawpy.HighlightMode.Clip,
        "blend": rawpy.HighlightMode.Blend,
        "rebuild": getattr(
            rawpy.HighlightMode,
            "Rebuild",
            getattr(rawpy.HighlightMode, "ReconstructDefault", 5),
        ),
    }
    wb_kwargs = (
        {"use_camera_wb": True} if wb_mode == "camera"
        else {"use_auto_wb": True} if wb_mode == "auto"
        else {"user_wb": [1.0, 1.0, 1.0, 1.0]}
    )
    baseline_ev = _read_dng_baseline_exposure(data)
    can_color_manage = hasattr(rawpy.ColorSpace, "sRGB")
    if raw_mode == "color-managed":
        if not can_color_manage:
            raise ValueError("this rawpy build has no ColorSpace.sRGB; use raw_mode='native'")
        use_srgb_ccm = True
    elif raw_mode == "native":
        use_srgb_ccm = False
    else:
        use_srgb_ccm = can_color_manage
    if wb_mode == "none":
        if raw_mode == "color-managed":
            raise ValueError("raw_mode='color-managed' cannot be combined with wb_mode='none': "
                             "the camera matrix assumes white-balanced input")
        use_srgb_ccm = False           # un-white-balanced raw math is not sRGB anymore
    out_cs = rawpy.ColorSpace.sRGB if use_srgb_ccm else rawpy.ColorSpace.raw
    thumb_gain = None
    with rawpy.imread(io.BytesIO(data)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            output_color=out_cs,
            highlight_mode=hl_map[highlight_mode],
            half_size=False,
            **wb_kwargs,
        )
        white = float(getattr(raw, "white_level", 65535) or 65535)
        arr = np.asarray(rgb, np.float32) / np.float32(65535.0)
        if use_srgb_ccm and wb_mode != "none":
            thumb_gain = _estimate_thumb_exposure_gain(raw, arr)

    # Exposure alignment: prefer embedded camera preview alignment (matches camera/Resolve
    # midtones on SIGMA fp L 12/14-bit DNGs), falling back to DNG BaselineExposure tag.
    strategy = "none"
    if exposure_mode in ("auto", "thumb") and thumb_gain is not None:
        gain = np.float32(thumb_gain)
        strategy = "thumb"
        ev_note = f", thumb-EV={np.log2(thumb_gain):+.2f}EV"
    elif exposure_mode in ("auto", "baseline") and baseline_ev != 0.0:
        gain = np.float32(2.0 ** baseline_ev)
        strategy = "baseline"
        ev_note = f", BaselineExposure={baseline_ev:+.2f}EV"
    else:
        if exposure_mode == "thumb":
            ev_note = ", thumb alignment unavailable"
        elif exposure_mode == "baseline":
            ev_note = ", no BaselineExposure tag"
        else:
            ev_note = ""
        gain = np.float32(1.0)

    arr = arr * gain
    if use_srgb_ccm:
        r2c = _r2c_std_matrix()
        arr = arr @ r2c.T
        cs_note = "rawpy ColorSpace.sRGB->cam_std"
        path = "raw-color-managed"
    else:
        cs_note = "rawpy ColorSpace.raw (native sensor RGB, no colour matrix)"
        path = "raw-native"

    return Sample(
        rgb=np.clip(arr, 0.0, 4.0).astype(np.float32),
        source=filename,
        kind="dng",
        note=(f"{cs_note}, wb={wb_mode}, hl={highlight_mode}, gamma=(1,1), "
              f"65535-normalised{ev_note} (raw white_level {white:.0f})"),
        bit_depth=16,
        wb_mode=wb_mode,
        highlight_mode=highlight_mode,
        decode_path=path,
        exposure_strategy=strategy,
    )


def _read_dng_baseline_exposure(data: bytes) -> float:
    """Read DNG TIFF tag 50730 (BaselineExposure, in EV), returning 0.0 if absent."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as img:
            tags = getattr(img, "tag_v2", None)
            if tags and 50730 in tags:
                val = float(tags[50730])
                if np.isfinite(val) and -6.0 <= val <= 6.0:
                    return val
    except Exception:
        pass
    return 0.0


def _decode_tiff(data: bytes, filename: str) -> Sample:
    from PIL import Image
    image = Image.open(io.BytesIO(data))
    arr = np.asarray(image)
    if arr.dtype == np.uint16:
        rgb = arr.astype(np.float32) / 65535.0
        depth = 16
    elif arr.dtype in (np.float32, np.float64):
        rgb = arr.astype(np.float32)
        depth = 32
    else:
        return _decode_raster(data, filename)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
    return Sample(rgb=np.clip(rgb[:, :, :3], 0.0, 4.0), source=filename, kind="tiff16",
                  note="Pillow samples divided by 65535; treated as linear camera RGB",
                  bit_depth=depth)


def _decode_raster(data: bytes, filename: str, curve: str = "srgb") -> Sample:
    from PIL import Image, ImageCms

    raw_image = Image.open(io.BytesIO(data))
    icc_bytes = raw_image.info.get("icc_profile")
    note = f"{curve} code -> linear light (Rec.709/D65); this is the camera RGB input"
    if icc_bytes:
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            dst_profile = ImageCms.createProfile("sRGB")
            src_img = raw_image if raw_image.mode in ("RGB", "RGBA", "CMYK", "L") else raw_image.convert("RGB")
            image = ImageCms.profileToProfile(
                src_img,
                src_profile,
                dst_profile,
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                outputMode="RGB",
            )
            desc = (ImageCms.getProfileDescription(src_profile) or "").strip()
            prof_tag = desc or "embedded ICC"
            note = (f"embedded ICC ({prof_tag}) -> sRGB -> {curve} decode -> linear light "
                    f"(Rec.709/D65); this is the camera RGB input")
        except Exception:
            image = raw_image.convert("RGB")
            note = "sRGB code -> linear light (Rec.709/D65; ICC conversion fallback); this is the camera RGB input"
    else:
        image = raw_image.convert("RGB")
    codes = np.asarray(image, np.float32) / 255.0
    if curve == "gamma24":
        linear = np.power(np.clip(codes, 0.0, 1.0), 2.4).astype(np.float32)
        note = "Gamma 2.4 code -> linear light (declared by the caller)"
    else:
        linear = _srgb_to_linear(codes).astype(np.float32)
    return Sample(rgb=linear, source=filename, kind="srgb8", note=note, bit_depth=8,
                  decode_path=f"raster-{curve}-icc-to-srgb" if icc_bytes else f"raster-{curve}-srgb")
