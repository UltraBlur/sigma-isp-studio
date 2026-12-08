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


def _validate_raw_options(wb_mode: str, highlight_mode: str) -> None:
    if wb_mode not in WB_MODES:
        raise ValueError(f"unsupported wb_mode {wb_mode!r}; expected one of {WB_MODES}")
    if highlight_mode not in HIGHLIGHT_MODES:
        raise ValueError(f"unsupported highlight_mode {highlight_mode!r}; expected one of {HIGHLIGHT_MODES}")


@dataclass
class Sample:
    rgb: np.ndarray            # H x W x 3 float32, linear camera RGB, white = 1.0
    source: str                # file name
    kind: str                  # "dng" | "tiff16" | "srgb8"
    note: str = ""
    bit_depth: int = 8
    wb_mode: str = "camera"
    highlight_mode: str = "clip"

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
                      wb_mode=self.wb_mode, highlight_mode=self.highlight_mode)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4)


def decode(
    data: bytes,
    filename: str = "",
    wb_mode: str = "camera",
    highlight_mode: str = "clip",
) -> Sample:
    _validate_raw_options(wb_mode, highlight_mode)
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix in ("npy", "raw32"):
        return _decode_npy(data, filename)
    if suffix in ("dng", "nef", "cr2", "arw", "raf", "orf", "rw2", "pef"):
        return _decode_raw(data, filename, wb_mode=wb_mode, highlight_mode=highlight_mode)
    if suffix in ("tif", "tiff"):
        return _decode_tiff(data, filename)
    if suffix in ("jpg", "jpeg", "png", "webp", "bmp"):
        return _decode_raster(data, filename)
    # last resort: let Pillow identify it
    return _decode_raster(data, filename)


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


def _decode_raw(
    data: bytes,
    filename: str,
    wb_mode: str = "camera",
    highlight_mode: str = "clip",
) -> Sample:
    _validate_raw_options(wb_mode, highlight_mode)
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
        else {"user_wb": (1, 1, 1, 1)}
    )
    with rawpy.imread(io.BytesIO(data)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            highlight_mode=hl_map[highlight_mode],
            half_size=False,
            **wb_kwargs,
        )
        white = float(getattr(raw, "white_level", 65535) or 65535)
    # rawpy with output_bps=16 already scales samples to 0..65535; never divide by raw.white_level
    arr = np.asarray(rgb, np.float32) / np.float32(65535.0)
    return Sample(
        rgb=np.clip(arr, 0.0, 4.0),
        source=filename,
        kind="dng",
        note=(f"rawpy ColorSpace.raw, wb={wb_mode}, hl={highlight_mode}, gamma=(1,1), "
              f"65535-normalised (raw white_level {white:.0f})"),
        bit_depth=16,
        wb_mode=wb_mode,
        highlight_mode=highlight_mode,
    )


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


def _decode_raster(data: bytes, filename: str) -> Sample:
    from PIL import Image, ImageCms

    raw_image = Image.open(io.BytesIO(data))
    icc_bytes = raw_image.info.get("icc_profile")
    note = "sRGB code -> linear light (Rec.709/D65); this is the camera RGB input"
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
            note = f"embedded ICC ({prof_tag}) -> sRGB -> linear light (Rec.709/D65); this is the camera RGB input"
        except Exception:
            image = raw_image.convert("RGB")
            note = "sRGB code -> linear light (Rec.709/D65; ICC conversion fallback); this is the camera RGB input"
    else:
        image = raw_image.convert("RGB")
    codes = np.asarray(image, np.float32) / 255.0
    linear = _srgb_to_linear(codes).astype(np.float32)
    return Sample(rgb=linear, source=filename, kind="srgb8", note=note, bit_depth=8)
