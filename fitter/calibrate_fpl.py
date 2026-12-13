"""fp L sensor baseline calibration: a camera/DNG + camera-JPEG chart pair -> 3x3.

The camera's own JPEG is the ground truth for how the sensor should look after
its pipeline.  Pair the same 24-patch chart shot as DNG (white-balanced sensor
RGB) and as the camera's JPEG (Rec.709 / Gamma 2.4 code), and a 3x3 input matrix
falls out of a weighted least-squares fit:

    M · camera_rgb  ≈  decode_gamma24(jpeg_code)

The result is a *preset* the Studio applies before the ISP chain (``uCal`` in the
shader), so a fitted LUT rides on top of a sensor that already matches the
camera's own look.  Everything is reported: the matrix, the per-patch ΔE00
before and after, and the residual table, so a bad chart placement cannot pass
silently.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import colorspace, deltae, isp_numpy

CHART_PATCHES = 24
CHART_COLS, CHART_ROWS = 6, 4


@dataclass(frozen=True)
class Box:
    """A patch rectangle in pixel coordinates (inclusive origin, exclusive end)."""
    x: int
    y: int
    w: int
    h: int

    def as_dict(self) -> dict:
        return dict(x=self.x, y=self.y, w=self.w, h=self.h)

    @classmethod
    def from_any(cls, value) -> "Box":
        if isinstance(value, Box):
            return value
        if isinstance(value, dict):
            return cls(int(value["x"]), int(value["y"]), int(value["w"]), int(value["h"]))
        x, y, w, h = value
        return cls(int(x), int(y), int(w), int(h))


def default_grid(roi: tuple[int, int, int, int], cols: int = CHART_COLS,
                 rows: int = CHART_ROWS, inset: float = 0.25) -> list[Box]:
    """A regular cols x rows grid inside ``roi`` = (x, y, w, h).

    Each patch box keeps ``1 - 2*inset`` of its cell so the edges (and any chart
    border) never contaminate the mean.
    """
    x0, y0, width, height = roi
    if width <= 0 or height <= 0:
        raise ValueError("roi must have a positive size")
    cw, ch = width / cols, height / rows
    boxes = []
    for row in range(rows):
        for col in range(cols):
            bx = x0 + col * cw + cw * inset
            by = y0 + row * ch + ch * inset
            boxes.append(Box(int(round(bx)), int(round(by)),
                             max(1, int(round(cw * (1 - 2 * inset)))),
                             max(1, int(round(ch * (1 - 2 * inset))))))
    return boxes


def patch_means(image: np.ndarray, boxes) -> np.ndarray:
    """Mean colour of each box, shape (n, 3)."""
    image = np.asarray(image, np.float64)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("expected an H x W x 3 image")
    out = []
    for box in (Box.from_any(b) for b in boxes):
        y0, y1 = max(0, box.y), min(image.shape[0], box.y + box.h)
        x0, x1 = max(0, box.x), min(image.shape[1], box.x + box.w)
        if y1 <= y0 or x1 <= x0:
            raise ValueError(f"patch box {box.as_dict()} lies outside the image")
        out.append(image[y0:y1, x0:x1, :3].reshape(-1, 3).mean(axis=0))
    return np.stack(out)


def fit_sensor_matrix(camera: np.ndarray, target: np.ndarray, *,
                      preserve_white: bool = True, white_weight: float = 100.0) -> np.ndarray:
    """Least-squares 3x3 mapping camera RGB -> target linear Rec.709.

    ``preserve_white`` adds the constraint M · [1,1,1] = [1,1,1] with a high
    weight, so a neutral stays neutral and the matrix cannot shift the white
    point of an already-balanced sensor.
    """
    camera = np.asarray(camera, np.float64)
    target = np.asarray(target, np.float64)
    if camera.shape != target.shape or camera.ndim != 2 or camera.shape[1] != 3:
        raise ValueError("camera and target must both be N x 3")
    if len(camera) < 4:
        raise ValueError("at least four patches are needed to fit a 3x3")
    A = camera
    B = target
    if preserve_white:
        w = float(white_weight)
        A = np.vstack([A, w * np.ones((1, 3))])
        B = np.vstack([B, w * np.ones((1, 3))])
    sol, *_ = np.linalg.lstsq(A, B, rcond=None)      # column k solves A x = B[:, k]
    return sol.T                                      # so M @ c = target


def apply_matrix(matrix, rgb) -> np.ndarray:
    return np.asarray(rgb, np.float64) @ np.asarray(matrix, np.float64).T


def _stats(fit_linear: np.ndarray, target_linear: np.ndarray) -> dict:
    """ΔE00 between two **linear** Rec.709/D65 colours.

    The inputs are linear light, so they go through ``linear709_to_lab``; using
    ``lab709`` (which expects Gamma 2.4 codes) was the calibration bug: 0.18
    linear read as L* 13.42 instead of 49.50.
    """
    got = deltae.delta_e2000(isp_numpy.linear709_to_lab(fit_linear),
                             isp_numpy.linear709_to_lab(target_linear))
    return dict(de00_mean=float(got.mean()), de00_p95=float(np.percentile(got, 95)),
                de00_max=float(got.max()), patches=[round(float(v), 4) for v in got])


def evaluate(matrix, camera: np.ndarray, target: np.ndarray) -> dict:
    """ΔE00 before (no correction) and after the matrix, plus the residual table.

    ``camera`` and ``target`` are linear light.
    """
    before = _stats(np.clip(camera, 0, 1), target)
    after = _stats(np.clip(apply_matrix(matrix, camera), 0, 1), target)
    return dict(before=before, after=after,
                improvement=round(before["de00_mean"] - after["de00_mean"], 4))


# ------------------------------------------------------------------ the unit
REFERENCE_ENCODINGS = ("srgb", "gamma24", "linear")


def calibrate(camera_image: np.ndarray, reference, *,
              reference_encoding: str = "srgb",
              boxes=None, roi=None, preserve_white: bool = True) -> dict:
    """Camera RGB image + the camera's own reference -> the calibration preset.

    ``reference`` is either codes in ``reference_encoding`` or, with
    ``reference_encoding="linear"``, linear Rec.709 light.  The camera's JPEG is
    an sRGB-encoded image after its own rendering; a reference that is instead
    Gamma 2.4 code needs ``reference_encoding="gamma24"``.  The choice is
    explicit because decoding sRGB codes as Gamma 2.4 shifts every patch.

    Patch means are taken **in the linear domain** on both sides.
    """
    if reference_encoding not in REFERENCE_ENCODINGS:
        raise ValueError(f"unknown reference_encoding {reference_encoding!r}; "
                         f"expected one of {REFERENCE_ENCODINGS}")
    camera_image = np.asarray(camera_image, np.float64)
    reference = np.asarray(reference, np.float64)
    boxes = boxes or default_grid(roi or (0, 0, camera_image.shape[1], camera_image.shape[0]))
    if len(boxes) != CHART_PATCHES:
        raise ValueError(f"the chart is {CHART_PATCHES} patches, got {len(boxes)} boxes")
    if reference_encoding != "linear" and reference.max() > 1.5:   # accept 8-bit codes too
        reference = reference / 255.0
    reference_linear = reference if reference_encoding == "linear" else \
        colorspace.decode(reference, reference_encoding)
    cam_patches = patch_means(camera_image, boxes)
    target = patch_means(reference_linear, boxes)
    matrix = fit_sensor_matrix(cam_patches, target, preserve_white=preserve_white)
    stats = evaluate(matrix, cam_patches, target)
    return dict(model="Sigma fp L", sensor_matrix=matrix.tolist(),
                preserve_white=bool(preserve_white),
                reference_encoding=reference_encoding,
                boxes=[Box.from_any(b).as_dict() for b in boxes],
                patches=[{"camera": [round(float(v), 6) for v in c],
                          "target_linear": [round(float(v), 6) for v in t]}
                         for c, t in zip(cam_patches, target)],
                stats=stats,
                usage="uCal (input correction) in SIGMA ISP Studio; apply before the ISP chain")


def save_preset(preset: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(preset, indent=2) + "\n")
    return path


def load_preset(path) -> dict:
    data = json.loads(Path(path).read_text())
    matrix = np.asarray(data["sensor_matrix"], np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("a calibration preset needs a 3x3 sensor_matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("calibration matrix has non-finite entries")
    data["sensor_matrix"] = matrix.tolist()
    return data


def identity_preset() -> dict:
    return dict(model="Sigma fp L", sensor_matrix=np.eye(3).tolist(), preserve_white=True,
                stats=dict(before=None, after=None, improvement=0.0),
                usage="identity: the chain reads camera RGB untouched")


def read_pair(dng_path, jpg_path, *, reference_encoding: str = "srgb"
              ) -> tuple[np.ndarray, np.ndarray]:
    """Decode the chart pair to **linear** camera RGB and **linear** reference.

    The raster decoder already converts an embedded ICC profile to sRGB and
    linearises it, so its output is linear light; asking ``calibrate`` to decode
    it again (the old behaviour) applied the sRGB transfer twice.
    """
    from server import decode
    camera = decode.decode(Path(dng_path).read_bytes(), Path(dng_path).name).rgb.astype(np.float64)
    ref_sample = decode.decode(Path(jpg_path).read_bytes(), Path(jpg_path).name)
    reference = ref_sample.rgb.astype(np.float64)
    if reference_encoding == "gamma24":
        # the file is Gamma 2.4 code, not sRGB: recover codes and decode explicitly
        codes = np.clip(colorspace.encode(reference, "srgb"), 0.0, 1.0)
        reference = colorspace.decode(codes, "gamma24")
    return camera, reference


def calibrate_files(dng_path, jpg_path, *, reference_encoding: str = "srgb",
                    roi=None, boxes=None, out=None) -> dict:
    camera, reference = read_pair(dng_path, jpg_path, reference_encoding=reference_encoding)
    if camera.shape[:2] != reference.shape[:2]:
        raise ValueError("the DNG and the JPEG must have the same pixel size")
    preset = calibrate(camera, reference, reference_encoding="linear",
                       roi=roi, boxes=boxes)
    if out is not None:
        save_preset(preset, out)
    return preset
