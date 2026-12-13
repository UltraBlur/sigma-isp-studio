"""M5 — fp L sensor baseline calibration and the camera acceptance hand-off.

The calibration is a 3x3 input matrix fitted from a chart pair (camera RAW/16-bit
+ the camera's own JPEG). These tests prove the fit recovers a known matrix, that
the residual table is honest, and that the preset round-trips into the Studio.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from core import colorspace
from fitter import calibrate_fpl as CAL, sampler

CHART = sampler.chart_linear()          # 24 patches, linear Rec.709


def _sensor_matrix() -> np.ndarray:
    # a plausible sensor -> 709 matrix (rows sum to 1, mild crosstalk)
    return np.array([[1.12, -0.09, -0.03],
                     [-0.06, 1.10, -0.04],
                     [0.01, -0.13, 1.12]])


def _chart_pair(noise: float = 0.0, seed: int = 3):
    """target = M · camera  ->  build the camera image that inverts it."""
    rng = np.random.default_rng(seed)
    M = _sensor_matrix()
    target = CHART                                    # the camera's own look, linear
    camera = np.linalg.solve(M, target.T).T           # so that M @ camera == target
    if noise:
        camera = camera + rng.normal(0, noise, camera.shape)
    return camera, M, target


def _image_from_patches(patches: np.ndarray, size: int = 24) -> np.ndarray:
    """A 6x4 chart image with 32-pixel cells and a 4-pixel border."""
    cell, border = size, 4
    height = border * 2 + 4 * cell
    width = border * 2 + 6 * cell
    image = np.zeros((height, width, 3), np.float64)
    for i, colour in enumerate(patches):
        row, col = divmod(i, 6)
        y = border + row * cell
        x = border + col * cell
        image[y:y + cell, x:x + cell] = np.clip(colour, 0, 4)
    return image


def test_default_grid_and_patch_means():
    camera, _, _ = _chart_pair()
    image = _image_from_patches(camera)
    boxes = CAL.default_grid((0, 0, image.shape[1], image.shape[0]))
    assert len(boxes) == 24
    means = CAL.patch_means(image, boxes)
    assert means.shape == (24, 3)
    # the inner 50 % of each cell is uniform, so the means are the patch colours
    assert np.abs(means - camera).max() < 1e-9


def test_fit_recovers_a_known_matrix():
    camera, M, target = _chart_pair()
    got = CAL.fit_sensor_matrix(camera, target)
    assert np.abs(got - M).max() < 1e-9
    assert np.allclose(got @ np.ones(3), np.ones(3), atol=1e-9)   # white preserved


def test_fit_without_the_white_constraint_still_fits():
    camera, M, target = _chart_pair()
    got = CAL.fit_sensor_matrix(camera, target, preserve_white=False)
    assert np.abs(CAL.apply_matrix(got, camera) - target).max() < 1e-9


def test_evaluate_reports_the_improvement():
    camera, _, target = _chart_pair()
    matrix = CAL.fit_sensor_matrix(camera, target)
    stats = CAL.evaluate(matrix, camera, np.clip(target, 0, 1))
    assert stats["after"]["de00_mean"] < 0.5
    assert stats["before"]["de00_mean"] > stats["after"]["de00_mean"]
    assert len(stats["after"]["patches"]) == 24
    assert stats["improvement"] > 0


def test_calibrate_end_to_end_on_a_synthetic_chart(tmp_path):
    camera, M, target = _chart_pair()
    camera_image = _image_from_patches(camera)
    # the camera's JPEG is the target rendered as Rec.709 Gamma 2.4 codes
    codes = colorspace.encode(np.clip(target, 0, 1), "gamma24")
    ref_image = _image_from_patches(codes)
    preset = CAL.calibrate(camera_image, ref_image, reference_encoding="gamma24",
                           roi=(0, 0, camera_image.shape[1], camera_image.shape[0]))
    assert np.asarray(preset["sensor_matrix"]).shape == (3, 3)
    assert np.abs(np.asarray(preset["sensor_matrix"]) - M).max() < 1e-6
    assert preset["stats"]["after"]["de00_mean"] < 0.5
    assert len(preset["boxes"]) == 24

    path = CAL.save_preset(preset, tmp_path / "fpl-l-calib.json")
    again = CAL.load_preset(path)
    assert np.allclose(np.asarray(again["sensor_matrix"]), np.asarray(preset["sensor_matrix"]))
    assert again["model"] == "Sigma fp L"


def test_calibrate_rejects_a_short_chart():
    camera, _, _ = _chart_pair()
    image = _image_from_patches(camera)
    with pytest.raises(ValueError):
        CAL.calibrate(image, image, boxes=CAL.default_grid((0, 0, 64, 64))[:12])


def test_load_preset_rejects_bad_matrices(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"sensor_matrix": [[1, 0, 0], [0, 1, 0]]}))
    with pytest.raises(ValueError):
        CAL.load_preset(bad)
    bad.write_text(json.dumps({"sensor_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, None]]}))
    with pytest.raises(ValueError):
        CAL.load_preset(bad)


def test_noise_is_reported_not_hidden():
    camera, M, target = _chart_pair(noise=0.02)
    matrix = CAL.fit_sensor_matrix(camera, target)
    stats = CAL.evaluate(matrix, camera, np.clip(target, 0, 1))
    assert 0.0 < stats["after"]["de00_mean"] < 8.0
    assert stats["after"]["de00_max"] >= stats["after"]["de00_mean"]


def test_read_pair_roundtrips_codes(tmp_path):
    """A float32 linear camera array + the same chart as 8-bit PNG."""
    from PIL import Image
    camera, _, target = _chart_pair()
    image = _image_from_patches(np.clip(camera, 0, 1))
    npy = tmp_path / "chart.npy"
    np.save(npy, image.astype(np.float32))
    codes = colorspace.encode(np.clip(target, 0, 1), "gamma24")
    reference = _image_from_patches(codes)
    png = tmp_path / "chart.png"
    Image.fromarray((reference * 255 + 0.5).astype(np.uint8)).save(png)

    cam, ref = CAL.read_pair(npy, png, reference_encoding="gamma24")
    assert cam.shape[:2] == ref.shape[:2]
    preset = CAL.calibrate(cam, ref, reference_encoding="linear",
                           roi=(0, 0, cam.shape[1], cam.shape[0]))
    assert preset["stats"]["after"]["de00_mean"] < 2.0     # 8-bit JPEG/PNG quantisation


def test_server_calibration_endpoint(tmp_path):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from fastapi.testclient import TestClient
    from server.app import app
    from PIL import Image

    camera, M, target = _chart_pair()
    image = _image_from_patches(np.clip(camera, 0, 1))
    cam_path = tmp_path / "cam.npy"
    np.save(cam_path, image.astype(np.float32))
    ref_path = tmp_path / "ref.png"
    codes = colorspace.encode(np.clip(target, 0, 1), "gamma24")
    Image.fromarray((_image_from_patches(codes) * 255 + 0.5).astype(np.uint8)).save(ref_path)

    client = TestClient(app)
    res = client.post("/api/calibrate?reference_encoding=gamma24",
                      files={"camera": ("cam.npy", cam_path.read_bytes(), "application/octet-stream"),
                             "reference": ("ref.png", ref_path.read_bytes(), "image/png")})
    assert res.status_code == 200
    preset = res.json()
    assert preset["reference_encoding"] == "gamma24"
    assert np.asarray(preset["sensor_matrix"]).shape == (3, 3)
    # 8-bit Gamma 2.4 code quantisation limits the floor (~2 ΔE00 in the shadow
    # patches); the float chart pair recovers the matrix exactly.
    assert preset["stats"]["after"]["de00_mean"] < 3.0
    identity = client.get("/api/calibrate/identity").json()
    assert np.allclose(np.asarray(identity["sensor_matrix"]), np.eye(3))
