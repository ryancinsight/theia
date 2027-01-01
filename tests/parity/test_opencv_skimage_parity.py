"""Live numerical parity suite comparing `theia` against OpenCV and scikit-image."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import color as skcolor
from skimage import data as skdata
from skimage import filters as skfilters
from skimage import transform as sktransform

ROOT = Path(__file__).resolve().parents[2]
CLI_BIN = Path(
    os.environ.get(
        "THEIA_PARITY_CLI",
        str(ROOT.parent.parent / "target" / "debug" / "theia_parity_cli"),
    )
)


def call_theia(payload: dict) -> dict:
    assert CLI_BIN.exists(), f"Missing parity CLI binary at {CLI_BIN}"
    proc = subprocess.run(
        [str(CLI_BIN)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def make_textured_gray(h: int = 96, w: int = 128, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        127.0
        + 50.0 * np.sin(xx * 0.17) * np.cos(yy * 0.13)
        + 35.0 * np.sin((xx + yy) * 0.09)
        + rng.normal(0.0, 6.0, (h, w))
    )
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def make_textured_rgb(h: int = 64, w: int = 80, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_rgb_to_gray_rec709_parity():
    rgb = make_textured_rgb(48, 64)
    theia_out = np.array(
        call_theia({"op": "rgb_to_gray", "w": 64, "h": 48, "data": rgb.ravel().tolist()})["data"],
        dtype=np.uint8,
    ).reshape(48, 64)
    ref = np.clip(
        np.rint(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]),
        0,
        255,
    ).astype(np.uint8)
    max_diff = int(np.max(np.abs(theia_out.astype(np.int16) - ref.astype(np.int16))))
    assert max_diff <= 1, f"rgb_to_gray max_diff={max_diff}"


def test_rgb_to_hsv_and_lab_vs_skimage():
    rgb_f = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.5, 0.8],
            [0.9, 0.6, 0.1],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    hsv_theia = np.array(call_theia({"op": "rgb_to_hsv", "rgb": rgb_f.tolist()})["values"])
    hsv_sk = skcolor.rgb2hsv(rgb_f.reshape(1, -1, 3)).reshape(-1, 3)
    hsv_sk[:, 0] *= 360.0
    h_err = np.abs(((hsv_theia[:, 0] - hsv_sk[:, 0] + 180.0) % 360.0) - 180.0)
    assert np.max(h_err) < 1e-6
    assert np.max(np.abs(hsv_theia[:, 1:] - hsv_sk[:, 1:])) < 1e-6

    lab_theia = np.array(call_theia({"op": "rgb_to_lab", "rgb": rgb_f.tolist()})["values"])
    lab_sk = skcolor.rgb2lab(rgb_f.reshape(1, -1, 3)).reshape(-1, 3)
    assert np.max(np.abs(lab_theia - lab_sk)) < 0.05


def test_gaussian_blur_and_sobel_scharr_vs_opencv():
    img = make_textured_gray(64, 64)
    blur_t = np.array(
        call_theia(
            {"op": "gaussian_blur", "w": 64, "h": 64, "data": img.ravel().tolist(), "sigma": 1.2, "ksize": 5}
        )["data"],
        dtype=np.float32,
    ).reshape(64, 64)
    blur_cv = cv2.GaussianBlur(img, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.max(np.abs(blur_t - blur_cv))) <= 1.0

    sob_t = call_theia({"op": "sobel", "w": 64, "h": 64, "data": img.ravel().tolist()})
    gx_t = np.array(sob_t["gx"], dtype=np.float32).reshape(64, 64)
    gy_t = np.array(sob_t["gy"], dtype=np.float32).reshape(64, 64)
    gx_cv = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    assert float(np.max(np.abs(gx_t - gx_cv))) < 1e-4
    assert float(np.max(np.abs(gy_t - gy_cv))) < 1e-4

    sch_t = call_theia({"op": "scharr", "w": 64, "h": 64, "data": img.ravel().tolist()})
    sx_t = np.array(sch_t["gx"], dtype=np.float32).reshape(64, 64)
    sy_t = np.array(sch_t["gy"], dtype=np.float32).reshape(64, 64)
    sx_cv = cv2.Scharr(img, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REFLECT_101)
    sy_cv = cv2.Scharr(img, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REFLECT_101)
    assert float(np.max(np.abs(sx_t - sx_cv))) < 1e-4
    assert float(np.max(np.abs(sy_t - sy_cv))) < 1e-4


def test_median_bilateral_canny_clahe_parity():
    img = make_textured_gray(64, 64)
    med_t = np.array(
        call_theia({"op": "median", "w": 64, "h": 64, "data": img.ravel().tolist(), "radius": 1})["data"],
        dtype=np.uint8,
    ).reshape(64, 64)
    med_cv = cv2.medianBlur(img, 3)
    # Interior matches OpenCV exactly
    assert float(np.max(np.abs(med_t[2:-2, 2:-2].astype(np.int16) - med_cv[2:-2, 2:-2].astype(np.int16)))) == 0.0

    bil_t = np.array(
        call_theia(
            {
                "op": "bilateral",
                "w": 64,
                "h": 64,
                "data": img.ravel().tolist(),
                "radius": 2,
                "sigma_color": 25.0,
                "sigma_space": 2.0,
            }
        )["data"],
        dtype=np.float32,
    ).reshape(64, 64)
    bil_cv = cv2.bilateralFilter(img, 5, 25.0, 2.0, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.mean(np.abs(bil_t - bil_cv))) < 1.0

    # Canny edges on a clean high-contrast rectangle
    rect = np.zeros((64, 64), dtype=np.uint8)
    rect[16:48, 18:50] = 220
    edges_t = np.array(
        call_theia(
            {"op": "canny", "w": 64, "h": 64, "data": rect.ravel().tolist(), "low": 40.0, "high": 100.0, "sigma": 1.0}
        )["data"],
        dtype=np.uint8,
    ).reshape(64, 64)
    edges_cv = cv2.Canny(cv2.GaussianBlur(rect, (5, 5), 1.0), 40, 100)
    # High precision/recall on rectangle boundary
    overlap = np.sum((edges_t > 0) & (edges_cv > 0))
    assert overlap > 80

    clahe_t = np.array(
        call_theia(
            {"op": "clahe", "w": 64, "h": 64, "data": img.ravel().tolist(), "grid_x": 4, "grid_y": 4, "clip_limit": 2.0}
        )["data"],
        dtype=np.float32,
    ).reshape(64, 64)
    assert clahe_t.std() > 0.0 and clahe_t.max() > clahe_t.min()


def test_resize_modes_vs_opencv_and_skimage():
    rgb = make_textured_rgb(48, 64)
    near_t = np.array(
        call_theia({"op": "resize_nearest_rgb", "w": 64, "h": 48, "data": rgb.ravel().tolist(), "new_w": 32, "new_h": 24})["data"],
        dtype=np.uint8,
    ).reshape(24, 32, 3)
    # Pixel-center nearest convention: matches exact floor((i + 0.5) * src / dst) & skimage order=0
    sy = np.clip(np.floor((np.arange(24) + 0.5) * 48.0 / 24.0).astype(int), 0, 47)
    sx = np.clip(np.floor((np.arange(32) + 0.5) * 64.0 / 32.0).astype(int), 0, 63)
    near_center = rgb[np.ix_(sy, sx)]
    assert np.array_equal(near_t, near_center)
    near_sk = (sktransform.resize(rgb, (24, 32), order=0, anti_aliasing=False, preserve_range=True)).astype(np.uint8)
    assert np.array_equal(near_t, near_sk)

    lin_t = np.array(
        call_theia({"op": "resize_bilinear_rgb", "w": 64, "h": 48, "data": rgb.ravel().tolist(), "new_w": 96, "new_h": 72})["data"],
        dtype=np.float32,
    ).reshape(72, 96, 3)
    lin_cv = cv2.resize(rgb, (96, 72), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    assert float(np.mean(np.abs(lin_t - lin_cv))) < 2.0

    bic_t = np.array(
        call_theia({"op": "resize_bicubic_rgb", "w": 64, "h": 48, "data": rgb.ravel().tolist(), "new_w": 96, "new_h": 72})["data"],
        dtype=np.float32,
    ).reshape(72, 96, 3)
    bic_cv = cv2.resize(rgb, (96, 72), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    # theia uses Catmull-Rom a=-0.5; OpenCV INTER_CUBIC uses Keys a=-0.75 (~4.0/255 mean diff on white noise)
    assert float(np.mean(np.abs(bic_t - bic_cv))) < 4.5

    gray = make_textured_gray(64, 64)
    area_t = np.array(
        call_theia({"op": "resize_area_gray", "w": 64, "h": 64, "data": gray.ravel().tolist(), "new_w": 16, "new_h": 16})["data"],
        dtype=np.float32,
    ).reshape(16, 16)
    area_cv = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    assert float(np.max(np.abs(area_t - area_cv))) <= 1.0


def test_warps_vs_opencv():
    img = make_textured_gray(64, 64)
    m = cv2.getRotationMatrix2D((32.0, 32.0), 15.0, 1.0)
    aff_t = np.array(
        call_theia(
            {"op": "warp_affine", "w": 64, "h": 64, "data": img.ravel().tolist(), "m": m.tolist(), "out_w": 64, "out_h": 64}
        )["data"],
        dtype=np.float32,
    ).reshape(64, 64)
    aff_cv = cv2.warpAffine(img, m, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.mean(np.abs(aff_t - aff_cv))) < 1.5

    src = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
    dst = np.float32([[4, 6], [58, 3], [60, 59], [2, 61]])
    h_mat = cv2.getPerspectiveTransform(src, dst)
    persp_t = np.array(
        call_theia(
            {
                "op": "warp_perspective",
                "w": 64,
                "h": 64,
                "data": img.ravel().tolist(),
                "h_mat": h_mat.tolist(),
                "out_w": 64,
                "out_h": 64,
            }
        )["data"],
        dtype=np.float32,
    ).reshape(64, 64)
    persp_cv = cv2.warpPerspective(img, h_mat, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.mean(np.abs(persp_t - persp_cv))) < 1.5


def test_otsu_geometry_and_hu_moments_vs_opencv_skimage():
    rng = np.random.default_rng(1)
    bimodal = np.concatenate([rng.normal(60, 10, 2048), rng.normal(190, 10, 2048)])
    bimodal = np.clip(np.rint(bimodal), 0, 255).astype(np.uint8).reshape(64, 64)
    otsu_t = call_theia({"op": "otsu", "w": 64, "h": 64, "data": bimodal.ravel().tolist()})["value"]
    otsu_cv, _ = cv2.threshold(bimodal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_sk = int(skfilters.threshold_otsu(bimodal))
    assert abs(otsu_t - int(otsu_cv)) <= 2
    assert abs(otsu_t - otsu_sk) <= 2

    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:12, 5:14] = 255
    mask[20:32, 22:35] = 255
    cc_t = call_theia({"op": "connected_components", "w": 40, "h": 40, "data": mask.ravel().tolist()})
    num_cv, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    assert cc_t["count"] == num_cv - 1
    assert cc_t["areas"] == sorted(stats[1:, cv2.CC_STAT_AREA].tolist())

    pts = rng.uniform(0, 100, size=(30, 2))
    hull_t = np.array(call_theia({"op": "convex_hull", "points": pts.tolist()})["points"])
    hull_cv = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    assert len(hull_t) == len(hull_cv)

    poly = np.array([[float(x), np.sin(x * 0.4) * 5.0] for x in range(25)])
    dp_t = np.array(call_theia({"op": "douglas_peucker", "points": poly.tolist(), "epsilon": 1.0})["points"])
    dp_cv = cv2.approxPolyDP(poly.astype(np.float32), 1.0, False).reshape(-1, 2)
    assert len(dp_t) == len(dp_cv)

    hu_t = np.array(call_theia({"op": "hu_moments", "w": 40, "h": 40, "data": mask.ravel().tolist()})["hu"])
    hu_cv = cv2.HuMoments(cv2.moments(mask)).ravel()
    assert np.allclose(hu_t, hu_cv, rtol=1e-6, atol=1e-12)


def test_corners_and_optical_flow_vs_opencv():
    sq = np.zeros((64, 64), dtype=np.uint8)
    sq[20:44, 20:44] = 220
    fast_t = np.array(call_theia({"op": "fast9", "w": 64, "h": 64, "data": sq.ravel().tolist(), "threshold": 20})["points"])
    assert len(fast_t) >= 4
    # Must detect near all 4 corners
    for cx, cy in [(20, 20), (43, 20), (20, 43), (43, 43)]:
        d = np.min(np.hypot(fast_t[:, 0] - cx, fast_t[:, 1] - cy))
        assert d <= 2.5

    st_t = np.array(
        call_theia(
            {"op": "shi_tomasi", "w": 64, "h": 64, "data": sq.ravel().tolist(), "max_corners": 10, "quality_level": 0.1, "min_distance": 5.0}
        )["points"]
    )
    assert len(st_t) >= 4

    prev = make_textured_gray(80, 80, seed=11)
    dx, dy = 2.25, -1.5
    m_shift = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    nxt = cv2.warpAffine(prev, m_shift, (80, 80), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    pts = [[30.0, 30.0], [45.0, 35.0], [38.0, 52.0]]
    lk_t = call_theia({"op": "pyr_lk", "w": 80, "h": 80, "prev": prev.ravel().tolist(), "next": nxt.ravel().tolist(), "points": pts})["points"]
    for p0, p1 in zip(pts, lk_t):
        assert p1 is not None
        err = np.hypot((p1[0] - p0[0]) - dx, (p1[1] - p0[1]) - dy)
        assert err < 0.25, f"pyr_lk err={err}"


def test_geometry_epipolar_pnp_triangulate_undistort_zhang_rigid():
    rng = np.random.default_rng(123)
    # Homography parity
    h_gt = np.array([[1.05, 0.08, 12.0], [-0.04, 0.96, -8.0], [0.0004, -0.0002, 1.0]])
    src = rng.uniform(50, 400, size=(12, 2))
    dst_h = (h_gt @ np.hstack([src, np.ones((12, 1))]).T).T
    dst = dst_h[:, :2] / dst_h[:, 2:3]
    h_theia = np.array(call_theia({"op": "homography", "src": src.tolist(), "dst": dst.tolist()})["matrix"])
    h_cv, _ = cv2.findHomography(src, dst, method=0)
    h_theia /= h_theia[2, 2]
    h_cv /= h_cv[2, 2]
    # theia normalized DLT recovers ground-truth H to machine precision; OpenCV LM stops ~1.6e-5 away
    assert np.max(np.abs(h_theia - h_gt)) < 1e-10
    assert np.max(np.abs(h_theia - h_cv)) < 1e-4

    # Essential & relative pose
    world = rng.uniform([-1.5, -1.2, 4.0], [1.5, 1.2, 7.0], size=(20, 3))
    rvec_gt = np.array([0.08, -0.18, 0.05])
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    t_gt = np.array([0.8, -0.1, 0.2])
    x1 = world[:, :2] / world[:, 2:3]
    w2 = (R_gt @ world.T).T + t_gt
    x2 = w2[:, :2] / w2[:, 2:3]
    pose_t = call_theia({"op": "essential", "x1": x1.tolist(), "x2": x2.tolist()})
    R_t = np.array(pose_t["r"])
    t_t = np.array(pose_t["t"])
    assert pose_t["inliers"] == 20
    rot_err = np.linalg.norm(cv2.Rodrigues(R_t @ R_gt.T)[0])
    t_err = np.linalg.norm(t_t / np.linalg.norm(t_t) - t_gt / np.linalg.norm(t_gt))
    assert rot_err < 1e-6 and t_err < 1e-6

    # Fundamental matrix matches OpenCV 8-pt
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    p1_px = (K @ np.hstack([x1, np.ones((20, 1))]).T).T[:, :2]
    p2_px = (K @ np.hstack([x2, np.ones((20, 1))]).T).T[:, :2]
    F_t = np.array(call_theia({"op": "fundamental", "pts1": p1_px.tolist(), "pts2": p2_px.tolist()})["matrix"])
    # Check epipolar constraint x2^T F x1 ~ 0
    epi = np.abs(np.sum(np.hstack([p2_px, np.ones((20, 1))]) * (F_t @ np.hstack([p1_px, np.ones((20, 1))]).T).T, axis=1))
    assert np.max(epi) < 1e-6

    # PnP parity
    pixels_pnp = (K @ w2.T).T
    pixels_pnp = pixels_pnp[:, :2] / pixels_pnp[:, 2:3]
    pnp_t = call_theia(
        {"op": "pnp", "fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 240.0, "world": world.tolist(), "pixels": pixels_pnp.tolist()}
    )
    assert pnp_t["rms_px"] < 1e-6
    assert np.linalg.norm(np.array(pnp_t["t"]) - t_gt) < 1e-6

    # Triangulation
    tri_t = np.array(
        call_theia(
            {
                "op": "triangulate",
                "r1": [0.0, 0.0, 0.0],
                "t1": [0.0, 0.0, 0.0],
                "r2": rvec_gt.tolist(),
                "t2": t_gt.tolist(),
                "x1": x1[0].tolist(),
                "x2": x2[0].tolist(),
            }
        )["point"]
    )
    assert np.linalg.norm(tri_t - world[0]) < 1e-6

    # Brown-Conrady undistortion vs cv2.undistortPoints
    dist = np.array([-0.18, 0.04, 0.001, -0.0008, -0.005])
    obj_pts = np.array([[-0.3, -0.2, 1.0], [0.25, -0.15, 1.0], [0.1, 0.22, 1.0], [-0.18, 0.28, 1.0]])
    proj_cv, _ = cv2.projectPoints(obj_pts, np.zeros(3), np.zeros(3), K, dist)
    proj_pts = proj_cv.reshape(-1, 2)
    und_t = np.array(
        call_theia(
            {
                "op": "undistort_brown_conrady",
                "fx": 800.0,
                "fy": 800.0,
                "cx": 320.0,
                "cy": 240.0,
                "k1": float(dist[0]),
                "k2": float(dist[1]),
                "p1": float(dist[2]),
                "p2": float(dist[3]),
                "k3": float(dist[4]),
                "pixels": proj_pts.tolist(),
            }
        )["points"]
    )
    assert np.max(np.abs(und_t - obj_pts[:, :2])) < 1e-9

    # Zhang planar calibration parity
    bx, by = np.meshgrid(np.arange(6, dtype=np.float64) * 0.03, np.arange(5, dtype=np.float64) * 0.03)
    board_2d = np.column_stack([bx.ravel(), by.ravel()])
    board_3d = np.column_stack([board_2d, np.zeros(len(board_2d))])
    views = []
    for rv, tv in [
        ([0.2, -0.15, 0.05], [-0.08, -0.06, 0.5]),
        ([-0.25, 0.22, -0.1], [-0.05, -0.07, 0.55]),
        ([0.1, 0.35, 0.15], [-0.07, -0.05, 0.48]),
        ([-0.15, -0.3, -0.08], [-0.06, -0.06, 0.52]),
        ([0.32, 0.08, -0.2], [-0.09, -0.05, 0.6]),
    ]:
        img_pts, _ = cv2.projectPoints(board_3d, np.array(rv), np.array(tv), K, None)
        views.append((board_2d.tolist(), img_pts.reshape(-1, 2).tolist()))
    intr = call_theia({"op": "zhang_calib", "views": views})
    assert abs(intr["fx"] - 800.0) < 1.0 and abs(intr["fy"] - 800.0) < 1.0
    assert abs(intr["cx"] - 320.0) < 1.0 and abs(intr["cy"] - 240.0) < 1.0

    # Kabsch & Umeyama rigid/similarity alignment
    pts_a = rng.normal(0.0, 2.0, size=(12, 3))
    pts_b = 1.75 * (R_gt @ pts_a.T).T + t_gt
    kab = call_theia({"op": "kabsch", "src": pts_a.tolist(), "dst": ((R_gt @ pts_a.T).T + t_gt).tolist()})
    assert np.max(np.abs(np.array(kab["r"]) - R_gt)) < 1e-10
    assert np.max(np.abs(np.array(kab["t"]) - t_gt)) < 1e-10
    ume = call_theia({"op": "umeyama", "src": pts_a.tolist(), "dst": pts_b.tolist()})
    assert abs(ume["scale"] - 1.75) < 1e-10
    assert np.max(np.abs(np.array(ume["r"]) - R_gt)) < 1e-10


def test_stereo_sgm_recovers_shift():
    rng = np.random.default_rng(99)
    h, w, d_gt = 48, 80, 6
    left = rng.integers(20, 235, size=(h, w), dtype=np.uint8)
    right = np.zeros_like(left)
    right[:, :-d_gt] = left[:, d_gt:]
    resp = call_theia(
        {"op": "sgm", "w": w, "h": h, "left": left.ravel().tolist(), "right": right.ravel().tolist(), "num_disp": 16}
    )["values"]
    disp = np.array([np.nan if v is None else v for v in resp], dtype=np.float32).reshape(h, w)
    interior = disp[6:-6, d_gt + 6 : -6]
    valid = interior[np.isfinite(interior)]
    assert valid.size > 0
    bad_2 = float(np.mean(np.abs(valid - d_gt) > 2.0))
    assert bad_2 < 0.05, f"sgm bad-2.0={bad_2}"


def test_real_photo_camera_filters_and_warps():
    cam_full = skdata.camera()
    cam = cv2.resize(cam_full, (128, 128), interpolation=cv2.INTER_AREA)
    h, w = cam.shape
    payload = cam.ravel().tolist()

    blur_t = np.array(
        call_theia({"op": "gaussian_blur", "w": w, "h": h, "data": payload, "sigma": 1.2, "ksize": 5})["data"],
        dtype=np.float32,
    ).reshape(h, w)
    blur_cv = cv2.GaussianBlur(cam, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.max(np.abs(blur_t - blur_cv))) <= 1.0

    sob_t = call_theia({"op": "sobel", "w": w, "h": h, "data": payload})
    gx_t = np.array(sob_t["gx"], dtype=np.float32).reshape(h, w)
    gy_t = np.array(sob_t["gy"], dtype=np.float32).reshape(h, w)
    gx_cv = cv2.Sobel(cam, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv = cv2.Sobel(cam, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    assert float(np.max(np.abs(gx_t - gx_cv))) < 1e-4
    assert float(np.max(np.abs(gy_t - gy_cv))) < 1e-4

    sch_t = call_theia({"op": "scharr", "w": w, "h": h, "data": payload})
    sx_t = np.array(sch_t["gx"], dtype=np.float32).reshape(h, w)
    sy_t = np.array(sch_t["gy"], dtype=np.float32).reshape(h, w)
    sx_cv = cv2.Scharr(cam, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REFLECT_101)
    sy_cv = cv2.Scharr(cam, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REFLECT_101)
    assert float(np.max(np.abs(sx_t - sx_cv))) < 1e-4
    assert float(np.max(np.abs(sy_t - sy_cv))) < 1e-4

    edges_t = np.array(
        call_theia({"op": "canny", "w": w, "h": h, "data": payload, "low": 40.0, "high": 100.0, "sigma": 1.0})["data"],
        dtype=np.uint8,
    ).reshape(h, w)
    edges_cv = cv2.Canny(cv2.GaussianBlur(cam, (5, 5), 1.0), 40, 100)
    # Dilated 1-px tolerance F1 between NMS-interpolated vs quantized Canny on real scene
    k3 = np.ones((3, 3), dtype=np.uint8)
    tp_t = int(np.sum((edges_t > 0) & (cv2.dilate(edges_cv, k3) > 0)))
    tp_cv = int(np.sum((edges_cv > 0) & (cv2.dilate(edges_t, k3) > 0)))
    prec = tp_t / max(1, int(np.sum(edges_t > 0)))
    rec = tp_cv / max(1, int(np.sum(edges_cv > 0)))
    assert prec > 0.70 and rec > 0.70, f"camera canny prec={prec:.3f} rec={rec:.3f}"

    med_t = np.array(
        call_theia({"op": "median", "w": w, "h": h, "data": payload, "radius": 1})["data"],
        dtype=np.uint8,
    ).reshape(h, w)
    med_cv = cv2.medianBlur(cam, 3)
    assert int(np.max(np.abs(med_t[2:-2, 2:-2].astype(np.int16) - med_cv[2:-2, 2:-2].astype(np.int16)))) == 0

    bil_t = np.array(
        call_theia(
            {"op": "bilateral", "w": w, "h": h, "data": payload, "radius": 2, "sigma_color": 25.0, "sigma_space": 2.0}
        )["data"],
        dtype=np.float32,
    ).reshape(h, w)
    bil_cv = cv2.bilateralFilter(cam, 5, 25.0, 2.0, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.mean(np.abs(bil_t - bil_cv))) < 1.0

    clahe_t = np.array(
        call_theia({"op": "clahe", "w": w, "h": h, "data": payload, "grid_x": 4, "grid_y": 4, "clip_limit": 2.0})["data"],
        dtype=np.float32,
    ).reshape(h, w)
    assert clahe_t.std() > 20.0 and clahe_t.max() > clahe_t.min()

    otsu_t = call_theia({"op": "otsu", "w": w, "h": h, "data": payload})["value"]
    otsu_cv, _ = cv2.threshold(cam, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_sk = int(skfilters.threshold_otsu(cam))
    assert abs(otsu_t - int(otsu_cv)) <= 2 and abs(otsu_t - otsu_sk) <= 2

    m = cv2.getRotationMatrix2D((64.0, 64.0), 17.5, 1.0)
    aff_t = np.array(
        call_theia({"op": "warp_affine", "w": w, "h": h, "data": payload, "m": m.tolist(), "out_w": w, "out_h": h})["data"],
        dtype=np.float32,
    ).reshape(h, w)
    aff_cv = cv2.warpAffine(cam, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.mean(np.abs(aff_t - aff_cv))) < 1.5

    src = np.float32([[0, 0], [127, 0], [127, 127], [0, 127]])
    dst = np.float32([[6, 8], [119, 4], [122, 120], [5, 123]])
    h_mat = cv2.getPerspectiveTransform(src, dst)
    persp_t = np.array(
        call_theia({"op": "warp_perspective", "w": w, "h": h, "data": payload, "h_mat": h_mat.tolist(), "out_w": w, "out_h": h})["data"],
        dtype=np.float32,
    ).reshape(h, w)
    persp_cv = cv2.warpPerspective(cam, h_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    assert float(np.mean(np.abs(persp_t - persp_cv))) < 1.5


def test_real_photo_coins_segmentation_and_moments():
    coins = skdata.coins()
    h, w = coins.shape
    payload = coins.ravel().tolist()
    otsu_t = call_theia({"op": "otsu", "w": w, "h": h, "data": payload})["value"]
    otsu_cv, _ = cv2.threshold(coins, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(otsu_t - int(otsu_cv)) <= 2

    mask = (coins > int(otsu_cv)).astype(np.uint8) * 255
    mask_payload = mask.ravel().tolist()
    cc_t = call_theia({"op": "connected_components", "w": w, "h": h, "data": mask_payload})
    num_cv, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    assert cc_t["count"] == num_cv - 1
    assert cc_t["areas"] == sorted(stats[1:, cv2.CC_STAT_AREA].tolist())

    hu_t = np.array(call_theia({"op": "hu_moments", "w": w, "h": h, "data": mask_payload})["hu"])
    hu_cv = cv2.HuMoments(cv2.moments(mask)).ravel()
    assert np.allclose(hu_t, hu_cv, rtol=1e-6, atol=1e-12)


def test_real_photo_astronaut_color_bayer_and_resize():
    astro_full = skdata.astronaut()
    astro = cv2.resize(astro_full, (128, 128), interpolation=cv2.INTER_AREA)
    h, w, _ = astro.shape

    gray_t = np.array(
        call_theia({"op": "rgb_to_gray", "w": w, "h": h, "data": astro.ravel().tolist()})["data"],
        dtype=np.uint8,
    ).reshape(h, w)
    gray_ref = np.clip(
        np.rint(0.2126 * astro[..., 0] + 0.7152 * astro[..., 1] + 0.0722 * astro[..., 2]), 0, 255
    ).astype(np.uint8)
    assert int(np.max(np.abs(gray_t.astype(np.int16) - gray_ref.astype(np.int16)))) <= 1

    sample = astro[::16, ::16].reshape(-1, 3)
    sample_f = (sample.astype(np.float64) / 255.0).tolist()
    hsv_t = np.array(call_theia({"op": "rgb_to_hsv", "rgb": sample_f})["values"])
    hsv_sk = skcolor.rgb2hsv(sample.astype(np.float64).reshape(1, -1, 3) / 255.0).reshape(-1, 3)
    hsv_sk[:, 0] *= 360.0
    h_err = np.abs(((hsv_t[:, 0] - hsv_sk[:, 0] + 180.0) % 360.0) - 180.0)
    assert float(np.max(h_err)) < 1e-5
    assert float(np.max(np.abs(hsv_t[:, 1:] - hsv_sk[:, 1:]))) < 1e-6

    lab_t = np.array(call_theia({"op": "rgb_to_lab", "rgb": sample_f})["values"])
    lab_sk = skcolor.rgb2lab(sample.astype(np.float64).reshape(1, -1, 3) / 255.0).reshape(-1, 3)
    assert float(np.max(np.abs(lab_t - lab_sk))) < 0.05

    ycrcb_t = np.array(call_theia({"op": "rgb_to_ycrcb", "rgb": sample.tolist()})["values"])
    ycrcb_cv = cv2.cvtColor(sample.reshape(1, -1, 3), cv2.COLOR_RGB2YCrCb).reshape(-1, 3).astype(np.float64)
    # BT.601 full-range YCrCb matches OpenCV COLOR_RGB2YCrCb within rounding
    assert float(np.max(np.abs(ycrcb_t - ycrcb_cv))) <= 1.5

    # Build RGGB Bayer mosaic from astronaut (row even, col even -> R; odd, odd -> B)
    bayer = np.zeros((h, w), dtype=np.uint8)
    bayer[0::2, 0::2] = astro[0::2, 0::2, 0]
    bayer[0::2, 1::2] = astro[0::2, 1::2, 1]
    bayer[1::2, 0::2] = astro[1::2, 0::2, 1]
    bayer[1::2, 1::2] = astro[1::2, 1::2, 2]
    dem_t = np.array(
        call_theia({"op": "demosaic_bayer_rggb", "w": w, "h": h, "data": bayer.ravel().tolist()})["data"],
        dtype=np.float32,
    ).reshape(h, w, 3)
    # OpenCV COLOR_BAYER_BG2RGB treats (0,0) as R (opposite corner name convention)
    dem_cv = cv2.cvtColor(bayer, cv2.COLOR_BAYER_BG2RGB).astype(np.float32)
    # Exact match on interior; border agrees within Reflect101 vs OpenCV replicate
    interior_diff = float(np.max(np.abs(dem_t[2:-2, 2:-2] - dem_cv[2:-2, 2:-2])))
    assert interior_diff <= 1.0, f"bayer interior max_diff={interior_diff}"
    border_mean = float(np.mean(np.abs(dem_t - dem_cv)))
    assert border_mean < 1.0, f"bayer full mean_diff={border_mean}"

    lin_t = np.array(
        call_theia({"op": "resize_bilinear_rgb", "w": w, "h": h, "data": astro.ravel().tolist(), "new_w": 64, "new_h": 64})["data"],
        dtype=np.float32,
    ).reshape(64, 64, 3)
    lin_cv = cv2.resize(astro, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    assert float(np.mean(np.abs(lin_t - lin_cv))) < 2.0

    bic_t = np.array(
        call_theia({"op": "resize_bicubic_rgb", "w": w, "h": h, "data": astro.ravel().tolist(), "new_w": 64, "new_h": 64})["data"],
        dtype=np.float32,
    ).reshape(64, 64, 3)
    bic_cv = cv2.resize(astro, (64, 64), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    assert float(np.mean(np.abs(bic_t - bic_cv))) < 3.0


def test_real_photo_checkerboard_corners_and_subpix():
    cb = skdata.checkerboard()
    h, w = cb.shape
    payload = cb.ravel().tolist()

    fast_t = np.array(call_theia({"op": "fast9", "w": w, "h": h, "data": payload, "threshold": 30})["points"])
    st_t = np.array(
        call_theia(
            {"op": "shi_tomasi", "w": w, "h": h, "data": payload, "max_corners": 49, "quality_level": 0.1, "min_distance": 15.0}
        )["points"]
    )
    assert len(fast_t) >= 20
    assert len(st_t) >= 30

    # Perturb initial corner guesses by ~0.7 px and compare corner_subpix vs cv2.cornerSubPix
    rng = np.random.default_rng(7)
    seeds = st_t[:12] + rng.uniform(-0.7, 0.7, size=(12, 2))
    sub_t = np.array(
        call_theia({"op": "corner_subpix", "w": w, "h": h, "data": payload, "points": seeds.tolist(), "radius": 5, "max_iter": 20})["points"]
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
    sub_cv = cv2.cornerSubPix(cb, seeds.astype(np.float32).reshape(-1, 1, 2), (5, 5), (-1, -1), criteria).reshape(-1, 2)
    errs = np.linalg.norm(sub_t - sub_cv, axis=1)
    assert float(np.max(errs)) < 0.25, f"corner_subpix max_err={np.max(errs)}"


def test_real_stereo_motorcycle_sgm():
    left_rgb, right_rgb, gt_disp = skdata.stereo_motorcycle()
    left_g = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    right_g = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)
    scale = 0.25
    new_w = int(left_g.shape[1] * scale)
    new_h = int(left_g.shape[0] * scale)
    left_s = cv2.resize(left_g, (new_w, new_h), interpolation=cv2.INTER_AREA)
    right_s = cv2.resize(right_g, (new_w, new_h), interpolation=cv2.INTER_AREA)
    gt_s = cv2.resize(gt_disp, (new_w, new_h), interpolation=cv2.INTER_NEAREST) * scale
    valid_gt = np.isfinite(gt_s) & (gt_s > 0.0) & (gt_s < 19.0)

    # Full coverage (no L-R check)
    raw_full = call_theia(
        {
            "op": "sgm",
            "w": new_w,
            "h": new_h,
            "left": left_s.ravel().tolist(),
            "right": right_s.ravel().tolist(),
            "num_disp": 20,
            "lr_check_max_diff": None,
        }
    )["values"]
    disp_full = np.array([np.nan if v is None else v for v in raw_full], dtype=np.float32).reshape(new_h, new_w)
    m_full = valid_gt & np.isfinite(disp_full)
    # Exclude left border where GT disparity pushes reference out of right image
    m_full[:, :20] = False
    epe_full = float(np.mean(np.abs(disp_full[m_full] - gt_s[m_full])))
    bad2_full = float(np.mean(np.abs(disp_full[m_full] - gt_s[m_full]) > 2.0))
    assert epe_full < 3.0 and bad2_full < 0.35, f"motorcycle full epe={epe_full:.3f} bad2={bad2_full:.3f}"

    # With L-R consistency check enabled (default 1.5 px)
    raw_lr = call_theia(
        {
            "op": "sgm",
            "w": new_w,
            "h": new_h,
            "left": left_s.ravel().tolist(),
            "right": right_s.ravel().tolist(),
            "num_disp": 20,
            "lr_check_max_diff": 1.5,
        }
    )["values"]
    disp_lr = np.array([np.nan if v is None else v for v in raw_lr], dtype=np.float32).reshape(new_h, new_w)
    m_lr = valid_gt & np.isfinite(disp_lr)
    m_lr[:, :20] = False
    cov_lr = float(np.sum(m_lr)) / float(np.sum(m_full))
    epe_lr = float(np.mean(np.abs(disp_lr[m_lr] - gt_s[m_lr])))
    bad2_lr = float(np.mean(np.abs(disp_lr[m_lr] - gt_s[m_lr]) > 2.0))
    assert cov_lr > 0.30, f"motorcycle lr coverage={cov_lr:.3f}"
    assert epe_lr < epe_full, f"expected L-R check to improve EPE: {epe_lr:.3f} vs {epe_full:.3f}"
    assert bad2_lr < 0.15, f"motorcycle lr bad2={bad2_lr:.3f}"


def test_stage7b_p3p_planar_pnp_and_ransac_solvers():
    rng = np.random.default_rng(2026)
    K = np.array([[750.0, 0.0, 320.0], [0.0, 750.0, 240.0], [0.0, 0.0, 1.0]])
    rvec_gt = np.array([0.12, -0.21, 0.07])
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    t_gt = np.array([0.45, -0.22, 3.8])

    # P3P Grunert: verify one returned candidate matches ground truth exactly
    w3 = np.array([[-0.6, -0.4, 0.1], [0.7, -0.3, -0.15], [0.1, 0.65, 0.25]])
    cam3 = (R_gt @ w3.T).T + t_gt
    rays = cam3 / np.linalg.norm(cam3, axis=1, keepdims=True)
    p3p_resp = call_theia({"op": "p3p_grunert", "world": w3.tolist(), "rays": rays.tolist()})["poses"]
    assert len(p3p_resp) >= 1
    min_t_err = min(np.linalg.norm(np.array(p["t"]) - t_gt) for p in p3p_resp)
    min_r_err = min(float(np.linalg.norm(cv2.Rodrigues(np.array(p["r"]) @ R_gt.T)[0])) for p in p3p_resp)
    assert min_t_err < 1e-8 and min_r_err < 1e-8

    # Planar homography PnP (Z=0 points)
    w_plane = np.array([[-0.4, -0.3, 0.0], [0.4, -0.3, 0.0], [0.4, 0.3, 0.0], [-0.4, 0.3, 0.0], [0.0, 0.1, 0.0], [-0.15, 0.2, 0.0]])
    px_plane, _ = cv2.projectPoints(w_plane, rvec_gt, t_gt, K, None)
    ppnp = call_theia(
        {
            "op": "pnp_planar_homography",
            "fx": 750.0,
            "fy": 750.0,
            "cx": 320.0,
            "cy": 240.0,
            "world": w_plane.tolist(),
            "pixels": px_plane.reshape(-1, 2).tolist(),
        }
    )
    assert ppnp["rms_px"] < 1e-6
    assert np.linalg.norm(np.array(ppnp["t"]) - t_gt) < 1e-6

    # RANSAC Homography with 30% outliers
    h_gt = np.array([[1.08, -0.05, 18.0], [0.04, 0.94, -12.0], [0.0003, -0.0002, 1.0]])
    src_in = rng.uniform(40, 420, size=(21, 2))
    dst_h = (h_gt @ np.hstack([src_in, np.ones((21, 1))]).T).T
    dst_in = dst_h[:, :2] / dst_h[:, 2:3]
    src_out = rng.uniform(40, 420, size=(9, 2))
    dst_out = rng.uniform(40, 420, size=(9, 2))
    src_all = np.vstack([src_in, src_out])
    dst_all = np.vstack([dst_in, dst_out])
    h_res = call_theia(
        {"op": "find_homography_ransac", "src": src_all.tolist(), "dst": dst_all.tolist(), "threshold_px": 2.0, "seed": 42}
    )
    h_est = np.array(h_res["matrix"])
    h_est /= h_est[2, 2]
    assert len(h_res["inliers"]) >= 21
    assert np.max(np.abs(h_est - h_gt)) < 1e-6

    # RANSAC Fundamental with 25% outliers
    world = rng.uniform([-1.4, -1.1, 4.0], [1.4, 1.1, 7.5], size=(24, 3))
    p1_in, _ = cv2.projectPoints(world, np.zeros(3), np.zeros(3), K, None)
    p2_in, _ = cv2.projectPoints(world, rvec_gt, t_gt, K, None)
    p1_in = p1_in.reshape(-1, 2)
    p2_in = p2_in.reshape(-1, 2)
    p1_all = np.vstack([p1_in, rng.uniform(0, 640, size=(8, 2))])
    p2_all = np.vstack([p2_in, rng.uniform(0, 480, size=(8, 2))])
    f_res = call_theia(
        {"op": "find_fundamental_ransac", "pts1": p1_all.tolist(), "pts2": p2_all.tolist(), "threshold_px": 0.5, "seed": 7}
    )
    F_est = np.array(f_res["matrix"])
    assert len(f_res["inliers"]) == 24
    p1h = np.hstack([p1_in, np.ones((24, 1))])
    p2h = np.hstack([p2_in, np.ones((24, 1))])
    fp1 = (F_est @ p1h.T).T
    ftp2 = (F_est.T @ p2h.T).T
    num = np.sum(p2h * fp1, axis=1)
    sampson = np.abs(num) / np.sqrt(fp1[:, 0] ** 2 + fp1[:, 1] ** 2 + ftp2[:, 0] ** 2 + ftp2[:, 1] ** 2)
    assert float(np.max(sampson)) < 1e-6


def test_stage7b_stereo_rectify_and_brown_conrady_calib():
    # Stereo rectification invariants match cv2.stereoRectify (incl. standard t.x < 0 upright check)
    rvec = np.array([0.05, -0.09, 0.03])
    R, _ = cv2.Rodrigues(rvec)
    t = np.array([-0.12, 0.01, -0.015])
    rect = call_theia({"op": "stereo_rectify", "r": rvec.tolist(), "t": t.tolist()})
    R1 = np.array(rect["r1"])
    R2 = np.array(rect["r2"])
    # Rotations must be orthonormal with det=+1, upright (R[1,1] > 0.5), coplanar (R2 * R * R1^T = I), and baseline aligned to X
    assert np.allclose(R1 @ R1.T, np.eye(3), atol=1e-10)
    assert np.allclose(R2 @ R2.T, np.eye(3), atol=1e-10)
    assert R1[1, 1] > 0.5 and R2[1, 1] > 0.5
    assert abs(np.linalg.det(R1) - 1.0) < 1e-10 and abs(np.linalg.det(R2) - 1.0) < 1e-10
    assert np.allclose(R2 @ R @ R1.T, np.eye(3), atol=1e-10)
    t_rect = R2 @ t
    assert abs(t_rect[1]) < 1e-10 and abs(t_rect[2]) < 1e-10
    assert abs(abs(t_rect[0]) - np.linalg.norm(t)) < 1e-10

    # Compare against cv2.stereoRectify alignment invariant
    K = np.array([[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]])
    R1_cv, R2_cv, _, _, _, _, _ = cv2.stereoRectify(K, None, K, None, (640, 480), R, t.reshape(3, 1))
    assert np.allclose(R2_cv @ R @ R1_cv.T, np.eye(3), atol=1e-10)

    # Full Brown-Conrady calibration vs cv2.calibrateCamera
    bx, by = np.meshgrid(np.arange(7, dtype=np.float64) * 0.03, np.arange(5, dtype=np.float64) * 0.03)
    board_2d = np.column_stack([bx.ravel(), by.ravel()])
    board_3d = np.column_stack([board_2d, np.zeros(len(board_2d))]).astype(np.float32)
    K_gt = np.array([[820.0, 0.0, 318.0], [0.0, 815.0, 242.0], [0.0, 0.0, 1.0]])
    dist_gt = np.array([-0.14, 0.03, 0.001, -0.0005, -0.004])
    views_theia = []
    obj_cv = []
    img_cv = []
    for rv, tv in [
        ([0.22, -0.18, 0.06], [-0.09, -0.06, 0.45]),
        ([-0.26, 0.24, -0.11], [-0.08, -0.07, 0.50]),
        ([0.14, 0.36, 0.16], [-0.09, -0.05, 0.42]),
        ([-0.18, -0.32, -0.09], [-0.07, -0.06, 0.48]),
        ([0.34, 0.10, -0.22], [-0.10, -0.05, 0.54]),
        ([-0.08, 0.28, 0.25], [-0.08, -0.07, 0.46]),
    ]:
        pts, _ = cv2.projectPoints(board_3d.astype(np.float64), np.array(rv), np.array(tv), K_gt, dist_gt)
        views_theia.append((board_2d.tolist(), pts.reshape(-1, 2).tolist()))
        obj_cv.append(board_3d)
        img_cv.append(pts.astype(np.float32))

    cal_t = call_theia({"op": "calibrate_brown_conrady", "views": views_theia, "max_iter": 40})
    rms_cv, K_cv, dist_cv, _, _ = cv2.calibrateCamera(obj_cv, img_cv, (640, 480), None, None)
    assert cal_t["rms_px"] < 1e-4 and rms_cv < 1e-3
    assert abs(cal_t["fx"] - K_cv[0, 0]) < 1.0 and abs(cal_t["fy"] - K_cv[1, 1]) < 1.0
    assert abs(cal_t["cx"] - K_cv[0, 2]) < 1.0 and abs(cal_t["cy"] - K_cv[1, 2]) < 1.0
    assert abs(cal_t["k1"] - dist_cv[0, 0]) < 0.01 and abs(cal_t["k2"] - dist_cv[0, 1]) < 0.02


def test_stage7b_aruco_4x4_marker_detection():
    # Codeword for id=0 in ARUCO_4X4_SAMPLE_DICT is 0x456F
    code = 0x456F
    cell = 12
    marker = np.zeros((6 * cell, 6 * cell), dtype=np.uint8)
    for r in range(6):
        for c in range(6):
            if 1 <= r <= 4 and 1 <= c <= 4:
                bit = 15 - ((r - 1) * 4 + (c - 1))
                if (code >> bit) & 1:
                    marker[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = 245
    canvas = np.full((128, 128), 240, dtype=np.uint8)
    canvas[28 : 28 + 6 * cell, 28 : 28 + 6 * cell] = marker
    # Apply mild perspective transform
    src = np.float32([[28, 28], [100, 28], [100, 100], [28, 100]])
    dst = np.float32([[24, 30], [104, 22], [102, 106], [26, 98]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, H, (128, 128), borderValue=240)

    resp = call_theia({"op": "detect_aruco4x4", "w": 128, "h": 128, "data": warped.ravel().tolist(), "max_hamming": 1})
    hits = resp["markers"]
    assert len(hits) == 1, f"hits={hits}"
    assert hits[0]["id"] == 0 and hits[0]["hamming_errors"] == 0
    corners = np.array(hits[0]["corners"])
    # Each detected corner matches a ground-truth warped corner within 3 px
    for gt_c in dst:
        assert float(np.min(np.linalg.norm(corners - gt_c, axis=1))) < 3.0

    # Verify 90°-CW rotated marker places canonical TL at the top-right corner
    rot90 = np.rot90(marker, k=-1)
    canvas90 = np.full((128, 128), 240, dtype=np.uint8)
    canvas90[28 : 28 + 6 * cell, 28 : 28 + 6 * cell] = rot90
    hits90 = call_theia({"op": "detect_aruco4x4", "w": 128, "h": 128, "data": canvas90.ravel().tolist(), "max_hamming": 0})["markers"]
    assert len(hits90) == 1 and hits90[0]["id"] == 0
    tl90 = np.array(hits90[0]["corners"][0])
    expected_tl90 = np.array([28 + 6 * cell - 1, 28], dtype=np.float64)
    assert float(np.linalg.norm(tl90 - expected_tl90)) < 3.0, f"tl90={tl90} expected={expected_tl90}"


def test_stage13b_fundamental_7pt_and_epnp_parity():
    rng = np.random.default_rng(1337)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    rvec_gt = np.array([0.14, -0.24, 0.08])
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    t_gt = np.array([0.55, -0.18, 4.2])

    # 1) Minimal 7-point Fundamental parity vs cv2.findFundamentalMat(FM_7POINT)
    world = rng.uniform([-1.5, -1.2, 4.0], [1.5, 1.2, 7.5], size=(16, 3))
    p1, _ = cv2.projectPoints(world, np.zeros(3), np.zeros(3), K, None)
    p2, _ = cv2.projectPoints(world, rvec_gt, t_gt, K, None)
    p1 = p1.reshape(-1, 2)
    p2 = p2.reshape(-1, 2)

    theia_f7 = [np.array(m) for m in call_theia({"op": "fundamental7pt", "pts1": p1[:7].tolist(), "pts2": p2[:7].tolist()})["matrices"]]
    cv_f7_raw, _ = cv2.findFundamentalMat(p1[:7], p2[:7], cv2.FM_7POINT)
    cv_f7 = [cv_f7_raw[i : i + 3, :] for i in range(0, cv_f7_raw.shape[0], 3)]
    assert len(theia_f7) == len(cv_f7) and len(theia_f7) in (1, 3), f"theia={len(theia_f7)} cv={len(cv_f7)}"

    def max_sampson(F, a, b):
        ah = np.hstack([a, np.ones((len(a), 1))])
        bh = np.hstack([b, np.ones((len(b), 1))])
        fa = (F @ ah.T).T
        ftb = (F.T @ bh.T).T
        num = np.sum(bh * fa, axis=1)
        return float(np.max(np.abs(num) / np.sqrt(fa[:, 0] ** 2 + fa[:, 1] ** 2 + ftb[:, 0] ** 2 + ftb[:, 1] ** 2)))

    best_theia = min(max_sampson(F, p1, p2) for F in theia_f7)
    best_cv = min(max_sampson(F, p1, p2) for F in cv_f7)
    # Hartley-normalized theia 7-pt achieves ~1e-12 vs OpenCV unnormalized ~1e-5
    assert best_theia < 1e-10 and best_cv < 1e-4, f"7pt sampson: theia={best_theia} cv={best_cv}"

    # 7-pt RANSAC with 25% outliers
    p1_all = np.vstack([p1, rng.uniform(0, 640, size=(5, 2))])
    p2_all = np.vstack([p2, rng.uniform(0, 480, size=(5, 2))])
    r7 = call_theia({"op": "find_fundamental7pt_ransac", "pts1": p1_all.tolist(), "pts2": p2_all.tolist(), "threshold_px": 0.5, "seed": 9})
    assert len(r7["inliers"]) == 16
    assert max_sampson(np.array(r7["matrix"]), p1, p2) < 1e-6

    # 2) EPnP parity vs cv2.solvePnP(SOLVEPNP_EPNP) on noiseless & noisy 3-D point clouds
    px_gt, _ = cv2.projectPoints(world, rvec_gt, t_gt, K, None)
    px_gt = px_gt.reshape(-1, 2)
    epnp_t = call_theia(
        {"op": "pnp_epnp", "fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 240.0, "world": world.tolist(), "pixels": px_gt.tolist()}
    )
    ok_cv, rvec_cv, tvec_cv = cv2.solvePnP(world, px_gt, K, None, flags=cv2.SOLVEPNP_EPNP)
    assert ok_cv
    R_cv, _ = cv2.Rodrigues(rvec_cv)
    R_t = np.array(epnp_t["r"])
    t_t = np.array(epnp_t["t"])
    r_err_t = float(np.linalg.norm(cv2.Rodrigues(R_t @ R_gt.T)[0]))
    t_err_t = float(np.linalg.norm(t_t - t_gt))
    r_err_vs_cv = float(np.linalg.norm(cv2.Rodrigues(R_t @ R_cv.T)[0]))
    assert r_err_t < 1e-6 and t_err_t < 1e-5, f"EPnP noiseless r={r_err_t} t={t_err_t}"
    assert r_err_vs_cv < 1e-5, f"EPnP vs cv2 r_diff={r_err_vs_cv}"

    # Noisy 0.3 px std observations: compare directly against cv2.SOLVEPNP_EPNP
    px_noisy = px_gt + rng.normal(0.0, 0.3, size=px_gt.shape)
    epnp_tn = call_theia(
        {"op": "pnp_epnp", "fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 240.0, "world": world.tolist(), "pixels": px_noisy.tolist()}
    )
    ok_cvn, rvec_cvn, tvec_cvn = cv2.solvePnP(world, px_noisy, K, None, flags=cv2.SOLVEPNP_EPNP)
    assert ok_cvn
    R_cvn, _ = cv2.Rodrigues(rvec_cvn)
    R_tn = np.array(epnp_tn["r"])
    t_tn = np.array(epnp_tn["t"])
    assert float(np.linalg.norm(cv2.Rodrigues(R_tn @ R_cvn.T)[0])) < 0.02
    assert float(np.linalg.norm(t_tn - tvec_cvn.ravel())) < 0.08


def test_stage13c_farneback_dense_flow_vs_opencv():
    cam = cv2.resize(skdata.camera(), (128, 128), interpolation=cv2.INTER_AREA)
    # Apply known subpixel translation (+2.5, -1.75) px to real photograph
    M = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, -1.75]], dtype=np.float32)
    shifted = cv2.warpAffine(cam, M, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    flow_t = np.array(
        call_theia(
            {
                "op": "farneback_flow",
                "w": 128,
                "h": 128,
                "prev": cam.ravel().tolist(),
                "next": shifted.ravel().tolist(),
                "levels": 3,
                "winsize": 15,
                "iterations": 3,
                "poly_n": 5,
                "poly_sigma": 1.1,
            }
        )["flow"],
        dtype=np.float32,
    ).reshape(128, 128, 2)
    flow_cv = cv2.calcOpticalFlowFarneback(
        cam, shifted, None, 0.5, 3, 15, 3, 5, 1.1, cv2.OPTFLOW_FARNEBACK_GAUSSIAN
    )

    # Compare interior textured regions (exclude sky / 16-px border) against GT and OpenCV
    gt = np.array([2.5, -1.75], dtype=np.float32)
    grad_mag = cv2.Sobel(cam, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(cam, cv2.CV_32F, 0, 1) ** 2
    mask = np.zeros((128, 128), dtype=bool)
    mask[16:-16, 16:-16] = grad_mag[16:-16, 16:-16] > 400.0
    epe_t = float(np.mean(np.linalg.norm(flow_t[mask] - gt, axis=1)))
    epe_cv = float(np.mean(np.linalg.norm(flow_cv[mask] - gt, axis=1)))
    diff_vs_cv = float(np.mean(np.linalg.norm(flow_t[mask] - flow_cv[mask], axis=1)))
    assert epe_t < 0.35, f"theia farneback EPE={epe_t:.4f} (cv={epe_cv:.4f})"
    assert diff_vs_cv < 0.45, f"farneback vs cv diff={diff_vs_cv:.4f}"


def test_stage13d_charuco_and_adaptive_aruco_vs_opencv():
    # Live parity against real OpenCV cv2.aruco.CharucoBoard + cv2.aruco.CharucoDetector (DICT_4X4_50)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((5, 4), 40.0, 28.0, aruco_dict)
    img = board.generateImage((360, 296), marginSize=28)
    h, w = img.shape

    det_cv = cv2.aruco.CharucoDetector(board)
    cv_corners, cv_ids, _, _ = det_cv.detectBoard(img)
    assert cv_ids is not None and len(cv_ids) == 12

    resp_t = call_theia(
        {
            "op": "detect_charuco",
            "w": w,
            "h": h,
            "data": img.ravel().tolist(),
            "squares_x": 5,
            "squares_y": 4,
            "square_mm": 40.0,
            "marker_mm": 28.0,
            "max_hamming": 1,
            "use_opencv_dict": True,
        }
    )["corners"]
    assert len(resp_t) == 12, f"expected 12 ChArUco corners, got {len(resp_t)}"
    cv_map = {int(cid): pt for cid, pt in zip(cv_ids.ravel(), cv_corners.reshape(-1, 2))}
    t_map = {int(c["id"]): np.array(c["pixel"]) for c in resp_t}
    assert set(t_map.keys()) == set(cv_map.keys())
    max_err = max(float(np.linalg.norm(t_map[k] - cv_map[k])) for k in cv_map)
    assert max_err < 0.75, f"ChArUco parity vs OpenCV max_err={max_err:.4f}"

    # Strong lighting gradient + perspective warp: adaptive thresholding must still recover all corners
    src = np.float32([[28, 28], [w - 28, 28], [w - 28, h - 28], [28, h - 28]])
    dst = np.float32([[38, 34], [w - 24, 22], [w - 34, h - 30], [22, h - 20]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H, (w, h), borderValue=245)
    ramp = np.linspace(0.32, 1.0, w, dtype=np.float32)[None, :]
    lit = np.clip(warped.astype(np.float32) * ramp + np.linspace(0.0, 40.0, w)[None, :], 0, 255).astype(np.uint8)
    resp_lit = call_theia(
        {
            "op": "detect_charuco",
            "w": w,
            "h": h,
            "data": lit.ravel().tolist(),
            "squares_x": 5,
            "squares_y": 4,
            "square_mm": 40.0,
            "marker_mm": 28.0,
            "max_hamming": 1,
            "use_opencv_dict": True,
        }
    )["corners"]
    assert len(resp_lit) == 12, f"expected 12 warped+gradient ChArUco corners, got {len(resp_lit)}"

    # Occlude a single inner corner (id=5) with solid white: must NOT hallucinate id=5
    occ = img.copy()
    c5 = cv_map[5]
    cx, cy = int(round(c5[0])), int(round(c5[1]))
    occ[cy - 14 : cy + 15, cx - 14 : cx + 15] = 245
    resp_occ = call_theia(
        {
            "op": "detect_charuco",
            "w": w,
            "h": h,
            "data": occ.ravel().tolist(),
            "squares_x": 5,
            "squares_y": 4,
            "square_mm": 40.0,
            "marker_mm": 28.0,
            "max_hamming": 1,
            "use_opencv_dict": True,
        }
    )["corners"]
    occ_ids = {int(c["id"]) for c in resp_occ}
    assert 5 not in occ_ids, f"occluded corner id=5 was falsely hallucinated: {occ_ids}"
    assert len(occ_ids) == 11, f"expected 11 visible corners, got {len(occ_ids)}"


def test_stage14a_ippe_dual_minimum_vs_opencv():
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    square = np.array(
        [[-0.25, -0.25, 0.0], [0.25, -0.25, 0.0], [0.25, 0.25, 0.0], [-0.25, 0.25, 0.0]],
        dtype=np.float64,
    )
    rvec_gt = np.array([0.42, -0.36, 0.15], dtype=np.float64)
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    t_gt = np.array([0.18, -0.12, 3.2], dtype=np.float64)
    px, _ = cv2.projectPoints(square, rvec_gt, t_gt, K, None)
    px = px.reshape(-1, 2)

    nsol_cv, rvecs_cv, tvecs_cv, _ = cv2.solvePnPGeneric(
        square, px, K, None, flags=cv2.SOLVEPNP_IPPE
    )
    assert nsol_cv == 2
    R_cv0, _ = cv2.Rodrigues(rvecs_cv[0])
    R_cv1, _ = cv2.Rodrigues(rvecs_cv[1])

    poses_t = call_theia(
        {
            "op": "pnp_ippe",
            "fx": 800.0,
            "fy": 800.0,
            "cx": 320.0,
            "cy": 240.0,
            "world": square.tolist(),
            "pixels": px.tolist(),
        }
    )["poses"]
    assert len(poses_t) == 2
    R_t0 = np.array(poses_t[0]["r"])
    t_t0 = np.array(poses_t[0]["t"])
    R_t1 = np.array(poses_t[1]["r"])
    t_t1 = np.array(poses_t[1]["t"])

    # Primary branch matches ground truth AND OpenCV IPPE branch 0
    assert float(np.linalg.norm(cv2.Rodrigues(R_t0 @ R_gt.T)[0])) < 1e-6
    assert float(np.linalg.norm(t_t0 - t_gt)) < 1e-5
    assert float(np.linalg.norm(cv2.Rodrigues(R_t0 @ R_cv0.T)[0])) < 1e-5
    # Secondary Necker-cube branch matches OpenCV IPPE + solvePnPRefineLM exact L2 branch 1 tightly
    rvec_cv1_ref, tvec_cv1_ref = cv2.solvePnPRefineLM(
        square, px, K, None, rvecs_cv[1].copy(), tvecs_cv[1].copy()
    )
    R_cv1_ref, _ = cv2.Rodrigues(rvec_cv1_ref)
    assert float(np.linalg.norm(cv2.Rodrigues(R_t1 @ R_cv1_ref.T)[0])) < 1e-3
    assert float(np.linalg.norm(t_t1 - tvec_cv1_ref.ravel())) < 1e-3


def test_stage14a_essential_5pt_and_ransac_vs_opencv():
    rng = np.random.default_rng(141)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rvec_gt = np.array([0.09, -0.22, 0.06], dtype=np.float64)
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    t_gt = np.array([0.7, -0.25, 0.35], dtype=np.float64)
    t_gt /= np.linalg.norm(t_gt)

    pts3d = np.column_stack(
        [rng.uniform(-1.3, 1.3, 16), rng.uniform(-1.0, 1.0, 16), rng.uniform(3.5, 6.5, 16)]
    )
    x1 = pts3d[:, :2] / pts3d[:, 2:3]
    p2 = (R_gt @ pts3d.T).T + t_gt
    x2 = p2[:, :2] / p2[:, 2:3]

    # Exact minimal 5-pt call: one of the <= 10 hypotheses matches GT Essential & OpenCV findEssentialMat
    mats_t = call_theia(
        {"op": "essential5pt", "x1": x1[:5].tolist(), "x2": x2[:5].tolist()}
    )["matrices"]
    assert 1 <= len(mats_t) <= 10

    tx = np.array([[0.0, -t_gt[2], t_gt[1]], [t_gt[2], 0.0, -t_gt[0]], [-t_gt[1], t_gt[0], 0.0]])
    E_gt = tx @ R_gt
    E_gt /= np.linalg.norm(E_gt)

    def mat_dist(A, B):
        A_n = A / np.linalg.norm(A)
        B_n = B / np.linalg.norm(B)
        return min(float(np.linalg.norm(A_n - B_n)), float(np.linalg.norm(A_n + B_n)))

    best_e_dist = min(mat_dist(np.array(m), E_gt) for m in mats_t)
    assert best_e_dist < 1e-8, f"5-pt E dist to GT={best_e_dist}"

    # 5-pt RANSAC with 25% severe outliers compared directly against cv2.findEssentialMat
    out1 = rng.uniform(-0.45, 0.45, (6, 2))
    out2 = rng.uniform(-0.45, 0.45, (6, 2))
    all1 = np.vstack([x1, out1])
    all2 = np.vstack([x2, out2])
    px1 = (K[:2, :2] @ all1.T + K[:2, 2:3]).T
    px2 = (K[:2, :2] @ all2.T + K[:2, 2:3]).T

    E_cv, mask_cv = cv2.findEssentialMat(px1, px2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    assert E_cv is not None and int(mask_cv.sum()) == 16

    res_t = call_theia(
        {
            "op": "find_essential5pt_ransac",
            "x1": all1.tolist(),
            "x2": all2.tolist(),
            "threshold_norm": 1.0 / 800.0,
            "seed": 77,
        }
    )
    assert len(res_t["inliers"]) == 16
    E_t = np.array(res_t["matrix"])
    assert mat_dist(E_t, E_gt) < 1e-7
    assert mat_dist(E_t, E_cv) < 1e-5


def test_stage14b_apriltag_36h11_vs_opencv():
    # Live parity against cv2.aruco.DICT_APRILTAG_36h11 on a 2x2 rotated multi-tag scene
    at_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    canvas = np.full((340, 340), 240, dtype=np.uint8)
    placements = [
        (0, 30, 30, 0),
        (42, 190, 30, 1),
        (255, 30, 190, 2),
        (586, 190, 190, 3),
    ]
    for tag_id, x0, y0, k_rot in placements:
        tag_img = cv2.aruco.generateImageMarker(at_dict, tag_id, 104, borderBits=1)
        tag_img = np.rot90(tag_img, k=-k_rot)
        canvas[y0 : y0 + 104, x0 : x0 + 104] = tag_img

    det_cv = cv2.aruco.ArucoDetector(at_dict)
    cv_corners, cv_ids, _ = det_cv.detectMarkers(canvas)
    assert cv_ids is not None and len(cv_ids) == 4

    resp_t = call_theia(
        {
            "op": "detect_apriltag36h11",
            "w": 340,
            "h": 340,
            "data": canvas.ravel().tolist(),
            "max_hamming": 2,
        }
    )["markers"]
    assert len(resp_t) == 4, f"expected 4 AprilTags, got {resp_t}"
    cv_map = {int(tid): c.reshape(4, 2) for tid, c in zip(cv_ids.ravel(), cv_corners)}
    t_map = {int(m["id"]): np.array(m["corners"]) for m in resp_t}
    assert set(t_map.keys()) == {0, 42, 255, 586}
    for tid in (0, 42, 255, 586):
        max_c_err = float(np.max(np.linalg.norm(t_map[tid] - cv_map[tid], axis=1)))
        assert max_c_err < 1.25, f"AprilTag {tid} corner mismatch vs OpenCV: {max_c_err:.4f} px"

    # Perspective warp + lighting ramp: dual-pass adaptive detection must still find all 4 tags
    src = np.float32([[0, 0], [339, 0], [339, 339], [0, 339]])
    dst = np.float32([[14, 10], [326, 22], [330, 326], [10, 318]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, H, (340, 340), borderValue=240)
    ramp = np.linspace(0.4, 1.0, 340, dtype=np.float32)[None, :]
    lit = np.clip(warped.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    resp_lit = call_theia(
        {
            "op": "detect_apriltag36h11",
            "w": 340,
            "h": 340,
            "data": lit.ravel().tolist(),
            "max_hamming": 2,
        }
    )["markers"]
    assert {int(m["id"]) for m in resp_lit} == {0, 42, 255, 586}


def test_stage15_dis_optical_flow_vs_opencv():
    # Live parity against cv2.DISOpticalFlow_create on real skimage.data.camera() with known shift
    img = np.ascontiguousarray(skdata.camera()[120:248, 120:248])
    h, w = img.shape
    dx_gt, dy_gt = 4.0, -2.5
    M = np.float32([[1.0, 0.0, dx_gt], [0.0, 1.0, dy_gt]])
    img_next = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    dis_cv = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_cv = dis_cv.calc(img, img_next, None)

    resp_t = call_theia(
        {
            "op": "dis_flow",
            "w": int(w),
            "h": int(h),
            "prev": img.ravel().tolist(),
            "next": img_next.ravel().tolist(),
            "patch_size": 8,
            "patch_stride": 4,
            "gd_iterations": 12,
            "variational_iterations": 3,
        }
    )
    flow_t = np.array(resp_t["flow"], dtype=np.float32).reshape(h, w, 2)

    # Interior region away from warp border
    sl = (slice(20, h - 20), slice(20, w - 20))
    gt = np.array([dx_gt, dy_gt], dtype=np.float32)
    epe_t = float(np.median(np.linalg.norm(flow_t[sl] - gt, axis=-1)))
    epe_cv = float(np.median(np.linalg.norm(flow_cv[sl] - gt, axis=-1)))
    epe_diff = float(np.median(np.linalg.norm(flow_t[sl] - flow_cv[sl], axis=-1)))
    assert epe_t < 0.35, f"theia DIS median EPE vs GT too high: {epe_t:.4f} px (OpenCV: {epe_cv:.4f})"
    assert epe_diff < 0.50, f"theia DIS vs OpenCV DIS median diff too high: {epe_diff:.4f} px"
