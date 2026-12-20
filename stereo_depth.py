import argparse
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

ALOE_BASE = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data"


def resize_max_dim(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy(), 1.0
    scale = max_dim / float(largest)
    resized = cv2.resize(
        image,
        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def parse_calib(calib_path: Path) -> Dict[str, float]:
    """Parse Middlebury 2014 calib.txt into intrinsics, baseline (mm), doffs, and ndisp."""
    raw: Dict[str, str] = {}
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and "=" in line:
            k, v = line.split("=", 1)
            raw[k.strip()] = v.strip()

    rows = [r.strip() for r in raw["cam0"].strip("[]").split(";")]
    r0 = [float(x) for x in rows[0].split()]
    r1 = [float(x) for x in rows[1].split()]
    return {
        "fx": r0[0],
        "cx0": r0[2],
        "cy0": r1[2],
        "doffs": float(raw.get("doffs", 0.0)),
        "baseline_mm": float(raw["baseline"]),
        "ndisp": float(raw.get("ndisp", 160)),
    }


def read_pfm(pfm_path: Path) -> np.ndarray:
    """Read grayscale or RGB PFM file into a top-to-bottom float32 NumPy array."""
    with pfm_path.open("rb") as f:
        header = f.readline().decode("ascii").rstrip()
        if header == "PF":
            channels = 3
        elif header == "Pf":
            channels = 1
        else:
            raise ValueError(f"Invalid PFM header: {header!r}")

        dim_line = f.readline().decode("ascii").strip()
        m = re.match(r"^(\d+)\s+(\d+)$", dim_line)
        if not m:
            raise ValueError(f"Malformed PFM dimensions: {dim_line!r}")
        width, height = int(m.group(1)), int(m.group(2))

        scale = float(f.readline().decode("ascii").rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f")

    shape = (height, width, 3) if channels == 3 else (height, width)
    return np.flipud(np.reshape(data, shape)).astype(np.float32).copy()


def download_aloe_pair(data_dir: Path) -> Tuple[Path, Path]:
    """Download OpenCV's rectified aloeL.jpg / aloeR.jpg sample pair if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    left_path = data_dir / "aloeL.jpg"
    right_path = data_dir / "aloeR.jpg"
    for fname, dest in (("aloeL.jpg", left_path), ("aloeR.jpg", right_path)):
        if not dest.exists() or dest.stat().st_size == 0:
            req = urllib.request.Request(
                f"{ALOE_BASE}/{fname}", headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                dest.write_bytes(resp.read())
    return left_path, right_path


def rectify_uncalibrated_pair(
    left_bgr: np.ndarray, right_bgr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Align an uncalibrated left/right stereo pair via SIFT + RANSAC F + stereoRectifyUncalibrated."""
    gl = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gl.shape

    sift = cv2.SIFT_create(nfeatures=3000)
    kp1, des1 = sift.detectAndCompute(gl, None)
    kp2, des2 = sift.detectAndCompute(gr, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        raise RuntimeError("Not enough SIFT features to rectify uncalibrated stereo pair.")

    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [
        m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance
    ]
    if len(good) < 12:
        raise RuntimeError(f"Too few ratio-tested SIFT matches ({len(good)}) for rectification.")

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99)
    if F is None or mask is None:
        raise RuntimeError("Fundamental matrix estimation failed.")
    inl = mask.ravel().astype(bool)
    p1_in, p2_in = pts1[inl], pts2[inl]
    if len(p1_in) < 8:
        raise RuntimeError(f"Too few fundamental matrix inliers ({len(p1_in)}).")

    ok, H1, H2 = cv2.stereoRectifyUncalibrated(p1_in, p2_in, F, imgSize=(w, h), threshold=3.0)
    if not ok:
        raise RuntimeError("cv2.stereoRectifyUncalibrated failed to converge.")

    rect_l = cv2.warpPerspective(left_bgr, H1, (w, h))
    rect_r = cv2.warpPerspective(right_bgr, H2, (w, h))

    p1_r = cv2.perspectiveTransform(p1_in.reshape(-1, 1, 2), H1).reshape(-1, 2)
    p2_r = cv2.perspectiveTransform(p2_in.reshape(-1, 1, 2), H2).reshape(-1, 2)
    return rect_l, rect_r, {
        "matches": float(len(good)),
        "inliers": float(len(p1_in)),
        "dy_before_px": float(np.median(np.abs(p1_in[:, 1] - p2_in[:, 1]))),
        "dy_after_px": float(np.median(np.abs(p1_r[:, 1] - p2_r[:, 1]))),
    }


def get_sgbm_mode(mode_name: str) -> int:
    return {
        "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
        "3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        "HH": cv2.STEREO_SGBM_MODE_HH,
        "HH4": cv2.STEREO_SGBM_MODE_HH4,
    }[mode_name.upper()]


def compute_bm(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    num_disp: int,
    block_size: int,
    speckle_window: int,
    speckle_range: int,
    uniqueness_ratio: int,
) -> Tuple[np.ndarray, float]:
    bm = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block_size)
    bm.setPreFilterCap(31)
    bm.setUniquenessRatio(uniqueness_ratio)
    bm.setTextureThreshold(10)
    bm.setSpeckleWindowSize(speckle_window)
    bm.setSpeckleRange(speckle_range)
    t0 = time.perf_counter()
    disp = bm.compute(left_gray, right_gray).astype(np.float32) / 16.0
    return disp, time.perf_counter() - t0


def compute_sgbm_lr(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    block_size: int,
    mode_name: str,
    speckle_window: int,
    speckle_range: int,
    uniqueness_ratio: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    cn = left_bgr.shape[2] if left_bgr.ndim == 3 else 1
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * cn * block_size * block_size,
        P2=32 * cn * block_size * block_size,
        disp12MaxDiff=-1,  # Run explicit LRC check ourselves to visualize the mask
        preFilterCap=63,
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=speckle_window,
        speckleRange=speckle_range,
        mode=get_sgbm_mode(mode_name),
    )
    t0 = time.perf_counter()
    disp_l = matcher.compute(left_bgr, right_bgr).astype(np.float32) / 16.0
    # Flipped right-to-left disparity (avoids opencv-contrib ximgproc dependency)
    disp_r = cv2.flip(
        matcher.compute(cv2.flip(right_bgr, 1), cv2.flip(left_bgr, 1)).astype(np.float32) / 16.0, 1
    )
    return disp_l, disp_r, time.perf_counter() - t0


def lrc_filter(
    disp_l: np.ndarray, disp_r: np.ndarray, max_diff: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep pixels satisfying |d_L(x, y) - d_R(x - d_L, y)| <= max_diff."""
    h, w = disp_l.shape
    xs = np.arange(w)[None, :].repeat(h, axis=0)
    ys = np.arange(h)[:, None].repeat(w, axis=1)

    valid_l = disp_l > 0.0
    xr = np.round(xs - disp_l).astype(np.int32)
    in_bounds = (xr >= 0) & (xr < w)
    dr_sampled = disp_r[ys, np.clip(xr, 0, w - 1)]

    consistent = valid_l & in_bounds & (dr_sampled > 0.0) & (np.abs(disp_l - dr_sampled) <= max_diff)
    rejected = valid_l & (~consistent)
    return np.where(consistent, disp_l, 0.0).astype(np.float32), consistent, rejected


def fill_holes_lr_bg(disp: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid pixels using min(nearest left valid, nearest right valid) per scanline."""
    h, w = disp.shape
    idx = np.arange(w)[None, :].repeat(h, axis=0)

    left_idx = np.maximum.accumulate(np.where(valid, idx, -1), axis=1)
    right_idx = np.minimum.accumulate(np.where(valid, idx, w)[:, ::-1], axis=1)[:, ::-1]

    rows = np.arange(h)[:, None]
    dl = np.where(left_idx >= 0, disp[rows, np.clip(left_idx, 0, w - 1)], np.inf)
    dr = np.where(right_idx < w, disp[rows, np.clip(right_idx, 0, w - 1)], np.inf)

    bg_fill = np.minimum(dl, dr)
    bg_fill = np.where(np.isfinite(bg_fill), bg_fill, 0.0).astype(np.float32)

    out = disp.copy().astype(np.float32)
    out[~valid] = bg_fill[~valid]
    smoothed = cv2.medianBlur(out, 5)
    out[~valid] = smoothed[~valid]
    return out


def eval_vs_gt(
    pred: np.ndarray, gt: np.ndarray, gt_valid: np.ndarray, bad_t1: float, bad_t2: float
) -> Dict[str, float]:
    est_valid = pred > 0.0
    cov_pct = 100.0 * float(np.sum(est_valid & gt_valid)) / max(float(np.sum(gt_valid)), 1.0)
    both = est_valid & gt_valid
    if int(np.sum(both)) == 0:
        return {"cov_pct": 0.0, "mae": float("nan"), "rmse": float("nan"), "bad1": float("nan"), "bad2": float("nan")}
    err = np.abs(pred[both] - gt[both])
    return {
        "cov_pct": cov_pct,
        "mae": float(np.mean(err)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bad1": 100.0 * float(np.mean(err > bad_t1)),
        "bad2": 100.0 * float(np.mean(err > bad_t2)),
    }


def disp_to_color(disp: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    valid = disp > 0.0
    norm = np.zeros_like(disp, dtype=np.uint8)
    span = max(vmax - vmin, 1e-6)
    norm[valid] = np.round(np.clip((disp[valid] - vmin) / span, 0.0, 1.0) * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~valid] = (18, 18, 22)
    return color


def draw_epipolar_lines(img: np.ndarray, step: int = 48) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for y in range(step, h, step):
        cv2.line(out, (0, y), (w - 1, y), (70, 255, 90), 1)
    return out


def render_error_map(pred: np.ndarray, gt: np.ndarray, gt_valid: np.ndarray, cap: float = 8.0) -> np.ndarray:
    valid = gt_valid & (pred > 0.0)
    err = np.zeros_like(pred, dtype=np.float32)
    err[valid] = np.abs(pred[valid] - gt[valid])
    vis = cv2.applyColorMap(np.round(np.clip(err / cap, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    vis[~valid] = (18, 18, 22)
    return vis


def render_hist_tile(
    disp_pred: np.ndarray,
    disp_gt: Optional[np.ndarray],
    gt_valid: Optional[np.ndarray],
    vmax: float,
    title: str,
    tile_w: int = 480,
    tile_h: int = 300,
) -> np.ndarray:
    bar_h = 34
    canvas = np.full((tile_h + bar_h, tile_w, 3), 20, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    x0, y0, x1, y1 = 36, bar_h + 26, tile_w - 16, bar_h + tile_h - 28
    pw, ph = x1 - x0, y1 - y0
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 28, 34), -1)

    bins = 64
    p_vals = disp_pred[disp_pred > 0.0]
    hp, _ = np.histogram(p_vals, bins=bins, range=(0.0, vmax), density=True)
    peak = max(float(hp.max()), 1e-6)
    hg = None
    if disp_gt is not None and gt_valid is not None:
        hg, _ = np.histogram(disp_gt[gt_valid], bins=bins, range=(0.0, vmax), density=True)
        peak = max(peak, float(hg.max()))

    for i in range(bins):
        bx0 = int(round(x0 + i * (pw / float(bins))))
        bx1 = int(round(x0 + (i + 1) * (pw / float(bins))))
        bh = int(round((hp[i] / peak) * (ph - 6)))
        if bh > 0:
            cv2.rectangle(canvas, (bx0, y1 - bh), (max(bx0, bx1 - 1), y1), (225, 165, 65), -1)

    if hg is not None:
        xs = np.round(x0 + (np.arange(bins) + 0.5) * (pw / float(bins))).astype(np.int32)
        ys = np.round(y1 - (hg / peak) * (ph - 6)).astype(np.int32)
        cv2.polylines(canvas, [np.column_stack([xs, ys]).reshape(-1, 1, 2)], False, (80, 240, 120), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (110, 110, 120), 1)
    cv2.putText(canvas, "0", (x0 - 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 198), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{vmax:.0f} px", (x1 - 42, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 198), 1, cv2.LINE_AA)
    legend = "SGBM+Fill (bars) | GT (green)" if hg is not None else "SGBM+Fill disparity"
    cv2.putText(canvas, legend, (x0 + 8, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 228), 1, cv2.LINE_AA)
    return canvas


def render_bev_xz(
    left_bgr: np.ndarray,
    disp: np.ndarray,
    fx: float,
    cx0: float,
    baseline_mm: float,
    doffs: float,
    metric: bool,
    title: str,
    tile_w: int = 480,
    tile_h: int = 300,
) -> np.ndarray:
    """Render colorized top-down X-Z bird's-eye point cloud directly in OpenCV."""
    bar_h = 34
    canvas = np.full((tile_h + bar_h, tile_w, 3), 18, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    h, w = disp.shape
    stride = 2
    d_sub = disp[::stride, ::stride]
    rgb_sub = left_bgr[::stride, ::stride]
    uu, _ = np.meshgrid(np.arange(0, w, stride), np.arange(0, h, stride))

    valid = ((d_sub + doffs) > 1.0) & (d_sub > 0.0)
    z_m = (baseline_mm * fx / (d_sub[valid] + doffs)) / 1000.0
    x_m = (uu[valid] - cx0) * z_m / fx
    cols = rgb_sub[valid]
    if len(z_m) < 20:
        return canvas

    z_lo, z_hi = np.percentile(z_m, [1.0, 96.0])
    x_abs = max(0.5, float(np.percentile(np.abs(x_m), 96.0)) * 1.08)
    z_lo = max(0.05, float(z_lo) * 0.85)
    z_hi = max(z_lo + 0.5, float(z_hi) * 1.05)

    keep = (z_m >= z_lo) & (z_m <= z_hi) & (np.abs(x_m) <= x_abs)
    z_m, x_m, cols = z_m[keep], x_m[keep], cols[keep]

    px0, py0, px1, py1 = 44, bar_h + 16, tile_w - 14, bar_h + tile_h - 26
    pw, ph = px1 - px0, py1 - py0
    cv2.rectangle(canvas, (px0, py0), (px1, py1), (24, 24, 30), -1)

    unit = "m" if metric else "u"
    for frac in (0.0, 0.33, 0.67, 1.0):
        gy = int(round(py1 - frac * ph))
        cv2.line(canvas, (px0, gy), (px1, gy), (46, 46, 54), 1)
        cv2.putText(canvas, f"{z_lo + frac * (z_hi - z_lo):.1f}{unit}", (3, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (185, 185, 195), 1, cv2.LINE_AA)

    mid_x = int(round(px0 + 0.5 * pw))
    cv2.line(canvas, (mid_x, py0), (mid_x, py1), (56, 56, 68), 1)

    order = np.argsort(z_m)[::-1]
    sx = np.round(px0 + ((x_m[order] + x_abs) / (2.0 * x_abs)) * (pw - 1)).astype(np.int32)
    sy = np.round(py1 - ((z_m[order] - z_lo) / (z_hi - z_lo)) * (ph - 1)).astype(np.int32)
    c_ord = cols[order]
    inb = (sx >= px0) & (sx < px1) & (sy >= py0) & (sy < py1)
    sx, sy, c_ord = sx[inb], sy[inb], c_ord[inb]
    canvas[sy, sx] = c_ord
    canvas[np.clip(sy, py0, py1 - 1), np.clip(sx + 1, px0, px1 - 1)] = c_ord

    cv2.rectangle(canvas, (px0, py0), (px1, py1), (110, 110, 120), 1)
    cv2.putText(canvas, f"-{x_abs:.1f}{unit}", (px0, py1 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (185, 185, 195), 1, cv2.LINE_AA)
    cv2.putText(canvas, "X=0 (cam)", (mid_x - 28, py1 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (215, 215, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"+{x_abs:.1f}{unit}", (px1 - 40, py1 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (185, 185, 195), 1, cv2.LINE_AA)
    return canvas


def make_tile(img: np.ndarray, title: str, tile_w: int = 480, tile_h: int = 300) -> np.ndarray:
    bar_h = 34
    canvas = np.full((tile_h + bar_h, tile_w, 3), 24, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ih, iw = bgr.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0, y0 = (tile_w - nw) // 2, bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def run_pipeline(
    left_path: Path,
    right_path: Path,
    out_dir: Path,
    stem: str,
    calib_path: Optional[Path] = None,
    gt_pfm_path: Optional[Path] = None,
    rectify: bool = False,
    max_dim: int = 640,
    bm_block_size: int = 15,
    sgbm_block_size: int = 5,
    sgbm_mode: str = "3WAY",
    fallback_num_disp: int = 96,
    lrc_max_diff: float = 1.5,
    speckle_window: int = 100,
    speckle_range: int = 2,
    uniqueness_ratio: int = 10,
    bad_t1: float = 1.0,
    bad_t2: float = 2.0,
) -> None:
    t_total = time.perf_counter()
    left_raw = cv2.imread(str(left_path))
    right_raw = cv2.imread(str(right_path))
    if left_raw is None:
        raise FileNotFoundError(f"Could not read left image: {left_path}")
    if right_raw is None:
        raise FileNotFoundError(f"Could not read right image: {right_path}")

    calib = parse_calib(calib_path) if calib_path is not None else None
    gt_raw = read_pfm(gt_pfm_path) if gt_pfm_path is not None else None

    left_bgr, scale = resize_max_dim(left_raw, max_dim)
    right_bgr, _ = resize_max_dim(right_raw, max_dim)
    if left_bgr.shape[:2] != right_bgr.shape[:2]:
        right_bgr = cv2.resize(right_bgr, (left_bgr.shape[1], left_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = left_bgr.shape[:2]

    rect_info = None
    if rectify and calib is None:
        left_bgr, right_bgr, rect_info = rectify_uncalibrated_pair(left_bgr, right_bgr)

    gt_disp, gt_valid = None, None
    if gt_raw is not None:
        gt_valid_orig = np.isfinite(gt_raw) & (gt_raw > 0.0)
        gt_clean = np.where(gt_valid_orig, gt_raw, 0.0).astype(np.float32)
        gt_disp = cv2.resize(gt_clean, (w, h), interpolation=cv2.INTER_NEAREST) * float(scale)
        gt_valid = cv2.resize(gt_valid_orig.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

    if calib is not None:
        fx = calib["fx"] * scale
        cx0 = calib["cx0"] * scale
        doffs = calib["doffs"] * scale
        baseline_mm = calib["baseline_mm"]
        num_disp = max(16, int(np.ceil((calib["ndisp"] * scale) / 16.0)) * 16)
        metric = True
    else:
        fx, cx0, doffs, baseline_mm = float(w), w / 2.0, 0.0, 1000.0
        num_disp = fallback_num_disp
        metric = False

    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    disp_bm, t_bm = compute_bm(
        left_gray, right_gray, num_disp, bm_block_size, speckle_window, speckle_range, uniqueness_ratio
    )
    disp_sgbm_l, disp_sgbm_r, t_sgbm = compute_sgbm_lr(
        left_bgr, right_bgr, num_disp, sgbm_block_size, sgbm_mode, speckle_window, speckle_range, uniqueness_ratio
    )

    disp_lrc, lrc_valid, lrc_rejected = lrc_filter(disp_sgbm_l, disp_sgbm_r, lrc_max_diff)
    disp_filled = fill_holes_lr_bg(disp_lrc, lrc_valid)

    l_valid_raw = disp_sgbm_l > 0.0
    lrc_keep_pct = 100.0 * float(np.sum(lrc_valid)) / max(float(np.sum(l_valid_raw)), 1.0)

    if gt_valid is not None and np.any(gt_valid):
        vmin, vmax = np.percentile(gt_disp[gt_valid], [1.0, 99.0])
    else:
        pos = disp_filled[disp_filled > 0.0]
        vmin, vmax = np.percentile(pos, [2.0, 98.0]) if len(pos) > 0 else (0.0, float(num_disp))
    vmin, vmax = float(vmin), float(max(vmax, vmin + 1.0))

    lrc_vis = (cv2.cvtColor(left_gray, cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.55).astype(np.uint8)
    lrc_vis[lrc_rejected] = (40, 50, 255)
    lrc_vis[~l_valid_raw] = (120, 120, 30)

    bm_cov = 100.0 * float(np.mean(disp_bm > 0.0))
    sg_cov = 100.0 * float(np.mean(disp_sgbm_l > 0.0))
    fl_cov = 100.0 * float(np.mean(disp_filled > 0.0))

    if gt_valid is not None:
        m_bm = eval_vs_gt(disp_bm, gt_disp, gt_valid, bad_t1, bad_t2)
        m_sgbm = eval_vs_gt(disp_sgbm_l, gt_disp, gt_valid, bad_t1, bad_t2)
        m_lrc = eval_vs_gt(disp_lrc, gt_disp, gt_valid, bad_t1, bad_t2)
        m_fill = eval_vs_gt(disp_filled, gt_disp, gt_valid, bad_t1, bad_t2)
        t2 = make_tile(disp_to_color(gt_disp, vmin, vmax), f"2. Ground Truth Disp ({vmin:.0f}-{vmax:.0f} px)")
        t3 = make_tile(disp_to_color(disp_bm, vmin, vmax), f"3. StereoBM | MAE {m_bm['mae']:.2f} | Cov {m_bm['cov_pct']:.0f}%")
        t4 = make_tile(disp_to_color(disp_sgbm_l, vmin, vmax), f"4. SGBM-{sgbm_mode} | MAE {m_sgbm['mae']:.2f} | Cov {m_sgbm['cov_pct']:.0f}%")
        t6 = make_tile(disp_to_color(disp_filled, vmin, vmax), f"6. LRC+Fill | MAE {m_fill['mae']:.2f} | Cov {m_fill['cov_pct']:.0f}%")
        t7 = make_tile(render_error_map(disp_filled, gt_disp, gt_valid, cap=8.0), "7. |Error| Map (0-8 px, Inferno)")
    else:
        t2 = make_tile(draw_epipolar_lines(right_bgr), "2. Rectified Right + Epipolar Lines")
        t3 = make_tile(disp_to_color(disp_bm, vmin, vmax), f"3. StereoBM | Cov {bm_cov:.0f}%")
        t4 = make_tile(disp_to_color(disp_sgbm_l, vmin, vmax), f"4. SGBM-{sgbm_mode} | Cov {sg_cov:.0f}%")
        t6 = make_tile(disp_to_color(disp_filled, vmin, vmax), f"6. LRC+Fill | Cov {fl_cov:.0f}%")
        t7 = make_tile(disp_to_color(disp_lrc, vmin, vmax), f"7. LRC Sparse ({lrc_keep_pct:.0f}% kept)")

    panel = np.vstack([
        np.hstack([make_tile(draw_epipolar_lines(left_bgr), f"1. Left Input ({w}x{h}, d<{num_disp})"), t2, t3]),
        np.hstack([t4, make_tile(lrc_vis, f"5. LRC Mask (Red=Rej, {lrc_keep_pct:.1f}% kept)"), t6]),
        np.hstack([
            t7,
            render_hist_tile(disp_filled, gt_disp, gt_valid, vmax=vmax, title="8. Disparity Distribution"),
            render_bev_xz(left_bgr, disp_filled, fx, cx0, baseline_mm, doffs, metric, "9. Top-Down 3D Point Cloud (X-Z)"),
        ]),
    ])

    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / f"{stem}_panel.jpg"
    disp_path = out_dir / f"{stem}_disparity.jpg"
    cv2.imwrite(str(panel_path), panel)
    cv2.imwrite(str(disp_path), disp_to_color(disp_filled, vmin, vmax))

    print(f"\n=== {stem} ===")
    print(f"Input: {left_raw.shape[1]}x{left_raw.shape[0]} px | Evaluated: {w}x{h} px | numDisparities: {num_disp} | SGBM mode: {sgbm_mode}")
    if rect_info is not None:
        print(
            f"Uncalibrated rectification: {int(rect_info['matches'])} SIFT matches, "
            f"{int(rect_info['inliers'])} F-RANSAC inliers | median |dy|: "
            f"{rect_info['dy_before_px']:.2f} -> {rect_info['dy_after_px']:.2f} px"
        )
    elif calib is not None:
        print(f"Calibration (scaled): f={fx:.1f} px | baseline={baseline_mm:.2f} mm | doffs={doffs:.2f} px | scale={scale:.4f}")
    print(f"Runtime: StereoBM {t_bm:.3f}s | SGBM L+R {t_sgbm:.3f}s | Total {time.perf_counter() - t_total:.2f}s")
    print(f"Coverage (all pixels): StereoBM {bm_cov:.1f}% | SGBM-{sgbm_mode} {sg_cov:.1f}% | LRC+Fill {fl_cov:.1f}% | LRC kept: {lrc_keep_pct:.1f}%")

    if gt_valid is not None:
        print(f"\n{'Stage':<22} {'Cov%':>7} {'MAE(px)':>9} {'RMSE(px)':>9} {f'Bad>{bad_t1:.0f}px':>9} {f'Bad>{bad_t2:.0f}px':>9}")
        for label, m in [
            ("StereoBM", m_bm),
            (f"SGBM-{sgbm_mode} (raw)", m_sgbm),
            ("SGBM + LRC (sparse)", m_lrc),
            ("SGBM + LRC + Fill", m_fill),
        ]:
            print(f"{label:<22} {m['cov_pct']:>6.2f}% {m['mae']:>9.3f} {m['rmse']:>9.3f} {m['bad1']:>8.2f}% {m['bad2']:>8.2f}%")

    if metric:
        pos_d = disp_filled[disp_filled > 0.0]
        if len(pos_d) > 0:
            p5, p50, p95 = np.percentile((baseline_mm * fx / (pos_d + doffs)) / 1000.0, [5.0, 50.0, 95.0])
            print(f"Triangulated depth (P5 / Median / P95): {p5:.2f} m / {p50:.2f} m / {p95:.2f} m")

    print(f"Saved: {panel_path} | {disp_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute stereo disparity with StereoBM vs. StereoSGBM, LRC filtering, occlusion filling, and X-Z BEV projection."
    )
    parser.add_argument("--left", help="Path to left stereo image.")
    parser.add_argument("--right", help="Path to right stereo image.")
    parser.add_argument("--aloe", action="store_true", help="Auto-download and run OpenCV's rectified aloeL.jpg / aloeR.jpg pair.")
    parser.add_argument("--data-dir", default="stereo_samples/aloe", help="Download cache folder for --aloe.")
    parser.add_argument("--calib", help="Optional Middlebury 2014 calib.txt for metric depth.")
    parser.add_argument("--gt-pfm", help="Optional Middlebury 2014 disp0.pfm ground truth.")
    parser.add_argument("--rectify", action="store_true", help="Run SIFT + RANSAC F uncalibrated rectification (ignored if --calib is set).")
    parser.add_argument("--stem", help="Output filename prefix (default: aloe or left image stem).")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved outputs.")
    parser.add_argument("--max-dim", type=int, default=640, help="Max input image side (px).")
    parser.add_argument("--bm-block-size", type=int, default=15, help="Odd block size >= 5 for StereoBM.")
    parser.add_argument("--sgbm-block-size", type=int, default=5, help="Odd block size (3-11) for StereoSGBM.")
    parser.add_argument("--sgbm-mode", choices=["3WAY", "HH4", "SGBM", "HH"], default="3WAY", help="StereoSGBM aggregation mode.")
    parser.add_argument("--num-disp", type=int, default=96, help="Disparity search range (positive multiple of 16; ignored if --calib is set).")
    parser.add_argument("--lrc-max-diff", type=float, default=1.5, help="Left-right consistency tolerance (px).")
    parser.add_argument("--speckle-window", type=int, default=100, help="Max speckle region size to suppress.")
    parser.add_argument("--speckle-range", type=int, default=2, help="Max disparity variation inside a speckle region.")
    parser.add_argument("--uniqueness-ratio", type=int, default=10, help="Cost margin percentage (0-99).")
    parser.add_argument("--bad-thresh-1", type=float, default=1.0, help="First bad-pixel error threshold (px).")
    parser.add_argument("--bad-thresh-2", type=float, default=2.0, help="Second bad-pixel error threshold (px).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.aloe:
        left_path, right_path = download_aloe_pair(Path(args.data_dir))
        stem = args.stem or "aloe"
    elif args.left and args.right:
        left_path, right_path = Path(args.left), Path(args.right)
        stem = args.stem or left_path.stem
    else:
        raise SystemExit("Provide either --aloe or both --left and --right.")

    if args.max_dim < 2:
        raise ValueError("--max-dim must be >= 2.")
    if args.bm_block_size < 5 or args.bm_block_size % 2 == 0:
        raise ValueError("--bm-block-size must be odd and >= 5.")
    if args.sgbm_block_size < 1 or args.sgbm_block_size % 2 == 0:
        raise ValueError("--sgbm-block-size must be odd and >= 1.")
    if args.num_disp <= 0 or args.num_disp % 16 != 0:
        raise ValueError("--num-disp must be positive and divisible by 16.")
    if args.lrc_max_diff <= 0:
        raise ValueError("--lrc-max-diff must be > 0.")
    if not (0 <= args.uniqueness_ratio < 100):
        raise ValueError("--uniqueness-ratio must be in [0, 99] (100 triggers a division-by-zero bug in 3WAY/HH4).")

    run_pipeline(
        left_path=left_path,
        right_path=right_path,
        out_dir=Path(args.out_dir),
        stem=stem,
        calib_path=Path(args.calib) if args.calib else None,
        gt_pfm_path=Path(args.gt_pfm) if args.gt_pfm else None,
        rectify=args.rectify,
        max_dim=args.max_dim,
        bm_block_size=args.bm_block_size,
        sgbm_block_size=args.sgbm_block_size,
        sgbm_mode=args.sgbm_mode,
        fallback_num_disp=args.num_disp,
        lrc_max_diff=args.lrc_max_diff,
        speckle_window=args.speckle_window,
        speckle_range=args.speckle_range,
        uniqueness_ratio=args.uniqueness_ratio,
        bad_t1=args.bad_thresh_1,
        bad_t2=args.bad_thresh_2,
    )


if __name__ == "__main__":
    main()
