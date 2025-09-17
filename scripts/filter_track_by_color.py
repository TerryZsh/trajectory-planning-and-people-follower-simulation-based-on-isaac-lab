#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter red track points from a PLY (XYZRGB) and write a new PLY with only those points.

Usage:
  python filter_track_by_color.py --in topfloor_runway_post.ply --out track_only.ply \
      --sat-min 60 --val-min 60 --alpha 0.06

Notes:
- Keeps only vertices (no faces). Coordinates are unchanged (same world frame).
- If later mapping to TSDF grid, use your map_info (origin, resolution) to index.
"""

import argparse
import numpy as np
from plyfile import PlyData, PlyElement

# --- Optional OpenCV for robust RGB->HSV ---
try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False
    import colorsys


# ---------------- I/O ----------------

def load_xyz_rgb_from_ply(ply_path):
    """Load XYZ and RGB (uint8) from PLY vertex table. Returns (N,3) float32, (N,3) uint8."""
    ply = PlyData.read(ply_path)
    v = ply["vertex"]

    # XYZ
    xyz = np.vstack([v["x"], v["y"], v["z"]]).T.astype(np.float32)

    # RGB: handle both (red,green,blue) and (r,g,b)
    if all(k in v.data.dtype.names for k in ("red", "green", "blue")):
        rgb = np.vstack([v["red"], v["green"], v["blue"]]).T.astype(np.uint8)
    elif all(k in v.data.dtype.names for k in ("r", "g", "b")):
        rgb = np.vstack([v["r"], v["g"], v["b"]]).T.astype(np.uint8)
    else:
        raise ValueError("PLY has no RGB fields (expected red/green/blue or r/g/b).")
    return xyz, rgb


def write_xyz_rgb_to_ply(xyz, rgb, out_path, binary=True):
    """Write vertex-only PLY with XYZ and RGB."""
    assert xyz.shape[0] == rgb.shape[0]
    n = xyz.shape[0]
    verts = np.empty(n, dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1")
    ])
    verts["x"] = xyz[:, 0]
    verts["y"] = xyz[:, 1]
    verts["z"] = xyz[:, 2]
    verts["red"] = rgb[:, 0]
    verts["green"] = rgb[:, 1]
    verts["blue"] = rgb[:, 2]
    el = PlyElement.describe(verts, "vertex")
    PlyData([el], text=not binary).write(out_path)


# -------------- Color mask --------------

def mask_red_hsv(rgb, sat_min=50, val_min=50, h_ranges=((0, 10), (170, 180))):
    """
    Build a boolean mask for "red" using HSV thresholds.
    - sat_min/val_min: suppress gray/dark noise
    - h_ranges: two ranges for red (OpenCV hue in [0,180])
    """
    if HAS_CV2:
        bgr = rgb[:, ::-1].copy()  # RGB->BGR
        hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    else:
        # Fallback without cv2 (slower). hue in [0,360).
        hsv = np.zeros_like(rgb, dtype=np.float32)
        for i, (r, g, b) in enumerate(rgb):
            rr, gg, bb = [c / 255.0 for c in (r, g, b)]
            h, s, v = colorsys.rgb_to_hsv(rr, gg, bb)  # h in [0,1)
            hsv[i] = [h * 180.0, s * 255.0, v * 255.0]
        H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    mask_sv = (S >= sat_min) & (V >= val_min)
    mask_h = np.zeros_like(mask_sv, dtype=bool)
    for h_low, h_high in h_ranges:
        mask_h |= (H >= h_low) & (H <= h_high)
    return mask_sv & mask_h


# -------------- Main pipeline --------------

def run(args):
    xyz, rgb = load_xyz_rgb_from_ply(args.in_path)
    print(f"[I] Loaded: {xyz.shape[0]} points from {args.in_path}")

    # Build red mask
    h_ranges = [(args.h1_low, args.h1_high), (args.h2_low, args.h2_high)]
    mask = mask_red_hsv(
        rgb,
        sat_min=args.sat_min,
        val_min=args.val_min,
        h_ranges=h_ranges
    )

    kept_xyz = xyz[mask]
    kept_rgb = rgb[mask]
    print(f"[I] Red mask kept: {kept_xyz.shape[0]} / {xyz.shape[0]} "
          f"({100.0 * kept_xyz.shape[0] / max(1, xyz.shape[0]):.2f}%)")

    if kept_xyz.shape[0] == 0:
        raise RuntimeError("No points kept by red mask. Try lowering sat/val thresholds or widening hue ranges.")

    # Optional: downsample to lighten the file
    if args.voxel > 0:
        kept_xyz, kept_rgb = voxel_downsample(kept_xyz, kept_rgb, voxel=args.voxel)
        print(f"[I] After voxel downsample({args.voxel} m): {kept_xyz.shape[0]} points")

    write_xyz_rgb_to_ply(kept_xyz, kept_rgb, args.out_path, binary=not args.ascii)
    print(f"[✓] Wrote filtered PLY to: {args.out_path}")
    print("[Hint] Coordinates are unchanged (same world frame as input). "
          "If you need to index into TSDF, convert by map_info (origin, resolution).")


def voxel_downsample(xyz, rgb, voxel=0.05):
    """Simple voxel grid downsample (world meters). Keeps the first point per voxel."""
    if voxel <= 0:
        return xyz, rgb
    # Shift to positive index space
    mins = xyz.min(axis=0)
    idx = np.floor((xyz - mins) / voxel).astype(np.int64)
    key = idx[:, 0] * 73856093 ^ idx[:, 1] * 19349663 ^ idx[:, 2] * 83492791
    # Keep first index per key
    _, unique_idx = np.unique(key, return_index=True)
    unique_idx.sort()
    return xyz[unique_idx], rgb[unique_idx]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Filter red track points from a PLY and save as PLY.")
    ap.add_argument("--in", dest="in_path", required=True, help="Input PLY path (XYZRGB).")
    ap.add_argument("--out", dest="out_path", required=True, help="Output PLY path.")
    ap.add_argument("--sat-min", type=int, default=60, help="HSV S threshold (0-255).")
    ap.add_argument("--val-min", type=int, default=60, help="HSV V threshold (0-255).")
    ap.add_argument("--h1-low",  type=int, default=0,   help="Hue low for red range 1 (0-180).")
    ap.add_argument("--h1-high", type=int, default=10,  help="Hue high for red range 1 (0-180).")
    ap.add_argument("--h2-low",  type=int, default=170, help="Hue low for red range 2 (0-180).")
    ap.add_argument("--h2-high", type=int, default=180, help="Hue high for red range 2 (0-180).")
    ap.add_argument("--voxel", type=float, default=0.0, help="Optional voxel downsample size in meters (0=off).")
    ap.add_argument("--ascii", action="store_true", help="Write ASCII PLY (default is binary).")
    args = ap.parse_args()
    run(args)

# 使用方法:
# python filter_track_by_color.py的路径 \
#   --in /home/terry/Intern_doc/isaac_people-master/nav_isaaclab/assets/topfloor_runway_post.ply \     #输入点云文件
#   --out /home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/runway_track_only.ply \    输出经过filter后的点云文件
#   --sat-min 60 --val-min 60 --h1-low 0 --h1-high 10 --h2-low 170 --h2-high 180 \
#   --voxel 0.03

# 如果结果太“稀”，把 --sat-min/--val-min 降一点；

# 如果夹带非跑道区域，把 --sat-min/--val-min 提高，或缩窄 h1/h2 的范围；

# 点太多就开 --voxel 做体素降采样。