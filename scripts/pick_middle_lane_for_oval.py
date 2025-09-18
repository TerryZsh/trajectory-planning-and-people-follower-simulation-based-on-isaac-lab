#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对闭合椭圆跑道，自动分割出中间道
输入: 跑道点云 JSON ({"points": [[x,y,z], ...]})
输出: 中间道 JSON + PLY

# ========================================效果仍不理想===========================================
"""

import argparse, json, os
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from plyfile import PlyData, PlyElement

def save_points_json(points, out_path):
    with open(out_path, "w") as f:
        json.dump({"points": points.tolist()}, f, indent=2)

def save_points_ply(points, out_path):
    verts = np.empty(points.shape[0], dtype=[("x","f4"),("y","f4"),("z","f4")])
    verts["x"], verts["y"], verts["z"] = points[:,0], points[:,1], points[:,2]
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(out_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-json", required=True, help="输入跑道点云 JSON")
    parser.add_argument("--out-json", required=True, help="输出中间道 JSON")
    parser.add_argument("--out-ply", required=True, help="输出中间道 PLY")
    parser.add_argument("--grid-res", type=float, default=0.05, help="栅格分辨率 (米/像素)")
    args = parser.parse_args()

    # 读取输入点
    with open(args.in_json) as f:
        data = json.load(f)
    pts = np.array(data["points"], dtype=np.float32)
    xy = pts[:, :2]

    # 栅格化
    min_xy, max_xy = xy.min(axis=0), xy.max(axis=0)
    size = np.ceil((max_xy - min_xy) / args.grid_res).astype(int) + 3
    grid = np.zeros((size[1], size[0]), dtype=np.uint8)

    # 投影到像素坐标
    pix = ((xy - min_xy) / args.grid_res).astype(int)
    grid[pix[:,1], pix[:,0]] = 1

    # 距离变换
    dist = ndimage.distance_transform_edt(grid)

    

    
    

    mask = (grid > 0).astype(np.uint8)                # 环形带（0/1）
    filled = ndimage.binary_fill_holes(mask).astype(np.uint8)  # 填洞得到实心盘

    # 到“外边界”的距离：在盘内算到盘外(0)的距离
    dist_outer = ndimage.distance_transform_edt(filled)

    # 1) 内侧洞 = 填充后整体 - 原始跑道带
    inner_hole = (filled == 1) & (mask == 0)

    # 2) 对非洞区域算到洞的距离
    dist_inner = ndimage.distance_transform_edt(inner_hole == 0)



    # 仅在环形带上计算 u
    eps = 1e-6
    den = dist_inner + dist_outer + eps
    u_map = np.zeros_like(den, dtype=np.float32)
    u_map[mask == 1] = dist_inner[mask == 1] / den[mask == 1]   # 0=贴内侧，1=贴外侧

    # 取中间带（按需微调阈值）
    low_ratio, high_ratio = 0.40, 0.60
    middle_mask = (mask == 1) & (u_map >= low_ratio) & (u_map <= high_ratio)

    # 反查点
    keep = []
    h, w = middle_mask.shape
    for p, q in zip(pts, pix):
        x, y = q[0], q[1]
        if 0 <= x < w and 0 <= y < h and middle_mask[y, x]:
            keep.append(p)
    keep = np.array(keep, dtype=np.float32)
    print(f"[I] 输入点数: {len(pts)} -> 保留中间道点数: {len(keep)}")


    import matplotlib.pyplot as plt

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.title("Binary mask")
    plt.imshow(grid, origin="lower", cmap="gray")

    plt.subplot(1,2,2)
    plt.title("Distance transform")
    plt.imshow(dist, origin="lower", cmap="jet")
    plt.colorbar()
    plt.show()
    plt.figure(figsize=(12,5))

    plt.subplot(1,3,1); plt.title("mask"); plt.imshow(mask, origin="lower", cmap="gray")
    plt.subplot(1,3,2); plt.title("u_map (0 inner → 1 outer)"); plt.imshow(u_map, origin="lower", vmin=0, vmax=1); plt.colorbar()
    plt.subplot(1,3,3); plt.title("middle band"); plt.imshow(middle_mask, origin="lower", cmap="gray")
    plt.tight_layout(); plt.show()

    plt.imshow(inner_hole, origin="lower", cmap="gray")
    plt.title("inner_hole (跑道内侧空洞)")
    plt.show()

    # 保存结果
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    save_points_json(keep, args.out_json)
    save_points_ply(keep, args.out_ply)
    print(f"[✓] Saved middle lane JSON: {args.out_json}")
    print(f"[✓] Saved middle lane PLY : {args.out_ply}")

if __name__ == "__main__":
    main()
