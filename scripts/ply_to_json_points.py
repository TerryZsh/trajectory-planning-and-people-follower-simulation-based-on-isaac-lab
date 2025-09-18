#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 PLY 点云转换为 JSON 点集，格式:
{
  "points": [[x,y,z], [x,y,z], ...]
}
"""

import argparse, json
import numpy as np
from plyfile import PlyData

def ply_to_json(in_ply, out_json):
    # 读取 PLY
    plydata = PlyData.read(in_ply)
    v = plydata['vertex']

    # 尝试读取 x,y,z
    x = np.asarray(v['x'], dtype=np.float32)
    y = np.asarray(v['y'], dtype=np.float32)
    z = np.asarray(v['z'], dtype=np.float32)

    pts = np.stack([x, y, z], axis=1)

    # 保存为 JSON
    data = {"points": pts.tolist()}
    with open(out_json, "w") as f:
        json.dump(data, f, indent=2)

    print(f"[✓] Saved {pts.shape[0]} points -> {out_json}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_ply", required=True, help="输入 PLY 文件路径")
    parser.add_argument("--out", dest="out_json", required=True, help="输出 JSON 文件路径")
    args = parser.parse_args()

    ply_to_json(args.in_ply, args.out_json)
