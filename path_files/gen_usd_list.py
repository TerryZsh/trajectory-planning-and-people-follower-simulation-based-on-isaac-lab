#!/usr/bin/env python3
from pathlib import Path

# USD 根目录
root = Path.home() / "isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd"

# 输出文件
out_file = Path.home() / "isaac_people-master/path_files/usd_models.txt"

usd_paths = []

for item in sorted(root.iterdir()):
    if not item.is_dir():
        continue
    usd_file = item / f"{item.name}.usd"
    if usd_file.exists():
        usd_paths.append(str(usd_file))

with open(out_file, "w", encoding="utf-8") as f:
    f.write("\n".join(usd_paths))

print(f"[OK] 共找到 {len(usd_paths)} 个 USD 文件")
print(f"[OK] 已保存到 {out_file}")
