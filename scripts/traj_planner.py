import os, sys, importlib.util, numpy as np
import json
def load_module_from(path, name):
    # 从指定路径动态加载模块（避免触发包级 __init__.py）
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

import ast

def parse_ranges_txt(ranges_txt_path: str):
    """
    解析 ranges.txt，返回 dict:
      { model_id: [[z_low, z_high], [z_low, z_high], ...], ... }
    - 跳过 '文件损坏' 等无效行
    - 支持行尾注释（# 之后的内容自动忽略）
    """
    result = {}
    with open(ranges_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "文件损坏" in s:
                continue
            if ":" not in s:
                continue
            s = s.split("#", 1)[0].strip()
            try:
                key, val = s.split(":", 1)
                model = key.strip()
                rhs = val.strip()
                ranges = ast.literal_eval(rhs)
                good = []
                for item in ranges:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        try:
                            lo = float(item[0]); hi = float(item[1])
                            good.append([lo, hi])
                        except:
                            pass
                if good:
                    result[model] = good
            except Exception:
                pass
    return result

# 导入 navigation 模块
NAV_PATH = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/tasks/nav/navigation.py"
nav_mod = load_module_from(NAV_PATH, "nav_navigation")
Planner = nav_mod.Planner
TrajOpt = nav_mod.TrajOpt
visualize_final_smoothed_path = nav_mod.visualize_final_smoothed_path
visualize_multiple_smoothed_paths = nav_mod.visualize_multiple_smoothed_paths

# 导入 map_with_semseg
map_mod = load_module_from("/home/terry/obj_assets/scripts/map_with_sem.py", "map_with_sem")
map_with_semseg = map_mod.map_with_semseg

semantic_cloud_model_name = "runway_only"  # 当前处理的模型名称

cfg = type("cfg", (), {})()
cfg.floor_ranges = [[-1, 2]]
cfg.ply_path = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/assets/runway_only/{semantic_cloud_model_name}.ply"
cfg.semseg_json = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/assets/{semantic_cloud_model_name}_tsdf.json"
cfg.save_dir = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/results_{semantic_cloud_model_name}"
cfg.category_mapping = f"/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport/data/mappings/category_mapping.tsv"

ignore_labels = [
    "misc", "object", "objects", "unlabeled", "none", "void", "floor", "wall",
    "railing", "ceiling", "stairs", "picture", "lighting", "chest_of_drawers"
]

mapper = map_with_semseg(cfg, ignore_labels, occ_resolution=0.1, obstacle_rel_height=1.0, downsample_factor=2)
input_pack_for_planner = mapper.simpler_get_floor_data(f_idx=0, use_downsampled=True)
downsampled_tsdf = input_pack_for_planner["tsdf_map"]
map_info = input_pack_for_planner["map_info"]
if downsampled_tsdf is None or map_info is None:
    raise RuntimeError("楼层数据缺失: tsdf_map 或 map_info 为空。")

print("TSDF shape:", downsampled_tsdf.shape,"TSDF dtype:", downsampled_tsdf.dtype)
print("map_info:", map_info)

# 初始化 Planner
planner = Planner(downsampled_tsdf, map_info)
# 初始化sampled point list 来存储候选点
sampled_points = []
#========================================================
# 自动采样候选点
#========================================================

# # 采样候选点（可作为起点或终点）
# for i in range(50000):
#     point = planner.sample_one_in_allowed()  # 从允许区域随机采样
#     sampled_points.append(point)

# print("采样完成！")

#========================================================
# 手动导入txt文件为候选点
#========================================================
with open("/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/middle_lane_results/picking_list.txt", "r") as f:
    for line in f:
        line = line.strip() #去掉txt文件开头和结尾的空白字符(空格、换行符 \n、制表符等）
        if not line:  # skip empty line
            continue
        x, y, z = map(float, line.split(","))  # split by comma,把后面序列里的每个str 都应用一次float()转为float
        sampled_points.append((x, y, z)) #在列表末尾追加一个元素(三元组)

# =======================================================
# 导出采样点（JSON + PLY）
# =======================================================
from plyfile import PlyData, PlyElement

def save_points_json(points_xy_or_xyz: np.ndarray, out_path: str, z_fill: float | None = None):
    """保存点集为 JSON，格式 {"points": [[x,y,z], ...]}"""
    pts = np.asarray(points_xy_or_xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"点集维度错误: {pts.shape}")
    if pts.shape[1] == 2:
        z = 0.0 if z_fill is None else float(z_fill)
        pts = np.hstack([pts, np.full((pts.shape[0], 1), z, dtype=np.float32)])
    with open(out_path, "w") as f:
        json.dump({"points": pts.tolist()}, f, indent=2)

def save_points_ply(points_xy_or_xyz: np.ndarray, out_path: str, binary: bool = True):
    """保存点集为 PLY，包含 XYZ"""
    pts = np.asarray(points_xy_or_xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"点集维度错误: {pts.shape}")
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((pts.shape[0], 1), dtype=np.float32)])
    n = pts.shape[0]
    verts = np.empty(n, dtype=[("x","f4"),("y","f4"),("z","f4")])
    verts["x"], verts["y"], verts["z"] = pts[:,0], pts[:,1], pts[:,2]
    PlyData([PlyElement.describe(verts, "vertex")], text=not binary).write(out_path)

def z_from_floor_range(floor_range):
    """根据楼层范围，返回一个常数 z（这里取 z_low+1.0）"""
    z_low, _ = float(floor_range[0]), float(floor_range[1])
    return z_low + 1.0

# 导出采样点
sampled_np = np.asarray(sampled_points, dtype=np.float32)
z0 = z_from_floor_range(cfg.floor_ranges[0])
points_json_path = os.path.join(cfg.save_dir, f"sampled_points_{semantic_cloud_model_name}.json")
points_ply_path  = os.path.join(cfg.save_dir, f"sampled_points_{semantic_cloud_model_name}.ply")
save_points_json(sampled_np, points_json_path, z_fill=z0)
save_points_ply(sampled_np, points_ply_path)
print(f"✅ 采样点 JSON 已保存：{points_json_path}")
print(f"✅ 采样点 PLY 已保存：{points_ply_path}")

# =======================================================
# 自动路径规划并且平滑
# =======================================================
# import json  
# target_paths = 200           # 目标生成的有效路径数量
# max_attempts = 500           # 最大尝试次数（避免死循环）
# generated_counter = 0        # 已成功生成的路径数
# attempts = 0                 # 已尝试次数
# name_counter = 0             # 用于路径命名计数
# traj_opt = TrajOpt()
# smoothed_paths_json = []     # 保存所有平滑路径的列表

# while generated_counter < target_paths and attempts < max_attempts:
#     attempts += 1

#     # 1) 随机选择一对起点和终点（限制最小距离为 10.0 米）
#     start_point, end_point = planner.pick_two_points(
#         sampled_points, start_point=None, end_point=None, min_distance=10.0  
#     )

#     # 2) 用 A* 生成路径
#     path = planner.generate(start_point, end_point)
#     if path is None or len(path) < 2:
#         continue  # A* 失败

#     # 3) 样条曲线平滑
#     smoothed_path = traj_opt.cubic_spline_smoothing(path)
#     if smoothed_path is None or len(smoothed_path) < 2:
#         continue

#     # 4) 计算路径长度，过滤掉过短路径
#     path_length = TrajOpt.calculate_path_length(smoothed_path)
#     if path_length < 7.0:
#         continue

#     # 5) 组装为 [x,y,z]，z=0
#     z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
#     smoothed_xyz = np.hstack([smoothed_path.astype(np.float32), z])

#     # 6) 收集到 JSON
#     name_counter += 1
#     smoothed_paths_json.append({
#         "name": f"smoothed_path_{name_counter}",
#         "start": [float(start_point[0]), float(start_point[1])],
#         "end":   [float(end_point[0]),   float(end_point[1])],
#         "path_length": float(path_length),
#         "points": smoothed_xyz.tolist()
#     })
#     generated_counter += 1

# print(f"完成：生成 {generated_counter} 条有效路径，共尝试 {attempts} 次")
# if generated_counter < target_paths:
#     print("提示：有效路径数不足，可能是地图可行区域/采样策略限制了起终点组合。")
#========================================================
# =======================================================
# 可视化采样点
# =======================================================
# planner.visualize_sampled(
#     downsampled_tsdf, 
#     np.array(sampled_points), 
#     map_info, 
#     f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/results_{semantic_cloud_model_name}/sampled_points_collection_{semantic_cloud_model_name}.png"
# )

# # ===== 单条路径的可视化 =====
# # if path is not None:
# #     smoothed_path = traj_opt.cubic_spline_smoothing(path)
# #     z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
# #     smoothed = np.hstack([smoothed_path.astype(np.float32), z])
# #     name_counter += 1
# #     np.save(f"smoothed_path_{semantic_cloud_model_name}" + str(name_counter) + ".npy", smoothed)
# #     print("✅ Saved smoothed_path.npy:", smoothed.shape)
# #
# #     final_img_path = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/final_path.png"  # 可视化输出路径
# #     os.makedirs(os.path.dirname(final_img_path), exist_ok=True)
# #     visualize_final_smoothed_path(
# #         downsampled_tsdf,
# #         map_info,
# #         path,
# #         smoothed_path,
# #         start_point,
# #         end_point,
# #         save_path=final_img_path,
# #     )
# #     print(f"📷 Saved figure to: {final_img_path}")
# # else:
# #     print("A* 未找到路径：检查 start/end 是否在可通行区，以及 map_info 的 origin/resolution 是否与该 TSDF 对齐。")

# # ===== 根据楼层范围，给路径点统一填充常数 z，并保存 JSON =====

# # 如果前面已经定义过 z_from_floor_range，这里不要重复定义
# # def z_from_floor_range(floor_range):
# #     """
# #     floor_range: [z_low, z_high]
# #     这里取 z_low + 1.0（例如人物模型腿长约 1m）
# #     """
# #     z_low, _ = float(floor_range[0]), float(floor_range[1])
# #     return z_low + 1.0

# # 计算本层统一使用的 z0（例如地板上方 1m）
# z0 = z_from_floor_range(cfg.floor_ranges[0])

# # 遍历所有平滑路径，为每个点补/改 z，并记录 floor_z
# for path_dict in smoothed_paths_json:
#     pts = np.array(path_dict["points"], dtype=np.float32)
#     if pts.shape[1] == 3:
#         # 如果已有 z 列，则直接改为 z0
#         pts[:, 2] = float(z0)
#     else:
#         # 如果只有 x,y，则追加 z 列
#         z_col = np.full((pts.shape[0], 1), float(z0), dtype=np.float32)
#         pts = np.hstack([pts, z_col])
#     path_dict["points"] = pts.tolist()
#     path_dict["floor_z"] = float(z0)

# # 输出路径 JSON（包含每条路径的 points/start/end/path_length/floor_z）
# json_out = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/results_{semantic_cloud_model_name}/smoothed_paths_{semantic_cloud_model_name}.json"
# with open(json_out, "w") as f:
#     json.dump(smoothed_paths_json, f, indent=2)
# print(f"✅ Saved JSON with {len(smoothed_paths_json)} paths (z={z0}) -> {json_out}")

# # ===== 叠加绘制多条路径，保存一张汇总图 =====
# all_paths_png = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/results_{semantic_cloud_model_name}/all_paths_{semantic_cloud_model_name}.png"
# visualize_multiple_smoothed_paths(
#     downsampled_tsdf, map_info, smoothed_paths_json, save_path=all_paths_png,
#     title=f"All Smoothed Paths - {semantic_cloud_model_name}"
# )
# print(f"✅ 多路径叠加图已保存：{all_paths_png}")

# =======================================================
# 手动导入waypoints 并且 平滑
# =======================================================
import json
import numpy as np
from pathlib import Path

# ====== config ======
waypoints_in_txt = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/middle_lane_results/picking_list_single_path.txt"
target_ds = 0.50  # desired arc-length spacing for resampling; change as needed
traj_opt = TrajOpt()
smoothed_paths_json = []     # 保存所有平滑路径的列表
# ====================

def load_xyz_txt(path: str) -> np.ndarray:
    """Read 'x,y,z' lines into (N,3) float array."""
    pts = []
    start_point = ()
    end_point = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            x, y, z = map(float, s.split(","))
            pts.append((x, y, z))
    start_point = pts[0]
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] < 2:
        raise ValueError("Need at least 2 waypoints for interpolation.")
    
    end_point = pts[-1] 
    return arr, start_point, end_point


def cumulative_arclength(P: np.ndarray) -> np.ndarray:
    """Return cumulative arc length (N,) for a polyline."""
    d = np.linalg.norm(P[1:] - P[:-1], axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    return s

def dedup_consecutive(P: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Remove consecutive duplicates to avoid zero-length segments."""
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[i-1]) > eps:
            keep.append(i)
    return P[keep]

def dedup_consecutive(P: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Remove consecutive duplicates to avoid zero-length segments."""
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[i-1]) > eps:
            keep.append(i)
    return P[keep]

def lerp_resample(P: np.ndarray, ds: float) -> np.ndarray:
    """
    Linear interpolation along arc length at uniform spacing ds.
    Returns (M,3).
    """
    P = dedup_consecutive(P)
    s = cumulative_arclength(P)
    total = s[-1]
    if total < 1e-9:
        # Degenerate path: all points same
        return P[:1].copy()
    num = max(2, int(np.floor(total / ds)) + 1)
    s_new = np.linspace(0.0, total, num=num)  # uniform by arc length

    # Interpolate each coordinate independently
    x_new = np.interp(s_new, s, P[:, 0])
    y_new = np.interp(s_new, s, P[:, 1])
    z_new = np.interp(s_new, s, P[:, 2])
    return np.stack([x_new, y_new, z_new], axis=1)

def save_json(points_xyz: np.ndarray, out_path: str):
    """Save as JSON list of [x, y, z]."""
    data = points_xyz.tolist()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# load txt 文件 进P
P,start_point,end_point = load_xyz_txt(waypoints_in_txt)
smoothed_xyz = lerp_resample(P, target_ds)

in_path = Path(waypoints_in_txt)
out_json = str(in_path.with_name(in_path.stem + f"_smoothed_ds{target_ds:.2f}.json"))
save_json(smoothed_xyz, out_json)

print(f"Input points: {len(P)}")
print(f"Smoothed points: {len(smoothed_xyz)}")
print(f"Saved: {out_json}")

all_paths_png = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/results_{semantic_cloud_model_name}/all_paths_{semantic_cloud_model_name}.png"

visualize_final_smoothed_path(
        downsampled_tsdf,
        map_info,
        P,
        smoothed_xyz,
        start_point,
        end_point,
        save_path=all_paths_png,
    )
print(f"✅ 多路径叠加图已保存：{all_paths_png}")


