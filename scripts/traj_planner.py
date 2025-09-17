import os, sys, importlib.util, numpy as np

def load_module_from(path, name):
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
    - 支持行尾注释（用 '#' 切掉）
    """
    result = {}
    with open(ranges_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "文件损坏" in s:
                # 直接跳过
                continue
            if ":" not in s:
                continue
            # 切掉注释
            s = s.split("#", 1)[0].strip()
            try:
                key, val = s.split(":", 1)
                model = key.strip()
                rhs = val.strip()
                # 有些行末尾可能带中文备注，前面用 # 已切掉；此处直接 literal_eval
                ranges = ast.literal_eval(rhs)
                # 合法性检查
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
                # 该行解析失败就略过
                pass
    return result

# 直接从文件加载 navigation.py（避免触发包级 __init__.py）
NAV_PATH = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/tasks/nav/navigation.py"
nav_mod = load_module_from(NAV_PATH, "nav_navigation")
Planner = nav_mod.Planner
TrajOpt = nav_mod.TrajOpt
visualize_final_smoothed_path = nav_mod.visualize_final_smoothed_path
visualize_multiple_smoothed_paths = nav_mod.visualize_multiple_smoothed_paths

# 动态加载 map_with_sem.py
map_mod = load_module_from("/home/terry/obj_assets/scripts/map_with_sem.py", "map_with_sem")
map_with_semseg = map_mod.map_with_semseg

semantic_cloud_model_name = "topfloor_runway_post" # 输入需要轨迹规划的语义点云模型的名称 后续直接遍历 ranges.txt

cfg = type("cfg", (), {})()
cfg.floor_ranges = [[-1, 2]]
# cfg.ply_path = f"/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport_ply/{semantic_cloud_model_name}_semantic.ply"
# cfg.semseg_json = f"/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport_seg_json/{semantic_cloud_model_name}.semseg.json"
# cfg.save_dir = f"/home/terry/obj_assets/scripts/result/{semantic_cloud_model_name}"
# cfg.category_mapping = "/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport/data/mappings/category_mapping.tsv"
cfg.ply_path = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results_top_floor/runway_track_only.ply"
cfg.semseg_json = "/home/terry/obj_assets/scripts/result/topfloor_runway_post/runway_track_only_tsdf.json/floor_0_downsampled_tsdf.json"
cfg.save_dir = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results_top_floor"
cfg.category_mapping = "/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport/data/mappings/category_mapping.tsv"

ignore_labels = [
    "misc", "object", "objects", "unlabeled", "none", "void", "floor", "wall",
    "railing", "ceiling", "stairs", "picture", "lighting", "chest_of_drawers"
]

mapper = map_with_semseg(cfg, ignore_labels, occ_resolution=0.1, obstacle_rel_height=1.0, downsample_factor=2)
input_pack_for_planner =  mapper.simpler_get_floor_data(f_idx=0, use_downsampled=True)
downsampled_tsdf = input_pack_for_planner["tsdf_map"]
map_info = input_pack_for_planner["map_info"]
if downsampled_tsdf is None or map_info is None:
    raise RuntimeError("楼层数据缺失:tsdf_map 或 map_info 为空。")

print("TSDF shape:", downsampled_tsdf.shape,"TSDF dtype:", downsampled_tsdf.dtype)
print("map_info:", map_info)




# # 定义起点和终点（世界坐标）
# start_point = [10, 1.5]   
# end_point = [20.0, 2.0]     
# #end_point = [8.5, 0.0]    


planner = Planner(downsampled_tsdf, map_info)  # truncation_distance 用默认 0.5
# 用于存储采样点
sampled_points = []

# 循环采样 1000 次
for i in range(1000):
    point = planner.sample_one_in_allowed()  # 从允许区域采样一个点
    sampled_points.append(point)  # 保存采样点

print("采样完成！")

import json  
target_paths = 200           # 想要的有效路径数量
max_attempts = 500           # 上限，避免极端情况下死循环
generated_counter = 0         # 已生成成功的路径数
attempts = 0                  # 尝试次数
name_counter = 0              # 用来命名
traj_opt = TrajOpt()
smoothed_paths_json = []   # 收集多条平滑路径（给 JSON + 多路径可视化用）

while generated_counter < target_paths and attempts < max_attempts:
    attempts += 1

    #1) 采起终点（min_distance=10.0 已经做了必要条件过滤）
    start_point, end_point = planner.pick_two_points(
    sampled_points, start_point=None, end_point=None, min_distance=10.0  
    )

    
    # 2) A* 生成
    path = planner.generate(start_point, end_point)
    if path is None or len(path) < 2:
        # A* 失败：不计入 generated，直接下一轮
        continue

    # 3) 平滑
    smoothed_path = traj_opt.cubic_spline_smoothing(path)
    if smoothed_path is None or len(smoothed_path) < 2:
        # 平滑失败：不计入 generated
        continue
    # 4) 组装 [x,y,z]
    z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
    smoothed_xyz = np.hstack([smoothed_path.astype(np.float32), z])

    # 5) 长度（用 smoothed 的或 raw 的，看你需求；一般用 smoothed）
    path_length = TrajOpt.calculate_path_length(smoothed_path)
    if path_length < 7.0:
        # 再过滤一次
        continue

    # 6) 收集进 JSON
    name_counter += 1
    smoothed_paths_json.append({
        "name": f"smoothed_path_{name_counter}",
        "start": [float(start_point[0]), float(start_point[1])],
        "end":   [float(end_point[0]),   float(end_point[1])],
        "path_length": float(path_length),
        "points": smoothed_xyz.tolist()
    })

    generated_counter += 1  # 只有成功才 +1

print(f"完成：生成 {generated_counter} 条有效路径，共尝试 {attempts} 次")
if generated_counter < target_paths:
    print("提示：有效路径数不足，可能是地图可行区域/采样策略限制了起终点组合。")


# 可视化已采样的点
planner.visualize_sampled(
    downsampled_tsdf, 
    np.array(sampled_points), 
    map_info, 
    f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/sampled_points_collection_{semantic_cloud_model_name}.png"
)

# ===== 单条路径的可视化 =====
# if path is not None:
#     smoothed_path = traj_opt.cubic_spline_smoothing(path)
#     z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
#     smoothed = np.hstack([smoothed_path.astype(np.float32), z])
#     name_counter += 1
#     np.save(f"smoothed_path_{semantic_cloud_model_name}" + str(name_counter) + ".npy", smoothed)
#     print("✅ Saved smoothed_path.npy:", smoothed.shape)

#     final_img_path = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/final_path.png" #可视化路径输出path
#     os.makedirs(os.path.dirname(final_img_path), exist_ok=True)
#     visualize_final_smoothed_path(
#             downsampled_tsdf,
#             map_info,
#             path,
#             smoothed_path,
#             start_point,
#             end_point,
#             save_path=final_img_path,
#         )
#     print(f"📷 Saved figure to: {final_img_path}")
# else:
#     print("A* 未找到路径：检查 start/end 是否在可通行区，以及 map_info 的 origin/resolution 是否与该 TSDF 对齐。")

def z_from_floor_range(floor_range):
    """
    floor_range: [z_low, z_high]
    取地板高度 z_low + 1.0
    """
    z_low, _ = float(floor_range[0]), float(floor_range[1])
    return z_low + 1.0


json_out = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/smoothed_paths_{semantic_cloud_model_name}.json"
with open(json_out, "w") as f:
    json.dump(smoothed_paths_json, f, indent=2)
print(f"✅ Saved JSON with {len(smoothed_paths_json)} paths -> {json_out}")

# 统一多路径可视化（叠加绘制到一张图）
all_paths_png = f"/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/all_paths_{semantic_cloud_model_name}.png"
visualize_multiple_smoothed_paths(
    downsampled_tsdf, map_info, smoothed_paths_json, save_path=all_paths_png,
    title=f"All Smoothed Paths - {semantic_cloud_model_name}"
)


