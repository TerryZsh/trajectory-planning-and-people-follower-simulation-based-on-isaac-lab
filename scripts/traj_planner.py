import os, sys, importlib.util, numpy as np

def load_module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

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

semantic_cloud_model_name = "5q7pvUzZiYa" # 输入需要轨迹规划的语义点云模型的名称 后续直接遍历 ranges.txt

cfg = type("cfg", (), {})()
cfg.floor_ranges = [[-3.6, 0.8], [0, 2.5], [3.1, 6]]
cfg.ply_path = f"/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport_ply/{semantic_cloud_model_name}_semantic.ply"
cfg.semseg_json = f"/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport_seg_json/{semantic_cloud_model_name}.semseg.json"
cfg.save_dir = f"/home/terry/obj_assets/scripts/result/{semantic_cloud_model_name}"
cfg.category_mapping = "/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport/data/mappings/category_mapping.tsv"


ignore_labels = [
    "misc", "object", "objects", "unlabeled", "none", "void", "floor", "wall",
    "railing", "ceiling", "stairs", "picture", "lighting", "chest_of_drawers"
]

mapper = map_with_semseg(cfg, ignore_labels)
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

# 循环采样 20 次
for i in range(1000):
    point = planner.sample_one_in_allowed()  # 从允许区域采样一个点
    sampled_points.append(point)  # 保存采样点

print("采样完成！")

import json  # 顶部已有则忽略

name_counter = 0
smoothed_paths_json = []   # 新增：收集多条平滑路径（给 JSON + 多路径可视化用）
traj_opt = TrajOpt()       

for i in range(200):  # 指定生成的路径数量(=i)
    start_point, end_point = planner.pick_two_points(
        sampled_points, start_point=[0,0], end_point=[10,0], min_distance=7.0
    )

    path = planner.generate(start_point, end_point)
    if path is None or len(path) < 2:
        print("A* 未找到路径：检查 start/end 是否在可通行区，以及 map_info 的 origin/resolution 是否与该 TSDF 对齐。")
        continue

    # 平滑（不做单条可视化，只收集）
    smoothed_path = traj_opt.cubic_spline_smoothing(path)
    if smoothed_path is None or len(smoothed_path) < 2:
        print("平滑失败或点数不足，跳过该条。")
        continue

    # 扩展 z=0，存 JSON 用 [x,y,z]（如果只想 2D，也可以改成只存 [x,y]）后续根据ranges.txt 里的z 值自动搜索修改
    z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
    smoothed_xyz = np.hstack([smoothed_path.astype(np.float32), z])

    

    # 计算路径长度
    path_length = TrajOpt.calculate_path_length(smoothed_path)

    smoothed_paths_json.append({
        "name": f"smoothed_path_{name_counter}",
        "start": [float(start_point[0]), float(start_point[1])],
        "end":   [float(end_point[0]),   float(end_point[1])],
        "path_length": float(path_length),
        "points": smoothed_xyz.tolist()
    })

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


