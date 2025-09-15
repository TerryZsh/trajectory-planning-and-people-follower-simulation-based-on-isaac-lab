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

# 动态加载 map_with_sem.py（你这段保留）
map_mod = load_module_from("/home/terry/obj_assets/scripts/map_with_sem.py", "map_with_sem")
map_with_semseg = map_mod.map_with_semseg

cfg = type("cfg", (), {})()
cfg.floor_ranges = [[-3.6, 0.8], [0, 2.5], [3.1, 6]]
cfg.ply_path = "/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport_ply" \
"/5q7pvUzZiYa_semantic.ply"  
cfg.category_mapping = "/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport/data/mappings/category_mapping.tsv"
cfg.semseg_json = "/home/terry/obj_assets/nav_isaaclab/assets/matterport_env/matterport_seg_json" \
"/5q7pvUzZiYa.semseg.json" 
cfg.save_dir = "/home/terry/obj_assets/scripts/result" \
"/5q7pvUzZiYa"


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

# 定义起点和终点（世界坐标）
start_point = [10, 1.5]   
end_point = [20.0, 2.0]     
#end_point = [8.5, 0.0]    


planner = Planner(downsampled_tsdf, map_info)  # truncation_distance 用默认 0.5
traj_opt = TrajOpt()
path = planner.generate(start_point, end_point)

if path is not None:
    smoothed_path = traj_opt.cubic_spline_smoothing(path)
    z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
    smoothed = np.hstack([smoothed_path.astype(np.float32), z])
    np.save("smoothed_path.npy", smoothed)
    print("✅ Saved smoothed_path.npy:", smoothed.shape)

    final_img_path = "/home/terry/Intern_doc/isaac_people-master/nav_isaaclab/point_cloud_results/final_path.png" #可视化路径输出path
    os.makedirs(os.path.dirname(final_img_path), exist_ok=True)
    visualize_final_smoothed_path(
            downsampled_tsdf,
            map_info,
            path,
            smoothed_path,
            start_point,
            end_point,
            save_path=final_img_path,
        )
    print(f"📷 Saved figure to: {final_img_path}")
else:
    print("A* 未找到路径：检查 start/end 是否在可通行区，以及 map_info 的 origin/resolution 是否与该 TSDF 对齐。")