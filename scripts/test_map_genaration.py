#!/usr/bin/env python3

import argparse
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from isaaclab.app import AppLauncher

# create argparser
parser = argparse.ArgumentParser(description="Show real_world scene only in Isaac Sim.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--scence", type=str, default="matterport", help="which scence to choice.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
import utils.cli_args as cli_args
cli_args.add_rsl_rl_args(parser)
args_cli = parser.parse_args()
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.asset.gen.omap")

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from dataclasses import dataclass
from nav_isaaclab.tasks.nav import Maps
from nav_isaaclab.tasks.nav import Planner, TrajOpt, visualize_final_smoothed_path

import numpy as np
# 定义资产路径
realworld_usdpath = os.path.abspath(os.path.join(os.path.dirname(__file__), "../nav_isaaclab/assets"))

@dataclass
class SceneOnlyCfg(InteractiveSceneCfg):
    """Configuration for scene only without robot."""
    
    # 地面
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(
            color=(1.0, 1.0, 1.0),
            intensity=1000.0,
        ),
    )

    # 办公室场景
    office = AssetBaseCfg(
        prim_path="/World/office",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(realworld_usdpath, "realworld_env/realworld_usd/office.usdc"),
            scale=(1.0, 1.0, 1.0),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0), 
            rot=(0.7071, 0.7071, 0, 0),
        ),
    )

from nav_isaaclab.assets.matterport_env.matterport.config import MatterportImporterCfg

class MatterportOnlyCfg(InteractiveSceneCfg):
    terrain = MatterportImporterCfg(
        prim_path="/World/matterport",
        terrain_type="matterport",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        # obj_filepath=os.path.join("/home/zhangfeng/IsaacNav/nav_isaaclab/assets/matterport_env/matterport_usd/UwV83HsGsw3/UwV83HsGsw3.usd"),
        #   
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/17DRP5sb8fy/17DRP5sb8fy.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/1LXtFkjw3qL/1LXtFkjw3qL.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/1pXnuDYAj8r/1pXnuDYAj8r.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/29hnd4uzFmX/29hnd4uzFmX.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/2azQ1b91cZZ/2azQ1b91cZZ.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/2n8kARJN3HM/2n8kARJN3HM.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/2t7WUuJeko7/2t7WUuJeko7.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/5LpN3gDmAk7/5LpN3gDmAk7.usd
        # /home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/5ZKStnWn8Zo/5ZKStnWn8Zo.usd
        # 
        #  
        obj_filepath=os.path.join("/home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/5q7pvUzZiYa/5q7pvUzZiYa.usd"),
        groundplane=False,
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(
            color=(1.0, 1.0, 1.0),
            intensity=1000.0,
        ),
    )

import numpy as np
from typing import List

def main():
    """Main function."""
    
    # Initialize the simulation context
    sim_cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(sim_cfg)
    
    if args_cli.scence == 'matterport':
        scene_cfg = MatterportOnlyCfg(num_envs=args_cli.num_envs, env_spacing=2.5)
        scene = InteractiveScene(scene_cfg)
        prim_path="/World/matterport"
    else:
        scene_cfg = SceneOnlyCfg(num_envs=args_cli.num_envs, env_spacing=2.5)
        scene = InteractiveScene(scene_cfg)
        prim_path="/World/office"

    
    # Set main camera
    sim.set_camera_view([5.0, 5.0, 3.0], [0.0, 0.0, 1.0])
    
    # Play the simulator
    sim.reset()
    
    gen_map = Maps(0.05, prim_path, init_x = 0, init_y= 0, init_z = 0.5, min_z=0)
    # gen_map.plot_occupancy_map_from_points()
    # gen_map.visualize_grid_comparison()
    # gen_map.generate_occupancy_map_from_buffer()
    import datetime
    save_dir = "/home/wangzejin/isaac_people-master/comparison_pics/5q7pvUzZiYa"  ## 此处修改两种图的save path
    # 生成时间戳
    ts = datetime.datetime.now().strftime("%Y%m%d_%H_%M_%S")

    # 名字+时间戳命名
    grid_img_path  = os.path.join(save_dir, f"grid_comparison_{ts}.png")
    final_img_path = os.path.join(save_dir, f"final_path_{ts}.png")

    gen_map.visualize_grid_comparison(grid_img_path)
    downsampled_tsdf = gen_map.generate_navigation_map()
    # 定义起点和终点（世界坐标）
    start_point = [0.0, 2.0]   
    end_point = [20.0, 0.0]    
    #end_point = [8.5, 0.0]    
    planner = Planner(downsampled_tsdf, gen_map.downsampled_info)
    traj_opt = TrajOpt()
    path = planner.generate(start_point, end_point)
    if path is not None:
        smoothed_path = traj_opt.cubic_spline_smoothing(path) # 仿真环境下用于导航的转换
        # 保存
        height = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
        smoothed_path = np.hstack([smoothed_path, height])
        np.save("smoothed_path.npy", smoothed_path.astype(np.float32))
        print("✅ Saved smoothed_path.npy:", smoothed_path.shape)
        # # smoothed_path: shape (P,2), columns = (x,z)

        # # 给它补一列 y，高度可以设为 0.0
        # y_col = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)

        # # 合并成 (P,3) -> (x, z, y)
        # smoothed_path_xyz = np.hstack([smoothed_path, y_col])

        # # 保存
        # np.save("smoothed_path.npy", smoothed_path_xyz.astype(np.float32))
        # print("✅ Saved smoothed_path.npy:", smoothed_path_xyz.shape)



        visualize_final_smoothed_path(
            downsampled_tsdf,
            gen_map.downsampled_info,
            path,
            smoothed_path,
            start_point,
            end_point,
            final_img_path
        )
    while simulation_app.is_running():
        scene.update(dt=sim_cfg.dt)
        
        sim.step()


if __name__ == "__main__":
    main()
    simulation_app.close()
