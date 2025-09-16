#!/usr/bin/env python3

import argparse
import sys
import os
import gzip, json
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Show robot in Isaac Sim.")
parser.add_argument("--task", type=str, default="h1_matterport_vision", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--use_cnn", action="store_true", default=None, help="Name of the run folder to resume from.")
parser.add_argument("--arm_fixed", action="store_true", default=False, help="Fix the robot's arms.")
parser.add_argument("--use_rnn", action="store_true", default=False, help="Use RNN in the actor-critic model.")
parser.add_argument("--episode_index", default=800, type=int, help="Episode index.")

import utils.cli_args as cli_args
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

# ---- Matterport USD root (change if needed) ----
DEFAULT_MATTERPORT_ROOT = os.path.expanduser(
    "~/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd"
)

# ---- New CLI args ----
parser.add_argument("--usd_path", type=str, default=None, help="Absolute USD file path")
parser.add_argument("--scene_id", type=str, default=None, help="Scene folder name (e.g., 17DRP5sb8fy)")
parser.add_argument("--scene_root", type=str, default=DEFAULT_MATTERPORT_ROOT, help="Root dir containing scene folders")
parser.add_argument("--batch_all", action="store_true", help="Iterate over all scenes under scene_root")
parser.add_argument("--batch_limit", type=int, default=None, help="Limit number of scenes when --batch_all")

args_cli = parser.parse_args()

def list_scene_ids(root_dir: str):
    """Return all scene folder names that contain a matching <id>/<id>.usd file."""
    if not os.path.isdir(root_dir):
        raise NotADirectoryError(root_dir)
    ids = []
    for name in sorted(os.listdir(root_dir)):
        d = os.path.join(root_dir, name)
        usd = os.path.join(d, f"{name}.usd")
        if os.path.isdir(d) and os.path.exists(usd):
            ids.append(name)
    return ids

def resolve_usd_from_args(args):
    """
    Decide which USD to load based on --usd_path or --scene_id.
    Return (usd_file_path, scene_id).
    """
    if args.usd_path:
        usd = os.path.abspath(os.path.expanduser(args.usd_path))
        if not os.path.exists(usd):
            raise FileNotFoundError(usd)
        sid = os.path.splitext(os.path.basename(usd))[0]
        return usd, sid

    if args.scene_id:
        usd = os.path.join(args.scene_root, args.scene_id, f"{args.scene_id}.usd")
        if not os.path.exists(usd):
            raise FileNotFoundError(usd)
        return usd, args.scene_id

    # Fallback: try to infer from dataset episode (your original logic)
    return None, None

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.asset.gen.omap")

from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.sensors.camera")  # 4.5 的相机扩展

import gymnasium as gym
from nav_isaaclab.tasks import *
import torch
import os
from rsl_rl.runners import OnPolicyRunner
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from nav_isaaclab.utils import ASSETS_DIR, EnvRLWrapper
from nav_isaaclab.tasks.nav.pid_controller import PIDController, TrajectoryFollower
import isaaclab.utils.math as math_utils
import carb

from nav_isaaclab.actors.pedestrian import Pedestrian, CameraRobot  # 调用 Pedestrain 类
from nav_isaaclab.tasks.nav import Planner, Maps, TrajOpt
def get_init_robot_pose(planner, human_pose):
    r_min = 1
    r_max = 3
    
    origin =  np.array([human_pose[0], human_pose[1]])
    count = 0
    while True and count<100:
        r = np.sqrt(np.random.uniform(r_min**2, r_max**2))
        theta = 2 * np.pi * np.random.rand()
        new_point = origin + np.array([r * np.cos(theta), r * np.sin(theta)])
        # 3. 计算朝向向量（在 XY 平面上）
        dir_vec = new_point - origin
        angle = np.arctan2(dir_vec[1], dir_vec[0])  # 与 x 轴的夹角

        # 4. 转为 torch 张量
        angle_t = torch.tensor([angle], dtype=torch.float32)  # shape (1,)
        axis_t = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)  # Z 轴旋转
        roll_t  = torch.tensor([0.0], dtype=torch.float32, device=angle_t.device)
        pitch_t = torch.tensor([0.0], dtype=torch.float32, device=angle_t.device)

        # 5. 调用 quat_from_angle_axis
        quat = math_utils.quat_from_angle_axis(angle_t, axis_t)

        quat_tensor = math_utils.quat_from_euler_xyz(roll_t,pitch_t, angle_t)
        quat = quat_tensor[0].cpu().numpy()
        if planner.check_world_pos(new_point[0], new_point[1]):
            break
        count+=1

    if count == 100:
        raise RuntimeError("不能生成起始位置")
    return new_point, quat

import numpy as np
import torch
import math
import carb
from omni.physx import get_physx_scene_query_interface
import isaaclab.utils.math as math_utils  # 你已有，含 quat_from_euler_xyz

_scene_query = get_physx_scene_query_interface()

# ---------- 工具：在 (x, y) 处向下打射线 ----------
def _raycast_down(x: float, y: float, z_top: float = 3.0, max_dist: float = 20.0):
    origin = carb.Float3(float(x), float(y), float(z_top))
    direction = carb.Float3(0.0, 0.0, -1.0)
    hit = _scene_query.raycast(origin, direction, float(max_dist), False)
    if hit["hit"]:
        p = hit["position"]   # carb.Float3
        n = hit["normal"]     # carb.Float3
        return (float(p.x), float(p.y), float(p.z)), (float(n.x), float(n.y), float(n.z))
    return None, None

# ---------- 工具：简单重叠检测（盒体） ----------
def _is_free_box(center_xyz, half_extents=(0.25, 0.25, 0.5)):
    c = carb.Float3(float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
    he = carb.Float3(*[float(v) for v in half_extents])
    q_identity = carb.Float4(1.0, 0.0, 0.0, 0.0)  # wxyz
    res = _scene_query.overlap_box(c, q_identity, he, False)
    return not res["hit"]

# ---------- 采样半径与角度 ----------
def _sample_ring(r_min, r_max):
    u = np.random.rand()
    r = math.sqrt(u * (r_max**2 - r_min**2) + r_min**2)
    theta = np.random.uniform(-math.pi, math.pi)
    return r, theta

def _rotate_local(offset_xy, yaw):
    ox, oy = offset_xy
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (ox*cy - oy*sy, ox*sy + oy*cy)

# ---------- 主函数：找安全出生点 + 朝向人物 ----------
def find_spawn_pose_around_human(
    ped_pos: np.ndarray,            # [3]
    ped_yaw: float,                 # 行人朝向（可选，不一定需要）
    r_min: float = 1.2,             # 最近距离，避免贴脸刷
    r_max: float = 3.0,             # 最远距离
    prefer_offsets=((1.5, 1.0), (1.5, -1.0), (-1.5, 0.0)),  # 偏好三点（前左/前右/后）
    max_trials: int = 24,           # 最大尝试次数（优先试偏好点，其次随机）
    z_guess_above_ped: float = 2.0, # 射线起点=人物z + 这个高度
    clearance: float = 0.10,        # 落地余量
    slope_max_deg: float = 25.0,    # 允许最大坡度
    robot_half_extents=(0.25, 0.25, 0.5),  # 出生碰撞盒粗略尺寸
):
    ped_x, ped_y, ped_z = float(ped_pos[0]), float(ped_pos[1]), float(ped_pos[2])
    slope_max_rad = math.radians(slope_max_deg)

    # 1) 先试偏好点（把局部偏置按行人朝向转到世界系）
    candidates = []
    for off in prefer_offsets:
        dx, dy = _rotate_local(off, ped_yaw)
        candidates.append((ped_x + dx, ped_y + dy))

    # 2) 不够就随机补齐
    for _ in range(max(0, max_trials - len(candidates))):
        r, th = _sample_ring(r_min, r_max)
        candidates.append((ped_x + r*math.cos(th), ped_y + r*math.sin(th)))

    # 3) 逐个测试
    for cx, cy in candidates:
        # 3.1 raycast 落地
        (hx, hy, hz), n = _raycast_down(cx, cy, z_top=ped_z + z_guess_above_ped)
        if (hx, hy, hz) is None:
            continue

        # 3.2 坡度过滤
        nx, ny, nz = n
        # 与世界z轴的夹角
        angle = math.acos(max(-1.0, min(1.0, nz)))  # n·(0,0,1) = nz
        if angle > slope_max_rad:
            continue

        spawn_z = hz + clearance
        spawn_xyz = np.array([hx, hy, spawn_z], dtype=np.float32)

        # 3.3 重叠碰撞检查
        if not _is_free_box(spawn_xyz, robot_half_extents):
            continue

        # 3.4 朝向人物（面朝人物）
        # yaw 指向人物：from spawn -> ped
        yaw_to_ped = math.atan2(ped_y - hy, ped_x - hx)

        # 3.5 生成四元数（wxyz）
        qw, qx, qy, qz = math_utils.quat_from_euler_xyz(0.0, 0.0, yaw_to_ped)

        return spawn_xyz, (qw, qx, qy, qz)  # 成功返回

    return None, None  # 没找到

from PIL import Image
import os
import shutil

def prepare_output_dir(dir_path: str):
    """确保输出目录存在且为空。"""
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path, exist_ok=True)

def save_rgb(rgb: np.ndarray, cur_time: float, out_dir: str):
    """保存单帧 RGB 图像到指定目录，文件名带时间戳/帧号。"""
    # 去掉 alpha 通道
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]

    # 转换到 uint8
    img = (rgb * 255).clip(0, 255).astype(np.uint8)

    # 确保目录存在（这里只保证，不清空）
    os.makedirs(out_dir, exist_ok=True)

    # 文件名：frame_<time>.png
    filename = f"frame_{int(cur_time*1000):06d}.png"
    save_path = os.path.join(out_dir, filename)

    Image.fromarray(img).save(save_path)
    return save_path

if __name__ == "__main__":
    carb_settings = carb.settings.get_settings()
    if not carb_settings.get("/isaaclab/cameras_enabled"):
        carb_settings.set("/isaaclab/cameras_enabled", True)
    # try:
    env_cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs)
    # env_cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.17162801325321198+1.0)
    
    # Configure terrain/map based on task type
    if "matterport" in args_cli.task:
        episode_idx = args_cli.episode_index
        dataset_file_name = os.path.join(ASSETS_DIR, "matterport_env/vln_ce_isaac_v1.json.gz")

        with gzip.open(dataset_file_name, "rt") as f:
            deserialized = json.loads(f.read())
            episode = deserialized["episodes"][episode_idx]
            env_cfg.scene.robot.init_state.pos = (episode["start_position"][0], episode["start_position"][1], episode["start_position"][2]+1.0)
            
            env_cfg.scene.disk_1.init_state.pos = (episode["start_position"][0], episode["start_position"][1], episode["start_position"][2]+2.5)
            env_cfg.scene.disk_2.init_state.pos = (episode["reference_path"][-1][0], episode["reference_path"][-1][1], episode["reference_path"][-1][2]+2.5)
            wxyz_rot = episode["start_rotation"]
            init_rot = wxyz_rot

            env_cfg.scene.robot.init_state.rot = (init_rot[0], init_rot[1], init_rot[2], init_rot[3])
            env_cfg.goals = episode["goals"]
            env_cfg.episode_id = episode["episode_id"]
            env_cfg.scene_id = episode["scene_id"].split('/')[1]
            env_cfg.traj_id = episode["trajectory_id"]
            env_cfg.instruction_text = episode["instruction"]["instruction_text"]
            env_cfg.instruction_tokens = episode["instruction"]["instruction_tokens"]
            env_cfg.reference_path = np.array(episode["reference_path"])
            expert_locations = np.array(episode["gt_locations"])  

            env_cfg.expert_path = expert_locations
            env_cfg.expert_path_length = len(env_cfg.expert_path)
            env_cfg.expert_time = np.arange(env_cfg.expert_path_length)*1.0 

        # usd_file = os.path.join(ASSETS_DIR, f"matterport_env/matterport_usd/{env_cfg.scene_id}/{env_cfg.scene_id}.usd")
        usd_file = "/home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/5q7pvUzZiYa/5q7pvUzZiYa.usd"

        if os.path.exists(usd_file):
            env_cfg.scene.terrain.obj_filepath = usd_file
        else:
            raise ValueError(f"No USD file found in scene directory: {usd_file}")  

    else:
        print(f"Using default terrain configuration for task: {args_cli.task}")

    # --- Force use a specific USD scene (方案A：单场景) ---
    usd_file = "/home/wangzejin/isaac_people-master/nav_isaaclab/assets/matterport_env/matterport_usd/5q7pvUzZiYa/5q7pvUzZiYa.usd"
    if not os.path.exists(usd_file):
        raise FileNotFoundError(usd_file)

    env_cfg.scene.terrain.obj_filepath = usd_file
    # 让后面仍可用 scene_id（比如日志/保存路径/可视化用）
    env_cfg.scene_id = "5q7pvUzZiYa"

    # initialize environment
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg, render_mode=None))
    env = EnvRLWrapper(env, args_cli.task, args_cli=args_cli,high_level_obs_key="camera_obs")
    obs, infos = env.reset()
    # sim = env.unwrapped.sim  # 获取仿真上下文
    # device = env.unwrapped.device  # 获取设备信息
    # sim_cfg = env.unwrapped.cfg.sim  # 获取仿真配置（包含dt）
    output_dir = "sample"
    prepare_output_dir(output_dir)
    
    gen_map = Maps(0.05, "/World/matterport", init_x = 0, init_y= 0, init_z = 0.5, min_z=0)
    downsampled_tsdf = gen_map.generate_navigation_map()
    planner = Planner(downsampled_tsdf, gen_map.downsampled_info)
    traj_opt = TrajOpt()

    
    human = Pedestrian(
        sim=env.unwrapped.sim,
        device = env.unwrapped.device,
        prim_path="/World/People/Person",
        usd_path=os.path.join("/home/wangzejin/isaac_people/nav_isaaclab/assets/people/people_usd/male_adult_construction_03/male_adult_construction_03.usd"),
        waypoints="/home/wangzejin/isaac_people-master/smoothed_path.npy",    # ← 直接传文件路径
        interp_points=20,
        rotation_smoothing=0.3,
        linear_speed=1.0
    )

    human.attach_third_person_camera(
        name="ThirdPersonCam",
        distance=2,      # 远一点视角更稳定
        height=1.6,        # 根据人物身高微调
        pitch_deg=-12.0,   # 略微俯视
        resolution=(1280, 720),
        set_viewport=True, # 开GUI的话直接切过去
    )
    # prims.create_prim("/World/CameraRobot", "Xform") 
    crobot = CameraRobot(prim_path="/World/CameraRobot")
    # Initialize PID controller
    pid_controller = PIDController(
        device=env.unwrapped.device,
        Kp=0.5, Ki=0.0, Kd=0.0, dt=0.02,
        max_linear_vel=0.5, max_angular_vel=0.5
    )
    
    # # Get initial robot position and orientation
    # robot_pos_w = env.unwrapped.scene["robot"].data.root_pos_w[0].detach().cpu().numpy()
    # robot_quat_w = env.unwrapped.scene["robot"].data.root_quat_w[0].detach().cpu()
    # robot_yaw = math_utils.euler_xyz_from_quat(math_utils.yaw_quat(robot_quat_w).unsqueeze(0))[2].numpy()
    
    if hasattr(env_cfg, 'expert_path') and len(env_cfg.expert_path) > 0:
        target_points = env_cfg.expert_path.copy()
    else:
        # Fallback to hardcoded points if no expert path available
        initial_pos = robot_pos_w.copy()
        target_points = [
            initial_pos + [2.0, 0.0, 0.0],
            initial_pos + [3.0, 2.0, 0.0],
            initial_pos + [5.0, -2.0, 0.0],
            initial_pos
        ]
    
    current_target_idx = 0
    target_reached_threshold = 0.3
    # cycle_count = 0  # 循环计数器
    # max_cycles = 2   
    cur_time = 0.0
    reset_gap = 5
    replan_gap = 1
    sample_gap = 0.5
    last_sample_time = 0
    height = 2
    sim_dt = env.unwrapped.cfg.sim.dt                    # 物理步长
    render_interval = getattr(env.unwrapped.cfg.sim, "render_interval", 1)  # 每渲染前走几步物理
    render_freq = 1.0 / (sim_dt * render_interval)
    print("render freq =", render_freq, "Hz")
    # while simulation_app.is_running():
    while True:

        human_pos, human_rot = human.get_pose()
        if cur_time % reset_gap == 0:
            print(f"reset robot at {cur_time}")
            init_pos, init_quat = get_init_robot_pose(planner=planner, human_pose=human_pos)
            crobot.set_world_pose_by_quat(init_pos[0],init_pos[1],height,init_quat)


            # env_cfg.scene.robot.init_state.pos = (init_pos[0], init_pos[1], height)
            # env_cfg.scene.robot.init_state.quat = init_quat
            # pos_tensor = torch.tensor([[init_pos[0], init_pos[1], height]], dtype=torch.float32)  # [1,3]
            # init_state = torch.cat([pos_tensor, init_quat], dim=1) 
            # env.unwrapped.scene["robot"].write_root_pose_to_sim(init_state)

            # spawn_xyz, spawn_quat = find_spawn_pose_around_human(
            # ped_pos=human_pos,          # 你的行人位置 [x,y,z]
            # ped_yaw=0,          # 如果你没有行人朝向，也可以传 0，不影响“面朝人物”
            # r_min=1.2, r_max=3.0,
            # )

            # if spawn_xyz is not None:
            #     pos_tensor  = torch.tensor(spawn_xyz[None, :], dtype=torch.float32, device=env.unwrapped.device)
            #     quat_tensor = torch.tensor([spawn_quat], dtype=torch.float32, device=env.unwrapped.device)  # [1,4] (wxyz)
            #     init_state  = torch.cat([pos_tensor, quat_tensor], dim=1)  # [1,7]
            #     env.unwrapped.scene["robot"].write_root_pose_to_sim(init_state)

            path = planner.generate(init_pos, human_pos)
            smoothed_path = traj_opt.cubic_spline_smoothing(path) 
            z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
            smoothed_path = np.hstack([smoothed_path, z])
            total_time=0.75
            traj_follower = TrajectoryFollower(smoothed_path, total_time=total_time, 
                                kp_xy=1.0, ki_xy=0.0, kd_xy=0.0,
                                kp_yaw=0.5, ki_yaw=0.0, kd_yaw=0.0)

            traj_follower.reset(cur_time)


        # # 出生后速度清零，避免瞬间撞击
        # zero = torch.zeros((1, 3), dtype=torch.float32, device=env.unwrapped.device)
        # env.unwrapped.scene["robot"].write_root_velocity_to_sim(zero, zero)


        # robot_pos_w = env.unwrapped.scene["robot"].data.root_pos_w[0].detach().cpu().numpy()
        # robot_quat_w = env.unwrapped.scene["robot"].data.root_quat_w[0].detach().cpu().numpy()
        # robot_yaw = math_utils.euler_xyz_from_quat(
        #     math_utils.yaw_quat(torch.tensor(robot_quat_w).unsqueeze(0))
        # )[2].numpy()
        if cur_time % replan_gap == 0:
            print(f"replan robot at {cur_time}")
            robot_position, quat, euler = crobot.get_world_pose()


            path = planner.generate(robot_position, human_pos)
            smoothed_path = traj_opt.cubic_spline_smoothing(path) 
            z = np.zeros((smoothed_path.shape[0], 1), dtype=np.float32)
            smoothed_path = np.hstack([smoothed_path, z])
            #total time 可以和距离成正比
            total_time=5
            traj_follower = TrajectoryFollower(smoothed_path, total_time=total_time, 
                                kp_xy=1.0, ki_xy=0.0, kd_xy=0.0,
                                kp_yaw=0.5, ki_yaw=0.0, kd_yaw=0.0)

            traj_follower.reset(cur_time)


        human.update(dt=env.unwrapped.cfg.sim.dt)
        if cur_time - last_sample_time > sample_gap or cur_time == 0:
            rgb = crobot.get_rgb(simulation_app)
            if rgb is not None:
                print("Frame", cur_time, ":", rgb.shape)
                save_rgb(rgb, cur_time, output_dir)
            last_sample_time = cur_time
        
        

        # Navigation logic with cycling
        if human.finished():
            vel_command = torch.zeros(3)
            env.step(vel_command)
            break
        else:
            x_cmd, y_cmd, yaw_cmd, idx = traj_follower.step(cur_time, robot_position[0],  robot_position[1], euler[2])
            crobot.set_world_pose_by_yaw(x_cmd, y_cmd, height, yaw_cmd)

            # target_pos = np.array([x_cmd, y_cmd, height])
            # vel_command = pid_controller.compute_velocity_command(
            #     current_pos=robot_pos_w,
            #     current_yaw=robot_yaw,
            #     target_pos=target_pos,
            # )
            # env.step(vel_command)

            # print(f"path cmd: {x_cmd}, {y_cmd}, {yaw_cmd}")
            # print(f"vel cmd: {vel_command}")
            
            cur_time += env.unwrapped.cfg.sim.dt
        
    
# finally:
    env.close()
    simulation_app.close()