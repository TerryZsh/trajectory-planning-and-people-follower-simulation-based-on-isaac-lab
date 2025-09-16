#!/usr/bin/env python3

import argparse
import sys
import os
import gzip, json
import math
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
parser.add_argument("--task", type=str, default="h1_empty_with_D455", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--use_cnn", action="store_true", default=None, help="Name of the run folder to resume from.")
parser.add_argument("--arm_fixed", action="store_true", default=False, help="Fix the robot's arms.")
parser.add_argument("--use_rnn", action="store_true", default=False, help="Use RNN in the actor-critic model.")
parser.add_argument("--episode_index", default=800, type=int, help="Episode index.")

import utils.cli_args as cli_args
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
from nav_isaaclab.tasks import *
import torch
import os
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from nav_isaaclab.utils import EnvRLWrapper
from nav_isaaclab.tasks.nav.pid_controller import PIDController
import isaaclab.utils.math as math_utils

if __name__ == "__main__":
    env_cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs)
    env_cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.17162801325321198+1.0)  # 调整机器人初始位置
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg, render_mode=None))
    env = EnvRLWrapper(env, args_cli.task, args_cli=args_cli,high_level_obs_key="camera_obs")
    obs, infos = env.reset()
    
    # Initialize PID controller
    pid_controller = PIDController(
        device=env.unwrapped.device,
        Kp=0.5, Ki=0.0, Kd=0.0, dt=0.02,
        max_linear_vel=0.5, max_angular_vel=0.5
    )
    
    # Get initial robot position and orientation
    robot_pos_w = env.unwrapped.scene["robot"].data.root_pos_w[0].detach().cpu().numpy()
    robot_quat_w = env.unwrapped.scene["robot"].data.root_quat_w[0].detach().cpu()
    robot_yaw = math_utils.euler_xyz_from_quat(math_utils.yaw_quat(robot_quat_w).unsqueeze(0))[2].numpy()
    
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
    cycle_count = 0  # 循环计数器
    max_cycles = 2   

    
    while simulation_app.is_running():
        robot_pos_w = env.unwrapped.scene["robot"].data.root_pos_w[0].detach().cpu().numpy()
        robot_quat_w = env.unwrapped.scene["robot"].data.root_quat_w[0].detach().cpu().numpy()
        robot_yaw = math_utils.euler_xyz_from_quat(
            math_utils.yaw_quat(torch.tensor(robot_quat_w).unsqueeze(0))
        )[2].numpy()
        # Navigation logic with cycling
        if cycle_count < max_cycles and current_target_idx < len(target_points):
            current_target = target_points[current_target_idx]
            distance_to_target = torch.norm(torch.tensor(robot_pos_w[:2] - current_target[:2]))
            
            if distance_to_target < target_reached_threshold:
                print(f"Cycle {cycle_count + 1}: Reached target {current_target_idx + 1}: {current_target}")
                current_target_idx += 1
                pid_controller.reset()              
                if current_target_idx >= len(target_points):
                    cycle_count += 1
                    current_target_idx = 0
                    print(f"Completed cycle {cycle_count}/{max_cycles}")
                    
                    if cycle_count < max_cycles:
                        print(f"Starting cycle {cycle_count + 1}")
                    else:
                        print("All cycles completed!")
                        vel_command = torch.zeros(3)
                else:
                    print(f"Cycle {cycle_count + 1}: Moving to target {current_target_idx + 1}: {target_points[current_target_idx]}")
            
            if cycle_count < max_cycles and current_target_idx < len(target_points):
                vel_command = pid_controller.compute_velocity_command(
                    current_pos=robot_pos_w,
                    target_pos=target_points[current_target_idx],
                    current_yaw=robot_yaw
                )
            else:
                vel_command = torch.zeros(3)
        else:
            vel_command = torch.zeros(3)
        
        env.step(vel_command)
        

    env.close()
    simulation_app.close()
