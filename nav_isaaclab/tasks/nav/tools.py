from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import numpy as np

def _normalize(v, eps=1e-9):
    n = np.linalg.norm(v)
    return v / (n + eps)

def _angle_diff(u, v, eps=1e-9):
    du = _normalize(u, eps)
    dv = _normalize(v, eps)
    cosv = np.clip(np.dot(du, dv), -1.0, 1.0)
    return np.arccos(cosv)  # radians

def smooth_connection_ease(p1, p2, max_gap=0.15, num_points=2):
    """在两点之间插入带余弦缓入缓出的参数化插值（几何仍是直线）；距离太小不处理"""
    if np.linalg.norm(p2[:2] - p1[:2]) <= max_gap:
        return np.array([p1, p2])

    # 余弦缓入缓出：t' = 0.5 * (1 - cos(pi * t))
    t = np.linspace(0, 1, num_points + 2)[1:-1]
    t_ease = 0.5 * (1 - np.cos(np.pi * t))

    interpolated = []
    for ti in t_ease:
        new_point = p1 * (1 - ti) + p2 * ti
        new_point[2] = (p1[2] + p2[2]) / 2  # z 简单平滑
        interpolated.append(new_point)
    return np.vstack([p1, interpolated, p2])

def opt_traj(robot_pos, trajectory, global_trajectory, current_target_idx, 
             target_reached_threshold=0.3, credible_interval=0.1, deviation_margin=0.20, 
             deviation_ratio_threshold=0.7,
             angle_tolerance_deg=15.0,     # 方向阈值（度）
             dir_interp_alpha=0.35,        # 参考方向 = (1-a)*最近一步 + a*整体方向
             bridge_search_k=8):           # 遍历前K个新点，默认 8 个
    # 1) 首次/边界同你原逻辑（略去，保持一致） ------------------------------
    if len(trajectory) == 0:
        if len(global_trajectory) == 0:
            return np.array([robot_pos])
        if not np.allclose(global_trajectory[0], robot_pos):
            global_trajectory = np.vstack([robot_pos, global_trajectory])
        valid_points = [global_trajectory[0]]
        for point in global_trajectory[1:]:
            if np.linalg.norm(point - robot_pos) >= target_reached_threshold:
                valid_points.append(point)
        return np.array(valid_points)

    if len(global_trajectory) == 0:
        return trajectory.copy()
    temp_gl_tr = global_trajectory.copy()
    upper_bound = trajectory + deviation_margin
    lower_bound = trajectory - deviation_margin
    valid_points = 0
    for point in global_trajectory:
        in_range = np.any(
            np.all(point >= lower_bound, axis=1) & 
            np.all(point <= upper_bound, axis=1)
        )
        if in_range:
            valid_points += 1
    valid_ratio = valid_points / len(global_trajectory)
    if valid_ratio < deviation_ratio_threshold:
        print("无效轨迹")
        return trajectory.copy()

    # 2) 非首次更新：保持你的筛前向逻辑 ------------------------------
    current_target_idx = max(0, min(current_target_idx, len(trajectory)-1))
    kept_traj = trajectory[:current_target_idx+1]
    last_kept_point = kept_traj[-1] if len(kept_traj) > 0 else None

    if len(global_trajectory) > 0 and last_kept_point is not None:
        if len(kept_traj) > 1:
            direction = kept_traj[-1] - kept_traj[-2]
            direction = _normalize(direction)
            rel_vectors = global_trajectory - last_kept_point
            proj_dists = np.dot(rel_vectors, direction)
            forward_indices = np.where(proj_dists > 0)[0]
        else:
            dists = np.linalg.norm(global_trajectory - last_kept_point, axis=1)
            forward_indices = np.where(dists > target_reached_threshold)[0]
        if len(forward_indices) > 0:
            global_trajectory = global_trajectory[forward_indices]

    remaining_traj = trajectory[current_target_idx+1:]
    if len(remaining_traj) > 0:
        dists_to_robot = np.linalg.norm(remaining_traj - robot_pos, axis=1)
        credible_mask = dists_to_robot <= credible_interval
        trusted_points = remaining_traj[credible_mask]
        untrusted_points = remaining_traj[~credible_mask]
    else:
        trusted_points = np.array([])
        untrusted_points = np.array([])

    # 3) 取需要添加的新段（保持你的判定） ------------------------------
    if len(trusted_points) > 0:
        last_trusted_point = trusted_points[-1]
        dists_to_last_trusted = np.linalg.norm(global_trajectory - last_trusted_point, axis=1)
        if len(kept_traj) > 1:
            direction = kept_traj[-1] - kept_traj[-2]
            direction = _normalize(direction)
            rel_vectors = global_trajectory - last_trusted_point
            proj_dists = np.dot(rel_vectors, direction)
            forward_mask = (dists_to_last_trusted > credible_interval) & (proj_dists > 0)
            new_points_to_add = global_trajectory[forward_mask]
        else:
            new_points_to_add = global_trajectory[dists_to_last_trusted > credible_interval]
    else:
        new_points_to_add = global_trajectory.copy()

    # 4) 拼接（改动的核心） ------------------------------------------
    parts = [kept_traj]
    if len(trusted_points) > 0:
        parts.append(trusted_points)

    if len(new_points_to_add) > 0:
        # === 4.1 计算“可信整体方向向量” ===
        if len(trusted_points) >= 2:
            dir_last = _normalize(trusted_points[-1] - trusted_points[-2])
            dir_whole = _normalize(trusted_points[-1] - trusted_points[0]) if len(trusted_points) >= 2 else dir_last
            ref_dir = _normalize((1 - dir_interp_alpha) * dir_last + dir_interp_alpha * dir_whole)
            anchor = trusted_points[-1]
        elif len(kept_traj) >= 2:
            dir_last = _normalize(kept_traj[-1] - kept_traj[-2])
            ref_dir = dir_last
            # 若无可信点，锚点就用 kept_traj[-1]
            anchor = kept_traj[-1]
        else:
            # 极端兜底
            ref_dir = np.array([1.0, 0.0, 0.0])
            anchor = new_points_to_add[0]

        # === 4.2 遍历 new_points_to_add，找第一个满足夹角阈值的点 ===
        angle_tol = np.deg2rad(angle_tolerance_deg)
        k = min(bridge_search_k, len(new_points_to_add))
        chosen_idx = None
        best_idx, best_ang = None, np.inf

        for j in range(k):
            vec = new_points_to_add[j] - anchor
            if np.linalg.norm(vec) < 1e-6:
                continue
            # 要求前向一致
            if np.dot(vec, ref_dir) <= 0:
                continue
            ang = _angle_diff(vec, ref_dir)
            # 记录最优以备退路
            if ang < best_ang:
                best_ang, best_idx = ang, j
            # 满足阈值即用
            if ang <= angle_tol:
                chosen_idx = j
                break

        if chosen_idx is None:
            # 没有明确满足阈值的，用角度最小的那个；若角度仍很大，至少比“第一个点”更不突兀
            chosen_idx = best_idx if best_idx is not None else 0

        # === 4.3 用选中的点生成更平滑的过渡段 ===
        p_start = anchor
        p_end   = new_points_to_add[chosen_idx]
        smooth_seg = smooth_connection_ease(p_start, p_end, deviation_margin/2, 3)
        parts.append(smooth_seg[1:-1])
        parts.append(new_points_to_add[chosen_idx:])

    # 5) 合并去重 ------------------------------------------
    new_trajectory = np.vstack(parts)
    _, unique_indices = np.unique(new_trajectory, axis=0, return_index=True)
    new_trajectory = new_trajectory[np.sort(unique_indices)]
    _, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # --- ax1: 显示轨迹拼接过程 ---
    if len(global_trajectory) > 0:
        ax1.plot(global_trajectory[:,0], global_trajectory[:,1], 
                'm--', linewidth=1, markersize=3, label='Global Traj')  # 紫色虚线

    # 绘制各拼接部分
    # ax1.plot(kept_traj[:,0], kept_traj[:,1], 'r-o', label='Kept History', markersize=4)
    # if len(trusted_points) > 0:
    #     ax1.plot(trusted_points[:,0], trusted_points[:,1], 'g-o', label='Trusted Area', markersize=4)
    # if len(new_points_to_add) > 0:
    #     ax1.plot(new_points_to_add[:,0], new_points_to_add[:,1], 'b-o', label='New Points', markersize=4)

    # ax1.scatter(robot_pos[0], robot_pos[1], c='black', s=120, marker='*', label='Robot Pos', zorder=5)
    # ax1.set_title(f'Step {step}: Trajectory Fusion Process')
    # ax1.legend(loc='upper right')
    # ax1.grid(True, alpha=0.3)
    # ax1.axis('equal')

    # # --- ax2: 显示最终拼接结果 ---
    # if len(new_trajectory) > 0:
    #     ax2.plot(new_trajectory[:,0], new_trajectory[:,1], 
    #             'k-o', linewidth=1.5, markersize=4, label='Fused Trajectory')  # 黑色实线
    #     ax2.scatter(robot_pos[0], robot_pos[1], c='red', s=150, marker='*', label='Robot Pos')
        
    #     # 标记关键点
    #     ax2.scatter(new_trajectory[0,0], new_trajectory[0,1], c='blue', s=80, marker='s', label='Start')
    #     ax2.scatter(new_trajectory[-1,0], new_trajectory[-1,1], c='green', s=80, marker='D', label='End')

    # ax2.set_title(f'Step {step}: Final Fused Trajectory')
    # ax2.legend(loc='upper right')
    # ax2.grid(True, alpha=0.3)
    # ax2.axis('equal')

    # # --- ax3: 合并显示两条原始轨迹 ---
    # # 绘制global_trajectory（青色实线）
    # if len(temp_gl_tr) > 0:
    #     ax3.plot(temp_gl_tr[:,0], temp_gl_tr[:,1], 
    #             'c-', linewidth=1.5, label='Global Trajectory')
    #     ax3.scatter(temp_gl_tr[0,0], temp_gl_tr[0,1], 
    #             c='blue', s=80, marker='s', label='Global Start')
    #     ax3.scatter(temp_gl_tr[-1,0], temp_gl_tr[-1,1], 
    #             c='red', s=80, marker='D', label='Global End')

    # # 绘制input trajectory（黄色虚线）
    # if len(trajectory) > 0:
    #     ax3.plot(trajectory[:,0], trajectory[:,1], 
    #             'y--', linewidth=1.5, label='Input Trajectory')
    #     ax3.scatter(trajectory[0,0], trajectory[0,1], 
    #             c='navy', s=80, marker='^', label='Input Start')
    #     ax3.scatter(trajectory[-1,0], trajectory[-1,1], 
    #             c='darkred', s=80, marker='v', label='Input End')

    # # 标记机器人位置和当前目标
    # ax3.scatter(robot_pos[0], robot_pos[1], c='black', s=120, marker='*', label='Robot Pos')
    # if len(trajectory) > 0 and 0 <= current_target_idx < len(trajectory):
    #     ax3.scatter(trajectory[current_target_idx,0], trajectory[current_target_idx,1],
    #             c='magenta', s=100, marker='X', label='Current Target')

    # ax3.set_title('Original Trajectories Comparison')
    # ax3.legend(loc='upper right')
    # ax3.grid(True, alpha=0.3)
    # ax3.axis('equal')

    # # --- ax4: 留空（可添加文字说明）---
    # ax4.axis('off')  # 关闭坐标轴
    # ax4.text(0.5, 0.5, 'Additional Analysis Area\n\n'
    #         f'Credible Interval: {credible_interval:.1f}m\n'
    #         f'Target Threshold: {target_reached_threshold:.1f}m',
    #         ha='center', va='center', fontsize=12)

    # # 调整布局和保存
    # plt.tight_layout()
    # plt.savefig(f'step_{step}_comparison.png', dpi=200, bbox_inches='tight')
    # plt.close()
    return new_trajectory

#
        # plt.figure(figsize=(10, 6))
        # if len(global_trajectory) > 0:
        #     plt.plot(global_trajectory[:,0], global_trajectory[:,1], 'b-o', label='new_traj')
        # plt.scatter(robot_pos[0], robot_pos[1], c='black', s=100, marker='*', label='robot_pos')
        # plt.title(f'Step {step}: init_traj')
        # plt.legend()
        # plt.grid(True)
        # plt.savefig(f'step_{step}.png')
        # plt.close()
        #


    # _, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # # --- ax1: 显示轨迹拼接过程 ---
    # if len(global_trajectory) > 0:
    #     ax1.plot(global_trajectory[:,0], global_trajectory[:,1], 
    #             'm--', linewidth=1, markersize=3, label='Global Traj')  # 紫色虚线

    # # 绘制各拼接部分
    # ax1.plot(kept_traj[:,0], kept_traj[:,1], 'r-o', label='Kept History', markersize=4)
    # if len(trusted_points) > 0:
    #     ax1.plot(trusted_points[:,0], trusted_points[:,1], 'g-o', label='Trusted Area', markersize=4)
    # if len(new_points_to_add) > 0:
    #     ax1.plot(new_points_to_add[:,0], new_points_to_add[:,1], 'b-o', label='New Points', markersize=4)

    # ax1.scatter(robot_pos[0], robot_pos[1], c='black', s=120, marker='*', label='Robot Pos', zorder=5)
    # ax1.set_title(f'Step {step}: Trajectory Fusion Process')
    # ax1.legend(loc='upper right')
    # ax1.grid(True, alpha=0.3)
    # ax1.axis('equal')

    # # --- ax2: 显示最终拼接结果 ---
    # if len(new_trajectory) > 0:
    #     ax2.plot(new_trajectory[:,0], new_trajectory[:,1], 
    #             'k-o', linewidth=1.5, markersize=4, label='Fused Trajectory')  # 黑色实线
    #     ax2.scatter(robot_pos[0], robot_pos[1], c='red', s=150, marker='*', label='Robot Pos')
        
    #     # 标记关键点
    #     ax2.scatter(new_trajectory[0,0], new_trajectory[0,1], c='blue', s=80, marker='s', label='Start')
    #     ax2.scatter(new_trajectory[-1,0], new_trajectory[-1,1], c='green', s=80, marker='D', label='End')

    # ax2.set_title(f'Step {step}: Final Fused Trajectory')
    # ax2.legend(loc='upper right')
    # ax2.grid(True, alpha=0.3)
    # ax2.axis('equal')

    # # --- ax3: 合并显示两条原始轨迹 ---
    # # 绘制global_trajectory（青色实线）
    # if len(temp_gl_tr) > 0:
    #     ax3.plot(temp_gl_tr[:,0], temp_gl_tr[:,1], 
    #             'c-', linewidth=1.5, label='Global Trajectory')
    #     ax3.scatter(temp_gl_tr[0,0], temp_gl_tr[0,1], 
    #             c='blue', s=80, marker='s', label='Global Start')
    #     ax3.scatter(temp_gl_tr[-1,0], temp_gl_tr[-1,1], 
    #             c='red', s=80, marker='D', label='Global End')

    # # 绘制input trajectory（黄色虚线）
    # if len(trajectory) > 0:
    #     ax3.plot(trajectory[:,0], trajectory[:,1], 
    #             'y--', linewidth=1.5, label='Input Trajectory')
    #     ax3.scatter(trajectory[0,0], trajectory[0,1], 
    #             c='navy', s=80, marker='^', label='Input Start')
    #     ax3.scatter(trajectory[-1,0], trajectory[-1,1], 
    #             c='darkred', s=80, marker='v', label='Input End')

    # # 标记机器人位置和当前目标
    # ax3.scatter(robot_pos[0], robot_pos[1], c='black', s=120, marker='*', label='Robot Pos')
    # if len(trajectory) > 0 and 0 <= current_target_idx < len(trajectory):
    #     ax3.scatter(trajectory[current_target_idx,0], trajectory[current_target_idx,1],
    #             c='magenta', s=100, marker='X', label='Current Target')

    # ax3.set_title('Original Trajectories Comparison')
    # ax3.legend(loc='upper right')
    # ax3.grid(True, alpha=0.3)
    # ax3.axis('equal')

    # # --- ax4: 留空（可添加文字说明）---
    # ax4.axis('off')  # 关闭坐标轴
    # ax4.text(0.5, 0.5, 'Additional Analysis Area\n\n'
    #         f'Credible Interval: {credible_interval:.1f}m\n'
    #         f'Target Threshold: {target_reached_threshold:.1f}m',
    #         ha='center', va='center', fontsize=12)

    # # 调整布局和保存
    # plt.tight_layout()
    # plt.savefig(f'step_{step}_comparison.png', dpi=200, bbox_inches='tight')
    # plt.close()
    

def local_to_global(robot_pos_w, robot_yaw, local_trajectory):
    """
    将局部坐标系中的 [x, y, yaw] 路径点转换为全局坐标系下的 [x, y, z] 轨迹点。
    
    参数:
        robot_pos_w (np.ndarray): 机器人在全局坐标系的位置 [x, y, z]
        robot_yaw (float or np.ndarray): 机器人在全局坐标系的朝向（绕Z轴）
        local_trajectory (list or np.ndarray): 局部路径点 [[x, y, yaw], ...]

    返回:
        np.ndarray: 全局坐标系下的 [x, y, z] 轨迹点
    """
    # 确保 robot_yaw 是标量
    if isinstance(robot_yaw, (np.ndarray, list)):
        robot_yaw = robot_yaw[0]  # 取第一个元素
    
    local_traj = np.array(local_trajectory, dtype=np.float32)
    
    if local_traj.ndim == 1:
        local_traj = local_traj.reshape(1, -1)
    elif local_traj.ndim > 2:
        local_traj = np.squeeze(local_traj)
    
    if local_traj.shape[1] != 3:
        raise ValueError("每个轨迹点必须包含3个值 (x, y, yaw)")

    cos_yaw = np.cos(robot_yaw)
    sin_yaw = np.sin(robot_yaw)
    
    rotation_matrix = np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw,  cos_yaw]   
    ])
    
    local_xy = local_traj[:, :2]  # 形状 (N, 2)
    global_xy = local_xy @ rotation_matrix.T  # 形状 (N, 2)
    global_xy += robot_pos_w[:2]  # 广播到所有点
    
    # 设置 z 坐标为机器人当前的 z 值
    z_coords = np.full((global_xy.shape[0], 1), robot_pos_w[2])
    
    # 组合成 [x, y, z]
    global_trajectory = np.hstack([global_xy, z_coords])
    
    return global_trajectory

def matterport_to_isaac(matterport_traj):
    """
    将 Matterport 局部坐标系下的轨迹 [x, y, yaw_rad] 转换为 Isaac Sim 下的局部坐标系 [x, y, yaw_rad]
    - 输入: np.ndarray, 形状必须为 (N, 3)
    - 输出: np.ndarray, 形状为 (N, 3)
    - Matterport: 前进方向 +Y，X 向右（右手系）
    - Isaac: 前进方向 +X，Y 向左（左手系）
    """
    # 向量化计算
    x_isaac = matterport_traj[:, 1]   # Y -> X
    y_isaac = -matterport_traj[:, 0]  # X -> -Y
    yaw_isaac = matterport_traj[:, 2] - np.pi / 2  # Yaw偏移
    
    # 角度归一化到 [-π, π]
    yaw_isaac = (yaw_isaac + np.pi) % (2 * np.pi) - np.pi
    
    # 合并为 (N, 3) 的数组
    return np.column_stack([x_isaac, y_isaac, yaw_isaac])

if __name__ == "__main__":
    step = 0
    robot_pos=np.array([6.8883657, -1.1901194, 0.98426294])
    trajectory=np.array([])
    global_trajectory=np.array([])
    trajectory_stack = [
    np.array([
        [ 6.8883657,-1.1901194, 0.98426294],
        [ 6.8647785,-1.2013044, 0.98426294],
        [ 6.838424,-1.2429534,0.98426294],
        [ 6.853832,-1.259285, 0.98426294],
        [ 6.827639,-1.2721851,0.98426294],
        [ 6.8041716,-1.3041224,0.98426294],
        [ 6.7840858,-1.308229, 0.98426294],
        [ 6.746426,-1.3456017,0.98426294],
        [ 6.741548,-1.3596619,0.98426294],
        [ 6.711987,-1.3838924,0.98426294],
        [ 6.692211,-1.4063475,0.98426294],
        [ 6.67557, -1.4100313,0.98426294],
        [ 6.6479483,-1.4409599,0.98426294],
        [ 6.639231,-1.4481757,0.98426294],
        [ 6.604826,-1.4589542,0.98426294],
        [ 6.600794,-1.4808931,0.98426294],
        [ 6.582056,-1.4813458,0.98426294],
        [ 6.558455,-1.509031, 0.98426294],
        [ 6.520876,-1.5320294,0.98426294],
        [ 6.51231, -1.5302898,0.98426294],
        [ 6.513292,-1.5446159,0.98426294],
        [ 6.469472,-1.5721558,0.98426294],
        [ 6.465489,-1.5808529,0.98426294],
        [ 6.440058,-1.5841379,0.98426294],
        [ 6.4214687,-1.6020149,0.98426294],
        [ 6.411874,-1.6013867,0.98426294],
        [ 6.391026,-1.6151084,0.98426294],
        [ 6.364833,-1.6280085,0.98426294],
        [ 6.364004,-1.6354977,0.98426294]]),
    np.array([
        [ 6.900377,-1.1781895,0.9183531],
        [ 6.882238,-1.1969627,0.9183531],
        [ 6.872235,-1.2452236,0.9183531],
        [ 6.892406,-1.2550849,0.9183531],
        [ 6.8724318,-1.276381 ,0.9183531],
        [ 6.8619246,-1.3080802,0.9183531],
        [ 6.861711,-1.3145357 ,0.9183531],
        [ 6.8443575,-1.325451 , 0.9183531],
        [ 6.822267,-1.3736898 ,0.9183531],
        [ 6.8226514,-1.3885672 ,0.9183531],
        [ 6.803514,-1.421654 ,0.9183531],
        [ 6.7929106,-1.4496338 ,0.9183531],
        [ 6.7786317,-1.4589407 ,0.9183531],
        [ 6.7636676,-1.4976139 ,0.9183531],
        [ 6.7580495,-1.5074366 ,0.9183531],
        [ 6.7296414,-1.5296383 ,0.9183531],
        [ 6.7335916,-1.5515924 ,0.9183531],
        [ 6.716213 ,-1.558613  ,0.9183531],
        [ 6.703871 ,-1.592835  ,0.9183531],
        [ 6.676795 ,-1.6275913 ,0.9183531],
        [ 6.6681647,-1.628979  ,0.9183531],
        [ 6.6741276,-1.6420422 ,0.9183531],
        [ 6.6428094,-1.6832467 ,0.9183531],
        [ 6.6421437,-1.6927891 ,0.9183531],
        [ 6.6194973,-1.7048173 ,0.9183531],
        [ 6.6083927,-1.7280946 ,0.9183531],
        [ 6.5991907,-1.7308848 ,0.9183531],
        [ 6.584509 ,-1.7510678 ,0.9183531],
        [ 6.5645347,-1.7723639 ,0.9183531],
        [ 6.5663958,-1.7796652,0.9183531]]),
    np.array(
        [[ 6.755049 ,-1.5776099 ,0.9172344],
        [ 6.7357073,-1.589789  ,0.9172344],
        [ 6.72443  ,-1.6362724 ,0.9172344],
        [ 6.753878 ,-1.6107011 ,0.9172344],
        [ 6.7347627,-1.6244197 ,0.9172344],
        [ 6.739461 ,-1.6153091 ,0.9172344],
        [ 6.7426085,-1.6161857 ,0.9172344],
        [ 6.730458 ,-1.6156764 ,0.9172344],
        [ 6.738765 ,-1.6311026 ,0.9172344],
        [ 6.741334 ,-1.6280457 ,0.9172344],
        [ 6.732048 ,-1.647016  ,0.9172344],
        [ 6.7409134,-1.6457121 ,0.9172344],
        [ 6.73313  ,-1.6338449 ,0.9172344],
        [ 6.7185397,-1.6578051 ,0.9172344],
        [ 6.7264132,-1.6497583 ,0.9172344],
        [ 6.7229624,-1.6468215 ,0.9172344],
        [ 6.7242846,-1.655812  ,0.9172344],
        [ 6.6951947,-1.6838183 ,0.9172344],
        [ 6.7067394,-1.6802068 ,0.9172344],
        [ 6.691764 ,-1.7015449 ,0.9172344],
        [ 6.692846 ,-1.6883737 ,0.9172344],
        [ 6.7112722,-1.6699724 ,0.9172344],
        [ 6.690792 ,-1.7154653 ,0.9172344],
        [ 6.6980047,-1.7029233 ,0.9172344],
        [ 6.68356  ,-1.707344  ,0.9172344],
        [ 6.691123 ,-1.7177129 ,0.9172344],
        [ 6.670768 ,-1.7230029 ,0.9172344],
        [ 6.663996 ,-1.7385417 ,0.9172344],
        [ 6.6681433,-1.7256851 ,0.9172344],
        [ 6.6618123,-1.7442209 ,0.9172344]]),    
    np.array([
        [ 6.870745,-0.73294663,0.8904669 ],
        [ 6.863011,-0.70628685,0.8904669 ],
        [ 6.8224277,-0.6588473,0.8904669 ],
        [ 6.838594,-0.7092623,0.8904669 ],
        [ 6.831178,-0.6765164,0.8904669 ],
        [ 6.8347945,-0.6928658,0.8904669 ],
        [ 6.8371983,-0.6873158,0.8904669 ],
        [ 6.838889,-0.67541456,0.8904669 ],
        [ 6.8205233,-0.6799454,0.8904669 ],
        [ 6.82308, -0.6836866,0.8904669 ],
        [ 6.8048053,-0.66048527,0.8904669 ],
        [ 6.8062515,-0.667025, 0.8904669 ],
        [ 6.816153,-0.66957015,0.8904669 ],
        [ 6.7924285,-0.62954813,0.8904669 ],
        [ 6.8000784,-0.64693445,0.8904669 ],
        [ 6.805936,-0.65152407,0.8904669 ],
        [ 6.7880177,-0.63149834,0.8904669 ],
        [ 6.7567143,-0.5525206,0.8904669 ],
        [ 6.7675834,-0.595406, 0.8904669 ],
        [ 6.7399373,-0.5204522,0.8904669 ],
        [ 6.7457128,-0.54969263,0.8904669 ],
        [ 6.75591, -0.5739015,0.8904669 ],
        [ 6.731859,-0.5214597,0.8904669 ],
        [ 6.734793,-0.5222138,0.8904669 ],
        [ 6.7488604,-0.48573834,0.8904669 ],
        [ 6.740039,-0.4896387,0.8904669 ],
        [ 6.75485, -0.4502704,0.8904669 ],
        [ 6.776262,-0.41259885,0.8904669 ],
        [ 6.779888,-0.4258669,0.8904669 ],
        [ 6.78437, -0.40234727,0.8904669 ]])]
    current_target_idx=0
    
    for i in range(len(trajectory_stack)):
        trajectory = opt_traj(robot_pos, trajectory, trajectory_stack[i], current_target_idx)
        current_target_idx = min(current_target_idx + 1, len(trajectory)-1)
        robot_pos = trajectory[current_target_idx]
        step += 1