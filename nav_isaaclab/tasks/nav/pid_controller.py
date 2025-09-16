import torch
import numpy as np
import math
import isaaclab.utils.math as math_utils


class PIDController:
    """PID controller for robot navigation with position and orientation control."""
    
    def __init__(self, device, Kp=0.5, Ki=0.0, Kd=0.0, dt=0.2, max_linear_vel=0.5, max_angular_vel=0.5):
        """Initialize PID controller.
        
        Args:
            device: PyTorch device for tensor operations
            Kp: Proportional gain
            Ki: Integral gain  
            Kd: Derivative gain
            dt: Time step
            max_linear_vel: Maximum linear velocity
            max_angular_vel: Maximum angular velocity
        """
        self.device = device
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel
        
        # PID state variables
        self.error_sum = 0.0
        self.prev_error = 0.0
        
    def reset(self):
        """Reset PID controller state."""
        self.error_sum = 0.0
        self.prev_error = 0.0
        
    def compute_velocity_command(self, current_pos, target_pos, current_yaw):
        """Compute velocity command based on current and target positions.
        
        Args:
            current_pos: Current robot position (x, y, z) in world frame
            target_pos: Target position (x, y, z) in world frame  
            current_yaw: Current robot yaw angle in radians
            
        Returns:
            torch.Tensor: Velocity command [linear_x, linear_y, angular_z]
        """
        # Convert to body frame for linear velocity control
        relative_pos = torch.tensor(target_pos - current_pos, device=self.device).to(torch.float32)
        
        # Create yaw quaternion for frame transformation
        yaw_quat = torch.tensor([math.cos(current_yaw/2), 0, 0, math.sin(current_yaw/2)], device=self.device)
        target_pos_body_frame = math_utils.quat_apply_inverse(yaw_quat.unsqueeze(0), relative_pos.unsqueeze(0)).squeeze(0)
        
        # PID control for linear velocity
        correction, self.error_sum, self.prev_error = self._pid_control(
            0.0, target_pos_body_frame[0], self.error_sum, self.prev_error
        )
        
        # Compute target yaw and angular velocity
        target_yaw = self._compute_target_yaw(current_pos[:2], target_pos[:2])
        yaw_diff = self._normalize_angle(target_yaw - current_yaw)
        target_yaw_rate = np.clip(0.1 * yaw_diff / self.dt, -self.max_angular_vel, self.max_angular_vel)
        
        # Create velocity command
        vel_command = torch.zeros(3, device=self.device)
        vel_command[0] = torch.clamp(torch.as_tensor(correction, device=self.device, dtype=torch.float32),
                             0.0, self.max_linear_vel)
        vel_command[1] = 0.0  # No lateral movement
        vel_command[2] = torch.tensor(target_yaw_rate, device=self.device)
        
        return vel_command
        
    def _pid_control(self, current_position, target_position, error_sum, prev_error):
        """PID controller implementation."""
        error = target_position - current_position
        error_sum += error * self.dt
        error_diff = (error - prev_error) / self.dt
        correction = self.Kp * error + self.Ki * error_sum + self.Kd * error_diff
        prev_error = error
        return correction, error_sum, prev_error
    
    def _compute_target_yaw(self, current_position, target_position):
        """Compute target yaw angle based on current and target positions."""
        delta_position = target_position - current_position
        target_yaw = np.arctan2(delta_position[1], delta_position[0])
        return target_yaw % (2 * np.pi)
    
    def _normalize_angle(self, angle):
        """Normalize angle to [-pi, pi] range."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
import numpy as np

class ArcLengthPath:
    def __init__(self, xy_yaw_points):
        self.points = np.array(xy_yaw_points)  # shape = (N, 3)
        self.N = len(self.points)

        # 1. 计算每段的距离
        diffs = np.diff(self.points[:, :2], axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        self.s = np.zeros(self.N)
        self.s[1:] = np.cumsum(seg_lengths)  # 弧长累计
        self.s_total = self.s[-1]

    def _interp(self, s_query):
        """给定弧长 s_query，返回插值后的 (x, y, yaw)"""
        # 限制范围
        s_query = np.clip(s_query, 0, self.s_total)

        # 找到所在区间
        idx = np.searchsorted(self.s, s_query) - 1
        idx = np.clip(idx, 0, self.N - 2)

        # 插值比例
        t = (s_query - self.s[idx]) / (self.s[idx+1] - self.s[idx] + 1e-8)

        # x, y 线性插值
        x = (1-t)*self.points[idx, 0] + t*self.points[idx+1, 0]
        y = (1-t)*self.points[idx, 1] + t*self.points[idx+1, 1]

        # yaw 用插值防止跳变
        yaw0 = self.points[idx, 2]
        yaw1 = self.points[idx+1, 2]
        dyaw = np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0))
        yaw = yaw0 + t * dyaw

        return x, y, yaw, idx


class TrajectoryFollower:
    def __init__(self, path_xyyaw, total_time,
                 kp_xy=1.0, ki_xy=0.0, kd_xy=0.0,
                 kp_yaw=0.5, ki_yaw=0.0, kd_yaw=0.0):

        # 如果只有一个点 → 复制一下避免插值出错
        if len(path_xyyaw) == 1:
            path_xyyaw = [path_xyyaw[0], path_xyyaw[0]]

        self.path = ArcLengthPath(path_xyyaw)
        self.total_time = total_time
        self.start_time = None

        # xy PID 参数
        self.kp_xy = kp_xy
        self.ki_xy = ki_xy
        self.kd_xy = kd_xy

        # yaw PID 参数
        self.kp_yaw = kp_yaw
        self.ki_yaw = ki_yaw
        self.kd_yaw = kd_yaw

        # 状态变量
        self.integral_err_xy = np.zeros(2)
        self.prev_err_xy = np.zeros(2)

        self.integral_err_yaw = 0.0
        self.prev_err_yaw = 0.0

    def reset(self, start_time):
        self.start_time = start_time
        self.integral_err_xy[:] = 0
        self.prev_err_xy[:] = 0
        self.integral_err_yaw = 0.0
        self.prev_err_yaw = 0.0

    def step(self, current_time, x_cur, y_cur, yaw_cur):
        if self.start_time is None:
            self.start_time = current_time

        # 1. 计算当前参考位置（轨迹插值）
        elapsed = current_time - self.start_time
        progress = min(elapsed / self.total_time, 1.0)
        s_target = progress * self.path.s_total
        x_ref, y_ref, yaw_ref, idx = self.path._interp(s_target)

        # ---------------- XY PID ----------------
        dx = x_ref - x_cur
        dy = y_ref - y_cur
        err_xy = np.array([dx.cpu().numpy(), dy.cpu().numpy()])

        self.integral_err_xy += err_xy
        derr_xy = err_xy - self.prev_err_xy
        self.prev_err_xy = err_xy

        correction_xy = (
            self.kp_xy * err_xy +
            self.ki_xy * self.integral_err_xy +
            self.kd_xy * derr_xy
        )

        # ---------------- Yaw PID ----------------
        dyaw = np.arctan2(np.sin(yaw_ref - yaw_cur), np.cos(yaw_ref - yaw_cur))

        self.integral_err_yaw += dyaw
        derr_yaw = dyaw - self.prev_err_yaw
        self.prev_err_yaw = dyaw

        correction_yaw = (
            self.kp_yaw * dyaw +
            self.ki_yaw * self.integral_err_yaw +
            self.kd_yaw * derr_yaw
        )

        # ---------------- 合成控制 ----------------
        x_cmd = x_ref + correction_xy[0]
        y_cmd = y_ref + correction_xy[1]

        # yaw 通常不能瞬间跳太快，加个限速
        max_yaw_delta = 0.05  # 每步最大转角 (rad)
        yaw_cmd = yaw_cur + np.clip(correction_yaw, -max_yaw_delta, max_yaw_delta)

        yaw_cmd = yaw_ref

        return x_cmd, y_cmd, yaw_cmd, idx
