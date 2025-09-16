import numpy as np
# nav_isaaclab/actors/pedestrian.py
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import isaacsim.core.utils.prims as prim_utils
from isaacsim.core.prims import XFormPrim
from isaacsim.sensors.camera import Camera
from isaacsim.core.api import World
import isaaclab.utils.math as math_utils
import isaacsim.core.utils.numpy.rotations as rot_utils
import os
import omni.replicator.core as rep

class CameraRobot:
    """行人类，封装行人初始化和运动相关功能"""
    
    def __init__(self, prim_path="/World/CameraRobot", resolution=(256, 256), frequency=50):
        # 初始化相机
        prim_utils.create_prim(prim_path, "Camera")
        self.camera = Camera(
            prim_path=prim_path,
            position=np.array([0.0, 0.0, 1.5]),
            frequency=frequency,     # 建议与渲染频率整除
            resolution=resolution,
            orientation=rot_utils.euler_angles_to_quats(
                np.array([0, 0, 0]), degrees=True
            )            # 如果 prim 不存在则新建
        )
        self.camera.initialize()
        print("render product path:", self.camera._render_product_path)
        # 绑定 replicator annotator 来拉帧
        self.rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb_annot.attach([prim_path])
    def get_rgb(self, simulation_app):
        """推进一帧渲染并返回 numpy RGB 图像"""
        # simulation_app.update()                 # 触发渲染
        rep.orchestrator.step()
        rgb = self.rgb_annot.get_data()        # numpy array (H, W, 4)
        print("rgb shape:", None if rgb is None else rgb.shape)
        if rgb is None or rgb.size == 0:
            return None
        return rgb[..., :3] 
    def set_world_pose_by_yaw(self, x,y,z,yaw):
        # angle_t = torch.tensor([angle], dtype=torch.float32)  # shape (1,)
        # axis_t = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)  # Z 轴旋转

        # # 5. 调用 quat_from_angle_axis
        # quat = math_utils.quat_from_angle_axis(angle_t, axis_t)
        yaw_t = torch.tensor([yaw], dtype=torch.float32)  # shape (1,)
        axis_t = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)  # Z 轴旋转
        roll_t  = torch.tensor([0.0], dtype=torch.float32, device=yaw_t.device)
        pitch_t = torch.tensor([0.0], dtype=torch.float32, device=yaw_t.device)

        # 5. 调用 quat_from_angle_axis
        quat = math_utils.quat_from_angle_axis(yaw_t, axis_t)

        quat_tensor = math_utils.quat_from_euler_xyz(roll_t,pitch_t, yaw_t)
        quat = quat_tensor[0].cpu().numpy()
        # qw, qx, qy, qz = math_utils.quat_from_euler_xyz(0.0, 0.0, yaw)
        # quat_wxyz = np.array([qw, qx, qy, qz])
        self.camera.set_world_pose(
            position=[x, y, z],
            orientation=quat,
            camera_axes='world',   # world: +Z up, +X forward；也可用 'usd' 或 'ros' 按需切换
        )
        return
    def set_world_pose_by_quat(self, x,y,z,quat):
        # qw, qx, qy, qz = math_utils.quat_from_euler_xyz(0.0, 0.0, yaw)
        # quat_wxyz = np.array([qw, qx, qy, qz])
        
        self.camera.set_world_pose(
            position=[x, y, z],
            orientation=quat,
            camera_axes='world',   # world: +Z up, +X forward；也可用 'usd' 或 'ros' 按需切换
        )
        return
    def get_world_pose(self):
        position, quat = self.camera.get_world_pose('world')
        roll,pitch,yaw = math_utils.euler_xyz_from_quat(quat.unsqueeze(0))
        return position, quat, (roll,pitch,yaw)



class Pedestrian:
    """行人类，封装行人初始化和运动相关功能"""
    
    def __init__(self, sim, device, prim_path, usd_path, waypoints,
                 interp_points=20, rotation_smoothing=0.3, linear_speed=1.0):
        """
        Args:
            waypoints: 可以是 (N,3) numpy 数组，或固定格式的 .npy 文件路径（列顺序 x,z,y）
        """
        self.sim = sim
        self.device = device
        self.prim_path = prim_path
        self.linear_speed = linear_speed
        self.rotation_smoothing = rotation_smoothing
        self.waypoint_tolerance = 0.05
        self.loop_path = True

        # 如果传进来的是路径字符串 → 自动读文件并转成 (x,y,z)
        if isinstance(waypoints, (str, bytes, os.PathLike)):
            arr = np.load(str(waypoints)).astype(np.float32)  # (N,3)，列 [x,z,y]
            self.waypoints = arr              # 重排成 (x,y,z)
        else:
            self.waypoints = np.asarray(waypoints, dtype=np.float32)

        self.final_target = np.asarray(self.waypoints[-1], dtype=np.float32)
        # 生成插值点
        self.interpolated_waypoints, self.segment_indices = \
            self.linear_interpolate_waypoints(self.waypoints, interp_points)
        self.current_waypoint_idx = 0

        # 创建人物 prim 并初始化朝向
        self._create_pedestrian(usd_path)
        self._initialize_orientation()

        print(f"行人初始化完成 - 原始路径点: {len(self.waypoints)}, 插值后: {len(self.interpolated_waypoints)}")

    def _create_pedestrian(self, usd_path):
        """创建行人USD节点"""

        self.person_prim = prim_utils.create_prim(
            prim_path=self.prim_path,
            prim_type="Xform",
            position=self.waypoints[0].tolist(),
            usd_path=usd_path,
            scale=(1.0, 1.0, 1.0)
        )

        # 创建XForm控制器
        self.person_xform = XFormPrim(self.prim_path)

    def _initialize_orientation(self):
        """初始化行人朝向，面向第一个路径点"""
        if len(self.waypoints) < 2:
            return

        first_segment_dir = self.waypoints[1] - self.waypoints[0]
        initial_yaw = np.arctan2(first_segment_dir[1], first_segment_dir[0])
        initial_yaw_deg = np.rad2deg(initial_yaw)
        initial_orientation = self.yaw_to_quaternion(initial_yaw_deg)

        # 修正：将参数名从rotations改为rotation
        rot_tensor = torch.tensor(initial_orientation, device=self.device).unsqueeze(0)
        self.person_xform.set_world_poses(None, rot_tensor)

    @staticmethod
    def linear_interpolate_waypoints(waypoints, num_points):
        """对路径点进行线性插值，生成平滑轨迹"""
        interpolated = []
        segment_indices = []
        for i in range(len(waypoints) - 1):
            start = waypoints[i]
            end = waypoints[i + 1]
            for t in np.linspace(0, 1, num_points, endpoint=False):
                interpolated_point = start + t * (end - start)
                interpolated.append(interpolated_point)
                segment_indices.append(i)
        if waypoints is not None and len(waypoints) > 0:
            interpolated.append(waypoints[-1])
            segment_indices.append(len(waypoints)-2 if len(waypoints)>=2 else 0)
        return np.array(interpolated), segment_indices

    @staticmethod
    def yaw_to_quaternion(yaw_deg: float) -> np.ndarray:
        """将绕Z轴的偏航角（度）转换为四元数 [w, x, y, z]"""
        adjusted_yaw = yaw_deg + 90  # 适配模型局部Y轴为前方
        r = R.from_euler('z', adjusted_yaw, degrees=True)
        quat = r.as_quat()  # [x, y, z, w]
        return np.array([quat[3], quat[0], quat[1], quat[2]])  # 转换为 [w, x, y, z]

    @staticmethod
    def quaternion_slerp(quat1, quat2, alpha):
        """自定义球面线性插值，确保平滑转向"""
        quat1 = quat1 / np.linalg.norm(quat1)
        quat2 = quat2 / np.linalg.norm(quat2)

        dot_product = np.dot(quat1, quat2)
        if dot_product < 0.0:
            quat2 = -quat2
            dot_product = -dot_product

        dot_product = np.clip(dot_product, -1.0, 1.0)
        theta = np.arccos(dot_product)
        sin_theta = np.sin(theta)

        if sin_theta < 1e-10:
            return (1.0 - alpha) * quat1 + alpha * quat2

        return (np.sin((1.0 - alpha) * theta) / sin_theta) * quat1 + \
               (np.sin(alpha * theta) / sin_theta) * quat2


    def get_pose(self):
        current_pos, current_rot = self.person_xform.get_world_poses()
        current_pos = current_pos[0].cpu().numpy()
        current_rot = current_rot[0].cpu().numpy()
        return current_pos, current_rot
    
    def finished(self):
        current_pos, current_rot = self.get_pose()
        p1 = np.array([current_pos[0], current_pos[1]])
        p2 = np.array([self.final_target[0], self.final_target[1]])
        dist = np.linalg.norm(p1 - p2)
        if dist < 0.5:
            return True
        return False


    def update(self, dt):
        """更新行人位置和朝向，应在仿真循环中调用"""
        # 获取当前状态
        current_pos, current_rot = self.person_xform.get_world_poses()
        current_pos = current_pos[0].cpu().numpy()
        current_rot = current_rot[0].cpu().numpy()

        # 目标点更新
        target_pos = self.interpolated_waypoints[self.current_waypoint_idx]
        distance_to_target = np.linalg.norm(current_pos - target_pos)

        if distance_to_target < self.waypoint_tolerance:
            self.current_waypoint_idx = (self.current_waypoint_idx + 1) % len(self.interpolated_waypoints)
            target_pos = self.interpolated_waypoints[self.current_waypoint_idx]

        # 计算移动方向
        direction = target_pos - current_pos
        distance = np.linalg.norm(direction)
        if distance < 1e-6:
            returnp2 = np.array([self.final_target[0], self.final_target[1]])


        direction_normalized = direction / distance

        # 计算新位置
        step_distance = self.linear_speed * dt
        new_pos = current_pos + direction_normalized * step_distance
        if np.linalg.norm(new_pos - target_pos) < step_distance:
            new_pos = target_pos

        # 计算目标朝向
        target_yaw = np.arctan2(direction_normalized[1], direction_normalized[0])
        target_yaw_deg = np.rad2deg(target_yaw)
        target_orientation = self.yaw_to_quaternion(target_yaw_deg)

        # 平滑转向
        smoothed_orientation = self.quaternion_slerp(
            current_rot, 
            target_orientation, 
            self.rotation_smoothing
        )

        # 更新位置和朝向
        new_pos_tensor = torch.tensor(new_pos, device=self.device).unsqueeze(0)
        new_rot_tensor = torch.tensor(smoothed_orientation, device=self.device).unsqueeze(0)
        # 修正：将参数名从rotations改为rotation
        self.person_xform.set_world_poses(new_pos_tensor, new_rot_tensor)

    @staticmethod
    def load_waypoints_xzy_npy(file_path: str) -> np.ndarray:
        """
        读取固定格式 .npy 路径（列顺序为 x,z,y），并返回 (N,3) 的 (x,y,z) 数组。
        不做额外校验/补值。
        """
        arr = np.load(file_path).astype(np.float32)  # 形状 (N,3)，列 [x, z, y]
        # 重新排序成 [x, y, z]
        return arr[:, [0, 2, 1]]

    def set_waypoints_from_xzy_npy(self, file_path: str, interp_points: int = 20):
        """
        读取 .npy（x,z,y），设置为当前行人路径，并重建插值与朝向。
        """
        self.waypoints = self.load_waypoints_xzy_npy(file_path)
        self.interpolated_waypoints, self.segment_indices = self.linear_interpolate_waypoints(
            self.waypoints, interp_points
        )
        self.current_waypoint_idx = 0
        self._initialize_orientation()
        return self.waypoints
    
    def attach_third_person_camera(
        self,
        name: str = "ThirdPersonCam",
        distance: float = 3.0,      # 相机离人物后方距离（沿人物局部 -Y）
        height: float = 1.6,        # 相机抬高
        pitch_deg: float = -12.0,   # 俯仰（向下为负）
        resolution=(1280, 720),
        set_viewport: bool = True,  # 是否把视口切到这台相机（有GUI时）
    ):
        """
        在人物身后挂一台相机，形成第三人称视角。
        约定：人物局部坐标 Y 为“前”，Z 为“上”（你的 yaw_to_quaternion 已按这个习惯适配）。
        相机设为人物的子 prim，并采用局部偏移：
          - 平移：(0, -distance, height)  -> 身后、抬高
          - 旋转：先 yaw +90° 让“相机前向 +X”对齐人物“前向 +Y”，再按 X 轴 pitch 俯仰。
        """

        # 1) 相机 prim 路径（作为人物 prim 的子节点）
        cam_prim_path = f"{self.prim_path}/{name}"

        # 2) 创建/封装相机 prim（不存在就创建）
        self.third_person_cam = Camera(
            prim_path=cam_prim_path,
            resolution=resolution,
        )

        # 3) 计算局部旋转四元数（wxyz）
        #    用 'xyz' 欧拉顺序：roll=0, pitch=pitch_deg（围绕X轴）, yaw=+90°（围绕Z轴）
        quat_xyzw = R.from_euler('xyz', [0.0, pitch_deg, 90.0], degrees=True).as_quat()
        quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float32)

        # 4) 设定“相对于父节点”的局部位姿（按 world 轴系解释：+Z up, +X forward）
        #    平移 (0, -distance, height) 表示沿人物局部 -Y 后退、抬高到 height
        self.third_person_cam.set_local_pose(
            translation=[0.0, -float(distance), float(height)],
            orientation=quat_wxyz,
            camera_axes='world',   # world: +Z up, +X forward；也可用 'usd' 或 'ros' 按需切换
        )
        # 参考：Camera 的 set_local_pose / orientation 四元数、camera_axes 说明。:contentReference[oaicite:1]{index=1}

        # 5) 可选：把当前视口切到这台相机（需要 GUI/有 viewport）
        if set_viewport:
            try:
                from omni.kit.viewport.utility import get_active_viewport
                vp = get_active_viewport()
                if vp:
                    vp.camera_path = cam_prim_path
            except Exception:
                pass
        return cam_prim_path
    
    
    # 实例化行人
    # pedestrian = Pedestrian(
    #     sim=sim,
    #     device=device,
    #     prim_path="/World/People/Person",
    #     usd_path=os.path.join(ISAACLAB_DIR, "People/Characters/male_adult_construction_03/male_adult_construction_03.usd"),
    #     waypoints=waypoints,
    #     rotation_smoothing=args_cli.rotation_smoothing,
    #     linear_speed=1.0
    # )
  # 循环里调用：        pedestrian.update(dt=sim_cfg.dt)