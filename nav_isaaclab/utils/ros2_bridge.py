import torch
import numpy as np
from typing import Optional, Dict, Any
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, LaserScan, CameraInfo
from geometry_msgs.msg import TransformStamped, Point
from tf2_ros import TransformBroadcaster
from cv_bridge import CvBridge
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
import tf_transformations


class IsaacLabROS2Bridge(Node):
    """Bridge between Isaac Lab sensors and ROS2."""
    
    def __init__(self, node_name: str = "isaaclab_bridge"):
        super().__init__(node_name)
        
        # Initialize publishers
        self.rgb_pub = self.create_publisher(Image, '/camera/rgb/image_raw', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 10)
        self.camera_info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', 10)
        self.lidar_pub = self.create_publisher(PointCloud2, '/lidar/points', 10)
        self.laser_scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        
        # Add trajectory visualization publisher
        self.trajectory_pub = self.create_publisher(MarkerArray, '/trajectory/expert_path', 10)
        
        # Transform broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)
        
        # CV Bridge for image conversion
        self.cv_bridge = CvBridge()
        
        # Frame IDs
        self.base_frame = "base_link"
        self.camera_frame = "camera_link"
        self.lidar_frame = "lidar_link"
        self.map_frame = "map"
        
        self.get_logger().info("Isaac Lab ROS2 Bridge initialized")

    def publish_rgb_image(self, rgb_data: torch.Tensor, timestamp: Optional[float] = None):
        """Publish RGB image data."""
        if rgb_data.dim() == 4:  # (batch, height, width, channels)
            rgb_data = rgb_data[0]  # Take first batch
        
        # Convert to numpy and ensure correct format
        rgb_np = rgb_data.cpu().numpy().astype(np.uint8)
        
        # Create ROS message
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.camera_frame
        
        rgb_msg = self.cv_bridge.cv2_to_imgmsg(rgb_np, encoding="rgb8")
        rgb_msg.header = header
        
        self.rgb_pub.publish(rgb_msg)

    def publish_depth_image(self, depth_data: torch.Tensor, timestamp: Optional[float] = None):
        """Publish depth image data."""
        if depth_data.dim() == 5:  # (batch, 1, height, width, 1)
            depth_data = depth_data[0, 0, :, :, 0]  # Take first batch and remove extra dims
        elif depth_data.dim() == 4:  # (batch, height, width, 1)
            depth_data = depth_data[0, :, :, 0]
        
        # Convert to numpy (meters)
        depth_np = depth_data.cpu().numpy().astype(np.float32)
        
        # Create ROS message
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.camera_frame
        
        depth_msg = self.cv_bridge.cv2_to_imgmsg(depth_np, encoding="32FC1")
        depth_msg.header = header
        
        self.depth_pub.publish(depth_msg)

    def publish_camera_info(self, width: int, height: int, fx: float, fy: float, 
                          cx: float, cy: float, timestamp: Optional[float] = None):
        """Publish camera info."""
        camera_info = CameraInfo()
        camera_info.header.stamp = self.get_clock().now().to_msg()
        camera_info.header.frame_id = self.camera_frame
        
        camera_info.width = width
        camera_info.height = height
        
        # Camera matrix
        camera_info.k = [fx, 0.0, cx,
                        0.0, fy, cy,
                        0.0, 0.0, 1.0]
        
        # Projection matrix
        camera_info.p = [fx, 0.0, cx, 0.0,
                        0.0, fy, cy, 0.0,
                        0.0, 0.0, 1.0, 0.0]
        
        self.camera_info_pub.publish(camera_info)

    def publish_lidar_pointcloud(self, lidar_hits: torch.Tensor, timestamp: Optional[float] = None):
        """发布雷达点云，修复坐标系问题"""
        if lidar_hits.dim() == 3:
            lidar_hits = lidar_hits[0]
        
        # 转换到numpy
        points_np = lidar_hits.cpu().numpy()
        
        
        # 过滤无效点
        valid_mask = np.isfinite(points_np).all(axis=1)
        points_np = points_np[valid_mask]
        
        
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.lidar_frame
        
        pc_msg = pc2.create_cloud_xyz32(header, points_np)
        self.lidar_pub.publish(pc_msg)

    def publish_transforms(self, robot_pos: np.ndarray, robot_quat: np.ndarray, 
                          camera_offset: tuple = (0.1, 0.0, 0.5),
                          lidar_offset: tuple = (0.15, 0.0, 0.6)):
        """Publish TF transforms."""
        current_time = self.get_clock().now().to_msg()
        
        # Base link to world transform
        t_base = TransformStamped()
        t_base.header.stamp = current_time
        t_base.header.frame_id = "world"
        t_base.child_frame_id = self.base_frame
        t_base.transform.translation.x = float(robot_pos[0])
        t_base.transform.translation.y = float(robot_pos[1])
        t_base.transform.translation.z = float(robot_pos[2])
        t_base.transform.rotation.x = float(robot_quat[1])
        t_base.transform.rotation.y = float(robot_quat[2])
        t_base.transform.rotation.z = float(robot_quat[3])
        t_base.transform.rotation.w = float(robot_quat[0])
        
        # Camera transform
        t_camera = TransformStamped()
        t_camera.header.stamp = current_time
        t_camera.header.frame_id = self.base_frame
        t_camera.child_frame_id = self.camera_frame
        t_camera.transform.translation.x = camera_offset[0]
        t_camera.transform.translation.y = camera_offset[1]
        t_camera.transform.translation.z = camera_offset[2]
        # Camera rotation (facing forward)
        q_cam = tf_transformations.quaternion_from_euler(0, 0, 0)
        t_camera.transform.rotation.x = q_cam[0]
        t_camera.transform.rotation.y = q_cam[1]
        t_camera.transform.rotation.z = q_cam[2]
        t_camera.transform.rotation.w = q_cam[3]
        
        # Lidar transform
        t_lidar = TransformStamped()
        t_lidar.header.stamp = current_time
        t_lidar.header.frame_id = self.base_frame
        t_lidar.child_frame_id = self.lidar_frame
        t_lidar.transform.translation.x = lidar_offset[0]
        t_lidar.transform.translation.y = lidar_offset[1]
        t_lidar.transform.translation.z = lidar_offset[2]
        # Lidar rotation (facing forward)
        q_lidar = tf_transformations.quaternion_from_euler(0, 0, 0)
        t_lidar.transform.rotation.x = q_lidar[0]
        t_lidar.transform.rotation.y = q_lidar[1]
        t_lidar.transform.rotation.z = q_lidar[2]
        t_lidar.transform.rotation.w = q_lidar[3]
        
        # Broadcast transforms
        self.tf_broadcaster.sendTransform([t_base, t_camera, t_lidar])

    def publish_expert_trajectory(self, expert_path: np.ndarray, current_target_idx: int = 0):
        """发布专家轨迹到RViz2进行可视化
        
        Args:
            expert_path: 专家路径点数组 (N, 3)
            current_target_idx: 当前目标点索引，用于高亮显示
        """
        marker_array = MarkerArray()
        
        delete_marker = Marker()
        delete_marker.header.frame_id = "world"  
        delete_marker.header.stamp = self.get_clock().now().to_msg()
        delete_marker.action = Marker.DELETEALL
        marker_array.markers.append(delete_marker)
        
        line_marker = Marker()
        line_marker.header.frame_id = "world"  
        line_marker.header.stamp = self.get_clock().now().to_msg()
        line_marker.ns = "expert_path"
        line_marker.id = 0
        line_marker.type = Marker.LINE_STRIP
        line_marker.action = Marker.ADD
        line_marker.pose.orientation.w = 1.0
        
        line_marker.scale.x = 0.05  # 线宽
        line_marker.color.r = 0.0
        line_marker.color.g = 1.0
        line_marker.color.b = 0.0
        line_marker.color.a = 0.8
        
        for point in expert_path:
            p = Point()
            p.x = float(point[0])
            p.y = float(point[1])
            p.z = float(point[2])
            line_marker.points.append(p)
        
        marker_array.markers.append(line_marker)
        
        for i, point in enumerate(expert_path):
            sphere_marker = Marker()
            sphere_marker.header.frame_id = "world"  
            sphere_marker.header.stamp = self.get_clock().now().to_msg()
            sphere_marker.ns = "waypoints"
            sphere_marker.id = i + 1
            sphere_marker.type = Marker.SPHERE
            sphere_marker.action = Marker.ADD
            
            sphere_marker.pose.position.x = float(point[0])
            sphere_marker.pose.position.y = float(point[1])
            sphere_marker.pose.position.z = float(point[2])
            sphere_marker.pose.orientation.w = 1.0
            
            sphere_marker.scale.x = 0.2
            sphere_marker.scale.y = 0.2
            sphere_marker.scale.z = 0.2
            
            if i == current_target_idx:
                sphere_marker.color.r = 1.0
                sphere_marker.color.g = 0.0
                sphere_marker.color.b = 0.0
                sphere_marker.color.a = 1.0
                sphere_marker.scale.x = 0.3
                sphere_marker.scale.y = 0.3
                sphere_marker.scale.z = 0.3
            else:
                sphere_marker.color.r = 0.0
                sphere_marker.color.g = 0.0
                sphere_marker.color.b = 1.0
                sphere_marker.color.a = 0.7
            
            marker_array.markers.append(sphere_marker)
        

        if len(expert_path) > 0:
            start_marker = Marker()
            start_marker.header.frame_id = "world" 
            start_marker.header.stamp = self.get_clock().now().to_msg()
            start_marker.ns = "start_end"
            start_marker.id = 1000
            start_marker.type = Marker.CYLINDER
            start_marker.action = Marker.ADD
            
            start_marker.pose.position.x = float(expert_path[0][0])
            start_marker.pose.position.y = float(expert_path[0][1])
            start_marker.pose.position.z = float(expert_path[0][2])
            start_marker.pose.orientation.w = 1.0
            
            start_marker.scale.x = 0.4
            start_marker.scale.y = 0.4
            start_marker.scale.z = 0.1
            start_marker.color.r = 0.0
            start_marker.color.g = 1.0
            start_marker.color.b = 0.0
            start_marker.color.a = 0.8
            
            marker_array.markers.append(start_marker)
            
            end_marker = Marker()
            end_marker.header.frame_id = "world" 
            end_marker.header.stamp = self.get_clock().now().to_msg()
            end_marker.ns = "start_end"
            end_marker.id = 1001
            end_marker.type = Marker.CYLINDER
            end_marker.action = Marker.ADD
            
            end_marker.pose.position.x = float(expert_path[-1][0])
            end_marker.pose.position.y = float(expert_path[-1][1])
            end_marker.pose.position.z = float(expert_path[-1][2])
            end_marker.pose.orientation.w = 1.0
            
            end_marker.scale.x = 0.4
            end_marker.scale.y = 0.4
            end_marker.scale.z = 0.1
            end_marker.color.r = 1.0
            end_marker.color.g = 0.0
            end_marker.color.b = 0.0
            end_marker.color.a = 0.8
            
            marker_array.markers.append(end_marker)
        
        self.trajectory_pub.publish(marker_array)
        # self.get_logger().info(f"Published expert trajectory with {len(expert_path)} waypoints")
