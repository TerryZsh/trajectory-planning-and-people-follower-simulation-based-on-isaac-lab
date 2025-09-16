import numpy as np
import math
import heapq
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

class Planner:
    """
        基于TSDF的轨迹生成和优化
        1.A*生成轨迹
        2.基于贪婪的局部点位优化
        3.基于三次线条优化
    """
    def __init__(
            self,
            tsdf_map: np.ndarray, 
            map_info: dict, 
            safety_margin: float = 0.15, 
            truncation_distance: float = 0.5, 
            optimization_radius: float = 0.3):
        
        self.tsdf_map = tsdf_map

        self.map_info = map_info
        self.resolution = self.map_info['resolution']
        self.origin_x, self.origin_y = self.map_info['origin']

        self.safety_margin = safety_margin
        self.truncation_distance = truncation_distance
        self.optimization_radius = optimization_radius

    def generate(
            self, 
            start_point: List[float], 
            end_point: List[float]):
        """
        集成A*搜索和贪婪优化的路径规划算法
        
        参数:
            tsdf_map: 下采样后的TSDF地图
            map_info: 地图元信息
            start_point: 起点世界坐标 [x, y]
            end_point: 终点世界坐标 [x, y]
            safety_margin: 安全边际距离（米）
            truncation_distance: TSDF截断距离
            optimization_radius: 贪婪优化搜索半径（米）
        
        返回:
            path: 优化后的路径点数组 (n, 2)，世界坐标
        """
        # 阶段1: A*基础路径规划
        start_i, start_j = self.world_to_grid(start_point[0], start_point[1])
        goal_i, goal_j = self.world_to_grid(end_point[0], end_point[1])
        
        # 验证起点终点安全性
        if not self.is_safe(start_i, start_j):
            print(f"起点不安全 - TSDF值: {self.tsdf_map[start_i, start_j]:.3f}")
            return None
        if not self.is_safe(goal_i, goal_j):
            print(f"终点不安全 - TSDF值: {self.tsdf_map[goal_i, goal_j]:.3f}")
            return None
        
        # A*算法实现
        open_set = []
        heapq.heappush(open_set, (0, start_i, start_j))
        
        came_from = {}
        g_score = np.full(self.tsdf_map.shape, np.inf)
        g_score[start_i, start_j] = 0
        
        f_score = np.full(self.tsdf_map.shape, np.inf)
        f_score[start_i, start_j] = self.heuristic(start_i, start_j, goal_i, goal_j)
        
        open_set_hash = {(start_i, start_j)}
        
        iterations = 0
        max_iterations = self.tsdf_map.size * 10
        
        path_found = False
        while open_set and iterations < max_iterations:
            iterations += 1
            
            current_f, current_i, current_j = heapq.heappop(open_set)
            open_set_hash.remove((current_i, current_j))
            
            if current_i == goal_i and current_j == goal_j:
                path_found = True
                break
            
            for (neighbor, move_cost) in self.get_weighted_neighbors(current_i, current_j):
                ni, nj = neighbor
                
                if not self.is_safe(ni, nj):
                    continue
                
                tentative_g = g_score[current_i, current_j] + move_cost
                
                if tentative_g < g_score[ni, nj]:
                    came_from[(ni, nj)] = (current_i, current_j)
                    g_score[ni, nj] = tentative_g
                    f_value = tentative_g + self.heuristic(ni, nj, goal_i, goal_j)
                    f_score[ni, nj] = f_value
                    
                    if (ni, nj) not in open_set_hash:
                        heapq.heappush(open_set, (f_value, ni, nj))
                        open_set_hash.add((ni, nj))
        
        if not path_found:
            print("A*未能找到路径")
            return None
        
        path_grid = []
        current = (goal_i, goal_j)
        while current in came_from:
            path_grid.append(current)
            current = came_from[current]
        path_grid.append((start_i, start_j))
        path_grid.reverse()
        
        raw_path = np.array([self.grid_to_world(i, j) for i, j in path_grid])
        # print(f"A*找到原始路径，长度: {len(raw_path)}点，迭代: {iterations}")
        
        # 阶段2: 贪婪局部优化
        optimized_path = raw_path.copy()
        for i in range(1, len(raw_path) - 1):
            optimized_path[i] = self.greedy_optimize_point(raw_path[i], self.optimization_radius)
            
            # optimized_tsdf = self.get_tsdf_value(optimized_path[i][0], optimized_path[i][1])
            # original_tsdf = self.get_tsdf_value(raw_path[i][0], raw_path[i][1])
            
            # if optimized_tsdf > original_tsdf:
            #     print(f"点{i}: TSDF值从{original_tsdf:.3f}优化到{optimized_tsdf:.3f}")
        
        min_tsdf = float('inf')
        for point in optimized_path:
            tsdf_val = self.get_tsdf_value(point[0], point[1])
            min_tsdf = min(min_tsdf, tsdf_val)
        
        if min_tsdf < self.safety_margin:
            # print(f"警告：优化后路径最小TSDF值{min_tsdf:.3f}低于安全阈值{self.safety_margin}")
            return raw_path
        
        # print(f"优化完成，最小安全距离: {min_tsdf:.3f}m")
        return optimized_path
    
    # 坐标转换函数
    def world_to_grid(self, x, y):
        i = int((y - self.origin_y) / self.resolution)
        j = int((x - self.origin_x) / self.resolution)
        return i, j
    
    def grid_to_world(self, i, j):
        x = self.origin_x + j * self.resolution + self.resolution / 2
        y = self.origin_y + i * self.resolution + self.resolution / 2
        return x, y
    
    def get_tsdf_value(self, x, y):
        i, j = self.world_to_grid(x, y)
        if 0 <= i < self.tsdf_map.shape[0] and 0 <= j < self.tsdf_map.shape[1]:
            return self.tsdf_map[i, j]
        return -1.0
    
    def is_safe(self, i, j):
        if not (0 <= i < self.tsdf_map.shape[0] and 0 <= j < self.tsdf_map.shape[1]):
            return False
        return self.tsdf_map[i, j] >= self.safety_margin
    
    def check_world_pos(self,x,y):
        i, j = self.world_to_grid(x,y)
        return self.is_safe(i, j)
    
    def get_weighted_neighbors(self, i, j):
        neighbors = []
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                
                ni, nj = i + di, j + dj
                if 0 <= ni < self.tsdf_map.shape[0] and 0 <= nj < self.tsdf_map.shape[1]:
                    # 基础移动成本
                    base_cost = 1.414 if di != 0 and dj != 0 else 1.0
                    
                    # TSDF感知的成本调整
                    tsdf_value = self.tsdf_map[ni, nj]
                    
                    if tsdf_value < 0:  # 障碍物区域
                        obstacle_penalty = 1.0 + abs(tsdf_value) * 3.0
                        total_cost = base_cost * obstacle_penalty
                    else:  # 自由区域
                        free_bonus = 1.0 / (1.0 + tsdf_value * 1.0)
                        total_cost = base_cost * free_bonus
                    
                    neighbors.append(((ni, nj), total_cost))
        return neighbors
    
    # 启发式函数
    def heuristic(self, i1, j1, i2, j2):
        dx = (j2 - j1) * self.resolution
        dy = (i2 - i1) * self.resolution
        return math.sqrt(dx*dx + dy*dy)

    def greedy_optimize_point(self, point, radius):
        """在指定半径内贪婪优化单个点"""
        best_point = point.copy()
        best_tsdf = self.get_tsdf_value(point[0], point[1])
        
        search_steps = max(1, int(radius / self.resolution))
        
        for di in range(-search_steps, search_steps + 1):
            for dj in range(-search_steps, search_steps + 1):
                if di == 0 and dj == 0:
                    continue
                
                candidate_x = point[0] + dj * self.resolution
                candidate_y = point[1] + di * self.resolution
                candidate_tsdf = self.get_tsdf_value(candidate_x, candidate_y)
                
                if candidate_tsdf > best_tsdf:
                    best_tsdf = candidate_tsdf
                    best_point = np.array([candidate_x, candidate_y])
        return best_point
    
    def build_allowed_mask(self):
        """Build boolean mask: True = allowed/passable (tsdf >= safety_margin)."""
        # clip optional if you want to avoid extreme TSDF values
        # tsdf = np.clip(self.tsdf_map, -self.truncation_distance, self.truncation_distance)  # optional
        mask = self.tsdf_map >= self.safety_margin
        return mask
    
    def cache_allowed_indices(self, mask=None):
        """Compute and cache allowed grid cell indices for fast sampling."""
        if mask is None:
            mask = self.build_allowed_mask()
        allowed_idx = np.argwhere(mask)  # array of shape (N,2) with rows [i, j]
        if allowed_idx.size == 0:
            raise RuntimeError("No allowed cells found. Check safety_margin or tsdf_map.")
        self._allowed_idx = allowed_idx
        return allowed_idx
    
    def sample_one_in_allowed(self, rng=None):
        """Sample one random point in allowed area (world coords)."""
        
        # 如果没有提供随机数生成器，使用默认的 np.random 默认生成器
        if rng is None:
            rng = np.random.default_rng()
        tsdf = self.tsdf_map
        
        print(
            "TSDF stats:",
            "min=", np.nanmin(tsdf), 
            "p5=", np.nanpercentile(tsdf, 5),
            "p50=", np.nanpercentile(tsdf, 50),
            "p95=", np.nanpercentile(tsdf, 95),
            "max=", np.nanmax(tsdf),
            "nan_cnt=", np.isnan(tsdf).sum()
        )

        # 如果没有缓存可通行区域的索引，就执行缓存操作
        if not hasattr(self, "_allowed_idx"):
            self.cache_allowed_indices()

        # 随机选择一个索引
        idx = self._allowed_idx[rng.integers(0, len(self._allowed_idx))]
        i, j = int(idx[0]), int(idx[1])  # 将索引转为整数
        
        # 在网格内进行细微的抖动（jitter），避免总是生成同样的点
        rx = rng.random() * self.resolution  # x方向的抖动
        ry = rng.random() * self.resolution  # y方向的抖动

        # 根据网格坐标，计算世界坐标，使用网格的左上角坐标 + 抖动量
        x = self.origin_x + j * self.resolution + rx
        y = self.origin_y + i * self.resolution + ry

        return x, y
    


    def visualize_sampled(self,tsdf_map, sampled_points, map_info, save_path_for_points):
        """
        可视化采样点在 TSDF 地图上的位置

        参数:
            tsdf_map: TSDF 地图（二维 numpy 数组）
            sampled_points: 采样点的世界坐标（二维 numpy 数组，每行是一个 [x, y] 点）
            map_info: 地图元信息，包含 'origin' 和 'resolution' 等
            save_path_for_points: 如果提供，保存结果到指定路径
        """

        # 创建一个新的图形
        fig, ax = plt.subplots(figsize=(8, 8))

        # 颜色映射：红色表示障碍物区域，绿色表示可通行区域
        colors = [(0, 'red'), (0.4, 'orange'), (0.6, 'yellow'), (1, 'green')]
        cmap = LinearSegmentedColormap.from_list('tsdf_cmap', colors)
        
        # 设置 TSDF 图像的显示范围
        extent = [
            map_info['origin'][0], 
            map_info['origin'][0] + tsdf_map.shape[1] * map_info['resolution'],
            map_info['origin'][1],
            map_info['origin'][1] + tsdf_map.shape[0] * map_info['resolution']
        ]

        # 绘制 TSDF 地图
        im = ax.imshow(tsdf_map, cmap=cmap, extent=extent, origin='lower', alpha=0.7, vmin=-0.5, vmax=0.5)
        
        # 绘制采样点
        if sampled_points is not None and len(sampled_points) > 0:
            ax.scatter(sampled_points[:, 0], sampled_points[:, 1], c='blue', s=20, label='Sampled Points', alpha=0.7)

        # 显示地图坐标轴
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        
        # 标注采样点
        ax.legend(loc='upper right')
        
        # 添加颜色条
        cbar = fig.colorbar(im, ax=ax, label='TSDF Distance (m)')
        
        # 设置标题
        ax.set_title('TSDF Map with Sampled Points', fontsize=14, fontweight='bold')

        # 如果给定了保存路径，就保存图像
        if save_path_for_points:
            plt.savefig(save_path_for_points, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存至 {save_path_for_points}")
        
        # 展示图像
        plt.show()

    import numpy as np

    def pick_two_points(self, sampled_points, start_point=None, end_point=None, min_distance=5.0, rng=None):
        """
        从 sampled_points 中选取两个点，满足距离约束和起点终点重复约束。

        参数:
            sampled_points: list 或 ndarray，形状 (N,2)，存放候选点
            start_point: 起点 (x,y)，可以 None
            end_point: 终点 (x,y)，可以 None
            min_distance: 两点之间的最小距离
            rng: 随机数生成器

        返回:
            (p1, p2): 选中的两个点 (tuple of np.ndarray)
        """
        if rng is None:
            rng = np.random.default_rng()

        sampled_points = np.array(sampled_points)

        # 候选集合 = 采样点 + 起点终点（如果存在）
        candidates = []
        for p in sampled_points:
            candidates.append(("sample", np.array(p)))
        if start_point is not None:
            candidates.append(("start", np.array(start_point)))
        if end_point is not None:
            candidates.append(("end", np.array(end_point)))

        # 不断随机尝试，直到找到合适的两个点
        for _ in range(1000):  # 防止死循环
            tag1, p1 = candidates[rng.integers(len(candidates))]
            tag2, p2 = candidates[rng.integers(len(candidates))]

            # 要求不是完全相同的点
            if np.allclose(p1, p2):
                continue

            # 不能起点和终点同时重复
            if tag1 == "start" and tag2 == "end":
                continue
            if tag1 == "end" and tag2 == "start":
                continue

            # 距离要求
            if np.linalg.norm(p1 - p2) >= min_distance:
                return p1, p2

        raise RuntimeError("无法找到满足条件的点对")
    
    @staticmethod
    def calculate_path_length(path: np.ndarray) -> float:
        """
        计算路径总长度，避免 NaN 和无效点
        """
        if path is None or len(path) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(1, len(path)):
            if (np.isfinite(path[i][0]) and np.isfinite(path[i][1]) and
                np.isfinite(path[i-1][0]) and np.isfinite(path[i-1][1])):
                seg_len = np.linalg.norm(path[i] - path[i-1])
                if np.isfinite(seg_len):
                    total_length += seg_len
                else:
                    print(f"⚠️ 警告：第 {i} 段路径长度为 NaN 或 inf")
            else:
                print(f"⚠️ 警告：第 {i} 个点包含 NaN 或 inf")
        return total_length





from scipy import interpolate
from scipy.interpolate import make_interp_spline

class TrajOpt:
    def __init__(self, min_distance: float = 0.05):
        self.min_distance = min_distance

    def cubic_spline_smoothing(self, path: np.ndarray, num_points: int = None) -> np.ndarray:
        """
        增强的三次样条插值平滑，包含预处理和错误处理
        """
        
        if path is None or len(path) < 3:
            return path
        
        # 1. 检查并清理无效值
        if np.any(~np.isfinite(path)):
            print("警告：路径包含NaN或无穷大值，清理无效点")
            valid_mask = np.all(np.isfinite(path), axis=1)
            path = path[valid_mask]
            if len(path) < 3:
                print("有效点不足，返回原始路径")
                return path
        
        # 2. 移除重复或过于接近的点
        path = self.remove_duplicate_points(path)
        
        if len(path) < 3:
            print("去重后点不足，返回原始路径")
            return path
        
        # 3. 计算累积距离
        distances = np.zeros(len(path))
        for i in range(1, len(path)):
            segment_length = np.linalg.norm(path[i] - path[i-1])
            distances[i] = distances[i-1] + max(segment_length, 1e-6)  # 避免零距离
        
        # 4. 检查距离序列的有效性
        if distances[-1] < 1e-6:
            print("路径总长度过小，无法进行样条插值")
            return path
        
        # 5. 确定插值点数
        if num_points is None:
            avg_segment_length = distances[-1] / (len(path) - 1)
            num_points = min(500, max(100, int(distances[-1] / avg_segment_length * 2)))
        
        try:
            # 6. 三次样条插值（增加平滑参数s）
            # 使用较小的平滑参数，避免过拟合
            tck_x = interpolate.splrep(distances, path[:, 0], s=0.1, k=3)
            tck_y = interpolate.splrep(distances, path[:, 1], s=0.1, k=3)
            
            smooth_distances = np.linspace(0, distances[-1], num_points)
            smooth_x = interpolate.splev(smooth_distances, tck_x, der=0)
            smooth_y = interpolate.splev(smooth_distances, tck_y, der=0)
            
            smoothed_path = np.column_stack((smooth_x, smooth_y))
            
            # 7. 验证结果
            if np.any(~np.isfinite(smoothed_path)):
                raise ValueError("样条插值产生无效值")
            
            # 8. 后处理：确保起点终点不变
            smoothed_path[0] = path[0]
            smoothed_path[-1] = path[-1]
            
            return smoothed_path
            
        except Exception as e:
            print(f"三次样条插值失败: {e}, 使用B样条或线性插值回退")
            try:
                # 尝试使用B样条作为备选方案
                # 确保参数范围合适
                t = np.linspace(0, 1, len(path))
                t_new = np.linspace(0, 1, num_points)
                
                spl_x = make_interp_spline(t, path[:, 0], k=3)
                spl_y = make_interp_spline(t, path[:, 1], k=3)
                
                smooth_x = spl_x(t_new)
                smooth_y = spl_y(t_new)
                
                smoothed_path = np.column_stack((smooth_x, smooth_y))
                
                print("B样条插值成功")
                return smoothed_path
                
            except Exception as e2:
                print(f"B样条也失败: {e2}, 使用线性插值")
                # 线性插值回退
                smooth_distances = np.linspace(0, distances[-1], num_points)
                smooth_x = np.interp(smooth_distances, distances, path[:, 0])
                smooth_y = np.interp(smooth_distances, distances, path[:, 1])
                smoothed_path = np.column_stack((smooth_x, smooth_y))
                
                return smoothed_path


    def remove_duplicate_points(self, points):
            """移除距离过近的重复点"""
            unique_points = []
            for point in points:
                if not unique_points or np.linalg.norm(point - unique_points[-1]) > self.min_distance:
                    unique_points.append(point)
            return np.array(unique_points)
    @staticmethod
    def calculate_path_length(path: np.ndarray) -> float:
        """
        安全计算路径长度，避免NaN值
        """
        if path is None or len(path) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(1, len(path)):
            # 确保点坐标是有效的数值
            if (np.isfinite(path[i][0]) and np.isfinite(path[i][1]) and 
                np.isfinite(path[i-1][0]) and np.isfinite(path[i-1][1])):
                segment_length = np.linalg.norm(path[i] - path[i-1])
                if np.isfinite(segment_length):
                    total_length += segment_length
                else:
                    print(f"警告：第{i}段路径长度计算为NaN或无穷大")
            else:
                print(f"警告：第{i}个路径点包含NaN或无穷大坐标")
        
        return total_length
    
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
def visualize_final_smoothed_path(tsdf_map: np.ndarray, map_info: dict, 
                                 raw_path: np.ndarray, smoothed_path: np.ndarray,
                                 start_point: List[float], end_point: List[float], 
                                 save_path: str):
    """
    显示最终平滑后的路径对比
    """
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.3)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    
    colors = [(0, 'red'), (0.4, 'orange'), (0.6, 'yellow'), (1, 'green')]
    cmap = LinearSegmentedColormap.from_list('tsdf_cmap', colors)
    
    extent = [
        map_info['origin'][0], 
        map_info['origin'][0] + tsdf_map.shape[1] * map_info['resolution'],
        map_info['origin'][1],
        map_info['origin'][1] + tsdf_map.shape[0] * map_info['resolution']
    ]
    
    im1 = ax1.imshow(tsdf_map, cmap=cmap, extent=extent, origin='lower', alpha=0.7, vmin=-0.5, vmax=0.5)
    if raw_path is not None and len(raw_path) > 0:
        ax1.plot(raw_path[:, 0], raw_path[:, 1], 'r-', linewidth=2.5, label='Optimized Path', alpha=0.8)
        ax1.scatter(raw_path[:, 0], raw_path[:, 1], c='red', s=15, alpha=0.6)
    ax1.plot(start_point[0], start_point[1], 'go', markersize=12, label='Start', markeredgecolor='black')
    ax1.plot(end_point[0], end_point[1], 'rs', markersize=12, label='Goal', markeredgecolor='black')
    ax1.set_title('After Greedy Optimization', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (m)', fontsize=12)
    ax1.set_ylabel('Y (m)', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.2)
    ax1.axis('equal')
    
    # 绘制最终平滑路径
    ax2.imshow(tsdf_map, cmap=cmap, extent=extent, origin='lower', alpha=0.7, vmin=-0.5, vmax=0.5)
    if smoothed_path is not None and len(smoothed_path) > 0:
        ax2.plot(smoothed_path[:, 0], smoothed_path[:, 1], 'b-', linewidth=2.5, label='Smoothed Path', alpha=0.9)
        # 可选：显示较少的点以避免过于密集
        if len(smoothed_path) > 50:
            step = len(smoothed_path) // 20
            ax2.scatter(smoothed_path[::step, 0], smoothed_path[::step, 1], c='blue', s=20, alpha=0.7)
    ax2.plot(start_point[0], start_point[1], 'go', markersize=12, label='Start', markeredgecolor='black')
    ax2.plot(end_point[0], end_point[1], 'rs', markersize=12, label='Goal', markeredgecolor='black')
    ax2.set_title('After Cubic Spline Smoothing', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (m)', fontsize=12)
    ax2.set_ylabel('Y (m)', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.2)
    ax2.axis('equal')
    
    # 添加颜色条（调整位置以避免布局冲突）
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im1, cax=cbar_ax, label='TSDF Distance (m)')
    
    # 添加路径统计信息
    if raw_path is not None and smoothed_path is not None and len(raw_path) > 0 and len(smoothed_path) > 0:
        raw_length = TrajOpt.calculate_path_length(raw_path)
        smoothed_length = TrajOpt.calculate_path_length(smoothed_path)
        
        stats_text = (
            f'Optimized Path: {raw_length:.2f}m, {len(raw_path)} points\n'
            f'Smoothed Path: {smoothed_length:.2f}m, {len(smoothed_path)} points\n'
            f'Length change: {((smoothed_length - raw_length) / raw_length * 100):+.1f}%'
        )
        
        fig.text(0.5, 0.02, stats_text, ha='center', va='bottom', 
                fontsize=11, bbox=dict(boxstyle="round,pad=0.5", 
                facecolor="lightgray", alpha=0.8))
    
    plt.subplots_adjust(left=0.05, right=0.9, bottom=0.1, top=0.95, wspace=0.25)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"最终平滑路径可视化已保存至 {save_path}")

    
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def visualize_multiple_smoothed_paths(tsdf_map: np.ndarray,
                                      map_info: dict,
                                      paths,
                                      save_path: str,
                                      title: str = "All Smoothed Paths",
                                      draw_endpoints: bool = True,
                                      max_legend: int = 12,
                                      line_alpha: float = 0.9):
    """
    在同一张 TSDF 背景上可视化多条 smoothed paths。

    Args:
        tsdf_map: 2D ndarray, TSDF grid
        map_info: dict, 必含 {'origin': (ox, oy), 'resolution': res}
        paths: 
            - List[np.ndarray]，每条 shape (N,2) 或 (N,3)，或
            - List[dict]，形如 {"name":str, "points":[[x,y(,z)]...], "start":[x,y], "end":[x,y]}
        save_path: 输出图片路径
        title: 标题
        draw_endpoints: 是否绘制每条路径的首尾点
        max_legend: legend 中最多展示多少条路径名（避免太长）
        line_alpha: 每条路径线的透明度
    """

    # ---- 背景：TSDF ----
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111)

    colors = [(0, 'red'), (0.4, 'orange'), (0.6, 'yellow'), (1, 'green')]
    cmap = LinearSegmentedColormap.from_list('tsdf_cmap', colors)

    extent = [
        map_info['origin'][0],
        map_info['origin'][0] + tsdf_map.shape[1] * map_info['resolution'],
        map_info['origin'][1],
        map_info['origin'][1] + tsdf_map.shape[0] * map_info['resolution']
    ]
    im = ax.imshow(tsdf_map, cmap=cmap, extent=extent, origin='lower',
                   alpha=0.7, vmin=-0.5, vmax=0.5)

    # ---- 规范化输入：得到 [(name, P(N,2), start(2)|None, end(2)|None), ...] ----
    norm_list = []
    if isinstance(paths, list) and len(paths) > 0:
        if isinstance(paths[0], dict):
            # JSON 风格
            for item in paths:
                name = item.get("name", "path")
                arr = np.asarray(item.get("points", []), dtype=float)
                if arr.ndim != 2 or arr.shape[0] < 2:
                    continue
                P2 = arr[:, :2]
                s = item.get("start", None)
                e = item.get("end", None)
                s = np.array(s[:2], dtype=float) if isinstance(s, (list, tuple, np.ndarray)) else None
                e = np.array(e[:2], dtype=float) if isinstance(e, (list, tuple, np.ndarray)) else None
                norm_list.append((name, P2, s, e))
        else:
            # ndarray 风格
            for k, arr in enumerate(paths, 1):
                A = np.asarray(arr, dtype=float)
                if A.ndim != 2 or A.shape[0] < 2 or A.shape[1] < 2:
                    continue
                P2 = A[:, :2]
                norm_list.append((f"path_{k}", P2, None, None))

    if not norm_list:
        ax.set_title("No valid paths to display", fontsize=14)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cax, label='TSDF Distance (m)')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[Warn] No valid paths. Empty figure saved to {save_path}")
        return

    # ---- 多条路径叠加绘制 ----
    shown = 0
    for name, P, s, e in norm_list:
        lbl = name if shown < max_legend else None
        ax.plot(P[:, 0], P[:, 1], '-', linewidth=2.2, alpha=line_alpha, label=lbl)
        shown += 1 if lbl is not None else 0

        if draw_endpoints:
            ax.scatter(P[0, 0], P[0, 1], s=28, c='blue',    edgecolors='k', linewidths=0.5)
            ax.scatter(P[-1, 0], P[-1, 1], s=28, c='magenta', edgecolors='k', linewidths=0.5)
            if s is not None:
                ax.scatter(s[0], s[1], s=40, c='cyan',   marker='o', edgecolors='k', linewidths=0.6)
            if e is not None:
                ax.scatter(e[0], e[1], s=40, c='yellow', marker='s', edgecolors='k', linewidths=0.6)

    # ---- 轴、图例、colorbar、保存 ----
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.2)
    ax.axis('equal')

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles[:max_legend], labels[:max_legend], loc='upper right', title="Paths")

    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cax, label='TSDF Distance (m)')

    plt.subplots_adjust(left=0.05, right=0.9, bottom=0.08, top=0.95)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"多条平滑路径可视化已保存至 {save_path}")

