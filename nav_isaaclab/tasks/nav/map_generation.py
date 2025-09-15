import omni
from pxr import UsdGeom, Usd
from isaacsim.asset.gen.omap.bindings import _omap
from scipy import ndimage
from scipy.ndimage import gaussian_filter
import numpy as np
import matplotlib.pyplot as plt

class Maps:
    def __init__(self, cell_size: float = 0.05, prim_path: str = "", init_x: float=0.0, init_y: float=0.0, init_z: float=0.5, min_z: float = 0.0):
        """
            self.clle_size--栅格分辨率
            self.prim_path--USD Prim路径
            self.init_x--仿真下USD建图位置
            self.init_y--仿真下USD建图位置
            self.init_z--仿真下USD建图位置
            self.min_bound--建图边界
            self.max_bound--建图边界
            self.z_min--z方向上可通行最低高度
            self.z_max--z方向上可通行最高高度
        """
        self.clle_size = cell_size
        self.prim_path = prim_path
        self.z_min = 0.0
        self.z_max = 0.0 # robot height
        self.min_bound = None
        self.max_bound = None

        self.init_x = init_x
        self.init_y = init_y
        self.init_z = init_z

        self.occupied_points = None
        self.buffer = None
        self.dims = None
        self.generate_occupancy_map(min_z)
        
        self.grid = None

        self.tsdf = None
        self.tsdf_info = None
        self.downsampled_tsdf = None
        self.downsampled_info = None

    def generate_occupancy_map(self,min_z):
        physx = omni.physx.acquire_physx_interface()
        stage = omni.usd.get_context().get_stage()
        stage_id = omni.usd.get_context().get_stage_id()
        
        # Create map generator
        generator = _omap.Generator(physx, stage_id)
        
        # Configure map settings
        generator.update_settings(self.clle_size, 4, 5, 6)
        occ_prim = stage.GetPrimAtPath(self.prim_path)

        if not occ_prim.IsValid():
            raise ValueError(f"occ prim not found at {self.prim_path}")
        
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        Usd_bbox = bbox_cache.ComputeWorldBound(occ_prim)
        Usd_range = Usd_bbox.ComputeAlignedRange()
        self.min_bound = Usd_range.GetMin()
        self.max_bound = Usd_range.GetMax()
        generator.set_transform(
            (self.init_x, self.init_y, self.init_z),
            (self.min_bound[0], self.min_bound[1], min_z),  # min_bound
            (self.max_bound[0], self.max_bound[1], min_z + 1.5)   # max_bound
        )
    
        # Generate 2D map
        generator.generate2d()
        
        # Get results
        self.occupied_points = generator.get_occupied_positions()
        self.free_points = generator.get_free_positions()
        self.buffer = generator.get_buffer()
        self.dims = generator.get_dimensions()

    def generate_occupancy_map_from_buffer(self, save_path="occupancy_grid.png"):
        if not hasattr(self, 'buffer') or not self.buffer:
            raise ValueError("请先调用generate_occupancy_map()初始化数据")

        # 转换为numpy数组并重塑为2D网格
        grid = np.array(self.buffer).reshape(self.dims[1], self.dims[0])
        
        plt.figure(figsize=(10, 8))
        ax = plt.gca()
        
        extent = [
            self.min_bound[0], self.max_bound[0],
            self.min_bound[1], self.max_bound[1]
        ]
        
        # 显示原始缓冲区值
        im = ax.imshow(
            grid,
            cmap='viridis',
            extent=extent,
            origin='lower',
            aspect='equal'
        )
        
        plt.colorbar(im, ax=ax, label='Occupancy Value')
        ax.scatter(0, 0, c='red', s=100, marker='o', label='Origin')
        
        ax.set_xlim(self.min_bound[0], self.max_bound[0])
        ax.set_ylim(self.min_bound[1], self.max_bound[1])
        ax.set_aspect('equal')
        ax.set_xlabel("X (meters)")
        ax.set_ylabel("Y (meters)")
        ax.set_title("Raw Occupancy Buffer Values")
        ax.grid(True, linestyle=':')
        ax.legend()

        plt.savefig(save_path, bbox_inches='tight', dpi=200)
        plt.close()
        
        print(f"原始缓冲区地图已保存至 {save_path}")
        return grid
    
    def generate_grid_from_points(self, cell_size=None, z_range=(0.2, 1.5)):
        """
        直接通过occupied_points生成路径规划用的二值栅格地图
        参数:
            cell_size: 栅格大小（默认使用初始化时的值）
            z_range: 考虑的高度范围（过滤地面和天花板）
        返回:
            grid: 二值numpy数组（1=占据，0=空闲）
            (min_x, min_y): 地图左下角原点坐标
        """
        if not self.occupied_points:
            raise ValueError("occupied_points为空，请先调用generate_occupancy_map()")

        # 使用类初始化时的分辨率（若未指定）
        resolution = cell_size if cell_size else self.clle_size

        # 提取XY坐标并过滤Z轴
        points = np.array([p[:2] for p in self.occupied_points 
                        if z_range[0] <= p[2] <= z_range[1]])
        
        if len(points) == 0:
            raise ValueError("没有落在指定高度范围内的点")

        # 计算地图边界
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)

        # 计算栅格尺寸
        width = int(np.ceil((max_x - min_x) / resolution)) + 1
        height = int(np.ceil((max_y - min_y) / resolution)) + 1

        # 初始化空栅格
        self.grid = np.zeros((height, width), dtype=np.uint8)

        # 将点云投射到栅格
        for x, y in points:
            i = int((y - min_y) / resolution)
            j = int((x - min_x) / resolution)
            if 0 <= i < height and 0 <= j < width:
                self.grid[i, j] = 1  # 占据

        return self.grid, (min_x, min_y), resolution
    
    def plot_occupancy_map_from_points(self):
        """根据 occupied_points 的世界坐标绘制地图"""
        if not self.occupied_points:
            raise ValueError("No occupied points provided.")
        
        # 提取所有点的 x, y 坐标
        x_coords = [p[0] for p in self.occupied_points]
        y_coords = [p[1] for p in self.occupied_points]
        
        # 动态计算边界（包含所有障碍物）
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # 扩展边界（避免边缘障碍物被截断）
        margin = 0.5  # 0.5米边界
        x_min -= margin
        x_max += margin
        y_min -= margin
        y_max += margin
        
        # 生成网格和绘图
        plt.figure(figsize=(10, 8))
        plt.scatter(x_coords, y_coords, c='black', s=1, label='Occupied')
        plt.scatter(0, 0, c='red', s=100, marker='o', label='Observer (0,0)')
        
        # 设置坐标轴范围和标签
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.xlabel("X (meters)")
        plt.ylabel("Y (meters)")
        plt.title("Occupancy Map from Points (World Coordinates)")
        plt.grid(True)
        plt.legend()
        plt.savefig("occupancy_from_points.png")
        plt.close()
    
    def occ2tsdf(self, sigma_smooth=0.5, truncation_distance=0.5):
        """
        将占据栅格转换为符号距离场(TSDF)
        参数:
            sigma_smooth: 高斯平滑系数
            truncation_distance: 截断距离(单位:米)
            visualize: 是否生成验证图
        返回:
            tsdf: 带符号距离场(numpy数组)
            tsdf_info: 包含元数据的字典
        """
        if not hasattr(self, 'grid') or self.grid is None:
            self.generate_grid_from_points()


        # 预处理：确保二值化
        binary_grid = np.where(self.grid > 0.5, 1, 0).astype(np.uint8)

        # 计算距离场
        free_map = 1 - binary_grid  # 空闲区域为1，占据为0
        self.tsdf = ndimage.distance_transform_edt(free_map) * self.clle_size  # 转换为物理距离(米)

        # 对占据区域取负值
        self.tsdf[binary_grid == 1] *= -1

        # 应用高斯平滑
        self.tsdf = ndimage.gaussian_filter(self.tsdf, sigma=sigma_smooth)

        self.tsdf = np.clip(self.tsdf, -truncation_distance, truncation_distance)

        # 保存元数据
        self.tsdf_info = {
            'resolution': self.clle_size,
            'origin': (self.min_bound[0], self.min_bound[1]),
            'truncation': truncation_distance,
            'smooth_sigma': sigma_smooth
        }

        return self.tsdf, self.tsdf_info
    
    def generate_navigation_map(self, safety_radius=0.25, downsample_resolution=0.2):
        """
        基于 tsdf 生成可导航区域并进行下采样（保持距离信息）
        参数:
            safety_radius: 安全半径（米）
            downsample_resolution: 下采样分辨率（米）
        返回:
            downsampled_tsdf: 下采样后的tsdf（保持距离值）
        """
        if self.tsdf is None:
            self.occ2tsdf()


        # 计算下采样因子
        downsample_factor = max(1, int(round(downsample_resolution / self.clle_size)))
        
        if downsample_factor <= 1:
            print("下采样分辨率不小于原始分辨率，返回原始tsdf")
            self.downsampled_tsdf = self.tsdf.copy()
            return self.downsampled_tsdf
        
        def smart_downsample(tsdf, factor):
            h, w = tsdf.shape
            h_new = h // factor
            w_new = w // factor
            result = np.zeros((h_new, w_new))
            
            for i in range(h_new):
                for j in range(w_new):
                    patch = tsdf[i*factor:(i+1)*factor, j*factor:(j+1)*factor]
                    
                    # 如果区域包含障碍物（有负值）
                    if np.any(patch < 0):
                        # 对于障碍物区域，取最小值（最危险的情况）
                        result[i, j] = np.min(patch)
                    else:
                        # 对于自由区域，取最小值（最保守的可通行性）
                        result[i, j] = np.min(patch)
            return result

        downsampled_tsdf = smart_downsample(self.tsdf, downsample_factor)
        
        # 缓存结果和元数据

        original_origin_x, original_origin_y = self.min_bound[0], self.min_bound[1]
        downsampled_origin_x = original_origin_x
        downsampled_origin_y = original_origin_y

        self.downsampled_tsdf = downsampled_tsdf
        self.downsampled_info = {
            'resolution': downsample_resolution,
            'origin': (downsampled_origin_x, downsampled_origin_y),
            'truncation': self.tsdf_info.get('truncation', 0.5),
            'smooth_sigma': self.tsdf_info.get('smooth_sigma', 0.5),
            'safety_radius': safety_radius,
            'downsample_factor': downsample_factor,
            'original_shape': self.tsdf.shape,
            'downsampled_shape': downsampled_tsdf.shape,
            'method': 'smart_downsample'
        }
        
        return downsampled_tsdf
    
    def visualize_grid_comparison(self, save_path):
        """
        四图对比可视化（优化版）：
        ax1: 原始点云地图 (self.occupied_points)
        ax2: 二值栅格地图 (self.grid)
        ax3: SDF地图 (self.tsdf) - 障碍物中心最深色，向外渐变
        ax4: 栅格边界叠加SDF
        """
        if not hasattr(self, 'occupied_points') or not self.occupied_points:
            raise ValueError("occupied_points数据未初始化")
        if not hasattr(self, 'grid') or self.grid is None:
            self.generate_grid_from_points()
        if not hasattr(self, 'tsdf') or self.tsdf is None:
            self.occ2tsdf()
        if self.downsampled_tsdf is None:
            self.generate_navigation_map()
        # 创建画布
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle("Occupancy Map Comparison", fontsize=16, y=0.95)

        # 公共参数
        extent = [
            self.min_bound[0], self.max_bound[0], 
            self.min_bound[1], self.max_bound[1]
        ]
        origin_marker = {'s': 120, 'c': 'red', 'marker': '*'}
        cmap_sdf = plt.cm.viridis  # 蓝绿色渐变

        # --- ax1: 原始点云地图 ---
        points = np.array([p[:2] for p in self.occupied_points])
        ax1.scatter(points[:, 0], points[:, 1], s=1, c='black', alpha=0.7)
        ax1.scatter(0, 0, **origin_marker)
        ax1.set_title("1. Raw Point Cloud", pad=10)
        ax1.grid(True, linestyle=':')

        # --- ax2: 二值栅格地图 ---
        obstacles = np.argwhere(self.grid == 1)
        ax2.scatter(
            self.min_bound[0] + obstacles[:, 1] * self.clle_size,
            self.min_bound[1] + obstacles[:, 0] * self.clle_size,
            s=2, c='black', marker='s'
        )
        ax2.scatter(0, 0, **origin_marker)
        ax2.set_title(f"2. Binary Occupancy Grid\nResolution: {self.clle_size}m", pad=10)

        # --- ax3: TSDF地图（针对安全半径优化）---
        safety_radius = 0.25
        vmin = -safety_radius * 0.5  # 障碍物内部稍微显示
        vmax = safety_radius * 2.0   # 显示安全半径外的区域
        
        # 使用分段的颜色映射：障碍物→危险区→安全区
        from matplotlib.colors import LinearSegmentedColormap
        colors = ['darkblue', 'blue', 'cyan', 'green', 'lightgreen']
        cmap_sdf = LinearSegmentedColormap.from_list('safety_cmap', colors)
        
        norm_sdf = plt.Normalize(vmin=vmin, vmax=vmax)
        sdf_img = ax3.imshow(
            self.tsdf,
            cmap=cmap_sdf,
            norm=norm_sdf,
            extent=extent,
            origin='lower'
        )
        
        # 添加安全半径等高线
        ax3.contour(
            self.tsdf, 
            levels=[-safety_radius*0.1, safety_radius], 
            colors=['red', 'orange'],
            linewidths=2,
            extent=extent,
            origin='lower'
        )
        
        ax3.scatter(0, 0, **origin_marker)
        ax3.set_title("3. Signed Distance Field (Safety Radius Highlighted)", pad=10)
        plt.colorbar(sdf_img, ax=ax3, label='Distance (m)')

        # --- ax4: 融合地图 ---
        ds_resolution = self.downsampled_info['resolution']
        ds_extent = [
            self.min_bound[0], 
            self.min_bound[0] + self.downsampled_tsdf.shape[1] * ds_resolution,
            self.min_bound[1],
            self.min_bound[1] + self.downsampled_tsdf.shape[0] * ds_resolution
        ]
        
        ax4.imshow(
            self.downsampled_tsdf,
            cmap='RdYlGn',  # 红-黄-绿色彩，更直观
            extent=ds_extent,
            origin='lower',
            alpha=0.8
        )
        ax4.set_title(f"4. Navigable Area\nResolution: {ds_resolution:.2f}m", pad=10)

        for ax in [ax1, ax2, ax3, ax4]:
            ax.set_xlim(self.min_bound[0], self.max_bound[0])
            ax.set_ylim(self.min_bound[1], self.max_bound[1])
            ax.set_aspect('equal')
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.grid(True, linestyle=':', alpha=0.5)

        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"四图对比已保存至 {save_path}")


    def debug_tsdf_value(self, x, y, map_type='both'):
        """
        调试打印指定坐标的tsdf值
        参数:
            x, y: 世界坐标
            map_type: 'original', 'downsampled', 或 'both'
        """
        if map_type in ['original', 'both'] and self.tsdf is not None:
            i = int((y - self.min_bound[1]) / self.clle_size)
            j = int((x - self.min_bound[0]) / self.clle_size)
            if 0 <= i < self.tsdf.shape[0] and 0 <= j < self.tsdf.shape[1]:
                orig_value = self.tsdf[i, j]
                print(f"原始tsdf [({i},{j})]: {orig_value:.4f}m")
            else:
                print("原始tsdf: 坐标超出范围")
        
        if map_type in ['downsampled', 'both'] and self.downsampled_tsdf is not None:
            ds_resolution = self.downsampled_info['resolution']
            i = int((y - self.min_bound[1]) / ds_resolution)
            j = int((x - self.min_bound[0]) / ds_resolution)
            if 0 <= i < self.downsampled_tsdf.shape[0] and 0 <= j < self.downsampled_tsdf.shape[1]:
                ds_value = self.downsampled_tsdf[i, j]
                print(f"下采样tsdf [({i},{j})]: {ds_value:.4f}m")
            else:
                print("下采样tsdf: 坐标超出范围")

    
