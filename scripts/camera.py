from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

# from omni.isaac.sensor import Camera
# from omni.isaac.core.utils.prims import create_prim
import omni.replicator.core as rep
from isaacsim.sensors.camera import Camera
from omni.isaac.core.utils.prims import create_prim

# 1) 确保是 Camera prim
create_prim("/World/CameraRobot", "Camera")

cam = Camera(
    prim_path="/World/CameraRobot",
    position=(0, 0, 1.5),
    resolution=(256, 256),
    frequency=60,         # 让它整除渲染频率
    # create=False          # 已经手动建了 Camera prim
)
cam.initialize()

# 2) 取 render product 路径（关键）
rp = cam._render_product_path   # 某些版本是 cam.get_render_product_path()
print("RP:", rp)

# 3) 把 annotator 挂到 render product
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach([rp])
while True:
    # 4) 预热几帧，再拉数据
    for _ in range(3):
        simulation_app.update()
        rep.orchestrator.step()

    rgb = rgb_annot.get_data()      # -> numpy (H, W, 4) uint8
    print("rgb shape:", None if rgb is None else rgb.shape)
