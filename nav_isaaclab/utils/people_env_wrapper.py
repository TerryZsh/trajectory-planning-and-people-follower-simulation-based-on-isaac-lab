from nav_isaaclab.utils.wrappers import EnvWrapper
from nav_isaaclab.assets.people.simple_people_api import SimplePeopleAPI
import yaml
import os
import torch

from isaacsim.core.utils.extensions import enable_extension
enable_extension("omni.anim.people") 
class PeopleEnvWrapper(EnvWrapper):
    """扩展EnvWrapper，集成People系统"""
    
    def __init__(self, env, low_level_policy, task_name, 
                 people_config_path=None, max_length=10000, 
                 high_level_obs_key="camera_obs"):
        
        super().__init__(env, low_level_policy, task_name, max_length, high_level_obs_key)
        
        # 初始化People系统
        self.people_api = None
        self.people_enabled = people_config_path is not None
        
        if self.people_enabled:
            self._setup_people_system(people_config_path)
    
    def _setup_people_system(self, config_path: str):
        """设置People系统"""
        try:
            if not os.path.exists(config_path):
                print(f"People config not found: {config_path}")
                return
            
            # 生成唯一的角色路径，避免冲突
            scene_id = getattr(self.env.unwrapped.cfg, 'scene_id', 'default')
            character_root = f"/World/Characters_{scene_id}_{id(self)}"  # 使用对象ID确保唯一性
            
            # 创建People API
            self.people_api = SimplePeopleAPI(character_root_path=character_root)
            
            # 同步初始化
            if self.people_api.system.initialize():
                if self.people_api.system.setup_animation_system_sync():
                    self.people_api.is_ready = True
                    
                    # 加载配置
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config = yaml.safe_load(f)
                    
                    people_data = config.get('people', [])
                    success_count = self.people_api.add_people_from_config(people_data)
                    
                    if success_count > 0:
                        print(f"PeopleEnvWrapper: Added {success_count} people")
                        # 不立即启动，等reset时启动
                    else:
                        print("No people added")
                        self.people_api = None
                else:
                    print("Failed to setup animation system")
                    self.people_api = None
            else:
                print("Failed to initialize people system")
                self.people_api = None
                
        except Exception as e:
            print(f"Error setting up people system: {e}")
            self.people_api = None
    
    def reset(self) -> tuple[torch.Tensor, dict]:
        """重置环境和People"""
        obs, infos = super().reset()
        
        # 启动People移动
        if self.people_api and self.people_api.is_ready:
            try:
                self.people_api.start_all_walking()
                print("People movement started")
                
                # 添加People信息到infos
                infos['people_status'] = self._get_people_status()
                
            except Exception as e:
                print(f"Error starting people movement: {e}")
        
        return obs, infos
    
    def step(self, action) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """环境步进，People通过Isaac Sim自动更新"""
        obs, reward, done, infos = super().step(action)
        
        # 添加People状态信息（可选，避免每步都查询以提高性能）
        if self.people_api and self.env_step % 50 == 0:  # 每50步更新一次People信息
            try:
                infos['people_status'] = self._get_people_status()
            except Exception as e:
                print(f"Error getting people status: {e}")
        
        return obs, reward, done, infos
    
    def _get_people_status(self) -> dict:
        """获取People状态信息"""
        if not self.people_api or not self.people_api.is_ready:
            return {}
        
        try:
            people_info = self.people_api.get_all_people()
            status = {}
            
            for name, char_info in people_info.items():
                status[name] = {
                    'position': char_info.spawn_position,
                    'is_moving': char_info.is_moving,
                    'waypoint_index': char_info.current_waypoint_index,
                    'total_waypoints': len(char_info.waypoints)
                }
            
            return status
            
        except Exception as e:
            print(f"Error getting people status: {e}")
            return {}
    
    def close(self) -> None:
        """关闭环境和清理People"""
        if self.people_api:
            try:
                # 停止所有People移动
                for char_name in self.people_api.system.characters.keys():
                    self.people_api.system.stop_character_movement(char_name)
                print("People system cleaned up")
            except Exception as e:
                print(f"Error cleaning up people system: {e}")
        
        super().close()