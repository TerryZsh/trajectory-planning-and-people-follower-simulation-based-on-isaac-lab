import gymnasium as gym
from .h1_empty_withd455_cfg import H1BaseCfg, H1VisionRoughPPORunnerCfg
from .h1_matterport_withd455_cfg import H1MatterportVisionCfg, H1VisionRoughPPORunnerCfg

gym.register(
    id="h1_empty_with_D455",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": H1BaseCfg,
        "rsl_rl_cfg_entry_point": H1VisionRoughPPORunnerCfg,
    },
)

gym.register(
    id="h1_matterport_vision",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": H1MatterportVisionCfg,
        "rsl_rl_cfg_entry_point": H1VisionRoughPPORunnerCfg,
    },
)