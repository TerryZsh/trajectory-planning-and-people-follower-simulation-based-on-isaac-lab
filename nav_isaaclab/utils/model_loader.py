import os
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
import utils.cli_args as cli_args


class PPOModelLoader:
    """Encapsulates PPO model loading and inference policy creation."""
    
    def __init__(self, task_name: str, args_cli):
        self.task_name = task_name
        self.args_cli = args_cli
        self.ppo_runner = None
        self.low_level_policy = None
        
    def load_model(self, env, device: str = None):
        """Load PPO model and create inference policy."""
        # Parse agent configuration
        agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(
            self.task_name, self.args_cli
        )
        
        # Set device
        if device is None:
            device = agent_cfg.device
            
        # Get checkpoint path
        log_root_path = os.path.join(
            os.path.dirname(__file__), "../assets/h1/", "rsl_rl", 
            agent_cfg.experiment_name
        )
        log_root_path = os.path.abspath(log_root_path)
        resume_path = get_checkpoint_path(
            log_root_path, self.args_cli.load_run, agent_cfg.load_checkpoint
        )
        
        # Create and load PPO runner
        self.ppo_runner = OnPolicyRunner(
            env, agent_cfg.to_dict(), log_dir=None, device=device
        )
        self.ppo_runner.load(resume_path)
        
        # Create inference policy
        self.low_level_policy = self.ppo_runner.get_inference_policy(
            device=env.unwrapped.device
        )
        
        return self.low_level_policy
        
    def get_policy(self):
        """Get the loaded inference policy."""
        if self.low_level_policy is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self.low_level_policy