import gymnasium as gym
from .droid_environment import EnvCfg as DroidEnvCfg
from isaaclab.envs import ManagerBasedRLEnv
from .customize_env import EnvCfg as CustomizeEnvCfg

gym.register(
    id="DROID",
    entry_point=ManagerBasedRLEnv,
    kwargs={
        "env_cfg_entry_point": DroidEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="CUSTOMIZE",
    entry_point=ManagerBasedRLEnv,
    kwargs={
        "env_cfg_entry_point": CustomizeEnvCfg,
    },
    disable_env_checker=True,
)