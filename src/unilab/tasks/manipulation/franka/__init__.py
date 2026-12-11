"""Hydra-owned Manager-Based Franka manipulation production registrations."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

registry.register_env_config("FrankaPickCubeVision", ManagerBasedRlEnvCfg)
registry.register_env("FrankaPickCubeVision", make_manager_based_rl_env, sim_backend="mjwarp")

__all__: list[str] = []
