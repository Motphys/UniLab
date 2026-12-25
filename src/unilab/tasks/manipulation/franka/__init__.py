"""Hydra-owned Manager-Based Franka manipulation production registrations.

``FrankaPickCubeVision`` is the pixels-only task; its privileged-critic variant
selects it too because it changes only the owner YAML. ``FrankaPickCubeState``
is the state-based baseline of the same scene and task terms.
"""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

registry.register_env_config("FrankaPickCubeVision", ManagerBasedRlEnvCfg)
registry.register_env("FrankaPickCubeVision", make_manager_based_rl_env, sim_backend="mjwarp")
registry.register_env_config("FrankaPickCubeState", ManagerBasedRlEnvCfg)
registry.register_env("FrankaPickCubeState", make_manager_based_rl_env, sim_backend="mjwarp")
# The cloth task follows the same MJCF scene pattern as the pick-cube tasks, so
# every coupled FEM backend runs it through the same base.yaml.
registry.register_env_config("FrankaGraspCloth", ManagerBasedRlEnvCfg)
for _backend in ("mjwarp", "enjade", "newton", "libuipc", "isaacsim"):
    registry.register_env(
        "FrankaGraspCloth", make_manager_based_rl_env, sim_backend=_backend
    )

__all__: list[str] = []
