"""WujiHand manipulation registrations."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

registry.register_env_config("WujiGraspBall", ManagerBasedRlEnvCfg)
# The vendor hand MJCF rides a compiler-built rail and the ball is a
# DeformableMesh, so every coupled FEM backend runs the same base.yaml.
for _backend in ("mjwarp", "enjade", "newton", "libuipc", "isaacsim"):
    registry.register_env("WujiGraspBall", make_manager_based_rl_env, sim_backend=_backend)
