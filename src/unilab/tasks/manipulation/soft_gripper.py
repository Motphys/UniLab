"""Portable articulated gripper interacting with a finite-element object."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


def _mesh_state(env: ManagerBasedRlEnv, mesh_name: str) -> Mapping[str, torch.Tensor]:
    read = getattr(env.backend, "get_deformable_views", None)
    if read is None:
        raise RuntimeError("SoftGripperLift requires a UniSim backend with FEM node views")
    state: Mapping[str, torch.Tensor] = read(mesh_name, device=env.device)
    return state


def node_state(env: ManagerBasedRlEnv, mesh_name: str) -> torch.Tensor:
    """Expose device-resident nodal positions and velocities to the policy."""
    state = _mesh_state(env, mesh_name)
    return torch.cat((state["positions"].flatten(1), state["velocities"].flatten(1)), dim=1)


def lift_reward(env: ManagerBasedRlEnv, mesh_name: str, target_height: float) -> torch.Tensor:
    """Reward clearing the ground with the entire object, not one lifted node."""
    state = _mesh_state(env, mesh_name)
    clearance = state["positions"][..., 2].amin(dim=1)
    return (clearance / target_height).clamp(0.0, 1.0)


registry.register_env_config("SoftGripperLift", ManagerBasedRlEnvCfg)
registry.register_env("SoftGripperLift", make_manager_based_rl_env, sim_backend="mjwarp")
registry.register_env("SoftGripperLift", make_manager_based_rl_env, sim_backend="newton")
registry.register_env("SoftGripperLift", make_manager_based_rl_env, sim_backend="isaacsim")
registry.register_env("SoftGripperLift", make_manager_based_rl_env, sim_backend="libuipc")
