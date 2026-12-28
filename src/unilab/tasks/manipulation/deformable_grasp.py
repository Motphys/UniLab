"""State-based rewards for lifting a deformable object between opposing fingers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from unilab.base.reset_selection import ResetSelection, fill_rows_
from unilab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


@dataclass(kw_only=True)
class GraspActionCfg(JointPositionActionCfg):
    """Smooth policy commands before they reach the stiff joint servos."""

    smoothing: float = 0.1
    max_increment: float = 0.04
    """Maximum fraction of the configured joint excursion per policy step."""

    def build(self, env: ManagerBasedRlEnv) -> GraspAction:
        """Build a bounded joint-position controller."""
        return GraspAction(self, env)


class GraspAction(JointPositionAction):
    """Bound and filter independent policy commands once per control interval."""

    supports_reset_selection = True

    def __init__(self, cfg: GraspActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        if not 0 < cfg.smoothing <= 1:
            raise ValueError("smoothing must lie in (0, 1]")
        if not 0 < cfg.max_increment <= 1:
            raise ValueError("max_increment must lie in (0, 1]")
        self._alpha = cfg.smoothing
        self._increment = cfg.max_increment
        self._filtered = torch.zeros_like(self._raw_actions)
        self._command = torch.zeros_like(self._raw_actions)

    def _apply_affine(self, source: torch.Tensor, destination: torch.Tensor) -> None:
        self._filtered.lerp_(source.tanh(), self._alpha)
        self._command.add_(self._filtered, alpha=self._increment).clamp_(-1, 1)
        super()._apply_affine(self._command, destination)

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        """Clear only the filters of episodes that restarted."""
        super().reset(env_ids)
        fill_rows_(self._filtered, env_ids, 0.0)
        fill_rows_(self._command, env_ids, 0.0)


def grasp_score(
    state: torch.Tensor,
    target: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    radius: float,
    height: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reward opposing fingertips near the object, then stable clearance of the floor."""
    a, b = first - target, second - target
    da, db = torch.linalg.vector_norm(a, dim=1), torch.linalg.vector_norm(b, dim=1)
    error = (da - radius).abs() + (db - radius).abs()
    reach = torch.exp(-error / 0.05)
    opposition = (-torch.nn.functional.cosine_similarity(a, b, dim=1)).clamp_min(0)
    grasp = reach * opposition
    # A corner can flap without lifting the cloth. Require the lowest vertex
    # to leave the floor and reward low object speed while the grasp is held.
    clearance = state[:, 8]
    lift = (clearance / height).clamp(0, 1)
    still = torch.exp(-state[:, 3:6].square().sum(dim=1) / 0.04)
    success = (clearance >= height) & (grasp > 0.25) & (still > 0.5)
    # A corner grasp earns partial credit before the last fold clears the plane.
    partial = ((target[:, 2] - radius) / height).clamp(0, 1)
    reward = reach + grasp * (1 + partial + lift * (4 + 2 * still)) + 2 * success.float()
    return reward, success


class GraspReward(ManagerTermBase):
    """Score the object summary, two fingertip positions and optional target point.

    These are ordinary named sensors declared by the task. The optional fourth
    reading replaces the object centroid as the grasp target.
    """

    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.entity_name = cfg.params["entity_name"]
        names = cfg.params["sensor_names"]
        if not isinstance(names, (tuple, list)) or len(names) not in (3, 4):
            raise ValueError("GraspReward requires an object, two fingertips and optional target")
        self.tensor_sensor_names = tuple(names)
        self._success: torch.Tensor | None = None
        self._step = -1

    def reset(self, env_ids=None) -> None:
        """Invalidate the shared result after any scene mutation."""
        self._success = None

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        radius: float,
        height: float,
        entity_name: str,
        sensor_names: list[str] | tuple[str, ...],
    ) -> torch.Tensor:
        """Compute both values from one packet in the current read phase."""
        plan = env.scene.read_plan
        if plan is None:
            raise RuntimeError("Grasp rewards require the scene tensor read plan")
        names = self.tensor_sensor_names
        if entity_name != self.entity_name or tuple(sensor_names) != names:
            raise ValueError("GraspReward selectors cannot change after binding the read plan")
        views = plan.sensor_tensor_views(entity_name, names).values
        state = views[names[0]]
        reward, success = grasp_score(
            state,
            views[names[3]] if len(names) == 4 else state[:, :3],
            views[names[1]],
            views[names[2]],
            radius,
            height,
        )
        self._success = success.float()
        self._step = env.common_step_counter
        return reward

    def success(self, env: ManagerBasedRlEnv, cfg: ManagerTermBaseCfg) -> torch.Tensor:
        """Read the current result even when a zero weight skipped the reward."""
        if self._success is None or self._step != env.common_step_counter:
            self(env, **cfg.params)
        assert self._success is not None
        return self._success


def grasp_success(env: ManagerBasedRlEnv, reward_name: str) -> torch.Tensor:
    """Report the stable hold computed by the named grasp reward."""
    cfg = env.reward_manager.get_term_cfg(reward_name)
    if not isinstance(cfg.func, GraspReward):
        raise TypeError(f"Expected a GraspReward under {reward_name!r}")
    return cfg.func.success(env, cfg)
