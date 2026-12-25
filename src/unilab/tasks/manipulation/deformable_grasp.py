"""State-based rewards for lifting a deformable object between opposing fingers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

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
    """Use the two fingers and the measured cloth edge or solid centroid.

    The deformable readings come from the backend-neutral derived sensor
    namespace served by every UniSim coupled adapter: ``deformable:<mesh>``
    publishes the 12-value summary (centroid, mean velocity, min, max) and
    ``vertex:<mesh>:<i>`` one node position. ``mesh_name`` selects the mesh and
    ``edge_vertex`` the node used as the grasp target when ``edge`` is set.
    """

    supports_reset_selection = True
    report_success: ClassVar[bool] = False

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._sensor_names = self._resolve_names(
            bool(cfg.params.get("edge", False)),
            cfg.params.get("mesh_name", "object"),
            int(cfg.params.get("edge_vertex", 2)),
            cfg.params.get("first_sensor", "first"),
            cfg.params.get("second_sensor", "second"),
        )
        self.tensor_sensor_names = self._sensor_names
        self.entity_name = "robot"

    def reset(self, env_ids=None) -> None:
        """No per-episode history is retained."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        radius: float,
        height: float,
        edge: bool = False,
        mesh_name: str = "object",
        edge_vertex: int = 2,
        first_sensor: str = "first",
        second_sensor: str = "second",
    ) -> torch.Tensor:
        """Evaluate one task step from the shared scene read plan."""
        plan = env.scene.read_plan
        if plan is None:
            raise RuntimeError("Grasp rewards require the scene tensor read plan")
        names = self._resolve_names(edge, mesh_name, edge_vertex, first_sensor, second_sensor)
        if names != self._sensor_names:
            raise ValueError(
                "GraspReward call parameters must match the configured reward params; "
                f"configured {self._sensor_names}, called {names}"
            )
        views = plan.sensor_tensor_views(env.scene["robot"], names).values
        state = views[f"deformable:{mesh_name}"]
        reward, success = grasp_score(
            state,
            views[f"vertex:{mesh_name}:{edge_vertex}"] if edge else state[:, :3],
            views[first_sensor],
            views[second_sensor],
            radius,
            height,
        )
        return success.float() if self.report_success else reward

    @staticmethod
    def _resolve_names(
        edge: bool,
        mesh_name: str,
        edge_vertex: int,
        first_sensor: str = "first",
        second_sensor: str = "second",
    ) -> tuple[str, ...]:
        for label, sensor in (("first_sensor", first_sensor), ("second_sensor", second_sensor)):
            if not isinstance(sensor, str) or not sensor or ":" in sensor:
                raise ValueError(f"GraspReward {label} must be a non-empty sensor name")
        if not isinstance(mesh_name, str) or not mesh_name or ":" in mesh_name:
            raise ValueError("GraspReward mesh_name must be a non-empty mesh name without ':'")
        names = (f"deformable:{mesh_name}", first_sensor, second_sensor)
        return (*names, f"vertex:{mesh_name}:{int(edge_vertex)}") if edge else names


class GraspSuccess(GraspReward):
    """Report a stable grasp at the requested clearance at episode end."""

    report_success = True
