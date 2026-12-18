"""Shared scene body-pose assembly for sensor observation terms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from unilab.base.entity import SceneTensorPoseView

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


class ScenePoseReader:
    """Assemble named body poses from the current scene tensor read phase."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        body_names: Sequence[str],
        *,
        required_body_names: Sequence[str] = (),
        required_entity: str | None = None,
        static_root: str | None = None,
    ) -> None:
        names = tuple(body_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise TypeError("scene pose body_names must be a non-empty sequence of names")
        if len(set(names)) != len(names):
            raise ValueError("scene pose body_names must be unique")
        required = tuple(required_body_names)
        if any(name not in names for name in required):
            raise KeyError("required pose bodies must appear in body_names")
        if static_root is not None and (static_root not in names or names[0] != static_root):
            raise ValueError("static_root must be the first body in the pose layout")
        dynamic_names = tuple(name for name in names if name != static_root)
        body_ids = env.backend.get_body_ids(dynamic_names)
        destination_by_id = {
            int(body_id): names.index(name)
            for name, body_id in zip(dynamic_names, body_ids.tolist(), strict=True)
        }
        sources: dict[str, tuple[tuple[str, ...], torch.Tensor]] = {}
        coverage: dict[str, list[str]] = {name: [] for name in names}
        for entity_name, entity in env.scene.entities.items():
            try:
                local_names = tuple(entity.body_names)
            except NotImplementedError:
                continue
            if not local_names:
                continue
            dynamic_local_names = tuple(name for name in local_names if name != static_root)
            if not dynamic_local_names:
                continue
            local_ids = env.backend.get_body_ids(dynamic_local_names)
            selected_names: list[str] = []
            destinations: list[int] = []
            for local_name, local_id in zip(dynamic_local_names, local_ids.tolist(), strict=True):
                destination = destination_by_id.get(int(local_id))
                if destination is None:
                    continue
                selected_names.append(local_name)
                destinations.append(destination)
                coverage[names[destination]].append(entity_name)
            if selected_names:
                sources[entity_name] = (
                    tuple(selected_names),
                    torch.tensor(destinations, dtype=torch.long, device=env.device),
                )
        unowned = tuple(name for name, owners in coverage.items() if not owners)
        if static_root is not None and static_root in unowned:
            unowned = tuple(name for name in unowned if name != static_root)
        if unowned:
            raise NotImplementedError(f"scene pose read has no entity source for bodies: {unowned}")
        duplicates = tuple(name for name, owners in coverage.items() if len(owners) > 1)
        if duplicates:
            raise ValueError(f"scene pose bodies have multiple entity owners: {duplicates}")
        if required_entity is not None:
            missing = tuple(name for name in required if required_entity not in coverage[name])
            if missing:
                raise KeyError(
                    f"required pose bodies {missing} are not owned by entity {required_entity!r}"
                )
        self.body_names = names
        self._sources = sources
        self.pos_w = torch.zeros(
            (env.num_envs, len(names), 3), dtype=torch.float32, device=env.device
        )
        self.quat_w = torch.zeros(
            (env.num_envs, len(names), 4), dtype=torch.float32, device=env.device
        )
        self.quat_w[..., 0] = 1.0

    def refresh(self, read_plan: Any) -> SceneTensorPoseView:
        """Refresh the persistent pose carrier from a ready scene read plan."""
        for entity_name, (local_names, destinations) in self._sources.items():
            source = read_plan.ray_pose_view(entity_name, local_names)
            self.pos_w[:, destinations, :] = source.pos_w
            self.quat_w[:, destinations, :] = source.quat_w
        return SceneTensorPoseView(self.body_names, self.pos_w, self.quat_w)


__all__ = ["ScenePoseReader"]
