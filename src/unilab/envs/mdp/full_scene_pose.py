"""Full-scene body poses assembled from entity-local packed reads.

Tensor perception observation terms (ray scans and camera images) consume one
public full-scene body axis, while the Manager packed read plan publishes body
poses per scene entity. :func:`resolve_pose_sources` maps the public body
identities onto entity-local reads once on the cold path, and
:func:`gather_pose` assembles the per-entity views into one term-owned carrier
on every read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import torch
from unisim.perception.descriptors import PoseTensorView

PoseSources: TypeAlias = dict[str, tuple[tuple[str, ...], torch.Tensor]]
"""Entity-local packed pose reads per entity: ``(local body names, destination columns)``."""


def resolve_pose_sources(
    backend: Any,
    entities: Mapping[str, Any],
    body_names: Sequence[str],
    device: torch.device,
) -> PoseSources:
    """Map public full-scene body identities to entity-local pose reads.

    ``backend.get_body_ids`` matches every body of ``body_names`` to the
    entity that declares the same body, so an entity's local body names need
    not share the public spelling. Returns, per entity, the local body names
    to read and the full-scene columns they fill. Entities without body names
    are skipped.
    """
    names = tuple(body_names)
    body_ids = backend.get_body_ids(names)
    index_by_id = {int(body_id): index for index, body_id in enumerate(body_ids.tolist())}
    sources: PoseSources = {}
    for entity_name, entity in entities.items():
        try:
            local_names = tuple(entity.body_names)
        except NotImplementedError:
            continue
        if not local_names:
            continue
        local_ids = backend.get_body_ids(local_names)
        selected_names: list[str] = []
        destinations: list[int] = []
        for local_name, local_id in zip(local_names, local_ids.tolist(), strict=True):
            index = index_by_id.get(int(local_id))
            if index is None:
                continue
            selected_names.append(local_name)
            destinations.append(index)
        if not selected_names:
            continue
        sources[entity_name] = (
            tuple(selected_names),
            torch.tensor(destinations, dtype=torch.long, device=device),
        )
    return sources


def gather_pose(
    read_plan: Any,
    pose_sources: PoseSources,
    body_names: Sequence[str],
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
) -> PoseTensorView:
    """Assemble the full-batch public pose of ``body_names`` from entity-local reads.

    Writes every covered body's world pose from the phase packet into the
    caller-owned ``pos_w`` / ``quat_w`` carriers and leaves the other columns
    at the identity pose. The carriers stay owned by the caller: the returned
    view aliases them until the next read.
    """
    pos_w.zero_()
    quat_w.zero_()
    quat_w[..., 0] = 1.0
    for entity_name, (local_names, destinations) in pose_sources.items():
        source = read_plan.ray_pose_view(entity_name, local_names)
        pos_w[:, destinations, :] = source.pos_w
        quat_w[:, destinations, :] = source.quat_w
    return PoseTensorView(body_names=tuple(body_names), pos_w=pos_w, quat_w=quat_w)


__all__ = ["PoseSources", "gather_pose", "resolve_pose_sources"]
