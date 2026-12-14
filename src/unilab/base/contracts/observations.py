"""Observation-group helpers for the env contract.

Generic helpers over the ``obs_groups_spec`` / observation-dict contract
defined in ``unilab.base.contracts.env``. Observation values are Torch tensors at
the env boundary (see ``env_contract``); the helpers stay value-agnostic so
host-side diagnostics with NumPy carriers can reuse them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

import torch

T = TypeVar("T")


def split_obs_dict(obs: dict[str, T]) -> tuple[T, T]:
    """Split observation dict into (actor_obs, critic_obs).

    When no separate critic group exists, critic_obs == actor_obs.
    """
    actor = obs["obs"]
    return actor, obs.get("critic", actor)


def get_obs_dims(obs_groups_spec: dict[str, int]) -> tuple[int, int]:
    """Extract (actor_obs_dim, critic_obs_dim) from obs_groups_spec.

    When no separate critic group exists, critic_obs_dim == actor_obs_dim.
    """
    obs_dim = obs_groups_spec.get("obs", 0)
    return obs_dim, obs_groups_spec.get("critic", obs_dim)


@dataclass(frozen=True)
class ImageTermLayout:
    """Where one image observation term sits inside its flattened group.

    Observation groups stay flat ``(num_envs, dim)`` vectors. An image term
    occupies the columns ``[offset, offset + size)`` of its group and holds
    ``history_length`` consecutive frames, oldest first. One frame is a
    row-major ``(height, width, channels)`` image with channels in term order
    (RGB, then depth when the term appends it). ``shape`` is the channel-first
    ``(channels, height, width)`` of one frame.
    """

    name: str
    """Term name inside its observation group."""
    offset: int
    """First column of the term in the flattened group vector."""
    shape: tuple[int, int, int]
    """``(channels, height, width)`` of one frame."""
    history_length: int = 1
    """Number of stacked frames; greater than one is a frame stack."""

    @property
    def size(self) -> int:
        """Number of group columns the term occupies."""
        channels, height, width = self.shape
        return self.history_length * channels * height * width


def image_from_flat(values: torch.Tensor, layout: ImageTermLayout) -> torch.Tensor:
    """Return one image term of a flattened group as ``(batch, channels, height, width)``.

    ``values`` is the ``(num_envs, dim)`` group tensor. The result is
    channel-first and stacks a frame history along the channel axis oldest
    frame first, so channel ``frame * channels + channel`` is ``channel`` of
    frame ``frame``. A single-frame image is a view of ``values``; a frame
    stack is a fresh tensor.
    """
    channels, height, width = layout.shape
    frames = values[:, layout.offset : layout.offset + layout.size]
    if layout.history_length == 1:
        return frames.reshape(-1, height, width, channels).permute(0, 3, 1, 2)
    stacked = frames.reshape(-1, layout.history_length, height, width, channels)
    return stacked.permute(0, 1, 4, 2, 3).reshape(
        -1, layout.history_length * channels, height, width
    )
