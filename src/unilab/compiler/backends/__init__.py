"""Compilation backends for the UniLab MDP compiler.

Four interchangeable backends consume the same optimized ``TaskIR``:
- Route A (``inductor_backend``): Whole-stage ``torch.compile(fullgraph=True)``.
- Route B1 (``triton_emitter``): Deterministic disk-cached ``@triton.jit`` megakernels.
- Route B2 (``warp_emitter``): Deterministic disk-cached ``@wp.kernel`` megakernels.
- Route C (``agent_cuda_backend``): Agent-synthesized custom CUDA kernels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from unilab.base.contracts.rollout import RolloutTensorBuffers


class CompiledStageBackend(Protocol):
    """Uniform runtime execution interface implemented by all compiler backends."""

    @property
    def backend_name(self) -> str:
        """Identifier of this compiled backend (``inductor``, ``triton``, ``warp``, ``agent_cuda``)."""
        ...

    def run_pre_step_action(self, buffers: RolloutTensorBuffers) -> None:
        """Execute Stage 0: action validation, history shift, affine transform, ctrl write."""
        ...

    def run_post_step_term_rew(self, buffers: RolloutTensorBuffers) -> None:
        """Execute Stage 1a: kinematics read, terminations, and reward aggregation."""
        ...

    def run_post_step_cmd_obs(self, buffers: RolloutTensorBuffers) -> None:
        """Execute Stage 1b: command advance, relative transforms, and single-pass obs."""
        ...

    def run_masked_reset_prep(
        self,
        buffers: RolloutTensorBuffers,
        reset_mask: torch.Tensor,
        *,
        frames: torch.Tensor | None = None,
    ) -> bool:
        """Optional fused reset-prep kernel. Returns ``True`` if handled in-kernel."""
        ...

    def run_post_reset_refresh(
        self, buffers: RolloutTensorBuffers, reset_mask: torch.Tensor
    ) -> None:
        """Execute Stage 2: early-exit masked post-reset kinematics & obs refresh."""
        ...


__all__ = ["CompiledStageBackend"]
