"""Pure-leaf cross-boundary rollout buffer and compiled-env contracts.

This module defines the zero-copy, fixed-address tensor buffer layout and
in-place step protocol shared across the environment/MDP-compiler boundary
and the single-process dual-stream off-policy RL runtime.

Only stdlib typing/contextlib/dataclasses and ``torch`` may be imported here;
never import concrete environments, managers, RL runtime, or simulator backends.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch


@dataclass(slots=True)
class RolloutTensorBuffers:
    """Fixed-address device or host rollout buffers shared across the env/RL boundary.

    Every tensor has a stable storage address across steps so a CUDA-graph-capable
    environment and actor/replay tail can be captured into one rollout CUDA graph.

    Transition semantics for a single ``step_in_place()`` call:
    - Before ``step_in_place()``, ``obs_actor`` and ``obs_critic`` hold ``s_t``
      (post-reset observations from the previous step or ``reset_in_place()``),
      and the actor writes ``a_t`` in place into ``action``.
    - During ``step_in_place()``, physics, rewards, terminations, and masked
      autoreset execute in place:
      - ``next_obs_actor`` and ``next_obs_critic`` receive the pre-reset
        transition next observations (``final_obs`` for done rows, post-step
        observations for continuing rows).
      - ``reward``, ``terminated``, ``truncated``, and ``done`` (``terminated |
        truncated``) receive step ``t`` transition scalars.
      - ``obs_actor`` and ``obs_critic`` are overwritten in place with the
        post-reset next-step observations ``s_{t+1}`` ready for the next actor
        evaluation.
      - ``finite_ok`` latches the device-side finite verdict without host sync.
    """

    action: torch.Tensor
    obs_actor: torch.Tensor
    obs_critic: torch.Tensor
    next_obs_actor: torch.Tensor
    next_obs_critic: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    done: torch.Tensor
    finite_ok: torch.Tensor
    obs_groups: dict[str, torch.Tensor]
    next_obs_groups: dict[str, torch.Tensor]


@runtime_checkable
class CompiledRolloutEnv(Protocol):
    """Protocol for environments supporting fixed-address in-place rollout execution."""

    @property
    def rollout_buffers(self) -> RolloutTensorBuffers:
        """Return the fixed-address rollout tensor buffers owned by this env."""
        ...

    @property
    def supports_device_graph_capture(self) -> bool:
        """Whether ``step_in_place()`` can be captured into an external CUDA graph."""
        ...

    def bind_step_capture(self, stream: torch.cuda.Stream) -> AbstractContextManager[None]:
        """Bind backend/simulator stream state for CUDA graph capture on ``stream``.

        Capture nesting contract (matching ``mjwarp.torch_graph_capture_scope``):
        - The caller runs ``gc.collect()`` and warms up eager execution BEFORE
          opening ``torch.cuda.graph(...)``.
        - The caller enters ``torch.cuda.graph(graph, stream=stream,
          capture_error_mode="thread_local")`` FIRST so ``stream`` is actively
          capturing, and enters ``bind_step_capture(stream)`` INSIDE that active
          capture scope (passing matching ``capture_error_mode="thread_local"``
          to the backend).
        - Implementations must not invoke ``gc.collect()`` or host
          synchronization inside ``bind_step_capture`` because the CUDA stream
          is already capturing.
        """
        ...

    def reset_in_place(self) -> None:
        """Reset all environments and populate ``rollout_buffers`` in place."""
        ...

    def step_in_place(self) -> None:
        """Advance all environments using ``rollout_buffers.action`` in place.

        When ``supports_device_graph_capture`` is true, the captured execution
        must perform no host synchronization and must keep tensor addresses fixed.
        Eager fallback implementations (such as ``ManagerBasedRlEnv.step_in_place``
        in eager mode) are not capture-safe.
        """
        ...

    def graph_generators(self) -> tuple[torch.Generator, ...]:
        """Return CUDA ``torch.Generator`` states to register with an external CUDA graph.

        Callers register every returned generator via
        ``graph.register_generator_state(gen)`` BEFORE opening
        ``torch.cuda.graph(...)`` so captured RNG ops advance their Philox
        counter across replays instead of replaying frozen random draws.
        """
        ...

    def on_graph_replay(self) -> None:
        """Run zero-sync host-side bookkeeping immediately after each graph replay.

        Advances host step counters (and any device counter mirror) and replays
        any backend- or env-recorded host transitions without introducing device
        synchronization. ``step_in_place`` eager warmup calls are not followed
        by ``on_graph_replay``; implementations advance eager host counters on
        non-capturing ``step_in_place`` calls and skip them while capturing.
        """
        ...


@runtime_checkable
class CompiledStepRuntime(CompiledRolloutEnv, Protocol):
    """Protocol for compiled step runtimes plugged into ``ManagerBasedRlEnv``.

    Extends :class:`CompiledRolloutEnv` with the standalone-step and
    graph-teardown lifecycle hooks delegated by ``ManagerBasedRlEnv.step()``
    and ``ManagerBasedRlEnv.close()``. Both the built-in single-entity
    ``CompiledTaskRuntime`` and task-owned custom compiled runtimes returned by
    ``ManagerBasedRlEnv._build_compiled_runtime()`` satisfy this protocol.
    """

    def step_with_standalone_graph(self) -> None:
        """Advance all environments from ``rollout_buffers.action`` for ``env.step()``.

        Executes either eagerly or through a runtime-owned standalone CUDA graph
        according to the runtime's configuration.
        """
        ...

    def release_graphs(self) -> None:
        """Release any captured standalone graphs and external capture handles."""
        ...


__all__ = [
    "CompiledRolloutEnv",
    "CompiledStepRuntime",
    "RolloutTensorBuffers",
]
