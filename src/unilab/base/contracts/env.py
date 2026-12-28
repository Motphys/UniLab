"""THE tensor-native env contract consumed by RL runners and collectors.

This layer never constructs environments itself and never imports an env
registry. Environments are injected by the caller (e.g. UniLab's training
scripts) as an :data:`EnvFactory`.

Contract summary (tensor-native, autoresetting vectorized env):

- ``step(actions)`` accepts a contiguous ``torch.float32`` action tensor on the
  environment's authoritative device. It returns a state whose ``obs`` is a
  mapping of ``(num_envs, dim)`` Torch tensors keyed by observation group,
  along with floating-point ``reward`` and boolean ``terminated`` /
  ``truncated`` tensors. These four public outputs are fresh and caller-owned:
  they do not alias mutable Manager or internal working/reset carriers, and
  later steps do not mutate them. ``final_observation`` is the optional mapping
  of pre-reset tensors for environments that terminated on that step.
- ``obs_groups_spec`` maps observation group name -> dim, e.g. ``{"obs": 48}``
  or ``{"obs": 48, "critic": 101}``. ``"obs"`` is the actor group;
  ``"critic"`` is the optional privileged critic group.
- Image terms never change that shape: an image is published flattened inside
  its ``(num_envs, dim)`` group. An env whose groups carry image terms exposes
  their channel-first layouts through ``obs_image_spec`` (read with
  :func:`get_obs_image_spec`); an env without it publishes plain vectors.
- ``reset(env_ids)`` accepts a one-dimensional Torch integer tensor on the
  environment device (or ``None``) and returns full-width ``(num_envs, dim)``
  tensors for every observation group. Only selected rows are reset and updated;
  non-reset rows retain their previous observations. History and delay state are
  reset only for selected rows, and manual reset shares this full-width
  publication contract with autoreset. ``init_state()`` performs cold-path
  initialization and returns the first state; ``state`` is ``None`` before it is
  called.
- Collectors keep observations, actions, rewards, termination flags, and reset
  indices tensor-native. NumPy is only a host serialization/diagnostic carrier,
  never a trainer boundary.
- Optional cold-path metadata remains available through
  :func:`get_algo_capabilities`; algorithm code must not probe private env
  attributes.
- Optional backend tensor-runtime diagnostics (for example whether the
  physics backend replays a CUDA graph) are collected through
  :func:`get_backend_runtime_diagnostics` on cold paths and published into
  the off-policy runtime manifest.
- Optional completion-receipt semantics: an env whose synchronous producer
  never publishes ``info["completion"]`` receipts declares
  ``produces_completion_receipts = False`` (see
  :func:`get_produces_completion_receipts`). Envs without the declaration are
  treated as receipt producers, so CUDA replay ingress keeps failing closed
  on a missing receipt; only an explicit synchronous declaration relaxes it.

Because collectors run in ``multiprocessing`` spawn subprocesses, an
``EnvFactory`` must be picklable by reference — use a top-level function or
``functools.partial`` of one, never a closure or lambda.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from unilab.base.contracts.observations import ImageTermLayout

SIMULATION_ERROR_FIELDS = ("simulation_error", "failed_frame")


@runtime_checkable
class EnvStateProtocol(Protocol):
    """One vectorized tensor env step/reset result (structural contract)."""

    obs: dict[str, torch.Tensor]
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    info: dict[str, Any]
    final_observation: dict[str, torch.Tensor] | None


@runtime_checkable
class EnvPlayCapabilitiesProtocol(Protocol):
    """Playback capabilities read by collector diagnostics wiring."""

    supports_physics_state_playback: bool


@runtime_checkable
class EnvAlgoCapabilitiesProtocol(Protocol):
    """Optional env metadata for algorithm-side features (all fields optional).

    Every field defaults to ``None`` meaning "not provided"; consumers must
    fall back gracefully instead of requiring any field. Read via
    :func:`get_algo_capabilities` on cold paths only — never inside
    ``step``/``reset`` hot loops.
    """

    @property
    def reward_component_names(self) -> tuple[str, ...] | None:
        """Reward component names for fixed-width device metric aggregation."""
        ...


@dataclass(frozen=True)
class EnvAlgoCapabilities:
    """Default capability carrier with every field unset."""

    reward_component_names: tuple[str, ...] | None = None


@runtime_checkable
class SupportsAlgoCapabilitiesProtocol(Protocol):
    """Optional provider protocol: envs expose ``algo_capabilities``."""

    @property
    def algo_capabilities(self) -> EnvAlgoCapabilitiesProtocol: ...


@runtime_checkable
class SupportsBackendDiagnosticsProtocol(Protocol):
    """Optional provider protocol: envs expose backend runtime diagnostics."""

    def get_backend_runtime_diagnostics(self) -> Mapping[str, Any]:
        """Return a plain-JSON snapshot of backend tensor-runtime diagnostics.

        Cold paths only. The payload carries at least ``available`` (bool);
        when available it also carries ``backend_type`` (str) and a
        ``diagnostics`` mapping of optimization name to
        ``{"requested": bool, "enabled": bool, "disable_reason": str | None}``.
        """
        ...


@runtime_checkable
class SupportsCompletionReceiptsProtocol(Protocol):
    """Optional provider protocol: envs declare step completion-receipt semantics."""

    @property
    def produces_completion_receipts(self) -> bool:
        """Whether every step publishes an event-backed completion receipt.

        ``True`` for asynchronous event-backed producers whose
        ``info["completion"]`` receipt gates consumer reads. ``False`` for
        synchronous producers whose step outputs are already ordered at
        return and never emit a receipt; consumers must accept a missing
        receipt without waiting.
        """
        ...


@runtime_checkable
class SupportsObsImageSpecProtocol(Protocol):
    """Optional provider protocol: envs expose ``obs_image_spec``."""

    @property
    def obs_image_spec(self) -> Mapping[str, tuple[ImageTermLayout, ...]]:
        """Image term layouts of each published observation group, in term order."""
        ...


@runtime_checkable
class EnvProtocol(Protocol):
    """Vectorized tensor env consumed by ``unilab.rl`` runners and collectors."""

    @property
    def num_envs(self) -> int: ...

    @property
    def device(self) -> torch.device:
        """Authoritative device for actions, reset indices, and state tensors."""
        ...

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        """Observation group dims, e.g. ``{"obs": 48, "critic": 101}``."""
        ...

    @property
    def observation_space(self) -> Any:
        """Gym-style flat observation space (only ``.shape`` is read)."""
        ...

    @property
    def action_space(self) -> Any:
        """Gym-style action space (only ``.shape`` is read)."""
        ...

    @property
    def state(self) -> EnvStateProtocol | None:
        """Current state; ``None`` before :meth:`init_state` is called."""
        ...

    @property
    def cfg(self) -> Any:
        """Env config; runners read ``max_episode_seconds`` and ``ctrl_dt``."""
        ...

    @property
    def play_capabilities(self) -> EnvPlayCapabilitiesProtocol: ...

    def init_state(self) -> EnvStateProtocol: ...

    def step(self, actions: torch.Tensor) -> EnvStateProtocol: ...

    def reset(
        self, env_ids: torch.Tensor | None
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]: ...

    def set_nan_guard(self, guard: Any) -> None: ...

    def close(self) -> None: ...


# Injected env constructor. Arguments are ``(num_envs, env_cfg_override)``; the
# override mapping is opaque to ``unilab.rl`` and interpreted by the factory owner.
EnvFactory = Callable[[int, Mapping[str, Any] | None], EnvProtocol]


def get_algo_capabilities(env: Any) -> EnvAlgoCapabilitiesProtocol:
    """Return optional env capabilities, or an all-``None`` default.

    Cold paths only (runner init and dimension probes). Never call from
    ``step``/``reset`` hot loops and never probe private environment
    attributes.
    """
    if isinstance(env, SupportsAlgoCapabilitiesProtocol):
        return env.algo_capabilities
    return EnvAlgoCapabilities()


def get_backend_runtime_diagnostics(env: Any) -> Mapping[str, Any] | None:
    """Return the env's backend runtime diagnostics, or ``None``.

    Cold paths only (collector startup). Returns ``None`` when the env does
    not implement :class:`SupportsBackendDiagnosticsProtocol`; callers record
    an explicit unavailable marker instead of probing private attributes.
    """
    if isinstance(env, SupportsBackendDiagnosticsProtocol):
        return env.get_backend_runtime_diagnostics()
    return None


def get_produces_completion_receipts(env: Any) -> bool:
    """Return whether the env publishes event-backed step completion receipts.

    Cold paths only (runner dimension probes). Envs that do not implement
    :class:`SupportsCompletionReceiptsProtocol` default to ``True`` — the
    safe direction, where CUDA replay ingress fails closed on a missing
    receipt. Only an env that explicitly declares synchronous no-receipt
    steps gets the relaxed path.
    """
    if isinstance(env, SupportsCompletionReceiptsProtocol):
        declared = env.produces_completion_receipts
        if not isinstance(declared, bool):
            raise TypeError(
                f"produces_completion_receipts must be a bool, got {type(declared).__name__}"
            )
        return declared
    return True


def get_obs_image_spec(env: Any) -> dict[str, tuple[ImageTermLayout, ...]]:
    """Return the image term layouts of each published observation group.

    Cold paths only (adapter construction). Keys are the ``obs_groups_spec``
    group names; a group without image terms maps to an empty tuple. An env
    that does not implement :class:`SupportsObsImageSpecProtocol` publishes no
    image terms and every group is a plain vector.
    """
    if isinstance(env, SupportsObsImageSpecProtocol):
        return dict(env.obs_image_spec)
    return {}


__all__ = [
    "EnvAlgoCapabilities",
    "EnvAlgoCapabilitiesProtocol",
    "EnvFactory",
    "EnvPlayCapabilitiesProtocol",
    "EnvProtocol",
    "EnvStateProtocol",
    "SupportsAlgoCapabilitiesProtocol",
    "SupportsBackendDiagnosticsProtocol",
    "SupportsCompletionReceiptsProtocol",
    "SupportsObsImageSpecProtocol",
    "get_algo_capabilities",
    "get_backend_runtime_diagnostics",
    "get_obs_image_spec",
    "get_produces_completion_receipts",
]
