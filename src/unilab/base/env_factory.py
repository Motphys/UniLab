"""Picklable ``EnvFactory`` adapters bridging the RL env contract to the
UniLab env registry.

RL runners and collectors never construct environments themselves; the caller
injects an ``EnvFactory`` (see ``unilab.base.contracts.env``). Because
collectors run in ``multiprocessing`` spawn subprocesses, the factory must be
picklable by reference — the adapters below are module-level functions bound
with ``functools.partial`` (never closures or lambdas).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    # ``EnvFactory``/``EnvProtocol`` are typing-only Protocols, so the import
    # is annotation-only and must not run at module import time.
    from unilab.base.contracts.env import EnvFactory, EnvProtocol


def make_registry_env(
    task_name: str,
    sim_backend: str,
    num_envs: int,
    env_cfg_override: Mapping[str, Any] | None = None,
) -> EnvProtocol:
    """``EnvFactory`` implementation backed by the UniLab env registry.

    Top-level on purpose: ``functools.partial`` bindings of this function stay
    picklable for spawn-based collector subprocesses. ``ensure_registries``
    runs here because a spawned subprocess is a fresh interpreter that never
    executed the parent process's registry bootstrap.
    """
    from unilab.base import registry
    from unilab.base.registry import ensure_registries

    ensure_registries()
    # TorchEnv satisfies EnvProtocol at runtime; registry.make enforces the
    # sole tensor environment lifecycle before a collector can spawn.
    return cast(
        "EnvProtocol",
        registry.make(
            task_name,
            sim_backend=sim_backend,
            num_envs=num_envs,
            env_cfg_override=dict(env_cfg_override) if env_cfg_override is not None else None,
        ),
    )


def registry_env_factory(task_name: str, sim_backend: str) -> EnvFactory:
    """Bind a registry task/backend pair into a picklable ``EnvFactory``."""
    return partial(make_registry_env, task_name, sim_backend)


__all__ = ["make_registry_env", "registry_env_factory"]
