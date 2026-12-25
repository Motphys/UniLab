"""Unit tests for ManagerBasedRlEnv's non-CompiledTaskRuntime rollout capture lifecycle."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from unisim.backend.base import TensorExecution

from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


class _FakeCapture:
    def __init__(self) -> None:
        self._transitions: list[tuple[str, Callable[[], None]]] = []
        self.replay_calls = 0

    def record_host_transition(self, name: str, transition: Callable[[], None]) -> None:
        transition()
        self._transitions.append((name, transition))

    def replay_host_transitions(self) -> None:
        self.replay_calls += 1
        for _, transition in self._transitions:
            transition()


class _FakeBackend:
    backend_type = "fake"

    def __init__(self, capture: _FakeCapture, caps: Any) -> None:
        self._capture = capture
        self._caps = caps
        self.scope_modes: list[str] = []

    def get_tensor_capabilities(self) -> Any:
        return self._caps

    def torch_graph_capture_scope(
        self, stream: Any, *, capture_error_mode: str = "global"
    ) -> Iterator[_FakeCapture]:
        self.scope_modes.append(capture_error_mode)

        @contextmanager
        def _cm() -> Iterator[_FakeCapture]:
            yield self._capture

        return _cm()


def _shell(
    *,
    execution: TensorExecution = TensorExecution.DEVICE_RESIDENT,
    external_capture: bool = True,
    recorder_terms: tuple[str, ...] = (),
) -> ManagerBasedRlEnv:
    capture = _FakeCapture()
    caps = SimpleNamespace(execution=execution, external_graph_capture=external_capture)
    env = ManagerBasedRlEnv.__new__(ManagerBasedRlEnv)
    env._compiled_runtime = None
    env._step_in_place_graph_capture = True
    env._external_rollout_capture = None
    env._backend = _FakeBackend(capture, caps)
    env.recorder_manager = SimpleNamespace(active_terms=recorder_terms)
    env._active_graph_capture = None
    env.scene = SimpleNamespace(read_plan=None)  # type: ignore[assignment]
    env._device = torch.device("cuda", 0)
    env.step_counter = 10
    env.common_step_counter = 10
    env._sim_step_counter = 40
    env._step_counter_tensor = torch.tensor(10, dtype=torch.int64)
    env._cfg = SimpleNamespace(sim_substeps=4)  # type: ignore[assignment]
    return env


def test_step_in_place_graph_capture_opt_in_capability_gating() -> None:
    supported = _shell()
    assert supported.supports_device_graph_capture is True

    default_off = _shell()
    default_off._step_in_place_graph_capture = False
    assert default_off.supports_device_graph_capture is False

    cpu_env = _shell()
    cpu_env._device = torch.device("cpu")
    assert cpu_env.supports_device_graph_capture is False

    assert _shell(execution=TensorExecution.HOST_BRIDGE).supports_device_graph_capture is False
    assert _shell(external_capture=False).supports_device_graph_capture is False
    assert _shell(recorder_terms=("rec",)).supports_device_graph_capture is False

    with pytest.raises(NotImplementedError, match="does not support device CUDA graph capture"):
        default_off.bind_step_capture(torch.empty(0, device="meta"))


def test_non_compiled_bind_and_replay_run_recorded_host_transitions_and_sync_counters() -> None:
    env = _shell()
    backend = env._backend
    assert isinstance(backend, _FakeBackend)
    capture = backend._capture
    ran: list[int] = []

    gc_was_enabled = gc.isenabled()
    try:
        gc.enable()
        stream = torch.empty(0, device="meta")
        with env.bind_step_capture(stream):  # type: ignore[arg-type]
            assert env._active_graph_capture is capture
            assert gc.isenabled() is False
            env.record_host_transition("demo", lambda: ran.append(1))
            assert ran == [1]
            assert capture.replay_calls == 0
            assert int(env._step_counter_tensor.item()) == 10
        assert env._active_graph_capture is None
        assert gc.isenabled() is True
    finally:
        if gc.isenabled() != gc_was_enabled:
            gc.enable() if gc_was_enabled else gc.disable()

    assert backend.scope_modes == ["thread_local"]
    assert ran == [1]
    env.on_graph_replay()
    assert capture.replay_calls == 1
    assert ran == [1, 1]
    assert env.step_counter == 11
    assert env.common_step_counter == 11
    assert env._sim_step_counter == 44
    assert int(env._step_counter_tensor.item()) == 11

    env.on_graph_replay()
    assert capture.replay_calls == 2
    assert ran == [1, 1, 1]
    assert env.step_counter == 12
    assert int(env._step_counter_tensor.item()) == 12
