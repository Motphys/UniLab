"""Core lifecycle tests for the tensor-native TorchEnv owner."""

from __future__ import annotations

import dataclasses
import itertools
import types
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import pytest
import torch
from unisim.backend.base import (
    COMPLETION_CONTRACT_VERSION,
    CompletionToken,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorRuntimeDiagnostic,
)
from unisim.errors import BackendError

import unilab.base.phase_timer as phase_timer_module
from unilab.base.base import EnvCfg, EnvPlayCapabilities
from unilab.base.scene import SceneCfg
from unilab.base.torch_env import TorchEnv, TorchEnvState
from unilab.training.tensor_diagnostics import NanGuard, NanGuardCfg


@dataclass
class _StubCfg(EnvCfg):
    max_episode_seconds: float | None = 1.0
    ctrl_dt: float = 0.1
    sim_dt: float = 0.1
    # These tests exercise the eager fail-closed paths; pin the pre-flip
    # behavior explicitly instead of relying on the (now deferred) default.
    finite_validation_mode: str = "strict"
    enable_diagnostics: bool = False


@dataclass
class _DeferredStubCfg(_StubCfg):
    max_episode_seconds: float | None = 1000.0
    finite_validation_mode: str = "deferred"
    finite_validation_interval: int = 32


def _backend() -> MagicMock:
    backend = MagicMock(spec=SimBackend)
    backend.backend_type = "mujoco"
    backend.num_actuators = 4
    backend.get_tensor_execution.return_value = TensorExecution.HOST_BRIDGE
    backend.get_tensor_capabilities.return_value = TensorLifecycleCapabilities(
        execution=TensorExecution.HOST_BRIDGE,
        state_fields=frozenset({"qpos", "qvel"}),
        stepping=True,
        selected_reset=True,
        packed_host_bridge=True,
        data_plane=TensorDataPlane.HOST_BRIDGE,
        stream_event_ownership="test",
        torch_devices=("cpu",),
    )
    backend.step_tensor.return_value = None
    backend.get_play_capabilities.return_value = EnvPlayCapabilities(
        supports_physics_state_playback=False
    )
    return backend


def _unsupported_backend() -> MagicMock:
    backend = _backend()
    backend.get_tensor_execution.return_value = TensorExecution.UNSUPPORTED
    backend.get_tensor_capabilities.return_value = TensorLifecycleCapabilities(
        execution=TensorExecution.UNSUPPORTED
    )
    backend.step_tensor.return_value = None
    return backend


class _GateCompletion(CompletionToken):
    """Test receipt that records public read-gate calls."""

    def __init__(
        self,
        sequence: int,
        calls: list[tuple[int, Any]],
        lifecycle: list[tuple[str, int]] | None = None,
    ) -> None:
        object.__setattr__(self, "contract_version", COMPLETION_CONTRACT_VERSION)
        object.__setattr__(self, "operation", "step")
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "producer_id", "test-producer")
        self.calls = calls
        self.lifecycle = lifecycle

    def wait_before_read(self, stream: Any | None = None) -> None:
        self.calls.append((self.sequence, stream))
        if self.lifecycle is not None:
            self.lifecycle.append(("gate", self.sequence))


class _StubTorchEnv(TorchEnv):
    OBS_SPEC = {"obs": 3, "critic": 2}

    def __init__(
        self,
        num_envs: int = 3,
        *,
        cfg: EnvCfg | None = None,
        backend: SimBackend | None = None,
        device: str = "cpu",
        terminate: bool = True,
    ):
        super().__init__(cfg or _StubCfg(), backend or _backend(), num_envs, device=device)
        self.terminate = terminate
        self.reset_ids: list[torch.Tensor] = []

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return self.OBS_SPEC

    @property
    def action_space(self) -> gym.Space:
        return gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        return actions * 2.0

    def update_state(self, state: TorchEnvState) -> TorchEnvState:
        return state.replace(
            obs={
                "obs": torch.ones((self.num_envs, 3), dtype=torch.float32, device=self.device),
                "critic": torch.full(
                    (self.num_envs, 2), 0.5, dtype=torch.float32, device=self.device
                ),
            },
            reward=torch.full((self.num_envs,), 2.0, dtype=torch.float32, device=self.device),
            terminated=torch.full(
                (self.num_envs,),
                self.terminate,
                dtype=torch.bool,
                device=self.device,
            ),
            truncated=torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device),
        )

    def reset(
        self, env_ids: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self.reset_ids.append(env_ids.clone())
        count = self.num_envs
        return (
            {
                "obs": torch.full((count, 3), -1.0, dtype=torch.float32, device=self.device),
                "critic": torch.full((count, 2), -0.5, dtype=torch.float32, device=self.device),
            },
            {"row_metric": torch.arange(count, dtype=torch.float32, device=self.device)},
        )


def _actions(env: _StubTorchEnv) -> torch.Tensor:
    return torch.zeros((env.num_envs, 4), dtype=torch.float32)


def test_scene_visual_model_file_reads_backend_getter() -> None:
    backend = _backend()
    backend.get_scene_visual_model_file.return_value = "/visual.xml"
    env = _StubTorchEnv(backend=backend)

    assert env.get_scene_visual_model_file() == "/visual.xml"


def test_init_state_uses_tensor_dict_obs_and_mask_reset() -> None:
    env = _StubTorchEnv()
    state = env.init_state()

    assert isinstance(state, TorchEnvState)
    assert set(state.obs) == {"obs", "critic"}
    assert all(isinstance(value, torch.Tensor) for value in state.obs.values())
    assert state.reward.shape == (3,)
    assert state.reward.dtype == torch.float32
    assert state.terminated.dtype == torch.bool
    assert state.truncated.dtype == torch.bool
    assert state.info["steps"].dtype == torch.int64
    torch.testing.assert_close(state.obs["obs"], torch.full((3, 3), -1.0))
    torch.testing.assert_close(state.obs["critic"], torch.full((3, 2), -0.5))


def test_state_replace_preserves_shared_buffers_by_reference() -> None:
    env = _StubTorchEnv()
    state = env.init_state()
    replacement = state.replace(reward=torch.ones(3))

    assert replacement is not state
    assert replacement.obs is state.obs
    assert replacement.info is state.info
    assert replacement.reward is not state.reward


def test_step_uses_backend_tensor_contract_and_autoreset() -> None:
    backend = _backend()
    env = _StubTorchEnv(backend=backend, cfg=_StubCfg(enable_diagnostics=True))
    env.init_state()
    env.reset_ids.clear()
    actions = _actions(env)

    state = env.step(actions)

    backend.step_tensor.assert_called_once()
    assert backend.step_tensor.call_args.args[1] == 1
    torch.testing.assert_close(backend.step_tensor.call_args.args[0], actions * 2.0)
    assert [ids.tolist() for ids in env.reset_ids] == [[0, 1, 2]]
    torch.testing.assert_close(state.reward, torch.full((3,), 2.0))
    torch.testing.assert_close(state.obs["obs"], torch.full((3, 3), -1.0))
    assert state.final_observation is not None
    torch.testing.assert_close(state.final_observation["obs"], torch.ones((3, 3)))
    torch.testing.assert_close(state.info["steps"], torch.zeros(3, dtype=torch.int64))
    assert state.info["row_metric"].tolist() == [0.0, 1.0, 2.0]
    assert state.info["timing"]["reset_done_count"] == 3.0
    for key in (
        "apply_action_ms",
        "apply_action_cpu_ms",
        "step_core_ms",
        "step_core_cpu_ms",
        "update_state_ms",
        "update_state_cpu_ms",
        "reset_done_ms",
        "reset_done_cpu_ms",
        "env_step_other_cpu_ms",
    ):
        assert isinstance(state.info["timing"][key], float)
        assert state.info["timing"][key] >= 0.0
    assert "final_observation" not in state.info
    assert "_final_observation" not in state.info


def test_substep_feedback_preserves_control_timing_and_final_completion() -> None:
    class _FeedbackEnv(_StubTorchEnv):
        @property
        def requires_substep_state_feedback(self) -> bool:
            return True

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.feedback_control = torch.zeros((self.num_envs, 4), dtype=torch.float32)
            self.substep_applies = 0
            self.lifecycle: list[tuple[str, int]] = []

        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            self.feedback_control = super().apply_action(actions, state)
            return self.feedback_control

        def apply_substep_action(self) -> torch.Tensor:
            self.substep_applies += 1
            self.feedback_control.add_(1.0)
            self.lifecycle.append(("action", self.substep_applies))
            return self.feedback_control

        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            self.lifecycle.append(("update", 0))
            return super().update_state(state)

    backend = _backend()
    gate_calls: list[tuple[int, Any]] = []
    controls: list[torch.Tensor] = []

    def step_tensor(ctrl: torch.Tensor, nsteps: int) -> dict[str, Any]:
        assert nsteps == 1
        controls.append(ctrl.clone())
        index = len(controls) - 1
        env.lifecycle.append(("step", index))
        return {"timing": {"physics_ms": float(index + 1)}, "completion": completions[index]}

    backend.step_tensor.side_effect = step_tensor
    cfg = _StubCfg(ctrl_dt=0.5)
    env = _FeedbackEnv(cfg=cfg, backend=backend, terminate=False)
    completions = [_GateCompletion(index, gate_calls, env.lifecycle) for index in range(5)]
    env.init_state()
    state = env.step(_actions(env))

    assert env.substep_applies == 4
    assert backend.step_tensor.call_count == 5
    expected = torch.stack([torch.full((3, 4), float(index)) for index in range(5)])
    torch.testing.assert_close(torch.stack(controls), expected)
    assert state.info["timing"]["backend_physics_ms"] == 15.0
    assert state.info["completion"] is completions[-1]
    assert env._pending_backend_step_completion is None
    assert [sequence for sequence, _stream in gate_calls] == [0, 1, 2, 3, 4]
    assert all(stream is None for _sequence, stream in gate_calls)
    assert env.lifecycle == [
        ("step", 0),
        ("gate", 0),
        ("action", 1),
        ("step", 1),
        ("gate", 1),
        ("action", 2),
        ("step", 2),
        ("gate", 2),
        ("action", 3),
        ("step", 3),
        ("gate", 3),
        ("action", 4),
        ("step", 4),
        ("gate", 4),
        ("update", 0),
    ]


def test_feedforward_step_gates_final_completion_before_update_state() -> None:
    lifecycle: list[tuple[str, int]] = []
    gate_calls: list[tuple[int, Any]] = []

    class _TracedEnv(_StubTorchEnv):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.lifecycle: list[tuple[str, int]] = []

        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            self.lifecycle.append(("update", 0))
            return super().update_state(state)

    backend = _backend()
    completion = _GateCompletion(0, gate_calls, lifecycle)

    def step_tensor(ctrl: torch.Tensor, nsteps: int) -> dict[str, Any]:
        assert nsteps == 5
        lifecycle.append(("step", 0))
        return {"completion": completion}

    backend.step_tensor.side_effect = step_tensor
    env = _TracedEnv(cfg=_StubCfg(ctrl_dt=0.5), backend=backend, terminate=False)
    env.lifecycle = lifecycle
    env.init_state()
    state = env.step(_actions(env))

    assert gate_calls == [(0, None)]
    assert lifecycle == [("step", 0), ("gate", 0), ("update", 0)]
    assert state.info["completion"] is completion
    assert env._pending_backend_step_completion is None


@pytest.mark.parametrize(
    ("interval", "expected_calls"),
    [(0, 0), (1, 2), (3, 2)],
)
def test_overflow_check_flushes_every_control_step_only_when_enabled(
    interval: int, expected_calls: int
) -> None:
    backend = _backend()
    env = _StubTorchEnv(
        cfg=_StubCfg(mjwarp_overflow_check_interval=interval),
        backend=backend,
        terminate=False,
    )
    env.init_state()

    env.step(_actions(env))
    env.step(_actions(env))

    assert backend.flush_tensor_validation.call_count == expected_calls


def test_overflow_check_flush_follows_physics_outside_graph_capture() -> None:
    lifecycle: list[tuple[str, int]] = []
    backend = _backend()
    completion = _GateCompletion(0, [], lifecycle)
    backend.step_tensor.side_effect = lambda *_args: (
        lifecycle.append(("physics", 0)) or {"completion": completion}
    )
    env = _StubTorchEnv(
        cfg=_StubCfg(mjwarp_overflow_check_interval=1),
        backend=backend,
        terminate=False,
    )

    def flush() -> None:
        assert env._active_graph_capture is None
        lifecycle.append(("flush", 0))

    backend.flush_tensor_validation.side_effect = flush
    env.update_state = lambda state: lifecycle.append(("update", 0)) or state  # type: ignore[method-assign]
    env.init_state()
    env.step(_actions(env))

    assert lifecycle == [("physics", 0), ("gate", 0), ("flush", 0), ("update", 0)]


def test_state_feedback_without_completion_receipts_keeps_sync_path() -> None:
    class _FeedbackEnv(_StubTorchEnv):
        @property
        def requires_substep_state_feedback(self) -> bool:
            return True

        def apply_substep_action(self) -> torch.Tensor:
            self.substep_applies += 1
            return torch.full((self.num_envs, 4), float(self.substep_applies))

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.substep_applies = 0

    backend = _backend()
    backend.step_tensor.return_value = None
    env = _FeedbackEnv(cfg=_StubCfg(ctrl_dt=0.3), backend=backend, terminate=False)
    env.init_state()
    state = env.step(_actions(env))

    assert backend.step_tensor.call_count == 3
    assert [call.args[1] for call in backend.step_tensor.call_args_list] == [1, 1, 1]
    assert env.substep_applies == 2
    assert "completion" not in state.info
    assert env._pending_backend_step_completion is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream identity requires CUDA")
def test_cuda_completion_gate_uses_current_consumer_stream() -> None:
    backend = _backend()
    capabilities = backend.get_tensor_capabilities.return_value
    backend.get_tensor_capabilities.return_value = dataclasses.replace(
        capabilities, torch_devices=("cuda",)
    )
    gate_calls: list[tuple[int, Any]] = []
    completion = _GateCompletion(0, gate_calls)
    backend.step_tensor.return_value = {"completion": completion}
    env = _StubTorchEnv(cfg=_StubCfg(), backend=backend, device="cuda", terminate=False)
    env.init_state()
    stream = torch.cuda.Stream(device=env.device)
    actions = torch.zeros((env.num_envs, 4), dtype=torch.float32, device=env.device)

    with torch.cuda.stream(stream):
        env.step(actions)
    stream.synchronize()

    assert gate_calls == [(0, stream)]


def test_substep_metadata_completion_fails_before_next_action() -> None:
    class _FeedbackEnv(_StubTorchEnv):
        @property
        def requires_substep_state_feedback(self) -> bool:
            return True

        def apply_substep_action(self) -> torch.Tensor:
            raise AssertionError("an ungated receipt must not reach the next action")

    backend = _backend()
    backend.step_tensor.return_value = {
        "completion": CompletionToken(
            contract_version=COMPLETION_CONTRACT_VERSION,
            operation="step",
            sequence=0,
            producer_id="test-producer",
        )
    }
    cfg = _StubCfg(sim_dt=0.1, ctrl_dt=0.2)
    env = _FeedbackEnv(cfg=cfg, backend=backend, terminate=False)
    env.init_state()

    with pytest.raises(NotImplementedError, match="does not implement a read gate"):
        env.step(_actions(env))

    assert backend.step_tensor.call_count == 1
    assert env._pending_backend_step_completion is None
    assert "completion" not in env._state.info


def test_event_backed_step_without_receipt_fails_closed() -> None:
    backend = _backend()
    backend.backend_type = "mjwarp"
    backend.step_tensor.return_value = {"timing": {}}
    env = _StubTorchEnv(backend=backend, terminate=False)
    env.init_state()

    with pytest.raises(ValueError, match="did not publish a completion receipt"):
        env.step(_actions(env))

    assert backend.step_tensor.call_count == 1
    assert env._pending_backend_step_completion is None


def test_unsupported_backend_tensor_runtime_fails_closed() -> None:
    cfg = _StubCfg()
    env = _StubTorchEnv(cfg=cfg, backend=_unsupported_backend())

    with pytest.raises(ValueError, match="does not declare a tensor lifecycle"):
        env.init_state()


def test_step_without_done_preserves_eager_autoreset_gate() -> None:
    env = _StubTorchEnv(terminate=False)
    env.init_state()
    env.reset_ids.clear()
    state = env.step(_actions(env))

    assert env.reset_ids == []
    assert state.final_observation is None
    assert state.info["timing"]["reset_done_count"] == 0.0


def test_step_done_gate_host_read_is_attributed_to_step_core(monkeypatch) -> None:
    wall = itertools.count(start=0.0, step=0.001)
    cpu = itertools.count(start=0.0, step=0.001)
    monkeypatch.setattr(
        phase_timer_module,
        "time",
        types.SimpleNamespace(perf_counter=lambda: next(wall)),
    )
    monkeypatch.setattr(phase_timer_module, "_cpu_time", lambda: next(cpu))

    env = _StubTorchEnv(cfg=_StubCfg(enable_diagnostics=True), terminate=False)
    env.init_state()
    state = env.step(_actions(env))

    timing = state.info["timing"]
    # The fake clocks advance 1 ms per call, so each measured window spans
    # exactly 1 ms. The backend call window and the done-gate host read both
    # belong to step_core; reset bookkeeping keeps only its own empty window.
    assert timing["step_core_ms"] == pytest.approx(2.0)
    assert timing["step_core_cpu_ms"] == pytest.approx(2.0)
    assert timing["reset_done_ms"] == pytest.approx(1.0)
    assert timing["reset_done_cpu_ms"] == pytest.approx(1.0)
    assert timing["env_step_other_cpu_ms"] >= 0.0


def test_step_reattributes_update_state_drain_to_step_core(monkeypatch) -> None:
    wall = itertools.count(start=0.0, step=0.001)
    cpu = itertools.count(start=0.0, step=0.001)
    monkeypatch.setattr(
        phase_timer_module,
        "time",
        types.SimpleNamespace(perf_counter=lambda: next(wall)),
    )
    monkeypatch.setattr(phase_timer_module, "_cpu_time", lambda: next(cpu))

    class _DrainEnv(_StubTorchEnv):
        def _collect_step_core_drain_ms(self, state: TorchEnvState) -> float:
            return 0.6

    async_backend = _backend()
    async_backend.backend_type = "mjwarp"
    async_backend.step_tensor.return_value = {"completion": _GateCompletion(0, [])}
    env = _DrainEnv(backend=async_backend, cfg=_StubCfg(enable_diagnostics=True), terminate=False)
    env.init_state()
    timing = env.step(_actions(env)).info["timing"]

    # Fake clock: every window spans 1 ms. Backend launch (1 ms) + the drained
    # update-state window (0.6 ms) + the done-gate host read (1 ms) all belong
    # to step_core; update_state keeps only the remaining manager work.
    assert timing["step_core_ms"] == pytest.approx(2.6)
    assert timing["update_state_ms"] == pytest.approx(0.4)
    assert timing["reset_done_ms"] == pytest.approx(1.0)

    # Synchronous producers publish no completion receipt and drain nothing.
    sync_env = _DrainEnv(cfg=_StubCfg(enable_diagnostics=True), terminate=False)
    sync_env.init_state()
    sync_timing = sync_env.step(_actions(sync_env)).info["timing"]
    assert sync_timing["step_core_ms"] == pytest.approx(2.0)
    assert sync_timing["update_state_ms"] == pytest.approx(1.0)


def test_reset_done_count_remains_device_resident_before_timing_publication() -> None:
    env = _StubTorchEnv()
    env.init_state()

    env.step(_actions(env))

    assert isinstance(env._reset_done_count, torch.Tensor)
    assert env._reset_done_count.dtype is torch.int64
    assert env._reset_done_count.device == env.device
    torch.testing.assert_close(env._reset_done_count, torch.full((), env.num_envs))


def test_reset_done_envs_reuses_the_step_done_gate_verdict() -> None:
    """A caller that proved the done mask non-empty must not re-read it."""
    env = _StubTorchEnv()
    env.init_state()
    env.reset_ids.clear()

    state = env.step(_actions(env))

    assert [ids.tolist() for ids in env.reset_ids] == [[0, 1, 2]]
    # The timing count comes from the nonzero row materialization, not a
    # second device read of the counter.
    assert state.info["timing"]["reset_done_count"] == float(env.num_envs)

    def _forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("reset re-read the done mask on the host")

    env.reset_ids.clear()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.Tensor, "any", _forbidden)
        env._reset_done_envs(done_active=True)
    assert [ids.tolist() for ids in env.reset_ids] == [[0, 1, 2]]

    # Without the caller verdict the semantic no-done gate still holds.
    env.reset_ids.clear()
    assert env._state is not None
    env._state.terminated.fill_(False)
    env._state.truncated.fill_(False)
    env._reset_done_envs()
    assert env.reset_ids == []


def test_partial_autoreset_preserves_non_done_rows() -> None:
    class _PartialEnv(_StubTorchEnv):
        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            result = super().update_state(state)
            terminated = torch.tensor([True, False, True])
            return result.replace(terminated=terminated)

    env = _PartialEnv()
    env.init_state()
    env.reset_ids.clear()
    state = env.step(_actions(env))

    assert [ids.tolist() for ids in env.reset_ids] == [[0, 2]]
    torch.testing.assert_close(state.obs["obs"], torch.tensor([[-1.0] * 3, [1.0] * 3, [-1.0] * 3]))
    torch.testing.assert_close(state.info["steps"], torch.tensor([0, 1, 0], dtype=torch.int64))
    assert state.final_observation is not None
    torch.testing.assert_close(state.final_observation["obs"][[0, 2]], torch.ones((2, 3)))


def _failure(codes: list[int], frames: list[int]) -> dict[str, torch.Tensor]:
    return {
        "simulation_error": torch.tensor(codes, dtype=torch.int32),
        "failed_frame": torch.tensor(frames, dtype=torch.int32),
    }


@pytest.mark.parametrize("missing", ["simulation_error", "failed_frame"])
def test_incomplete_simulation_error_receipt_is_rejected(missing):
    backend = _backend()
    receipt = _failure([0, 32, 0], [0, 111, 0])
    del receipt[missing]
    backend.step_tensor.return_value = receipt
    env = _StubTorchEnv(backend=backend, terminate=False)
    env.init_state()
    with pytest.raises(ValueError, match=f"missing {missing}"):
        env.step(_actions(env))


def test_recovered_simulation_error_resets_only_failed_row_and_clears_info() -> None:
    backend = _backend()
    backend.step_tensor.side_effect = [_failure([0, 32, 0], [0, 111, 0]), None]
    env = _StubTorchEnv(backend=backend, terminate=False)
    env.init_state()
    env.reset_ids.clear()
    state = env.step(_actions(env))
    assert state.terminated.tolist() == [False, True, False]
    assert state.reward.tolist() == [2.0, 0.0, 2.0]
    assert state.info["failed_frame"].tolist() == [0, 111, 0]
    assert state.obs["obs"][:, 0].tolist() == [1.0, -1.0, 1.0]
    state = env.step(_actions(env))
    assert not state.terminated.any()
    assert "simulation_error" not in state.info and "failed_frame" not in state.info
    assert [ids.tolist() for ids in env.reset_ids] == [[1]]
    assert state.info["steps"].tolist() == [2, 1, 2]


def test_fatal_backend_error_propagates_without_autoreset() -> None:
    backend = _backend()
    backend.step_tensor.side_effect = BackendError("global failure")
    env = _StubTorchEnv(backend=backend, terminate=False)
    env.init_state()
    env.reset_ids.clear()
    with pytest.raises(BackendError, match="global failure"):
        env.step(_actions(env))
    assert not env.reset_ids
    assert env.step_counter == 0


def test_substeps_retain_first_failure_and_override_timeouts() -> None:
    class _FeedbackEnv(_StubTorchEnv):
        @property
        def requires_substep_state_feedback(self) -> bool:
            return True

        def apply_substep_action(self) -> torch.Tensor:
            return _actions(self)

    backend = _backend()
    backend.step_tensor.side_effect = [
        _failure([0, 32, 0], [0, 111, 0]),
        _failure([2, 16, 0], [9, 1, 0]),
        None,
    ]
    cfg = _StubCfg(ctrl_dt=0.3, max_episode_seconds=0.3)
    env = _FeedbackEnv(cfg=cfg, backend=backend, terminate=False)
    env.init_state()
    state = env.step(_actions(env))
    assert state.terminated.tolist() == [True, True, False]
    assert state.truncated.tolist() == [False, False, True]
    assert state.reward.tolist() == [0.0, 0.0, 2.0]
    assert state.info["simulation_error"].tolist() == [2, 32, 0]
    assert state.info["failed_frame"].tolist() == [9, 111, 0]


def test_feedback_waits_before_reading_each_failure_packet() -> None:
    class _FeedbackEnv(_StubTorchEnv):
        requires_substep_state_feedback = True

        def apply_substep_action(self) -> torch.Tensor:
            return _actions(self)

    calls = []
    packet = _failure([0, 0, 0], [0, 0, 0])

    class _Deferred(_GateCompletion):
        def wait_before_read(self, stream=None):
            super().wait_before_read(stream)
            packet["simulation_error"].zero_()[self.sequence] = 32
            packet["failed_frame"].zero_()[self.sequence] = self.sequence + 1

    backend = _backend()
    backend.step_tensor.side_effect = [
        {**packet, "completion": _Deferred(i, calls)} for i in range(3)
    ]
    env = _FeedbackEnv(cfg=_StubCfg(ctrl_dt=0.3), backend=backend, terminate=False)
    env.init_state()
    state = env.step(_actions(env))
    assert calls == [(0, None), (1, None), (2, None)]
    assert state.info["simulation_error"].tolist() == [32, 32, 32]
    assert state.info["failed_frame"].tolist() == [1, 2, 3]
    assert state.terminated.all()


def test_manual_autoreset_disabled_keeps_terminal_state() -> None:
    env = _StubTorchEnv()
    env.init_state()
    env.reset_ids.clear()
    env.set_autoreset(False)
    state = env.step(_actions(env))

    assert env.reset_ids == []
    assert state.final_observation is None
    torch.testing.assert_close(state.obs["obs"], torch.ones((3, 3)))
    torch.testing.assert_close(state.info["steps"], torch.ones(3, dtype=torch.int64))


def test_autoreset_does_not_materialize_reset_rows() -> None:
    env = _StubTorchEnv()
    env.init_state()
    env.reset_ids.clear()

    class _PartialEnv(_StubTorchEnv):
        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            result = super().update_state(state)
            terminated = torch.tensor([True, False, True])
            return result.replace(terminated=terminated)

    partial = _PartialEnv(backend=env.backend)
    partial.init_state()
    partial.reset_ids.clear()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            torch.Tensor,
            "nonzero",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("autoreset materialized reset rows")
            ),
        )
        partial.step(_actions(partial))

    assert partial.reset_ids[0].tolist() == [0, 2]


def test_timeout_computes_truncation_and_mask_reset() -> None:
    env = _StubTorchEnv(cfg=_StubCfg(max_episode_seconds=0.2), terminate=False)
    env.init_state()
    env.reset_ids.clear()

    first = env.step(_actions(env))
    second = env.step(_actions(env))

    assert not bool(first.truncated.any())
    assert bool(second.truncated.any())
    assert [ids.tolist() for ids in env.reset_ids] == [[0, 1, 2]]


def test_numpy_actions_and_wrong_device_fail_closed() -> None:
    env = _StubTorchEnv()

    with pytest.raises(TypeError, match="torch.Tensor"):
        env.step(cast(Any, np.zeros((env.num_envs, 4), dtype=np.float32)))
    assert env.reset_ids == []
    assert env.state is None
    with pytest.raises(ValueError, match="shape"):
        env.step(torch.zeros((env.num_envs, 5)))
    with pytest.raises(TypeError, match="dtype"):
        env.step(torch.zeros((env.num_envs, 4), dtype=torch.float64))
    with pytest.raises(ValueError, match="contiguous"):
        env.step(torch.zeros((env.num_envs, 8))[:, ::2])
    with pytest.raises(ValueError, match="NaN or Inf"):
        env.step(torch.full((env.num_envs, 4), torch.nan))


def test_nonfinite_reward_fails_closed_without_sanitization() -> None:
    env = _StubTorchEnv()
    env.init_state()

    original_update = env.update_state

    def bad_update(state: TorchEnvState) -> TorchEnvState:
        result = original_update(state)
        return result.replace(reward=torch.full_like(result.reward, torch.nan))

    env.update_state = bad_update  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="reward contains NaN or Inf"):
        env.step(_actions(env))


def test_invalid_backend_control_fails_closed() -> None:
    class _BadControlEnv(_StubTorchEnv):
        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            return actions[:, :3]

    env = _BadControlEnv()
    env.init_state()
    with pytest.raises(ValueError, match="control shape"):
        env.step(_actions(env))


def test_nonfinite_backend_control_fails_closed() -> None:
    class _NonfiniteControlEnv(_StubTorchEnv):
        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            return actions * torch.inf

    env = _NonfiniteControlEnv()
    env.init_state()
    with pytest.raises(ValueError, match="control contains NaN or Inf"):
        env.step(_actions(env))


def test_nonfinite_manager_control_verdict_fails_closed_without_host_read() -> None:
    class _ManagerControlEnv(_StubTorchEnv):
        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            control = actions * torch.nan
            self._pending_control_finite_check = False
            return control

    env = _ManagerControlEnv()
    env.init_state()
    with pytest.raises(ValueError, match="control contains NaN or Inf"):
        env.step(_actions(env))


def test_final_control_is_checked_after_a_finite_term_verdict() -> None:
    class _OverflowControlEnv(_StubTorchEnv):
        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            self.record_control_finite_verdict(torch.ones((), dtype=torch.bool, device=self.device))
            return actions * torch.inf

    strict = _OverflowControlEnv(terminate=False)
    strict.init_state()
    with pytest.raises(ValueError, match="control contains NaN or Inf"):
        strict.step(_actions(strict))

    deferred = _OverflowControlEnv(cfg=_DeferredStubCfg(), terminate=False)
    deferred.init_state()
    deferred.step(_actions(deferred))
    with pytest.raises(ValueError, match="deferred finite validation"):
        deferred.poll_finite_validation(force=True)


def test_control_verdict_accumulates_across_action_terms() -> None:
    class _TwoTermControlEnv(_StubTorchEnv):
        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            self.record_control_finite_verdict(
                torch.zeros((), dtype=torch.bool, device=self.device)
            )
            self.record_control_finite_verdict(torch.ones((), dtype=torch.bool, device=self.device))
            return actions

    strict = _TwoTermControlEnv(terminate=False)
    strict.init_state()
    with pytest.raises(ValueError, match="control contains NaN or Inf"):
        strict.step(_actions(strict))

    env = _TwoTermControlEnv(cfg=_DeferredStubCfg(), terminate=False)
    env.init_state()
    env.step(_actions(env))
    with pytest.raises(ValueError, match="deferred finite validation"):
        env.poll_finite_validation(force=True)


@pytest.mark.parametrize("deferred", [False, True])
def test_nan_guard_records_nonfinite_state_feedback_substep_control(
    tmp_path, deferred: bool
) -> None:
    class _FeedbackEnv(_StubTorchEnv):
        @property
        def requires_substep_state_feedback(self) -> bool:
            return True

        def apply_substep_action(self) -> torch.Tensor:
            return torch.full((self.num_envs, 4), torch.inf, device=self.device)

    cfg = (
        _DeferredStubCfg(ctrl_dt=0.2)
        if deferred
        else _StubCfg(ctrl_dt=0.2, max_episode_seconds=1000.0)
    )
    env = _FeedbackEnv(cfg=cfg, terminate=False)
    env.init_state()
    env.set_nan_guard(
        NanGuard(
            NanGuardCfg(
                enabled=True,
                check_interval=32,
                capture_interval=0,
                output_dir=str(tmp_path),
            ),
            num_envs=env.num_envs,
            supports_state_playback=False,
        )
    )
    if deferred:
        env.step(_actions(env))
        with pytest.raises(ValueError, match="NanGuard detected NaN or Inf"):
            env.poll_finite_validation(force=True)
    else:
        with pytest.raises(ValueError, match="control contains NaN or Inf"):
            env.step(_actions(env))
    assert [path for path in tmp_path.glob("nan_dump_*.npz") if not path.is_symlink()]


def test_manager_control_verdict_does_not_leak_between_steps() -> None:
    class _SpuriousVerdictEnv(_StubTorchEnv):
        first = True

        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            if self.first:
                self.first = False
                self._pending_control_finite_check = False
                return actions * torch.nan
            return actions

    env = _SpuriousVerdictEnv()
    env.init_state()
    with pytest.raises(ValueError, match="control contains NaN or Inf"):
        env.step(_actions(env))
    state = env.step(_actions(env))
    assert state.obs["obs"].shape == (env.num_envs, 3)


def test_deferred_finite_validation_polls_once_at_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _StubTorchEnv(cfg=_DeferredStubCfg(), terminate=False)
    env.init_state()
    env.set_nan_guard(
        NanGuard(
            NanGuardCfg(
                enabled=True,
                check_interval=1,
                capture_interval=0,
            ),
            num_envs=env.num_envs,
            supports_state_playback=False,
        )
    )

    item_calls = 0
    original_item = torch.Tensor.item

    def counted_item(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal item_calls
        item_calls += 1
        return original_item(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", counted_item)
    for _ in range(31):
        env.step(_actions(env))
    assert item_calls == 0
    env.step(_actions(env))
    assert item_calls == 1


def test_deferred_finite_validation_retains_bad_action_until_boundary() -> None:
    env = _StubTorchEnv(cfg=_DeferredStubCfg(), terminate=False)
    env.init_state()
    bad_action = _actions(env)
    bad_action[0, 0] = torch.nan
    env.step(bad_action)
    for _ in range(30):
        env.step(_actions(env))
    with pytest.raises(ValueError, match="deferred finite validation"):
        env.step(_actions(env))


def test_deferred_finite_validation_reports_first_step_failure_on_close() -> None:
    backend = _backend()
    env = _StubTorchEnv(cfg=_DeferredStubCfg(), backend=backend, terminate=False)
    env.init_state()
    bad_action = _actions(env)
    bad_action[1, 0] = torch.nan

    env.step(bad_action)
    assert env.step_counter == 1
    with pytest.raises(ValueError, match="deferred finite validation"):
        env.close()

    backend.cleanup_scene_assets.assert_called_once()


def test_deferred_nan_guard_reports_short_cycle_on_close(tmp_path) -> None:
    class _NonfiniteObsEnv(_StubTorchEnv):
        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            result = super().update_state(state)
            obs = {key: value.clone() for key, value in result.obs.items()}
            obs["critic"][2, 0] = torch.nan
            return result.replace(obs=obs)

    backend = _backend()
    env = _NonfiniteObsEnv(cfg=_DeferredStubCfg(), backend=backend, terminate=False)
    env.init_state()
    env.set_nan_guard(
        NanGuard(
            NanGuardCfg(
                enabled=True,
                check_interval=32,
                capture_interval=0,
                output_dir=str(tmp_path),
            ),
            num_envs=env.num_envs,
            supports_state_playback=False,
        )
    )

    env.step(_actions(env))
    assert env.step_counter == 1
    with pytest.raises(ValueError, match=r"NanGuard.*environments \[2\]"):
        env.close()

    backend.cleanup_scene_assets.assert_called_once()
    assert [path for path in tmp_path.glob("nan_dump_*.npz") if not path.is_symlink()]


def test_close_preserves_active_error_and_cleans_backend() -> None:
    backend = _backend()
    env = _StubTorchEnv(cfg=_DeferredStubCfg(), backend=backend, terminate=False)
    env.init_state()
    bad_action = _actions(env)
    bad_action[1, 0] = torch.nan
    env.step(bad_action)

    backend.close = MagicMock(side_effect=RuntimeError("native close failed"))
    with pytest.raises(RuntimeError, match="original training failure") as exc:
        try:
            raise RuntimeError("original training failure")
        finally:
            env.close()

    assert "native close failed" in exc.value.__notes__[0]
    backend.cleanup_scene_assets.assert_called_once()


def test_nan_guard_reads_physics_only_at_capture_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _StubTorchEnv(cfg=_DeferredStubCfg(), terminate=False)
    env.init_state()
    guard = NanGuard(
        NanGuardCfg(
            enabled=True,
            check_interval=32,
            capture_interval=32,
        ),
        num_envs=env.num_envs,
        supports_state_playback=False,
    )
    env.set_nan_guard(guard)
    reads: list[int] = []

    def counted_read() -> torch.Tensor | None:
        transition_step = env.step_counter + 1
        reads.append(transition_step)
        return torch.full((env.num_envs, 1), float(transition_step))

    monkeypatch.setattr(env, "_tensor_diagnostics_state", counted_read)
    for _ in range(31):
        env.step(_actions(env))
    assert reads == []
    env.step(_actions(env))
    assert reads == [32]
    for _ in range(31):
        env.step(_actions(env))
    assert reads == [32]
    env.step(_actions(env))
    assert reads == [32, 64]
    assert len(guard._buffer) == 2  # noqa: SLF001 - snapshot boundary contract
    torch.testing.assert_close(guard._buffer[0], torch.full((env.num_envs, 1), 32.0))
    torch.testing.assert_close(guard._buffer[1], torch.full((env.num_envs, 1), 64.0))


def test_nan_guard_defer_mode_follows_env_validation_mode() -> None:
    """The guard's defer mode is derived from the env, not guard configuration."""
    deferred_env = _StubTorchEnv(cfg=_DeferredStubCfg(), terminate=False)
    deferred_guard = NanGuard(
        NanGuardCfg(enabled=True, check_interval=32, capture_interval=0),
        num_envs=deferred_env.num_envs,
        supports_state_playback=False,
    )
    deferred_env.set_nan_guard(deferred_guard)
    assert deferred_guard.defer_validation

    strict_env = _StubTorchEnv(cfg=_StubCfg(max_episode_seconds=1000.0), terminate=False)
    strict_guard = NanGuard(
        NanGuardCfg(enabled=True, check_interval=32, capture_interval=0),
        num_envs=strict_env.num_envs,
        supports_state_playback=False,
    )
    strict_env.set_nan_guard(strict_guard)
    assert not strict_guard.defer_validation


def test_strict_env_guard_dumps_bad_control(tmp_path) -> None:
    class _NonfiniteControlEnv(_StubTorchEnv):
        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            del state
            return actions * torch.inf

    env = _NonfiniteControlEnv(cfg=_StubCfg(max_episode_seconds=1000.0), terminate=False)
    env.init_state()
    env.set_nan_guard(
        NanGuard(
            NanGuardCfg(
                enabled=True,
                check_interval=32,
                capture_interval=0,
                output_dir=str(tmp_path),
            ),
            num_envs=env.num_envs,
            supports_state_playback=False,
        )
    )
    with pytest.raises(ValueError, match="control contains NaN or Inf"):
        env.step(_actions(env))
    assert [path for path in tmp_path.glob("nan_dump_*.npz") if not path.is_symlink()]


def test_nonfatal_manager_verdict_does_not_hide_base_failure() -> None:
    env = _StubTorchEnv(cfg=_DeferredStubCfg(), terminate=False)
    env.init_state()

    class _NonfatalVerdict:
        def __init__(self) -> None:
            self.finite_verdict = torch.tensor(False)

        def poll_finite_validation(self) -> bool:
            self.finite_verdict.fill_(True)
            return False

    env.observation_manager = _NonfatalVerdict()  # type: ignore[attr-defined]
    env.record_finite_validation(torch.tensor([float("nan")]))
    with pytest.raises(ValueError, match="deferred finite validation") as excinfo:
        env.poll_finite_validation(force=True)
    message = str(excinfo.value)
    assert "env-internal finite checks" in message
    assert "observation_manager.finite_verdict" in message


def test_deferred_and_strict_paths_preserve_finite_rollout() -> None:
    strict = _StubTorchEnv(cfg=_StubCfg(max_episode_seconds=1000.0), terminate=False)
    deferred = _StubTorchEnv(cfg=_DeferredStubCfg(), terminate=False)
    strict.init_state()
    deferred.init_state()
    action = _actions(strict)
    for _ in range(35):
        expected = strict.step(action)
        actual = deferred.step(action)
        torch.testing.assert_close(actual.obs["obs"], expected.obs["obs"])
        torch.testing.assert_close(actual.obs["critic"], expected.obs["critic"])
        torch.testing.assert_close(actual.reward, expected.reward)
        torch.testing.assert_close(actual.terminated, expected.terminated)
        torch.testing.assert_close(actual.truncated, expected.truncated)


def test_tensor_nan_guard_detects_and_dumps_at_explicit_host_boundary(tmp_path) -> None:
    class _NonfiniteObsEnv(_StubTorchEnv):
        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            result = super().update_state(state)
            obs = {key: value.clone() for key, value in result.obs.items()}
            obs["critic"][1, 0] = torch.nan
            return result.replace(obs=obs)

    env = _NonfiniteObsEnv()
    env.init_state()
    guard = NanGuard(
        NanGuardCfg(enabled=True, buffer_size=2, max_envs_to_dump=2, output_dir=str(tmp_path)),
        num_envs=env.num_envs,
        supports_state_playback=False,
    )
    env.set_nan_guard(guard)

    with pytest.raises(ValueError, match="obs\\['critic'\\] contains NaN or Inf"):
        env.step(_actions(env))
    assert [path for path in tmp_path.glob("nan_dump_*.npz") if not path.is_symlink()]

    class _FiniteObsEnv(_StubTorchEnv):
        pass

    finite_env = _FiniteObsEnv(terminate=False)
    finite_env.init_state()
    finite_guard = NanGuard(
        NanGuardCfg(enabled=True, buffer_size=2, output_dir=str(tmp_path / "unused")),
        num_envs=finite_env.num_envs,
        supports_state_playback=False,
    )
    finite_env.set_nan_guard(finite_guard)
    finite_state = finite_env.step(_actions(finite_env))
    assert finite_state.info["timing"]["env_step_total_ms"] >= 0.0
    assert list((tmp_path / "unused").glob("nan_dump_*.npz")) == []

    def finite_update(state: TorchEnvState) -> TorchEnvState:
        return state.replace(
            obs={
                "obs": torch.zeros((3, 3), dtype=torch.float32),
                "critic": torch.zeros((3, 2), dtype=torch.float32),
            },
            reward=torch.tensor([0.0, torch.nan, 0.0]),
            terminated=torch.zeros(3, dtype=torch.bool),
            truncated=torch.zeros(3, dtype=torch.bool),
        )

    finite_env.update_state = finite_update  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="reward contains NaN or Inf"):
        finite_env.step(_actions(finite_env))
    unused_files = [
        path for path in (tmp_path / "unused").glob("nan_dump_*.npz") if not path.is_symlink()
    ]
    assert len(unused_files) == 1
    dump = np.load(unused_files[0])
    assert dump["states"].shape == (0, 1, 0)
    assert dump["meta_nan_env_ids"].tolist() == [1]
    assert (tmp_path / "unused" / "nan_dump_latest.npz").is_symlink()
    assert dump["meta_num_envs_total"].item() == finite_env.num_envs
    assert dump["meta_detection_step"].item() == 2
    assert dump["meta_supports_state_playback"].item() is False


def test_tensor_nan_guard_keeps_detection_input_strict() -> None:
    guard = NanGuard(NanGuardCfg(enabled=True), num_envs=3, supports_state_playback=False)

    with pytest.raises(TypeError, match="observations must be a mapping"):
        guard.check(cast(Any, [torch.zeros((3, 2))]), torch.zeros(3))
    with pytest.raises(TypeError, match="obs\\['obs'\\] must be a torch.Tensor"):
        guard.check({"obs": cast(Any, np.zeros((3, 2), dtype=np.float32))}, torch.zeros(3))
    with pytest.raises(TypeError, match="reward must be a torch.Tensor"):
        guard.check({"obs": torch.zeros((3, 2))}, cast(Any, np.zeros(3, dtype=np.float32)))
    with pytest.raises(TypeError, match="ctrl must be a torch.Tensor"):
        guard.check_ctrl(cast(Any, np.zeros((3, 2), dtype=np.float32)))
    with pytest.raises(TypeError, match="nan_env_ids must be a torch.Tensor"):
        guard.dump(cast(Any, np.array([0])), "", 0)

    ids = guard.check(
        {"obs": torch.tensor([[0.0, torch.nan], [1.0, 2.0], [3.0, 4.0]])},
        torch.tensor([0.0, torch.nan, 2.0]),
    )
    assert isinstance(ids, torch.Tensor)
    assert ids.dtype == torch.int64
    assert ids.tolist() == [0, 1]


def test_tensor_nan_guard_rejects_non_tensor_guard_and_resolves_model_lazily() -> None:
    backend = _backend()
    backend.get_scene_model_file.return_value = "/backend.xml"
    env = _StubTorchEnv(cfg=_StubCfg(scene=SceneCfg(model_file="/scene.xml")), backend=backend)
    assert backend.get_scene_model_file.call_count == 0

    with pytest.raises(TypeError, match="TorchEnv nan guard must be NanGuard"):
        env.set_nan_guard(cast(Any, MagicMock()))

    cfg = _StubCfg(scene=SceneCfg(model_file=""))
    backend_without_scene = _backend()
    backend_without_scene.get_scene_model_file.return_value = "/backend.xml"
    lazy_env = _StubTorchEnv(cfg=cfg, backend=backend_without_scene)
    assert backend_without_scene.get_scene_model_file.call_count == 0
    backend_without_scene.get_scene_model_file.return_value = "/changed.xml"
    lazy_guard = NanGuard(NanGuardCfg(enabled=True), 3, False)
    lazy_env.set_nan_guard(lazy_guard)
    lazy_env.init_state()
    assert backend_without_scene.get_scene_model_file.call_count == 0


def test_backend_capability_mismatch_fails_closed() -> None:
    backend = _backend()
    capabilities = backend.get_tensor_capabilities.return_value
    backend.get_tensor_capabilities.return_value = dataclasses.replace(capabilities, stepping=False)
    env = _StubTorchEnv(backend=backend)
    with pytest.raises(ValueError, match="stepping and mask reset"):
        env.init_state()

    backend.get_tensor_execution.return_value = TensorExecution.DEVICE_RESIDENT
    env = _StubTorchEnv(backend=backend)
    with pytest.raises(ValueError, match="does not match its capabilities"):
        env.init_state()


def test_invalid_final_observation_fails_closed() -> None:
    env = _StubTorchEnv()
    env.init_state()

    original_update = env.update_state

    def bad_update(state: TorchEnvState) -> TorchEnvState:
        result = original_update(state)
        return result.replace(
            final_observation={
                "obs": torch.ones((2, 3)),
                "critic": torch.ones((2, 2)),
            }
        )

    env.update_state = bad_update  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="final_observation.*shape"):
        env.step(_actions(env))


def test_device_resident_backend_honors_declared_torch_device() -> None:
    backend = _backend()
    backend.get_tensor_execution.return_value = TensorExecution.DEVICE_RESIDENT
    backend.get_tensor_capabilities.return_value = TensorLifecycleCapabilities(
        execution=TensorExecution.DEVICE_RESIDENT,
        state_fields=frozenset({"qpos", "qvel"}),
        stepping=True,
        selected_reset=True,
        data_plane=TensorDataPlane.DIRECT,
        stream_event_ownership="test",
        torch_devices=("cpu",),
    )
    cfg = _StubCfg()
    env = _StubTorchEnv(cfg=cfg, backend=backend, device="cpu")
    env.init_state()
    assert env.device.type == "cpu"


def test_backend_device_must_match_capability() -> None:
    backend = _backend()
    backend.get_tensor_capabilities.return_value = TensorLifecycleCapabilities(
        execution=TensorExecution.HOST_BRIDGE,
        state_fields=frozenset({"qpos", "qvel"}),
        stepping=True,
        selected_reset=True,
        packed_host_bridge=True,
        data_plane=TensorDataPlane.HOST_BRIDGE,
        stream_event_ownership="test",
        torch_devices=("cuda:0",),
    )
    env = _StubTorchEnv(backend=backend, device="cpu")
    with pytest.raises(ValueError, match="did not accept Torch device"):
        env.init_state()


def test_cuda_host_bridge_binds_without_completion_capability() -> None:
    backend = _backend()
    backend.get_tensor_capabilities.return_value = TensorLifecycleCapabilities(
        execution=TensorExecution.HOST_BRIDGE,
        state_fields=frozenset({"qpos", "qvel"}),
        stepping=True,
        selected_reset=True,
        packed_host_bridge=True,
        data_plane=TensorDataPlane.HOST_BRIDGE,
        stream_event_ownership="test",
        torch_devices=("cpu", "cuda"),
    )
    # Bind CUDA after construction so CPU-only installations exercise the cold
    # capability branch without initializing an unavailable CUDA runtime.
    env = _StubTorchEnv(backend=backend, device="cpu")
    env._device = torch.device("cuda:0")
    # Synchronous host-bridge backends emit no completion receipt; binding must
    # not require any completion capability.
    env._bind_tensor_runtime()
    assert env._tensor_runtime_bound


def test_produces_completion_receipts_follows_backend_step_receipt_contract() -> None:
    # Synchronous host-bridge producers (mujoco/motrix) emit no
    # receipt, so the env declares the relaxed sync semantic to unilab.rl.
    assert _StubTorchEnv().produces_completion_receipts is False
    # The event-backed async MJWarp CUDA path publishes a receipt on every step.
    backend = _backend()
    backend.backend_type = "mjwarp"
    assert _StubTorchEnv(backend=backend).produces_completion_receipts is True


def test_backend_reset_timing_hook_is_merged() -> None:
    class _TimedEnv(_StubTorchEnv):
        def _collect_reset_backend_timing_ms(self) -> dict[str, float]:
            return {
                "set_state_internal_gap_ms": 2.5,
                # mjwarp set_state_tensor sub-timings are whitelisted via
                # RESET_DONE_DETAIL_TIMING_KEYS and must reach info["timing"].
                "set_state_tensor_commit_forward_ms": 1.25,
            }

    env = _TimedEnv()
    env.init_state()
    state = env.step(_actions(env))
    assert state.info["timing"]["set_state_internal_gap_ms"] == 2.5
    assert state.info["timing"]["set_state_tensor_commit_forward_ms"] == 1.25


def test_backend_cleanup_runs_when_native_close_fails() -> None:
    backend = _backend()
    backend.close = MagicMock(side_effect=RuntimeError("native close failed"))
    env = _StubTorchEnv(backend=backend)
    with pytest.raises(RuntimeError, match="native close failed"):
        env.close()
    backend.cleanup_scene_assets.assert_called_once_with()


def test_training_state_round_trip_and_close() -> None:
    backend = _backend()
    env = _StubTorchEnv(backend=backend)
    payload = {"version": 1, "step_counter": 17}
    env.import_training_state(payload)
    assert env.export_training_state() == payload

    with pytest.raises(ValueError, match="non-negative"):
        env.import_training_state({"version": 1, "step_counter": -1})

    env.close()
    backend.cleanup_scene_assets.assert_called_once_with()


def test_backend_runtime_diagnostics_serialize_tensor_runtime_state() -> None:
    backend = _backend()
    backend.backend_type = "mjwarp"
    backend.get_tensor_runtime_diagnostics.return_value = {
        "cuda_graph": TensorRuntimeDiagnostic(
            requested=True,
            enabled=False,
            disable_reason="graph capture failed",
        ),
    }
    env = _StubTorchEnv(backend=backend)

    assert env.get_backend_runtime_diagnostics() == {
        "available": True,
        "backend_type": "mjwarp",
        "diagnostics": {
            "cuda_graph": {
                "requested": True,
                "enabled": False,
                "disable_reason": "graph capture failed",
            },
        },
    }


def test_backend_runtime_diagnostics_record_unavailable_marker() -> None:
    backend = _backend()
    backend.get_tensor_runtime_diagnostics.return_value = {}
    env = _StubTorchEnv(backend=backend)

    payload = env.get_backend_runtime_diagnostics()
    assert payload["available"] is False
    assert payload["backend_type"] == "mujoco"
    assert "no tensor runtime diagnostics" in payload["unavailable_reason"]

    failing_backend = _backend()
    failing_backend.get_tensor_runtime_diagnostics.side_effect = RuntimeError("probe blew up")
    failing_env = _StubTorchEnv(backend=failing_backend)

    failure_payload = failing_env.get_backend_runtime_diagnostics()
    assert failure_payload["available"] is False
    assert failure_payload["backend_type"] == "mujoco"
    assert "RuntimeError" in failure_payload["unavailable_reason"]


def test_direct_step_lifecycle_defaults_false_and_preserves_standard_step() -> None:
    env = _StubTorchEnv(num_envs=2, terminate=False)
    assert env._direct_step_lifecycle is False

    env.init_state()
    state = env.step(_actions(env))
    assert env.step_counter == 1
    assert "timing" in state.info
    assert torch.equal(state.info["steps"], torch.ones(2, dtype=torch.int64))


def test_direct_step_lifecycle_dispatches_to_step_direct_without_default_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    direct_calls: list[torch.Tensor] = []

    class _DirectTorchEnv(_StubTorchEnv):
        _direct_step_lifecycle = True

        def _step_direct(self, actions: torch.Tensor) -> TorchEnvState:
            direct_calls.append(actions)
            return TorchEnvState(
                obs={"obs": actions[:, :3].clone(), "critic": actions[:, :2].clone()},
                reward=torch.ones(self._num_envs, dtype=torch.float32, device=self._device),
                terminated=torch.zeros(self._num_envs, dtype=torch.bool, device=self._device),
                truncated=torch.zeros(self._num_envs, dtype=torch.bool, device=self._device),
                info={},
            )

        def _step(self, actions: torch.Tensor) -> TorchEnvState:
            raise AssertionError("_step must not run when _direct_step_lifecycle is enabled")

        def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
            raise AssertionError("apply_action must not run on the direct step lifecycle")

        def update_state(self, state: TorchEnvState) -> TorchEnvState:
            raise AssertionError("update_state must not run on the direct step lifecycle")

        def poll_finite_validation(self, *, force: bool = False) -> None:
            raise AssertionError("poll_finite_validation must not run on the direct step lifecycle")

    def _forbid_phase_timer(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("PhaseTimer must not be constructed on the direct step lifecycle")

    monkeypatch.setattr(phase_timer_module, "PhaseTimer", _forbid_phase_timer)

    env = _DirectTorchEnv(num_envs=2)
    actions = _actions(env)
    state = env.step(actions)

    assert len(direct_calls) == 1
    assert direct_calls[0] is actions
    assert torch.equal(state.reward, torch.ones(2, dtype=torch.float32))
    assert env.step_counter == 0


def test_direct_step_lifecycle_without_override_raises_not_implemented() -> None:
    class _MissingDirectStepEnv(_StubTorchEnv):
        _direct_step_lifecycle = True

    env = _MissingDirectStepEnv(num_envs=2)
    with pytest.raises(NotImplementedError, match="_direct_step_lifecycle.*_step_direct"):
        env.step(_actions(env))
