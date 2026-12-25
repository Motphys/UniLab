"""Unit tests for the pure-leaf cross-boundary rollout contract."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch

from unilab.base.contracts import CompiledRolloutEnv, CompiledStepRuntime, RolloutTensorBuffers


class _DummyCompiledEnv:
    def __init__(self, num_envs: int = 4, obs_dim: int = 8, act_dim: int = 3) -> None:
        obs_actor = torch.zeros(num_envs, obs_dim, dtype=torch.float32)
        next_obs_actor = torch.zeros(num_envs, obs_dim, dtype=torch.float32)
        self._buffers = RolloutTensorBuffers(
            action=torch.zeros(num_envs, act_dim, dtype=torch.float32),
            obs_actor=obs_actor,
            obs_critic=obs_actor,
            next_obs_actor=next_obs_actor,
            next_obs_critic=next_obs_actor,
            reward=torch.zeros(num_envs, dtype=torch.float32),
            terminated=torch.zeros(num_envs, dtype=torch.bool),
            truncated=torch.zeros(num_envs, dtype=torch.bool),
            done=torch.zeros(num_envs, dtype=torch.bool),
            finite_ok=torch.ones(1, dtype=torch.bool),
            obs_groups={"obs": obs_actor},
            next_obs_groups={"obs": next_obs_actor},
        )

    @property
    def rollout_buffers(self) -> RolloutTensorBuffers:
        return self._buffers

    @property
    def supports_device_graph_capture(self) -> bool:
        return False

    def bind_step_capture(self, stream: torch.cuda.Stream) -> AbstractContextManager[None]:
        del stream
        return nullcontext()

    def reset_in_place(self) -> None:
        self._buffers.obs_actor.zero_()
        self._buffers.done.zero_()
        self._buffers.finite_ok.fill_(True)

    def step_in_place(self) -> None:
        self._buffers.next_obs_actor.copy_(self._buffers.obs_actor + 1.0)
        self._buffers.obs_actor.copy_(self._buffers.next_obs_actor)
        self._buffers.reward.fill_(1.0)

    def graph_generators(self) -> tuple[torch.Generator, ...]:
        return ()

    def on_graph_replay(self) -> None:
        return None


class _DummyStepRuntime(_DummyCompiledEnv):
    def step_with_standalone_graph(self) -> None:
        self.step_in_place()

    def release_graphs(self) -> None:
        return None


class _NonCompiledEnv:
    pass


def test_rollout_tensor_buffers_and_protocol_compliance() -> None:
    env = _DummyCompiledEnv(num_envs=4, obs_dim=8, act_dim=3)
    assert isinstance(env, CompiledRolloutEnv)
    assert not isinstance(env, CompiledStepRuntime)
    assert not isinstance(_NonCompiledEnv(), CompiledRolloutEnv)
    assert not isinstance(_NonCompiledEnv(), CompiledStepRuntime)

    runtime = _DummyStepRuntime(num_envs=4, obs_dim=8, act_dim=3)
    assert isinstance(runtime, CompiledRolloutEnv)
    assert isinstance(runtime, CompiledStepRuntime)

    buf = env.rollout_buffers
    assert buf.obs_critic is buf.obs_actor
    assert buf.action.shape == (4, 3)
    assert buf.finite_ok.shape == (1,) and buf.finite_ok.dtype == torch.bool

    env.reset_in_place()
    env.step_in_place()
    torch.testing.assert_close(buf.obs_actor, torch.ones(4, 8))
    torch.testing.assert_close(buf.reward, torch.ones(4))
