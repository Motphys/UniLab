"""The eager masked autoreset body publishes the step's own state object (#2685)."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import torch
from unisim.backend.base import (
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
)

from unilab.base.base import EnvCfg
from unilab.base.torch_env import TorchEnv, TorchEnvState


@dataclass
class _MaskedCfg(EnvCfg):
    max_episode_seconds: float | None = 1.0
    ctrl_dt: float = 0.1
    sim_dt: float = 0.1
    masked_autoreset: bool = True
    persistent_step_buffers: bool = True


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
    return backend


class _OwnStateEnv(TorchEnv):
    """Owner whose ``update_state`` returns a state object of its own.

    Every step produces a distinguishable state (reward equal to the step count,
    alternating terminated rows), so the published state can be told apart from
    the previous step's.
    """

    OBS_SPEC = {"obs": 3}

    def __init__(self, num_envs: int = 4) -> None:
        super().__init__(_MaskedCfg(), _backend(), num_envs, device="cpu")
        self.calls = 0

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return self.OBS_SPEC

    @property
    def action_space(self) -> gym.Space:
        return gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        return actions

    def update_state(self, state: TorchEnvState) -> TorchEnvState:
        self.calls += 1
        rows = torch.arange(self.num_envs, device=self.device)
        return state.replace(
            obs={"obs": torch.full((self.num_envs, 3), float(self.calls), device=self.device)},
            reward=torch.full((self.num_envs,), float(self.calls), device=self.device),
            terminated=(rows + self.calls) % 2 == 0,
            truncated=torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device),
        )

    def reset_selection_blockers(self) -> list[str]:
        return []

    def reset(
        self, env_ids: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        # Manager-Based ``_reset`` re-selects the working state; that is what
        # rebinding ``self._state`` away from this step's object.
        self._activate_working_state(copy_outputs=False)
        return (
            {"obs": torch.full((self.num_envs, 3), -1.0, device=self.device)},
            {"row_metric": torch.arange(self.num_envs, dtype=torch.float32, device=self.device)},
        )


def test_eager_masked_autoreset_publishes_the_step_state() -> None:
    env = _OwnStateEnv()
    actions = torch.zeros((env.num_envs, 4))

    env.step(actions)
    second = env.step(actions)

    rows = torch.arange(env.num_envs)
    done = (rows + env.calls) % 2 == 0
    assert torch.equal(second.reward, torch.full((env.num_envs,), float(env.calls)))
    assert torch.equal(second.terminated, done)
    # Reset rows carry the reset observation; the other rows keep this step's.
    step_obs = torch.full((env.num_envs, 3), float(env.calls))
    expected_obs = torch.where(done[:, None], -1.0, step_obs)
    assert torch.equal(second.obs["obs"], expected_obs)
