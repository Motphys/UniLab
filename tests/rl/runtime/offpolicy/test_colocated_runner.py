"""Unit tests for single-process dual-stream and HOST_BRIDGE ColocatedOffPolicyRunner."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

from unilab.base.contracts.rollout import CompiledRolloutEnv, RolloutTensorBuffers
from unilab.rl.algos.flash_sac.learner import FlashSACLearner
from unilab.rl.runtime.offpolicy.colocated_runner import ColocatedOffPolicyRunner


@dataclass
class _DummySpace:
    shape: tuple[int, ...]


@dataclass
class _DummyPlayCaps:
    supports_physics_state_playback: bool = False


@dataclass
class _DummyState:
    obs: dict[str, torch.Tensor]
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    info: dict[str, Any]
    final_observation: dict[str, torch.Tensor] | None = None


class _FakeCompiledEnv:
    """Fake GPU/CPU CompiledRolloutEnv supporting fixed-address CUDA graph capture."""

    def __init__(
        self,
        *,
        num_envs: int = 16,
        obs_dim: int = 6,
        critic_dim: int = 10,
        act_dim: int = 3,
        device: str = "cpu",
        graph_capable: bool = False,
        fail_finite_at_step: int | None = None,
    ) -> None:
        self._num_envs = num_envs
        self._device = torch.device(device)
        self._graph_capable = bool(graph_capable and self._device.type == "cuda")
        self._fail_finite_at_step = fail_finite_at_step
        self.obs_groups_spec = {"obs": obs_dim, "critic": critic_dim}
        self.observation_space = _DummySpace((obs_dim,))
        self.action_space = _DummySpace((act_dim,))
        self.play_capabilities = _DummyPlayCaps()
        self.cfg = None
        self.state = None
        self.closed = False

        obs_actor = torch.zeros(num_envs, obs_dim, device=self._device)
        obs_critic = torch.zeros(num_envs, critic_dim, device=self._device)
        next_obs_actor = torch.zeros(num_envs, obs_dim, device=self._device)
        next_obs_critic = torch.zeros(num_envs, critic_dim, device=self._device)
        self._step_counter = torch.zeros(1, dtype=torch.int64, device=self._device)
        self._rng = (
            torch.Generator(device=self._device).manual_seed(1234)
            if self._device.type == "cuda"
            else None
        )
        self.replay_hook_count = 0
        self._last_noise_sample = torch.zeros(num_envs, device=self._device)
        self._buffers = RolloutTensorBuffers(
            action=torch.zeros(num_envs, act_dim, device=self._device),
            obs_actor=obs_actor,
            obs_critic=obs_critic,
            next_obs_actor=next_obs_actor,
            next_obs_critic=next_obs_critic,
            reward=torch.zeros(num_envs, device=self._device),
            terminated=torch.zeros(num_envs, dtype=torch.bool, device=self._device),
            truncated=torch.zeros(num_envs, dtype=torch.bool, device=self._device),
            done=torch.zeros(num_envs, dtype=torch.bool, device=self._device),
            finite_ok=torch.ones(1, dtype=torch.bool, device=self._device),
            obs_groups={"obs": obs_actor, "critic": obs_critic},
            next_obs_groups={"obs": next_obs_actor, "critic": next_obs_critic},
        )

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def rollout_buffers(self) -> RolloutTensorBuffers:
        return self._buffers

    @property
    def supports_device_graph_capture(self) -> bool:
        return self._graph_capable

    def bind_step_capture(self, stream: torch.cuda.Stream) -> AbstractContextManager[None]:
        del stream
        return nullcontext()

    def reset_in_place(self) -> None:
        self._step_counter.zero_()
        self._buffers.obs_actor.zero_()
        self._buffers.obs_critic.zero_()
        self._buffers.next_obs_actor.zero_()
        self._buffers.next_obs_critic.zero_()
        self._buffers.reward.zero_()
        self._buffers.terminated.zero_()
        self._buffers.truncated.zero_()
        self._buffers.done.zero_()
        self._buffers.finite_ok.fill_(True)

    def step_in_place(self) -> None:
        b = self._buffers
        self._step_counter.add_(1)
        # Deterministic graph-capturable dynamics using action input + registered RNG.
        delta = b.action.sum(dim=-1, keepdim=True) * 0.05 + 0.1
        if self._rng is not None:
            noise = torch.randn(self._num_envs, device=self._device, generator=self._rng)
            self._last_noise_sample.copy_(noise)
            delta = delta + noise.unsqueeze(-1) * 1e-3
        b.next_obs_actor.copy_(b.obs_actor + delta)
        b.next_obs_critic.copy_(b.obs_critic + delta)
        b.reward.copy_(1.0 - b.action.pow(2).mean(dim=-1))
        is_trunc = (self._step_counter % 4 == 0).expand(self._num_envs)
        b.terminated.zero_()
        b.truncated.copy_(is_trunc)
        b.done.copy_(is_trunc)
        # Autoreset post-reset obs_actor / obs_critic
        reset_mask = b.done.unsqueeze(-1)
        b.obs_actor.copy_(
            torch.where(reset_mask, torch.zeros_like(b.next_obs_actor), b.next_obs_actor)
        )
        b.obs_critic.copy_(
            torch.where(reset_mask, torch.zeros_like(b.next_obs_critic), b.next_obs_critic)
        )
        if self._fail_finite_at_step is not None:
            bad = self._step_counter >= self._fail_finite_at_step
            b.finite_ok.copy_(b.finite_ok & (~bad))

    def graph_generators(self) -> tuple[torch.Generator, ...]:
        return (self._rng,) if self._rng is not None else ()

    def on_graph_replay(self) -> None:
        self.replay_hook_count += 1

    def init_state(self) -> Any:
        self.reset_in_place()
        return _DummyState(
            obs=self._buffers.obs_groups,
            reward=self._buffers.reward,
            terminated=self._buffers.terminated,
            truncated=self._buffers.truncated,
            info={},
        )

    def step(self, actions: torch.Tensor) -> Any:
        self._buffers.action.copy_(actions)
        self.step_in_place()
        return _DummyState(
            obs=self._buffers.obs_groups,
            reward=self._buffers.reward,
            terminated=self._buffers.terminated,
            truncated=self._buffers.truncated,
            info={},
        )

    def reset(self, env_ids: torch.Tensor | None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        del env_ids
        self.reset_in_place()
        return self._buffers.obs_groups, {}

    def set_nan_guard(self, guard: Any) -> None:
        del guard

    def close(self) -> None:
        self.closed = True


class _FakeLegacyHostBridgeEnv:
    """Plain CPU EnvProtocol without CompiledRolloutEnv (tests HOST_BRIDGE adapter)."""

    def __init__(self, num_envs: int = 8, obs_dim: int = 6, act_dim: int = 3) -> None:
        self._num_envs = num_envs
        self._obs_dim = obs_dim
        self._act_dim = act_dim
        self.obs_groups_spec = {"obs": obs_dim}
        self.observation_space = _DummySpace((obs_dim,))
        self.action_space = _DummySpace((act_dim,))
        self.play_capabilities = _DummyPlayCaps()
        self.cfg = None
        self.state: _DummyState | None = None
        self._step = 0
        self.closed = False

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def init_state(self) -> _DummyState:
        self._step = 0
        self.state = _DummyState(
            obs={"obs": torch.zeros(self._num_envs, self._obs_dim)},
            reward=torch.zeros(self._num_envs),
            terminated=torch.zeros(self._num_envs, dtype=torch.bool),
            truncated=torch.zeros(self._num_envs, dtype=torch.bool),
            info={},
        )
        return self.state

    def step(self, actions: torch.Tensor) -> _DummyState:
        self._step += 1
        assert self.state is not None
        next_obs = self.state.obs["obs"] + actions.mean(dim=-1, keepdim=True) * 0.1 + 0.1
        trunc = torch.full((self._num_envs,), self._step % 3 == 0, dtype=torch.bool)
        term = torch.zeros(self._num_envs, dtype=torch.bool)
        final_obs = {"obs": next_obs.clone()} if bool(trunc.any()) else None
        post_obs = torch.zeros_like(next_obs) if bool(trunc.any()) else next_obs
        self.state = _DummyState(
            obs={"obs": post_obs},
            reward=torch.ones(self._num_envs),
            terminated=term,
            truncated=trunc,
            info={},
            final_observation=final_obs,
        )
        return self.state

    def reset(self, env_ids: torch.Tensor | None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        del env_ids
        st = self.init_state()
        return st.obs, {}

    def set_nan_guard(self, guard: Any) -> None:
        del guard

    def close(self) -> None:
        self.closed = True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA dual-stream graph test")
def test_colocated_runner_dual_stream_cuda_graph_end_to_end(tmp_path: Path) -> None:
    env = _FakeCompiledEnv(
        num_envs=16, obs_dim=6, critic_dim=10, act_dim=3, device="cuda:0", graph_capable=True
    )
    assert isinstance(env, CompiledRolloutEnv)
    learner = FlashSACLearner(
        obs_dim=6,
        action_dim=3,
        critic_obs_dim=10,
        device="cuda:0",
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=11,
        use_amp=True,
        use_compile=True,
        compile_full_objectives=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    runner = ColocatedOffPolicyRunner(
        learner=learner,
        env=env,
        env_name="DummyCompiled",
        algo_type="flashsac",
        num_envs=16,
        replay_buffer_n=16,
        batch_size=16,
        learning_starts=4,
        updates_per_step=2,
        policy_frequency=2,
        device="cuda:0",
        sim_backend="mjwarp",
        seed=7,
        collector_metrics_interval=4,
        replay_storage_dtype="float16",
    )
    assert runner.runtime_manifest["execution_mode"] == "single_process_dual_stream"
    assert runner.runtime_manifest["rollout_cuda_graph"] is True

    log_dir = str(tmp_path / "run_dual")
    try:
        runner.learn(max_iterations=10, save_interval=5, log_dir=log_dir, logger_type="none")
        summary = runner.last_run_summary
        assert summary is not None
        assert summary["status"] == "completed"
        assert summary["completed_iterations"] == 10
        assert summary["total_env_steps"] == (4 + 10) * 16
        assert summary["last_checkpoint"] is not None
        ckpt_file = Path(summary["last_checkpoint"])
        assert ckpt_file.is_file()
        # P0-1: Checkpoint must be canonical flat learner state dict compatible with weights_only=True.
        loaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        assert isinstance(loaded, dict)
        assert "learner" not in loaded
        for key in ("actor", "actor_semantics", "reward_normalizer", "update_count"):
            assert key in loaded
        assert loaded["update_count"] == 10
        # P0-3: on_graph_replay runs after every warmup and training rollout_graph.replay().
        assert env.replay_hook_count == 4 + 10
        assert summary["final_mean_reward"] is not None
        assert learner.reward_normalizer is not None
        assert learner.reward_normalizer.rms.count.item() > 1.0
    finally:
        runner.close()
    assert env.closed is True
    assert runner._rollout_graph is None
    assert learner._direct_cycle_graph is None


def test_colocated_runner_dp_order_disables_dual_stream_and_guards_hooks(tmp_path: Path) -> None:
    """P0-2 & P1-1: attach DP sync before graph decision, guard hooks, and silence non-rank-0."""

    class _FakeDpSync:
        def __init__(self, rank: int = 1, world_size: int = 2) -> None:
            self.rank = rank
            self.world_size = world_size
            self.backend = "gloo"
            self.closed = False

        def start(self) -> None:
            return None

        def broadcast_from_rank0(self, _tensors: Any) -> None:
            return None

        def allreduce_gradients(self, _params: Any) -> None:
            return None

        def begin_gradient_graph_capture(self, *, enable_timing: bool = False) -> None:
            del enable_timing

        def end_gradient_graph_capture(self) -> None:
            return None

        def record_gradient_graph_replay(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = _FakeCompiledEnv(
        num_envs=8,
        obs_dim=6,
        critic_dim=10,
        act_dim=3,
        device=device,
        graph_capable=(device == "cuda:0"),
    )
    learner = FlashSACLearner(
        obs_dim=6,
        action_dim=3,
        critic_obs_dim=10,
        device=device,
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=7,
        use_compile=(device == "cuda:0"),
        use_whole_cycle_cuda_graph=(device == "cuda:0"),
        dp_whole_cycle_cuda_graph=False,
    )
    dp_sync = _FakeDpSync(rank=1, world_size=2)
    runner = ColocatedOffPolicyRunner(
        learner=learner,
        env=env,
        env_name="DummyDp",
        algo_type="flashsac",
        num_envs=8,
        replay_buffer_n=12,
        batch_size=8,
        learning_starts=2,
        updates_per_step=1,
        policy_frequency=1,
        device=device,
        sim_backend="mjwarp",
        dp_sync=dp_sync,  # type: ignore[arg-type]
    )
    try:
        # P0-2: dp_whole_cycle_cuda_graph=False must disable dual-stream graph before manifest/init.
        assert runner._use_dual_stream_graph is False
        assert runner.runtime_manifest["execution_mode"] == "single_process_host_bridge"
        assert runner.runtime_manifest["rollout_cuda_graph"] is False

        # P1-1: non-primary DP rank uses "no_print" logger backend (no competing Rich Live panel).
        logger = runner._build_logger(
            max_iterations=2, log_dir=str(tmp_path), logger_type="tensorboard"
        )
        assert logger._no_print is True
        assert logger._log_backend == "none"

        # P1-1: checkpoint hooks with dp_sync must fail closed before training starts.
        with pytest.raises(ValueError, match="not supported with dp_sync"):
            runner.learn(
                max_iterations=2,
                log_dir=str(tmp_path),
                checkpoint_iterations=(1,),
            )
        with pytest.raises(ValueError, match="not supported with dp_sync"):
            runner.learn(
                max_iterations=2,
                log_dir=str(tmp_path),
                on_checkpoint=lambda _it, _path: True,
            )
    finally:
        runner.close()
    assert dp_sync.closed is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA dual-stream finite check test")
def test_colocated_runner_fails_closed_on_nonfinite_rollout(tmp_path: Path) -> None:
    env = _FakeCompiledEnv(
        num_envs=16,
        obs_dim=6,
        critic_dim=10,
        act_dim=3,
        device="cuda:0",
        graph_capable=True,
        fail_finite_at_step=7,
    )
    learner = FlashSACLearner(
        obs_dim=6,
        action_dim=3,
        critic_obs_dim=10,
        device="cuda:0",
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=11,
        use_amp=True,
        use_compile=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    runner = ColocatedOffPolicyRunner(
        learner=learner,
        env=env,
        env_name="DummyFail",
        algo_type="flashsac",
        num_envs=16,
        replay_buffer_n=16,
        batch_size=16,
        learning_starts=4,
        updates_per_step=2,
        policy_frequency=2,
        device="cuda:0",
        sim_backend="mjwarp",
        seed=3,
        collector_metrics_interval=4,
    )
    try:
        with pytest.raises(RuntimeError, match="Non-finite rollout state"):
            runner.learn(
                max_iterations=8, save_interval=0, log_dir=str(tmp_path), logger_type="none"
            )
    finally:
        runner.close()


def test_colocated_runner_host_bridge_legacy_env(tmp_path: Path) -> None:
    env = _FakeLegacyHostBridgeEnv(num_envs=8, obs_dim=6, act_dim=3)
    learner = FlashSACLearner(
        obs_dim=6,
        action_dim=3,
        critic_obs_dim=6,
        device="cpu",
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=7,
        use_compile=False,
    )
    runner = ColocatedOffPolicyRunner(
        learner=learner,
        env=env,
        env_name="DummyHostBridge",
        algo_type="flashsac",
        num_envs=8,
        replay_buffer_n=12,
        batch_size=8,
        learning_starts=2,
        updates_per_step=2,
        policy_frequency=2,
        device="cpu",
        sim_backend="mujoco",
        seed=5,
        collector_metrics_interval=2,
        replay_storage_dtype="float32",
    )
    assert runner.runtime_manifest["execution_mode"] == "single_process_host_bridge"
    try:
        runner.learn(
            max_iterations=6, save_interval=6, log_dir=str(tmp_path / "hb"), logger_type="none"
        )
        summary = runner.last_run_summary
        assert summary is not None
        assert summary["status"] == "completed"
        assert summary["completed_iterations"] == 6
        assert summary["final_mean_reward"] == pytest.approx(3.0)
        # Verify canonical flat checkpoint format and resume round-trip on CPU HOST_BRIDGE too.
        ckpt_path = summary["last_checkpoint"]
        assert ckpt_path is not None
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        for key in ("actor", "actor_semantics", "reward_normalizer", "update_count"):
            assert key in loaded
        assert loaded["update_count"] == 6
        runner.learn(
            max_iterations=8,
            save_interval=8,
            log_dir=str(tmp_path / "hb_resume"),
            logger_type="none",
            resume_checkpoint=ckpt_path,
        )
        assert runner.last_run_summary is not None
        assert runner.last_run_summary["completed_iterations"] == 8
    finally:
        runner.close()
    assert env.closed is True
