"""Single-process dual-stream off-policy runner for GPU-resident and HOST_BRIDGE envs.

GPU-resident backends that implement :class:`CompiledRolloutEnv` with
``supports_device_graph_capture=True`` execute inside a single CUDA context
using two concurrent streams:

- ``rollout_stream`` runs one unified ``rollout_graph`` (branchless actor
  exploration -> pre-step FP16 replay write -> ``env.step_in_place()`` ->
  post-step FP16/FP32 replay write + device ``RewardNormalizer`` + device
  episode metrics + cursor advance).
- ``learner_stream`` concurrently runs one unified ``learner_graph`` (GPU
  Philox sampling excluding the active rollout write chunk -> direct gather ->
  whole-cycle critic/actor/temperature updates + device cosine LR schedule).

A lightweight ~5 us sync bridge on ``rollout_stream`` copies actor weights,
reward-normalizer scalars, and replay cursors when both streams are quiescent
at each step boundary, guaranteeing strict race freedom with zero per-step
host synchronization.

Environments without device graph capture (e.g., ``mujoco`` and ``motrix``
``HOST_BRIDGE`` backends) run through the same single-process runner without
CUDA graph capture or multiprocessing/IPC overhead.
"""

from __future__ import annotations

import gc
import math
import os
import statistics
import time
from collections import deque
from collections.abc import Callable, Collection
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, cast

import torch

from unilab.base.contracts.env import (
    EnvProtocol,
    get_backend_runtime_diagnostics,
)
from unilab.base.contracts.observations import get_obs_dims, split_obs_dict
from unilab.base.contracts.rollout import CompiledRolloutEnv, RolloutTensorBuffers
from unilab.rl.logging import OffPolicyLogger
from unilab.rl.logging.metric_schema import METRIC_SCHEMA_VERSION, normalize_metric_map
from unilab.rl.logging.runtime_manifest_schema import (
    RUNTIME_MANIFEST_SCHEMA_VERSION,
    validate_runtime_manifest,
)
from unilab.rl.runtime.device import device_runtime_capabilities, sync_device
from unilab.rl.runtime.offpolicy.direct_replay import (
    DeviceCollectorMetrics,
    DeviceRewardNormalizer,
    DirectDeviceReplay,
)
from unilab.rl.runtime.offpolicy.runner import (
    build_offpolicy_sample_info,
    compute_train_start_threshold,
)
from unilab.rl.runtime.seed import apply_worker_seed

if TYPE_CHECKING:
    from unilab.rl.runtime.distributed.sync import DpParameterSync


_ALGO_DISPLAY_NAMES = {
    "sac": "SAC",
    "flashsac": "FlashSAC",
}


def _algo_display_name(algo_type: str) -> str:
    return _ALGO_DISPLAY_NAMES.get(algo_type, algo_type.upper())


@contextmanager
def _suspend_gc() -> Iterator[None]:
    """Pause cyclic GC across CUDA graph capture so finalizers cannot invalidate it."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class _LegacyEnvRolloutAdapter:
    """Thin in-process adapter over a plain ``EnvProtocol`` for HOST_BRIDGE fallback."""

    def __init__(self, env: EnvProtocol, *, learner_device: torch.device) -> None:
        self.env = env
        self.learner_device = learner_device
        self.num_envs = int(env.num_envs)
        obs_dim, critic_obs_dim = get_obs_dims(dict(env.obs_groups_spec))
        action_shape = env.action_space.shape
        assert action_shape is not None
        action_dim = int(action_shape[0])
        self._has_asymmetric_critic = "critic" in env.obs_groups_spec

        # Keep buffers on learner_device so DirectDeviceReplay and actor stay unified.
        obs_actor = torch.zeros(
            (self.num_envs, obs_dim), dtype=torch.float32, device=learner_device
        )
        obs_critic = (
            torch.zeros((self.num_envs, critic_obs_dim), dtype=torch.float32, device=learner_device)
            if self._has_asymmetric_critic
            else obs_actor
        )
        next_obs_actor = torch.zeros_like(obs_actor)
        next_obs_critic = (
            torch.zeros_like(obs_critic) if self._has_asymmetric_critic else next_obs_actor
        )
        obs_groups: dict[str, torch.Tensor] = {"obs": obs_actor}
        next_obs_groups: dict[str, torch.Tensor] = {"obs": next_obs_actor}
        if self._has_asymmetric_critic:
            obs_groups["critic"] = obs_critic
            next_obs_groups["critic"] = next_obs_critic
        self.buffers = RolloutTensorBuffers(
            action=torch.zeros(
                (self.num_envs, action_dim), dtype=torch.float32, device=learner_device
            ),
            obs_actor=obs_actor,
            obs_critic=obs_critic,
            next_obs_actor=next_obs_actor,
            next_obs_critic=next_obs_critic,
            reward=torch.zeros((self.num_envs,), dtype=torch.float32, device=learner_device),
            terminated=torch.zeros((self.num_envs,), dtype=torch.bool, device=learner_device),
            truncated=torch.zeros((self.num_envs,), dtype=torch.bool, device=learner_device),
            done=torch.zeros((self.num_envs,), dtype=torch.bool, device=learner_device),
            finite_ok=torch.ones((1,), dtype=torch.bool, device=learner_device),
            obs_groups=obs_groups,
            next_obs_groups=next_obs_groups,
        )

    @torch.no_grad()
    def reset_in_place(self) -> None:
        """Reset the wrapped legacy environment and copy observations into fixed buffers."""
        state = self.env.init_state() if self.env.state is None else None
        if state is not None:
            obs_dict = state.obs
        else:
            obs_dict, _ = self.env.reset(None)
        obs_t, critic_t = split_obs_dict(obs_dict)
        self.buffers.obs_actor.copy_(obs_t.to(device=self.learner_device, dtype=torch.float32))
        if self._has_asymmetric_critic:
            self.buffers.obs_critic.copy_(
                critic_t.to(device=self.learner_device, dtype=torch.float32)
            )
        self.buffers.done.zero_()
        self.buffers.terminated.zero_()
        self.buffers.truncated.zero_()
        self.buffers.finite_ok.fill_(True)

    @torch.no_grad()
    def step_in_place(self) -> None:
        """Advance the wrapped legacy environment and patch terminal next observations."""
        env_device = self.env.device
        act = (
            self.buffers.action
            if self.buffers.action.device == env_device
            else self.buffers.action.to(device=env_device, dtype=torch.float32)
        )
        state = self.env.step(act)
        next_obs_t, next_critic_t = split_obs_dict(state.obs)
        next_obs_dev = next_obs_t.to(device=self.learner_device, dtype=torch.float32)
        term_dev = state.terminated.to(device=self.learner_device, dtype=torch.bool).reshape(-1)
        trunc_dev = state.truncated.to(device=self.learner_device, dtype=torch.bool).reshape(-1)
        done_dev = term_dev | trunc_dev
        rew_dev = state.reward.to(device=self.learner_device, dtype=torch.float32).reshape(-1)

        # Patch terminal pre-reset observations into next_obs_* when done.
        trans_next_obs = next_obs_dev
        if state.final_observation is not None and "obs" in state.final_observation:
            final_obs = state.final_observation["obs"].to(
                device=self.learner_device, dtype=torch.float32
            )
            trans_next_obs = torch.where(done_dev.unsqueeze(-1), final_obs, next_obs_dev)
        self.buffers.next_obs_actor.copy_(trans_next_obs)
        self.buffers.obs_actor.copy_(next_obs_dev)

        if self._has_asymmetric_critic:
            next_crit_dev = next_critic_t.to(device=self.learner_device, dtype=torch.float32)
            trans_next_crit = next_crit_dev
            if state.final_observation is not None and "critic" in state.final_observation:
                final_crit = state.final_observation["critic"].to(
                    device=self.learner_device, dtype=torch.float32
                )
                trans_next_crit = torch.where(done_dev.unsqueeze(-1), final_crit, next_crit_dev)
            self.buffers.next_obs_critic.copy_(trans_next_crit)
            self.buffers.obs_critic.copy_(next_crit_dev)

        self.buffers.reward.copy_(rew_dev)
        self.buffers.terminated.copy_(term_dev)
        self.buffers.truncated.copy_(trunc_dev)
        self.buffers.done.copy_(done_dev)


class ColocatedOffPolicyRunner:
    """Single-process dual-stream off-policy runner (CUDA Graph + HOST_BRIDGE fallback)."""

    def __init__(
        self,
        *,
        learner: Any,
        env: EnvProtocol,
        env_name: str,
        algo_type: str,
        num_envs: int,
        replay_buffer_n: int,
        batch_size: int,
        learning_starts: int = 0,
        updates_per_step: int = 4,
        policy_frequency: int = 2,
        target_frequency: int = 1,
        policy_before_critic: bool = False,
        env_steps_per_sync: int = 1,
        device: str = "cuda:0",
        sim_backend: str = "mjwarp",
        seed: int | None = None,
        dp_sync: DpParameterSync | None = None,
        log_interval: int = 1,
        collector_metrics_interval: int = 32,
        replay_storage_dtype: str = "float16",
        replay_decay_step: int = 0,
        replay_min_weight: float = 0.1,
        rollout_use_amp: bool = True,
        compile_rollout_actor: bool = False,
        queue_depth: int = 2,
        rollout_stream_priority: int = 0,
        learner_stream_priority: int = 0,
        nan_guard_cfg: Any | None = None,
        nan_guard_factory: Callable[..., Any] | None = None,
        tf32_matmul_policy: Any | None = None,
    ) -> None:
        if int(env_steps_per_sync) < 1:
            raise ValueError("env_steps_per_sync must be >= 1")
        self.learner = learner
        self.env = env
        self.env_name = str(env_name)
        self.algo_type = str(algo_type)
        self.num_envs = int(num_envs)
        self.replay_buffer_n = int(replay_buffer_n)
        self.batch_size = int(batch_size)
        self.learning_starts = max(int(learning_starts), 0)
        self.updates_per_step = int(updates_per_step)
        self.policy_frequency = max(int(policy_frequency), 1)
        self.target_frequency = max(int(target_frequency), 1)
        self.policy_before_critic = bool(policy_before_critic)
        self.env_steps_per_sync = int(env_steps_per_sync)
        self.device = torch.device(device)
        self.sim_backend = str(sim_backend)
        self.seed = 0 if seed is None else int(seed)
        self.dp_sync = dp_sync
        self.log_interval = max(1, int(log_interval))
        self.collector_metrics_interval = max(1, int(collector_metrics_interval))
        self.replay_storage_dtype = str(replay_storage_dtype)
        self.replay_decay_step = int(replay_decay_step)
        self.replay_min_weight = float(replay_min_weight)
        self.rollout_use_amp = bool(rollout_use_amp)
        self.compile_rollout_actor = bool(compile_rollout_actor)
        self.queue_depth = max(1, int(queue_depth))
        self.rollout_stream_priority = int(rollout_stream_priority)
        self.learner_stream_priority = int(learner_stream_priority)
        self.tf32_matmul_policy = tf32_matmul_policy

        self.train_start_threshold = compute_train_start_threshold(
            self.batch_size, self.learning_starts, self.num_envs
        )
        obs_dim, critic_obs_dim = get_obs_dims(dict(env.obs_groups_spec))
        action_shape = env.action_space.shape
        assert action_shape is not None
        self.obs_dim = int(obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_shape[0])
        self._has_asymmetric_critic = "critic" in env.obs_groups_spec

        if nan_guard_cfg is not None and getattr(nan_guard_cfg, "enabled", False):
            if nan_guard_factory is None:
                raise ValueError("collector diagnostics require an injected nan_guard_factory")
            if hasattr(self.env, "set_nan_guard"):
                self.env.set_nan_guard(
                    nan_guard_factory(
                        nan_guard_cfg,
                        num_envs=self.env.num_envs,
                        supports_state_playback=self.env.play_capabilities.supports_physics_state_playback,
                    )
                )

        # Attach DP gradient sync BEFORE checking learner.use_update_cycle so
        # dp_whole_cycle_cuda_graph=False cleanly disables dual-stream capture.
        self._attach_dp_gradient_sync()

        if isinstance(env, CompiledRolloutEnv):
            self._compiled_env: CompiledRolloutEnv | None = env
        else:
            if bool(getattr(env, "supports_device_graph_capture", False)):
                required_members = (
                    "rollout_buffers",
                    "supports_device_graph_capture",
                    "bind_step_capture",
                    "reset_in_place",
                    "step_in_place",
                    "graph_generators",
                    "on_graph_replay",
                )
                missing = [name for name in required_members if not hasattr(env, name)]
                raise TypeError(
                    f"{type(env).__name__} sets supports_device_graph_capture=True but does "
                    "not satisfy the full CompiledRolloutEnv protocol; missing: "
                    f"{', '.join(missing)}"
                )
            self._compiled_env = None
        self._use_dual_stream_graph = bool(
            self._compiled_env is not None
            and self._compiled_env.supports_device_graph_capture
            and self.device.type == "cuda"
            and bool(getattr(self.learner, "use_update_cycle", False))
            and callable(getattr(self.learner, "prepare_direct_update_cycle", None))
            and callable(getattr(self.learner.actor, "build_rollout_copy", None))
        )
        self._rollout_graph: torch.cuda.CUDAGraph | None = None
        self._active_logger: OffPolicyLogger | None = None
        self._closed = False
        self.last_run_summary: dict[str, Any] | None = None

        backend_diagnostics = get_backend_runtime_diagnostics(env)
        if backend_diagnostics is None:
            backend_diagnostics = {
                "available": False,
                "unavailable_reason": "env does not expose backend runtime diagnostics",
            }
        self.runtime_manifest: dict[str, Any] = {
            "schema_version": RUNTIME_MANIFEST_SCHEMA_VERSION,
            "execution_mode": (
                "single_process_dual_stream"
                if self._use_dual_stream_graph
                else "single_process_host_bridge"
            ),
            "rollout_cuda_graph": self._use_dual_stream_graph,
            "learner_direct_cuda_graph": bool(
                self.device.type == "cuda"
                and bool(getattr(self.learner, "use_update_cycle", False))
                and callable(getattr(self.learner, "prepare_direct_update_cycle", None))
            ),
            "inference_owner": "colocated_rollout_actor",
            "inference_ring_capacity": 1,
            "collector_metrics_interval": self.collector_metrics_interval,
            "collector_backend_device": (
                str(self.device)
                if self.device.type == "cuda" and self._use_dual_stream_graph
                else None
            ),
            "replay_storage_dtype": self.replay_storage_dtype,
            "inference_flight": {
                "queue_depth": 0,
                "publication_lag": 0,
                "max_in_flight": 0,
                "max_publication_lag": 0,
            },
            "replay_ingress": {
                "ingress_depth": 1,
                "ingress_slot_rows": self.num_envs,
                "published_sequence": 0,
                "release_sequence": 0,
                "occupancy": 0,
                "high_water_occupancy": 0,
                "backpressure_waits": 0,
                "backpressure_wait_s": 0.0,
                "early_returns": 0,
                "dropped_batches": 0,
                "closed_returns": 0,
                "stop_returns": 0,
            },
            "logger_owner_rank": 0,
            "logger_cross_rank_aggregation": self.dp_sync is not None,
            "device_runtime_capabilities": device_runtime_capabilities(str(self.device)).manifest(),
            "backend_diagnostics": dict(backend_diagnostics),
        }
        if self.dp_sync is not None:
            self.runtime_manifest["dp_sync"] = {
                "world_size": self.dp_sync.world_size,
                "backend": self.dp_sync.backend,
                "mode": "gradient_mean_per_optimizer_step",
            }

    def _attach_dp_gradient_sync(self) -> None:
        """Register DP gradient allreduce and CUDA graph lifecycle hooks on the learner."""
        if self.dp_sync is None:
            return
        setter = getattr(self.learner, "set_gradient_sync", None)
        if not callable(setter):
            raise TypeError(
                f"{type(self.learner).__name__} must implement set_gradient_sync() for DP"
            )
        setter(self.dp_sync.allreduce_gradients)
        graph_hooks = getattr(self.learner, "set_gradient_graph_hooks", None)
        if callable(graph_hooks):
            graph_hooks(
                begin_capture=partial(
                    self.dp_sync.begin_gradient_graph_capture,
                    enable_timing=False,
                ),
                end_capture=self.dp_sync.end_gradient_graph_capture,
                before_replay=self.dp_sync.record_gradient_graph_replay,
            )

    def _dp_init_broadcast(self) -> None:
        """Initialize the DP process group and broadcast initial rank-0 learner weights."""
        if self.dp_sync is None:
            return
        self.dp_sync.start()
        self.dp_sync.broadcast_from_rank0(self.learner.dp_initial_sync())

    def _save_checkpoint(
        self,
        *,
        log_dir: str,
        iteration: int,
        rollout_rn: DeviceRewardNormalizer | None,
        logger: OffPolicyLogger | None = None,
    ) -> str | None:
        """Save a canonical flat rank-0 learner checkpoint after syncing reward normalizer."""
        if self.dp_sync is not None and self.dp_sync.rank != 0:
            return None
        if rollout_rn is not None and getattr(self.learner, "reward_normalizer", None) is not None:
            rollout_rn.sync_full_to_learner(self.learner.reward_normalizer)
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"model_{iteration}.pt")
        torch.save(self.learner.get_state_dict(), path)
        if logger is not None:
            logger.log_save(path)
        return path

    def _load_resume_checkpoint(self, resume_checkpoint: str) -> int:
        """Restore learner state from a flat checkpoint and return the saved update count."""
        state = torch.load(resume_checkpoint, map_location=self.device, weights_only=False)
        if not isinstance(state, dict):
            raise TypeError("resume checkpoint must contain a learner state dictionary")
        try:
            update_count = int(state["update_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("resume checkpoint is missing a valid integer update_count") from exc
        if update_count < 0:
            raise ValueError(
                f"resume checkpoint update_count must be non-negative, got {update_count}"
            )
        self.learner.load_state_dict(state)
        return update_count

    def _build_logger(
        self,
        *,
        max_iterations: int,
        log_dir: str,
        logger_type: str,
    ) -> OffPolicyLogger:
        """Construct and initialize the off-policy training logger with runtime manifest."""
        effective_backend = (
            "no_print" if (self.dp_sync is not None and self.dp_sync.rank != 0) else logger_type
        )
        num_gpus = self.dp_sync.world_size if self.dp_sync is not None else 1
        logger = OffPolicyLogger(
            algo_name=_algo_display_name(self.algo_type),
            max_iterations=max_iterations,
            num_envs=self.num_envs * num_gpus,
            env_name=self.env_name,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_gpus=num_gpus,
            log_dir=log_dir,
            log_backend=effective_backend,
            log_interval=self.log_interval,
        )
        logger.update_runtime_manifest(dict(self.runtime_manifest))
        return logger

    def _active_obs_normalizer(self) -> Any | None:
        """Return the learner's active observation normalizer, or ``None`` if disabled."""
        norm = getattr(self.learner, "obs_normalizer", None)
        if norm is None or isinstance(norm, torch.nn.Identity):
            return None
        return norm

    def _check_rollout_finite(self, buf: RolloutTensorBuffers, *, context: str) -> None:
        """Verify rollout finiteness across all ranks before raising or logging."""
        local_ok = bool(buf.finite_ok.item())
        if self.dp_sync is None:
            if not local_ok:
                raise RuntimeError(f"Non-finite rollout state detected {context}")
            return
        all_true = getattr(self.dp_sync, "allreduce_all_true", None)
        if callable(all_true):
            all_ok = bool(all_true(local_ok))
        else:
            reduced = self.dp_sync.allreduce_statistics(
                total={"_finite_ok": 1.0 if local_ok else 0.0}
            )
            all_ok = reduced.get("_finite_ok", 0.0) >= float(self.dp_sync.world_size)
        if not all_ok:
            who = "this rank" if not local_ok else "a peer DP rank"
            raise RuntimeError(f"Non-finite rollout state detected {context} ({who})")

    def learn(
        self,
        max_iterations: int,
        save_interval: int = 500,
        log_dir: str = "logs",
        logger_type: str = "tensorboard",
        resume_checkpoint: str | None = None,
        *,
        checkpoint_iterations: Collection[int] = (),
        on_checkpoint: Callable[[int, str], bool] | None = None,
        should_stop: Callable[[int], bool] | None = None,
        start_collector_before_prepare: bool = False,
    ) -> None:
        """Run off-policy training to ``max_iterations`` in-process.

        Matches :meth:`DoubleBufferOffPolicyRunner.learn` signature, including
        ``should_stop`` and ``start_collector_before_prepare`` (accepted as a
        compatibility no-op since the env is already constructed in-process).
        """
        extra_checkpoint_iterations = frozenset(checkpoint_iterations)
        if self.dp_sync is not None and (
            extra_checkpoint_iterations
            or on_checkpoint is not None
            or should_stop is not None
            or start_collector_before_prepare
        ):
            raise ValueError(
                "checkpoint_iterations, on_checkpoint, should_stop and "
                "start_collector_before_prepare are not supported with dp_sync"
            )
        apply_worker_seed(self.seed, torch_runtime=True, cuda=self.device.type == "cuda")
        self._dp_init_broadcast()

        start_iteration = 1
        if resume_checkpoint is not None:
            resumed_iter = self._load_resume_checkpoint(resume_checkpoint)
            start_iteration = resumed_iter + 1
            if start_iteration > max_iterations + 1:
                raise ValueError(
                    "resume checkpoint is newer than max_iterations: "
                    f"next_iteration={start_iteration}, max_iterations={max_iterations}"
                )

        logger = self._build_logger(
            max_iterations=max_iterations,
            log_dir=log_dir,
            logger_type=logger_type,
        )
        self._active_logger = logger
        logger.start()

        replay_critic_dim = self.critic_obs_dim if self._has_asymmetric_critic else 0
        direct_replay = DirectDeviceReplay(
            num_chunks=self.replay_buffer_n,
            num_envs=self.num_envs,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            critic_dim=replay_critic_dim,
            device=self.device,
            storage_dtype=self.replay_storage_dtype,
            seed=self.seed + 17,
            decay_step=self.replay_decay_step,
            min_weight=self.replay_min_weight,
            exclude_chunks=self.env_steps_per_sync,
        )
        learner_rn = getattr(self.learner, "reward_normalizer", None)
        rollout_rn: DeviceRewardNormalizer | None = None
        if learner_rn is not None:
            rollout_rn = DeviceRewardNormalizer(
                num_envs=self.num_envs,
                gamma=float(learner_rn.gamma),
                g_max=float(learner_rn.g_max),
                device=self.device,
                eps=float(learner_rn.eps),
            )
            if resume_checkpoint is not None:
                rollout_rn.load_from_learner(learner_rn)

        device_metrics = DeviceCollectorMetrics(num_envs=self.num_envs, device=self.device)
        rollout_actor = (
            self.learner.actor.build_rollout_copy(compile_inference=self.compile_rollout_actor)
            if callable(getattr(self.learner.actor, "build_rollout_copy", None))
            else self.learner.actor
        )
        if callable(getattr(rollout_actor, "prepare_exploration_state", None)):
            rollout_actor.prepare_exploration_state(self.num_envs, device=self.device)
            rollout_actor.seed_exploration(self.seed + 31)

        train_start_wall = time.time()
        ckpt_path: str | None = None
        iteration = start_iteration - 1
        reward_window: deque[float] = deque(maxlen=10)
        ep_len_window: deque[float] = deque(maxlen=10)
        best_mean_reward: float | None = None
        last_mean_reward: float | None = None

        try:
            if self._use_dual_stream_graph:
                iteration, ckpt_path, last_mean_reward, best_mean_reward, train_start_wall = (
                    self._learn_dual_stream_cuda_graph(
                        max_iterations=max_iterations,
                        start_iteration=start_iteration,
                        save_interval=save_interval,
                        log_dir=log_dir,
                        logger=logger,
                        direct_replay=direct_replay,
                        rollout_actor=rollout_actor,
                        rollout_rn=rollout_rn,
                        device_metrics=device_metrics,
                        reward_window=reward_window,
                        ep_len_window=ep_len_window,
                        on_checkpoint=on_checkpoint,
                        should_stop=should_stop,
                        extra_checkpoint_iterations=extra_checkpoint_iterations,
                    )
                )
            else:
                iteration, ckpt_path, last_mean_reward, best_mean_reward, train_start_wall = (
                    self._learn_host_bridge(
                        max_iterations=max_iterations,
                        start_iteration=start_iteration,
                        save_interval=save_interval,
                        log_dir=log_dir,
                        logger=logger,
                        direct_replay=direct_replay,
                        rollout_actor=rollout_actor,
                        rollout_rn=rollout_rn,
                        device_metrics=device_metrics,
                        reward_window=reward_window,
                        ep_len_window=ep_len_window,
                        on_checkpoint=on_checkpoint,
                        should_stop=should_stop,
                        extra_checkpoint_iterations=extra_checkpoint_iterations,
                    )
                )

            final_iteration = iteration if start_iteration <= max_iterations else max_iterations
            final_ckpt_path = os.path.join(log_dir, f"model_{final_iteration}.pt")
            if ckpt_path != final_ckpt_path:
                saved = self._save_checkpoint(
                    log_dir=log_dir,
                    iteration=final_iteration,
                    rollout_rn=rollout_rn,
                    logger=logger,
                )
                if saved is not None:
                    ckpt_path = saved

            logger.finish()
            self.last_run_summary = self._make_summary(
                status="completed",
                iteration=final_iteration,
                logger=logger,
                final_reward=last_mean_reward,
                best_reward=best_mean_reward,
                ckpt_path=ckpt_path,
                train_start_wall=train_start_wall,
            )
            self._active_logger = None
        except BaseException:
            self.last_run_summary = {
                "status": "failed",
                "completed_iterations": iteration,
                "metric_schema_version": METRIC_SCHEMA_VERSION,
                "runtime_manifest": dict(self.runtime_manifest),
            }
            raise
        finally:
            self._release_graphs()

    def _learn_dual_stream_cuda_graph(
        self,
        *,
        max_iterations: int,
        start_iteration: int,
        save_interval: int,
        log_dir: str,
        logger: OffPolicyLogger,
        direct_replay: DirectDeviceReplay,
        rollout_actor: Any,
        rollout_rn: DeviceRewardNormalizer | None,
        device_metrics: DeviceCollectorMetrics,
        reward_window: deque[float],
        ep_len_window: deque[float],
        on_checkpoint: Callable[[int, str], bool] | None,
        should_stop: Callable[[int], bool] | None,
        extra_checkpoint_iterations: Collection[int],
    ) -> tuple[int, str | None, float | None, float | None, float]:
        """Run single-process concurrent dual-stream CUDA graph rollout and learning."""
        assert self._compiled_env is not None
        env = self._compiled_env
        buf = env.rollout_buffers
        learner_rn = getattr(self.learner, "reward_normalizer", None)
        obs_norm = self._active_obs_normalizer()

        rollout_obs_mean: torch.Tensor | None = None
        rollout_obs_denom: torch.Tensor | None = None
        rollout_norm_obs: torch.Tensor | None = None
        obs_norm_eps = 0.0
        if obs_norm is not None:
            norm_mean = getattr(obs_norm, "_mean", None)
            norm_std = getattr(obs_norm, "_std", None)
            if (
                not isinstance(norm_mean, torch.Tensor)
                or not isinstance(norm_std, torch.Tensor)
                or not hasattr(obs_norm, "eps")
            ):
                raise RuntimeError(
                    "Dual-stream CUDA graph rollout requires an EmpiricalNormalization-compatible "
                    f"obs_normalizer exposing (_mean, _std, eps), got {type(obs_norm).__name__}"
                )
            obs_norm_eps = float(obs_norm.eps)
            rollout_obs_mean = (
                norm_mean.detach().to(device=self.device, dtype=torch.float32).clone()
            )
            rollout_obs_denom = (
                norm_std.detach().to(device=self.device, dtype=torch.float32) + obs_norm_eps
            ).clone()
            rollout_norm_obs = torch.empty_like(buf.obs_actor)

        def sync_rollout_obs_norm() -> None:
            if (
                obs_norm is not None
                and rollout_obs_mean is not None
                and rollout_obs_denom is not None
            ):
                rollout_obs_mean.copy_(obs_norm._mean)
                torch.add(obs_norm._std, obs_norm_eps, out=rollout_obs_denom)

        rollout_stream = torch.cuda.Stream(
            device=self.device, priority=self.rollout_stream_priority
        )
        learner_stream = torch.cuda.Stream(
            device=self.device, priority=self.learner_stream_priority
        )

        # Warmup rollout ops on rollout_stream before CUDA graph capture.
        env.reset_in_place()
        rollout_actor.sync_rollout_actor_from(self.learner.actor)
        sync_rollout_obs_norm()
        rollout_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.device(self.device), torch.cuda.stream(rollout_stream):
            for _ in range(2):
                if rollout_norm_obs is not None:
                    assert rollout_obs_mean is not None and rollout_obs_denom is not None
                    torch.sub(buf.obs_actor, rollout_obs_mean, out=rollout_norm_obs)
                    rollout_norm_obs.div_(rollout_obs_denom)
                    actor_obs_in = rollout_norm_obs
                else:
                    actor_obs_in = buf.obs_actor
                rollout_actor.explore_in_place(
                    actor_obs_in,
                    buf.action,
                    dones=buf.done,
                    use_amp=self.rollout_use_amp,
                )
                direct_replay.write_pre_step(buf.obs_actor, buf.obs_critic, buf.action)
                env.step_in_place()
                direct_replay.write_post_step(
                    buf.reward,
                    buf.next_obs_actor,
                    buf.next_obs_critic,
                    buf.terminated,
                    buf.truncated,
                    buf.done,
                    reward_normalizer=rollout_rn,
                    metrics=device_metrics,
                )
        rollout_stream.synchronize()

        # Reset state cleanly before capture so step 0 starts fresh.
        env.reset_in_place()
        rollout_actor.reset_exploration_state()
        direct_replay.reset_cursors()
        if rollout_rn is not None:
            if learner_rn is not None and start_iteration > 1:
                rollout_rn.load_from_learner(learner_rn)
            else:
                rollout_rn.reset()
        device_metrics.reset()
        torch.cuda.synchronize(self.device)

        # Capture ONE unified rollout CUDA graph. Run cyclic GC before capture
        # and keep GC suspended across the capture window so finalizers cannot
        # issue capture-unsafe frees. ``bind_step_capture`` enters INSIDE
        # ``torch.cuda.graph`` with matching ``capture_error_mode="thread_local"``
        # so backend scopes (e.g. mjwarp) observe an active capture on ``rollout_stream``.
        gc.collect()
        rollout_graph = torch.cuda.CUDAGraph()
        for gen in env.graph_generators():
            rollout_graph.register_generator_state(gen)
        with (
            _suspend_gc(),
            torch.cuda.device(self.device),
            torch.cuda.graph(
                rollout_graph,
                stream=rollout_stream,
                capture_error_mode="thread_local",
            ),
            env.bind_step_capture(rollout_stream),
        ):
            if rollout_norm_obs is not None:
                assert rollout_obs_mean is not None and rollout_obs_denom is not None
                torch.sub(buf.obs_actor, rollout_obs_mean, out=rollout_norm_obs)
                rollout_norm_obs.div_(rollout_obs_denom)
                actor_obs_in = rollout_norm_obs
            else:
                actor_obs_in = buf.obs_actor
            rollout_actor.explore_in_place(
                actor_obs_in,
                buf.action,
                dones=buf.done,
                use_amp=self.rollout_use_amp,
            )
            direct_replay.write_pre_step(buf.obs_actor, buf.obs_critic, buf.action)
            env.step_in_place()
            direct_replay.write_post_step(
                buf.reward,
                buf.next_obs_actor,
                buf.next_obs_critic,
                buf.terminated,
                buf.truncated,
                buf.done,
                reward_normalizer=rollout_rn,
                metrics=device_metrics,
            )
        self._rollout_graph = rollout_graph

        # Warmup fill (learning_starts) before learner updates begin.
        required_chunks = max(
            1,
            math.ceil(self.train_start_threshold / max(self.num_envs, 1)),
        )
        with torch.cuda.device(self.device), torch.cuda.stream(rollout_stream):
            for _ in range(required_chunks):
                rollout_graph.replay()
                env.on_graph_replay()
            if rollout_rn is not None and learner_rn is not None:
                rollout_rn.sync_to_learner(learner_rn)
            direct_replay.snapshot_cursors_for_learner()
        rollout_stream.synchronize()

        self._check_rollout_finite(buf, context="during warmup fill")
        logger.log_buffer_fill(
            min(required_chunks * self.num_envs, direct_replay.capacity),
            self.train_start_threshold,
        )

        # Capture ONE unified learner CUDA graph on learner_stream (sampling + full update cycle).
        self.learner.prepare_direct_update_cycle(
            direct_replay,
            batch_size=self.batch_size,
            updates_per_step=self.updates_per_step,
            policy_frequency=self.policy_frequency,
            target_frequency=self.target_frequency,
            policy_before_critic=self.policy_before_critic,
            stream=learner_stream,
        )

        ring_size = max(self.queue_depth + 4, 8)
        sync_bridge_done = [torch.cuda.Event() for _ in range(ring_size)]
        rollout_done = [torch.cuda.Event() for _ in range(ring_size)]
        learner_done = [torch.cuda.Event() for _ in range(ring_size)]

        sync_interval = self.collector_metrics_interval
        train_start_wall = logger.start_training_timer()
        window_start_wall = time.perf_counter()
        window_iters = 0
        total_chunks_host = required_chunks
        ckpt_path: str | None = None
        last_mean_reward: float | None = None
        best_mean_reward: float | None = None
        iteration = start_iteration - 1

        for it in range(start_iteration, max_iterations + 1):
            iteration = it
            slot = it % ring_size
            prev_slot = (it - 1) % ring_size

            # 1) rollout_stream: wait for previous learner weights -> ~5 us sync bridge -> rollout_graph
            with torch.cuda.device(self.device), torch.cuda.stream(rollout_stream):
                if it > start_iteration:
                    learner_done[prev_slot].wait(rollout_stream)
                rollout_actor.sync_rollout_actor_from(self.learner.actor)
                sync_rollout_obs_norm()
                if rollout_rn is not None and learner_rn is not None:
                    rollout_rn.sync_to_learner(learner_rn)
                direct_replay.snapshot_cursors_for_learner()
                sync_bridge_done[slot].record(rollout_stream)
                for _ in range(self.env_steps_per_sync):
                    rollout_graph.replay()
                    env.on_graph_replay()
                rollout_done[slot].record(rollout_stream)

            # 2) learner_stream: runs 100% concurrently with rollout_graph!
            with torch.cuda.device(self.device), torch.cuda.stream(learner_stream):
                sync_bridge_done[slot].wait(learner_stream)
                self.learner.replay_direct_update_cycle()
                learner_done[slot].record(learner_stream)

            self.learner.update_count += 1
            total_chunks_host += self.env_steps_per_sync
            window_iters += 1

            is_log = (it % sync_interval == 0) or (it == max_iterations)
            is_ckpt = (save_interval > 0 and it % save_interval == 0) or (
                it in extra_checkpoint_iterations
            )
            stop_requested = False

            if is_log or is_ckpt:
                rollout_done[slot].synchronize()
                learner_done[slot].synchronize()
                self._check_rollout_finite(buf, context=f"at iteration {it}")

                now = time.perf_counter()
                avg_iter_time = (now - window_start_wall) / max(window_iters, 1)
                snap = device_metrics.drain_to_host()
                learner_metrics = self._read_learner_metrics()
                if snap.mean_return is not None:
                    reward_window.append(snap.mean_return)
                if snap.mean_episode_length is not None:
                    ep_len_window.append(snap.mean_episode_length)
                mean_ret = statistics.mean(reward_window) if reward_window else None
                mean_len = statistics.mean(ep_len_window) if ep_len_window else 0.0
                if mean_ret is not None:
                    last_mean_reward = float(mean_ret)
                    best_mean_reward = (
                        last_mean_reward
                        if best_mean_reward is None
                        else max(best_mean_reward, last_mean_reward)
                    )

                total_steps = total_chunks_host * self.num_envs
                buf_size = min(total_steps, direct_replay.capacity)
                self._emit_log_step(
                    logger=logger,
                    iteration=it,
                    total_steps=total_steps,
                    buf_size=buf_size,
                    metrics=learner_metrics,
                    return_mean=mean_ret,
                    mean_ep_length=mean_len,
                    timeout_rate=snap.timeout_rate,
                    iter_time=avg_iter_time,
                )

                if is_ckpt:
                    saved = self._save_checkpoint(
                        log_dir=log_dir,
                        iteration=it,
                        rollout_rn=rollout_rn,
                        logger=logger,
                    )
                    if saved is not None:
                        ckpt_path = saved
                        if on_checkpoint is not None:
                            stop_requested = bool(on_checkpoint(it, saved))
                window_start_wall = time.perf_counter()
                window_iters = 0
            elif it - start_iteration >= self.queue_depth:
                # Bound host dispatch depth without draining the GPU pipeline.
                rollout_done[(it - self.queue_depth) % ring_size].synchronize()

            if stop_requested or (should_stop is not None and bool(should_stop(it))):
                break

        rollout_stream.synchronize()
        learner_stream.synchronize()
        return iteration, ckpt_path, last_mean_reward, best_mean_reward, train_start_wall

    def _learn_host_bridge(
        self,
        *,
        max_iterations: int,
        start_iteration: int,
        save_interval: int,
        log_dir: str,
        logger: OffPolicyLogger,
        direct_replay: DirectDeviceReplay,
        rollout_actor: Any,
        rollout_rn: DeviceRewardNormalizer | None,
        device_metrics: DeviceCollectorMetrics,
        reward_window: deque[float],
        ep_len_window: deque[float],
        on_checkpoint: Callable[[int, str], bool] | None,
        should_stop: Callable[[int], bool] | None,
        extra_checkpoint_iterations: Collection[int],
    ) -> tuple[int, str | None, float | None, float | None, float]:
        """Clean single-process fallback for HOST_BRIDGE (mujoco/motrix) and non-graph envs."""
        learner_rn = getattr(self.learner, "reward_normalizer", None)
        obs_norm = self._active_obs_normalizer()
        if self._compiled_env is not None:
            stepper: Any = self._compiled_env
            buf = self._compiled_env.rollout_buffers
        else:
            stepper = _LegacyEnvRolloutAdapter(self.env, learner_device=self.device)
            buf = stepper.buffers

        stepper.reset_in_place()
        if rollout_actor is not self.learner.actor and callable(
            getattr(rollout_actor, "sync_rollout_actor_from", None)
        ):
            rollout_actor.sync_rollout_actor_from(self.learner.actor)

        def collect_one_step() -> None:
            obs_actor = (
                buf.obs_actor.to(self.device)
                if buf.obs_actor.device != self.device
                else buf.obs_actor
            )
            obs_critic = (
                buf.obs_critic.to(self.device)
                if buf.obs_critic.device != self.device
                else buf.obs_critic
            )
            actor_obs = obs_norm(obs_actor, update=False) if obs_norm is not None else obs_actor
            dones_dev = buf.done.to(self.device) if buf.done.device != self.device else buf.done
            if callable(getattr(rollout_actor, "explore_in_place", None)):
                act_dev = (
                    buf.action
                    if buf.action.device == self.device
                    else torch.empty(
                        (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
                    )
                )
                rollout_actor.explore_in_place(
                    actor_obs,
                    act_dev,
                    dones=dones_dev,
                    use_amp=self.rollout_use_amp and self.device.type == "cuda",
                )
                if act_dev is not buf.action:
                    buf.action.copy_(act_dev.to(buf.action.device))
            else:
                act_dev = rollout_actor.explore(actor_obs, dones=dones_dev, deterministic=False)
                buf.action.copy_(act_dev.to(buf.action.device))

            direct_replay.write_pre_step(obs_actor, obs_critic, act_dev)
            stepper.step_in_place()

            rew_dev = buf.reward.to(self.device) if buf.reward.device != self.device else buf.reward
            nobs_dev = (
                buf.next_obs_actor.to(self.device)
                if buf.next_obs_actor.device != self.device
                else buf.next_obs_actor
            )
            ncrit_dev = (
                buf.next_obs_critic.to(self.device)
                if buf.next_obs_critic.device != self.device
                else buf.next_obs_critic
            )
            term_dev = (
                buf.terminated.to(self.device)
                if buf.terminated.device != self.device
                else buf.terminated
            )
            trunc_dev = (
                buf.truncated.to(self.device)
                if buf.truncated.device != self.device
                else buf.truncated
            )
            done_dev = buf.done.to(self.device) if buf.done.device != self.device else buf.done
            direct_replay.write_post_step(
                rew_dev,
                nobs_dev,
                ncrit_dev,
                term_dev,
                trunc_dev,
                done_dev,
                reward_normalizer=rollout_rn,
                metrics=device_metrics,
            )

        required_chunks = max(
            1,
            math.ceil(self.train_start_threshold / max(self.num_envs, 1)),
        )
        for _ in range(required_chunks):
            collect_one_step()
        if rollout_rn is not None and learner_rn is not None:
            rollout_rn.sync_to_learner(learner_rn)
        direct_replay.snapshot_cursors_for_learner()
        self._check_rollout_finite(buf, context="during warmup fill")

        use_direct_graph = bool(
            self.device.type == "cuda"
            and bool(getattr(self.learner, "use_update_cycle", False))
            and callable(getattr(self.learner, "prepare_direct_update_cycle", None))
        )
        eager_batch: dict[str, torch.Tensor] | None = None
        if use_direct_graph:
            self.learner.prepare_direct_update_cycle(
                direct_replay,
                batch_size=self.batch_size,
                updates_per_step=self.updates_per_step,
                policy_frequency=self.policy_frequency,
                target_frequency=self.target_frequency,
                policy_before_critic=self.policy_before_critic,
            )
        else:
            eager_batch = direct_replay.allocate_batch_buffers(
                self.batch_size * self.updates_per_step
            )

        train_start_wall = logger.start_training_timer()
        window_start_wall = time.perf_counter()
        window_iters = 0
        total_chunks_host = required_chunks
        ckpt_path: str | None = None
        last_mean_reward: float | None = None
        best_mean_reward: float | None = None
        iteration = start_iteration - 1
        sync_interval = self.collector_metrics_interval

        for it in range(start_iteration, max_iterations + 1):
            iteration = it
            if rollout_actor is not self.learner.actor and callable(
                getattr(rollout_actor, "sync_rollout_actor_from", None)
            ):
                rollout_actor.sync_rollout_actor_from(self.learner.actor)
            for _ in range(self.env_steps_per_sync):
                collect_one_step()
            if rollout_rn is not None and learner_rn is not None:
                rollout_rn.sync_to_learner(learner_rn)
            direct_replay.snapshot_cursors_for_learner()

            if use_direct_graph:
                self.learner.replay_direct_update_cycle()
                learner_metrics: dict[str, float] = {}
            else:
                assert eager_batch is not None
                direct_replay.sample_into(eager_batch)
                learner_metrics = self._run_eager_learner_cycle(eager_batch)

            self.learner.update_count += 1
            total_chunks_host += self.env_steps_per_sync
            window_iters += 1

            is_log = (it % sync_interval == 0) or (it == max_iterations)
            is_ckpt = (save_interval > 0 and it % save_interval == 0) or (
                it in extra_checkpoint_iterations
            )
            stop_requested = False
            if is_log or is_ckpt:
                if self.device.type == "cuda":
                    sync_device(self.device)
                if use_direct_graph:
                    learner_metrics = self._read_learner_metrics()
                self._check_rollout_finite(buf, context=f"at iteration {it}")
                now = time.perf_counter()
                avg_iter_time = (now - window_start_wall) / max(window_iters, 1)
                snap = device_metrics.drain_to_host()
                if snap.mean_return is not None:
                    reward_window.append(snap.mean_return)
                if snap.mean_episode_length is not None:
                    ep_len_window.append(snap.mean_episode_length)
                mean_ret = statistics.mean(reward_window) if reward_window else None
                mean_len = statistics.mean(ep_len_window) if ep_len_window else 0.0
                if mean_ret is not None:
                    last_mean_reward = float(mean_ret)
                    best_mean_reward = (
                        last_mean_reward
                        if best_mean_reward is None
                        else max(best_mean_reward, last_mean_reward)
                    )
                total_steps = total_chunks_host * self.num_envs
                buf_size = min(total_steps, direct_replay.capacity)
                self._emit_log_step(
                    logger=logger,
                    iteration=it,
                    total_steps=total_steps,
                    buf_size=buf_size,
                    metrics=learner_metrics,
                    return_mean=mean_ret,
                    mean_ep_length=mean_len,
                    timeout_rate=snap.timeout_rate,
                    iter_time=avg_iter_time,
                )
                if is_ckpt:
                    saved = self._save_checkpoint(
                        log_dir=log_dir,
                        iteration=it,
                        rollout_rn=rollout_rn,
                        logger=logger,
                    )
                    if saved is not None:
                        ckpt_path = saved
                        if on_checkpoint is not None:
                            stop_requested = bool(on_checkpoint(it, saved))
                window_start_wall = time.perf_counter()
                window_iters = 0
            if stop_requested or (should_stop is not None and bool(should_stop(it))):
                break

        return iteration, ckpt_path, last_mean_reward, best_mean_reward, train_start_wall

    def _run_eager_learner_cycle(self, large_batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Execute one learner update cycle eagerly without CUDA graph capture."""
        metrics: dict[str, float] = {}
        for update_idx in range(self.updates_per_step):
            s = update_idx * self.batch_size
            e = s + self.batch_size
            batch = {k: v[s:e] for k, v in large_batch.items()}
            do_actor = update_idx % self.policy_frequency == 0
            read_now = update_idx == self.updates_per_step - 1
            if self.policy_before_critic and do_actor:
                metrics.update(self.learner.update_actor(batch, read_metrics=read_now))
            metrics.update(self.learner.update_critic(batch, read_metrics=read_now))
            if not self.policy_before_critic and do_actor:
                metrics.update(self.learner.update_actor(batch, read_metrics=read_now))
            if update_idx % self.target_frequency == 0:
                self.learner.soft_update_target()
        deferred_actor = getattr(self.learner, "read_deferred_actor_metrics", None)
        if callable(deferred_actor):
            metrics.update(cast(dict[str, float], deferred_actor()))
        return metrics

    def _read_learner_metrics(self) -> dict[str, float]:
        """Drain deferred learner cycle metric tensors to host floats."""
        reader = getattr(self.learner, "read_deferred_cycle_metrics", None)
        if callable(reader):
            return cast(dict[str, float], reader())
        return {}

    def _emit_log_step(
        self,
        *,
        logger: OffPolicyLogger,
        iteration: int,
        total_steps: int,
        buf_size: int,
        metrics: dict[str, float],
        return_mean: float | None,
        mean_ep_length: float,
        timeout_rate: float | None,
        iter_time: float,
    ) -> None:
        """Aggregate optional DP statistics and emit one training log record."""
        normalized = normalize_metric_map(metrics)
        throughput_steps = self.num_envs * self.env_steps_per_sync
        sample_info = build_offpolicy_sample_info(
            replay_batch_size_per_rank=self.batch_size,
            updates_per_step=self.updates_per_step,
        )
        if self.dp_sync is not None:
            mean_fields: dict[str, float] = {f"m::{k}": float(v) for k, v in normalized.items()}
            mean_fields["iter_time"] = float(iter_time)
            if return_mean is not None:
                mean_fields["return_mean"] = float(return_mean)
            if mean_ep_length > 0.0:
                mean_fields["mean_ep_length"] = float(mean_ep_length)
            if timeout_rate is not None:
                mean_fields["timeout_rate"] = float(timeout_rate)
            total_fields = {
                "total_steps": float(total_steps),
                "buf_size": float(buf_size),
                "throughput_steps": float(throughput_steps),
                "effective_batch_size": float(sample_info["effective_batch_size"]),
                "learner_replay_rows_per_iter": float(sample_info["learner_replay_rows_per_iter"]),
            }
            reduced = self.dp_sync.allreduce_statistics(mean=mean_fields, total=total_fields)
            normalized = {k[3:]: v for k, v in reduced.items() if k.startswith("m::")}
            iter_time = reduced.get("iter_time", iter_time)
            return_mean = reduced.get("return_mean")
            mean_ep_length = reduced.get("mean_ep_length", 0.0)
            timeout_rate = reduced.get("timeout_rate")
            total_steps = int(round(reduced.get("total_steps", float(total_steps))))
            buf_size = int(round(reduced.get("buf_size", float(buf_size))))
            throughput_steps = int(round(reduced.get("throughput_steps", float(throughput_steps))))
            sample_info["effective_batch_size"] = int(
                round(
                    reduced.get("effective_batch_size", float(sample_info["effective_batch_size"]))
                )
            )
            sample_info["learner_replay_rows_per_iter"] = int(
                round(
                    reduced.get(
                        "learner_replay_rows_per_iter",
                        float(sample_info["learner_replay_rows_per_iter"]),
                    )
                )
            )

        logger.log_collector(total_steps, buf_size)
        if mean_ep_length > 0.0:
            logger._mean_ep_length = float(mean_ep_length)
        if timeout_rate is not None:
            logger.update_timeout_rate(timeout_rate)
        logger.log_step(
            iteration=iteration,
            metrics=normalized,
            return_mean_ep100=return_mean,
            iteration_time=iter_time,
            extra_info={
                "throughput_steps": throughput_steps,
                **sample_info,
            },
        )

    @staticmethod
    def _make_summary(
        *,
        status: str,
        iteration: int,
        logger: OffPolicyLogger,
        final_reward: float | None,
        best_reward: float | None,
        ckpt_path: str | None,
        train_start_wall: float,
    ) -> dict[str, Any]:
        """Build and validate the structured final training summary payload."""
        summary: dict[str, Any] = {
            "status": status,
            "completed_iterations": iteration,
            "total_env_steps": int(logger._total_steps),
            "final_mean_reward": final_reward,
            "best_mean_reward": best_reward,
            "mean_episode_length": float(logger._mean_ep_length),
            "last_checkpoint": ckpt_path,
            "trace_path": None,
            "training_wall_time_sec": time.time() - train_start_wall,
            "metric_schema_version": METRIC_SCHEMA_VERSION,
            "runtime_manifest": dict(getattr(logger, "_runtime_manifest", {})),
            "final_env_steps_per_sec": logger._get_iter_env_steps_per_sec(),
            "tail_env_steps_per_sec": logger._get_tail_env_steps_per_sec(),
            "tail_iteration_count": len(getattr(logger, "_tail_iteration_times", ())),
            "tail_window_iterations": getattr(logger, "tail_window_iterations", 0),
            "final_learner_replay_rows_per_sec": logger._get_learner_replay_rows_per_sec(),
            "final_cycle_wall_ms": logger._get_iter_wall_time() * 1000.0,
        }
        validate_runtime_manifest(summary["runtime_manifest"], completed=status == "completed")
        return summary

    def _release_graphs(self) -> None:
        """Release captured rollout and learner CUDA graphs cleanly."""
        self._rollout_graph = None
        release = getattr(self.learner, "release_cuda_graphs", None)
        if callable(release):
            release()

    def close(self) -> None:
        """Release CUDA graphs, close DP process group, close env and logger."""
        if self._closed:
            return
        self._closed = True
        try:
            self._release_graphs()
        finally:
            if self.dp_sync is not None:
                try:
                    self.dp_sync.close()
                except Exception:
                    pass
            try:
                self.env.close()
            except Exception:
                pass
            if self._active_logger is not None:
                try:
                    self._active_logger.close()
                finally:
                    self._active_logger = None


__all__ = ["ColocatedOffPolicyRunner"]
