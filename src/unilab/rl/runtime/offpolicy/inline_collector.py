"""Caller-thread collector used by the dual-stream off-policy runner."""

from __future__ import annotations

import queue
import time
from collections import defaultdict, deque
from typing import Any

import torch

from unilab.base.contracts.observations import split_obs_dict
from unilab.rl.runtime.offpolicy.metrics import CollectorMetrics, MetricFlush
from unilab.rl.runtime.offpolicy.worker import (
    COLLECTOR_TIMING_KEYS,
    _inference_flight_metrics,
    _merge_reward_component_means,
    timeout_bootstrap_mask,
)
from unilab.rl.runtime.seed import apply_worker_seed


class InlineCollector:
    """Execute inference handoff, one environment step, and replay publication inline."""

    def __init__(
        self,
        *,
        env,
        num_envs: int,
        replay_buffer,
        inference_slot,
        algo_type: str,
        metrics_queue,
        inference_epoch: int,
        collector_metrics_interval: int,
        seed: int | None,
        stop_event,
    ) -> None:
        """Bind one initialized environment to its inference and replay owners."""
        self.env = env
        self.num_envs = int(num_envs)
        self.replay_buffer = replay_buffer
        self.inference_slot = inference_slot
        self.algo_type = algo_type
        self.metrics_queue = metrics_queue
        self.inference_epoch = int(inference_epoch)
        self.stop_event = stop_event
        apply_worker_seed(seed, torch_runtime=False, cuda=False)
        state = env.state
        if state is None:
            raise RuntimeError("inline collector requires an initialized environment state")
        self.obs_t, self.critic_t = split_obs_dict(state.obs)
        if self.obs_t is None or self.critic_t is None:
            raise TypeError("inline collector requires actor and critic tensor observations")
        self.prev_dones = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.obs_t.device,
        )
        self.inference_tick = 0
        self.total_steps = 0
        self.ep_rewards: deque[float] = deque(maxlen=100)
        self.ep_lengths: deque[int] = deque(maxlen=100)
        self.ep_reward_components: defaultdict[str, list] = defaultdict(list)
        self.done_count_window = 0
        self.timeout_count_window = 0
        self.pending_metric_flush: MetricFlush | None = None
        self.collector_metrics = CollectorMetrics(
            self.num_envs,
            interval=collector_metrics_interval,
            device=self.obs_t.device,
            reward_component_names=self._reward_component_names(),
        )
        self.replay_buffer.attach_stop_event(stop_event)

    def _reward_component_names(self) -> tuple[str, ...]:
        from unilab.base.contracts.env import get_algo_capabilities

        return get_algo_capabilities(self.env).reward_component_names or ()

    def publish_observation(self) -> int:
        """Publish the current observation and return its contiguous inference tick."""
        while not self.stop_event.is_set():
            published = self.inference_slot.try_publish_observation(
                tick_id=self.inference_tick,
                observations=self.obs_t,
                dones=self.prev_dones,
                epoch=self.inference_epoch,
                timeout_sec=0.1,
            )
            if published:
                return self.inference_tick
        raise RuntimeError("inline collector stopped before observation publication")

    def complete_step(self) -> None:
        """Consume the learner action, step the environment, and publish one transition."""
        cycle_timing_ms: dict[str, float] = dict.fromkeys(COLLECTOR_TIMING_KEYS, 0.0)
        start_ns = time.perf_counter_ns()
        actions, _policy_version = self.inference_slot.consume_action(
            tick_id=self.inference_tick,
            epoch=self.inference_epoch,
        )
        inference_tick = self.inference_tick
        self.inference_tick += 1
        state = self.env.step(actions)
        env_step_end_ns = time.perf_counter_ns()
        cycle_timing_ms["env_step_ms"] = (env_step_end_ns - start_ns) / 1e6

        next_obs, next_critic = split_obs_dict(state.obs)
        if next_obs is None or next_critic is None:
            raise TypeError("inline collector requires actor and critic tensor observations")
        rewards = state.reward.to(dtype=torch.float32).ravel()
        truncated = state.truncated.to(dtype=torch.float32).ravel()
        dones = (state.terminated | state.truncated).to(dtype=torch.float32)
        bootstrap = timeout_bootstrap_mask(state.terminated, state.truncated).ravel()
        done_mask = dones > 0.5
        self.collector_metrics.update(
            rewards,
            done_mask,
            truncated > 0.5,
            reward_components=state.info.get("reward_components"),
        )
        terminal_final = state.final_observation
        terminal_obs = None if terminal_final is None else terminal_final.get("obs")
        terminal_critic = None if terminal_final is None else terminal_final.get("critic")
        published = self.replay_buffer.add_batch(
            self.obs_t,
            actions.to(dtype=torch.float32),
            rewards,
            next_obs,
            dones,
            bootstrap,
            terminal_mask=done_mask,
            terminal_next_obs=terminal_obs,
            critic=self.critic_t,
            next_critic=next_critic,
            terminal_next_critic=terminal_critic,
            completion=state.info.get("completion"),
        )
        if not published and not self.stop_event.is_set():
            raise RuntimeError("replay ingress closed before inline collector shutdown")
        cycle_timing_ms["replay_write_ms"] = (time.perf_counter_ns() - env_step_end_ns) / 1e6
        self.obs_t, self.critic_t = next_obs, next_critic
        self.prev_dones = dones
        self.total_steps += self.num_envs
        log_info = (
            state.info.get("log", {}) if self.collector_metrics.reward_component_names else {}
        )
        for key, value in log_info.items():
            if key.startswith("reward/"):
                self.ep_reward_components[key.removeprefix("reward/")].append(value)
        self.done_count_window += int(done_mask.sum().item())
        self.timeout_count_window += int(truncated.sum().item())
        self._publish_metrics_if_ready(cycle_timing_ms, inference_tick)

    def _publish_metrics_if_ready(self, cycle_timing_ms: dict[str, float], tick_id: int) -> None:
        if not self.collector_metrics.ready:
            return
        flush = self.collector_metrics.flush()
        pending = self.pending_metric_flush
        completed = flush
        if pending is not None:
            completed = MetricFlush(
                pending.rewards + flush.rewards,
                pending.lengths + flush.lengths,
                pending.done_count + flush.done_count,
                pending.timeout_count + flush.timeout_count,
                reward_component_means=_merge_reward_component_means(
                    pending.reward_component_means,
                    flush.reward_component_means,
                    left_updates=pending.reward_component_updates,
                    right_updates=flush.reward_component_updates,
                ),
                reward_component_updates=pending.reward_component_updates
                + flush.reward_component_updates,
            )
        rewards = deque(self.ep_rewards, maxlen=self.ep_rewards.maxlen)
        lengths = deque(self.ep_lengths, maxlen=self.ep_lengths.maxlen)
        rewards.extend(completed.rewards)
        lengths.extend(completed.lengths)
        if self._publish_metrics(
            rewards,
            lengths,
            completed.reward_component_means,
            cycle_timing_ms,
            tick_id,
        ):
            self.ep_rewards = rewards
            self.ep_lengths = lengths
            self.pending_metric_flush = None
        else:
            self.pending_metric_flush = completed

    def _publish_metrics(
        self,
        rewards: deque[float],
        lengths: deque[int],
        reward_component_means: dict[str, float] | None,
        cycle_timing_ms: dict[str, float],
        tick_id: int,
        *,
        final: bool = False,
    ) -> bool:
        import statistics

        msg: dict[str, Any] = {
            "total_steps": self.total_steps,
            "buffer_size": int(self.replay_buffer.size[0]),
        }
        if final:
            msg["metric_flush"] = "final"
        if rewards:
            msg["return_mean_ep100"] = statistics.mean(rewards)
            msg["mean_episode_length"] = statistics.mean(lengths) if lengths else 0.0
        components = {
            key: statistics.mean(values)
            for key, values in self.ep_reward_components.items()
            if values
        }
        if reward_component_means:
            components.update(reward_component_means)
        if components:
            msg["reward_components"] = components
        if cycle_timing_ms:
            msg["collector_timing_ms"] = cycle_timing_ms
        queue_depth, action_backlog, in_flight, publication_lag = _inference_flight_metrics(
            self.inference_slot
        )
        msg["collector_inference"] = {
            "queue_depth": queue_depth,
            "action_backlog": action_backlog,
            "max_action_backlog": action_backlog,
            "in_flight": in_flight,
            "max_in_flight": in_flight,
            "wait_time_ms": cycle_timing_ms.get("learner_action_wait_ms", 0.0),
            "publication_lag": publication_lag,
            "max_publication_lag": publication_lag,
        }
        msg["runtime_manifest"] = {"inference_flight": dict(msg["collector_inference"])}
        if self.done_count_window:
            msg["timeout_rate"] = self.timeout_count_window / self.done_count_window
        try:
            if final:
                self.metrics_queue.put(msg, timeout=5.0)
            else:
                self.metrics_queue.put_nowait(msg)
        except queue.Full:
            return False
        self.ep_reward_components.clear()
        self.done_count_window = 0
        self.timeout_count_window = 0
        return True

    def close(self) -> None:
        """Flush collector metrics and close only the environment owned by this collector."""
        try:
            flush = self.collector_metrics.final_flush()
            pending = self.pending_metric_flush
            if pending is not None:
                flush = MetricFlush(
                    pending.rewards + flush.rewards,
                    pending.lengths + flush.lengths,
                    pending.done_count + flush.done_count,
                    pending.timeout_count + flush.timeout_count,
                    reward_component_means=_merge_reward_component_means(
                        pending.reward_component_means,
                        flush.reward_component_means,
                        left_updates=pending.reward_component_updates,
                        right_updates=flush.reward_component_updates,
                    ),
                    reward_component_updates=pending.reward_component_updates
                    + flush.reward_component_updates,
                )
            rewards = deque(self.ep_rewards, maxlen=self.ep_rewards.maxlen)
            lengths = deque(self.ep_lengths, maxlen=self.ep_lengths.maxlen)
            rewards.extend(flush.rewards)
            lengths.extend(flush.lengths)
            self.done_count_window += flush.done_count
            self.timeout_count_window += flush.timeout_count
            if flush.rewards or flush.lengths or flush.done_count or flush.timeout_count:
                self._publish_metrics(
                    rewards,
                    lengths,
                    flush.reward_component_means,
                    {},
                    max(self.inference_tick - 1, 0),
                    final=True,
                )
        finally:
            cleanup = getattr(self.env, "cleanup", None)
            if callable(cleanup):
                cleanup()
            else:
                self.env.close()
