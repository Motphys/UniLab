"""Zero-IPC direct device replay ring, in-place RewardNormalizer, and device metrics.

Designed for single-process dual-stream CUDA-graph execution while keeping a
clean pure-PyTorch path for CPU/MPS/HOST_BRIDGE environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def _resolve_storage_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        resolved = dtype
    else:
        key = str(dtype).strip().lower()
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if key not in mapping:
            raise ValueError(
                f"Unsupported direct replay storage_dtype {dtype!r}; expected 'float16' or 'float32'"
            )
        resolved = mapping[key]
    if resolved not in (torch.float16, torch.float32):
        raise ValueError(
            f"Unsupported direct replay storage_dtype {dtype!r}; expected 'float16' or 'float32'"
        )
    return resolved


class DeviceRewardNormalizer:
    """Graph-capturable, fixed-address device-resident FlashSAC RewardNormalizer.

    Mathematically matches ``FlashSACLearner.reward_normalizer``: maintains
    per-env discounted return ``g_r``, peak absolute return ``g_r_max``, and
    running mean/variance ``(rms_mean, rms_var, rms_count)`` in-place without
    any host synchronization or tensor reallocation.
    """

    def __init__(
        self,
        *,
        num_envs: int,
        gamma: float,
        g_max: float,
        device: str | torch.device,
        eps: float = 1e-8,
    ) -> None:
        self.num_envs = int(num_envs)
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.eps = float(eps)
        self.device = torch.device(device)

        self.g_r = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.g_r_max = torch.zeros((), dtype=torch.float32, device=self.device)
        self.rms_mean = torch.zeros(1, dtype=torch.float32, device=self.device)
        self.rms_var = torch.ones(1, dtype=torch.float32, device=self.device)
        self.rms_count = torch.tensor(1e-4, dtype=torch.float32, device=self.device)
        self._sync_cache: tuple[int, list[torch.Tensor], list[torch.Tensor]] | None = None

    @torch.no_grad()
    def reset(self) -> None:
        """Reset all reward-normalizer tensors in place without changing addresses."""
        self.g_r.zero_()
        self.g_r_max.zero_()
        self.rms_mean.zero_()
        self.rms_var.fill_(1.0)
        self.rms_count.fill_(1e-4)

    @torch.no_grad()
    def update_step(self, reward: torch.Tensor, done: torch.Tensor) -> None:
        """Update running discounted-return stats for one vectorized env step in place."""
        if self.device.type == "cuda":
            from unilab.rl.runtime.offpolicy.direct_replay_kernels import (  # noqa: PLC0415
                launch_post_step_tail,
            )

            launch_post_step_tail(
                reward=reward,
                done=done,
                truncated=done,
                write_cursor=None,
                filled_chunks=None,
                total_chunks=None,
                num_chunks=1,
                g_r=self.g_r,
                g_r_max=self.g_r_max,
                rms_mean=self.rms_mean,
                rms_var=self.rms_var,
                rms_count=self.rms_count,
                gamma=self.gamma,
                ep_return=None,
                ep_length=None,
                metrics_acc=None,
                num_envs=self.num_envs,
            )
            return

        rew = reward.to(device=self.device, dtype=torch.float32).reshape(-1)
        done_f = (
            done.to(device=self.device, dtype=torch.float32).reshape(-1)
            if done.dtype == torch.bool
            else torch.clamp(done.to(device=self.device, dtype=torch.float32).reshape(-1), 0.0, 1.0)
        )
        self.g_r.mul_(self.gamma * (1.0 - done_f)).add_(rew)
        self.g_r_max.copy_(torch.maximum(self.g_r_max, self.g_r.abs().max()))

        batch_mean = self.g_r.mean()
        batch_var = self.g_r.var(unbiased=False)
        batch_count = float(self.num_envs)
        delta = batch_mean - self.rms_mean
        total_count = self.rms_count + batch_count
        new_mean = self.rms_mean + delta * batch_count / total_count
        m_a = self.rms_var * self.rms_count
        m_b = batch_var * batch_count
        correction = delta.pow(2) * self.rms_count * batch_count / total_count
        new_var = (m_a + m_b + correction) / total_count
        self.rms_mean.copy_(new_mean)
        self.rms_var.copy_(new_var)
        self.rms_count.copy_(total_count)

    @torch.no_grad()
    def denominator(self) -> torch.Tensor:
        """Compute current reward scaling denominator tensor."""
        return torch.maximum(
            torch.sqrt(self.rms_var + self.eps),
            self.g_r_max / max(self.g_max, self.eps),
        )

    @torch.no_grad()
    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        """Scale ``rewards`` by the current adaptive denominator."""
        return rewards / self.denominator()

    @torch.no_grad()
    def sync_to_learner(self, learner_reward_normalizer: Any) -> None:
        """Copy scalar stats into the learner's fixed-address RewardNormalizer without host sync."""
        target_id = id(learner_reward_normalizer)
        cache = self._sync_cache
        if cache is None or cache[0] != target_id:
            dst = [
                learner_reward_normalizer.rms.mean,
                learner_reward_normalizer.rms.var,
                learner_reward_normalizer.rms.count,
                learner_reward_normalizer.g_r_max,
            ]
            src = [self.rms_mean, self.rms_var, self.rms_count, self.g_r_max]
            cache = (target_id, dst, src)
            self._sync_cache = cache
        torch._foreach_copy_(cache[1], cache[2])

    @torch.no_grad()
    def sync_full_to_learner(self, learner_reward_normalizer: Any) -> None:
        """Copy scalar stats AND ``g_r`` vector (used before checkpointing)."""
        self.sync_to_learner(learner_reward_normalizer)
        if learner_reward_normalizer.g_r.shape != self.g_r.shape:
            learner_reward_normalizer.g_r = torch.empty_like(self.g_r)
        learner_reward_normalizer.g_r.copy_(self.g_r)

    @torch.no_grad()
    def load_from_learner(self, learner_reward_normalizer: Any) -> None:
        """Restore device normalizer state from a resumed learner checkpoint."""
        self.rms_mean.copy_(learner_reward_normalizer.rms.mean.to(self.device))
        self.rms_var.copy_(learner_reward_normalizer.rms.var.to(self.device))
        self.rms_count.copy_(learner_reward_normalizer.rms.count.to(self.device))
        self.g_r_max.copy_(learner_reward_normalizer.g_r_max.to(self.device))
        if learner_reward_normalizer.g_r.shape == self.g_r.shape:
            self.g_r.copy_(learner_reward_normalizer.g_r.to(self.device))
        else:
            self.g_r.zero_()


@dataclass(frozen=True)
class DeviceMetricsSnapshot:
    """Host-side summary drained from ``DeviceCollectorMetrics`` at log intervals."""

    done_count: int
    timeout_count: int
    mean_return: float | None
    mean_episode_length: float | None
    timeout_rate: float | None


class DeviceCollectorMetrics:
    """Fixed-address, CUDA-graph-capturable episode return/length/timeout tracker."""

    def __init__(self, *, num_envs: int, device: str | torch.device) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.ep_return = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.ep_length = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        # [0]=completed_return_sum, [1]=completed_length_sum, [2]=done_count, [3]=timeout_count
        self.accumulators = torch.zeros(4, dtype=torch.float64, device=self.device)
        self._zero_accumulators = torch.zeros(4, dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def reset(self) -> None:
        """Zero per-env accumulators and window counters in place."""
        self.ep_return.zero_()
        self.ep_length.zero_()
        self.accumulators.zero_()

    @torch.no_grad()
    def update_step(
        self,
        reward: torch.Tensor,
        done: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        """Accumulate episode return/length and reset finished rows in place."""
        if self.device.type == "cuda":
            from unilab.rl.runtime.offpolicy.direct_replay_kernels import (  # noqa: PLC0415
                launch_post_step_tail,
            )

            launch_post_step_tail(
                reward=reward,
                done=done,
                truncated=truncated,
                write_cursor=None,
                filled_chunks=None,
                total_chunks=None,
                num_chunks=1,
                g_r=None,
                g_r_max=None,
                rms_mean=None,
                rms_var=None,
                rms_count=None,
                gamma=0.0,
                ep_return=self.ep_return,
                ep_length=self.ep_length,
                metrics_acc=self.accumulators,
                num_envs=self.num_envs,
            )
            return

        rew = reward.to(device=self.device, dtype=torch.float32).reshape(-1)
        done_b = (
            done.to(device=self.device).reshape(-1)
            if done.dtype == torch.bool
            else done.to(device=self.device).reshape(-1) > 0.5
        )
        trunc_b = (
            truncated.to(device=self.device).reshape(-1)
            if truncated.dtype == torch.bool
            else truncated.to(device=self.device).reshape(-1) > 0.5
        )
        cur_ret = self.ep_return + rew
        cur_len = self.ep_length + 1
        zero_f64 = torch.zeros((), dtype=torch.float64, device=self.device)
        self.accumulators[0].add_(torch.where(done_b, cur_ret.to(torch.float64), zero_f64).sum())
        self.accumulators[1].add_(torch.where(done_b, cur_len.to(torch.float64), zero_f64).sum())
        self.accumulators[2].add_(done_b.to(torch.float64).sum())
        self.accumulators[3].add_(trunc_b.to(torch.float64).sum())
        self.ep_return.copy_(torch.where(done_b, torch.zeros_like(cur_ret), cur_ret))
        self.ep_length.copy_(torch.where(done_b, torch.zeros_like(cur_len), cur_len))

    @torch.no_grad()
    def drain_to_host(self) -> DeviceMetricsSnapshot:
        """Read and reset the 4-scalar window accumulator in one tiny 32-byte D2H copy."""
        vals = self.accumulators.cpu().tolist()
        self.accumulators.zero_()
        ret_sum, len_sum, done_f, timeout_f = vals
        done_count = int(round(done_f))
        timeout_count = int(round(timeout_f))
        if done_count > 0:
            return DeviceMetricsSnapshot(
                done_count=done_count,
                timeout_count=timeout_count,
                mean_return=float(ret_sum) / done_count,
                mean_episode_length=float(len_sum) / done_count,
                timeout_rate=float(timeout_count) / done_count,
            )
        return DeviceMetricsSnapshot(
            done_count=0,
            timeout_count=timeout_count,
            mean_return=None,
            mean_episode_length=None,
            timeout_rate=None,
        )


class DirectDeviceReplay:
    """Preallocated, CUDA-graph-capturable GPU replay ring with race-free dual-stream sampling.

    Uses a 2-phase write inside the rollout CUDA graph so ``(s_t, a_t)`` is
    captured into ``ring_pre[write_cursor]`` right before ``env.step_in_place()``
    overwrites ``obs_actor``/``obs_critic`` in place, and ``(s'_{t+1}, r_t,
    done_t, trunc_boot_t)`` is written into ``ring_post[write_cursor]`` and
    ``ring_scalars[write_cursor]`` immediately after ``env.step_in_place()``.
    """

    def __init__(
        self,
        *,
        num_chunks: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        critic_dim: int = 0,
        device: str | torch.device = "cuda:0",
        storage_dtype: str | torch.dtype = "float16",
        seed: int = 0,
        decay_step: int = 0,
        min_weight: float = 0.1,
        exclude_chunks: int = 1,
    ) -> None:
        self.exclude_chunks = max(1, int(exclude_chunks))
        if num_chunks <= self.exclude_chunks:
            raise ValueError(
                f"DirectDeviceReplay requires num_chunks > exclude_chunks "
                f"({self.exclude_chunks}), got {num_chunks}"
            )
        if num_envs <= 0:
            raise ValueError(f"DirectDeviceReplay requires num_envs > 0, got {num_envs}")
        self.num_chunks = int(num_chunks)
        self.num_envs = int(num_envs)
        self.capacity = self.num_chunks * self.num_envs
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        # Asymmetric critic observations are stored separately only when critic_dim > 0.
        self.critic_dim = int(critic_dim)
        self.has_asymmetric_critic = self.critic_dim > 0
        self.device = torch.device(device)
        self.storage_dtype = _resolve_storage_dtype(storage_dtype)
        self.seed = int(seed) & 0x7FFFFFFF
        self.decay_step = int(decay_step)
        self.min_weight = float(min_weight)

        self.pre_width = self.obs_dim + self.action_dim + self.critic_dim
        self.post_width = self.obs_dim + self.critic_dim

        self.ring_pre = torch.empty(
            (self.num_chunks, self.num_envs, self.pre_width),
            dtype=self.storage_dtype,
            device=self.device,
        )
        self.ring_post = torch.empty(
            (self.num_chunks, self.num_envs, self.post_width),
            dtype=self.storage_dtype,
            device=self.device,
        )
        # [reward, done (0/1), timeout_bootstrap = truncated & ~terminated (0/1)]
        self.ring_scalars = torch.empty(
            (self.num_chunks, self.num_envs, 3),
            dtype=torch.float32,
            device=self.device,
        )

        # Rollout-owned device cursors (mutated only on rollout_stream)
        self.write_cursor = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.filled_chunks = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.total_chunks_written = torch.zeros(1, dtype=torch.int64, device=self.device)

        # Learner-owned snapshot cursors (updated during race-free sync_bridge)
        self.learner_active_write_chunk = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.learner_filled_chunks = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.sample_step_counter = torch.zeros(1, dtype=torch.int64, device=self.device)

        self._snapshot_dst = [self.learner_active_write_chunk, self.learner_filled_chunks]
        self._snapshot_src = [self.write_cursor, self.filled_chunks]
        self._host_rng: torch.Generator | None = None

    @property
    def storage_bytes(self) -> int:
        """Total GPU/device bytes owned by the replay ring tensors."""
        return int(
            self.ring_pre.numel() * self.ring_pre.element_size()
            + self.ring_post.numel() * self.ring_post.element_size()
            + self.ring_scalars.numel() * self.ring_scalars.element_size()
        )

    def allocate_batch_buffers(self, sample_count: int) -> dict[str, torch.Tensor]:
        """Allocate fixed-address FP32 learner batch tensors written directly by ``sample_into``."""
        count = int(sample_count)
        obs = torch.empty((count, self.obs_dim), dtype=torch.float32, device=self.device)
        next_obs = torch.empty((count, self.obs_dim), dtype=torch.float32, device=self.device)
        actions = torch.empty((count, self.action_dim), dtype=torch.float32, device=self.device)
        rewards = torch.empty((count,), dtype=torch.float32, device=self.device)
        dones = torch.empty((count,), dtype=torch.float32, device=self.device)
        truncated = torch.empty((count,), dtype=torch.float32, device=self.device)
        if self.has_asymmetric_critic:
            critic = torch.empty((count, self.critic_dim), dtype=torch.float32, device=self.device)
            next_critic = torch.empty(
                (count, self.critic_dim), dtype=torch.float32, device=self.device
            )
        else:
            critic = obs
            next_critic = next_obs
        return {
            "obs": obs,
            "next_obs": next_obs,
            "actions": actions,
            "rewards": rewards,
            "dones": dones,
            "truncated": truncated,
            "critic": critic,
            "next_critic": next_critic,
        }

    @torch.no_grad()
    def write_pre_step(
        self,
        obs_actor: torch.Tensor,
        obs_critic: torch.Tensor | None,
        action: torch.Tensor,
    ) -> None:
        """Write ``(s_t, a_t)`` into ``ring_pre[write_cursor]`` before ``env.step_in_place()``."""
        if self.device.type == "cuda":
            from unilab.rl.runtime.offpolicy.direct_replay_kernels import (  # noqa: PLC0415
                launch_write_pre_step,
            )

            launch_write_pre_step(
                obs_actor=obs_actor,
                obs_critic=obs_critic if self.has_asymmetric_critic else None,
                action=action,
                ring_pre=self.ring_pre,
                write_cursor=self.write_cursor,
                num_envs=self.num_envs,
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                critic_dim=self.critic_dim,
            )
            return

        chunk = int(self.write_cursor.item())
        dst = self.ring_pre[chunk]
        dst[:, : self.obs_dim].copy_(obs_actor.to(device=self.device, dtype=self.storage_dtype))
        dst[:, self.obs_dim : self.obs_dim + self.action_dim].copy_(
            action.to(device=self.device, dtype=self.storage_dtype)
        )
        if self.has_asymmetric_critic:
            assert obs_critic is not None
            dst[:, self.obs_dim + self.action_dim :].copy_(
                obs_critic.to(device=self.device, dtype=self.storage_dtype)
            )

    @torch.no_grad()
    def write_post_step(
        self,
        reward: torch.Tensor,
        next_obs_actor: torch.Tensor,
        next_obs_critic: torch.Tensor | None,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        done: torch.Tensor,
        *,
        reward_normalizer: DeviceRewardNormalizer | None = None,
        metrics: DeviceCollectorMetrics | None = None,
    ) -> None:
        """Write ``(s'_{t+1}, r_t, done_t, trunc_boot_t)`` and run fused stats + cursor advance."""
        if self.device.type == "cuda":
            from unilab.rl.runtime.offpolicy.direct_replay_kernels import (  # noqa: PLC0415
                launch_post_step_tail,
                launch_write_post_step,
            )

            launch_write_post_step(
                next_obs_actor=next_obs_actor,
                next_obs_critic=next_obs_critic if self.has_asymmetric_critic else None,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                done=done,
                ring_post=self.ring_post,
                ring_scalars=self.ring_scalars,
                write_cursor=self.write_cursor,
                num_envs=self.num_envs,
                obs_dim=self.obs_dim,
                critic_dim=self.critic_dim,
            )
            launch_post_step_tail(
                reward=reward,
                done=done,
                truncated=truncated,
                write_cursor=self.write_cursor,
                filled_chunks=self.filled_chunks,
                total_chunks=self.total_chunks_written,
                num_chunks=self.num_chunks,
                g_r=reward_normalizer.g_r if reward_normalizer is not None else None,
                g_r_max=reward_normalizer.g_r_max if reward_normalizer is not None else None,
                rms_mean=reward_normalizer.rms_mean if reward_normalizer is not None else None,
                rms_var=reward_normalizer.rms_var if reward_normalizer is not None else None,
                rms_count=reward_normalizer.rms_count if reward_normalizer is not None else None,
                gamma=reward_normalizer.gamma if reward_normalizer is not None else 0.0,
                ep_return=metrics.ep_return if metrics is not None else None,
                ep_length=metrics.ep_length if metrics is not None else None,
                metrics_acc=metrics.accumulators if metrics is not None else None,
                num_envs=self.num_envs,
            )
            return

        chunk = int(self.write_cursor.item())
        dst_post = self.ring_post[chunk]
        dst_post[:, : self.obs_dim].copy_(
            next_obs_actor.to(device=self.device, dtype=self.storage_dtype)
        )
        if self.has_asymmetric_critic:
            assert next_obs_critic is not None
            dst_post[:, self.obs_dim :].copy_(
                next_obs_critic.to(device=self.device, dtype=self.storage_dtype)
            )
        rew = reward.to(device=self.device, dtype=torch.float32).reshape(-1)
        term_b = terminated.to(device=self.device).reshape(-1).bool()
        trunc_b = truncated.to(device=self.device).reshape(-1).bool()
        done_b = done.to(device=self.device).reshape(-1).bool()
        sc = self.ring_scalars[chunk]
        sc[:, 0].copy_(rew)
        sc[:, 1].copy_(done_b.to(torch.float32))
        sc[:, 2].copy_((trunc_b & (~term_b)).to(torch.float32))

        if reward_normalizer is not None:
            reward_normalizer.update_step(rew, done_b)
        if metrics is not None:
            metrics.update_step(rew, done_b, trunc_b)

        next_c = (chunk + 1) % self.num_chunks
        self.write_cursor.fill_(next_c)
        self.filled_chunks.fill_(min(int(self.filled_chunks.item()) + 1, self.num_chunks))
        self.total_chunks_written.add_(1)

    @torch.no_grad()
    def reset_cursors(self) -> None:
        """Reset write/filled/sample cursors in place without reallocating buffers."""
        self.write_cursor.zero_()
        self.filled_chunks.zero_()
        self.total_chunks_written.zero_()
        self.learner_active_write_chunk.zero_()
        self.learner_filled_chunks.zero_()
        self.sample_step_counter.zero_()

    @torch.no_grad()
    def snapshot_cursors_for_learner(self) -> None:
        """Snapshot ``(write_cursor, filled_chunks)`` into learner-readable scalars (1 fused copy)."""
        torch._foreach_copy_(self._snapshot_dst, self._snapshot_src)

    @torch.no_grad()
    def sample_into(self, out_batch: dict[str, torch.Tensor]) -> None:
        """Sample transitions into fixed-address ``out_batch`` excluding the active write chunk."""
        if self.device.type == "cuda":
            from unilab.rl.runtime.offpolicy.direct_replay_kernels import (  # noqa: PLC0415
                launch_sample_and_gather,
            )

            launch_sample_and_gather(
                ring_pre=self.ring_pre,
                ring_post=self.ring_post,
                ring_scalars=self.ring_scalars,
                learner_filled_chunks=self.learner_filled_chunks,
                learner_active_write_chunk=self.learner_active_write_chunk,
                sample_step=self.sample_step_counter,
                out_batch=out_batch,
                seed=self.seed,
                num_chunks=self.num_chunks,
                num_envs=self.num_envs,
                exclude_chunks=self.exclude_chunks,
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                critic_dim=self.critic_dim,
                decay_step=self.decay_step,
                min_weight=self.min_weight,
            )
            return

        if self._host_rng is None:
            self._host_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        filled = int(self.learner_filled_chunks.item())
        active = int(self.learner_active_write_chunk.item())
        max_readable = max(self.num_chunks - self.exclude_chunks, 1)
        is_full = filled > max_readable
        valid_chunks = max(max_readable if is_full else filled, 1)
        start_chunk = (active + self.exclude_chunks) % self.num_chunks if is_full else 0
        valid_rows = valid_chunks * self.num_envs
        sample_count = int(out_batch["obs"].shape[0])
        if self.decay_step != 0 and self.min_weight < 1.0:
            # Match the Triton kernel's exact continuous inverse-CDF linear age bias.
            u = torch.rand(
                (sample_count,),
                generator=self._host_rng,
                device=self.device,
                dtype=torch.float32,
            )
            v_f = float(valid_rows)
            span = max(float(abs(self.decay_step)), 1.0)
            mw = float(self.min_weight)
            cutoff = min(span * (1.0 - mw), v_f)
            if self.decay_step > 0:
                area_ramp = cutoff - 0.5 * cutoff * cutoff / span
                area_flat = (v_f - cutoff) * mw
                target = u * (area_ramp + area_flat)
                in_ramp = target < area_ramp
                disc = torch.clamp(1.0 - 2.0 * target / span, min=0.0)
                a_ramp = span * (1.0 - torch.sqrt(disc))
                a_flat = cutoff + (target - area_ramp) / max(mw, 1e-8)
                age = torch.where(in_ramp, a_ramp, a_flat)
            else:
                area_ramp = mw * cutoff + 0.5 * cutoff * cutoff / span
                area_flat = v_f - cutoff
                target = u * (area_ramp + area_flat)
                in_ramp = target < area_ramp
                disc = torch.clamp(mw * mw + 2.0 * target / span, min=0.0)
                a_ramp = span * (torch.sqrt(disc) - mw)
                a_flat = cutoff + (target - area_ramp)
                age = torch.where(in_ramp, a_ramp, a_flat)
            logical = torch.clamp((v_f - age).to(torch.int64), min=0, max=valid_rows - 1)
        else:
            logical = torch.randint(
                0, valid_rows, (sample_count,), generator=self._host_rng, device=self.device
            )
        chunks = (start_chunk + torch.div(logical, self.num_envs, rounding_mode="floor")) % (
            self.num_chunks
        )
        envs = logical % self.num_envs
        flat_idx = chunks * self.num_envs + envs

        pre_rows = self.ring_pre.view(-1, self.pre_width)[flat_idx].float()
        post_rows = self.ring_post.view(-1, self.post_width)[flat_idx].float()
        sc_rows = self.ring_scalars.view(-1, 3)[flat_idx]

        out_batch["obs"].copy_(pre_rows[:, : self.obs_dim])
        out_batch["actions"].copy_(pre_rows[:, self.obs_dim : self.obs_dim + self.action_dim])
        out_batch["next_obs"].copy_(post_rows[:, : self.obs_dim])
        out_batch["rewards"].copy_(sc_rows[:, 0])
        out_batch["dones"].copy_(sc_rows[:, 1])
        out_batch["truncated"].copy_(sc_rows[:, 2])
        if self.has_asymmetric_critic:
            out_batch["critic"].copy_(pre_rows[:, self.obs_dim + self.action_dim :])
            out_batch["next_critic"].copy_(post_rows[:, self.obs_dim :])
        self.sample_step_counter.add_(1)


__all__ = [
    "DeviceCollectorMetrics",
    "DeviceMetricsSnapshot",
    "DeviceRewardNormalizer",
    "DirectDeviceReplay",
]
