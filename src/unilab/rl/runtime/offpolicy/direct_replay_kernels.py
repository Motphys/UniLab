"""Triton kernels for direct device replay ring writes, sampling, reward norm, and metrics.

Imported lazily on CUDA devices so CPU/MPS and non-Triton environments stay
lightweight and portable.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

_write_pre_step: Any
_write_post_step: Any
_advance_write_cursor: Any
_reward_norm_step: Any
_metrics_step: Any
_post_step_tail: Any
_sample_and_gather: Any


@triton.jit
def _write_pre_step_fn(
    obs_actor_ptr,
    obs_critic_ptr,
    action_ptr,
    ring_pre_ptr,
    write_cursor_ptr,
    num_envs,
    obs_dim,
    action_dim,
    critic_dim,
    pre_width,
    HAS_CRITIC: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.load(write_cursor_ptr).to(tl.int64)
    dst_base = (chunk * num_envs + row) * pre_width

    o_offs = tl.arange(0, BLOCK_O)
    o_mask = o_offs < obs_dim
    o_vals = tl.load(obs_actor_ptr + row * obs_dim + o_offs, mask=o_mask, other=0.0)
    tl.store(ring_pre_ptr + dst_base + o_offs, o_vals, mask=o_mask)

    a_offs = tl.arange(0, BLOCK_A)
    a_mask = a_offs < action_dim
    a_vals = tl.load(action_ptr + row * action_dim + a_offs, mask=a_mask, other=0.0)
    tl.store(ring_pre_ptr + dst_base + obs_dim + a_offs, a_vals, mask=a_mask)

    if HAS_CRITIC:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < critic_dim
        c_vals = tl.load(obs_critic_ptr + row * critic_dim + c_offs, mask=c_mask, other=0.0)
        tl.store(
            ring_pre_ptr + dst_base + obs_dim + action_dim + c_offs,
            c_vals,
            mask=c_mask,
        )


@triton.jit
def _write_post_step_fn(
    next_obs_actor_ptr,
    next_obs_critic_ptr,
    reward_ptr,
    terminated_ptr,
    truncated_ptr,
    done_ptr,
    ring_post_ptr,
    ring_scalars_ptr,
    write_cursor_ptr,
    num_envs,
    obs_dim,
    critic_dim,
    post_width,
    HAS_CRITIC: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.load(write_cursor_ptr).to(tl.int64)
    dst_row = chunk * num_envs + row
    dst_post = dst_row * post_width

    o_offs = tl.arange(0, BLOCK_O)
    o_mask = o_offs < obs_dim
    o_vals = tl.load(next_obs_actor_ptr + row * obs_dim + o_offs, mask=o_mask, other=0.0)
    tl.store(ring_post_ptr + dst_post + o_offs, o_vals, mask=o_mask)

    if HAS_CRITIC:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < critic_dim
        c_vals = tl.load(next_obs_critic_ptr + row * critic_dim + c_offs, mask=c_mask, other=0.0)
        tl.store(ring_post_ptr + dst_post + obs_dim + c_offs, c_vals, mask=c_mask)

    rew = tl.load(reward_ptr + row).to(tl.float32)
    term_b = tl.load(terminated_ptr + row).to(tl.float32) > 0.5
    trunc_b = tl.load(truncated_ptr + row).to(tl.float32) > 0.5
    done_b = tl.load(done_ptr + row).to(tl.float32) > 0.5
    done_f = tl.where(done_b, 1.0, 0.0).to(tl.float32)
    trunc_boot_f = tl.where(trunc_b & (~term_b), 1.0, 0.0).to(tl.float32)

    sc_base = dst_row * 3
    tl.store(ring_scalars_ptr + sc_base + 0, rew)
    tl.store(ring_scalars_ptr + sc_base + 1, done_f)
    tl.store(ring_scalars_ptr + sc_base + 2, trunc_boot_f)


@triton.jit
def _advance_write_cursor_fn(
    write_cursor_ptr,
    filled_chunks_ptr,
    total_chunks_ptr,
    num_chunks,
):
    c = tl.load(write_cursor_ptr)
    f = tl.load(filled_chunks_ptr)
    t = tl.load(total_chunks_ptr)
    next_c = c + 1
    next_c = tl.where(next_c >= num_chunks, 0, next_c)
    next_f = tl.minimum(f + 1, num_chunks)
    tl.store(write_cursor_ptr, next_c)
    tl.store(filled_chunks_ptr, next_f)
    tl.store(total_chunks_ptr, t + 1)


@triton.jit
def _post_step_tail_fn(
    reward_ptr,
    done_ptr,
    truncated_ptr,
    # Replay cursor pointers
    write_cursor_ptr,
    filled_chunks_ptr,
    total_chunks_ptr,
    num_chunks,
    # Reward normalizer pointers
    g_r_ptr,
    g_r_max_ptr,
    rms_mean_ptr,
    rms_var_ptr,
    rms_count_ptr,
    gamma,
    # Metrics pointers
    ep_return_ptr,
    ep_length_ptr,
    metrics_acc_ptr,  # [4] float64: [return_sum, length_sum, done_count, timeout_count]
    num_envs,
    UPDATE_CURSOR: tl.constexpr,
    UPDATE_REWARD_NORM: tl.constexpr,
    UPDATE_METRICS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Single-program reduction kernel: loops over chunks of BLOCK so it supports
    # any num_envs with zero multi-block atomics and exact two-pass variance.
    offs = tl.arange(0, BLOCK)
    sum_g = tl.zeros((), dtype=tl.float32)
    abs_max_g = tl.zeros((), dtype=tl.float32)

    ret_sum = tl.zeros((), dtype=tl.float64)
    len_sum = tl.zeros((), dtype=tl.float64)
    done_cnt = tl.zeros((), dtype=tl.float64)
    timeout_cnt = tl.zeros((), dtype=tl.float64)

    # Pass 1: update g_r and ep_return/ep_length, accumulate sum_g and metrics
    for start in range(0, num_envs, BLOCK):
        idx = start + offs
        mask = idx < num_envs
        rew = tl.load(reward_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        done_b = tl.load(done_ptr + idx, mask=mask, other=0).to(tl.float32) > 0.5

        if UPDATE_REWARD_NORM:
            done_f = tl.where(done_b, 1.0, 0.0).to(tl.float32)
            prev_g = tl.load(g_r_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            new_g = prev_g * (gamma * (1.0 - done_f)) + rew
            tl.store(g_r_ptr + idx, new_g, mask=mask)
            sum_g += tl.sum(tl.where(mask, new_g, 0.0), axis=0)
            abs_max_g = tl.maximum(abs_max_g, tl.max(tl.where(mask, tl.abs(new_g), 0.0), axis=0))

        if UPDATE_METRICS:
            trunc_b = tl.load(truncated_ptr + idx, mask=mask, other=0).to(tl.float32) > 0.5
            cur_ret = tl.load(ep_return_ptr + idx, mask=mask, other=0.0).to(tl.float32) + rew
            cur_len = tl.load(ep_length_ptr + idx, mask=mask, other=0).to(tl.int32) + 1
            valid_done = mask & done_b
            valid_timeout = mask & trunc_b
            ret_sum += tl.sum(tl.where(valid_done, cur_ret.to(tl.float64), 0.0), axis=0)
            len_sum += tl.sum(tl.where(valid_done, cur_len.to(tl.float64), 0.0), axis=0)
            done_cnt += tl.sum(valid_done.to(tl.float64), axis=0)
            timeout_cnt += tl.sum(valid_timeout.to(tl.float64), axis=0)
            tl.store(ep_return_ptr + idx, tl.where(done_b, 0.0, cur_ret), mask=mask)
            tl.store(ep_length_ptr + idx, tl.where(done_b, 0, cur_len), mask=mask)

    if UPDATE_REWARD_NORM:
        n_f = num_envs.to(tl.float32)
        batch_mean = sum_g / n_f
        # Pass 2: exact centered variance over L1-resident g_r
        sum_sq = tl.zeros((), dtype=tl.float32)
        for start in range(0, num_envs, BLOCK):
            idx = start + offs
            mask = idx < num_envs
            g_val = tl.load(g_r_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            diff = tl.where(mask, g_val - batch_mean, 0.0)
            sum_sq += tl.sum(diff * diff, axis=0)
        batch_var = sum_sq / n_f

        old_max = tl.load(g_r_max_ptr).to(tl.float32)
        tl.store(g_r_max_ptr, tl.maximum(old_max, abs_max_g))

        old_mean = tl.load(rms_mean_ptr).to(tl.float32)
        old_var = tl.load(rms_var_ptr).to(tl.float32)
        old_count = tl.load(rms_count_ptr).to(tl.float32)
        delta = batch_mean - old_mean
        total_count = old_count + n_f
        new_mean = old_mean + delta * n_f / total_count
        m_a = old_var * old_count
        m_b = batch_var * n_f
        correction = delta * delta * old_count * n_f / total_count
        new_var = (m_a + m_b + correction) / total_count
        tl.store(rms_mean_ptr, new_mean)
        tl.store(rms_var_ptr, new_var)
        tl.store(rms_count_ptr, total_count)

    if UPDATE_METRICS:
        tl.store(metrics_acc_ptr + 0, tl.load(metrics_acc_ptr + 0) + ret_sum)
        tl.store(metrics_acc_ptr + 1, tl.load(metrics_acc_ptr + 1) + len_sum)
        tl.store(metrics_acc_ptr + 2, tl.load(metrics_acc_ptr + 2) + done_cnt)
        tl.store(metrics_acc_ptr + 3, tl.load(metrics_acc_ptr + 3) + timeout_cnt)

    if UPDATE_CURSOR:
        c = tl.load(write_cursor_ptr)
        f = tl.load(filled_chunks_ptr)
        t = tl.load(total_chunks_ptr)
        next_c = c + 1
        next_c = tl.where(next_c >= num_chunks, 0, next_c)
        next_f = tl.minimum(f + 1, num_chunks)
        tl.store(write_cursor_ptr, next_c)
        tl.store(filled_chunks_ptr, next_f)
        tl.store(total_chunks_ptr, t + 1)


@triton.jit
def _sample_and_gather_fn(
    ring_pre_ptr,
    ring_post_ptr,
    ring_scalars_ptr,
    learner_filled_chunks_ptr,
    learner_active_write_chunk_ptr,
    sample_step_ptr,
    out_obs_ptr,
    out_next_obs_ptr,
    out_actions_ptr,
    out_rewards_ptr,
    out_dones_ptr,
    out_truncated_ptr,
    out_critic_ptr,
    out_next_critic_ptr,
    seed,
    num_chunks,
    num_envs,
    exclude_chunks,
    obs_dim,
    action_dim,
    critic_dim,
    pre_width,
    post_width,
    decay_step,
    min_weight,
    HAS_CRITIC: tl.constexpr,
    HAS_AGE_BIAS: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    filled = tl.load(learner_filled_chunks_ptr).to(tl.int64)
    active = tl.load(learner_active_write_chunk_ptr).to(tl.int64)
    step = tl.load(sample_step_ptr).to(tl.int64)

    # Race-free sampling domain: exclude the chunk(s) actively written by rollout_graph[t].
    max_readable = tl.maximum(num_chunks - exclude_chunks, 1)
    is_full = filled > max_readable
    valid_chunks = tl.maximum(tl.where(is_full, max_readable, filled), 1)
    start_chunk = tl.where(is_full, (active + exclude_chunks) % num_chunks, 0)
    valid_rows = valid_chunks * num_envs

    step_lo = (step & 0xFFFFFFFF).to(tl.int32)
    step_hi = ((step >> 32) & 0xFFFFFFFF).to(tl.int32)
    step_seed = seed ^ (step_lo * 1664525 + 1013904223) ^ (step_hi * 22695477 + 1)

    if HAS_AGE_BIAS:
        # Exact continuous inverse CDF of linear age-bias density over [0, valid_rows):
        # age = valid_rows - logical_idx.
        u = tl.rand(step_seed, row).to(tl.float32)
        v_f = valid_rows.to(tl.float32)
        span = tl.maximum(tl.abs(decay_step).to(tl.float32), 1.0)
        mw = min_weight.to(tl.float32)
        cutoff = tl.minimum(span * (1.0 - mw), v_f)
        if decay_step > 0:
            # High weight near age=0 (newest): w(a) = 1 - a/span for a < cutoff, else mw
            area_ramp = cutoff - 0.5 * cutoff * cutoff / span
            area_flat = (v_f - cutoff) * mw
            total_area = area_ramp + area_flat
            target = u * total_area
            in_ramp = target < area_ramp
            # Solve a - a^2 / (2*span) = target -> a = span * (1 - sqrt(1 - 2*target/span))
            disc = tl.maximum(1.0 - 2.0 * target / span, 0.0)
            a_ramp = span * (1.0 - tl.sqrt(disc))
            a_flat = cutoff + (target - area_ramp) / tl.maximum(mw, 1e-8)
            age = tl.where(in_ramp, a_ramp, a_flat)
        else:
            # High weight near old samples: w(a) = mw + a/span for a < cutoff, else 1.0
            area_ramp = mw * cutoff + 0.5 * cutoff * cutoff / span
            area_flat = v_f - cutoff
            total_area = area_ramp + area_flat
            target = u * total_area
            in_ramp = target < area_ramp
            # Solve mw*a + a^2/(2*span) = target -> a = span * (-mw + sqrt(mw^2 + 2*target/span))
            disc = tl.maximum(mw * mw + 2.0 * target / span, 0.0)
            a_ramp = span * (tl.sqrt(disc) - mw)
            a_flat = cutoff + (target - area_ramp)
            age = tl.where(in_ramp, a_ramp, a_flat)
        logical_idx = tl.minimum(tl.maximum((v_f - age).to(tl.int64), 0), valid_rows - 1)
    else:
        # Fast exact unbiased integer range reduction via 32x32->64 high bits.
        r_u32 = tl.randint(step_seed, row).to(tl.uint32).to(tl.uint64)
        logical_idx = ((r_u32 * valid_rows.to(tl.uint64)) >> 32).to(tl.int64)

    chunk = (start_chunk + logical_idx // num_envs) % num_chunks
    env_idx = logical_idx % num_envs
    src_row = chunk * num_envs + env_idx
    src_pre = src_row * pre_width
    src_post = src_row * post_width
    row64 = row.to(tl.int64)

    o_offs = tl.arange(0, BLOCK_O)
    o_mask = o_offs < obs_dim
    obs_val = tl.load(ring_pre_ptr + src_pre + o_offs, mask=o_mask, other=0).to(tl.float32)
    tl.store(out_obs_ptr + row64 * obs_dim + o_offs, obs_val, mask=o_mask)
    nobs_val = tl.load(ring_post_ptr + src_post + o_offs, mask=o_mask, other=0).to(tl.float32)
    tl.store(out_next_obs_ptr + row64 * obs_dim + o_offs, nobs_val, mask=o_mask)

    a_offs = tl.arange(0, BLOCK_A)
    a_mask = a_offs < action_dim
    act_val = tl.load(ring_pre_ptr + src_pre + obs_dim + a_offs, mask=a_mask, other=0).to(
        tl.float32
    )
    tl.store(out_actions_ptr + row64 * action_dim + a_offs, act_val, mask=a_mask)

    if HAS_CRITIC:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < critic_dim
        c_val = tl.load(
            ring_pre_ptr + src_pre + obs_dim + action_dim + c_offs, mask=c_mask, other=0
        ).to(tl.float32)
        tl.store(out_critic_ptr + row64 * critic_dim + c_offs, c_val, mask=c_mask)
        nc_val = tl.load(ring_post_ptr + src_post + obs_dim + c_offs, mask=c_mask, other=0).to(
            tl.float32
        )
        tl.store(out_next_critic_ptr + row64 * critic_dim + c_offs, nc_val, mask=c_mask)

    sc_base = src_row * 3
    tl.store(out_rewards_ptr + row64, tl.load(ring_scalars_ptr + sc_base + 0))
    tl.store(out_dones_ptr + row64, tl.load(ring_scalars_ptr + sc_base + 1))
    tl.store(out_truncated_ptr + row64, tl.load(ring_scalars_ptr + sc_base + 2))


_write_pre_step = _write_pre_step_fn
_write_post_step = _write_post_step_fn
_advance_write_cursor = _advance_write_cursor_fn
_post_step_tail = _post_step_tail_fn
_sample_and_gather = _sample_and_gather_fn


def _block_size(dim: int) -> int:
    return max(16, int(triton.next_power_of_2(max(dim, 1))))


def launch_write_pre_step(
    *,
    obs_actor: torch.Tensor,
    obs_critic: torch.Tensor | None,
    action: torch.Tensor,
    ring_pre: torch.Tensor,
    write_cursor: torch.Tensor,
    num_envs: int,
    obs_dim: int,
    action_dim: int,
    critic_dim: int,
) -> None:
    """Launch fused pre-step write of ``(s_t, a_t)`` into ``ring_pre[write_cursor]``."""
    has_critic = critic_dim > 0 and obs_critic is not None
    critic_arg = obs_critic if has_critic else obs_actor
    pre_width = obs_dim + action_dim + (critic_dim if has_critic else 0)
    block_o = _block_size(obs_dim)
    block_a = _block_size(action_dim)
    block_c = _block_size(critic_dim) if has_critic else 16
    _write_pre_step[(num_envs,)](
        obs_actor,
        critic_arg,
        action,
        ring_pre,
        write_cursor,
        num_envs,
        obs_dim,
        action_dim,
        critic_dim,
        pre_width,
        HAS_CRITIC=has_critic,
        BLOCK_O=block_o,
        BLOCK_A=block_a,
        BLOCK_C=block_c,
        num_warps=4,
    )


def launch_write_post_step(
    *,
    next_obs_actor: torch.Tensor,
    next_obs_critic: torch.Tensor | None,
    reward: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    done: torch.Tensor,
    ring_post: torch.Tensor,
    ring_scalars: torch.Tensor,
    write_cursor: torch.Tensor,
    num_envs: int,
    obs_dim: int,
    critic_dim: int,
) -> None:
    """Launch fused post-step write of ``(s'_{t+1}, r_t, done_t, trunc_boot_t)``."""
    has_critic = critic_dim > 0 and next_obs_critic is not None
    critic_arg = next_obs_critic if has_critic else next_obs_actor
    post_width = obs_dim + (critic_dim if has_critic else 0)
    block_o = _block_size(obs_dim)
    block_c = _block_size(critic_dim) if has_critic else 16
    _write_post_step[(num_envs,)](
        next_obs_actor,
        critic_arg,
        reward,
        terminated,
        truncated,
        done,
        ring_post,
        ring_scalars,
        write_cursor,
        num_envs,
        obs_dim,
        critic_dim,
        post_width,
        HAS_CRITIC=has_critic,
        BLOCK_O=block_o,
        BLOCK_C=block_c,
        num_warps=4,
    )


def launch_post_step_tail(
    *,
    reward: torch.Tensor,
    done: torch.Tensor,
    truncated: torch.Tensor,
    write_cursor: torch.Tensor | None,
    filled_chunks: torch.Tensor | None,
    total_chunks: torch.Tensor | None,
    num_chunks: int,
    g_r: torch.Tensor | None,
    g_r_max: torch.Tensor | None,
    rms_mean: torch.Tensor | None,
    rms_var: torch.Tensor | None,
    rms_count: torch.Tensor | None,
    gamma: float,
    ep_return: torch.Tensor | None,
    ep_length: torch.Tensor | None,
    metrics_acc: torch.Tensor | None,
    num_envs: int,
) -> None:
    """Launch fused single-block tail: RewardNormalizer + DeviceCollectorMetrics + cursor advance."""
    update_cursor = (
        write_cursor is not None and filled_chunks is not None and total_chunks is not None
    )
    update_rn = (
        g_r is not None
        and g_r_max is not None
        and rms_mean is not None
        and rms_var is not None
        and rms_count is not None
    )
    update_metrics = ep_return is not None and ep_length is not None and metrics_acc is not None
    block = min(4096, _block_size(num_envs))
    dummy = reward
    _post_step_tail[(1,)](
        reward,
        done,
        truncated,
        write_cursor if update_cursor else dummy,
        filled_chunks if update_cursor else dummy,
        total_chunks if update_cursor else dummy,
        num_chunks,
        g_r if update_rn else dummy,
        g_r_max if update_rn else dummy,
        rms_mean if update_rn else dummy,
        rms_var if update_rn else dummy,
        rms_count if update_rn else dummy,
        float(gamma),
        ep_return if update_metrics else dummy,
        ep_length if update_metrics else dummy,
        metrics_acc if update_metrics else dummy,
        num_envs,
        UPDATE_CURSOR=update_cursor,
        UPDATE_REWARD_NORM=update_rn,
        UPDATE_METRICS=update_metrics,
        BLOCK=block,
        num_warps=8 if block >= 1024 else 4,
    )


def launch_sample_and_gather(
    *,
    ring_pre: torch.Tensor,
    ring_post: torch.Tensor,
    ring_scalars: torch.Tensor,
    learner_filled_chunks: torch.Tensor,
    learner_active_write_chunk: torch.Tensor,
    sample_step: torch.Tensor,
    out_batch: dict[str, torch.Tensor],
    seed: int,
    num_chunks: int,
    num_envs: int,
    exclude_chunks: int,
    obs_dim: int,
    action_dim: int,
    critic_dim: int,
    decay_step: int,
    min_weight: float,
) -> None:
    """Sample race-free replay indices on GPU and gather directly into learner batch tensors."""
    sample_count = int(out_batch["obs"].shape[0])
    has_critic = critic_dim > 0
    pre_width = obs_dim + action_dim + (critic_dim if has_critic else 0)
    post_width = obs_dim + (critic_dim if has_critic else 0)
    out_critic = out_batch["critic"] if has_critic else out_batch["obs"]
    out_next_critic = out_batch["next_critic"] if has_critic else out_batch["next_obs"]
    _sample_and_gather[(sample_count,)](
        ring_pre,
        ring_post,
        ring_scalars,
        learner_filled_chunks,
        learner_active_write_chunk,
        sample_step,
        out_batch["obs"],
        out_batch["next_obs"],
        out_batch["actions"],
        out_batch["rewards"],
        out_batch["dones"],
        out_batch["truncated"],
        out_critic,
        out_next_critic,
        int(seed) & 0x7FFFFFFF,
        num_chunks,
        num_envs,
        exclude_chunks,
        obs_dim,
        action_dim,
        critic_dim,
        pre_width,
        post_width,
        int(decay_step),
        float(min_weight),
        HAS_CRITIC=has_critic,
        HAS_AGE_BIAS=int(decay_step) != 0,
        BLOCK_O=_block_size(obs_dim),
        BLOCK_A=_block_size(action_dim),
        BLOCK_C=_block_size(critic_dim) if has_critic else 16,
        num_warps=4,
    )
    sample_step.add_(1)


__all__ = [
    "launch_post_step_tail",
    "launch_sample_and_gather",
    "launch_write_post_step",
    "launch_write_pre_step",
]
