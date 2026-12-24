"""Unit tests for DirectDeviceReplay, DeviceRewardNormalizer, and DeviceCollectorMetrics."""

from __future__ import annotations

import pytest
import torch

from unilab.rl.algos.flash_sac.learner import RewardNormalizer
from unilab.rl.runtime.offpolicy.direct_replay import (
    DeviceCollectorMetrics,
    DeviceRewardNormalizer,
    DirectDeviceReplay,
)

_DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device_str", _DEVICES)
def test_device_reward_normalizer_matches_reference(device_str: str) -> None:
    device = torch.device(device_str)
    num_envs = 64
    ref = RewardNormalizer(gamma=0.99, g_max=5.0, device=device)
    dev = DeviceRewardNormalizer(num_envs=num_envs, gamma=0.99, g_max=5.0, device=device)

    torch.manual_seed(13)
    for _ in range(30):
        rewards = torch.randn(num_envs, device=device) * 2.0 + 0.5
        dones = torch.rand(num_envs, device=device) < 0.08
        ref.update_from_transitions(rewards, dones.float())
        dev.update_step(rewards, dones)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    torch.testing.assert_close(dev.g_r, ref.g_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dev.g_r_max, ref.g_r_max, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dev.rms_mean, ref.rms.mean, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dev.rms_var, ref.rms.var, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dev.rms_count, ref.rms.count, rtol=1e-5, atol=1e-5)

    sample_rewards = torch.randn(32, device=device)
    torch.testing.assert_close(
        dev.normalize(sample_rewards), ref.normalize(sample_rewards), rtol=1e-5, atol=1e-5
    )

    # Sync back to a fresh learner normalizer and verify round-trip.
    target = RewardNormalizer(gamma=0.99, g_max=5.0, device=device)
    dev.sync_full_to_learner(target)
    torch.testing.assert_close(target.rms.mean, dev.rms_mean)
    torch.testing.assert_close(target.rms.var, dev.rms_var)
    torch.testing.assert_close(target.rms.count, dev.rms_count)
    torch.testing.assert_close(target.g_r_max, dev.g_r_max)
    torch.testing.assert_close(target.g_r, dev.g_r)

    restored = DeviceRewardNormalizer(num_envs=num_envs, gamma=0.99, g_max=5.0, device=device)
    restored.load_from_learner(target)
    torch.testing.assert_close(restored.g_r, dev.g_r)
    torch.testing.assert_close(restored.rms_var, dev.rms_var)


@pytest.mark.parametrize("device_str", _DEVICES)
@pytest.mark.parametrize("asymmetric", [False, True])
def test_direct_replay_transition_ordering_and_race_free_exclusion(
    device_str: str, asymmetric: bool
) -> None:
    device = torch.device(device_str)
    num_chunks, num_envs, obs_dim, act_dim = 6, 32, 12, 4
    critic_dim = 20 if asymmetric else 0
    replay = DirectDeviceReplay(
        num_chunks=num_chunks,
        num_envs=num_envs,
        obs_dim=obs_dim,
        action_dim=act_dim,
        critic_dim=critic_dim,
        device=device,
        storage_dtype="float16",
        seed=9,
    )
    metrics = DeviceCollectorMetrics(num_envs=num_envs, device=device)
    rn = DeviceRewardNormalizer(num_envs=num_envs, gamma=0.99, g_max=5.0, device=device)

    obs = torch.zeros(num_envs, obs_dim, device=device)
    crit = torch.zeros(num_envs, critic_dim, device=device) if asymmetric else obs
    act = torch.zeros(num_envs, act_dim, device=device)
    nobs = torch.zeros(num_envs, obs_dim, device=device)
    ncrit = torch.zeros(num_envs, critic_dim, device=device) if asymmetric else nobs
    rew = torch.zeros(num_envs, device=device)
    term = torch.zeros(num_envs, dtype=torch.bool, device=device)
    trunc = torch.zeros(num_envs, dtype=torch.bool, device=device)
    done = torch.zeros(num_envs, dtype=torch.bool, device=device)

    # Write past capacity to exercise wrap-around.
    for step in range(num_chunks + 2):
        obs.fill_(float(step))
        if asymmetric:
            crit.fill_(float(step) + 50.0)
        act.fill_(float(step) * 0.25)
        replay.write_pre_step(obs, crit, act)

        # Simulate env.step_in_place overwriting obs in-place with post-reset obs!
        obs.fill_(float(step + 500))
        if asymmetric:
            crit.fill_(float(step + 500))
        nobs.fill_(float(step) + 0.5)
        if asymmetric:
            ncrit.fill_(float(step) + 50.5)
        rew.fill_(float(step) + 0.125)
        term.zero_()
        trunc.zero_()
        term[0] = True
        trunc[0] = True  # Coinciding failure + time limit -> must NOT bootstrap
        trunc[1] = True  # Pure timeout -> must bootstrap
        done.copy_(term | trunc)

        replay.write_post_step(
            rew,
            nobs,
            ncrit,
            term,
            trunc,
            done,
            reward_normalizer=rn,
            metrics=metrics,
        )

    replay.snapshot_cursors_for_learner()
    active_chunk = int(replay.learner_active_write_chunk.item())
    assert active_chunk == (num_chunks + 2) % num_chunks
    assert int(replay.learner_filled_chunks.item()) == num_chunks

    # Poison the active write chunk: sampler must NEVER read from it!
    replay.ring_pre[active_chunk].fill_(-777.0)
    replay.ring_post[active_chunk].fill_(-777.0)
    replay.ring_scalars[active_chunk].fill_(-777.0)

    batch = replay.allocate_batch_buffers(256)
    replay.sample_into(batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    assert (batch["obs"][:, 0] >= 0.0).all()
    torch.testing.assert_close(batch["actions"][:, 0], batch["obs"][:, 0] * 0.25, rtol=0, atol=1e-2)
    torch.testing.assert_close(batch["next_obs"][:, 0], batch["obs"][:, 0] + 0.5, rtol=0, atol=1e-2)
    torch.testing.assert_close(batch["rewards"], batch["obs"][:, 0] + 0.125, rtol=0, atol=1e-5)
    if asymmetric:
        torch.testing.assert_close(
            batch["critic"][:, 0], batch["obs"][:, 0] + 50.0, rtol=0, atol=1e-2
        )
        torch.testing.assert_close(
            batch["next_critic"][:, 0], batch["obs"][:, 0] + 50.5, rtol=0, atol=1e-2
        )
    else:
        assert batch["critic"] is batch["obs"]
        assert batch["next_critic"] is batch["next_obs"]

    # Check timeout bootstrap encoding on non-poisoned chunk 0.
    assert replay.ring_scalars[0, 0, 1].item() == 1.0
    assert replay.ring_scalars[0, 0, 2].item() == 0.0
    assert replay.ring_scalars[0, 1, 1].item() == 1.0
    assert replay.ring_scalars[0, 1, 2].item() == 1.0

    snap = metrics.drain_to_host()
    assert snap.done_count == 2 * (num_chunks + 2)
    assert snap.timeout_count == 2 * (num_chunks + 2)
    assert snap.mean_episode_length == pytest.approx(1.0)
    # Second drain after reset returns empty counts.
    snap2 = metrics.drain_to_host()
    assert snap2.done_count == 0
    assert snap2.mean_return is None


@pytest.mark.parametrize("decay_step", [480, -480])
def test_direct_replay_cpu_age_biased_sampling(decay_step: int) -> None:
    """P1-5: CPU fallback honors decay_step age bias (positive=newest, negative=oldest)."""
    replay = DirectDeviceReplay(
        num_chunks=16,
        num_envs=32,
        obs_dim=4,
        action_dim=2,
        critic_dim=0,
        device="cpu",
        storage_dtype="float32",
        seed=11,
        decay_step=decay_step,
        min_weight=0.05,
    )
    obs = torch.zeros(32, 4)
    act = torch.zeros(32, 2)
    rew = torch.zeros(32)
    z = torch.zeros(32, dtype=torch.bool)
    for step in range(15):
        obs.fill_(float(step))
        replay.write_pre_step(obs, obs, act)
        replay.write_post_step(rew, obs, obs, z, z, z)
    replay.snapshot_cursors_for_learner()

    batch = replay.allocate_batch_buffers(4096)
    replay.sample_into(batch)
    mean_step = float(batch["obs"][:, 0].mean().item())
    # Uniform midpoint of chunks 0..14 is 7.0; full-span linear ramp shifts mean to ~9.3 / ~4.7.
    if decay_step > 0:
        assert mean_step > 8.5
    else:
        assert mean_step < 5.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture required")
def test_direct_replay_cuda_graph_capture_and_age_bias() -> None:
    device = torch.device("cuda:0")
    replay = DirectDeviceReplay(
        num_chunks=16,
        num_envs=32,
        obs_dim=8,
        action_dim=4,
        critic_dim=12,
        device=device,
        storage_dtype="float16",
        seed=5,
        decay_step=128,
        min_weight=0.05,
    )
    metrics = DeviceCollectorMetrics(num_envs=32, device=device)
    rn = DeviceRewardNormalizer(num_envs=32, gamma=0.99, g_max=5.0, device=device)
    obs = torch.ones(32, 8, device=device)
    crit = torch.ones(32, 12, device=device)
    act = torch.zeros(32, 4, device=device)
    nobs = torch.ones(32, 8, device=device)
    ncrit = torch.ones(32, 12, device=device)
    rew = torch.ones(32, device=device)
    term = torch.zeros(32, dtype=torch.bool, device=device)
    trunc = torch.zeros(32, dtype=torch.bool, device=device)
    done = torch.zeros(32, dtype=torch.bool, device=device)

    # Warmup Triton kernels
    replay.write_pre_step(obs, crit, act)
    replay.write_post_step(
        rew, nobs, ncrit, term, trunc, done, reward_normalizer=rn, metrics=metrics
    )
    replay.reset_cursors()
    rn.reset()
    metrics.reset()
    torch.cuda.synchronize(device)

    # Capture rollout tail into CUDA graph
    g_write = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_write):
        replay.write_pre_step(obs, crit, act)
        replay.write_post_step(
            rew, nobs, ncrit, term, trunc, done, reward_normalizer=rn, metrics=metrics
        )

    for step in range(12):
        obs.fill_(float(step))
        g_write.replay()
    replay.snapshot_cursors_for_learner()
    torch.cuda.synchronize(device)
    assert int(replay.learner_filled_chunks.item()) == 12
    assert int(replay.learner_active_write_chunk.item()) == 12

    # Capture age-biased sample_into into CUDA graph
    batch = replay.allocate_batch_buffers(2048)
    replay.sample_into(batch)
    torch.cuda.synchronize(device)
    g_samp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_samp):
        replay.sample_into(batch)
    g_samp.replay()
    torch.cuda.synchronize(device)

    # Positive decay_step biases heavily toward newer steps (mean > uniform midpoint 5.5).
    assert batch["obs"][:, 0].mean().item() > 6.5
