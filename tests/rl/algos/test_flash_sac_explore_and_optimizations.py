"""Unit tests for FlashSAC explore_in_place, weight sync, and direct-replay optimizations."""

from __future__ import annotations

import pytest
import torch

from unilab.rl.algos.flash_sac.learner import FlashSACLearner
from unilab.rl.algos.flash_sac.network import FlashSACActor, FlashSACDoubleCritic
from unilab.rl.runtime.offpolicy.direct_replay import DirectDeviceReplay

_DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device_str", _DEVICES)
def test_actor_explore_in_place_branchless_and_weight_sync(device_str: str) -> None:
    device = torch.device(device_str)
    actor = FlashSACActor(num_blocks=2, input_dim=16, hidden_dim=32, action_dim=6, device=device)
    rollout = actor.build_rollout_copy(compile_inference=False)
    rollout.prepare_exploration_state(12, device=device)
    rollout.seed_exploration(99)

    obs = torch.randn(12, 16, device=device)
    out = torch.empty(12, 6, device=device)
    dones = torch.zeros(12, dtype=torch.bool, device=device)

    # Deterministic output matches tanh(mean)
    mean, _std = rollout.get_mean_and_std(obs, training=False)
    rollout.explore_in_place(obs, out, dones=dones, deterministic=True)
    torch.testing.assert_close(out, torch.tanh(mean))

    # Stochastic output respects action bounds & updates repeat_count in place at fixed address.
    noise_ptr = rollout._noise.data_ptr()
    rc_ptr = rollout._repeat_count.data_ptr()
    rt_ptr = rollout._repeat_target.data_ptr()
    out_ptr = out.data_ptr()

    rollout.explore_in_place(obs, out, dones=dones, deterministic=False)
    assert rollout._noise.data_ptr() == noise_ptr
    assert rollout._repeat_count.data_ptr() == rc_ptr
    assert rollout._repeat_target.data_ptr() == rt_ptr
    assert out.data_ptr() == out_ptr
    assert torch.isfinite(out).all() and (out.abs() <= 1.0).all()
    assert (rollout._repeat_count == 1).all()
    assert (rollout._repeat_target >= 1).all() and (
        rollout._repeat_target <= actor.noise_zeta_max
    ).all()

    prev_noise = rollout._noise.clone()
    dones.fill_(True)
    rollout.explore_in_place(obs, out, dones=dones, deterministic=False)
    assert not torch.equal(rollout._noise, prev_noise)
    assert (rollout._repeat_count == 1).all()

    # Weight sync copies both parameters and BN running buffers.
    with torch.no_grad():
        for param in actor.parameters():
            param.add_(0.25)
        actor.embedder.norm.running_mean.fill_(1.75)
        actor.embedder.norm.running_var.fill_(2.25)
    rollout.sync_rollout_actor_from(actor)
    for dst_p, src_p in zip(rollout.parameters(), actor.parameters(), strict=True):
        torch.testing.assert_close(dst_p, src_p)
    torch.testing.assert_close(rollout.embedder.norm.running_mean, actor.embedder.norm.running_mean)
    torch.testing.assert_close(rollout.embedder.norm.running_var, actor.embedder.norm.running_var)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
def test_actor_explore_in_place_cuda_graph_capture() -> None:
    device = torch.device("cuda:0")
    actor = FlashSACActor(2, 32, 64, 8, device=device)
    rollout = actor.build_rollout_copy(compile_inference=False)
    rollout.prepare_exploration_state(64, device=device)
    rollout.seed_exploration(123)
    obs = torch.randn(64, 32, device=device)
    out = torch.empty(64, 8, device=device)
    dones = torch.zeros(64, dtype=torch.bool, device=device)

    rollout.explore_in_place(obs, out, dones=dones, use_amp=True)
    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        rollout.explore_in_place(obs, out, dones=dones, use_amp=True)
    g.replay()
    g.replay()
    torch.cuda.synchronize(device)
    assert rollout._rng_counter.item() == 3
    assert torch.isfinite(out).all() and (out.abs() <= 1.0).all()


@pytest.mark.parametrize("device_str", _DEVICES)
def test_critic_forward_slice_and_values_only_match_full_forward(device_str: str) -> None:
    device = torch.device(device_str)
    torch.manual_seed(0)
    critic = FlashSACDoubleCritic(
        num_blocks=2, input_dim=14, hidden_dim=32, num_bins=11, min_v=-5.0, max_v=5.0, device=device
    )
    obs = torch.randn(16, 10, device=device)
    act = torch.tanh(torch.randn(16, 4, device=device))

    # Eval values_only parity
    full_vals, _ = critic(obs, act, training=False)
    fast_vals = critic.forward_values_only(obs, act, training=False)
    torch.testing.assert_close(fast_vals, full_vals, rtol=1e-5, atol=1e-5)

    # Training slice parity (Clone critic so BN running stats start identically!)
    import copy

    critic_ref = copy.deepcopy(critic)
    obs_all = torch.randn(32, 10, device=device)
    act_all = torch.tanh(torch.randn(32, 4, device=device))
    vals_ref, info_ref = critic_ref(obs_all, act_all, training=True)
    vals_s, lp_s = critic.forward_slice(
        obs_all, act_all, training=True, start_row=16, end_row=32, return_values=True
    )
    assert vals_s is not None
    torch.testing.assert_close(vals_s, vals_ref[:, 16:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lp_s, info_ref["log_prob"][:, 16:], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA direct update cycle test")
def test_learner_direct_update_cycle_and_device_cosine_lr() -> None:
    device = torch.device("cuda:0")
    learner = FlashSACLearner(
        obs_dim=8,
        action_dim=4,
        critic_obs_dim=12,
        device="cuda:0",
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=11,
        learning_rate_init=1e-4,
        learning_rate_peak=3e-4,
        learning_rate_end=1e-4,
        learning_rate_warmup_steps=4,
        learning_rate_decay_steps=20,
        use_amp=True,
        use_compile=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    replay = DirectDeviceReplay(
        num_chunks=8,
        num_envs=16,
        obs_dim=8,
        action_dim=4,
        critic_dim=12,
        device=device,
        storage_dtype="float16",
        seed=1,
    )
    replay.ring_pre.normal_()
    replay.ring_post.normal_()
    replay.ring_scalars.zero_()
    replay.ring_scalars[:, :, 0].normal_()
    replay.filled_chunks.fill_(8)
    replay.snapshot_cursors_for_learner()

    learner.prepare_direct_update_cycle(
        replay,
        batch_size=16,
        updates_per_step=4,
        policy_frequency=2,
        target_frequency=1,
        policy_before_critic=False,
    )
    for _ in range(3):
        learner.replay_direct_update_cycle()
    metrics = learner.read_deferred_cycle_metrics()
    assert "Loss/critic" in metrics and "Loss/actor" in metrics
    # Verify device LR epochs match Python scheduler epochs!
    assert learner._device_lr_epochs[id(learner.critic_optimizer)].item() == 12
    assert learner.critic_scheduler.last_epoch == 12
    assert learner._device_lr_epochs[id(learner.actor_optimizer)].item() == 6
    assert learner.actor_scheduler.last_epoch == 6
    learner.release_cuda_graphs()
    assert learner._direct_cycle_graph is None
