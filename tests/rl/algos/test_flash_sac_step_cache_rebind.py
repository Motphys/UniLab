"""Unit tests for FlashSAC whole-cycle LR and fused-step cache rebinding."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from unilab.rl.algos.common.flat_adam import FlatAdam
from unilab.rl.algos.flash_sac.learner import FlashSACLearner


def _make_learner(device: str = "cpu", **kwargs: Any) -> FlashSACLearner:
    defaults: dict[str, Any] = {
        "obs_dim": 4,
        "action_dim": 2,
        "critic_obs_dim": 6,
        "actor_hidden_dim": 8,
        "critic_hidden_dim": 8,
        "actor_num_blocks": 1,
        "critic_num_blocks": 1,
        "num_atoms": 5,
        "device": device,
        "use_amp": False,
        "use_compile": False,
        "compile_full_objectives": False,
        "use_whole_cycle_cuda_graph": False,
        "fuse_learner_steps": False,
    }
    defaults.update(kwargs)
    return FlashSACLearner(**defaults)


def _make_batch(batch_size: int = 8) -> dict[str, torch.Tensor]:
    return {
        "obs": torch.randn(batch_size, 4),
        "critic": torch.randn(batch_size, 6),
        "actions": torch.tanh(torch.randn(batch_size, 2)),
        "rewards": torch.randn(batch_size),
        "next_obs": torch.randn(batch_size, 4),
        "next_critic": torch.randn(batch_size, 6),
        "dones": torch.zeros(batch_size),
        "truncated": torch.zeros(batch_size),
    }


class _ExplodingFusedStep:
    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self._optimizer = optimizer
        self.called = False

    def step(self, **kwargs: Any) -> None:
        self.called = True
        raise AssertionError("stale FusedAdamRenormPolyak must never execute on new optimizer")


def test_prepare_lr_specs_populates_new_optimizer_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    learner = _make_learner()
    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), lr=3e-4)
    learner.critic_optimizer = torch.optim.Adam(learner.critic.parameters(), lr=3e-4)
    learner.temperature_optimizer = torch.optim.Adam(learner.temperature.parameters(), lr=3e-4)
    learner._device_type = "cuda"

    launched: list[torch.Tensor] = []
    fake_kernels = types.ModuleType("unilab.rl.algos.common.kernels")
    fake_kernels.launch_cosine_lr_step = lambda **kwargs: launched.append(kwargs["epoch"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "unilab.rl.algos.common.kernels", fake_kernels)
    learner._prepare_update_cycle_lr_specs(updates_per_step=2, policy_frequency=1)

    for opt in (
        learner.actor_optimizer,
        learner.critic_optimizer,
        learner.temperature_optimizer,
    ):
        assert id(opt) in learner._device_lr_epochs
        assert id(opt) in learner._device_lr_tensors
    assert len(launched) == 3


def test_update_actor_and_critic_never_run_stale_fused_step_on_new_optimizer() -> None:
    learner = _make_learner()
    old_actor_opt = learner.actor_optimizer
    stale_actor = _ExplodingFusedStep(old_actor_opt)
    learner._actor_fused_step = stale_actor  # type: ignore[assignment]
    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), lr=1e-3)
    before_actor = [p.detach().clone() for p in learner.actor.parameters()]

    learner.update_actor(_make_batch(), read_metrics=False)

    assert stale_actor.called is False
    assert learner._actor_fused_step is None
    assert any(
        not torch.equal(before, after)
        for before, after in zip(before_actor, learner.actor.parameters(), strict=True)
    )
    assert id(learner.actor_optimizer) in learner._device_lr_epochs

    learner = _make_learner()
    stale_critic = _ExplodingFusedStep(learner.critic_optimizer)
    learner._critic_fused_step = stale_critic  # type: ignore[assignment]
    learner.critic_optimizer = torch.optim.Adam(learner.critic.parameters(), lr=1e-3)
    before_critic = [p.detach().clone() for p in learner.critic.parameters()]

    learner.update_critic(_make_batch(), read_metrics=False)

    assert stale_critic.called is False
    assert learner._critic_fused_step is None
    assert any(
        not torch.equal(before, after)
        for before, after in zip(before_critic, learner.critic.parameters(), strict=True)
    )
    assert id(learner.critic_optimizer) in learner._device_lr_tensors


def test_step_cache_refresh_skips_cuda_graph_capture() -> None:
    learner = _make_learner()
    new_opt = torch.optim.Adam(learner.actor.parameters(), lr=1e-3)
    learner.actor_optimizer = new_opt
    learner._capture_update_cycle = True
    try:
        learner._ensure_step_optimizer_caches()
        assert id(new_opt) not in learner._device_lr_epochs
    finally:
        learner._capture_update_cycle = False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FlatAdam fused-step test")
def test_flat_adam_replacement_rebuilds_fused_step_on_cuda() -> None:
    learner = _make_learner(
        device="cuda:0",
        use_amp=True,
        amp_dtype="bf16",
        use_compile=True,
        compile_full_objectives=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    old_opt = learner.actor_optimizer
    learner.actor_optimizer = FlatAdam(learner.actor.parameters(), lr=learner._lr_peak)
    learner.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        learner.actor_optimizer, learner._lr_schedule_fn
    )
    learner._prepare_update_cycle_lr_specs(updates_per_step=2, policy_frequency=1)

    assert id(learner.actor_optimizer) in learner._device_lr_epochs
    assert id(learner.actor_optimizer) in learner._device_lr_tensors
    if learner._actor_fused_step is not None:
        assert learner._actor_fused_step._optimizer is learner.actor_optimizer
        assert learner._actor_fused_step._optimizer is not old_opt
