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


def test_prepare_lr_specs_populates_new_optimizer_ids_and_prunes_stale_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    learner = _make_learner()
    old_ids = (
        id(learner.actor_optimizer),
        id(learner.critic_optimizer),
        id(learner.temperature_optimizer),
    )
    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), lr=3e-4)
    learner.critic_optimizer = torch.optim.Adam(learner.critic.parameters(), lr=3e-4)
    learner.temperature_optimizer = torch.optim.Adam(learner.temperature.parameters(), lr=3e-4)
    learner._device_type = "cuda"

    launched: list[torch.Tensor] = []
    fake_kernels = types.ModuleType("unilab.rl.algos.common.kernels")
    fake_kernels.launch_cosine_lr_step = lambda **kwargs: launched.append(kwargs["epoch"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "unilab.rl.algos.common.kernels", fake_kernels)
    learner._prepare_update_cycle_lr_specs(updates_per_step=2, policy_frequency=1)

    current_ids = {
        id(learner.actor_optimizer),
        id(learner.critic_optimizer),
        id(learner.temperature_optimizer),
    }
    assert set(learner._device_lr_epochs) == current_ids
    assert set(learner._device_lr_tensors) == current_ids
    for old_id in old_ids:
        if old_id not in current_ids:
            assert old_id not in learner._device_lr_epochs
            assert old_id not in learner._device_lr_tensors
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


def test_optimizer_replacement_clears_stale_renorm_polyak_and_graphs_on_cpu() -> None:
    learner = _make_learner()
    stale_renorm_called = False
    stale_polyak_called = False

    def _stale_renorm() -> None:
        nonlocal stale_renorm_called
        stale_renorm_called = True
        raise AssertionError("stale RowRenormalizer must be cleared when optimizer changes")

    def _stale_polyak(_weight: torch.Tensor) -> None:
        nonlocal stale_polyak_called
        stale_polyak_called = True
        raise AssertionError("stale TableLerp must be cleared when critic optimizer changes")

    learner.actor.__dict__["normalize_parameters"] = _stale_renorm
    learner.critic.__dict__["normalize_parameters"] = _stale_renorm
    learner._target_polyak = _stale_polyak
    learner._update_cycle_graph = object()  # type: ignore[assignment]
    learner._direct_cycle_graph = object()  # type: ignore[assignment]

    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), lr=1e-3)
    learner.critic_optimizer = torch.optim.Adam(learner.critic.parameters(), lr=1e-3)

    learner.soft_update_target()
    assert stale_polyak_called is False
    assert learner._target_polyak is None
    assert learner._update_cycle_graph is None
    assert learner._direct_cycle_graph is None
    assert "normalize_parameters" not in learner.critic.__dict__
    assert "normalize_parameters" not in learner.actor.__dict__

    learner.update_actor(_make_batch(), read_metrics=False)
    assert stale_renorm_called is False


def test_disabled_parameter_normalization_preserves_noop_on_optimizer_replacement() -> None:
    learner = _make_learner(actor_normalize_parameters=False, critic_normalize_parameters=False)
    actor_noop = learner.actor.__dict__["normalize_parameters"]
    critic_noop = learner.critic.__dict__["normalize_parameters"]

    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), lr=1e-3)
    learner.critic_optimizer = torch.optim.Adam(learner.critic.parameters(), lr=1e-3)
    learner._ensure_step_optimizer_caches()

    assert learner.actor.__dict__["normalize_parameters"] is actor_noop
    assert learner.critic.__dict__["normalize_parameters"] is critic_noop


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FlatAdam fused-step test")
def test_flat_adam_replacement_rebuilds_fused_step_renorm_and_runs_whole_cycle_on_cuda() -> None:
    from unilab.rl.algos.flash_sac.kernels import RowRenormalizer

    learner = _make_learner(
        device="cuda:0",
        use_amp=True,
        amp_dtype="bf16",
        use_compile=True,
        compile_full_objectives=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    old_actor_opt = learner.actor_optimizer
    old_critic_opt = learner.critic_optimizer
    old_actor_renorm = learner.actor.__dict__["normalize_parameters"]
    old_critic_fused = learner._critic_fused_step
    assert isinstance(old_actor_renorm, RowRenormalizer)
    assert learner._actor_fused_step is not None
    assert old_critic_fused is not None

    # Replace actor optimizer with a fresh FlatAdam (which relocates parameter pointers).
    learner.actor_optimizer = FlatAdam(learner.actor.parameters(), lr=learner._lr_peak)
    learner.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        learner.actor_optimizer, learner._lr_schedule_fn
    )
    learner._prepare_update_cycle_lr_specs(updates_per_step=2, policy_frequency=1)

    assert id(learner.actor_optimizer) in learner._device_lr_epochs
    assert id(learner.actor_optimizer) in learner._device_lr_tensors
    assert id(old_actor_opt) not in learner._device_lr_epochs
    assert learner._actor_fused_step is not None
    assert learner._actor_fused_step._optimizer is learner.actor_optimizer
    assert learner._actor_fused_step._optimizer is not old_actor_opt
    # Critic fused step stays intact when only actor optimizer changes.
    assert learner._critic_fused_step is old_critic_fused
    new_actor_renorm = learner.actor.__dict__["normalize_parameters"]
    assert isinstance(new_actor_renorm, RowRenormalizer)
    assert new_actor_renorm is not old_actor_renorm

    # Execute a full whole-cycle CUDA graph step to verify live execution updates new weights.
    batch = {k: v.to("cuda:0") for k, v in _make_batch(batch_size=16).items()}
    before_actor = [p.detach().clone() for p in learner.actor.parameters()]
    old_step_before = float(old_actor_opt._step.item())  # type: ignore[attr-defined]
    learner.update_cycle(
        batch,
        updates_per_step=2,
        policy_frequency=1,
        target_frequency=1,
        policy_before_critic=False,
    )
    torch.cuda.synchronize()
    assert float(old_actor_opt._step.item()) == old_step_before  # type: ignore[attr-defined]
    assert float(learner.actor_optimizer._step.item()) > 0.0  # type: ignore[attr-defined]
    assert any(
        not torch.equal(before, after)
        for before, after in zip(before_actor, learner.actor.parameters(), strict=True)
    )

    # Now replace actor optimizer with plain capturable Adam while replacing critic optimizer
    # with a fresh FlatAdam: critic must keep/rebuild fused steps + Polyak independently!
    learner.actor_optimizer = torch.optim.Adam(
        learner.actor.parameters(), lr=learner._lr_peak, fused=True, capturable=True
    )
    learner.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        learner.actor_optimizer, learner._lr_schedule_fn
    )
    learner.critic_optimizer = FlatAdam(learner.critic.parameters(), lr=learner._lr_peak)
    learner.critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
        learner.critic_optimizer, learner._lr_schedule_fn
    )
    before_critic = [p.detach().clone() for p in learner.critic.parameters()]
    learner.update_cycle(
        batch,
        updates_per_step=2,
        policy_frequency=1,
        target_frequency=1,
        policy_before_critic=False,
    )
    torch.cuda.synchronize()
    assert learner._actor_fused_step is None
    assert learner._critic_fused_step is not None
    assert learner._critic_fused_step._optimizer is learner.critic_optimizer
    assert learner._critic_fused_step._optimizer is not old_critic_opt
    assert any(
        not torch.equal(before, after)
        for before, after in zip(before_critic, learner.critic.parameters(), strict=True)
    )
    learner.release_cuda_graphs()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA custom head renorm fallback test")
def test_custom_head_normalize_parameters_falls_back_cleanly_on_cuda() -> None:
    class _CustomNormHead(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.norm_calls = 0

        def normalize_parameters(self) -> None:
            self.norm_calls += 1

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

        def forward(self, x: torch.Tensor) -> Any:
            return self.inner(x)

    learner = _make_learner(
        device="cuda:0",
        use_amp=True,
        amp_dtype="bf16",
        use_compile=True,
        compile_full_objectives=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    custom_head = _CustomNormHead(learner.actor.predictor)
    learner.actor.predictor = custom_head  # type: ignore[assignment]
    learner.actor_optimizer = FlatAdam(learner.actor.parameters(), lr=learner._lr_peak)
    learner.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        learner.actor_optimizer, learner._lr_schedule_fn
    )

    learner._ensure_step_optimizer_caches()
    assert learner._actor_fused_step is None
    assert "normalize_parameters" not in learner.actor.__dict__

    batch = {k: v.to("cuda:0") for k, v in _make_batch(batch_size=8).items()}
    learner.update_actor(batch, read_metrics=False)
    torch.cuda.synchronize()
    assert custom_head.norm_calls == 1
    learner.release_cuda_graphs()
