"""Fused FlashSAC learner steps on the NVIDIA CUDA whole-cycle path (#2689, #2690, #2691)."""

from __future__ import annotations

import copy
from typing import Any
from unittest import mock

import pytest
import torch

from unilab.rl.algos.common.flat_adam import FlatAdam
from unilab.rl.algos.flash_sac.layers import (
    EnsembleBlockLinear,
    EnsembleUnitBatchNorm,
    EnsembleUnitLinear,
    UnitBatchNorm,
)
from unilab.rl.algos.flash_sac.learner import FlashSACLearner
from unilab.rl.algos.flash_sac.network import FlashSACActor, FlashSACDoubleCritic

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only whole-cycle path")
_MODULES = ("actor", "critic", "target_critic", "temperature")
_OPTIMIZERS = ("actor_optimizer", "critic_optimizer", "temperature_optimizer")
_CYCLE = {
    "updates_per_step": 4,
    "policy_frequency": 2,
    "target_frequency": 1,
    "policy_before_critic": False,
}


def _cuda_learner(**overrides: Any) -> FlashSACLearner:
    kwargs: dict[str, Any] = {
        "obs_dim": 4,
        "action_dim": 2,
        "critic_obs_dim": 6,
        "actor_hidden_dim": 16,
        "critic_hidden_dim": 16,
        "actor_num_blocks": 1,
        "critic_num_blocks": 1,
        "num_atoms": 5,
        "device": "cuda:0",
        "use_compile": True,
    }
    kwargs.update(overrides)
    return FlashSACLearner(**kwargs)


def _batch(rows: int, device: str = "cuda:0") -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(5)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, generator=generator)

    return {
        "obs": randn(rows, 4),
        "critic": randn(rows, 6),
        "actions": torch.tanh(randn(rows, 2)),
        "rewards": randn(rows),
        "next_obs": randn(rows, 4),
        "next_critic": randn(rows, 6),
        "dones": torch.zeros(rows, device=device),
        "truncated": torch.zeros(rows, device=device),
    }


def _cycle(learner: FlashSACLearner, seed: int, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    torch.manual_seed(seed)
    learner.update_cycle(batch, **_CYCLE)
    return learner.read_deferred_cycle_metrics()


def _assert_same_learners(left: FlashSACLearner, right: FlashSACLearner, *, atol: float) -> None:
    for name in _MODULES:
        torch.testing.assert_close(
            getattr(left, name).state_dict(),
            getattr(right, name).state_dict(),
            rtol=1e-4,
            atol=atol,
        )
    for name in _OPTIMIZERS:
        left_state = list(getattr(left, name).state.values())
        right_state = list(getattr(right, name).state.values())
        assert len(left_state) == len(right_state)
        for entry_left, entry_right in zip(left_state, right_state, strict=True):
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(entry_left[key], entry_right[key], rtol=1e-4, atol=atol)


def _sync_modules(target: FlashSACLearner, source: FlashSACLearner) -> None:
    for name in _MODULES:
        getattr(target, name).load_state_dict(getattr(source, name).state_dict())


# --- FlatAdam ---------------------------------------------------------------------


@_CUDA
def test_flat_adam_matches_capturable_fused_adam_and_shares_checkpoints() -> None:
    torch.manual_seed(0)
    shapes = [(16, 8), (8,), (1,), (3, 5, 7)]

    def build(optimizer_type: type[torch.optim.Optimizer]) -> tuple[list, torch.optim.Optimizer]:
        torch.manual_seed(0)
        parameters = [torch.randn(shape, device="cuda") for shape in shapes]
        return parameters, optimizer_type(parameters, lr=3e-4)

    def arm(optimizer: torch.optim.Optimizer, found_inf: torch.Tensor) -> None:
        optimizer.found_inf = found_inf
        optimizer.grad_scale = torch.ones((), device="cuda")

    def stock_adam(parameters: list, lr: float) -> torch.optim.Optimizer:
        return torch.optim.Adam(parameters, lr=lr, fused=True, capturable=True)

    reference_params, reference = build(stock_adam)
    flat_params, flat = build(FlatAdam)
    assert flat_params[0].grad is not None
    assert flat_params[0].grad.data_ptr() == flat._flat["g"].data_ptr()
    for step in range(5):
        torch.manual_seed(step)
        gradients = [torch.randn_like(parameter) for parameter in reference_params]
        found_inf = torch.zeros((), device="cuda")
        for parameter, gradient in zip(reference_params, gradients, strict=True):
            parameter.grad = gradient.clone()
        for parameter, gradient in zip(flat_params, gradients, strict=True):
            # Plain tensors rather than flat views: the optimizer has to fold them in.
            parameter.grad = gradient.clone()
        arm(reference, found_inf)
        arm(flat, found_inf)
        reference.step()
        flat.step()
        for expected, actual in zip(reference_params, flat_params, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    # A non-finite loss skips the step: parameters, moments and counters stay put.
    found_inf = torch.ones((), device="cuda")
    for parameter in flat_params:
        parameter.grad = torch.full_like(parameter, float("nan"))
    before = [parameter.detach().clone() for parameter in flat_params]
    moments = [entry["exp_avg"].clone() for entry in flat.state.values()]
    counts = [entry["step"].item() for entry in flat.state.values()]
    arm(flat, found_inf)
    flat.step()
    for parameter, saved in zip(flat_params, before, strict=True):
        torch.testing.assert_close(parameter, saved, rtol=0, atol=0)
    for entry, saved in zip(flat.state.values(), moments, strict=True):
        torch.testing.assert_close(entry["exp_avg"], saved, rtol=0, atol=0)
    assert [entry["step"].item() for entry in flat.state.values()] == counts

    # The checkpoint is the fused Adam layout: one step tensor per parameter, so a
    # stock Adam that resumes it advances each counter exactly once per step.
    state = flat.state_dict()
    assert len({id(entry["step"]) for entry in state["state"].values()}) == len(shapes)
    reference.load_state_dict(state)
    torch.manual_seed(99)
    resumed = [torch.randn_like(parameter) for parameter in reference_params]
    for parameter, gradient in zip(reference_params, resumed, strict=True):
        parameter.grad = gradient.clone()
    for parameter, gradient in zip(flat_params, resumed, strict=True):
        parameter.grad = gradient.clone()
    arm(reference, torch.zeros((), device="cuda"))
    arm(flat, torch.zeros((), device="cuda"))
    reference.step()
    flat.step()
    assert [entry["step"].item() for entry in reference.state.values()] == [6.0] * len(shapes)
    for expected, actual in zip(reference_params, flat_params, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    flat.load_state_dict(reference.state_dict())
    assert [entry["step"].item() for entry in flat.state.values()] == [6.0] * len(shapes)


# --- contiguous block weight gradients (#2690) -------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_block_linear_matches_the_einsum_path_exactly(device: str) -> None:
    torch.manual_seed(0)
    ensemble, rows, inputs, outputs = 2, 16, 8, 32
    reference = EnsembleUnitLinear(ensemble, inputs, outputs).to(device)
    block = EnsembleBlockLinear(ensemble, inputs, outputs).to(device)
    block.load_state_dict(reference.state_dict())
    gradient = torch.randn(ensemble, rows, outputs, device=device)

    rows_input = torch.randn(rows, inputs, device=device)

    def run(module: EnsembleUnitLinear) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x = rows_input.clone().requires_grad_()
        # The critic feeds an expanded view of the joined rows.
        out = module(x.unsqueeze(0).expand(ensemble, -1, -1))
        out.backward(gradient)
        return x.grad, module.weight.grad

    reference_x_grad, reference_w_grad = run(reference)
    block_x_grad, block_w_grad = run(block)
    # cuBLAS is bitwise; the CPU GEMM backends differ in their summation order.
    tolerance = {"rtol": 0, "atol": 0} if device == "cuda" else {"rtol": 1e-4, "atol": 1e-6}
    torch.testing.assert_close(block_x_grad, reference_x_grad, **tolerance)
    torch.testing.assert_close(block_w_grad, reference_w_grad, **tolerance)
    assert block_w_grad is not None and block_w_grad.is_contiguous()

    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference_x_grad, reference_w_grad = run(reference)
            block_x_grad, block_w_grad = run(block)
        torch.testing.assert_close(block_x_grad, reference_x_grad, rtol=0, atol=0)
        torch.testing.assert_close(block_w_grad, reference_w_grad, rtol=0, atol=0)
        assert block_w_grad is not None
        assert block_w_grad.dtype == torch.float32 and block_w_grad.is_contiguous()

    # A frozen critic (the fused actor update) yields no weight gradient.
    reference.weight.grad = None
    block.weight.grad = None
    for module in (reference, block):
        module.weight.requires_grad_(False)
    reference_x_grad, reference_w_grad = run(reference)
    block_x_grad, block_w_grad = run(block)
    assert reference_w_grad is None and block_w_grad is None
    torch.testing.assert_close(block_x_grad, reference_x_grad, **tolerance)


def test_residual_blocks_use_the_block_linear() -> None:
    critic = FlashSACDoubleCritic(
        num_blocks=2, input_dim=7, hidden_dim=8, num_bins=5, min_v=-1, max_v=1
    )
    linears = [
        type(module) for module in critic.modules() if isinstance(module, EnsembleUnitLinear)
    ]
    assert linears.count(EnsembleBlockLinear) == 4
    assert linears.count(EnsembleUnitLinear) == 2  # embedder and categorical head


# --- fused kernels (#2689) ---------------------------------------------------------


@_CUDA
def test_row_renormalizer_matches_the_eager_walk() -> None:
    triton = pytest.importorskip("triton")  # noqa: F841
    from unilab.rl.algos.flash_sac.kernels import RowRenormalizer

    for module in (
        FlashSACActor(num_blocks=2, input_dim=6, hidden_dim=16, action_dim=3, device="cuda"),
        FlashSACDoubleCritic(
            num_blocks=2, input_dim=9, hidden_dim=16, num_bins=5, min_v=-1, max_v=1, device="cuda"
        ),
    ):
        torch.manual_seed(0)
        reference = copy.deepcopy(module)
        with torch.no_grad():
            for parameter, other in zip(module.parameters(), reference.parameters(), strict=True):
                parameter.copy_(other * 1.5 + 0.25)
                other.copy_(parameter)
        reference.normalize_parameters()
        renormalizer = RowRenormalizer.build(module)
        assert renormalizer is not None
        renormalizer()
        for parameter, other in zip(module.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, other, rtol=1e-5, atol=1e-6)

    # Rows wider than the single-block kernel fall back to the eager walk.
    wide = FlashSACActor(num_blocks=1, input_dim=8, hidden_dim=2048, action_dim=2, device="cuda")
    assert RowRenormalizer.build(wide) is None


@_CUDA
def test_table_lerp_matches_per_parameter_lerp() -> None:
    pytest.importorskip("triton")
    from unilab.rl.algos.common.kernels import TableLerp

    torch.manual_seed(0)
    sources = [torch.randn(shape, device="cuda") for shape in ((16, 8), (5,), (1,), (3000,))]
    targets = [torch.randn_like(source) for source in sources]
    reference = [target.clone() for target in targets]
    weight = torch.tensor(0.0037, device="cuda")
    TableLerp(targets, sources)(weight)
    for target, expected, source in zip(targets, reference, sources, strict=True):
        expected.lerp_(source, weight)
        torch.testing.assert_close(target, expected, rtol=1e-6, atol=1e-7)
    zero = torch.zeros((), device="cuda")
    TableLerp(targets, sources)(zero)
    for target, expected in zip(targets, reference, strict=True):
        torch.testing.assert_close(target, expected, rtol=1e-6, atol=1e-7)


# --- the fused learner on the whole-cycle path -------------------------------------


@_CUDA
def test_fused_whole_cycle_learner_matches_the_stock_learner() -> None:
    torch.manual_seed(0)
    stock = _cuda_learner()
    fused = _cuda_learner(fuse_learner_steps=True)
    _sync_modules(fused, stock)
    assert all(isinstance(getattr(fused, name), FlatAdam) for name in _OPTIMIZERS)
    assert all(type(getattr(stock, name)) is not FlatAdam for name in _OPTIMIZERS)
    from unilab.rl.algos.flash_sac.kernels import RowRenormalizer

    assert isinstance(fused.actor.__dict__["normalize_parameters"], RowRenormalizer)
    assert isinstance(fused.critic.__dict__["normalize_parameters"], RowRenormalizer)
    assert fused._target_polyak is not None
    batch = _batch(16)

    for step in range(3):
        stock_metrics = _cycle(stock, 100 + step, batch)
        fused_metrics = _cycle(fused, 100 + step, batch)
        assert fused._update_cycle_graph is not None
        for key, value in stock_metrics.items():
            assert fused_metrics[key] == pytest.approx(value, rel=1e-4, abs=1e-5)
    _assert_same_learners(stock, fused, atol=1e-6)

    # A non-finite critic loss skips the critic step and the Polyak update in the graph.
    critic_before = [parameter.detach().clone() for parameter in fused.critic.parameters()]
    target_before = [parameter.detach().clone() for parameter in fused.target_critic.parameters()]
    moments = [entry["exp_avg"].clone() for entry in fused.critic_optimizer.state.values()]
    counts = [entry["step"].item() for entry in fused.critic_optimizer.state.values()]
    bad = {key: value.clone() for key, value in batch.items()}
    bad["rewards"] = torch.full_like(batch["rewards"], float("nan"))
    metrics = _cycle(fused, 7, bad)
    assert metrics["Loss/critic"] != metrics["Loss/critic"]  # NaN
    for parameter, saved in zip(fused.critic.parameters(), critic_before, strict=True):
        torch.testing.assert_close(parameter, saved, rtol=1e-4, atol=1e-6)
    for parameter, saved in zip(fused.target_critic.parameters(), target_before, strict=True):
        torch.testing.assert_close(parameter, saved, rtol=0, atol=0)
    for entry, saved in zip(fused.critic_optimizer.state.values(), moments, strict=True):
        torch.testing.assert_close(entry["exp_avg"], saved, rtol=0, atol=0)
    assert [entry["step"].item() for entry in fused.critic_optimizer.state.values()] == counts
    assert fused._critic_update_finite.item() == 0.0

    # A fused-written checkpoint resumes in a stock learner and in a fused one alike.
    state = fused.get_state_dict()
    stock_resume = _cuda_learner()
    fused_resume = _cuda_learner(fuse_learner_steps=True)
    stock_resume.load_state_dict(copy.deepcopy(state))
    fused_resume.load_state_dict(copy.deepcopy(state))
    _cycle(stock_resume, 200, batch)
    _cycle(fused_resume, 200, batch)
    _cycle(stock_resume, 201, batch)
    _cycle(fused_resume, 201, batch)
    _assert_same_learners(stock_resume, fused_resume, atol=1e-6)


@_CUDA
def test_fused_learner_eager_fallback_matches_the_stock_fallback() -> None:
    torch.manual_seed(0)
    stock = _cuda_learner()
    fused = _cuda_learner(fuse_learner_steps=True)
    _sync_modules(fused, stock)
    # A failed capture keeps the compiled objectives and runs the cycle eagerly.
    for learner in (stock, fused):
        learner._update_cycle_capture_failed = True
    batch = _batch(16)
    for step in range(2):
        torch.manual_seed(300 + step)
        stock.update_cycle(batch, **_CYCLE)
        torch.manual_seed(300 + step)
        fused.update_cycle(batch, **_CYCLE)
        stock.read_deferred_cycle_metrics()
        fused.read_deferred_cycle_metrics()
        assert fused._update_cycle_graph is None
    _assert_same_learners(stock, fused, atol=1e-6)


@_CUDA
def test_fused_learner_rejects_the_data_parallel_path() -> None:
    fused = _cuda_learner(fuse_learner_steps=True)
    with pytest.raises(ValueError, match="fuse_learner_steps"):
        fused.set_gradient_sync(lambda _parameters: None)
    fused.set_gradient_sync(None)


def test_fused_steps_need_the_whole_cycle_path() -> None:
    learner = FlashSACLearner(
        obs_dim=4,
        action_dim=2,
        critic_obs_dim=6,
        actor_hidden_dim=8,
        critic_hidden_dim=8,
        num_atoms=5,
        device="cpu",
        use_compile=False,
        fuse_learner_steps=True,
    )
    assert learner._fuse_learner_steps is False
    assert all(type(getattr(learner, name)) is not FlatAdam for name in _OPTIMIZERS)


# --- loss_rows_only (#2691) --------------------------------------------------------


def _small_learner(**overrides: Any) -> FlashSACLearner:
    kwargs: dict[str, Any] = {
        "obs_dim": 4,
        "action_dim": 2,
        "critic_obs_dim": 6,
        "actor_hidden_dim": 8,
        "critic_hidden_dim": 8,
        "actor_num_blocks": 1,
        "critic_num_blocks": 1,
        "num_atoms": 5,
        "device": "cpu",
        "use_compile": False,
    }
    kwargs.update(overrides)
    return FlashSACLearner(**kwargs)


def test_loss_rows_only_matches_the_joined_objective_with_fixed_batch_statistics() -> None:
    torch.manual_seed(0)
    joined = _small_learner()
    rows = _small_learner(loss_rows_only=True)
    _sync_modules(rows, joined)
    batch = _batch(8, device="cpu")
    # With running statistics instead of batch statistics the two objectives read
    # the same values for the rows their loss uses.
    unit_forward = UnitBatchNorm.forward
    ensemble_forward = EnsembleUnitBatchNorm.forward
    with (
        mock.patch.object(
            UnitBatchNorm, "forward", lambda self, x, training: unit_forward(self, x, False)
        ),
        mock.patch.object(
            EnsembleUnitBatchNorm,
            "forward",
            lambda self, x, training: ensemble_forward(self, x, False),
        ),
    ):
        arguments = (
            batch["actions"],
            batch["rewards"],
            batch["next_obs"],
            batch["dones"],
            batch["truncated"],
            batch["critic"],
            batch["next_critic"],
        )
        torch.manual_seed(11)
        joined_loss, joined_scale = joined._full_critic_objective(*arguments)
        torch.manual_seed(11)
        rows_loss, rows_scale = rows._full_critic_objective(*arguments)
        torch.testing.assert_close(rows_loss, joined_loss)
        torch.testing.assert_close(rows_scale, joined_scale)
        joined_loss.backward()
        rows_loss.backward()
        for joined_parameter, rows_parameter in zip(
            joined.critic.parameters(), rows.critic.parameters(), strict=True
        ):
            torch.testing.assert_close(rows_parameter.grad, joined_parameter.grad)

        for learner in (joined, rows):
            learner.critic.zero_grad(set_to_none=True)
        torch.manual_seed(12)
        joined_actor = joined._full_actor_objective(
            batch["obs"], batch["next_obs"], batch["actions"], batch["critic"]
        )
        torch.manual_seed(12)
        rows_actor = rows._full_actor_objective(
            batch["obs"], batch["next_obs"], batch["actions"], batch["critic"]
        )
        for rows_value, joined_value in zip(rows_actor, joined_actor, strict=True):
            if isinstance(rows_value, dict):
                assert rows_value.keys() == joined_value.keys()
            else:
                torch.testing.assert_close(rows_value, joined_value)
        joined_actor[0].backward()
        rows_actor[0].backward()
        for joined_parameter, rows_parameter in zip(
            joined.actor.parameters(), rows.actor.parameters(), strict=True
        ):
            torch.testing.assert_close(rows_parameter.grad, joined_parameter.grad)


def test_loss_rows_only_rejects_custom_actors() -> None:
    with pytest.raises(ValueError, match="loss_rows_only"):
        _small_learner(
            loss_rows_only=True,
            actor_config={
                "builder": "tests.rl.algos.flash_sac_actor_fixtures:build_scaled_tanh_actor"
            },
        )
