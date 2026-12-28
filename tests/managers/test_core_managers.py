# Derived from mujocolab/mjlab v1.6.0 (0fb8a681), manager tests.
# Modified by UniLab for NumPy and fail-closed term validation; MITNC-1.0.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from unilab.managers import (
    ActionManager,
    ActionTerm,
    ActionTermCfg,
    CurriculumManager,
    CurriculumTermCfg,
    NullCurriculumManager,
    RewardManager,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationManager,
    TerminationTermCfg,
)

from .conftest import FakeEnv


class DummyAction(ActionTerm):
    def __init__(self, cfg: DummyActionCfg, env: FakeEnv):
        super().__init__(cfg, env)
        self._raw = torch.zeros((env.num_envs, cfg.dim), dtype=torch.float32)
        self.applied = 0
        self.reset_ids: np.ndarray | slice | None = None
        self.input_types: list[type] = []

    @property
    def action_dim(self) -> int:
        return self._raw.shape[1]

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        self.input_types.append(type(actions))
        self._raw.copy_(actions)

    def apply_actions(self) -> None:
        self.applied += 1

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.reset_ids = env_ids
        self._raw[env_ids] = 0.0


@dataclass(kw_only=True)
class DummyActionCfg(ActionTermCfg):
    dim: int

    def build(self, env: FakeEnv) -> DummyAction:
        return DummyAction(self, env)


class FeedbackDummyAction(DummyAction):
    requires_substep_state_feedback = True


@dataclass(kw_only=True)
class FeedbackDummyActionCfg(DummyActionCfg):
    def build(self, env: FakeEnv) -> FeedbackDummyAction:
        return FeedbackDummyAction(self, env)


def test_action_split_history_apply_and_partial_reset(fake_env: FakeEnv) -> None:
    manager = ActionManager(
        {
            "legs": DummyActionCfg(entity_name="robot", dim=2),
            "disabled": None,
            "arm": DummyActionCfg(entity_name="robot", dim=1),
        },
        fake_env,
    )
    assert manager.active_terms == ["legs", "arm"]
    assert not manager.requires_substep_state_feedback
    first = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    second = first + 20
    manager.process_action(first)
    manager.process_action(second)
    assert isinstance(manager.action, torch.Tensor)
    assert manager.action.dtype == torch.float32
    assert all(
        term.input_types and term.input_types[0] is torch.Tensor
        for term in (manager.get_term("legs"), manager.get_term("arm"))
    )
    torch.testing.assert_close(manager.prev_action, first)
    torch.testing.assert_close(manager.action, second)
    torch.testing.assert_close(manager.get_term("legs").raw_action, second[:, :2])
    manager.apply_action()
    assert manager.get_term("legs").applied == 1
    manager.reset(torch.tensor([1, 3], dtype=torch.int64))
    torch.testing.assert_close(manager.action[[1, 3]], torch.zeros(2, 3))
    torch.testing.assert_close(manager.action[[0, 2]], second[[0, 2]])


def test_deferred_action_validation_preserves_history_and_term_updates(
    fake_env: FakeEnv,
) -> None:
    setattr(fake_env, "defer_finite_validation", True)
    manager = ActionManager({"legs": DummyActionCfg(entity_name="robot", dim=2)}, fake_env)
    first = torch.ones((fake_env.num_envs, 2), dtype=torch.float32)
    second = torch.full_like(first, 2.0)

    manager.process_action(first)
    manager.process_action(second)

    torch.testing.assert_close(manager.prev_action, first)
    torch.testing.assert_close(manager.action, second)
    torch.testing.assert_close(manager.get_term("legs").raw_action, second)
    assert bool(manager.finite_verdict)

    bad = second.clone()
    bad[0, 0] = float("nan")
    manager.process_action(bad)
    torch.testing.assert_close(manager.prev_action, second)
    assert torch.isnan(manager.get_term("legs").raw_action[0, 0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        manager.poll_finite_validation()


def test_deferred_action_validation_retains_bad_rows_after_history_overwrite(
    fake_env: FakeEnv,
) -> None:
    setattr(fake_env, "defer_finite_validation", True)
    manager = ActionManager({"legs": DummyActionCfg(entity_name="robot", dim=2)}, fake_env)
    clean = torch.ones((fake_env.num_envs, 2), dtype=torch.float32)
    bad_first = clean.clone()
    bad_first[2, 0] = torch.nan
    bad_second = clean.clone()
    bad_second[1, 1] = torch.inf

    manager.process_action(bad_first)
    manager.process_action(bad_second)
    for _ in range(3):
        manager.process_action(clean)

    # Every published history and term carrier is now finite; the report must
    # still name the rows that were bad earlier in this validation interval.
    for carrier in (
        manager.action,
        manager.prev_action,
        manager.prev_prev_action,
        manager.get_term("legs").raw_action,
    ):
        assert bool(torch.isfinite(carrier).all())
    with pytest.raises(ValueError, match=r"environments \[1, 2\]"):
        manager.poll_finite_validation()
    assert manager.poll_finite_validation()


def test_action_manager_aggregates_substep_state_feedback(fake_env: FakeEnv) -> None:
    manager = ActionManager(
        {
            "invariant": DummyActionCfg(entity_name="robot", dim=1),
            "feedback": FeedbackDummyActionCfg(entity_name="robot", dim=1),
        },
        fake_env,
    )

    assert manager.requires_substep_state_feedback


def test_action_feedback_declaration_must_be_bool(
    fake_env: FakeEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(DummyAction, "requires_substep_state_feedback", "yes")

    with pytest.raises(TypeError, match="requires_substep_state_feedback must be bool"):
        ActionManager({"invalid": DummyActionCfg(entity_name="robot", dim=1)}, fake_env)


@pytest.mark.parametrize(
    "action,match",
    [
        (torch.zeros((4, 2), dtype=torch.float32), "Invalid action shape"),
        (torch.full((4, 3), torch.nan, dtype=torch.float32), "NaN or Inf"),
        (np.zeros((4, 3), dtype=np.float32), "torch.Tensor"),
        (torch.zeros((4, 3), dtype=torch.float64), "contiguous float32"),
        (torch.zeros((4, 6), dtype=torch.float32)[:, ::2], "contiguous float32"),
    ],
)
def test_action_rejects_invalid_input(fake_env: FakeEnv, action: np.ndarray, match: str) -> None:
    manager = ActionManager({"a": DummyActionCfg(entity_name="robot", dim=3)}, fake_env)
    with pytest.raises((TypeError, ValueError), match=match):
        manager.process_action(action)


class FailingAction(DummyAction):
    def process_actions(self, actions: torch.Tensor) -> None:
        del actions
        raise ValueError("invalid processed target")

    def apply_actions(self) -> None:
        raise NotImplementedError("backend control write unavailable")


@dataclass(kw_only=True)
class FailingActionCfg(DummyActionCfg):
    def build(self, env: FakeEnv) -> FailingAction:
        return FailingAction(self, env)


def test_action_term_errors_include_manager_and_term_context(fake_env: FakeEnv) -> None:
    manager = ActionManager(
        {"broken": FailingActionCfg(entity_name="robot", dim=1)},
        fake_env,
    )
    with pytest.raises(ValueError, match="ActionManager term 'broken'.*invalid processed"):
        manager.process_action(torch.zeros((fake_env.num_envs, 1), dtype=torch.float32))
    with pytest.raises(NotImplementedError, match="ActionManager term 'broken'.*control write"):
        manager.apply_action()


def test_action_manager_routes_tensor_terms_only(fake_env: FakeEnv) -> None:
    manager = ActionManager({"tensor": DummyActionCfg(entity_name="robot", dim=1)}, fake_env)
    manager.process_action(torch.zeros((fake_env.num_envs, 1), dtype=torch.float32))

    assert manager.get_term("tensor").input_types == [torch.Tensor]


def test_action_manager_rejects_non_tensor_raw_action_carrier(
    fake_env: FakeEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_raw_action = DummyAction.raw_action

    @property
    def numpy_raw_action(self: DummyAction) -> np.ndarray:
        return np.zeros((self._raw.shape[0], self.action_dim), dtype=np.float32)

    monkeypatch.setattr(DummyAction, "raw_action", numpy_raw_action)
    try:
        with pytest.raises(TypeError, match="requires tensor raw actions"):
            ActionManager({"non_tensor": DummyActionCfg(entity_name="robot", dim=1)}, fake_env)
    finally:
        monkeypatch.setattr(DummyAction, "raw_action", original_raw_action)


class StatefulReward:
    def __init__(self, cfg: RewardTermCfg, env: FakeEnv):
        self.reset_ids = None

    def __call__(self, env: FakeEnv) -> torch.Tensor:
        return env.value.clone()

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:
        self.reset_ids = env_ids


def test_reward_dt_scaling_reset_and_config_immutability(fake_env: FakeEnv) -> None:
    cfg = {"stateful": RewardTermCfg(func=StatefulReward, weight=2.0)}
    manager = RewardManager(cfg, fake_env)
    reward = manager.compute(dt=0.25)
    assert isinstance(reward, torch.Tensor)
    assert reward.device.type == "cpu"
    torch.testing.assert_close(reward, fake_env.value * 0.5)
    reset_ids = torch.tensor([1, 2], dtype=torch.int64)
    extras = manager.reset(reset_ids)
    assert extras == {}
    assert not any(key.startswith("Episode_Reward/") for key in extras)
    torch.testing.assert_close(manager.get_term_cfg("stateful").func.reset_ids, reset_ids)
    assert cfg["stateful"].func is StatefulReward
    assert isinstance(manager.get_term_cfg("stateful").func, StatefulReward)


def test_reward_step_extras_report_per_term_weighted_rates(fake_env: FakeEnv) -> None:
    def ones(env: FakeEnv) -> torch.Tensor:
        return torch.ones(env.num_envs, dtype=torch.float32)

    cfg = {
        "pos": RewardTermCfg(func=ones, weight=2.0),
        "neg": RewardTermCfg(func=lambda env: env.value, weight=-0.5),
        "zero": RewardTermCfg(func=ones, weight=0.0),
    }
    manager = RewardManager(cfg, fake_env)
    manager.compute(dt=0.25)

    extras = manager.step_reward_extras()
    assert set(extras) == {"reward/pos", "reward/neg", "reward/zero"}
    # Weighted reward rate (raw_value * weight), not scaled by dt.
    assert extras["reward/pos"] == pytest.approx(2.0)
    assert extras["reward/neg"] == pytest.approx(float(fake_env.value.mean()) * -0.5)
    assert extras["reward/zero"] == 0.0


def test_reward_step_rewards_preserve_full_width_weighted_rates(fake_env: FakeEnv) -> None:
    values = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

    def value(env: FakeEnv) -> torch.Tensor:
        return values

    manager = RewardManager(
        {"value": RewardTermCfg(func=value, weight=2.0)},
        fake_env,
        scale_by_dt=False,
    )
    manager.compute(dt=1.0)

    torch.testing.assert_close(manager.step_rewards, (values * 2.0).reshape(4, 1))


def test_reward_pack_supplies_outputs_without_duplicate_execution(fake_env: FakeEnv) -> None:
    calls: list[str] = []

    def packed(env: FakeEnv) -> torch.Tensor:
        calls.append("packed")
        first = torch.arange(fake_env.num_envs, dtype=torch.float32) + 1.0
        return torch.stack((first, first + 1.0), dim=1)

    def left(env: FakeEnv) -> torch.Tensor:
        calls.append("left")
        return torch.ones(env.num_envs, dtype=torch.float32)

    def right(env: FakeEnv) -> torch.Tensor:
        calls.append("right")
        return torch.full((env.num_envs,), 2.0, dtype=torch.float32)

    manager = RewardManager(
        {
            "pack": RewardTermCfg(
                func=packed,
                weight=0.0,
                reward_pack_names=("left", "right"),
            ),
            "left": RewardTermCfg(func=left, weight=2.0),
            "right": RewardTermCfg(func=right, weight=-1.0),
        },
        fake_env,
        scale_by_dt=False,
    )
    values = manager.compute(dt=1.0)
    torch.testing.assert_close(values, torch.tensor([0.0, 1.0, 2.0, 3.0]))
    torch.testing.assert_close(manager.step_reward_means, torch.tensor([0.0, 5.0, -3.5]))
    assert calls == ["packed"]


def test_reward_aggregation_recomputes_weighted_values(fake_env: FakeEnv) -> None:
    manager = RewardManager(
        {
            "left": RewardTermCfg(func=lambda env: torch.ones(env.num_envs), weight=2.0),
            "right": RewardTermCfg(func=lambda env: env.value, weight=-1.0),
        },
        fake_env,
        scale_by_dt=False,
    )

    first = manager.compute(dt=1.0)
    torch.testing.assert_close(first, 2.0 - fake_env.value)
    torch.testing.assert_close(
        manager.step_reward_means, torch.tensor([2.0, -float(fake_env.value.mean())])
    )

    # The returned reward is an internal view; the observable contract is that
    # the next compute reflects the new inputs exactly.
    fake_env.value = fake_env.value + 1.0
    second = manager.compute(dt=1.0)
    torch.testing.assert_close(second, 2.0 - fake_env.value)
    torch.testing.assert_close(
        manager.step_reward_means, torch.tensor([2.0, -float(fake_env.value.mean())])
    )


def test_reward_pack_rejects_invalid_output_width(fake_env: FakeEnv) -> None:
    manager = RewardManager(
        {
            "pack": RewardTermCfg(
                func=lambda env: torch.ones((env.num_envs, 3), dtype=torch.float32),
                weight=0.0,
                reward_pack_names=("left", "right"),
            ),
            "left": RewardTermCfg(func=lambda env: torch.ones(env.num_envs), weight=1.0),
            "right": RewardTermCfg(func=lambda env: torch.ones(env.num_envs), weight=1.0),
        },
        fake_env,
    )
    with pytest.raises(ValueError, match="shape"):
        manager.compute(dt=1.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_reward_nonfinite_is_an_error(fake_env: FakeEnv, bad: float) -> None:
    def reward(env: FakeEnv) -> torch.Tensor:
        value = torch.ones(env.num_envs, dtype=torch.float32)
        value[2] = bad
        return value

    manager = RewardManager({"bad_reward": RewardTermCfg(func=reward, weight=1.0)}, fake_env)
    with pytest.raises(ValueError, match="RewardManager term 'bad_reward'"):
        manager.compute(0.01)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_reward_rejects_nonfinite_only_on_valid_rows(fake_env, deferred, packed) -> None:
    fake_env.defer_finite_validation = deferred
    fake_env.value[0] = float("nan")
    cfg = {"value": RewardTermCfg(func=lambda env: env.value, weight=1.0)}
    if packed:
        cfg["pack"] = RewardTermCfg(
            func=lambda env: env.value[:, None], weight=0.0, reward_pack_names=("value",)
        )
    manager = RewardManager(cfg, fake_env)
    failed = torch.tensor([True, False, False, False])
    result = manager.compute(1.0, simulation_failure=failed)
    assert result.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert not manager.step_rewards[0].any()
    assert torch.isnan(fake_env.value[0])
    assert manager.poll_finite_validation()
    fake_env.value[1] = float("inf")
    with pytest.raises(ValueError, match="RewardManager"):
        manager.compute(1.0, simulation_failure=failed)
        if deferred:
            manager.poll_finite_validation()


def test_reward_compute_publishes_phase_attribution(fake_env: FakeEnv) -> None:
    def ones(env: FakeEnv) -> torch.Tensor:
        return torch.ones(env.num_envs, dtype=torch.float32)

    manager = RewardManager(
        {"value": RewardTermCfg(func=ones, weight=1.0)},
        fake_env,
        scale_by_dt=False,
    )
    manager.compute(dt=1.0)

    expected = {
        "update_state_reward_term_dispatch_ms",
        "update_state_reward_aggregation_ms",
        "update_state_reward_finite_validation_ms",
        "update_state_reward_manager_residual_ms",
    }
    assert set(manager.last_step_timing_ms) == expected
    assert all(value >= 0.0 for value in manager.last_step_timing_ms.values())

    manager.last_step_timing_ms.update({"stale": 1.0})
    manager.compute(dt=1.0)
    assert set(manager.last_step_timing_ms) == expected


def test_transient_tensor_reward_opt_in_preserves_manager_buffers(fake_env: FakeEnv) -> None:
    class TransientReward:
        returns_transient_tensor = True
        output: torch.Tensor | None = None

        def __init__(self, cfg: RewardTermCfg, env: FakeEnv):
            del cfg, env

        def __call__(self, env: FakeEnv) -> torch.Tensor:
            del env
            self.output = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
            return self.output

    manager = RewardManager(
        {"value": RewardTermCfg(func=TransientReward, weight=1.0)},
        fake_env,
        scale_by_dt=False,
    )

    manager.compute(dt=1.0)
    original = manager.step_reward_means.clone()
    assert manager.get_term_cfg("value").func.output is not None
    manager.get_term_cfg("value").func.output.zero_()

    torch.testing.assert_close(manager.step_reward_means, original)


def test_tensor_manager_terms_require_declared_dtype(fake_env: FakeEnv) -> None:
    reward = RewardManager(
        {
            "bad": RewardTermCfg(
                func=lambda env: torch.ones(env.num_envs, dtype=torch.float64), weight=1.0
            )
        },
        fake_env,
    )
    with pytest.raises(TypeError, match="expected float32"):
        reward.compute(0.1)

    termination = TerminationManager(
        {"bad": TerminationTermCfg(func=lambda env: torch.ones(env.num_envs, dtype=torch.uint8))},
        fake_env,
    )
    with pytest.raises(TypeError, match="expected bool"):
        termination.compute()


def test_reward_and_termination_shape_validation(fake_env: FakeEnv) -> None:
    reward = RewardManager(
        {
            "bad": RewardTermCfg(
                func=lambda env: torch.zeros((env.num_envs, 1), dtype=torch.float32), weight=1.0
            )
        },
        fake_env,
    )
    with pytest.raises(ValueError, match=r"expected \(4,\)"):
        reward.compute(0.1)

    termination = TerminationManager(
        {"bad": TerminationTermCfg(func=lambda env: torch.zeros(env.num_envs, dtype=torch.uint8))},
        fake_env,
    )
    with pytest.raises(TypeError, match="expected bool"):
        termination.compute()


def test_reward_and_termination_reject_numpy_carriers(fake_env: FakeEnv) -> None:
    reward = RewardManager(
        {"bad": RewardTermCfg(func=lambda env: np.ones(env.num_envs), weight=1.0)},
        fake_env,
    )
    termination = TerminationManager(
        {"bad": TerminationTermCfg(func=lambda env: np.ones(env.num_envs, dtype=np.bool_))},
        fake_env,
    )

    with pytest.raises(TypeError, match="must return torch.Tensor"):
        reward.compute(0.02)
    with pytest.raises(TypeError, match="must return torch.Tensor"):
        termination.compute()


def test_termination_splits_timeouts_and_failures(fake_env: FakeEnv) -> None:
    timeout = torch.tensor([True, False, False, True])
    failure = torch.tensor([False, True, False, True])
    manager = TerminationManager(
        {
            "timeout": TerminationTermCfg(func=lambda env: timeout.clone(), time_out=True),
            "failure": TerminationTermCfg(func=lambda env: failure.clone()),
        },
        fake_env,
    )
    dones = manager.compute()
    assert isinstance(dones, torch.Tensor)
    assert dones.dtype == torch.bool
    torch.testing.assert_close(dones, timeout | failure)
    torch.testing.assert_close(manager.time_outs, timeout)
    torch.testing.assert_close(manager.terminated, failure)
    assert manager.reset(torch.tensor([0, 1], dtype=torch.int64)) == {
        "Episode_Termination/timeout": 1,
        "Episode_Termination/failure": 1,
    }


def test_termination_aggregation_recomputes_correct_values(fake_env: FakeEnv) -> None:
    timeout = torch.tensor([True, False, False, True])
    failure = torch.tensor([False, True, False, True])
    manager = TerminationManager(
        {
            "timeout": TerminationTermCfg(func=lambda env: timeout.clone(), time_out=True),
            "failure": TerminationTermCfg(func=lambda env: failure.clone()),
        },
        fake_env,
    )

    first = manager.compute()
    torch.testing.assert_close(first, timeout | failure)
    torch.testing.assert_close(manager.time_outs, timeout)
    torch.testing.assert_close(manager.terminated, failure)

    # The returned dones are an internal view; the observable contract is that
    # the next compute reflects the new inputs exactly.
    failure[1] = False
    failure[2] = True
    second = manager.compute()
    torch.testing.assert_close(second, timeout | failure)
    torch.testing.assert_close(manager.terminated, failure)
    torch.testing.assert_close(manager.time_outs, timeout)


def test_transient_tensor_termination_opt_in_preserves_manager_buffers(
    fake_env: FakeEnv,
) -> None:
    class TransientFailure:
        returns_transient_tensor = True
        last: torch.Tensor | None = None

        def __init__(self, cfg: TerminationTermCfg, env: FakeEnv):
            del cfg, env

        def __call__(self, env: FakeEnv) -> torch.Tensor:
            del env
            self.last = torch.tensor([False, True, False, True])
            return self.last

    manager = TerminationManager(
        {"failure": TerminationTermCfg(func=TransientFailure)},
        fake_env,
    )

    manager.compute()
    original = manager.terminated.clone()
    # This marker is an ownership declaration by the term: the term promises
    # not to mutate this transient expression after returning it. Manager-owned
    # aggregate/per-term buffers therefore receive a copy during aggregation.
    term = manager.get_term_cfg("failure").func
    assert term.last is not None
    term.last.logical_not_()

    torch.testing.assert_close(manager.terminated, original)


def test_termination_terms_own_their_returned_carrier(fake_env: FakeEnv) -> None:
    class Failure:
        output: torch.Tensor | None = None

        def __init__(self, cfg: TerminationTermCfg, env: FakeEnv):
            del cfg, env

        def __call__(self, env: FakeEnv) -> torch.Tensor:
            del env
            self.output = torch.tensor([False, True, False, True])
            return self.output

    manager = TerminationManager(
        {"failure": TerminationTermCfg(func=Failure)},
        fake_env,
    )
    failure = manager.get_term_cfg("failure").func

    manager.compute()
    assert failure.output is not None
    assert manager.terminated is not failure.output

    failure.output.logical_not_()

    # A non-transient term owns the returned full-width carrier. The manager
    # publishes it into persistent aggregation buffers and remains immune to
    # later owner mutation.
    torch.testing.assert_close(manager.terminated, torch.tensor([False, True, False, True]))


def test_termination_aggregation_publishes_time_outs_through_owner_scratch(
    fake_env: FakeEnv,
) -> None:
    scratch = torch.zeros(fake_env.num_envs, dtype=torch.bool)
    setattr(fake_env, "time_out_scratch", scratch)
    flags = torch.ones(fake_env.num_envs, dtype=torch.bool)
    manager = TerminationManager(
        {"timeout": TerminationTermCfg(func=lambda env: flags.clone(), time_out=True)},
        fake_env,
    )

    first = manager.compute()
    # The env-owned scratch is the manager's time-out publication carrier.
    assert manager.time_outs is scratch
    torch.testing.assert_close(first, torch.ones_like(first))

    flags[:] = False
    second = manager.compute()
    torch.testing.assert_close(second, torch.zeros_like(second))
    torch.testing.assert_close(manager.time_outs, torch.zeros_like(manager.time_outs))


def test_curriculum_and_null_semantics(fake_env: FakeEnv) -> None:
    def update(env: FakeEnv, env_ids: slice) -> dict[str, float]:
        return {"difficulty": 3.0}

    manager = CurriculumManager({"terrain": CurriculumTermCfg(func=update)}, fake_env)
    manager.compute()
    assert manager.reset(None)["Curriculum/terrain/difficulty"] == 3.0
    null = NullCurriculumManager()
    assert null.active_terms == []
    assert null.reset(None) == {}

    bad = CurriculumManager({"bad": CurriculumTermCfg(func=lambda env, env_ids: np.nan)}, fake_env)
    with pytest.raises(ValueError, match="CurriculumManager term 'bad'"):
        bad.compute()


def test_scene_entity_selector_resolution(fake_env: FakeEnv) -> None:
    cfg = SceneEntityCfg(name="robot", joint_names=("ankle", "hip"), preserve_order=True)
    cfg.resolve(fake_env.scene)
    assert cfg.joint_names == ["ankle", "hip"]
    assert cfg.joint_ids == [2, 0]

    all_joints = SceneEntityCfg(name="robot", joint_names=".*")
    all_joints.resolve(fake_env.scene)
    assert all_joints.joint_ids == slice(None)

    inconsistent = SceneEntityCfg(name="robot", joint_names="hip", joint_ids=[1])
    with pytest.raises(ValueError, match="Inconsistent joint"):
        inconsistent.resolve(fake_env.scene)


def test_termination_reset_defers_episode_counts_to_poll_boundary(fake_env: FakeEnv) -> None:
    """Deferred mode accumulates episode counts on device and drains once."""
    fake_env.defer_finite_validation = True
    timeout = torch.tensor([True, False, False, True])
    failure = torch.tensor([False, True, False, True])
    manager = TerminationManager(
        {
            "timeout": TerminationTermCfg(func=lambda env: timeout.clone(), time_out=True),
            "failure": TerminationTermCfg(func=lambda env: failure.clone()),
        },
        fake_env,
    )
    manager.compute()

    # Deferred reset publishes no host counts per reset.
    assert manager.reset(torch.tensor([0, 1], dtype=torch.int64)) == {}
    assert manager.reset(torch.tensor([3], dtype=torch.int64)) == {}

    published = manager.publish_pending_reset_metrics()
    assert published == {
        "Episode_Termination/timeout": 2,
        "Episode_Termination/failure": 2,
    }
    assert manager.publish_pending_reset_metrics() == {}


def test_termination_reset_eager_counts_unchanged(fake_env: FakeEnv) -> None:
    timeout = torch.tensor([True, False, False, True])
    manager = TerminationManager(
        {"timeout": TerminationTermCfg(func=lambda env: timeout.clone(), time_out=True)},
        fake_env,
    )
    manager.compute()
    assert manager.reset(torch.tensor([0, 1, 3], dtype=torch.int64)) == {
        "Episode_Termination/timeout": 2
    }
    assert manager.publish_pending_reset_metrics() == {}
