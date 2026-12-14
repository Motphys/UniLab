"""The ``training.stop_on_success`` stop rule.

Config validation, the accounting of one probe and the runner hook, on fake
environments and runners: no simulator and no rsl-rl loop run here.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from unilab.base.run_control import RunComplete
from unilab.managers.metrics_manager import NullMetricsManager
from unilab.training.success_stop import (
    COMPLETION_REASON,
    PROBE_SCALAR,
    install_success_stop,
    probe_success,
    resolve_success_stop,
)

SUCCESS = "floor_start_success"
COHORT = "bootstrapped"
NUM_ENVS = 4


class _Metrics:
    """``step_values`` over scripted ``(steps, num_envs)`` tables of one metric.

    Every metric is ``reduce: last`` until a test says otherwise."""

    def __init__(self, tables: dict[str, torch.Tensor]) -> None:
        self.tables = tables
        self.cfg = {name: SimpleNamespace(reduce="last") for name in tables}
        self.index = -1

    def step_values(self, name: str) -> torch.Tensor:
        if name not in self.tables:
            raise KeyError(
                f"MetricsManager has no metric '{name}'; active terms: {list(self.tables)}"
            )
        table = self.tables[name]
        return table[self.index] if table.dim() == 2 else table


class _Adapter:
    """The slice of the rsl-rl adapter the stop rule touches, with scripted dones."""

    device = torch.device("cpu")

    def __init__(self, dones: torch.Tensor, verdicts: torch.Tensor, cohort: torch.Tensor) -> None:
        _steps, num_envs = dones.shape
        self.num_envs = num_envs
        self.metrics = _Metrics({SUCCESS: verdicts, COHORT: cohort})
        self.env = SimpleNamespace(
            metrics_manager=self.metrics,
            get_backend_runtime_diagnostics=lambda: {"backend": "fake"},
        )
        self.episode_returns = torch.ones(num_envs)
        self.episode_lengths = torch.ones(num_envs)
        self.dones = dones
        self.resets = 0
        self.steps = 0
        self.fresh: list[Any] = []

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.resets += 1
        self.metrics.index = -1
        return {"obs": "reset"}, {}

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict]:
        self.steps += 1
        self.metrics.index = min(self.steps, self.dones.shape[0]) - 1
        return (
            {"obs": f"step-{self.steps}"},
            torch.ones(self.num_envs),
            self.dones[self.metrics.index],
            {},
        )

    def get_observations(self) -> dict[str, Any]:
        obs = {"obs": f"fresh-{len(self.fresh) + 1}"}
        self.fresh.append(obs)
        return obs


class _Actor:
    """Deterministic policy of a probe; records what it was asked."""

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.calls: list[tuple[Any, Any]] = []

    def __call__(self, obs: Any, stochastic_output: bool | None = None) -> torch.Tensor:
        self.calls.append((obs, stochastic_output))
        return torch.zeros(self.num_envs, 1)


class _Writer:
    """The SummaryWriter of the rsl-rl logger."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def add_scalar(self, name: str, value: float, step: int) -> None:
        self.scalars.append((name, value, step))


class _Logger:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = str(log_dir)
        self.tot_timesteps = 0
        self.rewbuffer: list[float] = [1.0, 3.0]
        self.lenbuffer: list[float] = [10.0, 30.0]
        self.writer = _Writer()
        self.stopped = False

    def stop_logging_writer(self) -> None:
        self.stopped = True


class _Runner:
    """What the hook reads off an rsl-rl ``OnPolicyRunner``."""

    def __init__(
        self, adapter: _Adapter, *, steps_per_iteration: int, start_iteration: int
    ) -> None:
        self.cfg = {"num_steps_per_env": steps_per_iteration}
        self.current_learning_iteration = start_iteration
        self.env = adapter
        self.logger = _Logger(Path(f"/tmp/unilab-success-stop-{start_iteration}"))
        self.actor = _Actor(adapter.num_envs)
        self.act_obs: list[Any] = []
        self.saved: list[Path] = []
        self.alg = SimpleNamespace(act=self._act, actor=self.actor)

    def _act(self, obs: Any) -> torch.Tensor:
        self.act_obs.append(obs)
        return torch.zeros(self.env.num_envs, 1)

    def save(self, path: str) -> None:
        self.saved.append(Path(path))


def _learn(runner: _Runner, iterations: int) -> None:
    """Call ``alg.act`` the way ``OnPolicyRunner.learn`` does."""
    start = runner.current_learning_iteration
    for iteration in range(start, start + iterations):
        for _ in range(runner.cfg["num_steps_per_env"]):
            runner.alg.act({"obs": "loop"})
        # Upstream publishes the iteration after its update, and the logger
        # its step count.
        runner.current_learning_iteration = iteration
        runner.logger.tot_timesteps += runner.cfg["num_steps_per_env"] * runner.env.num_envs


def _never_done() -> _Adapter:
    zeros = torch.zeros(2, NUM_ENVS)
    return _Adapter(zeros.bool(), zeros, zeros[0])


def test_resolve_keeps_the_budget_without_a_node() -> None:
    assert resolve_success_stop(None) is None


def test_resolve_fills_the_defaults() -> None:
    config = resolve_success_stop({"success_metric": SUCCESS})

    assert config == resolve_success_stop(
        {
            "success_metric": SUCCESS,
            "cohort_metric": None,
            "threshold": 0.99,
            "warmup_iterations": 50,
            "interval": 25,
            "steps": 40,
        }
    )
    assert config.success_metric == SUCCESS
    assert config.cohort_metric is None
    assert (config.threshold, config.warmup_iterations, config.interval, config.steps) == (
        0.99,
        50,
        25,
        40,
    )
    assert config.confirm_steps is None and config.confirm_rate is None


def test_resolve_reads_the_confirmation_of_a_close_screen() -> None:
    config = resolve_success_stop(
        {"success_metric": SUCCESS, "steps": 40, "confirm_steps": 210, "confirm_rate": 0.9}
    )

    assert (config.steps, config.confirm_steps, config.confirm_rate) == (40, 210, 0.9)


@pytest.mark.parametrize(
    ("node", "error", "match"),
    [
        (SUCCESS, TypeError, "must be null or a mapping"),
        ({}, TypeError, "requires success_metric"),
        ({"success_metric": SUCCESS, "metric": SUCCESS}, TypeError, "unsupported keys"),
        ({"success_metric": ""}, TypeError, "success_metric must be a non-empty string"),
        ({"success_metric": SUCCESS, "cohort_metric": 1}, TypeError, "cohort_metric"),
        ({"success_metric": SUCCESS, "threshold": True}, TypeError, "threshold"),
        ({"success_metric": SUCCESS, "threshold": "0.9"}, TypeError, "threshold"),
        ({"success_metric": SUCCESS, "threshold": 0.0}, ValueError, "in \\(0, 1\\]"),
        ({"success_metric": SUCCESS, "threshold": 1.5}, ValueError, "in \\(0, 1\\]"),
        ({"success_metric": SUCCESS, "warmup_iterations": -1}, ValueError, "warmup_iterations"),
        ({"success_metric": SUCCESS, "interval": 0}, ValueError, "interval"),
        ({"success_metric": SUCCESS, "steps": True}, ValueError, "steps"),
        ({"success_metric": SUCCESS, "steps": 2.5}, ValueError, "steps"),
        (
            {"success_metric": SUCCESS, "confirm_steps": 210},
            TypeError,
            "confirm_steps and confirm_rate",
        ),
        (
            {"success_metric": SUCCESS, "confirm_rate": 0.9},
            TypeError,
            "confirm_steps and confirm_rate",
        ),
        (
            {"success_metric": SUCCESS, "steps": 40, "confirm_steps": 40, "confirm_rate": 0.9},
            ValueError,
            "confirm_steps must be an integer >= 41",
        ),
        (
            {"success_metric": SUCCESS, "confirm_steps": 210, "confirm_rate": 0},
            ValueError,
            "confirm_rate must be in \\(0, 1\\]",
        ),
    ],
)
def test_resolve_fails_closed(node: Any, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        resolve_success_stop(node)


def test_probe_counts_the_first_episode_of_cohort_rows() -> None:
    """Row 0 succeeds; row 1 succeeds only in its second episode; row 2 is a
    bootstrapped start the criterion leaves out; row 3 never ends in time."""
    cohort = torch.tensor([0.0, 0.0, 1.0, 0.0])
    dones = torch.tensor([[1, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    verdicts = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    env = _Adapter(dones, verdicts, cohort)
    actor = _Actor(NUM_ENVS)
    config = resolve_success_stop(
        {"success_metric": SUCCESS, "cohort_metric": COHORT, "steps": 3, "threshold": 0.5}
    )

    probe = probe_success(env, actor, config, iteration=7)

    assert (probe.iteration, probe.steps, probe.episodes, probe.successes) == (7, 3, 3, 1)
    assert probe.rate == pytest.approx(1 / 3)
    assert probe.seconds >= 0.0
    assert probe.as_dict() == {
        "iteration": 7,
        "steps": 3,
        "episodes": 3,
        "successes": 1,
        "rate": pytest.approx(1 / 3),
        "seconds": probe.seconds,
        "screen_rate": None,
    }
    # Every episode starts over, and the policy acts deterministically on the
    # state each step left behind.
    assert env.resets == 1
    assert [obs for obs, _stochastic in actor.calls] == [
        {"obs": "reset"},
        {"obs": "step-1"},
        {"obs": "step-2"},
    ]
    assert all(stochastic is False for _obs, stochastic in actor.calls)


def test_probe_without_a_cohort_counts_every_row() -> None:
    cohort = torch.tensor([0.0, 0.0, 1.0, 0.0])
    dones = torch.tensor([[1, 1, 1, 0], [0, 1, 0, 0]], dtype=torch.bool)
    verdicts = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    config = resolve_success_stop({"success_metric": SUCCESS, "steps": 2})

    probe = probe_success(_Adapter(dones, verdicts, cohort), _Actor(NUM_ENVS), config, 0)

    assert (probe.episodes, probe.successes, probe.rate) == (4, 2, pytest.approx(0.5))
    # Every row counts, so 99 % needs all four: the probe ended at the first
    # step, where the first episode of row 1 failed.
    assert probe.steps == 1


def test_probe_of_an_empty_cohort_rates_zero() -> None:
    cohort = torch.ones(NUM_ENVS)
    dones = torch.ones(1, NUM_ENVS, dtype=torch.bool)
    config = resolve_success_stop({"success_metric": SUCCESS, "cohort_metric": COHORT})

    probe = probe_success(
        _Adapter(dones, torch.ones(1, NUM_ENVS), cohort), _Actor(NUM_ENVS), config, 0
    )

    assert (probe.episodes, probe.successes, probe.rate) == (0, 0, 0.0)


def test_probe_stays_out_of_the_episode_statistics() -> None:
    env = _never_done()
    config = resolve_success_stop({"success_metric": SUCCESS, "steps": 3})
    assert env.episode_returns.any() and env.episode_lengths.any()

    probe = probe_success(env, _Actor(NUM_ENVS), config, 0)

    assert probe.rate == 0.0
    # Three stepped episodes with unit reward, none of it left in the books
    # the training logger reads.
    assert env.steps == 3
    assert not env.episode_returns.any()
    assert not env.episode_lengths.any()


def _late_pick_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cohort rows 0, 1, 2 (row 3 bootstrapped): 0 and 1 succeed at the first
    step, 2 at the sixth."""
    cohort = torch.tensor([0.0, 0.0, 0.0, 1.0])
    dones = torch.zeros(6, NUM_ENVS, dtype=torch.bool)
    verdicts = torch.zeros(6, NUM_ENVS)
    for step, row in ((0, 0), (0, 1), (0, 3), (5, 2)):
        dones[step, row] = True
        verdicts[step, row] = 1.0
    return dones, verdicts, cohort


def test_probe_confirms_a_close_screen_at_the_evaluation_horizon() -> None:
    """2 of 3 at the screen is below the threshold and at least the
    confirmation rate: the probe goes on, and the late pick counts."""
    dones, verdicts, cohort = _late_pick_tables()
    env = _Adapter(dones, verdicts, cohort)
    config = resolve_success_stop(
        {
            "success_metric": SUCCESS,
            "cohort_metric": COHORT,
            "steps": 2,
            "confirm_steps": 6,
            "confirm_rate": 0.5,
        }
    )

    probe = probe_success(env, _Actor(NUM_ENVS), config, 3)

    assert probe.steps == 6
    assert probe.screen_rate == pytest.approx(2 / 3)
    assert (probe.episodes, probe.successes, probe.rate) == (3, 3, 1.0)
    assert env.steps == 6


def test_probe_does_not_confirm_a_distant_screen() -> None:
    dones, verdicts, cohort = _late_pick_tables()
    config = resolve_success_stop(
        {
            "success_metric": SUCCESS,
            "cohort_metric": COHORT,
            "steps": 2,
            "confirm_steps": 6,
            "confirm_rate": 0.9,
        }
    )

    probe = probe_success(_Adapter(dones, verdicts, cohort), _Actor(NUM_ENVS), config, 0)

    assert probe.steps == 2
    assert probe.screen_rate is None
    assert probe.rate == pytest.approx(2 / 3)


def test_probe_passes_at_the_screen_without_a_confirmation() -> None:
    cohort = torch.tensor([0.0, 0.0, 0.0, 1.0])
    done = torch.ones(1, NUM_ENVS, dtype=torch.bool)
    config = resolve_success_stop(
        {
            "success_metric": SUCCESS,
            "cohort_metric": COHORT,
            "steps": 4,
            "confirm_steps": 8,
            "confirm_rate": 0.5,
        }
    )

    probe = probe_success(
        _Adapter(done, torch.ones(1, NUM_ENVS), cohort), _Actor(NUM_ENVS), config, 0
    )

    # Three successes reach the threshold at the first step: no further step.
    assert (probe.steps, probe.rate, probe.screen_rate) == (1, 1.0, None)


def test_probe_ends_once_no_running_episode_can_change_the_verdict() -> None:
    cohort = torch.zeros(NUM_ENVS)
    dones = torch.zeros(3, NUM_ENVS, dtype=torch.bool)
    dones[0, 0] = True  # a failure at once: 99 % of four rows is out of reach
    config = resolve_success_stop({"success_metric": SUCCESS, "steps": 3})

    probe = probe_success(
        _Adapter(dones, torch.zeros(3, NUM_ENVS), cohort), _Actor(NUM_ENVS), config, 0
    )

    assert (probe.steps, probe.episodes, probe.successes, probe.rate) == (1, 4, 0, 0.0)


def test_hook_probes_at_iteration_boundaries_from_the_warmup() -> None:
    runner = _Runner(_never_done(), steps_per_iteration=3, start_iteration=0)
    install_success_stop(
        runner,
        resolve_success_stop(
            {"success_metric": SUCCESS, "warmup_iterations": 2, "interval": 2, "steps": 2}
        ),
    )

    _learn(runner, 6)

    # Iterations 0..5: probes before 2 and 4, none before 1, 3 or 5.
    assert runner.env.resets == 2
    assert runner.logger.writer.scalars == [(PROBE_SCALAR, 0.0, 2), (PROBE_SCALAR, 0.0, 4)]
    assert len(runner.actor.calls) == 2 * 2
    # The observation the loop holds predates a probe: the action that follows
    # one reads a fresh observation, every other action reads the loop's own.
    assert runner.act_obs[5:8] == [{"obs": "loop"}, {"obs": "fresh-1"}, {"obs": "loop"}]
    assert runner.act_obs[11:14] == [{"obs": "loop"}, {"obs": "fresh-2"}, {"obs": "loop"}]
    assert len(runner.act_obs) == 18
    assert runner.saved == []
    assert not runner.logger.stopped


def test_hook_of_a_resumed_run_counts_from_the_resumed_iteration() -> None:
    runner = _Runner(_never_done(), steps_per_iteration=1, start_iteration=5)
    install_success_stop(
        runner,
        resolve_success_stop(
            {"success_metric": SUCCESS, "warmup_iterations": 2, "interval": 3, "steps": 2}
        ),
    )

    _learn(runner, 4)

    # 5, 8: the first action of the resumed run is already a boundary.
    assert [step for _name, _rate, step in runner.logger.writer.scalars] == [5, 8]
    assert runner.env.resets == 2


def test_hook_ends_the_run_when_the_probe_passes() -> None:
    cohort = torch.tensor([0.0, 0.0, 1.0, 0.0])
    done = torch.ones(1, NUM_ENVS, dtype=torch.bool)
    runner = _Runner(
        _Adapter(done, torch.ones(1, NUM_ENVS), cohort), steps_per_iteration=3, start_iteration=0
    )
    runner.logger.tot_timesteps = 1000
    install_success_stop(
        runner,
        resolve_success_stop(
            {"success_metric": SUCCESS, "cohort_metric": COHORT, "warmup_iterations": 1, "steps": 2}
        ),
    )

    with pytest.raises(RunComplete) as info:
        _learn(runner, 5)

    # Raised at the first action of iteration 1, before anything of it is
    # collected: the checkpoint is the one of iteration 0.
    assert info.value.reason == COMPLETION_REASON
    checkpoint = Path(runner.logger.log_dir) / "model_0.pt"
    summary = dict(info.value.summary)
    seconds = summary.pop("training_wall_time_sec")
    probe = summary.pop("success_probe")
    assert seconds >= 0.0
    assert probe.pop("seconds") >= 0.0
    assert summary == {
        "backend_diagnostics": {"backend": "fake"},
        "completed_iterations": 0,
        "total_env_steps": 1012,
        "run_env_steps": 12,
        "world_size": 1,
        "num_envs_per_rank": NUM_ENVS,
        "global_num_envs": NUM_ENVS,
        "samples_per_iteration": 12,
        "training_throughput_env_steps_per_sec": pytest.approx(12 / seconds, rel=1e-5),
        "final_mean_reward": pytest.approx(2.0),
        "best_mean_reward": 3.0,
        "mean_episode_length": pytest.approx(20.0),
        "last_checkpoint": str(checkpoint),
    }
    assert probe == {
        "iteration": 1,
        "steps": 1,
        "episodes": 3,
        "successes": 3,
        "rate": 1.0,
        "screen_rate": None,
        "threshold": 0.99,
    }
    assert runner.saved == [checkpoint]
    assert runner.logger.stopped


def test_hook_leaves_a_run_going_after_a_failed_probe() -> None:
    cohort = torch.ones(NUM_ENVS)
    done = torch.ones(1, NUM_ENVS, dtype=torch.bool)
    runner = _Runner(
        _Adapter(done, torch.ones(1, NUM_ENVS), cohort), steps_per_iteration=2, start_iteration=0
    )
    install_success_stop(
        runner,
        resolve_success_stop(
            {
                "success_metric": SUCCESS,
                "cohort_metric": COHORT,
                "warmup_iterations": 0,
                "interval": 1,
                "steps": 2,
            }
        ),
    )

    _learn(runner, 3)

    # The cohort is empty: rate 0.0 at 0, 1 and 2, and nothing was saved.
    assert runner.logger.writer.scalars == [
        (PROBE_SCALAR, 0.0, iteration) for iteration in range(3)
    ]
    assert runner.env.resets == 3
    assert runner.saved == []
    assert not runner.logger.stopped


def test_install_fails_closed_on_metrics_the_probe_cannot_read() -> None:
    runner = _Runner(_never_done(), steps_per_iteration=2, start_iteration=0)
    manager = runner.env.env.metrics_manager
    manager.cfg[SUCCESS].reduce = "mean"
    with pytest.raises(ValueError, match="reduce: last"):
        install_success_stop(runner, resolve_success_stop({"success_metric": SUCCESS}))

    manager.cfg[SUCCESS].reduce = "last"
    unknown = resolve_success_stop({"success_metric": SUCCESS, "cohort_metric": "missing"})
    with pytest.raises(ValueError, match="unknown episode metric: .*'missing'"):
        install_success_stop(runner, unknown)

    runner.env.env.metrics_manager = NullMetricsManager()
    with pytest.raises(ValueError, match="unknown episode metric: .*no metrics"):
        install_success_stop(runner, resolve_success_stop({"success_metric": SUCCESS}))
    # None of them installed the hook.
    assert runner.alg.act == runner._act
