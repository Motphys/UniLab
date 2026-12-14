"""Stop a run when the policy meets the task's success criterion.

A fixed step budget keeps training long after a run has reached its plateau.
The stop rule ends a run at the criterion itself: at a fixed iteration cadence
the policy acts deterministically on the training environments for a short
probe, and the run completes once the task's success metric passes a
threshold. ``algo.max_iterations`` remains the cap.

A probe of ``steps`` control steps is a cheap screen. With ``confirm_steps`` a
screen that comes close goes on to the horizon of the task's evaluation, so
that the verdict is the criterion itself and not a stricter proxy of it.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from unilab.base.run_control import RunComplete

COMPLETION_REASON = "success_criterion_met"
"""``completion_reason`` of the run summary of a run the stop rule ended."""

PROBE_SCALAR = "Train/success_probe_rate"
"""TensorBoard scalar of every probe: the cohort success rate."""


@dataclass(frozen=True)
class SuccessStop:
    """Stop rule of one run."""

    success_metric: str
    """Episode metric with ``reduce: last`` that holds a row's success verdict,
    ``1.0`` for a successful episode."""
    cohort_metric: str | None
    """Episode metric that is ``1.0`` on the rows the criterion leaves out (the
    bootstrapped episodes of the pick-cube task, for example); ``None`` counts
    every row."""
    threshold: float
    """Cohort success rate that ends the run."""
    warmup_iterations: int
    """Iteration of the first probe."""
    interval: int
    """Iterations between probes."""
    steps: int
    """Control steps of one probe, the screen."""
    confirm_steps: int | None = None
    """Control steps up to which a screen that reads ``confirm_rate`` goes on;
    ``None`` ends every probe at ``steps``."""
    confirm_rate: float | None = None
    """Screen rate from which the probe is confirmed at ``confirm_steps``."""


@dataclass(frozen=True)
class SuccessProbe:
    """Outcome of one probe."""

    iteration: int
    steps: int
    """Control steps the probe ran: it ends once the verdict is decided."""
    episodes: int
    """Cohort rows of the probe: the denominator of the rate."""
    successes: int
    rate: float
    seconds: float
    screen_rate: float | None = None
    """Rate at the screen when the probe was confirmed beyond it; ``None``
    when it ended at the screen."""

    def as_dict(self) -> dict[str, Any]:
        """Return the probe as JSON-compatible values."""
        return {
            "iteration": self.iteration,
            "steps": self.steps,
            "episodes": self.episodes,
            "successes": self.successes,
            "rate": self.rate,
            "seconds": self.seconds,
            "screen_rate": self.screen_rate,
        }


def _require_str(node: Mapping[str, Any], key: str) -> str:
    value = node[key]
    if not isinstance(value, str) or not value:
        raise TypeError(f"training.stop_on_success.{key} must be a non-empty string")
    return value


def _require_int(value: Any, key: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"training.stop_on_success.{key} must be an integer >= {minimum}, got {value!r}"
        )
    return int(value)


def resolve_success_stop(node: Any) -> SuccessStop | None:
    """Validate the ``training.stop_on_success`` node of a run.

    ``None`` keeps the step budget. A mapping must name the ``success_metric``
    and may name a ``cohort_metric``; ``threshold`` (``0.99``), ``warmup_iterations``
    (``50``), ``interval`` (``25``) and ``steps`` (``40``) have defaults.
    ``confirm_steps`` and ``confirm_rate`` come together or not at all.
    """
    if node is None:
        return None
    if not isinstance(node, Mapping):
        raise TypeError(
            "training.stop_on_success must be null or a mapping with success_metric, "
            f"got {type(node).__name__}"
        )
    allowed = {
        "success_metric",
        "cohort_metric",
        "threshold",
        "warmup_iterations",
        "interval",
        "steps",
        "confirm_steps",
        "confirm_rate",
    }
    unexpected = set(node) - allowed
    if unexpected:
        raise TypeError(f"training.stop_on_success received unsupported keys: {sorted(unexpected)}")
    if "success_metric" not in node:
        raise TypeError("training.stop_on_success requires success_metric")
    cohort = node.get("cohort_metric")
    if cohort is not None and (not isinstance(cohort, str) or not cohort):
        raise TypeError("training.stop_on_success.cohort_metric must be null or a non-empty string")
    threshold = _require_rate(node.get("threshold", 0.99), "threshold")
    steps = _require_int(node.get("steps", 40), "steps", 1)
    confirm_steps = node.get("confirm_steps")
    confirm_rate = node.get("confirm_rate")
    if (confirm_steps is None) != (confirm_rate is None):
        raise TypeError("training.stop_on_success needs confirm_steps and confirm_rate together")
    confirmed = confirm_steps is not None
    return SuccessStop(
        success_metric=_require_str(node, "success_metric"),
        cohort_metric=cohort,
        threshold=threshold,
        warmup_iterations=_require_int(node.get("warmup_iterations", 50), "warmup_iterations", 0),
        interval=_require_int(node.get("interval", 25), "interval", 1),
        steps=steps,
        confirm_steps=(
            _require_int(confirm_steps, "confirm_steps", steps + 1) if confirmed else None
        ),
        confirm_rate=_require_rate(confirm_rate, "confirm_rate") if confirmed else None,
    )


def _require_rate(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"training.stop_on_success.{key} must be a real number")
    rate = float(value)
    if not 0.0 < rate <= 1.0:
        raise ValueError(f"training.stop_on_success.{key} must be in (0, 1], got {rate}")
    return rate


def probe_success(env: Any, actor: Any, config: SuccessStop, iteration: int) -> SuccessProbe:
    """Roll the deterministic policy out on ``env`` and return the cohort success rate.

    Every row starts a fresh episode. A cohort row succeeds when its first
    probe episode ends with the success metric set; a row whose episode is
    still running when the probe ends does not. The verdicts are the
    ``reduce: last`` episode values the Manager metrics keep for a row that
    was just reset.

    The probe ends at ``config.steps``, or sooner once no still-running
    episode can change the verdict. A screen below the threshold that reads
    ``config.confirm_rate`` goes on to ``config.confirm_steps``, where late
    successes still count, as they do in a full evaluation.
    """
    metrics = env.env.metrics_manager
    started = time.perf_counter()
    with torch.inference_mode():
        obs, _info = env.reset()
        # The first step publishes the cohort of every row: a reset alone
        # computes no metric.
        actions = actor(obs, stochastic_output=False)
        obs, _reward, dones, _extras = env.step(actions.to(env.device))
        verdict = metrics.step_values(config.success_metric) > 0.5
        cohort = (
            metrics.step_values(config.cohort_metric) < 0.5
            if config.cohort_metric is not None
            else torch.ones_like(verdict)
        )
        episodes = int(cohort.sum())
        # Successes that reach the threshold; with no cohort row nothing does.
        needed = math.ceil(config.threshold * episodes - 1e-9) if episodes else 1
        device = verdict.device
        running = cohort & ~dones.to(device)
        successes = cohort & ~running & verdict
        steps = 1

        def settled() -> bool:
            """Report whether no running episode can change the verdict."""
            count = int(successes.sum())
            return count >= needed or count + int(running.sum()) < needed

        def advance(until: int) -> None:
            nonlocal obs, steps, successes, running
            while steps < until and not settled():
                steps += 1
                actions = actor(obs, stochastic_output=False)
                obs, _reward, dones, _extras = env.step(actions.to(env.device))
                successes |= (
                    running & dones.to(device) & (metrics.step_values(config.success_metric) > 0.5)
                )
                running &= ~dones.to(device)

        advance(config.steps)
        count = int(successes.sum())
        rate = screen = _success_rate(count, episodes)
        screen_rate: float | None = None
        confirm_steps = config.confirm_steps
        confirm_rate = config.confirm_rate
        if (
            rate < config.threshold
            and confirm_steps is not None
            and confirm_rate is not None
            and rate >= confirm_rate
        ):
            advance(confirm_steps)
            count = int(successes.sum())
            rate = _success_rate(count, episodes)
            screen_rate = screen
    # The probe is not training data: the episodes it cut short restart in the
    # logger's books too, like they did in the environment.
    env.episode_returns.zero_()
    env.episode_lengths.zero_()
    return SuccessProbe(
        iteration=iteration,
        steps=steps,
        episodes=episodes,
        successes=count,
        rate=rate,
        seconds=time.perf_counter() - started,
        screen_rate=screen_rate,
    )


def _success_rate(successes: int, episodes: int) -> float:
    return successes / episodes if episodes else 0.0


def _check_metrics(manager: Any, config: SuccessStop) -> None:
    for name in (config.success_metric, config.cohort_metric):
        if name is None:
            continue
        try:
            manager.step_values(name)
        except KeyError as exc:
            raise ValueError(
                f"training.stop_on_success names an unknown episode metric: {exc}"
            ) from exc
        if manager.cfg[name].reduce != "last":
            raise ValueError(
                f"training.stop_on_success needs metric '{name}' with reduce: last, "
                f"got reduce: {manager.cfg[name].reduce!r}"
            )


class _SuccessStop:
    """``act`` hook of one runner: probes at iteration boundaries."""

    def __init__(self, runner: Any, config: SuccessStop) -> None:
        self._runner = runner
        self._config = config
        self._act = runner.alg.act
        self._steps_per_iteration = int(runner.cfg["num_steps_per_env"])
        self._calls = 0
        self._started = time.perf_counter()
        self._initial_timesteps = int(getattr(runner.logger, "tot_timesteps", 0))

    @property
    def _iteration(self) -> int:
        """Index of the iteration that is about to start."""
        learned = int(self._runner.current_learning_iteration)
        return learned if self._calls == 0 else learned + 1

    def _probe_due(self) -> bool:
        iteration = self._iteration
        warmed = iteration - self._config.warmup_iterations
        return warmed >= 0 and warmed % self._config.interval == 0

    def __call__(self, obs: Any) -> torch.Tensor:
        probed = False
        if self._calls % self._steps_per_iteration == 0 and self._probe_due():
            probed = True
            runner = self._runner
            probe = probe_success(runner.env, runner.alg.actor, self._config, self._iteration)
            rate = probe.rate
            screen = (
                f" (screen {probe.screen_rate:.4f} at {self._config.steps} steps)"
                if probe.screen_rate is not None
                else ""
            )
            print(
                f"Success probe at iteration {probe.iteration}: {rate:.4f} of {probe.episodes} "
                f"episodes in {probe.steps} steps{screen}, {probe.seconds:.2f} s "
                f"(stop at {self._config.threshold})"
            )
            writer = getattr(runner.logger, "writer", None)
            if writer is not None:
                writer.add_scalar(PROBE_SCALAR, rate, probe.iteration)
            if rate >= self._config.threshold:
                self._complete(probe)
        self._calls += 1
        if probed:
            # The loop's observation predates the probe; the first action of the
            # iteration reads the state the probe left behind.
            obs = self._runner.env.get_observations()
        return self._act(obs)

    def _complete(self, probe: SuccessProbe) -> None:
        runner = self._runner
        iteration = int(runner.current_learning_iteration)
        checkpoint = Path(runner.logger.log_dir) / f"model_{iteration}.pt"
        runner.save(str(checkpoint))
        runner.logger.stop_logging_writer()
        seconds = time.perf_counter() - self._started
        env_steps = int(runner.logger.tot_timesteps) - self._initial_timesteps
        samples = int(runner.env.num_envs) * self._steps_per_iteration
        print(
            f"Success criterion met at iteration {probe.iteration}: stopping the run, "
            f"checkpoint {checkpoint}"
        )
        raise RunComplete(
            reason=COMPLETION_REASON,
            summary={
                "backend_diagnostics": runner.env.env.get_backend_runtime_diagnostics(),
                "completed_iterations": iteration,
                "total_env_steps": int(runner.logger.tot_timesteps),
                "run_env_steps": env_steps,
                "world_size": 1,
                "num_envs_per_rank": int(runner.env.num_envs),
                "global_num_envs": int(runner.env.num_envs),
                "samples_per_iteration": samples,
                "training_throughput_env_steps_per_sec": env_steps / seconds
                if seconds > 0.0
                else None,
                **_episode_statistics(runner.logger),
                "last_checkpoint": str(checkpoint),
                "training_wall_time_sec": seconds,
                "success_probe": {**probe.as_dict(), "threshold": self._config.threshold},
            },
        )


def _episode_statistics(logger: Any) -> dict[str, float | None]:
    """Return the episode statistics the regular run summary reports."""
    rewards = list(getattr(logger, "rewbuffer", []))
    lengths = list(getattr(logger, "lenbuffer", []))
    return {
        "final_mean_reward": statistics.mean(rewards) if rewards else None,
        "best_mean_reward": max(rewards) if rewards else None,
        "mean_episode_length": statistics.mean(lengths) if lengths else None,
    }


def install_success_stop(runner: Any, config: SuccessStop) -> None:
    """End the run of an rsl-rl ``runner`` when the policy meets the success criterion.

    Hooks the algorithm's ``act``. At every iteration boundary from
    ``warmup_iterations`` on, every ``interval`` iterations, the hook first
    probes the deterministic policy on the training environments. When the
    probe passes, it saves ``model_<iteration>.pt`` and raises
    :class:`~unilab.base.run_control.RunComplete`.
    """
    _check_metrics(runner.env.env.metrics_manager, config)
    runner.alg.act = _SuccessStop(runner, config)
