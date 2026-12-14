"""MLP benchmark utilities shared between ANE and MLP inference benchmarks."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import List, Tuple

from .output import print_table

_MIN_MEAN_SEC = 1e-12


@dataclass
class MLPBenchRecord:
    backend: str
    env_num: int
    warmup: int
    repeat: int
    elapsed_sec: List[float]
    mean_sec: float
    std_sec: float
    min_sec: float
    max_sec: float
    envs_per_sec: float


def env_nums_pow2(pow_min: int, pow_max: int) -> List[int]:
    return [2**k for k in range(pow_min, pow_max + 1)]


def safe_envs_per_sec(env_num: int, mean_sec: float | None) -> float:
    """Envs per second, or zero for a missing timing or a non-positive input."""
    if mean_sec is None or mean_sec <= 0 or env_num <= 0:
        return 0.0
    mean_sec = max(mean_sec, _MIN_MEAN_SEC)
    return env_num / mean_sec


def mlp_param_count(obs_dim: int, action_dim: int, hidden_dims: List[int]) -> int:
    """Total number of parameters (weights + biases) for obs->hidden->...->action MLP."""
    dims = [obs_dim] + hidden_dims + [action_dim]
    return sum((dims[i] + 1) * dims[i + 1] for i in range(len(dims) - 1))


def trimmed_mean(samples: List[float]) -> Tuple[float, float, List[float]]:
    """Drop one min and one max, return (mean of middle, std of middle, trimmed list)."""
    if len(samples) < 3:
        m = statistics.mean(samples)
        s = statistics.pstdev(samples) if len(samples) > 1 else 0.0
        return m, s, list(samples)
    sorted_s = sorted(samples)
    trimmed = sorted_s[1:-1]
    return statistics.mean(trimmed), statistics.pstdev(trimmed), trimmed


def print_mlp_table(records: List[MLPBenchRecord]) -> None:
    if not records:
        print("No benchmark records.")
        return
    print_table(
        [
            {
                "backend": r.backend,
                "env_num": str(r.env_num),
                "mean_sec": f"{r.mean_sec:.6f}",
                "std_sec": f"{r.std_sec:.6f}",
                "min_sec": f"{r.min_sec:.6f}",
                "max_sec": f"{r.max_sec:.6f}",
                "envs_per_sec": f"{r.envs_per_sec:.1f}",
            }
            for r in records
        ],
        ["backend", "env_num", "mean_sec", "std_sec", "min_sec", "max_sec", "envs_per_sec"],
    )
