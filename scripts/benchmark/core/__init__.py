"""Core benchmark utilities for standardized benchmarking."""

from .backends import available_backends, mlx_dtype, numpy_dtype, sync_backend, torch_dtype
from .mlp_utils import (
    MLPBenchRecord,
    env_nums_pow2,
    mlp_param_count,
    print_mlp_table,
    safe_envs_per_sec,
    trimmed_mean,
)
from .output import print_table, save_json
from .plotting import save_line_plot, save_mlp_plots, save_physics_step_plots
from .record import BenchRecord, PhysicsStepBenchRecord
from .runner import bench_callable, summarize
from .utils import normalize_dtypes, parse_dtypes, parse_sizes, pow2_sizes

__all__ = [
    "available_backends",
    "numpy_dtype",
    "torch_dtype",
    "mlx_dtype",
    "sync_backend",
    "BenchRecord",
    "PhysicsStepBenchRecord",
    "MLPBenchRecord",
    "bench_callable",
    "summarize",
    "parse_sizes",
    "pow2_sizes",
    "parse_dtypes",
    "normalize_dtypes",
    "print_table",
    "save_json",
    "save_line_plot",
    "save_mlp_plots",
    "save_physics_step_plots",
    "env_nums_pow2",
    "mlp_param_count",
    "safe_envs_per_sec",
    "trimmed_mean",
    "print_mlp_table",
]
