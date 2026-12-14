"""Plotting utilities for benchmark results."""

from pathlib import Path
from typing import Any, Callable, Dict, List

from .mlp_utils import MLPBenchRecord
from .record import PhysicsStepBenchRecord

plt: Any | None = None
try:
    import matplotlib as _matplotlib

    _matplotlib.use("Agg")
    import matplotlib.pyplot as _plt

    plt = _plt
except Exception:
    plt = None


def save_line_plot(
    records: List[Dict[str, Any]],
    x_key: str,
    y_key: str,
    group_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    xscale: str = "log",
    yscale: str = "log",
    device_info: str = "",
) -> bool:
    if plt is None or not records:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    groups = sorted({r[group_key] for r in records})

    fig, ax = plt.subplots(figsize=(10, 6))
    for group in groups:
        subset = sorted([r for r in records if r[group_key] == group], key=lambda x: x[x_key])
        if not subset:
            continue
        x = [r[x_key] for r in subset]
        y = [r[y_key] for r in subset]
        ax.plot(x, y, marker="o", label=group)

    full_title = f"{title}\n{device_info}" if device_info else title
    ax.set_title(full_title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xscale:
        ax.set_xscale(xscale, base=2 if xscale == "log" else 10)
    if yscale:
        ax.set_yscale(yscale)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def save_mlp_plots(
    records: List[MLPBenchRecord],
    plot_dir: Path,
    file_prefix: str,
    *,
    device_info: str = "",
) -> List[str]:
    """Save mean-time and throughput plots of an MLP inference benchmark.

    Both plots step through ``env_num`` on a base-2 log axis with one line per
    backend. ``device_info`` is appended to the titles. Returns the resolved
    paths of the written PNGs; empty when matplotlib is unavailable or there
    are no records.
    """
    if plt is None or not records:
        return []
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    backends = sorted({r.backend for r in records})
    env_nums = sorted({r.env_num for r in records})

    # Safe minimum for log-scale y (avoid log(0))
    _min_time_ms = 1e-9
    _min_throughput = 1e-6

    # 1) Mean time (ms) vs env_num
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    for backend in backends:
        subset = sorted(
            [r for r in records if r.backend == backend],
            key=lambda x: x.env_num,
        )
        if not subset:
            continue
        x = [r.env_num for r in subset]
        y = [max(_min_time_ms, r.mean_sec * 1000.0) for r in subset]
        ax1.plot(x, y, marker="o", label=backend)
    ax1.set_title(f"MLP inference time (ms) vs env_num\n{device_info}")
    ax1.set_xlabel("env_num")
    ax1.set_ylabel("Mean time (ms)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(env_nums)
    ax1.set_xticklabels([str(v) for v in env_nums])
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    out1 = plot_dir / f"{file_prefix}_time_ms.png"
    fig1.savefig(out1, dpi=150)
    plt.close(fig1)
    saved.append(str(out1.resolve()))

    # 2) Throughput (envs/s) vs env_num
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    for backend in backends:
        subset = sorted(
            [r for r in records if r.backend == backend],
            key=lambda x: x.env_num,
        )
        if not subset:
            continue
        x = [r.env_num for r in subset]
        y = [max(_min_throughput, r.envs_per_sec) for r in subset]
        ax2.plot(x, y, marker="o", label=backend)
    ax2.set_title(f"MLP inference throughput (envs/s) vs env_num\n{device_info}")
    ax2.set_xlabel("env_num")
    ax2.set_ylabel("Envs per second")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(env_nums)
    ax2.set_xticklabels([str(v) for v in env_nums])
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    out2 = plot_dir / f"{file_prefix}_throughput.png"
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)
    saved.append(str(out2.resolve()))

    return saved


def save_physics_step_plots(
    records: List[PhysicsStepBenchRecord],
    out_dir: Path,
    *,
    batch_sizes: List[int],
    task_names: List[str],
    device_info: str,
    task_label: Callable[[str], str],
    backend_label: Callable[[str], str] = lambda backend: backend,
) -> None:
    """Save the total-FPS and per-env-SPS plots of a physics-step benchmark.

    Each ``(task, backend)`` pair in ``records`` becomes one line per plot,
    drawn against ``batch_size`` on a base-2 log axis with ticks at
    ``batch_sizes``. ``task_label`` and ``backend_label`` map names to legend
    text, and ``device_info`` is appended to both titles.
    """
    if plt is None:
        raise RuntimeError("matplotlib is required to save physics-step plots")
    common = dict(
        batch_sizes=batch_sizes,
        task_names=task_names,
        task_label=task_label,
        backend_label=backend_label,
        device_info=device_info,
    )
    fps_png = out_dir / "fps.png"
    _save_physics_step_plot(
        records,
        fps_png,
        title="Parallel Physics — Total FPS",
        ylabel="Total FPS (x1e4)",
        y_of=lambda r: r.sps / 1e4,
        **common,
    )
    print(f"Saved FPS plot to {fps_png}")
    sps_png = out_dir / "per_env_sps.png"
    _save_physics_step_plot(
        records,
        sps_png,
        title="Parallel Physics — Per-Env SPS",
        ylabel="Per-Env Steps/s",
        y_of=lambda r: r.sps / r.batch_size,
        **common,
    )
    print(f"Saved per-env SPS plot to {sps_png}")


def _save_physics_step_plot(
    records: List[PhysicsStepBenchRecord],
    out_png: Path,
    *,
    batch_sizes: List[int],
    task_names: List[str],
    title: str,
    ylabel: str,
    y_of: Callable[[PhysicsStepBenchRecord], float],
    task_label: Callable[[str], str],
    backend_label: Callable[[str], str],
    device_info: str,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title(f"{title}\n{device_info}", fontsize=9)

    for task_name in task_names:
        for backend in sorted({r.backend for r in records if r.task == task_name}):
            recs = sorted(
                [r for r in records if r.task == task_name and r.backend == backend],
                key=lambda r: r.batch_size,
            )
            ax.plot(
                [r.batch_size for r in recs],
                [y_of(r) for r in recs],
                marker="o",
                linestyle="-",
                label=f"{task_label(task_name)} ({backend_label(backend)})",
            )

    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.set_xticklabels([str(b) for b in batch_sizes], rotation=30, ha="right")
    ax.set_xlabel("Batch Size (Num Envs)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
