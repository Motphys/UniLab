from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from scripts.benchmark.core import (
    MLPBenchRecord,
    PhysicsStepBenchRecord,
    plotting,
    print_mlp_table,
    safe_envs_per_sec,
    save_mlp_plots,
    save_physics_step_plots,
)

_TASKS = ("go2_joystick_flat", "g1_walk_flat")
_AVG_TIME_SEC = 1e-3


def _mlp_record() -> MLPBenchRecord:
    return MLPBenchRecord(
        backend="numpy",
        env_num=256,
        warmup=1,
        repeat=3,
        elapsed_sec=[1.0, 2.0, 3.0],
        mean_sec=2.0,
        std_sec=0.5,
        min_sec=1.0,
        max_sec=3.0,
        envs_per_sec=128.0,
    )


def _physics_step_records() -> list[PhysicsStepBenchRecord]:
    return [
        PhysicsStepBenchRecord(
            task=task,
            backend=backend,
            batch_size=batch_size,
            nstep=20,
            nthread=0,
            avg_time_sec=_AVG_TIME_SEC,
            sps=batch_size * 20 / _AVG_TIME_SEC,
        )
        for task in _TASKS
        for backend in ("a", "b")
        for batch_size in (256, 512)
    ]


class _Axis:
    """The slice of a matplotlib Axes that records what the plotter passes in."""

    def __init__(self) -> None:
        self.title = ""
        self.ylabel = ""
        self.lines: list[tuple[str, list[float]]] = []

    def set_title(self, value: str, **kwargs: Any) -> None:
        self.title = value

    def set_ylabel(self, value: str) -> None:
        self.ylabel = value

    def plot(self, xs: list[float], ys: list[float], **kwargs: Any) -> None:
        self.lines.append((kwargs["label"], list(ys)))

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


def test_physics_step_plots_group_by_task_and_backend(monkeypatch, tmp_path: Path) -> None:
    axes: list[_Axis] = []

    def subplots(**kwargs: Any) -> tuple[Any, _Axis]:
        axes.append(_Axis())
        return SimpleNamespace(tight_layout=lambda: None, savefig=lambda *a, **k: None), axes[-1]

    monkeypatch.setattr(plotting, "plt", SimpleNamespace(subplots=subplots, close=lambda fig: None))

    save_physics_step_plots(
        _physics_step_records(),
        tmp_path,
        batch_sizes=[256, 512],
        task_names=list(_TASKS),
        device_info="device X",
        task_label=str.upper,
        backend_label=lambda backend: f"{backend}!",
    )

    fps, per_env = axes
    assert (fps.title, fps.ylabel) == ("Parallel Physics — Total FPS\ndevice X", "Total FPS (x1e4)")
    assert (per_env.title, per_env.ylabel) == (
        "Parallel Physics — Per-Env SPS\ndevice X",
        "Per-Env Steps/s",
    )
    assert [label for label, _ in fps.lines] == [
        "GO2_JOYSTICK_FLAT (a!)",
        "GO2_JOYSTICK_FLAT (b!)",
        "G1_WALK_FLAT (a!)",
        "G1_WALK_FLAT (b!)",
    ]
    assert fps.lines[0][1] == [256 * 20 / _AVG_TIME_SEC / 1e4, 512 * 20 / _AVG_TIME_SEC / 1e4]
    assert per_env.lines[0][1] == [20 / _AVG_TIME_SEC] * 2


def test_shared_plot_helpers_write_their_pngs(tmp_path: Path) -> None:
    saved = save_mlp_plots([_mlp_record()], tmp_path / "mlp", "prefix", device_info="device X")
    assert [Path(path).name for path in saved] == ["prefix_time_ms.png", "prefix_throughput.png"]
    assert all(Path(path).stat().st_size > 0 for path in saved)
    assert save_mlp_plots([], tmp_path / "empty", "prefix") == []

    save_physics_step_plots(
        _physics_step_records(),
        tmp_path / "physics",
        batch_sizes=[256, 512],
        task_names=list(_TASKS),
        device_info="device X",
        task_label=lambda task: task,
    )
    assert sorted(path.name for path in (tmp_path / "physics").iterdir()) == [
        "fps.png",
        "per_env_sps.png",
    ]


def test_print_mlp_table_keeps_its_layout(capsys) -> None:
    # Byte-for-byte the layout printed before the function reused print_table.
    print_mlp_table([_mlp_record()])

    header, separator, row = capsys.readouterr().out.splitlines()
    assert header == "backend | env_num | mean_sec | std_sec  | min_sec  | max_sec  | envs_per_sec"
    assert separator == (
        "--------+---------+----------+----------+----------+----------+-------------"
    )
    assert row == (
        "numpy   | 256     | 2.000000 | 0.500000 | 1.000000 | 3.000000 | "
        + "128.0".ljust(len("envs_per_sec"))
    )


def test_safe_envs_per_sec_guards_unusable_input() -> None:
    zero = [
        safe_envs_per_sec(env_num, mean_sec)
        for env_num, mean_sec in ((10, None), (10, 0.0), (0, 1.0))
    ]
    assert zero == [0.0, 0.0, 0.0]
    assert safe_envs_per_sec(4, 2.0) == 2.0
    assert safe_envs_per_sec(4, 1e-300) == 4e12
