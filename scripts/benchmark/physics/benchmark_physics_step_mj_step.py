#!/usr/bin/env python3
"""
Benchmark MuJoCo parallel physics execution.

Benchmarks mujoco.rollout with the configured thread count.

Sweeps batch sizes across current locomotion owner task ids
(go2_joystick_flat/g1_walk_flat).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Dict, List, cast

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mujoco
import numpy as np
from mujoco import rollout as mj_rollout

from scripts.benchmark.core import PhysicsStepBenchRecord, save_physics_step_plots
from scripts.benchmark.core import task_names as _task_names
from unilab.utils.device import get_device_info_dict, get_device_info_line

canonical_locomotion_task_ids = _task_names.canonical_locomotion_task_ids
locomotion_task_spec = _task_names.locomotion_task_spec
locomotion_task_model_file = _task_names.locomotion_task_model_file
normalize_locomotion_task_id = _task_names.normalize_locomotion_task_id

DEFAULT_TASK_IDS = canonical_locomotion_task_ids()
DEFAULT_BATCH_SIZES = [2**k for k in range(8, 15)]  # 256 .. 16384


def _keyframe0_state_and_ctrl(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (full physics state, ctrl) from keyframe 0.

    ctrl is `model.key_ctrl[0]` (PD targets that hold the robot at the keyframe pose).
    motrix's benchmark uses the same `keyframes[0].ctrl` so both engines see
    byte-identical inputs and a physically meaningful workload (stable contacts,
    solver actually iterates).
    """
    mujoco_mod = cast(Any, mujoco)
    data = mujoco_mod.MjData(model)
    if model.nkey > 0:
        mujoco_mod.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco_mod.mj_resetData(model, data)
    nstate = mujoco_mod.mj_stateSize(model, mujoco_mod.mjtState.mjSTATE_FULLPHYSICS)
    state0 = np.empty((nstate,), dtype=np.float64)
    mujoco_mod.mj_getState(model, data, state0, mujoco_mod.mjtState.mjSTATE_FULLPHYSICS)
    if model.nu == 0:
        ctrl0 = np.empty((0,), dtype=np.float64)
    elif model.nkey > 0:
        ctrl0 = np.asarray(model.key_ctrl[0], dtype=np.float64).copy()
    else:
        ctrl0 = np.zeros((model.nu,), dtype=np.float64)
    return state0, ctrl0


def _run_rollout(
    runner: mj_rollout.Rollout,
    model_list,
    data_list,
    initial_state: np.ndarray,
    control: np.ndarray,
    state_buf: np.ndarray,
    sensordata_buf: np.ndarray,
    nstep: int,
    niter: int,
) -> float:
    t0 = time.perf_counter()
    for _ in range(niter):
        runner.rollout(
            model_list,
            data_list,
            initial_state,
            control,
            nstep=nstep,
            state=state_buf,
            sensordata=sensordata_buf,
        )
    return (time.perf_counter() - t0) / niter


def _load_task_model(task_name: str) -> Any:
    return cast(Any, mujoco).MjModel.from_xml_path(locomotion_task_model_file(task_name))


def _display_backend(backend: str) -> str:
    if backend.startswith("rollout_") and backend.endswith("t"):
        return f"rollout ({backend[len('rollout_') : -1]} threads)"
    return backend


def _bench_one_task(
    task_name: str,
    batch_sizes: List[int],
    nstep: int,
    nthread: int,
    warmup: int,
    iters: int,
) -> List[PhysicsStepBenchRecord]:
    task_key = normalize_locomotion_task_id(task_name)
    model = _load_task_model(task_key)
    nstate = cast(Any, mujoco).mj_stateSize(model, cast(Any, mujoco).mjtState.mjSTATE_FULLPHYSICS)
    state0, ctrl0 = _keyframe0_state_and_ctrl(model)

    records: List[PhysicsStepBenchRecord] = []
    for batch_size in batch_sizes:
        model_list = [model] * batch_size
        initial_state = np.empty((batch_size, nstate), dtype=np.float64)
        initial_state[:] = state0
        control = np.empty((batch_size, nstep, model.nu), dtype=np.float64)
        control[:] = ctrl0.reshape((1, 1, model.nu))
        state_buf = np.empty((batch_size, nstep, nstate), dtype=np.float64)
        sensordata_buf = np.empty((batch_size, nstep, model.nsensordata), dtype=np.float64)

        actual_nthread = nthread
        data_list = [cast(Any, mujoco).MjData(model) for _ in range(actual_nthread)]
        with mj_rollout.Rollout(nthread=actual_nthread) as runner:
            _run_rollout(
                runner,
                model_list,
                data_list,
                initial_state,
                control,
                state_buf,
                sensordata_buf,
                nstep,
                warmup,
            )
            rollout_t = _run_rollout(
                runner,
                model_list,
                data_list,
                initial_state,
                control,
                state_buf,
                sensordata_buf,
                nstep,
                iters,
            )

        records.append(
            PhysicsStepBenchRecord(
                task=task_key,
                backend=f"rollout_{actual_nthread}t",
                batch_size=batch_size,
                nstep=nstep,
                nthread=actual_nthread,
                avg_time_sec=rollout_t,
                sps=batch_size * nstep / rollout_t,
            )
        )
        print(
            f"[{task_key}] batch={batch_size:5d} "
            f"rollout({actual_nthread}t)={rollout_t * 1000:.3f}ms "
            f"({batch_size * nstep / rollout_t / 1e4:.2f}万fps)"
        )
    return records


def main():
    parser = argparse.ArgumentParser(description="Benchmark MuJoCo rollout physics stepping")
    parser.add_argument("--nstep", type=int, default=20)
    parser.add_argument("--nthread", type=int, default=cpu_count() * 2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument(
        "--tasks",
        type=str,
        default=",".join(DEFAULT_TASK_IDS),
    )
    parser.add_argument(
        "--batch-sizes", type=str, default=",".join(str(x) for x in DEFAULT_BATCH_SIZES)
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="scripts/benchmark/outputs/physics_step/mj_step/results.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="scripts/benchmark/outputs/physics_step/mj_step",
        help="Directory for output plots",
    )
    args = parser.parse_args()

    task_names = [normalize_locomotion_task_id(x) for x in args.tasks.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    print(f"Using mujoco.rollout (requested nthread={args.nthread})")
    print(f"Tasks: {task_names}")
    print(f"Batch sizes: {batch_sizes}")

    records: List[PhysicsStepBenchRecord] = []
    for task_name in task_names:
        records.extend(
            _bench_one_task(
                task_name=task_name,
                batch_sizes=batch_sizes,
                nstep=args.nstep,
                nthread=args.nthread,
                warmup=args.warmup,
                iters=args.iters,
            )
        )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device_info": get_device_info_dict(),
            "tasks": task_names,
            "batch_sizes": batch_sizes,
            "nstep": args.nstep,
            "nthread": args.nthread,
            "warmup": args.warmup,
            "iters": args.iters,
            "backends": sorted({r.backend for r in records}),
        },
        "results": [asdict(r) for r in records],
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_json}")

    out_dir = Path(args.out_dir)
    save_physics_step_plots(
        records,
        out_dir,
        batch_sizes=batch_sizes,
        task_names=task_names,
        device_info=get_device_info_line(),
        task_label=lambda name: locomotion_task_spec(name).display_name,
        backend_label=_display_backend,
    )


if __name__ == "__main__":
    main()
