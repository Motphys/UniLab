"""Production short-trajectory differential for the ``mjwarp`` owner profile.

The oracle observes only public backend state and sensors at the ``SimBackend``
boundary. Parity between the adapters themselves is owned by unisim; this file
keeps one thin case proving that UniLab's own G1 owner asset runs the same
short trajectory on both production backends, and that mjwarp replays it
bit-for-bit on a repeat run.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest
import torch
from unisim.backend.mjwarp.dependencies import load_mjwarp_dependencies

from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg

pytestmark = pytest.mark.slow

# The open-loop schedule below topples the G1 after about 52 control steps on
# both backends alike. Contact impulses of the fall amplify float32/float64
# solver differences, so the oracle stops inside the contact-stable window.
_STEPS = 40
_ATOL = 1.0e-4
_RTOL = 1.0e-3
_SEED = 0
_SENSOR_NAMES = ("torso_upvector", "pelvis_local_linvel", "torso_gyro")


def _require_cuda_mjwarp() -> None:
    if sys.platform == "darwin":
        pytest.skip("mjwarp is a CUDA-only backend; macOS has no supported CUDA runtime")
    dependencies = load_mjwarp_dependencies()
    if not bool(dependencies.warp.get_device().is_cuda):
        pytest.fail("mjwarp trajectory differential requires an active CUDA Warp device")


def _scene() -> SceneCfg:
    from unilab.assets import ASSETS_ROOT_PATH

    return SceneCfg(model_file=str(ASSETS_ROOT_PATH / "robots" / "g1" / "scene_flat.xml"))


def _tensor_device(backend: Any) -> torch.device:
    """First device the adapter accepts tensor operands on, host first."""
    declared = backend.get_tensor_capabilities().torch_devices
    if "cpu" in declared or not declared:
        return torch.device("cpu")
    return torch.device(declared[0])


def _initial_state(backend: Any, num_envs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a frozen, public G1 standing state without backend-private metadata."""
    device = _tensor_device(backend)
    stand_qpos = backend.get_keyframe_qpos("stand")
    qpos = torch.as_tensor(
        np.broadcast_to(stand_qpos, (num_envs, stand_qpos.size)).copy(), device=device
    )
    qvel = torch.zeros((num_envs, backend.get_init_qvel().size), dtype=torch.float32, device=device)
    return qpos, qvel


def _control(backend: Any, step: int) -> torch.Tensor:
    """Return a stable, deterministic action schedule shared by every world."""
    actuator_ids = np.arange(backend.num_actuators, dtype=np.float32)
    # This low-amplitude schedule exercises nonzero actuator control at every
    # step while keeping the robot standing for the compared window.  It avoids
    # turning a backend parity oracle into a chaotic long-horizon benchmark
    # with a different acceptance question.
    action = 0.005 * np.sin(0.13 * actuator_ids + 0.17 * step + 0.13 * _SEED)
    return torch.as_tensor(
        np.broadcast_to(action, (backend.num_envs, backend.num_actuators)).copy(),
        device=_tensor_device(backend),
    )


def _snapshot(backend: Any) -> dict[str, np.ndarray]:
    """Copy public observables so later backend mutations cannot change evidence."""
    layout = backend.get_root_state_layout("pelvis")
    qpos_ids = np.asarray(layout.qpos_indices)
    qvel_ids = np.asarray(layout.qvel_indices)
    qpos = backend.get_state_views(("qpos",))["qpos"].detach().cpu().numpy()
    qvel = backend.get_state_views(("qvel",))["qvel"].detach().cpu().numpy()
    fields = {
        "base_pos": qpos[:, qpos_ids[:3]],
        "base_quat": qpos[:, qpos_ids[3:7]],
        "base_lin_vel": qvel[:, qvel_ids[:3]],
        "base_ang_vel": qvel[:, qvel_ids[3:6]],
        "dof_pos": np.delete(qpos, qpos_ids, axis=1),
        "dof_vel": np.delete(qvel, qvel_ids, axis=1),
    }
    fields.update(
        {
            f"sensor.{name}": backend.get_sensor_view(name).detach().cpu().numpy()
            for name in _SENSOR_NAMES
        }
    )
    return fields


def _step(backend: Any, ctrl: torch.Tensor) -> None:
    """Advance one control interval and await its receipt before the next read."""
    result = backend.step_tensor(ctrl, nsteps=3)
    completion = result.get("completion") if result else None
    if completion is not None:
        completion.wait_before_read()


def _run(backend: Any, num_envs: int) -> dict[str, list[np.ndarray]]:
    qpos, qvel = _initial_state(backend, num_envs)
    backend.set_state_tensor(
        torch.arange(num_envs, dtype=torch.int64, device=_tensor_device(backend)),
        qpos,
        qvel,
    )
    samples: dict[str, list[np.ndarray]] = {}
    for step in range(_STEPS + 1):
        for name, value in _snapshot(backend).items():
            samples.setdefault(name, []).append(value.copy())
        if step < _STEPS:
            _step(backend, _control(backend, step))
    return samples


def _align_quaternion_sign(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Treat `q` and `-q` as the same public orientation representation."""
    aligned = candidate.copy()
    signs = np.where(np.sum(reference * aligned, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    return aligned * signs


def _assert_close(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    *,
    num_envs: int,
    comparison: str,
) -> None:
    assert reference.keys() == candidate.keys()
    for name, expected in reference.items():
        actual = candidate[name]
        if name == "base_quat":
            actual = _align_quaternion_sign(expected, actual)
        close = np.isclose(actual, expected, rtol=_RTOL, atol=_ATOL)
        if bool(np.all(close)):
            continue
        mismatch = tuple(
            int(value) for value in np.unravel_index(np.flatnonzero(~close)[0], close.shape)
        )
        max_error = float(np.max(np.abs(actual - expected)))
        raise AssertionError(
            f"{comparison} public trajectory mismatch "
            f"num_envs={num_envs} field={name!r} "
            f"first_index={mismatch} max_abs_error={max_error:.9g} "
            f"atol={_ATOL} rtol={_RTOL}"
        )


@pytest.mark.parametrize("num_envs", (1, 32), ids=("batch-1", "batch-32"))
def test_g1_short_trajectory_matches_mujoco(num_envs: int) -> None:
    """Compare frozen G1 public trajectories and repeat-run Warp determinism."""
    _require_cuda_mjwarp()
    mujoco_backend = create_backend("mujoco", _scene(), num_envs, 0.02 / 3.0, base_name="pelvis")
    mujoco_backend.materialize()
    mjwarp_backend = create_backend("mjwarp", _scene(), num_envs, 0.02 / 3.0, base_name="pelvis")

    mujoco_trajectory = {k: np.stack(v) for k, v in _run(mujoco_backend, num_envs).items()}
    mjwarp_trajectory = {k: np.stack(v) for k, v in _run(mjwarp_backend, num_envs).items()}
    _assert_close(
        mujoco_trajectory, mjwarp_trajectory, num_envs=num_envs, comparison="mujoco/mjwarp"
    )

    repeated_mjwarp_trajectory = {k: np.stack(v) for k, v in _run(mjwarp_backend, num_envs).items()}
    _assert_close(
        mjwarp_trajectory,
        repeated_mjwarp_trajectory,
        num_envs=num_envs,
        comparison="mjwarp repeat-run",
    )
