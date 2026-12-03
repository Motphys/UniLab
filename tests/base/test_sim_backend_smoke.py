"""Fast smoke tests for representative SimBackend contracts.

These tests stay in the default lane to cover the owner-layer backend
contract without duplicating the adapter-owned full backend matrix.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import torch
from unisim.backend.mujoco.xml import get_named_body_ids
from unisim.dr.types import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
    INTERVAL_TERM_PUSH,
    IntervalRandomizationPlan,
    IntervalTermOp,
    TensorResetRandomizationPayload,
)

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.entity import EntityCfg, EntityScene
from unilab.base.scene import SceneCfg

pytest.importorskip("mujoco", reason="mujoco not installed")
pytest.importorskip(
    "unisim.backend.mujoco.backend",
    reason="unisim-core MuJoCo adapter (mjbatch build) not available",
)


def _xml(robot: str, scene: str = "scene_flat.xml") -> str:
    return str(ASSETS_ROOT_PATH / "robots" / robot / scene)


BASIC_ROBOTS = [
    pytest.param(dict(model_file=_xml("g1"), base_name="pelvis"), id="g1"),
    pytest.param(dict(model_file=_xml("go2"), base_name="base"), id="go2"),
]

_G1 = dict(model_file=_xml("g1"), base_name="pelvis")

NUM_ENVS = 2
SIM_DT = 0.005
_CROSS_BACKEND_ATOL = 2e-3


def _shape(arr: np.ndarray, *expected: int) -> None:
    assert arr.shape == expected, f"expected shape {expected}, got {arr.shape}"


def _mujoco_module() -> Any:
    import mujoco

    return cast(Any, mujoco)


def _unit_quat(q: np.ndarray, tag: str = "") -> None:
    np.testing.assert_allclose(
        np.linalg.norm(q, axis=-1),
        1.0,
        atol=1e-5,
        err_msg=f"quaternion not unit — {tag}",
    )


def _identity_qpos_mujoco(nq: int, xyz=(0.0, 0.0, 0.8)) -> np.ndarray:
    q = np.zeros((1, nq))
    q[0, :3] = xyz
    q[0, 3] = 1.0
    return q


def _mujoco_expected_dof_dims(model) -> tuple[int, int]:
    mujoco = _mujoco_module()

    if model.njnt > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
        return model.nq - 7, model.nv - 6
    return model.nq, model.nv


def _step(backend, ctrl: np.ndarray, nsteps: int = 1) -> None:
    backend.step_tensor(torch.as_tensor(ctrl, dtype=torch.float32), nsteps=nsteps)


def _set_state(
    backend, env_ids: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, randomization=None
) -> None:
    backend.set_state_tensor(
        torch.as_tensor(env_ids, dtype=torch.int64),
        torch.as_tensor(qpos, dtype=torch.float32),
        torch.as_tensor(qvel, dtype=torch.float32),
        randomization=randomization,
    )


def _sensor(backend, name: str) -> np.ndarray:
    return backend.get_sensor_view(name).detach().cpu().numpy()


@pytest.mark.parametrize("robot", BASIC_ROBOTS)
def test_mujoco_backend_smoke_contract(robot):
    from unisim.backend.mujoco.backend import MuJoCoBackend

    bkd = MuJoCoBackend(
        SceneCfg(model_file=robot["model_file"]),
        NUM_ENVS,
        SIM_DT,
        base_name=robot["base_name"],
        add_body_sensors=True,
    )
    bkd.materialize()

    assert bkd.num_envs == NUM_ENVS
    assert bkd.model is not None
    assert bkd._pool is not None

    _step(bkd, np.zeros((NUM_ENVS, bkd.model.nu)), nsteps=2)

    assert bkd.get_scene_visual_model_file() == str(bkd.scene_visual_model_file)

    qpos = _identity_qpos_mujoco(bkd.model.nq, xyz=(1.0, 2.0, 0.8))
    _set_state(bkd, np.array([0]), qpos, np.zeros((1, bkd.model.nv)))
    np.testing.assert_allclose(
        _sensor(bkd, f"track_pos_w_{robot['base_name']}")[0], (1.0, 2.0, 0.8), atol=1e-5
    )
    _unit_quat(_sensor(bkd, f"track_quat_w_{robot['base_name']}"), "MuJoCo smoke")

    caps = bkd.get_dr_capabilities()
    assert {
        "base_mass_delta",
        "base_com_offset",
        "gravity",
        "body_iquat",
        "body_inertia",
        "body_mass",
        "dof_armature",
        "geom_friction",
        "kp",
        "kd",
    }.issubset(caps.supported_reset_terms)
    assert caps.supports_interval_term(INTERVAL_TERM_PUSH)
    assert caps.supports_interval_term(INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA)
    assert caps.supports_interval_term(INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA)
    assert caps.supports_interval_term(INTERVAL_TERM_BODY_FORCE)
    assert caps.supports_interval_term(INTERVAL_TERM_BODY_TORQUE)


def test_entity_joint_limits_follow_non_root_freejoint_qpos_offset(tmp_path):
    from unilab.base.backend_factory import create_backend

    model_file = tmp_path / "free_object_with_hinge.xml"
    model_file.write_text(
        """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="robot">
      <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
      <geom size="0.05"/>
    </body>
    <body name="lid_base" pos="0 0 1">
      <freejoint name="object_root"/>
      <geom size="0.05"/>
      <body name="lid" pos="0.1 0 0">
        <joint name="hinge" axis="0 0 1" range="-0.5 0.5"/>
        <geom size="0.05"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="slide_ctrl" joint="slide" kp="10"/></actuator>
</mujoco>
""".strip()
    )
    backend = create_backend(
        "mujoco", SceneCfg(model_file=str(model_file)), num_envs=1, sim_dt=SIM_DT
    )
    np.testing.assert_array_equal(backend.get_joint_dof_pos_indices(["hinge"]), [8])

    scene = EntityScene(
        {
            "robot": EntityCfg(joint_names=("slide",), actuator_names=("slide_ctrl",)),
            "object": EntityCfg(root_body_name="lid_base", joint_names=("hinge",)),
        },
        backend,
    )

    robot_limits = scene["robot"].data.soft_joint_pos_limits(torch.device("cpu"))
    object_limits = scene["object"].data.soft_joint_pos_limits(torch.device("cpu"))
    torch.testing.assert_close(robot_limits, torch.tensor([[-1.0, 1.0]]))
    torch.testing.assert_close(object_limits, torch.tensor([[-0.5, 0.5]]))


def test_mujoco_interval_root_velocity_kick_is_row_selective_and_refreshes_sensors():
    from unisim.backend.mujoco.backend import MuJoCoBackend

    bkd = MuJoCoBackend(
        SceneCfg(model_file=_xml("go2")),
        NUM_ENVS,
        SIM_DT,
        base_name="base",
        add_body_sensors=True,
    )
    bkd.materialize()
    qpos = np.broadcast_to(bkd.get_default_qpos(), (NUM_ENVS, bkd.model.nq)).copy()
    qvel = np.zeros((NUM_ENVS, bkd.model.nv), dtype=np.float64)
    _set_state(bkd, np.arange(NUM_ENVS, dtype=np.int32), qpos, qvel)
    _step(bkd, np.zeros((NUM_ENVS, bkd.model.nu)), nsteps=1)
    assert bkd._pool is not None
    # Refresh the derived fields (sensors one substep behind after step()).
    bkd._pool.forward()
    bkd._sync_sensor_mirror()

    # get_physics_state rows are [time, qpos, qvel].
    idx_qpos = 1
    idx_qvel = 1 + bkd.nq

    body_ids = bkd.get_body_ids(("base",))
    state_before = bkd.get_physics_state().copy()
    body_velocity_before = _sensor(bkd, "track_linvel_w_base").copy()
    delta = torch.zeros((NUM_ENVS, 1, 3), dtype=torch.float64)
    delta[1, 0] = torch.tensor([0.25, -0.4, 0.15], dtype=torch.float64)

    bkd.apply_interval_randomization(
        IntervalRandomizationPlan(
            ops=(
                IntervalTermOp(
                    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    delta,
                    body_ids=torch.as_tensor(body_ids),
                ),
            )
        )
    )

    state_after = bkd.get_physics_state()
    body_velocity_after = _sensor(bkd, "track_linvel_w_base")
    np.testing.assert_array_equal(state_after[0], state_before[0])
    np.testing.assert_allclose(state_after[1, 0], state_before[1, 0], atol=1e-12)
    np.testing.assert_allclose(
        state_after[1, idx_qpos:idx_qvel],
        state_before[1, idx_qpos:idx_qvel],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        state_after[1, idx_qvel + 3 :],
        state_before[1, idx_qvel + 3 :],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        state_after[1, idx_qvel : idx_qvel + 3],
        state_before[1, idx_qvel : idx_qvel + 3] + delta[1, 0].numpy(),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        body_velocity_after[1],
        body_velocity_before[1] + delta[1, 0].numpy(),
        atol=1e-6,
    )


def test_mujoco_interval_root_velocity_kick_rejects_invalid_contracts():
    from unisim.backend.mujoco.backend import MuJoCoBackend

    bkd = MuJoCoBackend(
        SceneCfg(model_file=_xml("go2")),
        NUM_ENVS,
        SIM_DT,
        base_name="base",
    )
    body_ids = bkd.get_body_ids(("base",))
    delta = torch.zeros((NUM_ENVS, 1, 3), dtype=torch.float64)

    with pytest.raises(RuntimeError, match="requires a materialized backend"):
        bkd.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        delta,
                        body_ids=torch.as_tensor(body_ids),
                    ),
                )
            )
        )

    bkd.materialize()
    with pytest.raises(TypeError, match="body_ids must be a 1-D integer array"):
        bkd.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        delta,
                        body_ids=torch.as_tensor(body_ids.astype(np.float64)),
                    ),
                )
            )
        )
    with pytest.raises(NotImplementedError, match="only supports the configured free root"):
        bkd.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        delta,
                        body_ids=torch.as_tensor([int(body_ids[0]) + 1], dtype=torch.int32),
                    ),
                )
            )
        )
    with pytest.raises(ValueError, match=r"shape .* expected \(2, 1, 3\)"):
        bkd.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        torch.zeros((NUM_ENVS + 1, 1, 3), dtype=torch.float64),
                        body_ids=torch.as_tensor(body_ids),
                    ),
                )
            )
        )
    with pytest.raises(ValueError, match="payload must have ndim 3"):
        bkd.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        torch.zeros((NUM_ENVS, 3), dtype=torch.float64),
                        body_ids=torch.as_tensor(body_ids),
                    ),
                )
            )
        )
    invalid = delta.clone()
    invalid[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="contains NaN or Inf"):
        bkd.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        invalid,
                        body_ids=torch.as_tensor(body_ids),
                    ),
                )
            )
        )


def test_mujoco_interval_root_angular_velocity_kick_converts_to_body_frame():
    from unisim.backend.mujoco.backend import MuJoCoBackend

    bkd = MuJoCoBackend(
        SceneCfg(model_file=_xml("go2")),
        NUM_ENVS,
        SIM_DT,
        base_name="base",
        add_body_sensors=True,
    )
    bkd.materialize()
    qpos = np.broadcast_to(bkd.get_default_qpos(), (NUM_ENVS, bkd.model.nq)).copy()
    # Hover far above the terrain and yaw the root by +90 degrees: without
    # contact the orientation is exactly preserved across the probe step.
    qpos[:, 2] += 2.0
    half = np.sqrt(0.5)
    qpos[:, 3:7] = [half, 0.0, 0.0, half]
    qvel = np.zeros((NUM_ENVS, bkd.model.nv), dtype=np.float64)
    _set_state(bkd, np.arange(NUM_ENVS, dtype=np.int32), qpos, qvel)

    body_ids = bkd.get_body_ids(("base",))
    delta = torch.zeros((NUM_ENVS, 1, 3), dtype=torch.float64)
    delta[1, 0] = torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64)  # world-frame +x angular rate

    bkd.apply_interval_randomization(
        IntervalRandomizationPlan(
            ops=(
                IntervalTermOp(
                    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                    delta,
                    body_ids=torch.as_tensor(body_ids),
                ),
            )
        )
    )

    state_after = bkd.get_physics_state()
    idx_qvel = 1 + bkd.nq
    # The free-root qvel angular channels are body-frame: yaw(+90deg) maps the
    # world-frame +x kick onto body-frame -y.
    np.testing.assert_allclose(
        state_after[0, idx_qvel + 3 : idx_qvel + 6],
        0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        state_after[1, idx_qvel + 3 : idx_qvel + 6],
        [0.0, -0.5, 0.0],
        atol=1e-7,
    )
    # The world-frame read-back recovers the sampled delta.
    np.testing.assert_allclose(
        _sensor(bkd, "track_angvel_w_base")[1],
        [0.5, 0.0, 0.0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _sensor(bkd, "track_angvel_w_base")[0],
        [0.0, 0.0, 0.0],
        atol=1e-6,
    )


def test_mujoco_interval_body_force_and_torque_have_observable_effect(tmp_path):
    from unisim.backend.mujoco.backend import MuJoCoBackend

    # A single free body gives exact rigid-body dynamics: dv = F/m * dt and
    # dw = I^-1 tau * dt at identity orientation with diagonal inertia.
    model_file = tmp_path / "free_body.xml"
    model_file.write_text(
        """
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 5">
      <freejoint/>
      <inertial mass="2.0" diaginertia="0.5 0.5 0.5" pos="0 0 0"/>
      <geom type="sphere" size="0.1" mass="2.0"/>
    </body>
  </worldbody>
</mujoco>
""".strip()
    )
    bkd = MuJoCoBackend(SceneCfg(model_file=str(model_file)), NUM_ENVS, SIM_DT, base_name="ball")
    bkd.materialize()
    caps = bkd.get_dr_capabilities()
    assert caps.supports_interval_term(INTERVAL_TERM_BODY_FORCE)
    assert caps.supports_interval_term(INTERVAL_TERM_BODY_TORQUE)

    body_ids = bkd.get_body_ids(("ball",))
    qpos = np.broadcast_to(bkd.get_default_qpos(), (NUM_ENVS, bkd.model.nq)).copy()
    qvel0 = np.zeros((NUM_ENVS, bkd.model.nv), dtype=np.float64)
    ids = np.arange(NUM_ENVS, dtype=np.int32)
    ctrl = np.zeros((NUM_ENVS, bkd.model.nu))

    _set_state(bkd, ids, qpos, qvel0)
    _step(bkd, ctrl, nsteps=1)
    idx_qvel = 1 + bkd.nq
    baseline = bkd.get_physics_state()[:, idx_qvel : idx_qvel + 6].copy()

    force = torch.zeros((NUM_ENVS, 1, 3), dtype=torch.float64)
    force[:, 0, 2] = 10.0  # N, world +z
    torque = torch.zeros((NUM_ENVS, 1, 3), dtype=torch.float64)
    torque[:, 0, 2] = 1.0  # Nm, world z

    _set_state(bkd, ids, qpos, qvel0)
    bkd.apply_interval_randomization(
        IntervalRandomizationPlan(
            ops=(
                IntervalTermOp(INTERVAL_TERM_BODY_FORCE, force, body_ids=torch.as_tensor(body_ids)),
                IntervalTermOp(
                    INTERVAL_TERM_BODY_TORQUE, torque, body_ids=torch.as_tensor(body_ids)
                ),
            )
        )
    )
    _step(bkd, ctrl, nsteps=1)
    kicked = bkd.get_physics_state()[:, idx_qvel : idx_qvel + 6]

    # Free fall is common to both runs, so the staged wrench adds exactly
    # F/m * dt to linear z and tau/I * dt to angular z.
    np.testing.assert_allclose(kicked[:, 2] - baseline[:, 2], 10.0 / 2.0 * SIM_DT, rtol=1e-3)
    np.testing.assert_allclose(kicked[:, 5] - baseline[:, 5], 1.0 / 0.5 * SIM_DT, rtol=1e-3)
    np.testing.assert_allclose(kicked[:, [0, 1, 3, 4]], baseline[:, [0, 1, 3, 4]], atol=1e-9)


@pytest.mark.parametrize("robot", BASIC_ROBOTS)
def test_motrix_backend_smoke_contract(robot):
    pytest.importorskip("motrixsim")

    from unisim.backend.motrix.backend import MotrixBackend

    bkd = MotrixBackend(
        SceneCfg(model_file=robot["model_file"]),
        NUM_ENVS,
        SIM_DT,
        base_name=robot["base_name"],
        add_body_sensors=True,
    )

    assert bkd.num_envs == NUM_ENVS
    assert bkd.model is not None
    assert bkd.data is not None

    ctrl = np.zeros_like(bkd.data.actuator_ctrls)
    _step(bkd, ctrl, nsteps=2)

    nq = bkd.get_default_qpos().size
    nv = bkd.get_init_qvel().size
    qpos = _identity_qpos_mujoco(nq, xyz=(1.0, 2.0, 0.8))
    gravity = np.asarray([[1.0, 2.0, -3.0]], dtype=np.float64)
    _set_state(
        bkd,
        np.array([0]),
        qpos,
        np.zeros((1, nv)),
        randomization=TensorResetRandomizationPayload(
            gravity=torch.as_tensor(gravity, dtype=torch.float32)
        ),
    )
    base_name = robot["base_name"]
    np.testing.assert_allclose(
        _sensor(bkd, f"track_pos_w_{base_name}")[0], (1.0, 2.0, 0.8), atol=1e-4
    )
    np.testing.assert_allclose(bkd.model.get_gravity_override(bkd.data)[0], gravity[0])
    _unit_quat(_sensor(bkd, f"track_quat_w_{base_name}"), "Motrix smoke")

    caps = bkd.get_dr_capabilities()
    assert {"base_mass_delta", "base_com_offset", "gravity", "kp", "kd"}.issubset(
        caps.supported_reset_terms
    )
    assert caps.supports_interval_term(INTERVAL_TERM_PUSH)
    play_caps = bkd.get_play_capabilities()
    assert play_caps.supports_native_interactive_renderer
    assert play_caps.supports_native_video_capture


@pytest.mark.parametrize(
    "robot",
    [
        pytest.param(dict(model_file=_xml("g1"), base_name="pelvis"), id="g1"),
        pytest.param(dict(model_file=_xml("go2"), base_name="base"), id="go2"),
    ],
)
def test_cross_backend_base_pose_smoke(robot):
    pytest.importorskip("motrixsim")

    from unisim.backend.motrix.backend import MotrixBackend
    from unisim.backend.mujoco.backend import MuJoCoBackend

    mj = MuJoCoBackend(
        SceneCfg(model_file=robot["model_file"]), NUM_ENVS, SIM_DT, base_name=robot["base_name"]
    )
    mj.materialize()
    mx = MotrixBackend(
        SceneCfg(model_file=robot["model_file"]), NUM_ENVS, SIM_DT, base_name=robot["base_name"]
    )

    nq, nv = mj.model.nq, mj.model.nv
    qpos = np.tile(_identity_qpos_mujoco(nq), (NUM_ENVS, 1))
    qvel = np.zeros((NUM_ENVS, nv))
    env_idx = np.arange(NUM_ENVS)
    _set_state(mj, env_idx, qpos, qvel)
    _set_state(mx, env_idx, qpos, qvel)

    mj_qpos = mj.get_state_views(("qpos",))["qpos"].detach().cpu().numpy()
    mx_qpos = mx.get_state_views(("qpos",))["qpos"].detach().cpu().numpy()
    np.testing.assert_allclose(
        mj_qpos[:, :3],
        mx_qpos[:, :3],
        atol=_CROSS_BACKEND_ATOL,
    )
    np.testing.assert_allclose(
        np.abs(mj_qpos[:, 3:7]),
        np.abs(mx_qpos[:, 3:7]),
        atol=_CROSS_BACKEND_ATOL,
    )


def test_cross_backend_model_properties_smoke():
    pytest.importorskip("motrixsim")

    from unisim.backend.motrix.backend import MotrixBackend
    from unisim.backend.mujoco.backend import MuJoCoBackend

    mj = MuJoCoBackend(
        SceneCfg(model_file=_G1["model_file"]), NUM_ENVS, SIM_DT, base_name=_G1["base_name"]
    )
    mx = MotrixBackend(
        SceneCfg(model_file=_G1["model_file"]), NUM_ENVS, SIM_DT, base_name=_G1["base_name"]
    )

    assert mj.num_actuators == mx.num_actuators
    assert mj.num_dof_vel == mx.num_dof_vel
    assert mj.get_actuator_ctrl_range().shape == mx.get_actuator_ctrl_range().shape

    body_names = ["pelvis", "torso_link"]
    expected = np.asarray(get_named_body_ids(_G1["model_file"], body_names), dtype=np.int32)
    np.testing.assert_array_equal(mj.get_motion_body_ids(body_names), expected)
    np.testing.assert_array_equal(mx.get_motion_body_ids(body_names), expected)


@pytest.mark.parametrize("backend_type", ["mujoco", "motrix"])
def test_backend_batch_sensor_data_matches_individual_sensors(backend_type):
    if backend_type == "motrix":
        pytest.importorskip("motrixsim")

    from unilab.base.backend_factory import create_backend

    bkd = create_backend(
        backend_type,
        SceneCfg(model_file=_xml("go2", "scene_flat.xml")),
        NUM_ENVS,
        SIM_DT,
        base_name="base",
    )
    bkd.materialize()

    names = ("FR_pos", "FL_pos", "gyro", "upvector")
    expected = np.concatenate(
        [_sensor(bkd, name).reshape(NUM_ENVS, -1) for name in names],
        axis=1,
    )

    view = bkd.bind_sensor_data(names)
    assert view.names == names
    assert view.dimensions == tuple(
        int(_sensor(bkd, name).reshape(NUM_ENVS, -1).shape[1]) for name in names
    )
    np.testing.assert_allclose(view.read(), expected)


def test_mujoco_model_properties_smoke():
    from unisim.backend.mujoco.backend import MuJoCoBackend

    bkd = MuJoCoBackend(
        SceneCfg(model_file=_G1["model_file"]), NUM_ENVS, SIM_DT, base_name=_G1["base_name"]
    )
    assert bkd.num_actuators == bkd.model.nu
    assert bkd.num_actuators > 0
    assert bkd.num_dof_vel > 0
    assert bkd.num_dof_vel <= bkd.model.nv
    ctrl_range = bkd.get_actuator_ctrl_range()
    _shape(ctrl_range, bkd.num_actuators, 2)
    _, expected_nv = _mujoco_expected_dof_dims(bkd.model)
    assert expected_nv >= bkd.num_dof_vel


def test_mujoco_metadata_getters_return_stable_copies():
    mujoco = _mujoco_module()

    from unisim.backend.mujoco.backend import MuJoCoBackend

    from unilab.assets.hub import ensure_robot_assets_for_paths

    ensure_robot_assets_for_paths([_G1["model_file"]])
    bkd = MuJoCoBackend(
        SceneCfg(model_file=_G1["model_file"]), NUM_ENVS, SIM_DT, base_name=_G1["base_name"]
    )
    model = bkd.model
    floor_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    base_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _G1["base_name"]))

    assert bkd.get_geom_id("floor") == floor_geom_id
    assert bkd.get_body_id(_G1["base_name"]) == base_body_id
    with pytest.raises(ValueError, match="Geom 'missing'"):
        bkd.get_geom_id("missing")
    with pytest.raises(ValueError, match="Body 'missing'"):
        bkd.get_body_id("missing")

    default_qpos = bkd.get_default_qpos()
    _shape(default_qpos, model.nq)
    np.testing.assert_allclose(default_qpos, model.qpos0)
    default_qpos[0] += 1.0
    assert not np.isclose(default_qpos[0], model.qpos0[0])

    geom_size = bkd.get_geom_size("floor")
    _shape(geom_size, 3)
    np.testing.assert_allclose(geom_size, model.geom_size[floor_geom_id])
    geom_size[0] += 1.0
    assert not np.isclose(geom_size[0], model.geom_size[floor_geom_id, 0])

    geom_body_ids = bkd.get_geom_body_ids()
    _shape(geom_body_ids, model.ngeom)
    np.testing.assert_array_equal(geom_body_ids, model.geom_bodyid)
    geom_body_ids[floor_geom_id] = -1
    assert int(model.geom_bodyid[floor_geom_id]) != -1

    geom_contype, geom_conaffinity = bkd.get_geom_contact_masks()
    _shape(geom_contype, model.ngeom)
    _shape(geom_conaffinity, model.ngeom)
    np.testing.assert_array_equal(geom_contype, model.geom_contype)
    np.testing.assert_array_equal(geom_conaffinity, model.geom_conaffinity)

    geom_names = bkd.get_geom_names()
    assert len(geom_names) == model.ngeom
    assert geom_names[floor_geom_id] == "floor"
    assert base_body_id in set(int(body_id) for body_id in bkd.get_body_subtree_ids(base_body_id))

    geom_friction = bkd.get_geom_friction()
    _shape(geom_friction, model.ngeom, 3)
    np.testing.assert_allclose(geom_friction, model.geom_friction)
    geom_friction[floor_geom_id, 0] += 1.0
    assert not np.isclose(geom_friction[floor_geom_id, 0], model.geom_friction[floor_geom_id, 0])

    gravity = bkd.get_gravity()
    _shape(gravity, 3)
    np.testing.assert_allclose(gravity, model.opt.gravity)
    gravity[2] += 1.0
    assert not np.isclose(gravity[2], model.opt.gravity[2])

    body_mass = bkd.get_body_mass()
    _shape(body_mass, model.nbody)
    np.testing.assert_allclose(body_mass, model.body_mass)
    body_mass[base_body_id] += 1.0
    assert not np.isclose(body_mass[base_body_id], model.body_mass[base_body_id])

    body_ipos = bkd.get_body_ipos()
    _shape(body_ipos, model.nbody, 3)
    np.testing.assert_allclose(body_ipos, model.body_ipos)
    body_ipos[base_body_id, 0] += 1.0
    assert not np.isclose(body_ipos[base_body_id, 0], model.body_ipos[base_body_id, 0])

    dof_armature = bkd.get_dof_armature()
    _shape(dof_armature, model.nv)
    np.testing.assert_allclose(dof_armature, model.dof_armature)
    dof_armature[-1] += 1.0
    assert not np.isclose(dof_armature[-1], model.dof_armature[-1])


def test_mujoco_body_sensor_views_match_tracked_fields():
    from unisim.backend.mujoco.backend import MuJoCoBackend

    bkd = MuJoCoBackend(
        SceneCfg(model_file=_G1["model_file"]),
        NUM_ENVS,
        SIM_DT,
        base_name=_G1["base_name"],
        add_body_sensors=True,
    )
    bkd.materialize()
    _step(bkd, np.zeros((NUM_ENVS, bkd.model.nu)), nsteps=1)
    body_names = ("pelvis", "torso_link")
    fields = (
        ("track_pos_w_", 3),
        ("track_quat_w_", 4),
        ("track_linvel_w_", 3),
        ("track_angvel_w_", 3),
    )

    for prefix, width in fields:
        values = np.stack(
            [_sensor(bkd, prefix + body_name) for body_name in body_names],
            axis=1,
        )
        assert values.shape == (NUM_ENVS, len(body_names), width)
        assert np.isfinite(values).all()
    _unit_quat(np.stack([_sensor(bkd, "track_quat_w_" + name) for name in body_names], axis=1))


def test_motrix_model_properties_smoke():
    pytest.importorskip("motrixsim")

    from unisim.backend.motrix.backend import MotrixBackend

    bkd = MotrixBackend(
        SceneCfg(model_file=_G1["model_file"]), NUM_ENVS, SIM_DT, base_name=_G1["base_name"]
    )
    assert bkd.num_actuators > 0
    assert bkd.num_dof_vel > 0
    ctrl_range = bkd.get_actuator_ctrl_range()
    _shape(ctrl_range, bkd.num_actuators, 2)
    assert bkd.get_default_qpos().ndim == 1
    joint_range = bkd.get_joint_range()
    assert joint_range is not None
    assert joint_range.shape == (bkd.num_dof_vel, 2)


def test_motrix_copy_body_state_matches_split_queries():
    pytest.importorskip("motrixsim")

    from unisim.backend.motrix.backend import MotrixBackend

    bkd = MotrixBackend(
        SceneCfg(model_file=_G1["model_file"]),
        NUM_ENVS,
        SIM_DT,
        base_name=_G1["base_name"],
        add_body_sensors=True,
    )
    body_names = ["pelvis", "torso_link"]
    body_ids = np.asarray([bkd.model.get_link_index(name) for name in body_names], dtype=np.int32)

    expected_pos = np.stack([_sensor(bkd, f"track_pos_w_{name}") for name in body_names], axis=1)
    expected_quat = np.stack([_sensor(bkd, f"track_quat_w_{name}") for name in body_names], axis=1)
    expected_lin_vel = np.stack(
        [_sensor(bkd, f"track_linvel_w_{name}") for name in body_names], axis=1
    )
    expected_ang_vel = np.stack(
        [_sensor(bkd, f"track_angvel_w_{name}") for name in body_names], axis=1
    )
    out_pos = np.empty_like(expected_pos)
    out_quat = np.empty_like(expected_quat)
    out_lin_vel = np.empty_like(expected_lin_vel)
    out_ang_vel = np.empty_like(expected_ang_vel)

    result = bkd.copy_body_state_w_rows(
        np.arange(NUM_ENVS, dtype=np.int32),
        body_ids,
        out_pos,
        out_quat,
        out_lin_vel,
        out_ang_vel,
    )

    assert result == (out_pos, out_quat, out_lin_vel, out_ang_vel)
    np.testing.assert_allclose(out_pos, expected_pos)
    np.testing.assert_allclose(out_quat, expected_quat)
    np.testing.assert_allclose(out_lin_vel, expected_lin_vel)
    np.testing.assert_allclose(out_ang_vel, expected_ang_vel)

    row_ids = np.array([1, 0], dtype=np.int32)
    row_pos = np.empty((row_ids.size, len(body_names), 3), dtype=np.float32)
    row_quat = np.empty((row_ids.size, len(body_names), 4), dtype=np.float32)
    row_lin_vel = np.empty_like(row_pos)
    row_ang_vel = np.empty_like(row_pos)
    bkd.copy_body_state_w_rows(
        row_ids,
        body_ids,
        row_pos,
        row_quat,
        row_lin_vel,
        row_ang_vel,
    )
    np.testing.assert_allclose(row_pos, expected_pos[row_ids])
    np.testing.assert_allclose(row_quat, expected_quat[row_ids])
    np.testing.assert_allclose(row_lin_vel, expected_lin_vel[row_ids])
    np.testing.assert_allclose(row_ang_vel, expected_ang_vel[row_ids])


def test_motrix_default_qpos_uses_mujoco_quaternion_convention():
    pytest.importorskip("motrixsim")

    from unisim.backend.motrix.backend import MotrixBackend

    from unilab.assets.hub import ensure_robot_assets_for_paths

    ensure_robot_assets_for_paths([_G1["model_file"]])
    bkd = MotrixBackend(
        SceneCfg(model_file=_G1["model_file"]), NUM_ENVS, SIM_DT, base_name=_G1["base_name"]
    )
    qpos = bkd.get_default_qpos()
    assert qpos.ndim == 1

    assert len(bkd._floating_base_quat_indices) > 0
    for quat_indices in bkd._floating_base_quat_indices:
        np.testing.assert_allclose(
            np.abs(qpos[quat_indices]),
            [1.0, 0.0, 0.0, 0.0],
            atol=1.0e-6,
        )

    env_ids = np.arange(NUM_ENVS, dtype=np.int32)
    _set_state(
        bkd,
        env_ids,
        np.broadcast_to(qpos, (NUM_ENVS, qpos.shape[0])).copy(),
        np.zeros((NUM_ENVS, bkd.get_init_qvel().size), dtype=np.float64),
    )
    np.testing.assert_allclose(
        np.abs(_sensor(bkd, "track_quat_w_pelvis")),
        np.broadcast_to([1.0, 0.0, 0.0, 0.0], (NUM_ENVS, 4)),
        atol=1.0e-6,
    )
