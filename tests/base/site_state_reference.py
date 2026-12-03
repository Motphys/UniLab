"""Shared model, env, and raw-MuJoCo reference for ``EntityData.site_*_w`` tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from unilab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

MODEL_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "site_frames.xml"
NUM_ENVS = 4
# A deliberately permuted order that mixes robot-owned and static sites.
SITES = ("tip", "marker", "palm", "elbow", "origin_marker")
STATIC_SITES = ("marker", "origin_marker")
FIELDS = ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w")
FIELD_WIDTHS = {"pos_w": 3, "quat_w": 4, "lin_vel_w": 3, "ang_vel_w": 3}
PARITY_ATOL = 1e-5


def random_state(model: mujoco.MjModel, num_envs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-environment generalized state with non-trivial link velocities."""
    rng = np.random.default_rng(seed)
    qpos = np.zeros((num_envs, model.nq), dtype=np.float64)
    qvel = rng.uniform(-2.0, 2.0, (num_envs, model.nv))
    qpos[:, 0:3] = rng.uniform(-1.0, 1.0, (num_envs, 3))
    for row in range(num_envs):
        quat = rng.normal(size=4)
        qpos[row, 3:7] = quat / np.linalg.norm(quat)
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
            qpos[:, model.jnt_qposadr[joint]] = rng.uniform(-1.5, 1.5, num_envs)
    return qpos, qvel


def reference_site_state(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    sites: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Evaluate site pose and site-origin velocity with raw CPU MuJoCo."""
    num_envs = qpos.shape[0]
    reference = {field: np.zeros((num_envs, len(sites), FIELD_WIDTHS[field])) for field in FIELDS}
    data = mujoco.MjData(model)
    for row in range(num_envs):
        data.qpos[:] = qpos[row]
        data.qvel[:] = qvel[row]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        for column, name in enumerate(sites):
            site_id = model.site(name).id
            reference["pos_w"][row, column] = data.site_xpos[site_id]
            mujoco.mju_mat2Quat(reference["quat_w"][row, column], data.site_xmat[site_id])
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site_id, velocity, 0)
            reference["ang_vel_w"][row, column] = velocity[:3]
            reference["lin_vel_w"][row, column] = velocity[3:]
    return reference


def site_state(data: Any) -> dict[str, torch.Tensor]:
    """Read the four public ``EntityData.site_*_w`` tensors in field order."""
    return {field: getattr(data, f"site_{field}") for field in FIELDS}


def assert_site_state_matches(
    actual: dict[str, torch.Tensor],
    expected: dict[str, np.ndarray],
    *,
    atol: float,
    sites: tuple[str, ...],
    device: str | torch.device = "cpu",
) -> None:
    """Assert shape, dtype, device, and values; ``q`` and ``-q`` are one rotation."""
    num_envs = expected["pos_w"].shape[0]
    expected_device = torch.device(device)
    for field in FIELDS:
        tensor = actual[field]
        assert tensor.shape == (num_envs, len(sites), FIELD_WIDTHS[field])
        assert tensor.dtype == torch.float32
        assert tensor.device.type == expected_device.type
        if expected_device.index is not None:
            assert tensor.device.index == expected_device.index
        values = tensor.detach().cpu().numpy()
        target = expected[field]
        if field == "quat_w":
            target = target * np.where(
                np.sum(values * target, axis=-1, keepdims=True) < 0.0, -1.0, 1.0
            )
        np.testing.assert_allclose(values, target, atol=atol, rtol=0.0)


def tip_position(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Plain function observation term: the world-frame ``tip`` site position."""
    return env.scene["robot"].data.site_pos_w[:, 0, :]


def site_env_cfg(**overrides: Any) -> ManagerBasedRlEnvCfg:
    """Minimal Manager env on the shared model with the ``tip`` site as observation."""
    scene = SceneCfg(
        model_file=str(MODEL_FILE),
        entities={
            "robot": EntityCfg(
                root_body_name="base",
                body_names=("base",),
                joint_names=("j1", "j2"),
                actuator_names=("drive",),
                site_names=SITES,
            )
        },
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        max_episode_seconds=0.04,
        # Eager selected-row path unless a test opts into the graph switch.
        autoreset_cuda_graph=False,
        observations={
            "actor": ObservationGroupCfg(terms={"tip": ObservationTermCfg(func=tip_position)})
        },
        actions={"effort": mdp.JointEffortActionCfg(entity_name="robot", actuator_names=(".*",))},
        events={"default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="actor",
    )
    for name, value in overrides.items():
        setattr(cfg, name, value)
    return cfg


def assert_env_site_state(env: ManagerBasedRlEnv, model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Compare the env's published site state with raw MuJoCo at its current state."""
    state_views = env.backend.get_state_views(("qpos", "qvel"), device=env.device)
    qpos = state_views["qpos"].detach().cpu().numpy().astype(np.float64)
    qvel = state_views["qvel"].detach().cpu().numpy().astype(np.float64)
    reference = reference_site_state(model, qpos, qvel, SITES)
    assert_site_state_matches(
        site_state(env.scene["robot"].data),
        reference,
        atol=PARITY_ATOL,
        sites=SITES,
        device=env.device,
    )
    return reference
