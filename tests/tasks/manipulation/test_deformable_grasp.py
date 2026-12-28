"""Exercise grasp scoring and the optional EnJade Manager lifecycle."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.tasks.manipulation.deformable_grasp import GraspReward, grasp_score, grasp_success

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("names", [[], ["object", "tip"], "abc", ["a", "b", "c", "d", "e"]])
def test_grasp_reward_rejects_invalid_read_declarations(names):
    cfg = SimpleNamespace(params={"entity_name": "arm", "sensor_names": names})
    with pytest.raises(ValueError, match="two fingertips"):
        GraspReward(cfg, SimpleNamespace())


@pytest.mark.parametrize(
    ("slug", "mesh", "tips"),
    [
        ("franka_grasp_cloth", "cloth", ["robot/left_tip", "robot/right_tip"]),
        ("wuji_grasp_ball", "ball", ["robot/right_finger1_tip", "robot/right_finger3_tip"]),
    ],
)
def test_task_configs_reference_derived_deformable_sensors(slug, mesh, tips):
    """Check the resolved observation and reward bindings in each composed task."""
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        for backend in ("enjade", "libuipc"):
            cfg = compose("config", overrides=[f"task={slug}/{backend}"])
            scene = cfg.env.scene
            terms = cfg.env.observations.policy.terms
            params = cfg.reward.grasp.params
            assert cfg.env.metrics.success.params.reward_name == "grasp"
            assert params.entity_name == scene.primary_entity
            assert scene.deformable_meshes[0].name == mesh
            expected = [f"deformable:{mesh}", *tips]
            if mesh == "cloth":
                expected.append("vertex:cloth:2")
                assert scene.entity_assets[0].source.model_file.endswith("franka_fem.xml")
                assert scene.deformable_meshes[0]._target_ == "unilab.assets.deformables.cloth_grid"
            assert list(params.sensor_names) == expected
            actual = [terms[k].params.sensor_name for k in ("object", "first", "second")]
            assert actual == expected[:3]
            for asset in scene.entity_assets:
                assert (ROOT / asset.source.model_file).is_file()
            assert cfg.env.get(f"{backend}_ignore_armature", False) is (mesh == "ball")
            assert "enjade_sensors" not in cfg.env


def test_cloth_grid_matches_the_enjade_prepared_cloth():
    """The programmatic cloth reproduces the 19x19 grid EnJade's .npz carried."""
    from unisim import scene as scene_api

    from unilab.assets.deformables import cloth_grid

    if not hasattr(scene_api, "DeformableMesh"):
        with pytest.raises(RuntimeError, match="FEM meshes require a UniSim build"):
            cloth_grid("cloth", size=0.1665, vertices_per_side=19)
        return
    mesh = cloth_grid(
        "cloth", size=0.1665, vertices_per_side=19, position=(0.28325, -0.09675, 0.0005)
    )
    assert mesh.vertices.shape == (361, 3) and mesh.elements.shape == (648, 3)
    assert mesh.thickness == 0.001 and mesh.youngs_modulus == 1.0e4


def test_wuji_portable_ball_has_level_support() -> None:
    from unisim import scene as scene_api

    from unilab.assets.deformables import delaunay_ball

    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", overrides=["task=wuji_grasp_ball/libuipc"])
    params = dict(cfg.env.scene.deformable_meshes[0])
    params.pop("_target_")
    if not hasattr(scene_api, "DeformableMesh"):
        with pytest.raises(RuntimeError, match="FEM meshes require a UniSim build"):
            delaunay_ball(**params)
        return
    ball = delaunay_ball(**params)
    assert ball.vertices.shape == (158, 3)
    vertices = ball.vertices.astype(np.float64)
    support = vertices[vertices[:, 2] <= vertices[:, 2].min() + 1e-7]
    assert len(support) == 3
    cells = vertices[ball.elements]
    volumes = np.linalg.det(cells[:, 1:] - cells[:, :1]) / 6.0
    assert (volumes > 0).all()
    faces = np.concatenate([ball.elements[:, face] for face in combinations(range(4), 3)])
    unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    boundary = unique[counts == 1]
    assert counts.max() == 2
    assert len(boundary) == 244
    assert len(np.unique(boundary)) == 124
    center = np.average(cells.mean(axis=1), axis=0, weights=volumes)
    np.testing.assert_allclose(support[:, :2].mean(axis=0), center[:2], atol=1e-6)


def test_grasp_reward_follows_task_sensor_overrides():
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "task=franka_grasp_cloth/enjade",
                "env.observations.policy.terms.first.params.sensor_name=arm/other_tip",
                "env.scene.deformable_meshes.0.name=part",
            ],
        )
    assert list(cfg.reward.grasp.params.sensor_names) == [
        "deformable:part",
        "arm/other_tip",
        "robot/right_tip",
        "vertex:part:2",
    ]


def test_grasp_score_is_shared_with_the_metric_and_invalidated_on_reset() -> None:
    calls = []
    state = torch.zeros(2, 12)
    state[:, 8] = 0.05
    tip = torch.tensor([[0.02, 0.0, 0.0]]).expand(2, -1)

    class Scene(dict):
        def sensor_tensor_views(self, entity, names):
            calls.append((entity, names))
            return SimpleNamespace(values={"deformable:part": state, "first": tip, "second": -tip})

    scene = Scene(arm=object())
    scene.read_plan = scene
    params = dict(
        entity_name="arm",
        radius=0.02,
        height=0.04,
        sensor_names=["deformable:part", "first", "second"],
    )
    cfg = SimpleNamespace(params=params)
    env = SimpleNamespace(
        scene=scene,
        common_step_counter=1,
        reward_manager=SimpleNamespace(get_term_cfg=lambda _: cfg),
    )
    cfg.func = GraspReward(cfg, env)
    cfg.func(env, **params)
    assert grasp_success(env, "hold").tolist() == [1.0, 1.0]
    assert calls == [("arm", ("deformable:part", "first", "second"))]
    state[:, 8] = 0.0
    env.common_step_counter += 1
    assert grasp_success(env, "hold").tolist() == [0.0, 0.0]
    cfg.func.reset()
    assert grasp_success(env, "hold").tolist() == [0.0, 0.0]
    assert len(calls) == 3


def test_success_requires_opposition_clearance_and_low_speed() -> None:
    state = torch.zeros(5, 12)
    state[:, 2] = 0.09
    state[:, 8] = 0.05
    state[1, 8] = 0.0  # One edge is up, the opposite edge is on the ground.
    state[2, 5] = 1.0  # An airborne object is not held.
    target = state[:, :3]
    first = target + torch.tensor([0.032, 0, 0])
    second = target - torch.tensor([0.032, 0, 0])
    second[3] = first[3]
    second[4, 0] -= 0.3
    reward, success = grasp_score(state, target, first, second, 0.032, 0.04)
    assert success.tolist() == [True, False, False, False, False]
    assert bool((reward[0] > reward[1:]).all())


@pytest.mark.slow
@pytest.mark.parametrize(
    ("slug", "asset", "actions", "width", "backend"),
    [
        (*task, owner.stem)
        for task in [
            ("franka_grasp_cloth", "franka", 9, 48),
            ("wuji_grasp_ball", "wuji", 21, 81),
        ]
        for owner in sorted((ROOT / "src/unilab/conf/ppo/task" / task[0]).glob("*.yaml"))
        if owner.stem != "base"
    ],
)
def test_grasp_owner_rollout_and_selected_reset(slug, asset, actions, width, backend) -> None:
    if backend == "isaacsim":
        from unisim.backend.isaacsim.dependencies import isaacsim_runtime_available

        if not isaacsim_runtime_available():
            pytest.skip("Isaac Sim external worker is unavailable")
    else:
        sdk = {"libuipc": "uipc"}.get(backend, backend)
        pytest.importorskip(sdk)
    if not torch.cuda.is_available():
        pytest.skip("The coupled MJCF rollout requires a CUDA GPU")
    registry.ensure_registries()
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", overrides=[f"task={slug}/{backend}"])
    env = registry.make(
        cfg.training.task_name,
        sim_backend=backend,
        env_cfg_override=EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override(),
        num_envs=2,
    )
    try:
        obs, _ = env.reset(seed=123)
        # Keep both rows away from the randomized first timeout while probing reset.
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.long, device=env.device))
        assert obs["obs"].shape == (2, width)
        assert env.action_manager.total_action_dim == actions

        def read_object():
            mesh = cfg.env.scene.deformable_meshes[0].name
            name = f"deformable:{mesh}"
            entity = cfg.reward.grasp.params.entity_name
            summary = env.scene.read_plan.sensor_tensor_views(entity, (name,)).values[name]
            nodes = env.backend.get_deformable_views(mesh)
            positions = nodes["positions"]
            expected = torch.cat(
                [
                    positions.mean(1),
                    nodes["velocities"].mean(1),
                    positions.amin(1),
                    positions.amax(1),
                ],
                dim=1,
            )
            torch.testing.assert_close(summary, expected)
            return summary

        initial = read_object().clone()
        idle = torch.zeros((2, actions), device=env.device)
        # The first observation block is joint_pos_rel. Both scenes have
        # one position actuator per joint in the same order as the MJCF.
        torch.testing.assert_close(obs["obs"][:, :actions], idle, atol=1e-5, rtol=0)
        reset_pose = env.backend.get_state_views()["qpos"][:, :actions].to(env.device).clone()
        control = env.action_manager.get_term("joints")
        control.process_actions(idle)
        torch.testing.assert_close(control.processed_action, reset_pose, atol=1e-5, rtol=0)

        def check_step(action):
            state = env.step(action)
            errors = state.info.get("simulation_error")
            if errors is not None:
                assert not errors.any(), (errors, state.info["failed_frame"])
            assert not (state.terminated | state.truncated).any()
            assert torch.isfinite(state.obs["obs"]).all()
            assert torch.isfinite(state.reward).all()

        centers = []
        for _ in range(32):
            check_step(idle)
            centers.append(read_object()[:, :3].clone())
        trajectory = torch.stack(centers)
        # A finite observation can still hide dropped floor contacts.
        assert trajectory[..., 2].min() > -0.001
        if asset == "wuji":
            displacement = trajectory - initial[:, :3]
            radius = cfg.reward.grasp.params.radius
            assert torch.linalg.vector_norm(displacement, dim=-1).max() < radius
        env.reset()
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.long, device=env.device))
        torch.testing.assert_close(read_object(), initial)
        for _ in range(4):
            check_step(torch.full((2, actions), 0.1, device=env.device))
        before = read_object().clone()
        assert not torch.equal(before[0], initial[0])
        env.reset(env_ids=torch.tensor([0], device=env.device))
        torch.testing.assert_close(read_object()[0], initial[0])
        torch.testing.assert_close(read_object()[1], before[1])
        # A restart must clear the command integrator of just the selected row.
        zero = torch.zeros((2, actions), device=env.device)
        control.process_actions(zero)
        assert not torch.equal(control.processed_action[0], control.processed_action[1])
        control.reset()
        control.process_actions(zero)
        home = control.processed_action.clone()
        torch.testing.assert_close(home[0], home[1])
        if asset == "wuji":
            lift = control.target_names.index("robot/lift")
            for _ in range(40):
                control.process_actions(torch.full_like(zero, 5.0))
            travel = control.processed_action[:, lift] - home[:, lift]
            assert bool(((travel > 0.04) & (travel <= 0.12)).all())
    finally:
        env.close()
