"""Exercise grasp scoring and the optional EnJade Manager lifecycle."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.tasks.manipulation.deformable_grasp import GraspReward, grasp_score

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("edge", "mesh", "vertex", "expected"),
    [
        (False, "cloth", 2, ("deformable:cloth", "first", "second")),
        (True, "cloth", 2, ("deformable:cloth", "first", "second", "vertex:cloth:2")),
        (True, "ball", 7, ("deformable:ball", "first", "second", "vertex:ball:7")),
    ],
)
def test_grasp_reward_resolves_backend_neutral_deformable_sensors(edge, mesh, vertex, expected):
    """The reward reads the derived deformable namespace, never a private EnJade kind."""
    assert GraspReward._resolve_names(edge, mesh, vertex) == expected


@pytest.mark.parametrize("mesh", ["", "a:b", 3])
def test_grasp_reward_rejects_malformed_mesh_names(mesh):
    with pytest.raises(ValueError, match="mesh_name"):
        GraspReward._resolve_names(False, mesh, 2)


def test_task_configs_reference_derived_deformable_sensors():
    """Both grasp tasks read `deformable:<mesh>`; Franka follows the MJCF site pattern."""
    import yaml

    conf = ROOT / "src/unilab/conf/ppo/task"
    for slug, mesh in (("franka_grasp_cloth", "cloth"), ("wuji_grasp_ball", "ball")):
        base = yaml.safe_load((conf / slug / "base.yaml").read_text())
        terms = base["env"]["observations"]["policy"]["terms"]
        assert terms["object"]["params"]["sensor_name"] == f"deformable:{mesh}"
        assert base["reward"]["grasp"]["params"]["mesh_name"] == mesh
        sensors = yaml.safe_load((conf / slug / "enjade.yaml").read_text())["env"].get(
            "enjade_sensors", {}
        )
        assert "object" not in sensors and "edge" not in sensors, (
            "object/edge must come from the derived namespace"
        )
    # Franka runs the standard MJCF pattern: site sensors for the fingertips,
    # a programmatically generated cloth, and no EnJade-private sensors at all.
    base = yaml.safe_load((conf / "franka_grasp_cloth/base.yaml").read_text())
    assets = base["env"]["scene"]["entity_assets"]
    assert assets[0]["source"]["model_file"].endswith("franka_fem.xml")
    assert "deformable_meshes" in base["env"]["scene"]
    mesh = base["env"]["scene"]["deformable_meshes"][0]
    assert mesh["_target_"] == "unilab.base.deformables.cloth_grid"
    params = base["reward"]["grasp"]["params"]
    assert (params["first_sensor"], params["second_sensor"]) == ("robot/left_tip", "robot/right_tip")
    assert yaml.safe_load((conf / "franka_grasp_cloth/enjade.yaml").read_text())["env"].get(
        "enjade_sensors"
    ) is None


def test_cloth_grid_matches_the_enjade_prepared_cloth():
    """The programmatic cloth reproduces the 19x19 grid EnJade's .npz carried."""
    pytest.importorskip("unisim")
    from unilab.base.deformables import cloth_grid

    mesh = cloth_grid("cloth", size=0.1665, vertices_per_side=19, position=(0.28325, -0.09675, 0.0005))
    assert mesh.vertices.shape == (361, 3) and mesh.elements.shape == (648, 3)
    assert mesh.thickness == 0.001 and mesh.youngs_modulus == 1.0e4


def test_grasp_reward_fingertip_sensors_are_configurable():
    assert GraspReward._resolve_names(False, "cloth", 2, "left_tip", "right_tip") == (
        "deformable:cloth",
        "left_tip",
        "right_tip",
    )
    with pytest.raises(ValueError, match="first_sensor"):
        GraspReward._resolve_names(False, "cloth", 2, "", "right_tip")


@pytest.mark.slow
def test_wuji_cached_collision_surfaces() -> None:
    path = ROOT / "cache/enjade/wuji.npz"
    if not path.is_file():
        pytest.skip("Prepare the native Wuji grasp model")
    with np.load(path) as model:
        cells = model["tet_indices"]
        surface = model["surface_tri_indices"]
        owners = model["vertex_body"][surface]
        metadata = json.loads(str(model["metadata"]))
        assert metadata["contact"]["self_contact"]
        assert isinstance(metadata["contact"].get("soft_self_contact"), bool), (
            "Rebuild Wuji with the current EnJade SDK to configure surface self-contact"
        )
        flags = model["particle_flags"]
        ball = np.unique(cells)
        assert len(ball) == 158
        points = model["rest"][ball].astype(np.float64)
        support = points[points[:, 2] <= points[:, 2].min() + 1e-7]
        assert len(support) == 3, "Rebuild Wuji with a level support triangle"
        center = np.average(points, axis=0, weights=model["particle_mass"][ball])
        np.testing.assert_allclose(support[:, :2].mean(axis=0), center[:2], atol=1e-6)
        np.testing.assert_array_equal(flags[ball], 1)
        np.testing.assert_array_equal(flags[model["vertex_body"] >= 0] & 2, 0)
        palm = metadata["bodies"][metadata["body_aliases"]["right_palm_link"]]
        assert [shape["kind"] for shape in palm["primitives"]] == ["box"]
        surface = surface[(owners < 0).all(axis=1)]
    faces = np.concatenate([cells[:, face] for face in combinations(range(4), 3)])
    unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    assert counts.max() <= 2
    boundary = unique[counts == 1]
    assert len(surface) == len(boundary) > 0
    np.testing.assert_array_equal(
        np.unique(np.sort(surface, axis=1), axis=0),
        boundary,
        err_msg="Rebuild the cached Wuji model with the current EnJade SDK",
    )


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
    ("slug", "asset", "actions", "width"),
    [("franka_grasp_cloth", "franka", 9, 48), ("wuji_grasp_ball", "wuji", 21, 81)],
)
def test_grasp_owner_rollout_and_selected_reset(slug, asset, actions, width) -> None:
    pytest.importorskip("enjade")
    if not torch.cuda.is_available() or not (ROOT / f"cache/enjade/{asset}.npz").is_file():
        pytest.skip("Prepare the native grasp models and select a CUDA GPU")
    registry.ensure_registries()
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        cfg = compose("config", overrides=[f"task={slug}/enjade"])
    env = registry.make(
        cfg.training.task_name,
        sim_backend="enjade",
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
            name = f"deformable:{cfg.env.reward.grasp.params.mesh_name}"
            return env.scene.read_plan.sensor_tensor_views("robot", (name,)).values[name]

        initial = read_object().clone()
        if asset == "wuji":
            # A resting ball must not launch itself out of the grasp region.
            idle = torch.zeros((2, actions), device=env.device)
            centers = []
            for _ in range(32):
                env.step(idle)
                centers.append(read_object()[:, :3].clone())
            displacement = torch.stack(centers) - initial[:, :3]
            radius = cfg.env.metrics.success.params.radius
            assert torch.linalg.vector_norm(displacement, dim=-1).max() < radius
            env.reset()
            env.set_episode_length_buf(torch.zeros(2, dtype=torch.long, device=env.device))
            torch.testing.assert_close(read_object(), initial)
        for _ in range(4):
            state = env.step(torch.full((2, actions), 0.1, device=env.device))
            assert torch.isfinite(state.obs["obs"]).all()
            assert torch.isfinite(state.reward).all()
        before = read_object().clone()
        assert not torch.equal(before[0], initial[0])
        env.reset(env_ids=torch.tensor([0], device=env.device))
        torch.testing.assert_close(read_object()[0], initial[0])
        torch.testing.assert_close(read_object()[1], before[1])
        # A restart must clear the command integrator of just the selected row.
        control = env.action_manager.get_term("joints")
        zero = torch.zeros((2, actions), device=env.device)
        control.process_actions(zero)
        assert not torch.equal(control.processed_action[0], control.processed_action[1])
        control.reset()
        control.process_actions(zero)
        home = control.processed_action.clone()
        torch.testing.assert_close(home[0], home[1])
        if asset == "wuji":
            lift = control.target_names.index("lift")
            for _ in range(40):
                control.process_actions(torch.full_like(zero, 5.0))
            travel = control.processed_action[:, lift] - home[:, lift]
            assert bool(((travel > 0.04) & (travel <= 0.12)).all())
    finally:
        env.close()
