"""Real backend lifecycle checks for the UniLab UniTac observation bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from unilab.base.backend_factory import create_backend
from unilab.base.entity import EntityCfg
from unilab.base.process_device import configure_backend_process_device
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from unilab.envs.mdp.tactile_observation import TactileScan, TactileSensorCfg
from unilab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    SceneEntityCfg,
)


def _policy_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.episode_length_buf.to(torch.float32).unsqueeze(1)


@pytest.mark.parametrize(
    ("backend_name", "backend_device", "collector_device"),
    [
        ("mujoco", "cpu", "cpu"),
        ("mujoco", "cpu", "cuda:0"),
        ("mjwarp", "cuda:0", "cuda:0"),
        ("motrix", "cpu", "cpu"),
    ],
)
@pytest.mark.parametrize("force_only", (True, False), ids=("force-only", "combined"))
def test_tactile_scan_tracks_real_backend_contact_and_partial_reset(
    backend_name: str,
    backend_device: str,
    collector_device: str,
    force_only: bool,
    tmp_path: Path,
) -> None:
    pytest.importorskip("unitac")
    pytest.importorskip("mujoco")
    if backend_name == "mjwarp":
        pytest.importorskip("mujoco_warp")
        if not torch.cuda.is_available():
            pytest.skip("MJWarp requires an available CUDA device")
    elif collector_device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA collector requires an available CUDA device")
    elif backend_name == "motrix":
        pytest.importorskip("motrixsim")
    else:
        pytest.importorskip("mjbatch")

    contact_fields = (
        "data='found force pos' num='1'"
        if backend_name == "mjwarp"
        else "data='found force dist pos normal tangent' num='16'"
    )
    model_path = tmp_path / f"tactile-{backend_name}.xml"
    model_path.write_text(
        f"""<mujoco model='tactile-backend-integration'>
  <option timestep='.005' gravity='0 0 -9.81'/>
  <worldbody>
    <body name='ground'><geom name='ground_geom' type='plane' size='2 2 .1'/></body>
    <body name='box' pos='0 0 .25' quat='.9238795 0 .3826834 0'>
      <freejoint name='box_free'/>
      <site name='pad_site' pos='0 0 -.03'/>
      <body name='contact_pad'>
        <geom name='box_geom' type='box' size='.05 .04 .03' mass='1'/>
      </body>
      <body name='hinge_link' pos='.02 0 0'>
        <joint name='hinge_joint' type='hinge' axis='0 1 0'/>
        <inertial pos='0 0 0' mass='.001' diaginertia='.000001 .000001 .000001'/>
        <site name='hinge_site'/>
      </body>
    </body>
    <body name='untracked_body' pos='1 0 .25'>
      <geom name='untracked_geom' type='sphere' size='.02'/>
    </body>
  </worldbody>
  <sensor>
    <contact name='box_ground' body1='contact_pad' body2='ground'
      {contact_fields} reduce='none'/>
    <gyro name='pad_gyro' site='pad_site'/>
    <framepos name='pad_site_pos' objtype='site' objname='pad_site'/>
  </sensor>
</mujoco>""",
        encoding="utf-8",
    )
    scene = SceneCfg(
        model_file=str(model_path),
        entities={
            "robot": EntityCfg(
                root_body_name="box",
                joint_names=("hinge_joint",),
                body_names=(
                    ("box",) if backend_name == "motrix" else ("box", "contact_pad", "hinge_link")
                ),
                site_names=(
                    () if backend_name == "motrix" else ("pad_site", "hinge_site")
                ),
            ),
            "ground": EntityCfg(root_body_name="ground", body_names=("ground",)),
        },
        primary_entity="robot",
    )
    tracked_robot_body_names = (
        ("box",) if backend_name == "motrix" else ("box", "contact_pad", "hinge_link")
    )
    selected_site_names = (
        () if backend_name == "motrix" else ("pad_site", "hinge_site")
    )
    selected_outputs = (
        ("tactile_forces",)
        if force_only
        else ("tactile_forces", "tactile_points", "distance_along_normal")
    )
    model_config = {
        "contact_smooth": 1.0,
        "contact_latency": 0.0,
        "contact_sensor_noise": 0.0,
    }
    if not force_only:
        model_config.update(map_types=("4F",), resolution_step=9)
    tactile_cfg = TactileSensorCfg(
        sensor_type="sharpa",
        entity_name="robot",
        attachment_sites=("pad_site",),
        target_bodies=("ground",),
        contact_body_names=("contact_pad",),
        target_geom_names=None if force_only else ("ground_geom",),
        outputs=selected_outputs,
        model_config=model_config,
        sync_geometry=not force_only and backend_name != "motrix",
    )
    tactile_terms = {
        "forces": ObservationTermCfg(
            func=TactileScan,
            params={"tactile_sensor": tactile_cfg, "field": "tactile_forces"},
        )
    }
    if not force_only:
        tactile_terms.update(
            points=ObservationTermCfg(
                func=TactileScan,
                params={"tactile_sensor": tactile_cfg, "field": "tactile_points"},
            ),
            image=ObservationTermCfg(
                func=TactileScan,
                params={"tactile_sensor": tactile_cfg, "field": "distance_along_normal"},
            ),
        )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.005,
        ctrl_dt=0.005,
        max_episode_seconds=10.0,
        observations={
            "policy": ObservationGroupCfg(
                terms={
                    "state": ObservationTermCfg(func=_policy_state),
                    "pad_gyro": ObservationTermCfg(
                        func=mdp.builtin_sensor,
                        params={"sensor_name": "pad_gyro", "entity_name": "robot"},
                    ),
                    "pad_site_pos": ObservationTermCfg(
                        func=mdp.builtin_sensor,
                        params={"sensor_name": "pad_site_pos", "entity_name": "robot"},
                    ),
                    "joint_pos": ObservationTermCfg(
                        func=mdp.joint_pos_rel,
                        params={
                            "asset_cfg": SceneEntityCfg(
                                "robot", joint_names=("hinge_joint",)
                            )
                        },
                    ),
                    "joint_vel": ObservationTermCfg(
                        func=mdp.joint_vel_rel,
                        params={
                            "asset_cfg": SceneEntityCfg(
                                "robot", joint_names=("hinge_joint",)
                            )
                        },
                    ),
                }
            ),
            "tactile": ObservationGroupCfg(
                terms=tactile_terms,
                concatenate_terms=False,
            ),
        },
        actions={},
        events={
            "reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
        },
        rewards={},
        terminations={},
        policy_observation_group="policy",
        auto_reset=False,
        collector_tensor_device=collector_device,
    )

    configure_backend_process_device(backend_name, backend_device)
    backend = create_backend(
        backend_name,
        scene,
        3,
        cfg.sim_dt,
        base_name="box",
        add_body_sensors=True,
    )
    if backend_name == "motrix" and not force_only:
        with pytest.raises(NotImplementedError, match="dynamic ray geometry state"):
            backend.get_ray_geometry_state()
    env: ManagerBasedRlEnv | None = None
    try:
        env = ManagerBasedRlEnv(cfg, backend, 3)
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.body_pair_contact_names["robot"] == ("box_ground",)
        if not force_only:
            assert plan.body_names["robot"] == tracked_robot_body_names

        env.init_state()
        runtime: Any = next(iter(env._tactile_scan_runtimes.values()))
        sensor = runtime.sensor
        initial_pose_pos = sensor._pose_pos.clone() if not force_only else None
        initial_pose_quat = sensor._pose_quat.clone() if not force_only else None
        state_views = backend.get_state_views(("qpos", "qvel"))
        qpos_initial = state_views["qpos"].clone()
        qpos_far = qpos_initial[2:3].clone()
        qvel_far = state_views["qvel"][2:3].clone()
        qpos_far[:, 2] = 2.0
        backend.set_state_tensor(
            torch.tensor((2,), dtype=torch.int64, device=qpos_initial.device),
            qpos_far,
            qvel_far,
        )

        state = None
        for _ in range(100):
            state = env.step(torch.zeros((3, 0), dtype=torch.float32, device=env.device))
        assert state is not None

        # A fresh tactile update at the same physics phase must leave public
        # state, body/site/joint views, native sensors, and contact data intact.
        assert plan.ready
        robot = env.scene["robot"]
        public_state_before = {
            name: value.clone()
            for name, value in backend.get_state_views(("qpos", "qvel")).items()
        }
        body_names = tuple(
            name
            for name in ("box", "contact_pad", "hinge_link")
            if name in plan.body_names.get("robot", ())
        )
        body_before_values = {}
        if body_names:
            body_before = plan.body_pose_view(robot, body_names)
            body_before_values = {
                "pos_w": body_before.pos_w.clone(),
                "quat_w": body_before.quat_w.clone(),
            }
        site_before_values = {}
        if selected_site_names:
            site_before = plan.site_tensor_view(robot, selected_site_names)
            site_before_values = {
                name: getattr(site_before, name).clone()
                for name in ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w")
            }
        joint_before = plan.joint_tensor_view(robot)
        joint_before_values = {
            "joint_pos": joint_before.joint_pos.clone(),
            "joint_vel": joint_before.joint_vel.clone(),
        }
        native_before = {
            name: value.clone()
            for name, value in plan.sensor_tensor_views(
                robot, ("pad_gyro", "pad_site_pos")
            ).values.items()
        }
        contact_before = plan.body_pair_contact_view(robot, ("box_ground",))
        contact_before_values = {
            name: getattr(contact_before, name).clone()
            for name in ("active", "count", "position_w", "force_w")
        }
        env.observation_manager.compute(update_history=True)
        for name, value in public_state_before.items():
            torch.testing.assert_close(
                backend.get_state_views((name,))[name], value, rtol=0, atol=0
            )
        body_after = plan.body_pose_view(robot, body_names) if body_names else None
        site_after = (
            plan.site_tensor_view(robot, selected_site_names) if selected_site_names else None
        )
        joint_after = plan.joint_tensor_view(robot)
        native_after = plan.sensor_tensor_views(robot, tuple(native_before)).values
        contact_after = plan.body_pair_contact_view(robot, ("box_ground",))
        for name, value in body_before_values.items():
            assert body_after is not None
            torch.testing.assert_close(getattr(body_after, name), value, rtol=0, atol=0)
        for name, value in site_before_values.items():
            assert site_after is not None
            torch.testing.assert_close(getattr(site_after, name), value, rtol=0, atol=0)
        for name, value in joint_before_values.items():
            torch.testing.assert_close(getattr(joint_after, name), value, rtol=0, atol=0)
        for name, value in native_before.items():
            torch.testing.assert_close(native_after[name], value, rtol=0, atol=0)
        for name, value in contact_before_values.items():
            torch.testing.assert_close(getattr(contact_after, name), value, rtol=0, atol=0)

        outputs = env.observation_manager.compute(update_history=False)["tactile"]
        forces = outputs["forces"]
        assert forces.shape == (3, 1, 3)
        assert forces.device == env.device
        assert torch.linalg.vector_norm(forces[:2], dim=-1).min() > 1.0
        torch.testing.assert_close(forces[2], torch.zeros_like(forces[2]))
        if force_only:
            assert set(outputs) == {"forces"}
        else:
            points = outputs["points"]
            image = outputs["image"]
            assert points.shape == (3, 1, 3)
            assert image.shape == (3, 1, 27, 27)
            assert points.device == image.device == env.device
            assert image.dtype == torch.float32
            assert initial_pose_pos is not None and initial_pose_quat is not None
            assert torch.linalg.vector_norm(sensor._pose_pos[0] - initial_pose_pos[0]) > 0.05
            assert torch.linalg.vector_norm(sensor._pose_quat[0] - initial_pose_quat[0]) > 0.1

        qpos_after = backend.get_state_views(("qpos",))["qpos"].clone()
        assert torch.linalg.vector_norm(qpos_after[0, :3] - qpos_initial[0, :3]) > 0.05
        assert torch.linalg.vector_norm(qpos_after[0, 3:7] - qpos_initial[0, 3:7]) > 0.1
        assert qpos_after[2, 2] > 0.3

        output_before_reset = sensor.read()
        force_before_reset = output_before_reset["tactile_forces"].clone()
        if force_only:
            assert runtime._collision is None
        else:
            assert runtime._scene_description.collision.geom_names == ("ground_geom",)
            assert set(runtime._scene_description.pose_body_names) == {"world", "ground", "box"}
            assert "untracked_body" not in runtime._scene_description.pose_body_names
            point_before_reset = output_before_reset["tactile_points"].clone()
            image_before_reset = output_before_reset["distance_along_normal"].clone()
            history_before_reset = sensor._previous_force_norm.clone()

        reset_ids = torch.tensor((1,), dtype=torch.int64, device=env.device)
        env.reset(env_ids=reset_ids)

        output_after_reset = sensor.read()
        qpos_after_reset = backend.get_state_views(("qpos",))["qpos"]
        assert torch.linalg.vector_norm(qpos_after_reset[1] - qpos_after[1]) > 0.05
        torch.testing.assert_close(qpos_after_reset[[0, 2]], qpos_after[[0, 2]])
        torch.testing.assert_close(
            output_after_reset["tactile_forces"][[0, 2]], force_before_reset[[0, 2]]
        )
        if not force_only:
            torch.testing.assert_close(
                output_after_reset["tactile_points"][[0, 2]], point_before_reset[[0, 2]]
            )
            torch.testing.assert_close(
                output_after_reset["distance_along_normal"][[0, 2]], image_before_reset[[0, 2]]
            )
            torch.testing.assert_close(
                sensor._previous_force_norm[[0, 2]], history_before_reset[[0, 2]]
            )
        torch.testing.assert_close(
            output_after_reset["tactile_forces"][1, 0],
            runtime._contact_input.force_w[1, 0],
        )
    finally:
        if env is not None:
            env.close()
        else:
            backend.close()


@pytest.mark.parametrize(("backend_name", "backend_device"), [("mujoco", "cpu"), ("mjwarp", "cuda:0")])
def test_geometry_randomization_keeps_ray_and_tactile_descriptions_isolated(
    backend_name: str, backend_device: str, tmp_path: Path
) -> None:
    pytest.importorskip("unitac")
    pytest.importorskip("uniray")
    pytest.importorskip("mujoco")
    if backend_name == "mjwarp":
        pytest.importorskip("mujoco_warp")
        if not torch.cuda.is_available():
            pytest.skip("MJWarp requires an available CUDA device")
    else:
        pytest.importorskip("mjbatch")

    model_path = tmp_path / f"shared-geometry-{backend_name}.xml"
    model_path.write_text(
        """<mujoco model='shared-geometry'>
  <option timestep='.005' gravity='0 0 0'/>
  <worldbody>
    <body name='sensor_mount' pos='.075 0 .5'><site name='pad_site'/></body>
    <body name='object' pos='0 0 .2'>
      <freejoint name='object_free'/>
      <geom name='object_geom' type='box' size='.04 .04 .04'/>
    </body>
    <body name='other' pos='-1 0 .2'>
      <geom name='other_geom' type='sphere' size='.02'/>
    </body>
  </worldbody>
</mujoco>""",
        encoding="utf-8",
    )
    scene = SceneCfg(
        model_file=str(model_path),
        entities={
            "sensor": EntityCfg(
                root_body_name="sensor_mount",
                body_names=("sensor_mount",),
                site_names=("pad_site",),
            ),
            "object": EntityCfg(
                root_body_name="object",
                body_names=("object",),
                geom_names=("object_geom",),
            ),
            "other": EntityCfg(root_body_name="other", body_names=("other",)),
        },
        primary_entity="object",
    )
    target_half_x = {"value": 0.04}

    def randomize_target_geometry(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
        values = torch.tensor(
            (target_half_x["value"], 0.04, 0.04), dtype=torch.float32, device=env.device
        ).reshape(1, 1, 3)
        values = values.expand(env_ids.numel(), 1, 3).contiguous()
        env.scene["object"].write_geom_size_to_sim(
            values, geom_ids=(0,), env_ids=env_ids, term_name="target_geometry"
        )

    tactile_cfg = TactileSensorCfg(
        sensor_type="sharpa",
        entity_name="sensor",
        attachment_sites=("pad_site",),
        target_bodies=("object",),
        target_geom_names=("object_geom",),
        outputs=("distance_along_normal",),
        model_config={"map_types": ("4F",), "resolution_step": 9},
        sync_geometry=True,
    )
    ray_cfg = mdp.RayPatternCfg(
        entity_name="sensor",
        attachment_site_name="pad_site",
        pattern=mdp.RayGridPatternCfg(
            size=(0.001, 0.001),
            resolution=0.001,
            direction=(0.0, 0.0, -1.0),
        ),
        max_distance=0.5,
        sync_geometry=True,
        allowed_geom_names=("object_geom",),
        alignment="world",
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.005,
        ctrl_dt=0.005,
        max_episode_seconds=2.0,
        collector_tensor_device=backend_device,
        observations={
            "policy": ObservationGroupCfg(terms={"state": ObservationTermCfg(func=_policy_state)}),
            "sensors": ObservationGroupCfg(
                terms={
                    "rays": ObservationTermCfg(
                        func=mdp.RayScan, params={"ray_pattern": ray_cfg}
                    ),
                    "tactile_depth": ObservationTermCfg(
                        func=TactileScan,
                        params={
                            "tactile_sensor": tactile_cfg,
                            "field": "distance_along_normal",
                        },
                    ),
                },
                concatenate_terms=False,
            ),
        },
        actions={},
        events={
            "reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
            "randomize_target_geometry": EventTermCfg(
                func=randomize_target_geometry, mode="reset"
            ),
        },
        rewards={},
        terminations={},
        policy_observation_group="policy",
        auto_reset=False,
    )

    configure_backend_process_device(backend_name, backend_device)
    backend = create_backend(
        backend_name, scene, 3, cfg.sim_dt, base_name="object", add_body_sensors=True
    )
    env: ManagerBasedRlEnv | None = None
    try:
        full_collision = backend.get_ray_collision_description()
        collision_sizes_before = full_collision.scene.geom_sizes.copy()
        env = ManagerBasedRlEnv(cfg, backend, 3)
        env.scene["object"].bind_geom_size_write(
            geom_ids=(0,), term_name="target_geometry"
        )
        env.init_state()
        runtime: Any = next(iter(env._tactile_scan_runtimes.values()))
        ray_term = env.observation_manager.get_term_cfg("sensors", "rays").func
        assert set(full_collision.geom_names) == {"object_geom", "other_geom"}
        assert runtime._scene_description.collision.geom_names == ("object_geom",)
        assert not np.shares_memory(
            runtime._scene_description.collision.scene.geom_sizes,
            full_collision.scene.geom_sizes,
        )

        initial = env.observation_manager.compute(update_history=False)["sensors"]
        assert torch.all(initial["rays"] >= 0.5 - 1.0e-5)
        raw_sizes_before = full_collision.scene.geom_sizes.copy()
        tactile_before_reset = runtime.read_current("distance_along_normal").clone()
        target_half_x["value"] = 0.10
        reset_ids = torch.tensor((1,), dtype=torch.int64, device=env.device)
        env.reset(env_ids=reset_ids)

        updated = env.observation_manager.compute(update_history=False)["sensors"]
        torch.testing.assert_close(
            updated["rays"][1],
            torch.full_like(updated["rays"][1], 0.26),
            rtol=0,
            atol=1.0e-6,
        )
        torch.testing.assert_close(
            updated["rays"][[0, 2]],
            torch.full_like(updated["rays"][[0, 2]], 0.5),
            rtol=0,
            atol=1.0e-6,
        )
        state = backend.get_ray_geometry_state()
        state_index = state.geom_names.index("object_geom")
        np.testing.assert_allclose(
            state.geom_sizes[1, state_index, 0], 0.10, rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(
            state.geom_sizes[[0, 2], state_index, 0], 0.04, rtol=0, atol=1e-7
        )
        np.testing.assert_array_equal(full_collision.scene.geom_sizes, collision_sizes_before)
        np.testing.assert_array_equal(full_collision.scene.geom_sizes, raw_sizes_before)
        assert runtime._geometry_state is not None
        np.testing.assert_allclose(
            runtime._geometry_state.geom_sizes[1, 0, 0], 0.10, rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(
            runtime._geometry_state.geom_sizes[[0, 2], 0, 0], 0.04, rtol=0, atol=1e-7
        )
        assert runtime._scene_description.collision.geom_names == ("object_geom",)
        torch.testing.assert_close(
            runtime.read_current("distance_along_normal")[[0, 2]],
            tactile_before_reset[[0, 2]],
        )
        assert ray_term.ray_pattern.allowed_geom_names == ("object_geom",)
    finally:
        if env is not None:
            env.close()
        else:
            backend.close()


@pytest.mark.parametrize(
    ("backend_name", "backend_device"),
    [("mujoco", "cpu"), ("mjwarp", "cuda:0"), ("motrix", "cpu")],
)
def test_sharpa_image_only_scan_uses_real_scene_pose_and_collision(
    backend_name: str, backend_device: str, tmp_path: Path
) -> None:
    pytest.importorskip("unitac")
    pytest.importorskip("mujoco")
    pytest.importorskip("uniray")
    if not torch.cuda.is_available() and backend_device.startswith("cuda"):
        pytest.skip("MJWarp requires an available CUDA device")
    if backend_name == "mjwarp":
        pytest.importorskip("mujoco_warp")
    elif backend_name == "motrix":
        pytest.importorskip("motrixsim")
    else:
        pytest.importorskip("mjbatch")

    from unitac.sharpa.maps import load_maps

    step = 9
    map_points, map_normals = load_maps("4F")
    sampled_points = map_points[::step, ::step]
    sampled_normals = map_normals[::step, ::step]
    sampled_valid = (torch.linalg.vector_norm(torch.as_tensor(sampled_points), dim=-1) > 0) & (
        torch.linalg.vector_norm(torch.as_tensor(sampled_normals), dim=-1) > 1.0e-8
    )
    pixel_row, pixel_col = (int(value) for value in torch.nonzero(sampled_valid)[0])
    local_point = sampled_points[pixel_row, pixel_col] * 1.0e-3
    normal = sampled_normals[pixel_row, pixel_col]
    inward = -normal / (float(torch.linalg.vector_norm(torch.as_tensor(normal))) + 1.0e-12)
    radius = 0.1
    target_center = local_point + inward * (0.005 - radius)
    model_path = tmp_path / f"sharpa-image-{backend_name}.xml"
    model_path.write_text(
        f"""<mujoco model='sharpa-image-backend-integration'>
  <option timestep='.005' gravity='0 0 0'/>
  <worldbody>
    <body name='sensor_mount'>
      <site name='pad_site'/>
    </body>
    <body name='object' pos='{target_center[0]} {target_center[1]} {target_center[2]}'>
      <freejoint name='object_free'/>
      <geom name='object_geom' type='sphere' size='{radius}' mass='1'/>
    </body>
  </worldbody>
</mujoco>""",
        encoding="utf-8",
    )
    scene = SceneCfg(
        model_file=str(model_path),
        entities={
            "sensor": EntityCfg(root_body_name="sensor_mount", body_names=("sensor_mount",)),
            "object": EntityCfg(root_body_name="object", body_names=("object",)),
        },
        primary_entity="object",
    )
    tactile_cfg = TactileSensorCfg(
        sensor_type="sharpa",
        entity_name="sensor",
        attachment_sites=("pad_site",),
        target_bodies=("object",),
        target_geom_names=("object_geom",),
        outputs=("distance_along_normal",),
        model_config={
            "map_types": ("4F",),
            "resolution_step": 9,
        },
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.005,
        ctrl_dt=0.005,
        max_episode_seconds=10.0,
        collector_tensor_device=backend_device,
        observations={
            "policy": ObservationGroupCfg(
                terms={"state": ObservationTermCfg(func=_policy_state)}
            ),
            "tactile": ObservationGroupCfg(
                terms={
                    "image": ObservationTermCfg(
                        func=TactileScan,
                        params={
                            "tactile_sensor": tactile_cfg,
                            "field": "distance_along_normal",
                        },
                    )
                },
                concatenate_terms=False,
            ),
        },
        actions={},
        events={"reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={},
        terminations={},
        policy_observation_group="policy",
        auto_reset=False,
    )

    configure_backend_process_device(backend_name, backend_device)
    backend = create_backend(
        backend_name,
        scene,
        3,
        cfg.sim_dt,
        base_name="object",
        add_body_sensors=True,
    )
    env: ManagerBasedRlEnv | None = None
    try:
        env = ManagerBasedRlEnv(cfg, backend, 3)
        env.init_state()
        qpos = backend.get_state_views(("qpos",))["qpos"].clone()
        qpos_far = qpos[2:3].clone()
        qpos_far[:, 1] = -1.0
        backend.set_state_tensor(
            torch.tensor((2,), dtype=torch.int64, device=qpos.device),
            qpos_far,
            backend.get_state_views(("qvel",))["qvel"][2:3].clone(),
        )

        env.step(torch.zeros((3, 0), dtype=torch.float32, device=env.device))
        observations = env.observation_manager.compute(update_history=False)
        images = observations["tactile"]["image"]
        assert images.shape == (3, 1, 27, 27)
        assert images.device == env.device
        assert torch.isfinite(images).all()
        runtime: Any = next(iter(env._tactile_scan_runtimes.values()))
        assert images[:2, 0, pixel_row, pixel_col].min() > 0
        torch.testing.assert_close(images[2], torch.zeros_like(images[2]))

        env.reset(env_ids=torch.tensor((1,), dtype=torch.int64, device=env.device))
        reset_images = runtime.read_current("distance_along_normal")
        torch.testing.assert_close(reset_images[0], images[0])
        torch.testing.assert_close(reset_images[2], images[2])
    finally:
        if env is not None:
            env.close()
        else:
            backend.close()


@pytest.mark.parametrize(
    ("backend_name", "backend_device"),
    [("mujoco", "cpu"), ("mjwarp", "cuda:0"), ("motrix", "cpu")],
)
@pytest.mark.parametrize("outputs", [("depth",), ("displacement", "depth", "rgb")])
def test_hydroshear_scan_uses_real_scene_pose_and_collision(
    backend_name: str, backend_device: str, outputs: tuple[str, ...], tmp_path: Path
) -> None:
    pytest.importorskip("unitac")
    pytest.importorskip("mujoco")
    pytest.importorskip("cupy")
    if not torch.cuda.is_available():
        pytest.skip("HydroShear requires CUDA")
    if backend_name == "mjwarp":
        pytest.importorskip("mujoco_warp")
    elif backend_name == "motrix":
        pytest.importorskip("motrixsim")
    else:
        pytest.importorskip("mjbatch")

    model_path = tmp_path / f"hydroshear-{backend_name}.xml"
    model_path.write_text(
        """<mujoco model='hydroshear-backend-integration'>
  <option timestep='.005' gravity='0 0 -9.81'/>
  <worldbody>
    <body name='ground' pos='0 0 -.05'>
      <geom name='ground_geom' type='box' size='2 2 .05'/>
    </body>
    <body name='sensor_mount' pos='0 0 .08'>
      <site name='pad_site'/>
    </body>
    <body name='object' pos='0 0 .25' quat='.9238795 0 .3826834 0'>
      <freejoint name='object_free'/>
      <geom name='object_geom' type='box' size='.05 .04 .03' mass='1'/>
    </body>
  </worldbody>
</mujoco>""",
        encoding="utf-8",
    )
    scene = SceneCfg(
        model_file=str(model_path),
        entities={
            "sensor": EntityCfg(root_body_name="sensor_mount", body_names=("sensor_mount",)),
            "object": EntityCfg(root_body_name="object", body_names=("object",)),
            "ground": EntityCfg(root_body_name="ground", body_names=("ground",)),
        },
        primary_entity="object",
    )
    tactile_cfg = TactileSensorCfg(
        sensor_type="hydroshear",
        entity_name="sensor",
        attachment_sites=("pad_site",),
        target_bodies=("object",),
        outputs=outputs,
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.005,
        ctrl_dt=0.005,
        max_episode_seconds=10.0,
        collector_tensor_device="cuda:0",
        observations={
            "policy": ObservationGroupCfg(
                terms={"state": ObservationTermCfg(func=_policy_state)}
            ),
            "tactile": ObservationGroupCfg(
                terms={
                    name: ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": tactile_cfg, "field": name},
                    )
                    for name in outputs
                },
                concatenate_terms=False,
            ),
        },
        actions={},
        events={
            "reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
        },
        rewards={},
        terminations={},
        policy_observation_group="policy",
        auto_reset=False,
    )

    configure_backend_process_device(backend_name, backend_device)
    backend = create_backend(
        backend_name,
        scene,
        3,
        cfg.sim_dt,
        base_name="object",
        add_body_sensors=True,
    )
    env: ManagerBasedRlEnv | None = None
    try:
        env = ManagerBasedRlEnv(cfg, backend, 3)
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.body_names["sensor"] == ("sensor_mount",)
        assert plan.body_names["object"] == ("object",)
        assert plan.body_names["ground"] == ("ground",)
        assert plan.body_pair_contact_names == {}
        env.init_state()
        qpos_initial = backend.get_state_views(("qpos",))["qpos"].clone()

        runtime: Any = next(iter(env._tactile_scan_runtimes.values()))
        sensor = runtime.sensor
        assert runtime.requires_full_scene_pose
        assert runtime._scene_description.collision is not None
        before_outputs = {name: value.clone() for name, value in sensor.read().items()}

        state_views = backend.get_state_views(("qpos", "qvel"))
        qpos_far = state_views["qpos"][2:3].clone()
        qvel_far = state_views["qvel"][2:3].clone()
        qpos_far[:, 2] = 2.0
        backend.set_state_tensor(
            torch.tensor((2,), dtype=torch.int64, device=qpos_far.device),
            qpos_far,
            qvel_far,
        )
        for _ in range(100):
            env.step(torch.zeros((3, 0), dtype=torch.float32, device=env.device))

        qpos_after = backend.get_state_views(("qpos",))["qpos"].clone()
        assert torch.linalg.vector_norm(qpos_after[0, :3] - qpos_initial[0, :3]) > 0.05
        assert torch.linalg.vector_norm(qpos_after[0, 3:7] - qpos_initial[0, 3:7]) > 0.1
        if backend_name == "motrix":
            assert runtime._geometry_state is None

        tactile_after = env.observation_manager.compute(update_history=False)["tactile"]
        assert tuple(tactile_after) == outputs
        expected_shapes = {
            "depth": (3, 1, 175, 100),
            "displacement": (3, 1, 9, 7, 3),
            "rgb": (3, 1, 320, 240, 3),
        }
        for name, value in tactile_after.items():
            assert value.shape == expected_shapes[name]
            assert value.device == torch.device("cuda:0")
            if value.dtype == torch.float32:
                assert torch.isfinite(value).all()
            else:
                assert value.dtype == torch.uint8

        depth_after = tactile_after["depth"]
        assert depth_after.shape == (3, 1, 175, 100)
        assert depth_after.device == torch.device("cuda:0")
        assert torch.isfinite(depth_after).all()
        assert torch.count_nonzero(depth_after[0] - before_outputs["depth"][0]) > 0
        assert torch.count_nonzero(depth_after[1] - before_outputs["depth"][1]) > 0

        before_reset = {name: value.clone() for name, value in sensor.read().items()}
        env.reset(env_ids=torch.tensor((1,), dtype=torch.int64, device=env.device))
        after_reset = sensor.read()
        for name in outputs:
            torch.testing.assert_close(after_reset[name][[0, 2]], before_reset[name][[0, 2]])
    finally:
        if env is not None:
            env.close()
        else:
            backend.close()
