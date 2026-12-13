"""The render-only visual twin of the Franka pick-cube scene."""

from __future__ import annotations

import re

import numpy as np
import pytest
from scripts.tools.franka_visual_twin import (
    DECIMATED_DIR,
    ROBOT_DIR,
    ROBOT_FILE,
    SCENE_FILE,
    TWIN_FILE,
    _mesh_files,
    build_visual_twin,
    visual_meshes,
)

# Per arm: 134,888 triangles on the Menagerie visual meshes, about 20k on the decimated ones.
VISUAL_TRIANGLE_BUDGET = 22_000
# The meshes come from the asset hub and are not part of the checkout.
needs_meshes = pytest.mark.skipif(
    not (ROBOT_DIR / "assets" / DECIMATED_DIR / "hand_3.obj").is_file(),
    reason="Franka meshes are resolved from the asset hub",
)


def _text(name: str) -> str:
    return (ROBOT_DIR / name).read_text(encoding="utf-8")


def test_committed_twin_is_generated_from_the_scene_and_the_robot() -> None:
    """The twin is a generated file: it must equal what the current sources produce."""
    assert _text(TWIN_FILE) == build_visual_twin(_text(SCENE_FILE), _text(ROBOT_FILE))


def test_twin_redirects_visual_meshes_and_keeps_everything_else() -> None:
    """Visual-only meshes move under the decimated directory; collision geoms are untouched."""
    robot, scene = _text(ROBOT_FILE), _text(SCENE_FILE)
    visual, shared = visual_meshes(robot)

    twin = build_visual_twin(scene, robot)

    assert "<include" not in twin
    redirected = set(re.findall(rf'<mesh\b[^>]*file="{DECIMATED_DIR}/([^"]+)"', twin))
    declarations = _mesh_files(robot)
    # Every rendered mesh has a decimated copy; shared ones under a new asset name.
    assert redirected == {declarations[name] for name in visual}
    for name in shared:
        assert f'<mesh name="{name}_visual" file="{DECIMATED_DIR}/{declarations[name]}"/>' in twin
        assert twin.count(f'mesh="{name}_visual"') == 2  # left and right finger
        assert f'<mesh file="{declarations[name]}"/>' in twin
    collision = [
        line.strip()
        for line in robot.splitlines()
        if 'class="collision"' in line or "_collision_" in line
    ]
    for line in collision:
        assert line in twin


def test_build_visual_twin_requires_the_robot_include() -> None:
    scene = _text(SCENE_FILE).replace(f'<include file="{ROBOT_FILE}"/>', "")
    with pytest.raises(ValueError, match="must include exactly"):
        build_visual_twin(scene, _text(ROBOT_FILE))


@needs_meshes
def test_twin_changes_only_the_rendered_geometry() -> None:
    """Physics quantities and collision meshes are the same; CPU rollouts coincide exactly."""
    mujoco = pytest.importorskip("mujoco")
    geom_type = mujoco.mjtGeom.mjGEOM_MESH
    scene = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / SCENE_FILE))
    twin = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / TWIN_FILE))

    for field in ("nq", "nv", "nu", "nbody", "njnt", "ngeom", "nkey", "neq", "nmocap", "nsensor"):
        assert getattr(twin, field) == getattr(scene, field)
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "jnt_axis",
        "jnt_pos",
        "jnt_range",
        "dof_armature",
        "dof_damping",
        "dof_frictionloss",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "geom_contype",
        "geom_conaffinity",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "key_qpos",
        "key_ctrl",
    ):
        np.testing.assert_array_equal(getattr(twin, field), getattr(scene, field))
    assert twin.opt.timestep == scene.opt.timestep
    assert twin.opt.iterations == scene.opt.iterations

    def mesh_data(model, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
        mesh_id = int(model.geom_dataid[geom_id])
        vert = slice(
            model.mesh_vertadr[mesh_id], model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]
        )
        face = slice(
            model.mesh_faceadr[mesh_id], model.mesh_faceadr[mesh_id] + model.mesh_facenum[mesh_id]
        )
        return model.mesh_vert[vert], model.mesh_face[face]

    scene_triangles, twin_triangles = 0, 0
    for geom_id in range(scene.ngeom):
        if scene.geom_type[geom_id] != geom_type:
            continue
        rendered = scene.geom_group[geom_id] == 2 and scene.geom_contype[geom_id] == 0
        if not rendered:
            # Collision geoms keep the mesh they had, including the finger mesh the visual
            # geoms share.
            old, new = mesh_data(scene, geom_id), mesh_data(twin, geom_id)
            np.testing.assert_array_equal(old[0], new[0])
            np.testing.assert_array_equal(old[1], new[1])
            continue
        scene_triangles += int(scene.mesh_facenum[scene.geom_dataid[geom_id]])
        twin_triangles += int(twin.mesh_facenum[twin.geom_dataid[geom_id]])
    assert twin_triangles <= VISUAL_TRIANGLE_BUDGET
    assert scene_triangles > 5 * twin_triangles

    for key in range(scene.nkey):
        tracks = []
        for model in (scene, twin):
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, key)
            track = []
            for step in range(60):
                wave = (
                    0.25
                    * np.sin(np.arange(model.nu) * 1.7 + 0.02 * step)
                    * (np.arange(model.nu) < 7)
                )
                data.ctrl[:] = model.key_ctrl[key] + wave
                mujoco.mj_step(model, data)
                track.append(data.qpos.copy())
            tracks.append(np.asarray(track))
        np.testing.assert_array_equal(tracks[0], tracks[1])
