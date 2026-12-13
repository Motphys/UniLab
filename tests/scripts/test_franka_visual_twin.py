"""The render-only visual twin of the Franka pick-cube scene and its decimated meshes."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scripts.tools import franka_visual_twin as twin_module
from scripts.tools.franka_visual_twin import (
    ASSETS_DIR,
    DECIMATE_COMMAND,
    DECIMATED_DIR,
    ROBOT_DIR,
    ROBOT_FILE,
    SCENE_FILE,
    TWIN_FILE,
    _mesh_files,
    build_visual_twin,
    decimate_mesh,
    decimate_meshes,
    decimated_mismatches,
    load_decimation_plan,
    sha256_of,
    visual_mesh_files,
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


# --------------------------------------------------------------------------- decimated meshes

# A robot with two visual meshes: a tetrahedron that the plan decimates and a
# triangle it keeps.
_TETRAHEDRON = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n"
_TRIANGLE = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
_TWO_MESH_ROBOT = (
    "<mujoco>\n"
    '  <asset><mesh file="a.obj"/><mesh file="b.obj"/></asset>\n'
    '  <worldbody><geom class="visual" mesh="a"/><geom class="visual" mesh="b"/></worldbody>\n'
    "</mujoco>\n"
)
_TWO_MESH_PLAN = {
    "parameters": {"crease_angle_deg": 60.0},
    "meshes": [{"file": "a.obj", "target_triangles": 2}, {"file": "b.obj", "target_triangles": 1}],
}


def _two_mesh_robot_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """Build a robot directory with the two source meshes and a decimator that keeps first faces."""
    robot_dir = tmp_path / "franka"
    source = robot_dir / ASSETS_DIR
    source.mkdir(parents=True)
    (source / "a.obj").write_text(_TETRAHEDRON)
    (source / "b.obj").write_text(_TRIANGLE)
    scene = '<mujoco>\n  <include file="franka.xml"/>\n</mujoco>\n'
    (robot_dir / SCENE_FILE).write_text(scene)
    (robot_dir / ROBOT_FILE).write_text(_TWO_MESH_ROBOT)
    (robot_dir / TWIN_FILE).write_text(build_visual_twin(scene, _TWO_MESH_ROBOT))
    monkeypatch.setattr(twin_module, "ROBOT_DIR", robot_dir)
    # The decimator is an optional dependency; this stub keeps the first `target_count` faces.
    monkeypatch.setattr(
        twin_module,
        "_load_decimator",
        lambda: type(
            "Decimator",
            (),
            {
                "simplify": staticmethod(
                    lambda verts, faces, target_count: (verts, faces[:target_count])
                )
            },
        )(),
    )
    return robot_dir, source, source / DECIMATED_DIR


def test_plan_lists_exactly_the_rendered_meshes_within_the_triangle_budget() -> None:
    """The plan is the recipe of every visual mesh and of no other; the arm stays in budget."""
    plan = load_decimation_plan()

    assert {entry["file"] for entry in plan["meshes"]} == set(visual_mesh_files(_text(ROBOT_FILE)))
    for entry in plan["meshes"]:
        assert entry["target_triangles"] <= entry["source_triangles"]
        assert entry["triangles"] <= entry["target_triangles"]
        assert (entry["welded_vertices"] == 0) == (
            entry["target_triangles"] == entry["source_triangles"]
        )
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        low, high = entry["bounds"]
        assert len(low) == len(high) == 3
        assert all(a <= b for a, b in zip(low, high, strict=True))
    rendered = sum(
        entry["triangles"] * (2 if entry["shared_with_collision"] else 1)
        for entry in plan["meshes"]
    )
    assert rendered <= VISUAL_TRIANGLE_BUDGET


@needs_meshes
def test_decimated_meshes_match_the_manifest() -> None:
    """The hub upload is what the plan recorded: a replaced or corrupted file fails here."""
    plan = load_decimation_plan()
    decimated = ROBOT_DIR / ASSETS_DIR / DECIMATED_DIR

    assert decimated_mismatches(plan, output_dir=decimated) == []
    for entry in plan["meshes"]:
        text = (decimated / entry["file"]).read_text(encoding="utf-8")
        assert sum(line.startswith("f ") for line in text.splitlines()) == entry["triangles"]
    assert twin_module.main(["--check"]) == 0


def test_decimated_mismatches_reports_missing_and_changed_files(tmp_path: Path) -> None:
    (tmp_path / "kept.obj").write_bytes(b"same")
    (tmp_path / "changed.obj").write_bytes(b"replaced")
    plan = {
        "meshes": [
            {"file": "kept.obj", "sha256": sha256_of(tmp_path / "kept.obj")},
            {"file": "changed.obj", "sha256": "0" * 64},
            {"file": "gone.obj", "sha256": "1" * 64},
        ]
    }

    assert decimated_mismatches(plan, output_dir=tmp_path) == ["changed.obj", "gone.obj"]


def test_check_passes_without_the_meshes_and_fails_on_a_replaced_or_missing_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _robot_dir, source, decimated = _two_mesh_robot_dir(tmp_path, monkeypatch)
    plan = json.loads(json.dumps(_TWO_MESH_PLAN))
    twin_module.write_decimation_plan(plan)

    # Without the asset pull there is nothing to compare; the twin is still checked.
    assert twin_module.main(["--check"]) == 0
    assert f"{ASSETS_DIR}/{DECIMATED_DIR} is absent" in capsys.readouterr().out

    assert decimate_meshes(plan, source_dir=source, output_dir=decimated, robot=_TWO_MESH_ROBOT)
    twin_module.write_decimation_plan(plan)
    assert twin_module.main(["--check"]) == 0
    assert "2 decimated meshes match" in capsys.readouterr().out

    (decimated / "a.obj").write_bytes(b"replaced")
    (decimated / "b.obj").unlink()
    assert twin_module.main(["--check"]) == 1
    assert "2 decimated meshes differ" in capsys.readouterr().out


def test_decimate_without_the_decimator_names_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fast_simplification", None)

    with pytest.raises(SystemExit) as caught:
        decimate_mesh(np.zeros((4, 3)), np.zeros((2, 3), dtype=np.int64), 1, crease_deg=60.0)

    message = str(caught.value)
    assert "\n" not in message
    assert "fast-simplification==0.2.0" in message
    assert DECIMATE_COMMAND in message


def test_decimate_meshes_records_what_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A target below the source count decimates; any other target copies the file as it is."""
    _robot_dir, source, decimated = _two_mesh_robot_dir(tmp_path, monkeypatch)
    plan = json.loads(json.dumps(_TWO_MESH_PLAN))

    # Nothing was recorded before, so both files are new; they are listed by name.
    assert decimate_meshes(
        plan, source_dir=source, output_dir=decimated, robot=_TWO_MESH_ROBOT
    ) == [
        "a.obj",
        "b.obj",
    ]
    reduced, copied = plan["meshes"]
    assert reduced["source_triangles"] == 4 and reduced["triangles"] == 2
    assert reduced["welded_vertices"] == 4 and reduced["shared_with_collision"] is False
    assert reduced["bounds"] == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
    assert reduced["sha256"] == sha256_of(decimated / "a.obj")
    assert copied["triangles"] == 1 and copied["welded_vertices"] == 0
    assert copied["sha256"] == sha256_of(source / "b.obj")
    assert (decimated / "b.obj").read_bytes() == (source / "b.obj").read_bytes()
    written = (decimated / "a.obj").read_text()
    assert written.startswith("# Decimated visual mesh") and written.count("\nf ") == 2

    # Regenerating over the manifest changes nothing, and the plan file round-trips.
    assert (
        decimate_meshes(plan, source_dir=source, output_dir=decimated, robot=_TWO_MESH_ROBOT) == []
    )
    assert plan["meshes"][0] == reduced
    assert json.loads(twin_module.write_decimation_plan(plan).read_text()) == plan


def test_decimate_meshes_refuses_a_changed_source_or_an_unplanned_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _robot_dir, source, decimated = _two_mesh_robot_dir(tmp_path, monkeypatch)
    written_elsewhere = {
        "parameters": {"crease_angle_deg": 60.0},
        "meshes": [
            {"file": "a.obj", "target_triangles": 2, "source_triangles": 5},
            {"file": "b.obj", "target_triangles": 1},
        ],
    }
    with pytest.raises(SystemExit, match="4 triangles in"):
        decimate_meshes(
            written_elsewhere, source_dir=source, output_dir=decimated, robot=_TWO_MESH_ROBOT
        )

    unplanned = {
        "parameters": {"crease_angle_deg": 60.0},
        "meshes": [{"file": "a.obj", "target_triangles": 2}],
    }
    with pytest.raises(SystemExit, match="does not match the visual meshes"):
        decimate_meshes(unplanned, source_dir=source, output_dir=decimated, robot=_TWO_MESH_ROBOT)
