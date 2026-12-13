"""Generate the render-only visual twin of the Franka pick-cube scene and the
decimated meshes it renders.

The camera-image observation of ``franka_pick_cube_vision`` renders about 135k
triangles per arm, far more than a 64x64 view resolves. The twin
``scene_pick_cube_visual.xml`` is the physics scene with its robot include
inlined and the visual geoms pointed at decimated meshes under
``assets/decimated/`` (about 20k triangles per arm). A task selects it through
``env.scene.visual_model_file``: the mjwarp backend renders the camera image and
the offline video from the twin and keeps stepping ``scene.model_file``.
Collision geoms keep their original meshes.

Usage::

    uv run python -m scripts.tools.franka_visual_twin
    uv run python -m scripts.tools.franka_visual_twin --check
    uv run --with fast-simplification==0.2.0 \\
        python -m scripts.tools.franka_visual_twin --decimate

Without an option the twin is rewritten from the current scene and robot files.
``decimation_plan.json`` is the recipe and the manifest of the decimated meshes:
for every mesh the visual geoms render it holds the triangle count the decimator
targets and what the decimator produced, the triangle count, the bounding box
and the SHA256 of the file. ``--decimate`` regenerates ``assets/decimated/`` from
the hub meshes (``uv run unilab-pull-assets --robot franka``) and records what it
produced; it is the only mode that needs the decimator. ``--check`` needs no
decimator: it exits with status 1 when the committed twin is out of date or a
decimated file on disk differs from the plan, so a changed decimator version or
a corrupted hub upload is detected.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ROBOT_DIR = ROOT / "src/unilab/assets/robots/franka"
SCENE_FILE = "scene_pick_cube.xml"
ROBOT_FILE = "franka.xml"
TWIN_FILE = "scene_pick_cube_visual.xml"
PLAN_FILE = "decimation_plan.json"
ASSETS_DIR = "assets"
DECIMATED_DIR = "decimated"

DECIMATOR_PACKAGE = "fast-simplification"
DECIMATOR_VERSION = "0.2.0"
DECIMATE_COMMAND = (
    f"uv run --with {DECIMATOR_PACKAGE}=={DECIMATOR_VERSION}"
    " python -m scripts.tools.franka_visual_twin --decimate"
)

_MESH = re.compile(r"<mesh\b([^>]*?)/?>")
_GEOM = re.compile(r"<geom\b([^>]*?)/?>", re.S)
_INCLUDE = re.compile(r'^[ \t]*<include file="([^"]+)"/>[ \t]*$', re.M)
_ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')


def _attributes(body: str) -> dict[str, str]:
    return dict(_ATTRIBUTE.findall(body))


def _mesh_files(robot: str) -> dict[str, str]:
    """Map the name of every mesh asset of ``robot`` to its file."""
    files = {}
    for match in _MESH.finditer(robot):
        attrs = _attributes(match.group(1))
        # A mesh without a name takes its file name without extension.
        files[attrs.get("name") or Path(attrs["file"]).stem] = attrs["file"]
    return files


def visual_meshes(robot: str) -> tuple[frozenset[str], frozenset[str]]:
    """Return the meshes that visual geoms render, and those they share with other geoms."""
    visual, other = set(), set()
    for match in _GEOM.finditer(robot):
        attrs = _attributes(match.group(1))
        if "mesh" in attrs:
            (visual if 'class="visual"' in match.group(1) else other).add(attrs["mesh"])
    return frozenset(visual), frozenset(visual & other)


def visual_mesh_files(robot: str) -> dict[str, bool]:
    """Map the file of every mesh the visual geoms of ``robot`` render to whether they share it."""
    files = _mesh_files(robot)
    visual, shared = visual_meshes(robot)
    return {files[name]: name in shared for name in visual}


def build_visual_twin(scene: str, robot: str, *, robot_file: str = ROBOT_FILE) -> str:
    """Return the visual twin of ``scene`` as MJCF text.

    ``scene`` must include exactly ``robot_file``. The include is replaced by the
    body of ``robot``; every mesh that only visual geoms use is redirected to
    ``<DECIMATED_DIR>/<file>``, and a mesh that visual and collision geoms share
    keeps its declaration for the collision geoms while the visual geoms get a new
    ``<name>_visual`` asset over its decimated copy.
    """
    includes = _INCLUDE.findall(scene)
    if includes != [robot_file]:
        raise ValueError(f"the scene must include exactly {robot_file!r}, found {includes}")
    start = robot.index(">", robot.index("<mujoco")) + 1
    inner = robot[start : robot.rindex("</mujoco>")]

    files = _mesh_files(inner)
    visual, shared = visual_meshes(inner)
    visual_only_files = {files[name] for name in visual - shared}

    def redirect(match: re.Match[str]) -> str:
        file = _attributes(match.group(1))["file"]
        if file in visual_only_files:
            return match.group(0).replace(f'file="{file}"', f'file="{DECIMATED_DIR}/{file}"')
        return match.group(0)

    inner = _MESH.sub(redirect, inner)
    for name in sorted(shared):
        declaration = f'<mesh file="{files[name]}"/>'
        if inner.count(declaration) != 1:
            raise ValueError(f"shared mesh {name!r} must have one unnamed declaration")
        twin_asset = f'<mesh name="{name}_visual" file="{DECIMATED_DIR}/{files[name]}"/>'
        inner = inner.replace(declaration, f"{declaration}\n    {twin_asset}")
        pattern = re.compile(r'<geom\b[^>]*\bmesh="%s"[^>]*/?>' % re.escape(name))

        def retarget(match: re.Match[str], name: str = name) -> str:
            if 'class="visual"' not in match.group(0):
                return match.group(0)
            return match.group(0).replace(f'mesh="{name}"', f'mesh="{name}_visual"')

        inner = pattern.sub(retarget, inner)
    body = "".join(
        ("  " + line) if line.strip() else line for line in inner.splitlines(keepends=True)
    )
    twin = _INCLUDE.sub(lambda _match: body.rstrip("\n"), scene, count=1)
    header = (
        "<!--\n"
        "  Render-only visual twin of scene_pick_cube.xml: the same scene with the visual\n"
        f"  geoms on the decimated meshes under assets/{DECIMATED_DIR}/ (about 20k triangles\n"
        "  per arm instead of 135k). Physics never loads this file: the mjwarp backend\n"
        "  renders the camera image and the offline video from `scene.visual_model_file`\n"
        "  and steps `scene.model_file`. Collision geoms keep their original meshes.\n"
        f"  GENERATED from {SCENE_FILE} and {ROBOT_FILE} by scripts/tools/franka_visual_twin.py;\n"
        "  do not edit. Regenerate when either file changes.\n"
        "-->\n"
    )
    return header + twin


# --------------------------------------------------------------------------- decimation


def load_decimation_plan() -> dict[str, Any]:
    """Return the committed decimation plan: its parameters and one entry per mesh."""
    plan = json.loads((ROBOT_DIR / PLAN_FILE).read_text(encoding="utf-8"))
    plan["parameters"]["crease_angle_deg"] = float(plan["parameters"]["crease_angle_deg"])
    return plan


def _plan_text(plan: dict[str, Any]) -> str:
    """Serialize ``plan`` with one line per mesh field, so every bounding box stays on one line."""
    lines: list[str] = ["{"]
    sections = list(plan.items())
    for index, (key, value) in enumerate(sections):
        comma = "" if index == len(sections) - 1 else ","
        if key != "meshes":
            body = json.dumps(value, indent=2).replace("\n", "\n  ")
            lines.append(f"  {json.dumps(key)}: {body}{comma}")
            continue
        lines.append('  "meshes": [')
        entries = []
        for entry in value:
            fields = list(entry.items())
            rows = ["    {"]
            for position, (name, item) in enumerate(fields):
                end = "," if position < len(fields) - 1 else ""
                rows.append(f"      {json.dumps(name)}: {json.dumps(item)}{end}")
            rows.append("    }")
            entries.append("\n".join(rows))
        if entries:
            lines.append(",\n".join(entries))
        lines.append(f"  ]{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_decimation_plan(plan: dict[str, Any]) -> Path:
    """Write ``plan`` to its file next to the robot and return the path."""
    path = ROBOT_DIR / PLAN_FILE
    path.write_text(_plan_text(plan), encoding="utf-8")
    return path


def sha256_of(path: Path) -> str:
    """Return the SHA256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_obj(path: Path) -> tuple[Any, Any]:
    """Return the vertices ``(n, 3)`` and the triangular faces ``(m, 3)`` of an OBJ file."""
    import numpy as np

    verts, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            verts.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [token.split("/") for token in line.split()[1:]]
            if len(corners) != 3:
                raise ValueError(f"{path.name}: non-triangular face")
            faces.append([int(corner[0]) - 1 for corner in corners])
    return np.asarray(verts), np.asarray(faces, dtype=np.int64)


def write_obj(path: Path, verts: Any, faces: Any, *, crease_deg: float) -> None:
    """Write a triangle mesh as a faceted OBJ with crease-aware corner normals.

    A corner normal averages the raw face normals of the faces around its vertex
    that lie within ``crease_deg`` of its own face, so curved surfaces shade
    smoothly like the dense original while edges stay crisp. Corners are not
    shared, like in the Menagerie files.
    """
    import numpy as np

    raw = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    unit = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-300)
    incident: list[list[int]] = [[] for _ in range(len(verts))]
    for face, corners in enumerate(faces):
        for vertex in corners:
            incident[int(vertex)].append(face)
    threshold = float(np.cos(np.deg2rad(crease_deg)))
    lines = []
    for face, corners in enumerate(faces):
        index = 3 * face + 1
        for vertex in corners:
            near = [
                g for g in incident[int(vertex)] if float(np.dot(unit[g], unit[face])) > threshold
            ]
            normal = raw[near].sum(axis=0)
            normal /= max(float(np.linalg.norm(normal)), 1e-300)
            v = verts[vertex]
            lines.append(
                f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n"
                f"vn {normal[0]:.6f} {normal[1]:.6f} {normal[2]:.6f}\n"
            )
        lines.append(f"f {index}//{index} {index + 1}//{index + 1} {index + 2}//{index + 2}\n")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "# Decimated visual mesh of the render-only scene twin (UniLab, issue #2728).\n"
        )
        handle.writelines(lines)


def _load_decimator() -> Any:
    """Import the decimator, or stop with the one line that names how to get it."""
    try:
        import fast_simplification
    except ImportError as error:
        raise SystemExit(
            f"{DECIMATOR_PACKAGE}=={DECIMATOR_VERSION} is not installed ({error}); "
            f"run: {DECIMATE_COMMAND}"
        ) from None
    return fast_simplification


def decimate_mesh(
    verts: Any, faces: Any, target_triangles: int, *, crease_deg: float
) -> tuple[Any, Any, int]:
    """Collapse ``faces`` to about ``target_triangles`` and return the result with its vertex count.

    Vertices are welded by position so that the surface is connected for the
    quadric edge collapse, and the vertices of the result are clipped to the
    bounds of the source: a collapse may place a vertex slightly outside the
    original solid.
    """
    import numpy as np

    simplify = _load_decimator().simplify
    welded, inverse = np.unique(verts.astype(np.float64), axis=0, return_inverse=True)
    welded_faces = np.reshape(inverse, -1)[faces]
    keep = (
        (welded_faces[:, 0] != welded_faces[:, 1])
        & (welded_faces[:, 1] != welded_faces[:, 2])
        & (welded_faces[:, 0] != welded_faces[:, 2])
    )
    welded_faces = welded_faces[keep]
    result = simplify(
        welded.astype(np.float32), welded_faces.astype(np.int32), target_count=target_triangles
    )
    out_verts = result[0].astype(np.float64)
    out_faces = result[1]
    return np.clip(out_verts, welded.min(axis=0), welded.max(axis=0)), out_faces, len(welded)


def _check_plan_covers(plan: dict[str, Any], robot: str) -> None:
    """Fail when the plan and the visual meshes of ``robot`` are not the same file set."""
    expected = visual_mesh_files(robot)
    listed = {entry["file"] for entry in plan["meshes"]}
    missing = sorted(set(expected) - listed)
    stale = sorted(listed - set(expected))
    if missing or stale:
        raise SystemExit(
            f"{PLAN_FILE} does not match the visual meshes of {ROBOT_FILE}: "
            f"without a target {missing}, no longer rendered {stale}"
        )


def decimate_meshes(
    plan: dict[str, Any], *, source_dir: Path, output_dir: Path, robot: str
) -> list[str]:
    """Regenerate every planned mesh from ``source_dir`` into ``output_dir``.

    A target below the triangle count of the source decimates the mesh; any
    other target keeps the source file byte for byte. ``plan["meshes"]`` is
    replaced by entries that record the triangle count, bounding box and SHA256
    of what was written. Returns the files whose content differs from the SHA256
    the plan held.
    """
    _check_plan_covers(plan, robot)
    crease_deg = float(plan["parameters"]["crease_angle_deg"])
    shared = visual_mesh_files(robot)
    changed, entries = [], []
    output_dir.mkdir(parents=True, exist_ok=True)
    for previous in sorted(plan["meshes"], key=lambda item: item["file"]):
        file = previous["file"]
        source = source_dir / file
        verts, faces = read_obj(source)
        source_triangles = len(faces)
        if previous.get("source_triangles", source_triangles) != source_triangles:
            raise SystemExit(
                f"{file}: {source_triangles} triangles in {source}, "
                f"{previous['source_triangles']} when the plan was written"
            )
        target = int(previous["target_triangles"])
        output = output_dir / file
        welded_vertices = 0
        if target >= source_triangles:
            output.write_bytes(source.read_bytes())
            triangles, bounds = source_triangles, _bounds(verts)
        else:
            out_verts, out_faces, welded_vertices = decimate_mesh(
                verts, faces, target, crease_deg=crease_deg
            )
            write_obj(output, out_verts, out_faces, crease_deg=crease_deg)
            triangles, bounds = len(out_faces), _bounds(out_verts)
        digest = sha256_of(output)
        if previous.get("sha256") != digest:
            changed.append(file)
        entries.append(
            {
                "file": file,
                "source_triangles": source_triangles,
                "target_triangles": target,
                "triangles": triangles,
                "shared_with_collision": shared[file],
                "welded_vertices": welded_vertices,
                "bounds": bounds,
                "sha256": digest,
            }
        )
    plan["meshes"] = entries
    return changed


def decimated_mismatches(plan: dict[str, Any], *, output_dir: Path) -> list[str]:
    """Return the planned meshes that are missing under ``output_dir`` or differ from their SHA256."""
    return [
        entry["file"]
        for entry in plan["meshes"]
        if not (output_dir / entry["file"]).is_file()
        or sha256_of(output_dir / entry["file"]) != entry["sha256"]
    ]


def _bounds(verts: Any) -> list[list[float]]:
    return [
        [round(float(value), 6) for value in verts.min(axis=0)],
        [round(float(value), 6) for value in verts.max(axis=0)],
    ]


def decimate() -> int:
    """Run ``--decimate``: regenerate the meshes, record them in the plan, report drift."""
    plan = load_decimation_plan()
    robot = (ROBOT_DIR / ROBOT_FILE).read_text(encoding="utf-8")
    try:
        installed = importlib.metadata.version(DECIMATOR_PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        installed = "unknown"
    if installed != DECIMATOR_VERSION:
        print(
            f"WARNING: {DECIMATOR_PACKAGE} {installed} is installed; "
            f"the plan records the output of {DECIMATOR_VERSION}"
        )
    changed = decimate_meshes(
        plan,
        source_dir=ROBOT_DIR / ASSETS_DIR,
        output_dir=ROBOT_DIR / ASSETS_DIR / DECIMATED_DIR,
        robot=robot,
    )
    path = write_decimation_plan(plan)
    total = sum(int(entry["triangles"]) for entry in plan["meshes"])
    print(f"{len(plan['meshes'])} meshes, {total} triangles, recorded in {path}")
    if changed:
        print(f"{len(changed)} meshes differ from the SHA256 the plan held: {changed}")
        print("The plan now records the regenerated files; review the change before committing it.")
        return 1
    print(f"every mesh matches the SHA256 recorded in {PLAN_FILE}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate the twin or the meshes, or with ``--check`` report whether both are current."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--decimate" in args:
        return decimate()
    check = "--check" in args
    target = ROBOT_DIR / TWIN_FILE
    twin = build_visual_twin(
        (ROBOT_DIR / SCENE_FILE).read_text(encoding="utf-8"),
        (ROBOT_DIR / ROBOT_FILE).read_text(encoding="utf-8"),
    )
    if not check:
        target.write_text(twin, encoding="utf-8")
        print(f"wrote {target}")
        return 0
    status = 0
    if target.read_text(encoding="utf-8") == twin:
        print(f"{TWIN_FILE} is current")
    else:
        print(
            f"{TWIN_FILE} is out of date: run `uv run python -m scripts.tools.franka_visual_twin`"
        )
        status = 1
    plan = load_decimation_plan()
    robot = (ROBOT_DIR / ROBOT_FILE).read_text(encoding="utf-8")
    _check_plan_covers(plan, robot)
    output_dir = ROBOT_DIR / ASSETS_DIR / DECIMATED_DIR
    if not output_dir.is_dir():
        print(
            f"{ASSETS_DIR}/{DECIMATED_DIR} is absent: meshes not checked (pull the Franka assets)"
        )
        return status
    mismatches = decimated_mismatches(plan, output_dir=output_dir)
    if mismatches:
        print(f"{len(mismatches)} decimated meshes differ from {PLAN_FILE}: {mismatches}")
        status = 1
    else:
        print(f"{len(plan['meshes'])} decimated meshes match {PLAN_FILE}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
