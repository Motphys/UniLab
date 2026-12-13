"""Generate the render-only visual twin of the Franka pick-cube scene.

The camera-image observation of ``franka_pick_cube_vision`` renders about 135k
triangles per arm, far more than a 64x64 view resolves. The twin
``scene_pick_cube_visual.xml`` is the physics scene with its robot include
inlined and the visual geoms pointed at decimated meshes under
``assets/decimated/`` (about 20k triangles per arm). A task selects it through
``env.scene.visual_model_file``: the mjwarp backend renders the camera image and
the offline video from the twin and keeps stepping ``scene.model_file``.
Collision geoms keep their original meshes.

Usage::

    uv run python -m scripts.tools.franka_visual_twin [--check]

The twin is rewritten from the current scene and robot files. With ``--check``
the command exits with status 1 when the committed twin is out of date.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_DIR = ROOT / "src/unilab/assets/robots/franka"
SCENE_FILE = "scene_pick_cube.xml"
ROBOT_FILE = "franka.xml"
TWIN_FILE = "scene_pick_cube_visual.xml"
DECIMATED_DIR = "decimated"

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


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate the twin, or with ``--check`` report whether it is current."""
    check = "--check" in (sys.argv[1:] if argv is None else argv)
    target = ROBOT_DIR / TWIN_FILE
    twin = build_visual_twin(
        (ROBOT_DIR / SCENE_FILE).read_text(encoding="utf-8"),
        (ROBOT_DIR / ROBOT_FILE).read_text(encoding="utf-8"),
    )
    if check:
        if target.read_text(encoding="utf-8") == twin:
            print(f"{TWIN_FILE} is current")
            return 0
        print(
            f"{TWIN_FILE} is out of date: run `uv run python -m scripts.tools.franka_visual_twin`"
        )
        return 1
    target.write_text(twin, encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
