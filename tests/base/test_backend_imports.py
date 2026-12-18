from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from importlib.metadata import distribution
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MATERIALIZER_CONSUMERS = (
    "src/unilab/base/config_adapter.py",
    "src/unilab/scripts/train_rsl_rl.py",
)


def test_unisim_dependency_uses_an_approved_source() -> None:
    direct_url = distribution("unisim-core").read_text("direct_url.json")
    if direct_url is None:
        # Published package registry install.
        return
    # The only approved non-registry source is the local editable sibling
    # checkout (#2363 established the coordinated-development pattern; #2410
    # develops against the plain sibling checkout that `third-party/unisim`
    # symlinks to, on its own feature branch).
    metadata = json.loads(direct_url)
    url = metadata.get("url", "")
    assert isinstance(url, str) and url.startswith("file://"), (
        "UniSim must resolve from the published registry or a file:// source"
    )
    dir_info = metadata.get("dir_info")
    assert isinstance(dir_info, dict) and dir_info.get("editable") is True, (
        "UniSim local validation must use an editable sibling checkout"
    )
    source = Path(url.removeprefix("file://")).resolve()
    expected_sources = (
        (_REPO_ROOT.parent / "unisim").resolve(),
        (_REPO_ROOT.parent / "UniTac" / "third_party" / "unisim").resolve(),
    )
    assert source in expected_sources, (
        "UniSim editable source must be the sibling checkout or the UniTac submodule at "
        f"{expected_sources}, got {source}"
    )
    assert (source / "src" / "unisim").is_dir(), f"UniSim checkout is incomplete: {source}"


def test_materializer_consumers_use_unisim_owner_module() -> None:
    offenders: list[str] = []
    for relative_path in _MATERIALIZER_CONSUMERS:
        path = _REPO_ROOT / relative_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "materialize_scene_visual_override" for alias in node.names)
        ]
        if len(imports) != 1 or imports[0].module != "unisim.backend.mujoco.xml":
            modules = [node.module for node in imports]
            offenders.append(f"{relative_path}: {modules}")

    assert offenders == []


def test_mujoco_backend_import_path_does_not_eagerly_import_motrix() -> None:
    code = textwrap.dedent(
        """
        import importlib.util
        import sys

        from unilab.base.backend_factory import create_backend
        from unisim.backend.mujoco.xml import (
            create_discardvisual_xml,
            materialize_scene_visual_override,
        )

        assert create_backend is not None
        assert materialize_scene_visual_override is not None
        assert create_discardvisual_xml is not None

        print("mujoco_runtime", "mujoco" in sys.modules)
        print("mujoco_backend", "unisim.backend.mujoco.backend" in sys.modules)

        try:
            import unisim.backend.mujoco.backend
        except ImportError:
            print("mujoco_backend skipped")
        else:
            print("mujoco_backend imported")

        print("motrix_backend", "unisim.backend.motrix.backend" in sys.modules)
        print("motrixsim", "motrixsim" in sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Motphys profiler initialized" not in result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert lines[:2] == ["mujoco_runtime False", "mujoco_backend False"]
    assert lines[2] in {"mujoco_backend imported", "mujoco_backend skipped"}
    assert lines[3:] == ["motrix_backend False", "motrixsim False"]


def test_motrix_backend_import_path_does_not_eagerly_import_mujoco() -> None:
    code = textwrap.dedent(
        """
        import importlib.util
        import sys

        from unilab.base.backend_factory import create_backend
        from unisim.backend.motrix.scene import (
            materialize_hfield_attached_scene,
            materialize_scene,
        )

        assert create_backend is not None
        assert materialize_scene is not None
        assert materialize_hfield_attached_scene is not None

        if importlib.util.find_spec("motrixsim") is not None:
            import unisim.backend.motrix.backend
            print("motrix_backend imported")
        else:
            print("motrix_backend skipped")

        print("mujoco_backend", "unisim.backend.mujoco.backend" in sys.modules)
        print("mujoco", "mujoco" in sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )

    lines = result.stdout.splitlines()
    assert lines[0] in {"motrix_backend imported", "motrix_backend skipped"}
    assert lines[1:] == ["mujoco_backend False", "mujoco False"]
