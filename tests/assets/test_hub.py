"""Tests for the asset resolvers (``unilab.assets.hub``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from unilab.assets import ASSETS_ROOT_PATH
from unilab.assets.hub import (
    resolve_motion_files,
    resolve_robot_asset_dir,
    resolve_scene_dir,
)

# ---------------------------------------------------------------------------
# Local-path fast path
# ---------------------------------------------------------------------------


def test_resolve_returns_existing_absolute_path(tmp_path: Path):
    npz = tmp_path / "test.npz"
    np.savez(npz, fps=np.array([30]))
    assert resolve_motion_files(str(npz)) == str(npz)


def test_resolve_returns_list_for_list_input(tmp_path: Path):
    a = tmp_path / "a.npz"
    b = tmp_path / "b.npz"
    np.savez(a, fps=np.array([30]))
    np.savez(b, fps=np.array([30]))
    result = resolve_motion_files([str(a), str(b)])
    assert result == [str(a), str(b)]


# ---------------------------------------------------------------------------
# Missing-file error paths
# ---------------------------------------------------------------------------


def test_resolve_raises_for_absolute_path_outside_assets_root():
    with pytest.raises(FileNotFoundError, match="not under ASSETS_ROOT_PATH"):
        resolve_motion_files("/nonexistent/outside/motion.npz")


def test_resolve_raises_import_error_when_hf_hub_missing():
    """When the file is under ASSETS_ROOT_PATH but missing, and
    huggingface_hub is not installed, a clear ImportError is raised."""
    missing = ASSETS_ROOT_PATH / "motions" / "g1" / "__test_nonexistent__.npz"
    assert not missing.exists()

    with patch.dict("sys.modules", {"huggingface_hub": None}):
        with pytest.raises(ImportError, match="huggingface_hub"):
            resolve_motion_files(str(missing))


# ---------------------------------------------------------------------------
# HF download path (mocked)
# ---------------------------------------------------------------------------


def test_resolve_calls_hf_hub_download_for_missing_file():
    """When a file under ASSETS_ROOT_PATH is missing, the resolver should
    call ``hf_hub_download`` with the correct relative path."""
    missing = ASSETS_ROOT_PATH / "motions" / "g1" / "__test_nonexistent__.npz"
    assert not missing.exists()

    expected_relative = missing.relative_to(ASSETS_ROOT_PATH).as_posix()

    fake_download = MagicMock(return_value=str(missing))
    fake_module = MagicMock()
    fake_module.hf_hub_download = fake_download

    with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
        result = resolve_motion_files(str(missing))

    assert result == str(missing)
    fake_download.assert_called_once_with(
        repo_id="unilabsim/unilab-motions",
        filename=expected_relative,
        repo_type="dataset",
        local_dir=str(ASSETS_ROOT_PATH),
    )


def test_resolve_relative_path_falls_back_to_hf():
    """A relative path that doesn't exist under ASSETS_ROOT_PATH triggers
    an HF download with that relative path as the filename."""
    rel = "motions/g1/__test_nonexistent_rel__.npz"
    local = ASSETS_ROOT_PATH / rel
    assert not local.exists()

    fake_download = MagicMock(return_value=str(local))
    fake_module = MagicMock()
    fake_module.hf_hub_download = fake_download

    with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
        result = resolve_motion_files(rel)

    assert result == str(local)
    fake_download.assert_called_once_with(
        repo_id="unilabsim/unilab-motions",
        filename=rel,
        repo_type="dataset",
        local_dir=str(ASSETS_ROOT_PATH),
    )


def test_resolve_absolute_windows_path_uses_posix_hf_filename():
    missing = ASSETS_ROOT_PATH / "motions" / "g1" / "__test_nonexistent_windows_abs__.npz"
    assert not missing.exists()

    expected_relative = missing.relative_to(ASSETS_ROOT_PATH).as_posix()

    fake_download = MagicMock(return_value=str(missing))
    fake_module = MagicMock()
    fake_module.hf_hub_download = fake_download

    with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
        result = resolve_motion_files(str(missing))

    assert result == str(missing)
    fake_download.assert_called_once_with(
        repo_id="unilabsim/unilab-motions",
        filename=expected_relative,
        repo_type="dataset",
        local_dir=str(ASSETS_ROOT_PATH),
    )


def test_resolve_relative_windows_path_uses_posix_hf_filename():
    rel = r"motions\g1\__test_nonexistent_windows_rel__.npz"
    local = ASSETS_ROOT_PATH / rel
    assert not local.exists()

    fake_download = MagicMock(return_value=str(local))
    fake_module = MagicMock()
    fake_module.hf_hub_download = fake_download

    with patch.dict("sys.modules", {"huggingface_hub": fake_module}):
        result = resolve_motion_files(rel)

    assert result == str(local)
    fake_download.assert_called_once_with(
        repo_id="unilabsim/unilab-motions",
        filename="motions/g1/__test_nonexistent_windows_rel__.npz",
        repo_type="dataset",
        local_dir=str(ASSETS_ROOT_PATH),
    )


# Scene directory resolver
# ---------------------------------------------------------------------------


def test_resolve_scene_dir_returns_immediately_when_marker_exists(tmp_path: Path):
    """When the marker file exists, resolve_scene_dir returns without
    downloading anything."""
    scene_dir = tmp_path / "scenes" / "teaser"
    scene_dir.mkdir(parents=True)
    (scene_dir / "teaser.xml").write_text("<mujoco/>")

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        result = resolve_scene_dir("scenes/teaser")

    assert result == scene_dir


# Markers of the directories the snapshot-download tests resolve.
_MARKERS = {"scenes/teaser": "teaser.xml", "robots/g1/assets": "head_link.STL"}


def _hub_module(snapshot_download: MagicMock) -> MagicMock:
    """A fake ``huggingface_hub`` module with the given ``snapshot_download``."""
    fake_module = MagicMock()
    fake_module.snapshot_download = snapshot_download
    return fake_module


def _snapshot_download_that_writes_the_marker() -> MagicMock:
    """``snapshot_download`` of a hub that holds the directory: it writes the marker file."""

    def download(**kwargs: Any) -> str:
        directory = str(kwargs["allow_patterns"])[: -len("/**")]
        marker = Path(str(kwargs["local_dir"])) / directory / _MARKERS[directory]
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b"")
        return str(kwargs["local_dir"])

    return MagicMock(side_effect=download)


def _snapshot_download_that_writes_nothing() -> MagicMock:
    """``snapshot_download`` for a pattern that matches nothing on the hub: no file, no error."""
    return MagicMock(return_value="")


def test_resolve_scene_dir_calls_snapshot_download_when_missing(tmp_path: Path):
    """The success path: when the marker file is absent, resolve_scene_dir triggers a
    snapshot_download with the correct arguments and returns the directory once the
    download has written the marker."""
    fake_snapshot = _snapshot_download_that_writes_the_marker()

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("sys.modules", {"huggingface_hub": _hub_module(fake_snapshot)}):
            result = resolve_scene_dir("scenes/teaser")

    fake_snapshot.assert_called_once_with(
        repo_id="unilabsim/unilab-scenes",
        repo_type="dataset",
        allow_patterns="scenes/teaser/**",
        local_dir=str(tmp_path),
    )
    assert result == tmp_path / "scenes" / "teaser"
    assert (result / "teaser.xml").is_file()


def test_resolve_scene_dir_fails_closed_when_the_download_writes_nothing(tmp_path: Path):
    """A pattern that matches nothing on the hub downloads no file and raises nothing by
    itself: the resolver then fails, naming the directory, the repository and the scene."""
    fake_snapshot = _snapshot_download_that_writes_nothing()

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("sys.modules", {"huggingface_hub": _hub_module(fake_snapshot)}):
            with pytest.raises(
                FileNotFoundError,
                match=r"'scenes/teaser' of scene 'teaser'.*unilabsim/unilab-scenes.*'teaser\.xml'",
            ):
                resolve_scene_dir("scenes/teaser")

    assert fake_snapshot.call_count == 1
    assert not (tmp_path / "scenes").exists()


def test_resolve_robot_asset_dir_fails_closed_for_a_robot_missing_on_the_hub(tmp_path: Path):
    """The error for a registered robot whose directory is not on the hub names the robot."""
    fake_snapshot = _snapshot_download_that_writes_nothing()

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("sys.modules", {"huggingface_hub": _hub_module(fake_snapshot)}):
            with pytest.raises(
                FileNotFoundError,
                match=r"'robots/franka/assets' of robot 'franka'.*unilabsim/unilab-robots.*'link0\.stl'",
            ):
                resolve_robot_asset_dir("robots/franka/assets", marker="link0.stl")


def test_resolve_scene_dir_fails_closed_after_the_mirror_retry(tmp_path: Path):
    """The marker is checked after the retry through the official endpoint."""
    fake_snapshot = MagicMock(side_effect=[OSError("mirror unreachable"), ""])

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("os.environ", {"HF_ENDPOINT": "https://mirror.example"}):
            with patch.dict("sys.modules", {"huggingface_hub": _hub_module(fake_snapshot)}):
                with pytest.raises(FileNotFoundError, match="still missing its marker file"):
                    resolve_scene_dir("scenes/teaser")

    assert fake_snapshot.call_count == 2
    assert fake_snapshot.call_args.kwargs["allow_patterns"] == "scenes/teaser/**"


def test_resolve_scene_dir_windows_path_uses_posix_hf_pattern(tmp_path: Path):
    fake_snapshot = _snapshot_download_that_writes_the_marker()

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("sys.modules", {"huggingface_hub": _hub_module(fake_snapshot)}):
            result = resolve_scene_dir(r"scenes\teaser")

    fake_snapshot.assert_called_once_with(
        repo_id="unilabsim/unilab-scenes",
        repo_type="dataset",
        allow_patterns="scenes/teaser/**",
        local_dir=str(tmp_path),
    )
    assert result == tmp_path / "scenes" / "teaser"


def test_resolve_scene_dir_raises_import_error_when_hf_hub_missing(tmp_path: Path):
    """When the scene directory is missing and huggingface_hub is not
    installed, a clear ImportError is raised."""
    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("sys.modules", {"huggingface_hub": None}):
            with pytest.raises(ImportError, match="huggingface_hub"):
                resolve_scene_dir("scenes/teaser")


def test_resolve_robot_asset_dir_can_disable_snapshot_progress(tmp_path: Path):
    fake_snapshot = _snapshot_download_that_writes_the_marker()

    with patch("unilab.assets.hub.ASSETS_ROOT_PATH", tmp_path):
        with patch.dict("sys.modules", {"huggingface_hub": _hub_module(fake_snapshot)}):
            result = resolve_robot_asset_dir(
                "robots/g1/assets", marker="head_link.STL", show_progress=False
            )

    fake_snapshot.assert_called_once()
    assert result == tmp_path / "robots" / "g1" / "assets"
    kwargs = fake_snapshot.call_args.kwargs
    assert kwargs["repo_id"] == "unilabsim/unilab-robots"
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["allow_patterns"] == "robots/g1/assets/**"
    assert kwargs["local_dir"] == str(tmp_path)
    tqdm_class = kwargs["tqdm_class"]
    progress = tqdm_class(range(1))
    try:
        assert progress.disable is True
    finally:
        progress.close()


# ---------------------------------------------------------------------------
# Robot asset registry + scene-path resolution
# ---------------------------------------------------------------------------


def test_robot_asset_specs_cover_hf_hosted_robots():
    """Every robot whose binary assets live on HF is registered exactly once."""
    from unilab.assets.hub import ROBOT_ASSET_SPECS

    expected = {
        "franka",
        "g1",
        "go2",
    }
    assert set(ROBOT_ASSET_SPECS) == expected
    for robot, specs in ROBOT_ASSET_SPECS.items():
        assert specs, robot
        for directory, marker, pattern, label in specs:
            assert directory.startswith("robots/")
            assert marker and pattern and label


def test_ensure_robot_assets_resolves_registered_robot(monkeypatch: pytest.MonkeyPatch):
    from unilab.assets import hub

    calls: list[tuple[str, str]] = []

    def fake_resolve(directory: str, *, marker: str) -> Path:
        calls.append((directory, marker))
        return Path(directory)

    monkeypatch.setattr(hub, "resolve_robot_asset_dir", fake_resolve)

    hub.ensure_robot_assets_for_paths(["src/unilab/assets/robots/g1/scene_flat.xml", None, ""])

    assert calls == [
        ("robots/g1/assets", "head_link.STL"),
        ("robots/g1/textures", "floor.png"),
    ]


def test_ensure_robot_assets_handles_absolute_and_windows_paths(
    monkeypatch: pytest.MonkeyPatch,
):
    from unilab.assets import hub

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        hub,
        "resolve_robot_asset_dir",
        lambda directory, *, marker: calls.append((directory, marker)) or Path(directory),
    )

    hub.ensure_robot_assets_for_paths(
        [
            "/home/user/project/src/unilab/assets/robots/go2/go2.xml",
            r"src\unilab\assets\robots\g1\g1.xml",
        ]
    )

    assert calls == [
        ("robots/go2/assets", "base_0.obj"),
        ("robots/g1/assets", "head_link.STL"),
        ("robots/g1/textures", "floor.png"),
    ]


def test_ensure_robot_assets_resolves_the_franka_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Franka task scene and the robot XML share the mesh directories, including the twin's."""
    from unilab.assets import hub

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        hub,
        "resolve_robot_asset_dir",
        lambda directory, *, marker: calls.append((directory, marker)) or Path(directory),
    )

    hub.ensure_robot_assets_for_paths(
        [
            "src/unilab/assets/robots/franka/scene_pick_cube.xml",
            "/repo/src/unilab/assets/robots/franka/franka.xml",
        ]
    )

    assert (
        calls
        == [
            ("robots/franka/assets", "link0.stl"),
            ("robots/franka/assets/decimated", "hand_3.obj"),
        ]
        * 2
    )


def test_ensure_robot_assets_ignores_unknown_robots(monkeypatch: pytest.MonkeyPatch):
    from unilab.assets import hub

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        hub,
        "resolve_robot_asset_dir",
        lambda directory, *, marker: calls.append((directory, marker)) or Path(directory),
    )

    hub.ensure_robot_assets_for_paths(
        [
            "src/unilab/assets/robots/t800/scene_flat.xml",
            "src/unilab/assets/objects/cube.xml",
            "some/other/scene.xml",
        ]
    )

    assert calls == []


def test_create_backend_resolves_robot_assets_before_dispatch(monkeypatch: pytest.MonkeyPatch):
    """create_backend must ensure HF-hosted robot assets before loading XML."""
    import unilab.base.backend_factory as backend_pkg
    from unilab.base.scene import SceneCfg

    seen: list[list[str | None]] = []

    def fake_ensure(paths):
        seen.append(list(paths))

    def fake_unisim_create_backend(*_args, **_kwargs):
        raise RuntimeError("stop-before-xml-load")

    monkeypatch.setattr(backend_pkg, "ensure_robot_assets_for_paths", fake_ensure)
    monkeypatch.setattr(backend_pkg.unisim, "create_backend", fake_unisim_create_backend)

    scene = SceneCfg(
        model_file="src/unilab/assets/robots/g1/scene_flat.xml",
        fragment_files=["src/unilab/assets/robots/g1/locomotion_task.xml"],
    )
    with pytest.raises(RuntimeError, match="stop-before-xml-load"):
        backend_pkg.create_backend("mujoco", scene, 1, 0.02)

    assert seen == [
        [
            "src/unilab/assets/robots/g1/scene_flat.xml",
            None,
            "src/unilab/assets/robots/g1/locomotion_task.xml",
        ]
    ]
