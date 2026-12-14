from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]


def _dependencies(path: Path) -> dict[str, Requirement]:
    project = tomllib.loads(path.read_text(encoding="utf-8"))
    requirements = (Requirement(value) for value in project["project"]["dependencies"])
    return {requirement.name: requirement for requirement in requirements}


def _project_scripts(path: Path) -> dict[str, str]:
    project = tomllib.loads(path.read_text(encoding="utf-8"))
    return dict(project["project"]["scripts"])


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _unisim_core_specifiers(project: dict) -> list[SpecifierSet]:
    project_table = project["project"]
    requirements = [Requirement(value) for value in project_table["dependencies"]]
    for extra_requirements in project_table["optional-dependencies"].values():
        requirements.extend(Requirement(value) for value in extra_requirements)
    return [
        requirement.specifier for requirement in requirements if requirement.name == "unisim-core"
    ]


def test_rocm_profile_preserves_non_substituted_runtime_dependencies() -> None:
    default_dependencies = _dependencies(ROOT / "pyproject.toml")
    rocm_dependencies = _dependencies(ROOT / "pyproject.rocm.toml")

    # The ROCm profile may replace constraints and package sources, but every
    # default runtime dependency must remain present by name.
    missing = set(default_dependencies) - set(rocm_dependencies)

    assert not missing
    assert "prettytable" in rocm_dependencies
    assert "numba" not in default_dependencies
    assert "numba" not in rocm_dependencies


def test_rocm_profile_preserves_project_scripts() -> None:
    default_scripts = _project_scripts(ROOT / "pyproject.toml")
    rocm_scripts = _project_scripts(ROOT / "pyproject.rocm.toml")

    assert rocm_scripts == default_scripts
    assert rocm_scripts["uni-cumps"] == "unilab.training.cuda_mps_cli:main"


def test_rocm_lock_contains_profile_runtime_dependencies() -> None:
    lock = tomllib.loads((ROOT / "uv.rocm.lock").read_text(encoding="utf-8"))
    packages = {package["name"] for package in lock["package"]}
    root = next(package for package in lock["package"] if package["name"] == "unilab")
    root_dependencies = {dependency["name"] for dependency in root["dependencies"]}

    assert "prettytable" in packages
    assert "prettytable" in root_dependencies
    assert "numba" not in root_dependencies


def test_rocm_profile_publishes_genesis_extra() -> None:
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        project = _project(path)
        extras = project["project"]["optional-dependencies"]
        assert extras["genesis"] == ["genesis-world==1.3.3"]


def test_rl_dependency_group_is_default_in_both_profiles() -> None:
    # The `rl` default group keeps the unirl training deps installed on every
    # `uv sync --extra <backend>`, in both the CUDA and ROCm profiles.
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        project = _project(path)
        assert project["dependency-groups"]["rl"] == ["unilab[unirl]"]
        assert project["tool"]["uv"]["default-groups"] == ["dev", "rl"]


def test_ray_optional_dependencies_use_published_packages() -> None:
    default_project = _project(ROOT / "pyproject.toml")
    assert default_project["project"]["optional-dependencies"]["ray"] == ["uniray[warp]==0.2.0"]

    rocm_project = _project(ROOT / "pyproject.rocm.toml")
    assert "ray" not in rocm_project["project"]["optional-dependencies"]

    for project in (default_project, rocm_project):
        sources = project["tool"]["uv"]["sources"]
        assert "unisim-core" not in sources
        assert "uniray" not in sources


def test_render_optional_dependency_uses_published_packages() -> None:
    default_project = _project(ROOT / "pyproject.toml")
    assert default_project["project"]["optional-dependencies"]["render"] == ["uniraster==0.1.1"]

    rocm_project = _project(ROOT / "pyproject.rocm.toml")
    assert "render" not in rocm_project["project"]["optional-dependencies"]

    for project in (default_project, rocm_project):
        sources = project["tool"]["uv"]["sources"]
        assert "unisim-core" not in sources
        assert "uniraster" not in sources


def test_unisim_core_uses_one_compatible_release_range_in_both_profiles() -> None:
    # `~=`, not `==`: a published `unilab` accepts the patch releases of the
    # required unisim-core line. The base dependency and every extra share one
    # range, so no extra narrows or widens it.
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        specifiers = _unisim_core_specifiers(_project(path))

        assert specifiers, path
        assert {str(specifier) for specifier in specifiers} == {str(specifiers[0])}
        assert {operator.operator for operator in specifiers[0]} == {"~="}


def test_locks_pin_one_unisim_core_version_inside_the_range() -> None:
    # pyproject states the allowed range; each lockfile still pins the tested
    # version, so `uv sync` (UV_FROZEN in CI) installs it unless someone
    # re-locks.
    for project_path, lock_path in (
        (ROOT / "pyproject.toml", ROOT / "uv.lock"),
        (ROOT / "pyproject.rocm.toml", ROOT / "uv.rocm.lock"),
    ):
        specifier = _unisim_core_specifiers(_project(project_path))[0]
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        root = next(package for package in lock["package"] if package["name"] == "unilab")
        locked_ranges = {
            entry["specifier"]
            for entry in root["metadata"]["requires-dist"]
            if entry["name"] == "unisim-core"
        }
        locked_versions = [
            package["version"] for package in lock["package"] if package["name"] == "unisim-core"
        ]

        assert locked_ranges == {str(specifier)}, lock_path
        assert len(locked_versions) == 1, lock_path
        assert Version(locked_versions[0]) in specifier, lock_path
