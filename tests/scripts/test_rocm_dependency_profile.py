from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]

# Requirements declared as compatible releases: pyproject states the range and
# each lockfile pins the tested version inside it.
_COMPATIBLE_RELEASE_PACKAGES = ("unisim-core", "uniray", "uniraster")


def _dependencies(path: Path) -> dict[str, Requirement]:
    project = tomllib.loads(path.read_text(encoding="utf-8"))
    requirements = (Requirement(value) for value in project["project"]["dependencies"])
    return {requirement.name: requirement for requirement in requirements}


def _project_scripts(path: Path) -> dict[str, str]:
    project = tomllib.loads(path.read_text(encoding="utf-8"))
    return dict(project["project"]["scripts"])


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _specifiers(project: dict, name: str) -> list[SpecifierSet]:
    project_table = project["project"]
    requirements = [Requirement(value) for value in project_table["dependencies"]]
    for extra_requirements in project_table["optional-dependencies"].values():
        requirements.extend(Requirement(value) for value in extra_requirements)
    return [requirement.specifier for requirement in requirements if requirement.name == name]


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


def test_rocm_profile_excludes_retired_extras() -> None:
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        project = _project(path)
        extras = project["project"]["optional-dependencies"]
        for retired in ("genesis", "drake", "newton", "superdex"):
            assert retired not in extras


def test_mjwarp_extra_pins_mujoco_42_line() -> None:
    # mujoco-warp 4.2 pulls mujoco-core only; without an explicit mujoco pin,
    # switching from the newton extra keeps monolithic mujoco 3.11 installed.
    project = _project(ROOT / "pyproject.toml")
    extras = project["project"]["optional-dependencies"]
    assert extras["mujoco"] == ["mujoco~=4.2.0", "mjbatch-uni==0.4.0"]
    assert extras["mjwarp"] == ["mujoco~=4.2.0", "mujoco-warp~=4.2.0", "warp-lang>=1.20"]

    rocm_extras = _project(ROOT / "pyproject.rocm.toml")["project"]["optional-dependencies"]
    assert rocm_extras["mujoco"] == ["mujoco~=4.2.0", "mjbatch-uni==0.4.0"]


def test_mjwarp_extra_conflicts_with_warp_117_profiles() -> None:
    # motrixsim-gpu 1.0.0 (mtxwarp) pins warp-lang==1.17.0 while mujoco-warp 4.2
    # requires warp-lang>=1.20; newton/superdex stay on MuJoCo 3.11.
    project = _project(ROOT / "pyproject.toml")
    conflicts = [
        frozenset(entry["extra"] for entry in pair) for pair in project["tool"]["uv"]["conflicts"]
    ]
    assert frozenset({"mjwarp", "mtxwarp"}) in conflicts


def test_rl_dependency_group_is_default_in_both_profiles() -> None:
    # The `rl` default group keeps the unirl training deps installed on every
    # `uv sync --extra <backend>`, in both the CUDA and ROCm profiles.
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        project = _project(path)
        assert project["dependency-groups"]["rl"] == ["unilab[unirl]"]
        assert project["tool"]["uv"]["default-groups"] == ["dev", "rl"]


def test_ray_optional_dependencies_use_published_packages() -> None:
    default_project = _project(ROOT / "pyproject.toml")
    assert default_project["project"]["optional-dependencies"]["ray"] == ["uniray[warp]~=0.3.0"]

    rocm_project = _project(ROOT / "pyproject.rocm.toml")
    assert "ray" not in rocm_project["project"]["optional-dependencies"]

    for project in (default_project, rocm_project):
        sources = project["tool"]["uv"]["sources"]
        assert "unisim-core" not in sources
        assert "uniray" not in sources


def test_render_optional_dependency_uses_published_packages() -> None:
    # Both profiles ship the batch camera renderer as the same compatible release;
    # on ROCm, uniraster renders through its HIP kernels.
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        project = _project(path)
        assert project["project"]["optional-dependencies"]["render"] == ["uniraster~=0.3.4"]

        sources = project["tool"]["uv"]["sources"]
        assert "unisim-core" not in sources
        assert "uniraster" not in sources


def test_optix_optional_dependency_uses_published_packages() -> None:
    # The OptiX backend of the batch camera renderer is opt-in: an extra of the
    # default profile, on the compatible release of the `render` extra, for the
    # Linux CPython versions that `warp-optix` ships wheels for. The ROCm profile
    # is NVIDIA-free and neither declares it nor locks its runtime.
    default_project = _project(ROOT / "pyproject.toml")
    assert default_project["project"]["optional-dependencies"]["optix"] == [
        "uniraster[optix]~=0.3.4 ; python_version >= '3.12' and sys_platform == 'linux'"
    ]

    rocm_project = _project(ROOT / "pyproject.rocm.toml")
    assert "optix" not in rocm_project["project"]["optional-dependencies"]

    rocm_lock = tomllib.loads((ROOT / "uv.rocm.lock").read_text(encoding="utf-8"))
    assert "warp-optix" not in {package["name"] for package in rocm_lock["package"]}


def test_compatible_release_packages_use_one_range_per_profile() -> None:
    # `~=`, not `==`: a published `unilab` accepts the patch releases of the
    # required line. Where a profile declares the package at all, the base
    # dependency and every extra share one range, so no extra narrows or widens
    # it.
    for path in (ROOT / "pyproject.toml", ROOT / "pyproject.rocm.toml"):
        project = _project(path)

        for name in _COMPATIBLE_RELEASE_PACKAGES:
            specifiers = _specifiers(project, name)

            # unisim-core is a base dependency of both profiles; the plugin
            # packages are extras of the default profile only.
            assert specifiers or name != "unisim-core", (path, name)
            if not specifiers:
                continue
            assert len({str(specifier) for specifier in specifiers}) == 1, (path, name)
            assert {operator.operator for operator in specifiers[0]} == {"~="}, (path, name)


def test_locks_pin_one_version_inside_the_range() -> None:
    # pyproject states the allowed range; each lockfile still pins the tested
    # version, so `uv sync` (UV_FROZEN in CI) installs it unless someone
    # re-locks. The ROCm profile declares uniraster but not uniray, so its lock
    # must not require uniray either.
    for project_path, lock_path in (
        (ROOT / "pyproject.toml", ROOT / "uv.lock"),
        (ROOT / "pyproject.rocm.toml", ROOT / "uv.rocm.lock"),
    ):
        project = _project(project_path)
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        packages = lock["package"]
        root = next(package for package in packages if package["name"] == "unilab")

        for name in _COMPATIBLE_RELEASE_PACKAGES:
            specifiers = _specifiers(project, name)
            locked_ranges = {
                entry["specifier"]
                for entry in root["metadata"]["requires-dist"]
                if entry["name"] == name
            }
            locked_versions = [
                package["version"] for package in packages if package["name"] == name
            ]

            if not specifiers:
                assert not locked_ranges, (lock_path, name)
                continue
            assert locked_ranges == {str(specifiers[0])}, (lock_path, name)
            assert len(locked_versions) == 1, (lock_path, name)
            assert Version(locked_versions[0]) in specifiers[0], (lock_path, name)
