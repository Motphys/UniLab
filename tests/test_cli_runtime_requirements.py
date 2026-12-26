from __future__ import annotations

import pytest

from unilab import cli


def test_check_runtime_requirements_requires_mujoco_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "find_spec", lambda name: None if name == "mujoco" else object())

    with pytest.raises(SystemExit, match="sim=mujoco requires the MuJoCo extra"):
        cli._check_runtime_requirements("ppo", "mujoco")


def test_check_runtime_requirements_mujoco_needs_mjbatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "find_spec", lambda name: None if name == "mjbatch" else object())

    with pytest.raises(SystemExit, match="sim=mujoco requires the MuJoCo extra"):
        cli._check_runtime_requirements("ppo", "mujoco")


def test_check_runtime_requirements_requires_motrix_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "find_spec", lambda name: None if name == "motrixsim" else object())

    with pytest.raises(SystemExit, match="sim=motrix requires the motrix extra"):
        cli._check_runtime_requirements("sac", "motrix")


def test_check_runtime_requirements_requires_mtxwarp_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "unisim.backend.motrix_gpu.dependencies.motrix_gpu_available", lambda: False
    )

    with pytest.raises(SystemExit, match="sim=mtxwarp requires the mtxwarp extra"):
        cli._check_runtime_requirements("sac", "mtxwarp")


@pytest.mark.parametrize("sim", ["genesis", "newton", "drake", "superdex", "isaacsim", "isaacgym"])
def test_retired_sims_fail_closed(sim: str) -> None:
    with pytest.raises(SystemExit, match=f"sim={sim} is temporarily outside"):
        cli._check_runtime_requirements("sac", sim)


def test_cli_backend_choices_are_tensor_manager_scope() -> None:
    assert cli.SUPPORTED_SIMS == (
        "mujoco",
        "mjwarp",
        "motrix",
        "mtxwarp",
    )
