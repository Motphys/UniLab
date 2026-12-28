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


@pytest.mark.parametrize("sim", ["genesis", "drake", "superdex", "isaacgym", "newton", "isaacsim"])
def test_sac_rejects_unsupported_backends(sim: str) -> None:
    with pytest.raises(SystemExit, match=f"sim={sim} is temporarily outside"):
        cli._check_runtime_requirements("sac", sim)


def test_enjade_requires_both_runtime_and_adapter(monkeypatch) -> None:
    for missing in ("enjade", "unisim.backend.enjade"):
        monkeypatch.setattr(cli, "find_spec", lambda name: None if name == missing else object())
        with pytest.raises(SystemExit, match="EnJade"):
            cli._check_runtime_requirements("ppo", "enjade")


def test_libuipc_requires_cuda_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "find_spec", lambda name: None if name == "uipc" else object())
    with pytest.raises(SystemExit, match="pyuipc SDK"):
        cli._check_runtime_requirements("ppo", "libuipc")


def test_enjade_headless_eval_rejects_rendering(monkeypatch) -> None:
    monkeypatch.setattr(cli, "_check_runtime_requirements", lambda *args: None)
    for mode in ("interactive", "record", "viser"):
        with pytest.raises(SystemExit, match="headless"):
            cli.build_command(
                mode="eval",
                algo="ppo",
                task="franka_grasp_cloth",
                sim="enjade",
                render_mode=mode,
                overrides=[],
            )


def test_cli_backend_choices_are_tensor_manager_scope() -> None:
    assert cli.SUPPORTED_SIMS == (
        "mujoco",
        "mjwarp",
        "motrix",
        "mtxwarp",
        "newton",
        "enjade",
        "libuipc",
        "isaacsim",
    )


@pytest.mark.parametrize("sim", ["newton", "isaacsim"])
def test_fem_ppo_runtime_allows_explicit_backend(monkeypatch, sim: str) -> None:
    monkeypatch.setattr(cli, "find_spec", lambda name: object())
    cli._check_runtime_requirements("ppo", sim)
