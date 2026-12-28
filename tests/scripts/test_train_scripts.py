"""Tests for script entry-point utilities (pure functions and Hydra config defaults).

Coverage targets:
  - train_offpolicy.py: Hydra defaults, default_device(), resolve_checkpoint_path()
  - play_interactive.py: resolve_checkpoint()                       (skipped if mujoco absent)
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from unisim.backend.motrix.playback import run_motrix_playback

_SCRIPTS_DIR = Path(__file__).parent.parent.parent / "scripts"
_PACKAGE_SCRIPTS_DIR = Path(__file__).parent.parent.parent / "src" / "unilab" / "scripts"
_CONF_DIR = Path(__file__).parent.parent.parent / "src" / "unilab" / "conf"
_SRC_DIR = Path(__file__).parent.parent.parent / "src"

# CPU-bound on the single-core CI runner; kept in the slow lane (make test-slow).
pytestmark = pytest.mark.slow


def _normalize_overrides(overrides: list[str] | None, *, offpolicy: bool = False) -> list[str]:
    normalized: list[str] = []
    task_selected = False

    for override in overrides or []:
        if override.startswith("task="):
            task_selected = True
        normalized.append(override)

    if not task_selected:
        if offpolicy:
            normalized.append("task=g1_walk_flat/mujoco")
        else:
            normalized.append("task=go2_joystick_flat/mujoco")
    return normalized


def _load_script(name: str) -> Any:
    """Load a scripts/<name>.py as a fresh module (no __init__ required).

    Packaged entrypoints live in ``src/unilab/scripts``; the remaining
    development scripts stay in the top-level ``scripts`` directory.
    """
    for base in (_PACKAGE_SCRIPTS_DIR, _SCRIPTS_DIR):
        path = base / f"{name}.py"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"No script named {name}.py in packaged or top-level scripts")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_analyze_offpolicy_trace_reports_training_e2e(tmp_path, capsys):
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"name": "learner/wait_for_data", "ph": "X", "ts": 0.0, "dur": 10.0},
                    {"name": "learner/wait_for_data", "ph": "X", "ts": 1000.0, "dur": 10.0},
                    {"name": "learner/training_e2e", "ph": "X", "ts": 0.0, "dur": 2500.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    mod = _load_script("analyze_offpolicy_trace")

    mod.analyze_training_e2e(trace_path)

    out = capsys.readouterr().out
    assert "training_e2e: n=1 mean=2.500ms" in out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

try:
    import mujoco  # noqa: F401

    _HAS_MUJOCO = True
except ImportError:
    _HAS_MUJOCO = False

# ---------------------------------------------------------------------------
# train_sac.py / train_flashsac.py — Hydra config defaults
# (composed from the per-algo trees conf/sac, conf/flashsac)
# ---------------------------------------------------------------------------


def _offpolicy_cfg(overrides=None, *, algo: str = "sac"):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(_CONF_DIR / algo), version_base="1.3"):
        return compose(
            "config",
            overrides=_normalize_overrides(overrides, offpolicy=True),
            return_hydra_config=True,
        )


def _ppo_cfg(overrides=None):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(_CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=_normalize_overrides(overrides))


def _appo_cfg(overrides=None):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(_CONF_DIR / "appo"), version_base="1.3"):
        return compose("config", overrides=_normalize_overrides(overrides))


def _train_rsl_rl(monkeypatch: pytest.MonkeyPatch):
    import types

    for module_name in list(sys.modules):
        if module_name == "unilab" or module_name.startswith("unilab."):
            monkeypatch.delitem(sys.modules, module_name, raising=False)

    runners_mod = cast(Any, types.ModuleType("rsl_rl.runners"))
    runners_mod.OnPolicyRunner = object
    rsl_pkg = cast(Any, types.ModuleType("rsl_rl"))
    rsl_pkg.runners = runners_mod
    monkeypatch.setitem(sys.modules, "rsl_rl", rsl_pkg)
    monkeypatch.setitem(sys.modules, "rsl_rl.runners", runners_mod)
    return _load_script("train_rsl_rl")


def _stub_image_obs_models(mod, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stubbed `rsl_rl` package has no `models` module for the lazy resolver.

    The script holds its own reference to the resolver, and `play_ppo` reaches
    it through the playback session factory, which imports it lazily from the
    owner module; both are replaced.
    """

    def resolve(_cfg) -> types.SimpleNamespace:
        return types.SimpleNamespace(actor=False, critic=False)

    monkeypatch.setattr(mod, "resolve_image_obs_models", resolve)
    owner = sys.modules["unilab.rl.adapters.rsl_rl.vec_env"]
    monkeypatch.setattr(owner, "resolve_image_obs_models", resolve)


def _train_appo():
    return _load_script("train_appo")


def test_offpolicy_hydra_default_algo():
    cfg = _offpolicy_cfg()
    assert cfg.algo.algo == "sac"


def test_appo_runner_kwargs_forward_algorithm_seed():
    mod = _train_appo()
    cfg = _appo_cfg(["algo.seed=37"])
    rl_cfg = OmegaConf.to_container(cfg.algo, resolve=True)

    kwargs = mod.build_appo_runner_kwargs(
        cfg,
        env_cfg_override={"reward_config": {}},
        collector_device="cpu",
        rl_cfg=cast(dict[str, Any], rl_cfg),
    )

    assert kwargs["seed"] == 37


def test_appo_runner_kwargs_default_load_run_does_not_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _train_appo()
    cfg = _appo_cfg(["task=g1_walk_flat/mujoco", "algo.load_run=-1"])

    def fail_resolve(*args, **kwargs):
        del args, kwargs
        raise AssertionError("training default load_run=-1 must not request resume")

    monkeypatch.setattr(mod.checkpoint_utils, "resolve_checkpoint_path", fail_resolve)

    kwargs = mod.build_appo_runner_kwargs(
        cfg,
        env_cfg_override={"reward_config": {}},
        collector_device="cpu",
    )

    assert "resume_path" not in kwargs


def test_appo_runner_kwargs_explicit_load_run_sets_resume_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mod = _train_appo()
    cfg = _appo_cfg(["task=g1_walk_flat/mujoco", "algo.load_run=run1"])
    log_root = tmp_path / "logs" / "appo"
    run_dir = log_root / cfg.training.task_name / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "model_3.pt").write_bytes(b"")
    (run_dir / "model_9.pt").write_bytes(b"")
    monkeypatch.setattr(mod, "get_log_root", lambda *_args, **_kwargs: log_root)

    kwargs = mod.build_appo_runner_kwargs(
        cfg,
        env_cfg_override={"reward_config": {}},
        collector_device="cpu",
    )

    assert kwargs["resume_path"] == str(run_dir / "model_9.pt")


def test_appo_runner_kwargs_missing_explicit_load_run_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mod = _train_appo()
    cfg = _appo_cfg(["task=g1_walk_flat/mujoco", "algo.load_run=missing_run"])
    monkeypatch.setattr(mod, "get_log_root", lambda *_args, **_kwargs: tmp_path / "logs" / "appo")

    with pytest.raises(FileNotFoundError, match="missing_run"):
        mod.build_appo_runner_kwargs(
            cfg,
            env_cfg_override={"reward_config": {}},
            collector_device="cpu",
        )


def test_offpolicy_hydra_default_task():
    cfg = _offpolicy_cfg()
    assert cfg.training.task_name == "G1WalkFlat"


def test_offpolicy_hydra_default_logger():
    cfg = _offpolicy_cfg()
    assert cfg.training.logger == "tensorboard"


def test_offpolicy_hydra_default_wandb_fields():
    cfg = _offpolicy_cfg()
    assert cfg.training.wandb_project == "unilab"
    assert cfg.training.wandb_entity is None
    assert cfg.training.wandb_group is None
    assert cfg.training.wandb_job_type is None
    assert cfg.training.wandb_name is None
    assert cfg.training.wandb_tags == []
    assert cfg.training.wandb_notes is None
    assert cfg.training.wandb_mode is None


def test_offpolicy_hydra_default_sim_backend():
    cfg = _offpolicy_cfg()
    assert cfg.training.sim_backend == "mujoco"


@pytest.mark.parametrize("algo", ["sac", "flashsac", "ppo", "appo"])
def test_hydra_default_collector_tensor_device_is_auto(algo: str):
    if algo in {"sac", "flashsac"}:
        cfg = _offpolicy_cfg(algo=algo)
    elif algo == "ppo":
        cfg = _ppo_cfg()
    else:
        cfg = _appo_cfg()

    assert cfg.training.collector_tensor_device == "auto"


@pytest.mark.parametrize(
    "removed_override",
    [
        "+training.sim_carrier_device=cpu",
        "+training.inference_transport=cpu",
    ],
)
def test_removed_training_device_key_hydra_override_fails_closed(removed_override: str) -> None:
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco", removed_override])

    with pytest.raises(ValueError, match=r"training\.\w+ was removed"):
        _offpolicy().build_offpolicy_env_cfg_override("sac", cfg)


def test_collector_tensor_device_hydra_override_routes_to_env_cfg_override(monkeypatch) -> None:
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco", "training.collector_tensor_device=cpu"])
    offpolicy_mod = _offpolicy()
    # Pin a CPU learner so the routing assertion is machine-independent: with a
    # CUDA learner the same request fails closed per issue #2483.
    monkeypatch.setattr(offpolicy_mod, "rank_local_cuda_device", lambda rank: None)
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cpu", raising=False)

    override = offpolicy_mod.build_offpolicy_env_cfg_override("sac", cfg)

    assert override is not None
    assert override["collector_tensor_device"] == "cpu"


def test_ppo_hydra_default_wandb_fields():
    cfg = _ppo_cfg()
    assert cfg.training.wandb_project == "unilab"
    assert cfg.training.wandb_entity is None
    assert cfg.training.wandb_group is None
    assert cfg.training.wandb_job_type is None
    assert cfg.training.wandb_name is None
    assert cfg.training.wandb_tags == []
    assert cfg.training.wandb_notes is None
    assert cfg.training.wandb_mode is None


def test_offpolicy_hydra_default_play_flags():
    cfg = _offpolicy_cfg()
    assert cfg.training.play_only is False
    assert cfg.training.no_play is False
    assert cfg.training.export_onnx is True
    assert cfg.algo.load_run == "-1"


def test_offpolicy_hydra_default_trace_flags():
    cfg = _offpolicy_cfg()
    assert cfg.training.trace_enabled is False
    assert cfg.training.trace_output_dir is None
    assert cfg.training.trace_thread_time is False
    assert cfg.training.trace_cuda_events is True
    assert cfg.training.nvtx_profile_ranges is False
    assert "verbose_metrics" not in cfg.training
    assert "replay_pipeline" not in cfg.training
    assert "replay_h2d_submitter" not in cfg.training


def test_offpolicy_hydra_default_torch_thread_budget():
    cfg = _offpolicy_cfg()
    assert cfg.training.torch_threads.enabled is True
    assert cfg.training.torch_threads.learner_num_threads == "auto"
    assert cfg.training.torch_threads.collector_num_threads == "auto"
    assert cfg.training.torch_threads.learner_num_interop_threads == 1
    assert cfg.training.torch_threads.collector_num_interop_threads == 1
    assert cfg.training.torch_threads.compile_threads == "auto"
    assert cfg.training.torch_threads.set_env_vars is True


def test_offpolicy_g1_walk_flat_env_cfg_override_has_rewards_and_events():
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"])

    env_cfg_override = _offpolicy().build_offpolicy_env_cfg_override("sac", cfg)

    assert env_cfg_override["rewards"]["tracking_lin_vel"]["weight"] == pytest.approx(2.0)


@pytest.mark.parametrize(("visible", "ppo_device"), [(None, "cuda:2"), ("2", "cuda:0")])
def test_host_bridge_env_overrides_auto_follow_automatic_learner_cuda(
    monkeypatch, visible, ppo_device
):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    offpolicy_cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"])
    ppo_cfg = _ppo_cfg(["task=g1_walk_flat/mujoco", "training.device=cuda:2"])
    ppo_mod = _train_rsl_rl(monkeypatch)
    offpolicy_mod = _offpolicy()

    monkeypatch.setattr(offpolicy_mod, "rank_local_cuda_device", lambda rank: "cuda:2")
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cuda:2", raising=False)

    offpolicy_override = offpolicy_mod.build_offpolicy_env_cfg_override("sac", offpolicy_cfg)
    ppo_override = ppo_mod.build_ppo_env_cfg_override(ppo_cfg)

    assert offpolicy_override is not None
    assert offpolicy_override["collector_tensor_device"] == "cuda:2"
    assert ppo_override["collector_tensor_device"] == ppo_device


def test_host_bridge_env_overrides_explicit_cpu_carrier_with_cuda_learner_fails_closed(
    monkeypatch,
):
    """Issue #2483: explicit CPU carrier + CUDA learner fails closed by default."""
    offpolicy_cfg = _offpolicy_cfg(
        ["task=g1_walk_flat/mujoco", "training.collector_tensor_device=cpu"]
    )
    ppo_cfg = _ppo_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.device=cuda:2",
            "training.collector_tensor_device=cpu",
        ]
    )
    ppo_mod = _train_rsl_rl(monkeypatch)
    offpolicy_mod = _offpolicy()

    monkeypatch.setattr(offpolicy_mod, "rank_local_cuda_device", lambda rank: "cuda:2")
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cuda:2", raising=False)
    monkeypatch.delenv("UNILAB_ALLOW_CUDA_LEARNER_CPU_CARRIER", raising=False)

    with pytest.raises(ValueError, match="collector_tensor_device=cpu with CUDA learner"):
        offpolicy_mod.build_offpolicy_env_cfg_override("sac", offpolicy_cfg)
    with pytest.raises(ValueError, match="collector_tensor_device=cpu with CUDA learner"):
        ppo_mod.build_ppo_env_cfg_override(ppo_cfg)


def test_host_bridge_env_overrides_explicit_cpu_carrier_opt_in_still_wins(monkeypatch):
    """The #2483 attribution-baseline opt-in retains explicit CPU carriers."""
    offpolicy_cfg = _offpolicy_cfg(
        ["task=g1_walk_flat/mujoco", "training.collector_tensor_device=cpu"]
    )
    ppo_cfg = _ppo_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.device=cuda:2",
            "training.collector_tensor_device=cpu",
        ]
    )
    ppo_mod = _train_rsl_rl(monkeypatch)
    offpolicy_mod = _offpolicy()

    monkeypatch.setattr(offpolicy_mod, "rank_local_cuda_device", lambda rank: "cuda:2")
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cuda:2", raising=False)
    monkeypatch.setenv("UNILAB_ALLOW_CUDA_LEARNER_CPU_CARRIER", "1")

    offpolicy_override = offpolicy_mod.build_offpolicy_env_cfg_override("sac", offpolicy_cfg)
    ppo_override = ppo_mod.build_ppo_env_cfg_override(ppo_cfg)

    assert offpolicy_override is not None
    assert offpolicy_override["collector_tensor_device"] == "cpu"
    assert ppo_override["collector_tensor_device"] == "cpu"


def test_host_bridge_env_overrides_route_explicit_collector_tensor_device(monkeypatch):
    offpolicy_cfg = _offpolicy_cfg(
        ["task=g1_walk_flat/mujoco", "training.collector_tensor_device=cuda"]
    )
    ppo_cfg = _ppo_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.device=cuda:2",
            "training.collector_tensor_device=cuda",
        ]
    )
    ppo_mod = _train_rsl_rl(monkeypatch)
    offpolicy_mod = _offpolicy()

    monkeypatch.setattr(offpolicy_mod, "rank_local_cuda_device", lambda rank: "cuda:2")
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cuda:2", raising=False)

    offpolicy_override = offpolicy_mod.build_offpolicy_env_cfg_override("sac", offpolicy_cfg)
    ppo_override = ppo_mod.build_ppo_env_cfg_override(ppo_cfg)

    assert offpolicy_override is not None
    assert offpolicy_override["collector_tensor_device"] == "cuda"
    assert ppo_override["collector_tensor_device"] == "cuda"


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("mujoco", "cpu"),
        ("motrix", "cpu"),
        ("mjwarp", None),
        ("mtxwarp", None),
    ],
)
def test_recorded_collector_tensor_device_covers_every_host_bridge_backend(backend, expected):
    """run_config.json records the resolved carrier for every HOST_BRIDGE backend."""
    from unilab.training.tensor_runtime import resolve_recorded_collector_tensor_device

    assert (
        resolve_recorded_collector_tensor_device(backend, {"collector_tensor_device": "cpu"})
        == expected
    )
    assert resolve_recorded_collector_tensor_device(backend, None) == expected


@pytest.mark.parametrize(
    ("algo", "task", "field", "expected"),
    [
        ("flashsac", "g1_motion_tracking/mtxwarp", "mtxwarp_device", "cuda:0"),
    ],
)
def test_offpolicy_backend_env_follows_rank_local_cuda_visibility(
    monkeypatch: pytest.MonkeyPatch, algo: str, task: str, field: str, expected: str
) -> None:
    """Single-entry CVD owns the rank namespace."""

    mod = _offpolicy()
    cfg = _offpolicy_cfg([f"task={task}"], algo=algo)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-rank-local")
    monkeypatch.delenv("UNILAB_DP_RANK", raising=False)
    monkeypatch.delenv("UNILAB_DP_WORLD_SIZE", raising=False)

    override = mod.build_offpolicy_env_cfg_override(algo, cfg)

    assert override is not None
    assert override[field] == expected


@pytest.mark.parametrize(
    ("task_overrides", "field", "expected"),
    [
        (["task=g1_walk_flat/mjwarp", "training.sim_backend=mtxwarp"], "mtxwarp_device", "cuda:0"),
    ],
)
def test_ppo_gpu_backend_env_uses_torchrun_local_rank(
    monkeypatch: pytest.MonkeyPatch, task_overrides: list[str], field: str, expected: str
) -> None:
    """PPO workers use the rank-local ordinal after torchrun remaps visibility."""

    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(task_overrides)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-rank-local")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")

    override = mod.build_ppo_env_cfg_override(cfg)

    assert override[field] == expected


def test_ppo_multi_rank_routes_one_cpu_partition_to_the_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=go2_joystick_flat/mujoco"])
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(
        mod,
        "resolve_collector_cpu_ids",
        lambda world_size, rank, cpu_count, explicit=None: [8, 24],
    )

    override = mod.build_ppo_env_cfg_override(cfg)

    assert override["cpu_ids"] == [8, 24]


@pytest.mark.parametrize(
    "builder", ["build_ppo_env_cfg_override", "build_ppo_play_env_cfg_override"]
)
def test_ppo_routes_the_bound_device_once(monkeypatch, builder):
    mod = _train_rsl_rl(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cfg = _ppo_cfg(["task=soft_gripper_lift/libuipc", "training.device=null"])
    monkeypatch.setattr(mod, "get_default_device", lambda: "cuda:1")
    route = MagicMock(wraps=mod.apply_env_device_overrides)
    monkeypatch.setattr(mod, "apply_env_device_overrides", route)
    build = getattr(mod, builder)
    for requested, ordinal in ((None, 1), ("cuda:2", 2)):
        route.reset_mock()
        result = build(cfg, learner_device=requested)
        route.assert_called_once()
        assert route.call_args.kwargs["learner_device"] == f"cuda:{ordinal}"
        assert result["libuipc_device_id"] == ordinal


def test_ppo_task_go2_training_defaults():
    cfg = _ppo_cfg(["task=go2_joystick_flat/mujoco"])

    assert cfg.algo.num_envs == 1024
    assert cfg.reward.tracking_lin_vel.weight == pytest.approx(1.0)
    assert cfg.reward.tracking_ang_vel.weight == pytest.approx(0.2)
    assert cfg.reward.lin_vel_z.weight == pytest.approx(-5.0)
    assert cfg.reward.ang_vel_xy.weight == pytest.approx(-0.1)
    assert cfg.algo.actor.obs_normalization is True
    assert cfg.algo.critic.obs_normalization is True
    assert cfg.algo.obs_groups.actor == ["actor"]
    assert cfg.algo.obs_groups.critic == ["critic"]
    assert cfg.algo.actor.distribution_cfg.init_std == pytest.approx(0.5)
    assert cfg.algo.algorithm.learning_rate == pytest.approx(3.0e-4)
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(1.0e-3)


@pytest.mark.parametrize("std_type", ["scalar", "log"])
@pytest.mark.parametrize("state_dependent", [False, True])
def test_rsl_action_std_logging_patch_delegates_with_detached_clone(
    std_type: str,
    state_dependent: bool,
):
    import torch
    from rsl_rl.modules.distribution import (
        GaussianDistribution,
        HeteroscedasticGaussianDistribution,
    )

    from unilab.training.experiment import patch_rsl_rl_action_std_logging

    captured: dict[str, Any] = {}
    if state_dependent:
        expected = torch.tensor([[0.25, 0.5], [0.4, 0.9]], requires_grad=True)
        distribution = HeteroscedasticGaussianDistribution(output_dim=2, std_type=std_type)
        std_head = expected if std_type == "scalar" else torch.log(expected)
        distribution.update(torch.stack((torch.zeros_like(expected), std_head), dim=-2))
        assert not hasattr(distribution, "std_param")
        assert not hasattr(distribution, "log_std_param")
    else:
        expected = torch.full((2, 2), 0.5)
        distribution = GaussianDistribution(output_dim=2, init_std=0.5, std_type=std_type)
        distribution.update(torch.zeros_like(expected))

    class Logger:
        def log(self, *args, **kwargs):
            captured["call"] = (args, kwargs)
            return "logged"

    runner = types.SimpleNamespace(
        logger=Logger(),
        alg=types.SimpleNamespace(
            get_policy=lambda: types.SimpleNamespace(distribution=distribution)
        ),
    )

    patch_rsl_rl_action_std_logging(runner)
    result = runner.logger.log("payload", iteration=3)

    assert result == "logged"
    args, kwargs = captured["call"]
    assert args == ("payload",)
    assert kwargs["iteration"] == 3
    action_std = kwargs["action_std"]
    torch.testing.assert_close(action_std, expected)
    assert action_std.requires_grad is False
    assert action_std.data_ptr() != expected.data_ptr()


def _build_rsl_lifecycle_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    learn_exception: Exception | None,
    *,
    run_complete: bool = False,
    close_exception: Exception | None = None,
    play_only: bool = False,
    render_mode: str = "record",
) -> tuple[Any, Any, dict[str, Any], Exception | None]:
    mod = _train_rsl_rl(monkeypatch)
    if run_complete:
        assert learn_exception is None
        learn_exception = mod.RunComplete(
            reason="target_reached",
            summary={"collected_rows": 12, "status": "payload_must_not_override"},
        )
    cfg = _ppo_cfg(
        [
            "task=g1_walk_flat/mujoco",
            f"training.log_dir={tmp_path}",
            "training.logger=none",
            "training.nan_guard.enabled=false",
            "training.no_play=false",
            f"training.play_render_mode={render_mode}",
            f"training.play_only={str(play_only).lower()}",
        ]
    )
    captured: dict[str, Any] = {
        "env_create": 0,
        "env_close": 0,
        "distributed": [],
        "summaries": [],
        "tracker_finish": 0,
        "playback": 0,
    }

    class FakeEnv:
        num_envs = 1
        play_capabilities = types.SimpleNamespace(supports_physics_state_playback=False)

        def get_backend_runtime_diagnostics(self) -> dict[str, Any]:
            return {
                "available": True,
                "backend_type": "mjwarp",
                "diagnostics": {
                    "cuda_graph": {
                        "requested": True,
                        "enabled": True,
                        "disable_reason": None,
                    }
                },
            }

        def close(self) -> None:
            captured["env_close"] += 1
            if close_exception is not None:
                raise close_exception

    class FakeWrapper:
        def __init__(self, env: Any, device: str, **kwargs: Any) -> None:
            del env, device, kwargs

    class FakeRunner:
        logger = types.SimpleNamespace(
            tot_timesteps=0,
            tot_time=0.0,
            rewbuffer=[],
            lenbuffer=[],
        )
        current_learning_iteration = 3

        def __init__(self, wrapped_env: Any, train_cfg: dict[str, Any], log_dir: str, device: str):
            del wrapped_env, train_cfg, log_dir, device

        def learn(self, **kwargs: Any) -> None:
            del kwargs
            if learn_exception is not None:
                raise learn_exception
            self.logger.tot_timesteps = 8
            self.logger.tot_time = 2.0

    class FakeTracker:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def start(self) -> None:
            captured["tracker_start"] = True

        def update_summary(self, summary: dict[str, Any]) -> None:
            captured["summaries"].append(summary)

        def finish(self) -> None:
            captured["tracker_finish"] += 1

        def log_video(self, path: str | None) -> None:
            captured["video"] = path

    monkeypatch.setattr(mod, "current_torch_distributed_rank", lambda: 0)
    monkeypatch.setattr(mod, "current_torch_distributed_local_rank", lambda: 0)
    monkeypatch.setattr(mod, "current_torch_distributed_world_size", lambda: 1)
    monkeypatch.setattr(mod, "ensure_registries", lambda: None)
    monkeypatch.setattr(mod, "apply_rsl_rl_rank_seed", lambda _cfg, _rank: 0)
    monkeypatch.setattr(mod, "apply_configured_training_seed", lambda *args, **kwargs: {})
    monkeypatch.setattr(mod, "build_ppo_env_cfg_override", lambda _cfg, *, learner_device: {})
    monkeypatch.setattr(mod, "get_default_device", lambda: "cpu")
    monkeypatch.setattr(mod, "resolve_rsl_rl_device", lambda **kwargs: "cpu")
    monkeypatch.setattr(mod, "resolve_run_log_dir", lambda _cfg, world_size: str(tmp_path))
    monkeypatch.setattr(mod, "ExperimentTracker", FakeTracker)

    def create_env(*args: Any, **kwargs: Any) -> FakeEnv:
        del args, kwargs
        captured["env_create"] += 1
        return FakeEnv()

    monkeypatch.setattr(mod, "create_env", create_env)
    monkeypatch.setattr(mod, "algo_config_dict", lambda _cfg: {})
    _stub_image_obs_models(mod, monkeypatch)
    monkeypatch.setattr(mod, "RslRlVecEnvAdapter", FakeWrapper)
    monkeypatch.setattr(mod, "patch_rsl_rl_resume_state", lambda: None)
    monkeypatch.setattr(mod, "OnPolicyRunner", FakeRunner)
    monkeypatch.setattr(mod, "patch_rsl_rl_action_std_logging", lambda _runner: None)
    monkeypatch.setattr(
        mod,
        "finish_rsl_rl_distributed",
        lambda *, training_succeeded: captured["distributed"].append(training_succeeded),
    )

    def playback(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        captured["playback"] += 1

    monkeypatch.setattr(mod, "play_ppo", playback)
    return mod, cfg, captured, learn_exception


def test_train_rsl_rl_run_complete_closes_resources_and_skips_playback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod, cfg, captured, _ = _build_rsl_lifecycle_case(
        monkeypatch,
        tmp_path,
        None,
        run_complete=True,
    )

    assert mod.main.__wrapped__(cfg) is None
    assert captured["env_close"] == 1
    assert captured["distributed"] == [True]
    assert captured["tracker_finish"] == 1
    assert captured["playback"] == 0
    assert captured["summaries"] == [
        {
            "collected_rows": 12,
            "status": "collection_completed",
            "completion_reason": "target_reached",
        }
    ]


def test_train_rsl_rl_success_keeps_playback_and_single_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod, cfg, captured, raised = _build_rsl_lifecycle_case(monkeypatch, tmp_path, None)

    assert raised is None
    assert mod.main.__wrapped__(cfg) is None
    assert captured["env_close"] == 1
    assert captured["distributed"] == [True]
    assert captured["tracker_finish"] == 1
    assert captured["playback"] == 1
    assert captured["summaries"][0]["status"] == "completed"
    assert captured["summaries"][0]["run_env_steps"] == 8
    assert captured["summaries"][0]["backend_diagnostics"]["diagnostics"]["cuda_graph"] == {
        "requested": True,
        "enabled": True,
        "disable_reason": None,
    }


def test_train_rsl_rl_runtime_error_propagates_after_single_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sentinel = RuntimeError("runner failed")
    mod, cfg, captured, raised = _build_rsl_lifecycle_case(monkeypatch, tmp_path, sentinel)

    with pytest.raises(RuntimeError) as caught:
        mod.main(cfg)

    assert caught.value is raised is sentinel
    assert captured["env_close"] == 1
    assert captured["distributed"] == [False]
    assert captured["tracker_finish"] == 1
    assert captured["playback"] == 0
    assert captured["summaries"] == []


def test_train_rsl_rl_run_complete_close_error_is_not_misclassified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sentinel = RuntimeError("close failed")
    mod, cfg, captured, _ = _build_rsl_lifecycle_case(
        monkeypatch,
        tmp_path,
        None,
        run_complete=True,
        close_exception=sentinel,
    )

    with pytest.raises(RuntimeError) as caught:
        mod.main(cfg)

    assert caught.value is sentinel
    assert captured["env_close"] == 1
    assert captured["distributed"] == [False]
    assert captured["tracker_finish"] == 1
    assert captured["playback"] == 0
    assert captured["summaries"] == []


def test_train_rsl_rl_play_only_keeps_single_cleanup_and_runs_playback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod, cfg, captured, raised = _build_rsl_lifecycle_case(
        monkeypatch,
        tmp_path,
        None,
        play_only=True,
    )

    assert raised is None
    assert mod.main.__wrapped__(cfg) is None
    assert captured["env_create"] == 0
    assert captured["env_close"] == 0
    assert captured["distributed"] == [False]
    assert captured["tracker_finish"] == 0
    assert captured["playback"] == 1
    assert captured["summaries"] == []


@pytest.mark.parametrize(("play_only", "expected"), [(True, 1), (False, 0)])
def test_train_rsl_rl_render_mode_none_reaches_playback_only_for_eval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, play_only: bool, expected: int
) -> None:
    """The entry routes `eval --render-mode none` to its render-free rollout; `train` skips it."""
    mod, cfg, captured, _ = _build_rsl_lifecycle_case(
        monkeypatch, tmp_path, None, play_only=play_only, render_mode="none"
    )

    assert mod.main.__wrapped__(cfg) is None
    assert captured["playback"] == expected


@pytest.mark.parametrize(
    "override",
    [
        "+env.grasp_collection_target=1",
        "+training.stop_on_success={success_metric: floor_start_success}",
    ],
)
def test_train_rsl_rl_run_completion_rule_rejects_multi_rank_before_launch(
    monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=g1_walk_flat/mujoco", override])
    monkeypatch.setattr(mod, "current_torch_distributed_rank", lambda: 0)
    monkeypatch.setattr(mod, "current_torch_distributed_local_rank", lambda: 0)
    monkeypatch.setattr(mod, "current_torch_distributed_world_size", lambda: 2)
    monkeypatch.setattr(
        mod,
        "launch_torchrun_workers",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must fail before launch")),
    )
    monkeypatch.setattr(
        mod,
        "ensure_registries",
        lambda: (_ for _ in ()).throw(AssertionError("must fail before env construction")),
    )
    with pytest.raises(ValueError, match="multi-rank completion"):
        mod.main(cfg)


def test_ppo_cli_algo_override_wins_over_base(
    monkeypatch: pytest.MonkeyPatch,
):
    """CLI override takes precedence over base task algo values via Hydra compose."""
    cfg = _ppo_cfg(["task=g1_walk_flat/mujoco", "algo.max_iterations=1"])

    assert cfg.algo.max_iterations == 1
    # Other base values remain intact.
    assert cfg.algo.actor.obs_normalization is False


def test_g1_motion_tracking_ppo_prefers_backend_specific_reward(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=g1_motion_tracking/mujoco"])

    assert cfg.reward.motion_body_pos.weight == pytest.approx(1.0)
    cfg.reward.motion_body_pos.weight = 1.25

    env_cfg_override = mod.build_ppo_env_cfg_override(cfg)

    assert env_cfg_override["rewards"]["motion_body_pos"]["weight"] == pytest.approx(1.25)


def test_build_ppo_play_env_cfg_override_applies_g1_motion_tracking_play_profile(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=g1_motion_tracking/mujoco", "training.play_only=true"])
    assert cfg.training.play_env_num == 16

    monkeypatch.setattr(
        mod,
        "materialize_scene_visual_override",
        lambda *_args, **_kwargs: pytest.fail("manager scene must not be replaced"),
    )

    env_cfg_override = mod.build_ppo_play_env_cfg_override(cfg)

    assert env_cfg_override["render_spacing"] == pytest.approx(2.0)
    assert env_cfg_override["scene"]["model_file"].endswith("robots/g1/scene_flat.xml")
    assert "robot" in env_cfg_override["scene"]["entities"]
    assert env_cfg_override["rewards"]["motion_body_pos"]["weight"] == pytest.approx(1.0)


def test_build_ppo_play_env_cfg_override_respects_cli_play_env_override(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(
        [
            "task=g1_motion_tracking/mujoco",
            "training.play_only=true",
            "training.play_env_num=32",
        ]
    )
    assert cfg.training.play_env_num == 32
    monkeypatch.setattr(
        mod,
        "materialize_scene_visual_override",
        lambda source_model_file, **kwargs: "/tmp/g1_motion_tracking_play_scene.xml",
    )

    env_cfg_override = mod.build_ppo_play_env_cfg_override(cfg)

    assert cfg.training.play_env_num == 32
    assert env_cfg_override["render_spacing"] == pytest.approx(2.0)


def test_build_ppo_play_env_cfg_override_keeps_task_owned_manager_scene(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=g1_motion_tracking/mujoco", "training.play_only=true"])
    monkeypatch.setattr(
        mod,
        "materialize_scene_visual_override",
        lambda *_args, **_kwargs: pytest.fail("manager scene must not be replaced"),
    )

    env_cfg_override = mod.build_ppo_play_env_cfg_override(cfg)

    assert env_cfg_override["scene"]["entities"]["robot"]["root_body_name"] == "pelvis"
    assert env_cfg_override["scene"]["entities"]["robot"]["joint_names"]


def test_native_viewer_playback_uses_render_spacing_and_offset_mode():
    import torch
    from tensordict import TensorDict

    class FakePolicy:
        def __call__(self, obs):
            batch = obs.batch_size[0]
            return torch.zeros((batch, 3), dtype=torch.float32)

    class FakeBackend:
        def __init__(self):
            self.init_renderer_calls = []
            self.render_calls = 0

        def bind_renderer(self, spacing=1.0, offset_mode="grid"):
            self.init_renderer_calls.append((spacing, offset_mode))

        def render(self):
            self.render_calls += 1

    class FakeEnv:
        def __init__(self):
            self._renderer = FakeBackend()
            self.cfg = type("Cfg", (), {"render_spacing": 2.5, "render_offset_mode": "zero"})()

        def init_play_renderer(self, render_spacing=None, render_offset_mode=None):
            offset_mode = "grid" if render_offset_mode is None else render_offset_mode
            if render_spacing is None:
                self._renderer.bind_renderer(offset_mode=offset_mode)
            else:
                self._renderer.bind_renderer(render_spacing, offset_mode=offset_mode)

        def run_playback(self, **kwargs):
            kwargs.pop("frame_state_getter", None)
            kwargs.setdefault("output_video", None)
            kwargs.setdefault("camera_kwargs", None)
            return run_motrix_playback(
                backend=self._renderer,
                env=self,
                headless=False if kwargs.get("headless") is None else bool(kwargs["headless"]),
                record_video=(
                    bool(kwargs["record_video"])
                    if kwargs.get("record_video") is not None
                    else kwargs.get("output_video") is not None
                ),
                **{k: v for k, v in kwargs.items() if k not in {"headless", "record_video"}},
            )

    class FakeWrapper:
        def __init__(self):
            self.env = FakeEnv()
            self.reset_calls = 0
            self.step_calls = 0

        def reset(self):
            self.reset_calls += 1
            return TensorDict({"policy": torch.ones((2, 5), dtype=torch.float32)}, batch_size=2), {}

        def step(self, actions):
            self.step_calls += 1
            return (
                TensorDict({"policy": torch.ones((2, 5), dtype=torch.float32)}, batch_size=2),
                torch.zeros((2,), dtype=torch.float32),
                torch.zeros((2,), dtype=torch.bool),
                {},
            )

    wrapped_env = FakeWrapper()
    policy = FakePolicy()

    wrapped_env.env.run_playback(
        render_spacing=2.5,
        render_offset_mode="zero",
        num_steps=3,
        initialize=lambda: wrapped_env.reset()[0],
        step=lambda obs: wrapped_env.step(policy(obs))[0],
    )

    assert wrapped_env.reset_calls == 1
    assert wrapped_env.step_calls == 3
    assert wrapped_env.env._renderer.init_renderer_calls == [(2.5, "zero")]
    assert wrapped_env.env._renderer.render_calls == 3


def test_g1_motion_tracking_appo_reward_extraction_prefers_backend_specific_reward():
    from unilab.base.config_adapter import EnvConfigAdapter

    cfg = _appo_cfg(["task=g1_motion_tracking/mujoco"])

    assert cfg.reward.motion_body_pos.weight == pytest.approx(1.0)
    cfg.reward.motion_body_pos.weight = 1.5

    env_cfg_override = EnvConfigAdapter(cfg, root_dir=_SRC_DIR.parent).build_task_env_cfg_override()

    assert env_cfg_override["rewards"]["motion_body_pos"]["weight"] == pytest.approx(1.5)


def test_g1_motion_tracking_ppo_task_exposes_final_reward():
    cfg = _ppo_cfg(["task=g1_motion_tracking/mujoco"])

    assert cfg.reward.motion_body_pos.weight == pytest.approx(1.0)


def test_g1_motion_tracking_appo_task_exposes_final_reward():
    cfg = _appo_cfg(["task=g1_motion_tracking/mujoco"])

    assert cfg.reward.motion_body_pos.weight == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# train_appo.py — runner / play helpers
# ---------------------------------------------------------------------------


def test_build_appo_runner_kwargs_forwards_sim_backend():
    mod = _train_appo()
    cfg = _appo_cfg(["task=g1_motion_tracking/mujoco"])

    runner_kwargs = mod.build_appo_runner_kwargs(
        cfg,
        env_cfg_override={"rewards": {}},
        collector_device="cpu",
    )

    assert runner_kwargs["env_name"] == "G1MotionTracking"
    assert runner_kwargs["sim_backend"] == "mujoco"
    assert runner_kwargs["collector_device"] == "cpu"
    assert runner_kwargs["num_envs"] == cfg.algo.num_envs
    assert runner_kwargs["steps_per_env"] == cfg.algo.steps_per_env
    assert "num_workers" not in runner_kwargs
    assert "num_collectors" not in runner_kwargs
    assert runner_kwargs["env_cfg_overrides"]["rewards"] == {}


def test_appo_host_bridge_carriers_follow_collector_tensor_device_auto(monkeypatch):
    mod = _train_appo()
    cfg = _appo_cfg(["task=g1_motion_tracking/mujoco"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    auto = mod.build_appo_runner_kwargs(cfg, env_cfg_override={}, collector_device=None)
    assert "collector_tensor_device" not in auto["env_cfg_overrides"]

    cpu_learner_cfg = _appo_cfg(["task=g1_motion_tracking/mujoco", "training.device=cpu"])
    collector_cpu = mod.build_appo_runner_kwargs(
        cpu_learner_cfg,
        env_cfg_override={},
        collector_device="cpu",
    )
    assert collector_cpu["env_cfg_overrides"]["collector_tensor_device"] == "cpu"

    collector_cuda = mod.build_appo_runner_kwargs(
        cfg,
        env_cfg_override={},
        collector_device="cuda:1",
    )
    assert collector_cuda["env_cfg_overrides"]["collector_tensor_device"] == "cuda:1"

    explicit_cuda_cfg = _appo_cfg(
        ["task=g1_motion_tracking/mujoco", "training.collector_tensor_device=cuda"]
    )
    explicit_cuda = mod.build_appo_runner_kwargs(
        explicit_cuda_cfg,
        env_cfg_override={},
        collector_device="cuda:1",
    )
    assert explicit_cuda["env_cfg_overrides"]["collector_tensor_device"] == "cuda"


def test_native_viewer_playback_runs_without_physics_state():
    class FakeActor:
        def __call__(self, td):
            batch = td.batch_size[0]
            assert td["policy"].device.type == "cpu"
            return torch.zeros((batch, 3), dtype=torch.float32)

    class FakeBackend:
        def __init__(self):
            self.init_renderer_calls = 0
            self.render_calls = 0

        def bind_renderer(self, spacing=1.0, offset_mode="grid", **kwargs):
            del spacing, offset_mode, kwargs
            self.init_renderer_calls += 1

        def render(self):
            self.render_calls += 1

    class FakeState:
        def __init__(self):
            self.obs = {"obs": torch.ones((2, 5), dtype=torch.float32)}

    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.state = None
            self._renderer = FakeBackend()
            self.init_state_calls = 0
            self.reset_calls = 0
            self.step_calls = 0

        def init_state(self):
            self.init_state_calls += 1
            self.state = object()

        def reset(self, env_ids):
            self.reset_calls += 1
            assert env_ids.shape == (2,)
            assert env_ids.dtype == torch.int64
            assert env_ids.device == self.device
            assert env_ids.tolist() == [0, 1]
            return {"obs": torch.ones((2, 5), dtype=torch.float32, device=self.device)}, {}

        def step(self, actions):
            self.step_calls += 1
            assert actions.shape == (2, 3)
            assert actions.dtype == torch.float32
            assert actions.device == self.device
            return FakeState()

        def init_play_renderer(self, render_spacing=None, render_offset_mode=None):
            del render_spacing, render_offset_mode
            self._renderer.bind_renderer()

        def run_playback(self, **kwargs):
            kwargs.pop("frame_state_getter", None)
            kwargs.setdefault("output_video", None)
            kwargs.setdefault("render_spacing", None)
            kwargs.setdefault("render_offset_mode", None)
            kwargs.setdefault("camera_kwargs", None)
            return run_motrix_playback(
                backend=self._renderer,
                env=self,
                headless=False if kwargs.get("headless") is None else bool(kwargs["headless"]),
                record_video=(
                    bool(kwargs["record_video"])
                    if kwargs.get("record_video") is not None
                    else kwargs.get("output_video") is not None
                ),
                **{k: v for k, v in kwargs.items() if k not in {"headless", "record_video"}},
            )

    env = FakeEnv()
    actor = FakeActor()

    def _reset_obs() -> torch.Tensor:
        obs = env.reset(torch.arange(2, dtype=torch.int64, device=env.device))[0]["obs"]
        assert isinstance(obs, torch.Tensor)
        return obs

    def _step(obs: torch.Tensor) -> torch.Tensor:
        from tensordict import TensorDict

        assert isinstance(obs, torch.Tensor)
        action = actor(
            TensorDict(
                {"policy": obs.to(device="cpu", dtype=torch.float32)},
                batch_size=2,
            )
        ).to(device=env.device, dtype=torch.float32)
        return env.step(action.contiguous()).obs["obs"]

    if env.state is None:
        env.init_state()

    env.run_playback(num_steps=3, initialize=_reset_obs, step=_step)

    assert env.init_state_calls == 1
    assert env.reset_calls == 1
    assert env.step_calls == 3
    assert env._renderer.init_renderer_calls == 1
    assert env._renderer.render_calls == 3


def test_resolve_checkpoint_path_prefers_latest_model_in_explicit_dir(tmp_path):
    mod = _train_appo()
    run_dir = tmp_path / "logs" / "appo" / "MyTask" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "model_1.pt").write_bytes(b"")
    (run_dir / "model_7.pt").write_bytes(b"")

    checkpoint_path, checkpoint_dir = mod.checkpoint_utils.resolve_checkpoint_path(
        tmp_path / "logs" / "appo" / "MyTask",
        str(run_dir),
    )

    assert checkpoint_path is not None
    assert checkpoint_path.name == "model_7.pt"
    assert checkpoint_dir == run_dir


# ---------------------------------------------------------------------------
# train_offpolicy.py — default_device()
# ---------------------------------------------------------------------------


def _offpolicy():
    return _load_script("train_offpolicy")


def test_offpolicy_parent_visibility_infers_world_size(monkeypatch: pytest.MonkeyPatch):
    mod = _offpolicy()
    monkeypatch.delenv("UNILAB_DP_RANK", raising=False)
    monkeypatch.delenv("UNILAB_DP_WORLD_SIZE", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,MIG-b,2")

    assert mod._requested_dp_world_size() == 3


def test_offpolicy_parent_visibility_preserves_rank_zero_slice(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _offpolicy()
    monkeypatch.setenv("UNILAB_DP_RANK", "0")
    monkeypatch.setenv("UNILAB_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")

    mod._prepare_rank_zero_dp_visibility(2)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"
    assert mod._DP_PARENT_VISIBLE_ENTRIES == ("GPU-a", "GPU-b")


def test_offpolicy_dp_launch_rejects_more_ranks_than_visible_gpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import torch

    mod = _offpolicy()
    cfg = _offpolicy_cfg([f"training.log_dir={tmp_path}"])
    monkeypatch.setattr(mod, "enable_faulthandler", lambda: None)
    monkeypatch.setattr(mod, "current_dp_rank", lambda: 0)
    monkeypatch.setattr(mod, "current_dp_world_size", lambda: 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        mod,
        "ensure_registries",
        lambda: (_ for _ in ()).throw(AssertionError("must fail before registry bootstrap")),
    )

    with pytest.raises(RuntimeError, match="only 1 CUDA device\\(s\\) are visible"):
        mod.main(cfg)


def test_offpolicy_supervisor_constructor_sees_parent_mask(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _offpolicy()
    monkeypatch.setenv("UNILAB_DP_RANK", "0")
    monkeypatch.setenv("UNILAB_DP_WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    mod._DP_PARENT_VISIBLE_ENTRIES = ("GPU-a", "GPU-b")
    observed: list[str] = []

    class Supervisor:
        def __init__(self, *, world_size: int, log_dir: str):
            observed.extend((str(world_size), log_dir, os.environ["CUDA_VISIBLE_DEVICES"]))

    monkeypatch.setattr(mod, "DpRankSupervisor", Supervisor)
    mod._build_dp_rank_supervisor(2, "/tmp/unilab-dp")

    assert observed == ["2", "/tmp/unilab-dp", "GPU-a,GPU-b"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"


def test_offpolicy_mps_request_normalizes_index_visibility(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _offpolicy()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(
        mod,
        "resolve_mps_visibility_entries",
        lambda entries: tuple(f"GPU-{entry}" for entry in entries),
    )

    mod._normalize_mps_cuda_visibility("mps")

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-0,GPU-1"


def test_offpolicy_unconfigured_sharing_keeps_index_visibility(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _offpolicy()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    def forbidden(entries):
        raise AssertionError(f"unexpected resolve for entries: {entries}")

    monkeypatch.setattr(mod, "resolve_mps_visibility_entries", forbidden)
    mod._normalize_mps_cuda_visibility(None)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_offpolicy_mps_request_keeps_uuid_visibility(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _offpolicy()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")

    mod._normalize_mps_cuda_visibility("mps")

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a,GPU-b"


def test_offpolicy_default_device_preferred_cpu():
    mock_torch = MagicMock()
    assert _offpolicy().default_device(mock_torch, preferred="cpu") == "cpu"


def test_offpolicy_default_device_preferred_cuda():
    mock_torch = MagicMock()
    assert _offpolicy().default_device(mock_torch, preferred="cuda") == "cuda"


def test_offpolicy_default_device_cuda_available():
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    assert _offpolicy().default_device(mock_torch) == "cuda"


def test_offpolicy_default_device_mps_fallback():
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.xpu.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    assert _offpolicy().default_device(mock_torch) == "mps"


def test_offpolicy_default_device_xpu_before_mps():
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.xpu.is_available.return_value = True
    mock_torch.backends.mps.is_available.return_value = True
    assert _offpolicy().default_device(mock_torch) == "xpu"


def test_offpolicy_default_device_cpu_fallback():
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.xpu.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    assert _offpolicy().default_device(mock_torch) == "cpu"


def test_offpolicy_enable_faulthandler_respects_disable_env(monkeypatch: pytest.MonkeyPatch):
    mod = _offpolicy()
    fake_faulthandler = types.SimpleNamespace(
        is_enabled=lambda: False,
        enable=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "faulthandler", fake_faulthandler)
    monkeypatch.setenv("UNILAB_FAULTHANDLER", "0")

    mod.enable_faulthandler()

    fake_faulthandler.enable.assert_not_called()


def test_offpolicy_enable_faulthandler_default_enables(monkeypatch: pytest.MonkeyPatch):
    mod = _offpolicy()
    fake_faulthandler = types.SimpleNamespace(
        is_enabled=lambda: False,
        enable=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "faulthandler", fake_faulthandler)
    monkeypatch.delenv("UNILAB_FAULTHANDLER", raising=False)

    mod.enable_faulthandler()

    fake_faulthandler.enable.assert_called_once_with(all_threads=True)


def test_offpolicy_build_failure_summary_preserves_failed_status():
    mod = _offpolicy()
    exc = RuntimeError("collector died")

    summary = mod.build_failure_summary(exc, {"status": "collector_died", "total_env_steps": 12})

    assert summary["status"] == "collector_died"
    assert summary["total_env_steps"] == 12
    assert summary["error_type"] == "RuntimeError"
    assert summary["error"] == "collector died"


def test_offpolicy_build_run_dir_name_uses_timestamp_and_backend():
    from unilab.training import build_run_dir_name

    assert build_run_dir_name("2026-06-22_22-31-24", "mujoco") == ("2026-06-22_22-31-24_mujoco")
    assert (
        build_run_dir_name("2026-06-22_22-31-24", "mujoco", world_size=2)
        == "2026-06-22_22-31-24_mujoco_gpux2"
    )


def test_offpolicy_main_failure_summary_and_skips_playback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _offpolicy()
    cfg = _offpolicy_cfg(
        [
            f"training.log_dir={tmp_path}",
            "training.no_play=false",
            "training.play_render_mode=record",
        ]
    )
    captured: dict[str, Any] = {"summaries": []}

    class FakeTracker:
        def __init__(self, **kwargs):
            captured["tracker_kwargs"] = kwargs

        def start(self):
            captured["tracker_started"] = True

        def update_summary(self, summary):
            captured["summaries"].append(summary)

        def log_video(self, path):
            captured["video"] = path

        def finish(self):
            captured["tracker_finished"] = True

    class FakeRunner:
        last_run_summary = {"status": "collector_died", "total_env_steps": 12}

        def learn(self, **kwargs):
            del kwargs
            raise RuntimeError("collector died")

        def close(self):
            captured["runner_closed"] = True

    monkeypatch.setattr(mod, "enable_faulthandler", lambda: None)
    monkeypatch.setattr(mod, "ensure_registries", lambda: None)
    monkeypatch.setattr(mod, "apply_configured_training_seed", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        mod, "assert_offpolicy_task_choice_matches_algo", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(mod, "ExperimentTracker", FakeTracker)
    monkeypatch.setattr(mod, "build_runner", lambda algo_name, cfg, log_dir=None: FakeRunner())
    monkeypatch.setattr(
        mod,
        "play_offpolicy",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("playback must not run after training failure")
        ),
    )

    with pytest.raises(RuntimeError, match="collector died"):
        mod.main(cfg)

    assert captured["tracker_started"] is True
    assert captured["tracker_finished"] is True
    assert captured["runner_closed"] is True
    assert len(captured["summaries"]) == 1
    failure_summary = captured["summaries"][0]
    assert failure_summary["status"] == "collector_died"
    assert failure_summary["total_env_steps"] == 12
    assert failure_summary["error_type"] == "RuntimeError"
    assert failure_summary["error"] == "collector died"
    assert "video" not in captured


# ---------------------------------------------------------------------------
# train_offpolicy.py — checkpoint resolution (unilab.utils.checkpoint)
# ---------------------------------------------------------------------------


def test_resolve_checkpoint_no_base_dir(tmp_path):
    """load_run='-1' with no log directory → (None, None)."""
    path, path_dir = _offpolicy().resolve_checkpoint_path(
        tmp_path / "logs" / "sac" / "MyTask", "-1"
    )
    assert path is None
    assert path_dir is None


def test_resolve_checkpoint_explicit_existing_file(tmp_path):
    """load_run = absolute path to existing .pt → returns that path."""
    model_file = tmp_path / "model_100.pt"
    model_file.write_bytes(b"")
    path, path_dir = _offpolicy().resolve_checkpoint_path(
        tmp_path / "logs" / "sac" / "MyTask", str(model_file)
    )
    assert path == model_file
    assert path_dir == tmp_path


def test_resolve_checkpoint_latest_picks_highest_iter(tmp_path):
    """load_run='-1' picks model with numerically highest iteration."""
    task_dir = tmp_path / "logs" / "sac" / "MyTask" / "run1"
    task_dir.mkdir(parents=True)
    (task_dir / "model_10.pt").write_bytes(b"")
    (task_dir / "model_50.pt").write_bytes(b"")
    (task_dir / "model_100.pt").write_bytes(b"")

    path, path_dir = _offpolicy().resolve_checkpoint_path(
        tmp_path / "logs" / "sac" / "MyTask", "-1"
    )
    assert path is not None
    assert "model_100.pt" in str(path)


def test_resolve_checkpoint_accepts_integer_latest_run(tmp_path):
    """load_run=-1 from Hydra CLI picks the latest model."""
    task_dir = tmp_path / "logs" / "sac" / "MyTask" / "run1"
    task_dir.mkdir(parents=True)
    (task_dir / "model_10.pt").write_bytes(b"")
    (task_dir / "model_50.pt").write_bytes(b"")

    path, path_dir = _offpolicy().resolve_checkpoint_path(tmp_path / "logs" / "sac" / "MyTask", -1)

    assert path is not None
    assert "model_50.pt" in str(path)
    assert path_dir == task_dir


def test_resolve_checkpoint_explicit_run_name(tmp_path):
    """load_run = run-directory name under the log root."""
    task_dir = tmp_path / "logs" / "sac" / "MyTask" / "myrun"
    task_dir.mkdir(parents=True)
    (task_dir / "model_5.pt").write_bytes(b"")

    path, path_dir = _offpolicy().resolve_checkpoint_path(
        tmp_path / "logs" / "sac" / "MyTask", "myrun"
    )
    assert path is not None
    assert "model_5.pt" in str(path)
    assert path_dir == task_dir


def test_resolve_checkpoint_nonexistent_explicit_path(tmp_path):
    """load_run points to a path that doesn't exist → (None, None)."""
    path, path_dir = _offpolicy().resolve_checkpoint_path(
        tmp_path / "logs" / "sac" / "MyTask", "/nonexistent/model.pt"
    )
    assert path is None
    assert path_dir is None


def test_resolve_checkpoint_empty_run_dir(tmp_path):
    """Run directory exists but has no model_*.pt → no checkpoint path."""
    task_dir = tmp_path / "logs" / "sac" / "MyTask" / "run1"
    task_dir.mkdir(parents=True)

    path, path_dir = _offpolicy().resolve_checkpoint_path(
        tmp_path / "logs" / "sac" / "MyTask", "-1"
    )
    assert path is None


def test_offpolicy_resolve_play_obs_dims_ignore_critic():
    from unilab.visualization.interactive_playback import resolve_play_obs_dims

    obs_dim = resolve_play_obs_dims({"obs": 98, "critic": 101})[0]

    assert obs_dim == 98


def test_offpolicy_extract_play_obs_uses_obs_group_only():
    from unilab.visualization.interactive_playback import extract_play_obs

    obs = {
        "obs": torch.ones((2, 98), dtype=torch.float32),
        "critic": torch.full((2, 101), 2.0, dtype=torch.float32),
    }

    play_obs = extract_play_obs(obs)

    assert play_obs.shape == (2, 98)
    assert torch.allclose(play_obs, torch.ones_like(play_obs))


def test_offpolicy_play_actor_spec_keeps_standard_sac_and_flashsac():
    from unilab.visualization.interactive_playback import resolve_play_actor_spec

    sac_cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"])
    flashsac_cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"], algo="flashsac")

    sac_algo_type, sac_kwargs = resolve_play_actor_spec(
        "sac",
        sac_cfg,
        obs_dim=98,
        critic_obs_dim=101,
    )
    flash_algo_type, flash_kwargs = resolve_play_actor_spec(
        "flashsac",
        flashsac_cfg,
        obs_dim=98,
        critic_obs_dim=101,
    )

    assert (sac_algo_type, sac_kwargs) == ("sac", {})
    assert (flash_algo_type, flash_kwargs) == ("flashsac", {})


def test_offpolicy_build_play_actor_preserves_flashsac_model_kwargs(
    monkeypatch: pytest.MonkeyPatch,
):
    import unilab.rl.algos.common.actor_factory as actor_factory
    import unilab.rl.algos.common.normalization as normalization
    from unilab.visualization.interactive_playback import build_play_actor

    captured: dict[str, Any] = {}

    class FakeActor:
        def eval(self):
            captured["actor_eval"] = True

    class FakeNormalizer:
        def __init__(self, *args, **kwargs):
            captured["normalizer_init"] = (args, kwargs)

    def fake_build_actor(*args, **kwargs):
        captured["actor_init"] = (args, kwargs)
        return FakeActor()

    monkeypatch.setattr(actor_factory, "build_actor", fake_build_actor)
    monkeypatch.setattr(normalization, "EmpiricalNormalization", FakeNormalizer)
    cfg = _offpolicy_cfg(["algo.obs_normalization=true"], algo="flashsac")

    actor, normalizer, actor_algo_type, actor_kwargs = build_play_actor(
        "flashsac",
        cfg,
        obs_dim=98,
        critic_obs_dim=101,
        action_dim=12,
        device="cpu",
    )

    assert isinstance(actor, FakeActor)
    assert isinstance(normalizer, FakeNormalizer)
    assert (actor_algo_type, actor_kwargs) == ("flashsac", {})
    args, kwargs = captured["actor_init"]
    assert args == (
        "flashsac",
        98,
        12,
        cfg.algo.actor_hidden_dim,
        cfg.algo.use_layer_norm,
        "cpu",
    )
    assert kwargs == {
        "actor_num_blocks": cfg.algo.algo_params.actor_num_blocks,
        "actor_noise_zeta_mu": cfg.algo.algo_params.actor_noise_zeta_mu,
        "actor_noise_zeta_max": cfg.algo.algo_params.actor_noise_zeta_max,
    }
    assert captured["normalizer_init"] == ((), {"shape": 98, "device": "cpu"})
    assert captured["actor_eval"] is True


@pytest.mark.parametrize("algo_name", ["sac", "flashsac"])
def test_offpolicy_load_play_actor_keeps_sac_state_dict_strict(algo_name: str):
    from unilab.visualization.interactive_playback import load_play_actor

    captured: dict[str, Any] = {}

    class FakeActor:
        def load_state_dict(self, state_dict):
            captured["state_dict"] = state_dict

    actor_state = {"weight": object()}
    load_play_actor(algo_name, FakeActor(), None, {"actor": actor_state})

    assert captured["state_dict"] is actor_state


def test_play_offpolicy_can_skip_onnx_export_and_still_record_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import torch

    mod = _offpolicy()
    cfg = _offpolicy_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.export_onnx=false",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_5000.pt"
    torch.save({"actor": {}}, checkpoint)
    _write_run_contract(run_dir, cfg)

    captured: dict[str, Any] = {}

    class FakeActor:
        def eval(self):
            return self

        def load_state_dict(self, state_dict):
            captured["loaded_state_dict"] = state_dict

        def as_export_module(self):
            raise AssertionError("ONNX export should be skipped when training.export_onnx=false")

        def explore(self, obs, deterministic=True):
            captured["deterministic"] = deterministic
            return torch.zeros((obs.shape[0], 2), dtype=obs.dtype, device=obs.device)

    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.obs_groups_spec = {"obs": 4}
            self.action_space = type("ActionSpace", (), {"shape": (2,)})()
            self.state = None

        def init_state(self):
            self.state = type(
                "State",
                (),
                {"obs": {"obs": torch.zeros((cfg.training.play_env_num, 4), dtype=torch.float32)}},
            )()

        def reset(self):
            batch = int(cfg.training.play_env_num)
            return ({"obs": torch.zeros((batch, 4), dtype=torch.float32)}, {})

        def step(self, actions):
            batch = actions.shape[0]
            self.state = type(
                "State",
                (),
                {
                    "obs": {"obs": torch.ones((batch, 4), dtype=torch.float32)},
                    "info": {},
                },
            )()
            captured["actions_shape"] = actions.shape
            return self.state

        def run_playback_mode(self, **kwargs):
            captured["play_render_mode"] = kwargs["play_render_mode"]
            captured["output_video"] = kwargs["output_video"]
            init_obs = kwargs["initialize"]()
            captured["init_obs_shape"] = init_obs.shape
            next_obs = kwargs["step"](init_obs)
            captured["next_obs_shape"] = next_obs.shape
            return str(kwargs["output_video"])

    monkeypatch.setattr(mod, "build_offpolicy_env_cfg_override", lambda algo_name, cfg: {})
    monkeypatch.setattr(mod, "default_device", lambda torch_module, preferred=None: "cpu")
    monkeypatch.setattr(mod, "create_env", lambda *args, **kwargs: FakeEnv())
    monkeypatch.setattr(
        mod,
        "resolve_checkpoint_path",
        lambda *args, **kwargs: (str(checkpoint), str(run_dir)),
    )

    import unilab.utils.checkpoint as checkpoint_utils

    monkeypatch.setattr(
        checkpoint_utils,
        "resolve_checkpoint_path",
        lambda *args, **kwargs: (str(checkpoint), str(run_dir)),
    )
    monkeypatch.setattr(
        torch.onnx,
        "export",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("torch.onnx.export should not be called when training.export_onnx=false")
        ),
    )

    import unilab.rl.algos.common.actor_factory as actor_factory

    monkeypatch.setattr(actor_factory, "build_actor", lambda *args, **kwargs: FakeActor())

    result = mod.play_offpolicy("sac", cfg)
    out = capsys.readouterr().out

    assert result == str(run_dir / "play_video.mp4")
    assert captured["loaded_state_dict"] == {}
    assert captured["play_render_mode"] == "record"
    assert captured["actions_shape"] == (cfg.training.play_env_num, 2)
    assert captured["init_obs_shape"] == (cfg.training.play_env_num, 4)
    assert captured["next_obs_shape"] == (cfg.training.play_env_num, 4)
    assert captured["deterministic"] is True
    assert "Skipping ONNX export because training.export_onnx=false." in out
    assert not (run_dir / "policy.onnx").exists()


def _write_run_contract(run_dir: Path, cfg: Any) -> None:
    """Give a fake run dir the ``contract_snapshot`` a training run writes (issue #2416)."""
    from unilab.utils.sim2sim import extract_contract_snapshot

    (run_dir / "run_config.json").write_text(
        json.dumps({"contract_snapshot": extract_contract_snapshot(cfg)}), encoding="utf-8"
    )


def _patch_offpolicy_play_session(
    monkeypatch: pytest.MonkeyPatch,
    mod,
    cfg,
    run_dir: Path,
    checkpoint: Path,
    captured: dict[str, Any],
    fake_actor,
    fake_env_cls,
) -> None:
    import unilab.rl.algos.common.actor_factory as actor_factory
    import unilab.utils.checkpoint as checkpoint_utils

    _write_run_contract(run_dir, cfg)
    monkeypatch.setattr(mod, "build_offpolicy_env_cfg_override", lambda algo_name, cfg: {})
    monkeypatch.setattr(mod, "default_device", lambda torch_module, preferred=None: "cpu")
    monkeypatch.setattr(mod, "create_env", lambda *args, **kwargs: fake_env_cls())
    monkeypatch.setattr(
        mod,
        "resolve_checkpoint_path",
        lambda *args, **kwargs: (str(checkpoint), str(run_dir)),
    )
    monkeypatch.setattr(
        checkpoint_utils,
        "resolve_checkpoint_path",
        lambda *args, **kwargs: (str(checkpoint), str(run_dir)),
    )
    monkeypatch.setattr(actor_factory, "build_actor", lambda *args, **kwargs: fake_actor)


class _PlayFakeActor:
    def eval(self):
        return self

    def load_state_dict(self, state_dict):
        pass

    def as_export_module(self):
        return self

    def explore(self, obs, deterministic=True):
        import torch

        return torch.zeros((obs.shape[0], 2), dtype=obs.dtype, device=obs.device)


def _make_play_fake_env(captured: dict[str, Any], play_env_num: int):
    import torch

    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.obs_groups_spec = {"obs": 4}
            self.action_space = type("ActionSpace", (), {"shape": (2,)})()
            self.state = None

        def init_state(self):
            self.state = type(
                "State",
                (),
                {"obs": {"obs": torch.zeros((play_env_num, 4), dtype=torch.float32)}},
            )()

        def reset(self):
            batch = int(play_env_num)
            return ({"obs": torch.zeros((batch, 4), dtype=torch.float32)}, {})

        def step(self, actions):
            batch = actions.shape[0]
            self.state = type(
                "State",
                (),
                {
                    "obs": {"obs": torch.ones((batch, 4), dtype=torch.float32)},
                    "info": {},
                },
            )()
            return self.state

        def run_playback_mode(self, **kwargs):
            init_obs = kwargs["initialize"]()
            kwargs["step"](init_obs)
            return str(kwargs["output_video"])

    return FakeEnv


def test_play_offpolicy_onnx_export_failure_still_records_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import torch

    mod = _offpolicy()
    cfg = _offpolicy_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_5000.pt"
    torch.save({"actor": {}}, checkpoint)

    captured: dict[str, Any] = {}
    _patch_offpolicy_play_session(
        monkeypatch,
        mod,
        cfg,
        run_dir,
        checkpoint,
        captured,
        _PlayFakeActor(),
        _make_play_fake_env(captured, cfg.training.play_env_num),
    )
    monkeypatch.setattr(
        mod,
        "export_policy_onnx",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("onnx boom")),
    )

    result = mod.play_offpolicy("sac", cfg)
    out = capsys.readouterr().out

    assert result == str(run_dir / "play_video.mp4")
    assert "WARNING: ONNX export failed; continuing with the remaining play steps." in out


def test_play_offpolicy_video_render_failure_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import torch

    mod = _offpolicy()
    cfg = _offpolicy_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.export_onnx=false",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_5000.pt"
    torch.save({"actor": {}}, checkpoint)

    captured: dict[str, Any] = {}
    fake_env_cls = _make_play_fake_env(captured, cfg.training.play_env_num)

    class FailingRenderEnv(fake_env_cls):
        def run_playback_mode(self, **kwargs):
            raise RuntimeError("render boom")

    _patch_offpolicy_play_session(
        monkeypatch,
        mod,
        cfg,
        run_dir,
        checkpoint,
        captured,
        _PlayFakeActor(),
        FailingRenderEnv,
    )

    result = mod.play_offpolicy("sac", cfg)
    out = capsys.readouterr().out

    assert result is None
    assert "WARNING: video rendering failed; continuing with the remaining play steps." in out


# ---------------------------------------------------------------------------
# play_interactive.py — resolve_checkpoint()
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_MUJOCO, reason="mujoco not installed")
def test_play_resolve_checkpoint_nonexistent_run(tmp_path):
    """Passing a non-existent explicit path returns None."""
    mod = _load_script("play_interactive")
    result = mod.resolve_checkpoint("MyTask", str(tmp_path / "no_run"))
    assert result is None


@pytest.mark.skipif(not _HAS_MUJOCO, reason="mujoco not installed")
def test_play_resolve_checkpoint_dir_with_model(tmp_path):
    """Directory path containing model_*.pt files resolves to the latest."""
    mod = _load_script("play_interactive")
    run_dir = tmp_path / "2024-01-01_mujoco"
    run_dir.mkdir()
    (run_dir / "model_10.pt").write_bytes(b"")
    (run_dir / "model_50.pt").write_bytes(b"")

    result = mod.resolve_checkpoint("MyTask", str(run_dir))
    assert result is not None
    assert "model_50.pt" in result


@pytest.mark.skipif(not _HAS_MUJOCO, reason="mujoco not installed")
def test_play_resolve_checkpoint_explicit_file(tmp_path):
    """Absolute path to existing .pt file returns that path unchanged."""
    mod = _load_script("play_interactive")
    model_file = tmp_path / "model_99.pt"
    model_file.write_bytes(b"")
    result = mod.resolve_checkpoint("MyTask", str(model_file))
    assert result == str(model_file)


@pytest.mark.skipif(not _HAS_MUJOCO, reason="mujoco not installed")
def test_play_resolve_checkpoint_empty_dir(tmp_path):
    """Directory with no model_*.pt files returns None."""
    mod = _load_script("play_interactive")
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    result = mod.resolve_checkpoint("MyTask", str(run_dir))
    assert result is None


@pytest.mark.skipif(not _HAS_MUJOCO, reason="mujoco not installed")
def test_play_resolve_checkpoint_delegates_to_shared_helper(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.delenv("UNILAB_TEST_LOG_ROOT", raising=False)
    mod = _load_script("play_interactive")
    model_path = tmp_path / "resolved" / "model_12.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"")
    captured: dict[str, object] = {}

    def _fake_resolver(task_log_root, load_run, **kwargs):
        captured["task_log_root"] = task_log_root
        captured["load_run"] = load_run
        captured.update(kwargs)
        return model_path, model_path.parent

    monkeypatch.setattr(mod, "resolve_checkpoint_path", _fake_resolver)

    result = mod.resolve_checkpoint("MyTask", "-1", checkpoint="12", algo_log_name="custom_ppo")

    assert result == str(model_path)
    assert captured["task_log_root"] == Path.cwd() / "logs" / "custom_ppo" / "MyTask"
    assert captured["load_run"] == "-1"
    assert captured["checkpoint"] == "12"


# ---------------------------------------------------------------------------
# RslRlVecEnvAdapter contract behavior (PPO path)
# ---------------------------------------------------------------------------


def _play_interactive():
    """Load play_interactive.py as a module."""
    return _load_script("play_interactive")


def test_play_wrapper_imports_shared_implementation():
    """PPO and APPO playback both use the UniLab-owned VecEnv adapter."""
    mod = _play_interactive()
    # The PPO playback session uses the UniLab-owned adapter owned by
    # unilab.rl.adapters.rsl_rl (re-exported at the unilab.rl package level);
    # the deleted uni_rl wrapper must not be referenced.
    assert not hasattr(mod, "RslRlVecEnvWrapper")
    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "uni_rl" not in source
    assert "from unilab.rl import RslRlVecEnvAdapter" in source
    assert "wrapper_cls=RslRlVecEnvAdapter" in source


def test_play_wrapper_uses_current_reset_contract():
    """Verify wrapper reset() uses current (obs, info) contract, not old (_, obs, _)."""
    import torch
    from tensordict import TensorDict

    from unilab.rl import RslRlVecEnvAdapter

    # Create a fake environment that returns (obs, info) tuple
    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_envs = 2
            self.state = type("State", (), {"obs": {"obs": torch.ones((2, 5))}})()
            self.cfg = type("Cfg", (), {"max_episode_seconds": 10.0, "ctrl_dt": 0.02})()
            self.observation_space = type("Space", (), {"shape": (5,)})()
            self.action_space = type("Space", (), {"shape": (3,)})()
            self.obs_groups_spec = {"obs": 5}

        def init_state(self):
            pass

        def reset(self):
            # Returns current contract: (obs, info)
            return {"obs": torch.ones((2, 5))}, {}

    env = FakeEnv()
    wrapper = RslRlVecEnvAdapter(env, device="cpu", policy_obs_mode="flat")

    # Reset should work with current contract
    obs_td, info = wrapper.reset()

    assert isinstance(obs_td, TensorDict)
    assert "policy" in obs_td
    assert "actor" in obs_td
    assert obs_td.batch_size == (2,)


def test_play_wrapper_policy_obs_mode_actor():
    """Verify wrapper supports policy_obs_mode='actor'."""
    import torch

    from unilab.rl import RslRlVecEnvAdapter

    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_envs = 1
            self.state = type("State", (), {"obs": {"obs": torch.ones((1, 3))}})()
            self.cfg = type("Cfg", (), {"max_episode_seconds": 10.0, "ctrl_dt": 0.02})()
            self.observation_space = type("Space", (), {"shape": (3,)})()
            self.action_space = type("Space", (), {"shape": (2,)})()
            self.obs_groups_spec = {"obs": 3, "critic": 5}

        def init_state(self):
            pass

        def reset(self):
            return {
                "obs": torch.ones((1, 3)),
                "critic": torch.zeros((1, 5)),
            }, {}

    env = FakeEnv()

    # Test actor mode - num_obs should match actor obs dim only
    wrapper_actor = RslRlVecEnvAdapter(env, device="cpu", policy_obs_mode="actor")
    assert wrapper_actor.num_obs == 3  # Only "obs" group
    assert wrapper_actor._actor_obs_dim == 3
    assert wrapper_actor._flat_obs_dim == 3

    obs_td, _ = wrapper_actor.reset()
    # In actor mode, policy obs should equal actor obs
    assert obs_td["policy"].shape == (1, 3)
    assert obs_td["actor"].shape == (1, 3)
    assert obs_td["critic"].shape == (1, 5)


def test_play_wrapper_flat_policy_excludes_critic_only_group():
    import torch

    from unilab.rl import RslRlVecEnvAdapter

    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_envs = 1
            self.state = type(
                "State",
                (),
                {
                    "obs": {
                        "obs": torch.tensor([[1.0, 2.0, 3.0]]),
                        "critic": torch.tensor([[9.0, 9.0, 9.0, 9.0]]),
                    }
                },
            )()
            self.cfg = type("Cfg", (), {"max_episode_seconds": 10.0, "ctrl_dt": 0.02})()
            self.observation_space = type("Space", (), {"shape": (7,)})()
            self.action_space = type("Space", (), {"shape": (2,)})()
            self.obs_groups_spec = {"obs": 3, "critic": 4}

        def init_state(self):
            pass

        def reset(self):
            return cast(dict[str, torch.Tensor], getattr(self.state, "obs")), {}

    wrapper = RslRlVecEnvAdapter(FakeEnv(), device="cpu", policy_obs_mode="flat")
    obs_td, _ = wrapper.reset()

    assert torch.equal(obs_td["policy"], torch.tensor([[1.0, 2.0, 3.0]]))
    assert torch.equal(obs_td["critic"], torch.tensor([[9.0, 9.0, 9.0, 9.0]]))
    assert wrapper.num_obs == 3
    assert wrapper.num_privileged_obs == 4


def test_play_wrapper_step_exports_time_outs_without_bootstrap_obs():
    import torch

    from unilab.rl import RslRlVecEnvAdapter

    class FakeEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_envs = 1
            self.cfg = type("Cfg", (), {"max_episode_seconds": 10.0, "ctrl_dt": 0.02})()
            self.observation_space = type("Space", (), {"shape": (3,)})()
            self.action_space = type("Space", (), {"shape": (2,)})()
            self.obs_groups_spec = {"obs": 3, "critic": 2}
            self.state = type("State", (), {"obs": {"obs": torch.zeros((1, 3))}})()

        def init_state(self):
            pass

        def reset(self):
            return {"obs": torch.zeros((1, 3))}, {}

        def step(self, actions):
            return type(
                "StepState",
                (),
                {
                    "obs": {"obs": torch.tensor([[1.0, 2.0, 3.0]])},
                    "reward": torch.tensor([1.0]),
                    "terminated": torch.tensor([False]),
                    "truncated": torch.tensor([True]),
                    "final_observation": {},
                    "info": {},
                },
            )()

    wrapper = RslRlVecEnvAdapter(FakeEnv(), device="cpu", policy_obs_mode="flat")

    _, _, _, infos = wrapper.step(torch.zeros((1, 2)))

    assert torch.equal(infos["time_outs"], torch.tensor([True]))
    # The direct rsl-rl adapter no longer exports final observations.
    assert "time_out_bootstrap_obs" not in infos


def test_play_wrapper_round_trips_torchenv_training_state():
    import torch

    from unilab.rl import RslRlVecEnvAdapter

    class _ProviderEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_envs = 1
            self.state = type("State", (), {"obs": {"obs": torch.zeros((1, 3))}})()
            self.cfg = type("Cfg", (), {"max_episode_seconds": 10.0, "ctrl_dt": 0.02})()
            self.observation_space = type("Space", (), {"shape": (3,)})()
            self.action_space = type("Space", (), {"shape": (2,)})()
            self.obs_groups_spec = {"obs": 3}
            self.imported = None

        def init_state(self):
            pass

        def reset(self):
            return {"obs": torch.zeros((1, 3))}, {}

        def export_training_state(self):
            return {"version": 1, "step_counter": 17}

        def import_training_state(self, state):
            self.imported = dict(state)

    class _PlainEnv:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_envs = 1
            self.state = type("State", (), {"obs": {"obs": torch.zeros((1, 3))}})()
            self.cfg = type("Cfg", (), {"max_episode_seconds": 10.0, "ctrl_dt": 0.02})()
            self.observation_space = type("Space", (), {"shape": (3,)})()
            self.action_space = type("Space", (), {"shape": (2,)})()
            self.obs_groups_spec = {"obs": 3}

        def init_state(self):
            pass

        def reset(self):
            return {"obs": torch.zeros((1, 3))}, {}

    provider = _ProviderEnv()
    wrapper = RslRlVecEnvAdapter(provider, device="cpu")
    assert wrapper.export_training_state() == {"version": 1, "step_counter": 17}
    wrapper.import_training_state({"version": 1, "step_counter": 18})
    assert provider.imported == {"version": 1, "step_counter": 18}

    non_provider = _PlainEnv()
    wrapper = RslRlVecEnvAdapter(non_provider, device="cpu")
    assert wrapper.export_training_state() is None
    with pytest.raises(TypeError, match="cannot restore checkpoint environment state"):
        wrapper.import_training_state({"version": 1, "step_counter": 18})


# ---------------------------------------------------------------------------
# Issue #168: Unified log directory and load_run resolution
# ---------------------------------------------------------------------------


def test_ppo_hydra_default_algo_log_name():
    """Verify PPO config has algo_log_name in algo section."""
    cfg = _ppo_cfg()
    assert cfg.algo.algo_log_name == "rsl_rl_ppo"


def test_ppo_hydra_load_run_in_algo_not_training():
    """Verify load_run is in algo section, not training section (issue #168)."""
    from omegaconf import OmegaConf

    cfg = _ppo_cfg()
    assert cfg.algo.load_run == "-1"
    # training section should NOT have load_run anymore
    assert "load_run" not in cfg.training or OmegaConf.is_missing(cfg.training, "load_run")


def test_appo_hydra_default_algo_log_name():
    """Verify APPO config has algo_log_name in algo section."""
    cfg = _appo_cfg()
    assert cfg.algo.algo_log_name == "appo"
    assert cfg.algo.load_run == "-1"


def test_offpolicy_sac_hydra_default_algo_log_name():
    """Verify SAC config has algo_log_name in algo section."""
    cfg = _offpolicy_cfg()
    assert cfg.algo.algo_log_name == "sac"
    assert cfg.algo.load_run == "-1"


def test_offpolicy_flashsac_hydra_algo_log_name():
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"], algo="flashsac")
    assert cfg.algo.algo_log_name == "flash_sac"
    assert cfg.algo.load_run == "-1"


def test_offpolicy_flashsac_g1_walk_flat_task_composes() -> None:
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"], algo="flashsac")
    assert cfg.training.task_name == "G1WalkFlat"
    assert cfg.training.sim_backend == "mujoco"


def test_offpolicy_flashsac_g1_motion_tracking_mjwarp_task_composes() -> None:
    cfg = _offpolicy_cfg(["task=g1_motion_tracking/mjwarp"], algo="flashsac")
    assert cfg.training.task_name == "G1MotionTracking"
    assert cfg.training.sim_backend == "mjwarp"
    assert cfg.training.play_render_mode == "record"


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_offpolicy_flashsac_g1_motion_tracking_task_composes(backend: str) -> None:
    cfg = _offpolicy_cfg([f"task=g1_motion_tracking/{backend}"], algo="flashsac")
    assert cfg.training.task_name == "G1MotionTracking"
    assert cfg.training.sim_backend == backend
    assert cfg.algo.num_envs == 2048
    assert cfg.algo.max_iterations == 25000


def test_offpolicy_rejects_algo_argument_mismatch():
    """build_runner must reject an algo argument inconsistent with cfg.algo.algo."""
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco"])

    with pytest.raises(ValueError, match="inconsistent with cfg.algo.algo"):
        _offpolicy().build_runner("flashsac", cfg)


def test_train_rsl_rl_get_log_root_uses_algo_log_name(monkeypatch: pytest.MonkeyPatch):
    """Verify get_log_root uses algo.algo_log_name (issue #168)."""
    monkeypatch.delenv("UNILAB_TEST_LOG_ROOT", raising=False)
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg()

    # Override algo_log_name to test
    cfg.algo.algo_log_name = "test_rsl_rl_ppo"

    log_root = mod.get_log_root(Path.cwd(), cfg)
    assert "logs/test_rsl_rl_ppo" in str(log_root).replace("\\", "/")


def test_train_rsl_rl_play_missing_checkpoint_skips_env_creation_and_prints_context(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    monkeypatch.delenv("UNILAB_TEST_LOG_ROOT", raising=False)
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=go2_joystick_flat/mujoco", "training.play_only=true"])
    cfg.algo.algo_log_name = "custom_ppo"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mod,
        "create_env",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("play_ppo should not create an env before checkpoint resolution")
        ),
    )

    result = mod.play_ppo(cfg, device="cpu")

    captured = capsys.readouterr().out
    expected_task_log_root = tmp_path / "logs" / "custom_ppo" / cfg.training.task_name

    assert result is None
    assert "Could not resolve a checkpoint for play mode." in captured
    assert "Task log root does not exist." in captured
    assert f"task_log_root={expected_task_log_root}" in captured
    assert "algo.load_run='-1'" in captured


def test_train_rsl_rl_play_reports_missing_requested_checkpoint_in_resolved_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    monkeypatch.delenv("UNILAB_TEST_LOG_ROOT", raising=False)
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=go2_joystick_flat/mujoco", "training.play_only=true"])
    cfg.algo.algo_log_name = "custom_ppo"
    cfg.algo.checkpoint = 12

    run_dir = (
        tmp_path / "logs" / "custom_ppo" / cfg.training.task_name / "2024-01-01_00-00-00_mujoco"
    )
    run_dir.mkdir(parents=True)
    (run_dir / "model_9.pt").write_bytes(b"")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mod,
        "create_env",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("play_ppo should not create an env before checkpoint resolution")
        ),
    )

    result = mod.play_ppo(cfg, device="cpu")

    captured = capsys.readouterr().out

    assert result is None
    assert "Could not resolve a checkpoint for play mode." in captured
    assert f"resolved_run={run_dir}" in captured
    assert "algo.checkpoint=12" in captured


def test_train_rsl_rl_auto_play_is_interactive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from unilab.base.base import EnvPlayCapabilities

    mod = _train_rsl_rl(monkeypatch)
    _stub_image_obs_models(mod, monkeypatch)
    cfg = _ppo_cfg(
        [
            "task=go2_joystick_flat/mujoco",
            "training.play_only=true",
            "training.play_steps=37",
            "training.render_spacing=2.5",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    mod.torch.save({"actor_state_dict": {}}, checkpoint)
    _write_run_contract(run_dir, cfg)

    class FakeEnv:
        def __init__(self):
            self.cfg = type("Cfg", (), {"render_spacing": 2.5, "render_offset_mode": "zero"})()
            self.obs_groups_spec = {"obs": 1}
            # The playback reads the step log through `env.state.info`.
            self.state = types.SimpleNamespace(info={})
            self.action_space = type("Space", (), {"shape": (1,)})()
            self.play_capabilities = EnvPlayCapabilities(supports_debug_overlay=False)

        def run_playback_mode(self, **kwargs):
            assert kwargs["play_render_mode"] == "auto"
            assert kwargs["play_steps"] == 37
            plan = type(
                "Plan",
                (),
                {
                    "mode": "interactive",
                    "headless": False,
                    "record_video": False,
                    "num_steps": None,
                    "output_video": None,
                    "renderer": None,
                },
            )()
            kwargs["on_plan"](plan)
            captured["env"] = self
            captured.update({key: value for key, value in kwargs.items() if key != "on_plan"})
            captured["headless"] = plan.headless
            captured["record_video"] = plan.record_video
            captured["num_steps"] = plan.num_steps
            captured["output_video"] = plan.output_video
            return None

    class FakeWrapper:
        def __init__(self, env, device, policy_obs_mode="flat", **kwargs):
            self.env = env
            self.device = device
            self.policy_obs_mode = policy_obs_mode

        def reset(self):
            return 0, {}

        def step(self, actions):
            return 0, 0, False, {}

    class FakeRunner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            self.wrapped_env = wrapped_env
            self.train_cfg = train_cfg
            self.log_dir = log_dir
            self.device = device

        def load(self, path, **kwargs):
            self.loaded_path = path
            self.load_kwargs = kwargs

        def get_inference_policy(self, device):
            return lambda obs: obs

    captured: dict[str, Any] = {}

    monkeypatch.setattr(mod, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(
        mod, "resolve_configured_checkpoint_path", lambda *args, **kwargs: (checkpoint, run_dir)
    )
    monkeypatch.setattr(mod, "build_ppo_play_env_cfg_override", lambda cfg, *, learner_device: {})
    monkeypatch.setattr(mod, "create_env", lambda *args, **kwargs: FakeEnv())
    create_session = mod.create_rsl_rl_playback_session
    monkeypatch.setattr(
        mod,
        "create_rsl_rl_playback_session",
        lambda *args, **kwargs: create_session(
            *args, wrapper_cls=FakeWrapper, runner_cls=FakeRunner, **kwargs
        ),
    )

    result = mod.play_ppo(cfg, device="cpu")

    assert result is None
    assert captured["headless"] is False
    assert captured["record_video"] is False
    assert captured["num_steps"] is None
    assert captured["output_video"] is None
    assert captured["render_spacing"] == pytest.approx(2.5)
    assert captured["render_offset_mode"] == "zero"


def test_train_rsl_rl_record_play_uses_backend_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from unilab.base.base import EnvPlayCapabilities

    mod = _train_rsl_rl(monkeypatch)
    _stub_image_obs_models(mod, monkeypatch)
    cfg = _ppo_cfg(
        [
            "task=go2_joystick_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.play_steps=37",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    mod.torch.save({"actor_state_dict": {}}, checkpoint)
    _write_run_contract(run_dir, cfg)

    class FakeEnv:
        def __init__(self):
            self.cfg = type("Cfg", (), {"render_spacing": 1.0, "render_offset_mode": "grid"})()
            self.obs_groups_spec = {"obs": 1}
            # The playback reads the step log through `env.state.info`.
            self.state = types.SimpleNamespace(info={})
            self.action_space = type("Space", (), {"shape": (1,)})()
            self.play_capabilities = EnvPlayCapabilities(supports_debug_overlay=False)
            self.action_space = type("Space", (), {"shape": (1,)})()

        def run_playback_mode(self, **kwargs):
            assert kwargs["play_render_mode"] == "record"
            assert kwargs["play_steps"] == 37
            plan = type(
                "Plan",
                (),
                {
                    "mode": "record",
                    "headless": True,
                    "record_video": True,
                    "num_steps": 37,
                    "output_video": kwargs["output_video"],
                    "renderer": None,
                },
            )()
            kwargs["on_plan"](plan)
            captured["env"] = self
            captured.update({key: value for key, value in kwargs.items() if key != "on_plan"})
            captured["headless"] = plan.headless
            captured["record_video"] = plan.record_video
            captured["num_steps"] = plan.num_steps
            captured["output_video"] = plan.output_video
            return str(plan.output_video)

    class FakeWrapper:
        def __init__(self, env, device, policy_obs_mode="flat", **kwargs):
            self.env = env
            self.device = device
            self.policy_obs_mode = policy_obs_mode

        def reset(self):
            return 0, {}

        def step(self, actions):
            return 0, 0, False, {}

    class FakeRunner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            self.wrapped_env = wrapped_env
            self.train_cfg = train_cfg
            self.log_dir = log_dir
            self.device = device

        def load(self, path, **kwargs):
            self.loaded_path = path
            self.load_kwargs = kwargs

        def get_inference_policy(self, device):
            return lambda obs: obs

    captured: dict[str, Any] = {}

    monkeypatch.setattr(mod, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(
        mod, "resolve_configured_checkpoint_path", lambda *args, **kwargs: (checkpoint, run_dir)
    )
    monkeypatch.setattr(mod, "build_ppo_play_env_cfg_override", lambda cfg, *, learner_device: {})
    monkeypatch.setattr(mod, "create_env", lambda *args, **kwargs: FakeEnv())
    create_session = mod.create_rsl_rl_playback_session
    monkeypatch.setattr(
        mod,
        "create_rsl_rl_playback_session",
        lambda *args, **kwargs: create_session(
            *args, wrapper_cls=FakeWrapper, runner_cls=FakeRunner, **kwargs
        ),
    )

    result = mod.play_ppo(cfg, device="cpu")

    assert result == str(run_dir / "play_video.mp4")
    assert captured["headless"] is True
    assert captured["record_video"] is True
    assert captured["num_steps"] == 37
    assert captured["output_video"] == run_dir / "play_video.mp4"


def test_train_appo_get_log_root_uses_algo_log_name(monkeypatch: pytest.MonkeyPatch):
    """Verify APPO get_log_root uses algo.algo_log_name (issue #168)."""
    monkeypatch.delenv("UNILAB_TEST_LOG_ROOT", raising=False)
    mod = _train_appo()
    cfg = _appo_cfg()

    cfg.algo.algo_log_name = "test_appo"

    log_root = mod.get_log_root(Path.cwd(), cfg)
    assert "logs/test_appo" in str(log_root).replace("\\", "/")


def test_play_resolve_checkpoint_uses_algo_log_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify play_interactive.resolve_checkpoint uses algo_log_name (issue #168)."""
    monkeypatch.delenv("UNILAB_TEST_LOG_ROOT", raising=False)
    mod = _play_interactive()

    # Create test directory structure with custom algo_log_name
    run_dir = tmp_path / "logs" / "custom_ppo" / "MyTask" / "2024-01-01_mujoco"
    run_dir.mkdir(parents=True)
    (run_dir / "model_50.pt").write_bytes(b"")

    # Run-artifact resolution now anchors at the caller's CWD.
    monkeypatch.chdir(tmp_path)
    result = mod.resolve_checkpoint("MyTask", "-1", algo_log_name="custom_ppo")
    assert result is not None
    assert "model_50.pt" in result


def test_ppo_interactive_config_includes_playback_controls():
    cfg = _ppo_cfg()

    assert cfg.interactive.speed == pytest.approx(1.0)
    assert cfg.interactive.start_paused is False


def test_play_interactive_respects_training_device_override():
    mod = _play_interactive()
    cfg = OmegaConf.create({"training": {"device": "cpu"}})

    assert mod._select_playback_device(cfg) == "cpu"


def test_play_interactive_parses_explicit_cli():
    mod = _play_interactive()

    parsed = mod.parse_interactive_cli(
        ["--algo", "ppo", "--task", "go2_joystick_flat", "--sim", "mujoco"]
    )

    assert parsed.algo == "ppo"
    assert parsed.task == "go2_joystick_flat"
    assert parsed.sim == "mujoco"
    assert parsed.overrides == ["task=go2_joystick_flat/mujoco"]


@pytest.mark.parametrize("algo", ["appo", "sac"])
def test_play_interactive_parses_feature_algo_flags(algo: str):
    mod = _play_interactive()

    parsed = mod.parse_interactive_cli(
        [f"--algo={algo}", "--task", "g1_walk_flat", "--sim", "mujoco"]
    )

    assert parsed.algo == algo
    assert parsed.overrides == ["task=g1_walk_flat/mujoco"]


def test_play_interactive_cli_respects_owner_action_mode_and_user_override():
    mod = _play_interactive()

    default_parsed = mod.parse_interactive_cli(
        ["--algo", "ppo", "--task", "go2_joystick_flat", "--sim", "mujoco"]
    )
    default_cfg = mod.compose_interactive_config(default_parsed.algo, default_parsed.overrides)

    assert default_cfg.interactive.action_mode == "zero"

    parsed = mod.parse_interactive_cli(
        [
            "--algo",
            "ppo",
            "--task",
            "go2_joystick_flat",
            "--sim",
            "mujoco",
            "interactive.action_mode=random",
        ]
    )
    cfg = mod.compose_interactive_config(parsed.algo, parsed.overrides)

    assert parsed.overrides == [
        "task=go2_joystick_flat/mujoco",
        "interactive.action_mode=random",
    ]
    assert cfg.interactive.action_mode == "random"


def test_play_interactive_rejects_unknown_algo_flag():
    mod = _play_interactive()

    with pytest.raises(SystemExit):
        mod.parse_interactive_cli(
            ["--algo=unknown", "--task", "go2_joystick_flat", "--sim", "mujoco"]
        )


def test_play_interactive_dynamic_compose_supports_algo_roots():
    mod = _play_interactive()

    ppo_cfg = mod.compose_interactive_config("ppo", ["task=go2_joystick_flat/mujoco"])
    appo_cfg = mod.compose_interactive_config("appo", ["task=g1_walk_flat/mujoco"])
    sac_cfg = mod.compose_interactive_config("sac", ["task=g1_walk_flat/mujoco"])

    assert ppo_cfg.algo.algo == "ppo"
    assert appo_cfg.algo.algo == "appo"
    assert sac_cfg.algo.algo == "sac"


def test_play_interactive_keyboard_commands_write_device_tensors():
    import types

    mod = _play_interactive()
    commands = torch.zeros((2, 3), dtype=torch.float32)
    cfg = types.SimpleNamespace(
        heading_command=True,
        resampling_time=2.0,
        vel_limit=np.array([[-1.0, -0.5, -1.0], [1.0, 0.5, 1.0]]),
    )
    env = types.SimpleNamespace(state=types.SimpleNamespace(info={"commands": commands}), cfg=cfg)
    env.cfg.commands = cfg
    args = types.SimpleNamespace(
        keyboard=True,
        keyboard_step_lin=0.25,
        keyboard_step_ang=0.5,
    )

    commander = mod._build_keyboard_commander(env, args)

    assert commander is not None
    commander.nudge(mod.KeyboardCommander.AXIS_VX, +1.0)
    commander.nudge(mod.KeyboardCommander.AXIS_VYAW, +1.0)
    mod._write_keyboard_command(env, commander)

    torch.testing.assert_close(
        commands,
        torch.tensor([[0.25, 0.0, 0.5], [0.25, 0.0, 0.5]], dtype=torch.float32),
    )


def test_play_interactive_velocity_overlay_reads_tensors_at_render_boundary():
    import types

    mod = _play_interactive()

    class VizData:
        xmat = np.tile(np.eye(3, dtype=np.float64), (4, 1, 1))
        xpos = np.zeros((4, 3), dtype=np.float64)

    env = types.SimpleNamespace(
        state=types.SimpleNamespace(
            info={"commands": torch.tensor([[1.0, -0.5, 0.2], [0.0, 0.0, 0.0]])}
        ),
        get_local_linvel=lambda: torch.tensor([[0.25, 0.1, 0.0], [0.0, 0.0, 0.0]]),
    )

    primitives = mod._velocity_command_primitives(
        VizData(),
        focus_body_id=0,
        env=env,
        height=0.5,
        scale=1.0,
        lateral_offset=0.1,
    )

    assert len(primitives) == 2
    lengths = [primitive.size[0] for primitive in primitives]
    assert np.allclose(lengths, [np.linalg.norm([1.0, -0.5]), np.linalg.norm([0.25, 0.1])])


def test_play_interactive_velocity_command_contract_rejects_numpy() -> None:
    import types

    mod = _play_interactive()
    env = types.SimpleNamespace(
        state=types.SimpleNamespace(info={"commands": np.zeros((2, 3), dtype=np.float32)}),
        cfg=types.SimpleNamespace(vel_limit=np.array([[-1.0] * 3, [1.0] * 3])),
    )

    assert (
        mod._build_keyboard_commander(
            env,
            types.SimpleNamespace(keyboard=True, keyboard_step_lin=0.1, keyboard_step_ang=0.2),
        )
        is None
    )


def test_play_interactive_runner_log_dir_uses_algo_log_name(monkeypatch: pytest.MonkeyPatch):
    import types

    from unilab.base.base import EnvPlayCapabilities

    mod = _play_interactive()
    captured: dict[str, object] = {}

    class FakeWrapper:
        def __init__(self, env, device, policy_obs_mode):
            self.env = env
            captured["policy_obs_mode"] = policy_obs_mode

        def reset(self):
            return None, {}

    class FakeRunner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            del wrapped_env, train_cfg, device
            captured["log_dir"] = log_dir

        def load(self, ckpt, load_cfg, map_location=None):
            captured["ckpt"] = ckpt
            captured["load_cfg"] = load_cfg
            captured["map_location"] = map_location

        def get_inference_policy(self, device):
            del device
            return object()

    class FakeViewer:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def is_running(self):
            return False

        def sync(self):
            pass

        user_scn = type("Scene", (), {"ngeom": 0})()

    class FakePhysicsStateApplier:
        def __init__(self, env, model, env_index=0):
            del env, model, env_index

        def apply(self, state, data):
            del state, data

    fake_env = types.SimpleNamespace(
        obs_groups_spec={"obs": 5},
        action_space=types.SimpleNamespace(shape=(3,), low=np.full((3,), -1.0), high=np.ones((3,))),
        cfg=types.SimpleNamespace(ctrl_dt=0.02),
        play_capabilities=EnvPlayCapabilities(supports_physics_state_playback=True),
        # The viewer resolves its focus body through the real MuJoCo name API.
        get_playback_model=lambda: mod.mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body name='base'><geom type='sphere' size='0.1'/>"
            "</body></worldbody></mujoco>"
        ),
        get_scene_visual_model_file=lambda: None,
        get_physics_state_snapshot=lambda: np.zeros((1, 8), dtype=np.float32),
    )

    monkeypatch.setattr(mod, "configure_backend_process_device", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mod,
        "build_play_backend_adapter",
        lambda *args, **kwargs: types.SimpleNamespace(build_task_env_cfg_override=lambda: {}),
    )
    from unilab.base import config_adapter

    monkeypatch.setattr(config_adapter, "create_env", lambda *args, **kwargs: fake_env)
    monkeypatch.setattr(mod, "resolve_checkpoint", lambda *args, **kwargs: "/tmp/model_10.pt")
    monkeypatch.setattr(mod, "make_sim2sim_preflight", lambda cfg, *, algo_name: None)
    monkeypatch.setattr(
        mod,
        "get_log_root",
        lambda root_dir, cfg=None, *, algo_log_name=None, log_root=None: (
            Path("/tmp") / str(algo_log_name)
        ),
    )
    create_session = mod.create_rsl_rl_playback_session
    monkeypatch.setattr(
        mod,
        "create_rsl_rl_playback_session",
        lambda *args, **kwargs: create_session(
            *args, wrapper_cls=FakeWrapper, runner_cls=FakeRunner, **kwargs
        ),
    )
    monkeypatch.setattr(mod.mujoco, "MjData", lambda model: object())
    monkeypatch.setattr(mod, "PhysicsStateApplier", FakePhysicsStateApplier)
    monkeypatch.setattr(mod.mujoco.viewer, "launch_passive", lambda *args, **kwargs: FakeViewer())

    args = types.SimpleNamespace(
        task="MyTask",
        load_run="-1",
        checkpoint=None,
        action_mode="policy",
        policy_obs_mode="flat",
        algo_log_name="custom_ppo",
        show_target_bodies=False,
        show_reward_debug=False,
        target_body_names="",
        target_max_bodies=0,
        target_marker_radius=0.02,
        target_axis_length=0.08,
        target_marker_alpha=0.75,
        target_show_axes=False,
        reward_debug_show_velocity=False,
        reward_debug_lin_vel_scale=0.08,
        reward_debug_ang_vel_scale=0.05,
        reward_debug_show_connectors=False,
        reward_debug_show_global_anchor=False,
        speed=1.0,
        start_paused=False,
    )

    cfg = OmegaConf.create(
        {"training": {"device": "cpu", "task_name": "MyTask"}, "algo": {"algo": "ppo"}}
    )

    mod.play_interactive(args, cfg)

    assert captured["ckpt"] == "/tmp/model_10.pt"
    assert captured["log_dir"].replace("\\", "/") == "/tmp/custom_ppo/MyTask/play_temp"


def test_play_interactive_import_does_not_swallow_registry_bootstrap_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    import types

    play_interactive_path = _PACKAGE_SCRIPTS_DIR / "play_interactive.py"
    training_mod = cast(Any, types.ModuleType("unilab.training"))

    def _fail_bootstrap() -> None:
        raise RuntimeError("bootstrap failed")

    training_mod.ensure_registries = _fail_bootstrap
    training_mod.algo_config_dict = lambda cfg: {}
    training_mod.get_log_root = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "unilab.training", training_mod)

    mujoco_mod = cast(Any, types.ModuleType("mujoco"))
    mujoco_mod.viewer = cast(Any, types.ModuleType("mujoco.viewer"))
    monkeypatch.setitem(sys.modules, "mujoco", mujoco_mod)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", mujoco_mod.viewer)

    spec = importlib.util.spec_from_file_location(
        "play_interactive_test_module", play_interactive_path
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="bootstrap failed"):
        spec.loader.exec_module(mod)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Unified play entrypoints — shared playback session factories (issue #1242)
# ---------------------------------------------------------------------------


class _FakePlaybackEnv:
    """Env stand-in driving one initialize/step cycle through run_playback_mode."""

    def __init__(self, video_path: str):
        self.cfg = types.SimpleNamespace(render_spacing=1.0, render_offset_mode="grid")
        self.video_path = video_path
        self.captured: dict[str, Any] = {}
        from unilab.base.base import EnvPlayCapabilities

        self.play_capabilities = EnvPlayCapabilities(supports_debug_overlay=False)

    def run_playback_mode(self, **kwargs: Any) -> str:
        self.captured.update(kwargs)
        self.captured["init_obs"] = kwargs["initialize"]()
        self.captured["next_obs"] = kwargs["step"](self.captured["init_obs"])
        return self.video_path


def test_train_rsl_rl_play_uses_shared_playback_session_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(
        [
            "task=go2_joystick_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.play_steps=5",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    mod.torch.save({"actor_state_dict": {}}, checkpoint)
    captured: dict[str, Any] = {}

    class FakeSession:
        def __init__(self):
            self.env = _FakePlaybackEnv(str(run_dir / "play_video.mp4"))
            self.runner = object()
            self.reset_calls = 0
            self.step_calls = 0

        def reset(self):
            self.reset_calls += 1
            return "obs_0"

        def step_once(self):
            self.step_calls += 1
            return "obs_1"

    fake_session = FakeSession()

    def fake_create_session(**kwargs: Any):
        captured["factory_kwargs"] = kwargs
        return fake_session, "flat", str(checkpoint)

    monkeypatch.setattr(mod, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(
        mod, "resolve_configured_checkpoint_path", lambda *args, **kwargs: (checkpoint, run_dir)
    )
    monkeypatch.setattr(mod, "create_rsl_rl_playback_session", fake_create_session)

    result = mod.play_ppo(cfg, device="cpu")

    assert result == str(run_dir / "play_video.mp4")
    factory_kwargs = captured["factory_kwargs"]
    playback_cfg = factory_kwargs["playback_cfg"]
    assert playback_cfg.task == cfg.training.task_name
    assert playback_cfg.action_mode == "policy"
    assert playback_cfg.policy_obs_mode == "flat"
    assert playback_cfg.algo_log_name == cfg.algo.algo_log_name
    assert playback_cfg.num_envs == cfg.training.play_env_num
    assert factory_kwargs["device"] == "cpu"
    assert factory_kwargs["root_dir"] == Path.cwd()
    # The session factory resolves the UniLab adapter and the upstream
    # OnPolicyRunner itself; play_ppo no longer forwards them.
    assert "wrapper_cls" not in factory_kwargs
    assert "runner_cls" not in factory_kwargs
    assert "train_cfg_normalizer" not in factory_kwargs
    assert factory_kwargs["guard_algo_name"] == "ppo"
    assert factory_kwargs.get("runner_loader") is None
    assert factory_kwargs["checkpoint_resolver"]() == str(checkpoint)
    assert callable(factory_kwargs["sim2sim_preflight"])
    assert fake_session.reset_calls == 1
    assert fake_session.step_calls == 1
    env_captured = fake_session.env.captured
    assert env_captured["play_render_mode"] == "record"
    assert env_captured["play_steps"] == 5
    assert env_captured["init_obs"] == "obs_0"
    assert env_captured["next_obs"] == "obs_1"
    # A session that publishes no completed episodes writes no report.
    assert not (run_dir / "play_episode_report.json").exists()


def test_train_rsl_rl_play_reports_completed_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(
        [
            "task=go2_joystick_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.play_steps=5",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    mod.torch.save({"actor_state_dict": {}}, checkpoint)
    summary = {
        "episodes": 10,
        "steps": 5,
        "outcomes": {"success": {"count": 9, "rate": 0.9}, "time_out": {"count": 1, "rate": 0.1}},
        "metric_means": {"bootstrapped": 0.1},
    }

    class FakeSession:
        def __init__(self):
            self.env = _FakePlaybackEnv(str(run_dir / "play_video.mp4"))
            self.runner = object()

        def reset(self):
            return "obs_0"

        def step_once(self):
            return "obs_1"

        def finish_episode_report(self):
            return types.SimpleNamespace(
                episodes=summary["episodes"],
                steps=summary["steps"],
                format=lambda: "Episode report: 10 episode terminations in 5 steps",
                as_dict=lambda: dict(summary),
            )

    monkeypatch.setattr(mod, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(
        mod, "resolve_configured_checkpoint_path", lambda *args, **kwargs: (checkpoint, run_dir)
    )
    monkeypatch.setattr(
        mod,
        "create_rsl_rl_playback_session",
        lambda **kwargs: (FakeSession(), "flat", str(checkpoint)),
    )

    mod.play_ppo(cfg, device="cpu")

    payload = json.loads((run_dir / "play_episode_report.json").read_text())
    assert payload == {
        "task": cfg.training.task_name,
        "checkpoint": str(checkpoint),
        "action_mode": "policy",
        "num_envs": cfg.training.play_env_num,
        **summary,
    }
    output = capsys.readouterr().out
    assert "Episode report: 10 episode terminations in 5 steps" in output
    assert "Episode report written to" in output


@pytest.mark.parametrize(("play_only", "expected_steps"), [(True, [5]), (False, [])])
def test_train_rsl_rl_render_mode_none_rolls_out_only_for_eval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    play_only: bool,
    expected_steps: list[int],
):
    """`eval --render-mode none` steps the policy and reports; `train` skips playback."""
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(
        [
            "task=go2_joystick_flat/mujoco",
            f"training.play_only={str(play_only).lower()}",
            "training.play_render_mode=none",
            "training.play_steps=5",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    mod.torch.save({"actor_state_dict": {}}, checkpoint)
    rollouts: list[int] = []

    class SkippedPlaybackEnv(_FakePlaybackEnv):
        def run_playback_mode(self, **kwargs: Any) -> None:
            # A `none` plan announces itself and steps nothing.
            kwargs["on_plan"](types.SimpleNamespace(mode="none"))
            return None

    class FakeSession:
        def __init__(self):
            self.env = SkippedPlaybackEnv(str(run_dir / "play_video.mp4"))
            self.runner = object()
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

        def rollout(self, num_steps: int) -> None:
            rollouts.append(num_steps)

        def finish_episode_report(self):
            return types.SimpleNamespace(
                episodes=0 if not expected_steps else 12,
                steps=0 if not expected_steps else 5,
                format=lambda: "Episode report: 12 episode terminations in 5 steps",
                as_dict=lambda: {"episodes": 12, "steps": 5, "outcomes": {}, "metric_means": {}},
            )

    monkeypatch.setattr(mod, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(
        mod, "resolve_configured_checkpoint_path", lambda *args, **kwargs: (checkpoint, run_dir)
    )
    monkeypatch.setattr(
        mod,
        "create_rsl_rl_playback_session",
        lambda **kwargs: (FakeSession(), "flat", str(checkpoint)),
    )

    mod.play_ppo(cfg, device="cpu")

    # No renderer is involved: the evaluation is one render-free rollout.
    assert rollouts == expected_steps
    report = run_dir / "play_episode_report.json"
    assert report.exists() is bool(expected_steps)
    output = capsys.readouterr().out
    assert ("Episode report: 12 episode terminations in 5 steps" in output) is bool(expected_steps)
    assert not (run_dir / "play_video.mp4").exists()


def test_play_appo_missing_checkpoint_returns_none_without_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    mod = _train_appo()
    cfg = _appo_cfg(["task=g1_walk_flat/mujoco", "training.play_only=true"])

    monkeypatch.setattr(
        mod,
        "create_env",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("play_appo should not create an env before checkpoint resolution")
        ),
    )

    result = mod.play_appo(cfg, {}, resolve_checkpoint_path=lambda _cfg: (None, None))

    assert result is None
    assert "Could not find run to load." in capsys.readouterr().out


def test_play_appo_uses_shared_playback_session_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import torch

    mod = _train_appo()
    cfg = _appo_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    checkpoint.write_bytes(b"checkpoint")
    captured: dict[str, Any] = {}

    class FakeActor:
        def __init__(self):
            self.mlp = torch.nn.Linear(4, 2)

    class FakeSession:
        def __init__(self):
            self.env = _FakePlaybackEnv(str(run_dir / "play_video.mp4"))
            self.actor = FakeActor()
            self.wrapped_env = types.SimpleNamespace(num_obs=4)
            self.reset_calls = 0
            self.step_calls = 0

        def reset(self):
            self.reset_calls += 1
            return "obs_0"

        def step_once(self):
            self.step_calls += 1
            return "obs_1"

    fake_session = FakeSession()
    rl_cfg: dict[str, Any] = {"seed": 1}

    def fake_create_session(**kwargs: Any):
        captured["factory_kwargs"] = kwargs
        return fake_session, "flat", str(checkpoint)

    monkeypatch.setattr(mod, "create_appo_playback_session", fake_create_session)
    monkeypatch.setattr(
        mod, "export_policy_onnx", lambda *args, **kwargs: captured.setdefault("onnx_export", args)
    )
    monkeypatch.setattr(mod, "verify_policy_onnx", lambda *args, **kwargs: None)

    result = mod.play_appo(
        cfg,
        rl_cfg,
        resolve_checkpoint_path=lambda _cfg: (str(checkpoint), str(run_dir)),
    )

    assert result == str(run_dir / "play_video.mp4")
    factory_kwargs = captured["factory_kwargs"]
    playback_cfg = factory_kwargs["playback_cfg"]
    assert playback_cfg.task == cfg.training.task_name
    assert playback_cfg.action_mode == "policy"
    assert playback_cfg.algo_log_name == cfg.algo.algo_log_name
    assert playback_cfg.num_envs == cfg.training.play_env_num
    assert factory_kwargs["cfg"] is cfg
    assert factory_kwargs["rl_cfg"] is rl_cfg
    assert factory_kwargs["root_dir"] == Path.cwd()
    assert factory_kwargs["wrapper_cls"] is mod.RslRlVecEnvAdapter
    assert "onnx_export" in captured
    assert fake_session.reset_calls == 1
    assert fake_session.step_calls == 1
    env_captured = fake_session.env.captured
    assert env_captured["play_render_mode"] == "record"
    assert env_captured["init_obs"] == "obs_0"
    assert env_captured["next_obs"] == "obs_1"


def test_play_offpolicy_missing_checkpoint_returns_none_without_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    mod = _offpolicy()
    cfg = _offpolicy_cfg(["task=g1_walk_flat/mujoco", "training.play_only=true"])

    monkeypatch.setattr(mod, "resolve_checkpoint_path", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        mod,
        "create_env",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("play_offpolicy should not create an env before checkpoint resolution")
        ),
    )

    result = mod.play_offpolicy("sac", cfg)

    assert result is None
    assert "Could not find checkpoint." in capsys.readouterr().out


def test_play_offpolicy_uses_shared_playback_session_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _offpolicy()
    cfg = _offpolicy_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.export_onnx=false",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_5000.pt"
    checkpoint.write_bytes(b"checkpoint")
    captured: dict[str, Any] = {}

    class FakeSession:
        def __init__(self):
            self.env = _FakePlaybackEnv(str(run_dir / "play_video.mp4"))
            self.actor = object()
            self.normalizer = None
            self.actor_algo_type = "sac"
            self.reset_calls = 0
            self.step_calls = 0

        def reset(self):
            self.reset_calls += 1
            return "obs_0"

        def step_once(self):
            self.step_calls += 1
            return "obs_1"

    fake_session = FakeSession()

    def fake_create_session(**kwargs: Any):
        captured["factory_kwargs"] = kwargs
        return fake_session, "actor", str(checkpoint)

    monkeypatch.setattr(mod, "default_device", lambda torch_module, preferred=None: "cpu")

    def fake_resolve_checkpoint_path(task_log_root, selected_run, **kwargs):
        del task_log_root, kwargs
        captured["selected_run"] = selected_run
        return str(checkpoint), str(run_dir)

    monkeypatch.setattr(mod, "resolve_checkpoint_path", fake_resolve_checkpoint_path)
    monkeypatch.setattr(mod, "create_sac_playback_session", fake_create_session)

    result = mod.play_offpolicy("sac", cfg, load_run=str(run_dir))

    assert result == str(run_dir / "play_video.mp4")
    assert captured["selected_run"] == str(run_dir)
    factory_kwargs = captured["factory_kwargs"]
    playback_cfg = factory_kwargs["playback_cfg"]
    assert playback_cfg.task == cfg.training.task_name
    assert playback_cfg.load_run == str(run_dir)
    assert playback_cfg.action_mode == "policy"
    assert playback_cfg.policy_obs_mode == "actor"
    assert playback_cfg.algo_log_name == cfg.algo.algo_log_name
    assert playback_cfg.num_envs == cfg.training.play_env_num
    assert factory_kwargs["algo_name"] == "sac"
    assert factory_kwargs["device"] == "cpu"
    assert factory_kwargs["cfg"] is cfg
    assert factory_kwargs["root_dir"] == Path.cwd()
    assert callable(factory_kwargs["env_factory"])
    assert fake_session.reset_calls == 1
    assert fake_session.step_calls == 1
    env_captured = fake_session.env.captured
    assert env_captured["play_render_mode"] == "record"
    assert env_captured["init_obs"] == "obs_0"
    assert env_captured["next_obs"] == "obs_1"


# ---------------------------------------------------------------------------
# train_rsl_rl.py — EE-goal debug overlay getter (issue unilabsim/wuji_unilab#21)
# ---------------------------------------------------------------------------


class _OverlayEnv:
    def __init__(self, goals, *, supports_debug_overlay=True):
        from unilab.base.base import EnvPlayCapabilities

        self.curr_ee_goal_world = goals
        self.play_capabilities = EnvPlayCapabilities(supports_debug_overlay=supports_debug_overlay)


def test_ee_goal_overlay_getter_builds_sphere_primitives(monkeypatch):
    from unisim.backend.base import DebugPrimitive

    mod = _train_rsl_rl(monkeypatch)
    goals = np.array([[0.1, 0.2, 0.3], [np.nan, 0.0, 0.0]], dtype=np.float64)
    getter = mod._ee_goal_debug_overlay_getter(_OverlayEnv(goals))
    assert getter is not None
    overlays = getter()
    assert len(overlays) == 2
    primitive = overlays[0][0]
    assert isinstance(primitive, DebugPrimitive)
    assert primitive.kind == "sphere"
    assert primitive.pos == pytest.approx((0.1, 0.2, 0.3))
    assert overlays[1] is None  # non-finite goals suppress that env's overlay


def test_ee_goal_overlay_getter_disabled_without_marker_or_capability(monkeypatch):
    mod = _train_rsl_rl(monkeypatch)
    assert mod._ee_goal_debug_overlay_getter(object()) is None
    env = _OverlayEnv(np.zeros((1, 3)), supports_debug_overlay=False)
    assert mod._ee_goal_debug_overlay_getter(env) is None


class _DiscoverableOverlayEnv(_OverlayEnv):
    def __init__(self, goals, *, task_overlays="task", **kwargs):
        super().__init__(goals, **kwargs)
        self._task_overlays = task_overlays

    def get_playback_debug_overlays(self):
        if self._task_overlays is None:
            return None
        return lambda: self._task_overlays


def test_playback_debug_overlay_getter_prefers_task_owned_overlays(monkeypatch):
    mod = _train_rsl_rl(monkeypatch)
    env = _DiscoverableOverlayEnv(np.zeros((1, 3)), task_overlays="task")

    getter = mod._playback_debug_overlay_getter(env)

    assert getter is not None
    assert getter() == "task"


def test_playback_debug_overlay_getter_falls_back_to_ee_goal_marker(monkeypatch):
    from unisim.backend.base import DebugPrimitive

    mod = _train_rsl_rl(monkeypatch)
    goals = np.array([[0.1, 0.2, 0.3]], dtype=np.float64)
    env = _DiscoverableOverlayEnv(goals, task_overlays=None)

    getter = mod._playback_debug_overlay_getter(env)

    assert getter is not None
    overlays = getter()
    assert isinstance(overlays[0][0], DebugPrimitive)
    assert overlays[0][0].pos == pytest.approx((0.1, 0.2, 0.3))


def test_playback_debug_overlay_getter_falls_back_without_discovery_hook(monkeypatch):
    mod = _train_rsl_rl(monkeypatch)
    env = _OverlayEnv(np.array([[0.1, 0.2, 0.3]], dtype=np.float64))

    getter = mod._playback_debug_overlay_getter(env)

    assert getter is not None
    assert getter()[0][0].pos == pytest.approx((0.1, 0.2, 0.3))


def test_playback_debug_overlay_getter_disabled_without_capability(monkeypatch):
    mod = _train_rsl_rl(monkeypatch)
    env = _DiscoverableOverlayEnv(
        np.zeros((1, 3)), task_overlays="task", supports_debug_overlay=False
    )

    assert mod._playback_debug_overlay_getter(env) is None


def test_train_rsl_rl_play_fails_when_the_record_path_refuses_the_grid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """An over-wide recording is a request to change: it fails the command, not a warning."""
    mod = _train_rsl_rl(monkeypatch)
    # The script is loaded with fresh `unilab` modules: take the error class of that load.
    record_grid_error = mod.RecordGridError
    cfg = _ppo_cfg(
        [
            "task=go2_joystick_flat/mujoco",
            "training.play_only=true",
            "training.play_render_mode=record",
            "training.play_steps=5",
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "model_37.pt"
    mod.torch.save({"actor_state_dict": {}}, checkpoint)

    class RefusingEnv(_FakePlaybackEnv):
        def run_playback_mode(self, **kwargs: Any) -> str:
            raise record_grid_error("A recorded playback may show at most 64 environments")

    class FakeSession:
        env = RefusingEnv(str(run_dir / "play_video.mp4"))
        runner = object()

        def reset(self) -> str:
            return "obs_0"

    monkeypatch.setattr(mod, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(
        mod, "resolve_configured_checkpoint_path", lambda *args, **kwargs: (checkpoint, run_dir)
    )
    monkeypatch.setattr(
        mod,
        "create_rsl_rl_playback_session",
        lambda **kwargs: (FakeSession(), "flat", str(checkpoint)),
    )

    with pytest.raises(record_grid_error, match="at most 64"):
        mod.play_ppo(cfg, device="cpu")


def test_train_rsl_rl_play_report_is_skipped_when_it_cannot_be_collected_or_stored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """The rollout is over when its report is handled: neither failure fails the evaluation."""
    mod = _train_rsl_rl(monkeypatch)
    checkpoint = tmp_path / "run" / "model_37.pt"
    playback_cfg = types.SimpleNamespace(task="task", action_mode="policy", num_envs=4)

    class UnfinishedSession:
        def finish_episode_report(self):
            raise RuntimeError("no episode state")

    assert (
        mod.report_play_episodes(UnfinishedSession(), playback_cfg, checkpoint=checkpoint) is None
    )
    assert "WARNING: episode report failed; continuing" in capsys.readouterr().out

    class ReportedSession:
        def finish_episode_report(self):
            return types.SimpleNamespace(
                episodes=10,
                steps=5,
                format=lambda: "Episode report: 10 episode terminations in 5 steps",
                as_dict=lambda: {"episodes": 10, "steps": 5, "outcomes": {}, "metric_means": {}},
            )

    def refuse(self: Path, *args: Any, **kwargs: Any) -> int:
        raise OSError("read-only file system")

    monkeypatch.setattr(Path, "write_text", refuse)
    assert mod.report_play_episodes(ReportedSession(), playback_cfg, checkpoint=checkpoint) is None

    output = capsys.readouterr().out
    assert "Episode report: 10 episode terminations in 5 steps" in output
    assert "WARNING: episode report file failed; continuing" in output
    assert "Episode report written to" not in output


def test_ppo_parent_launches_one_worker_per_visible_device(monkeypatch):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=g1_walk_flat/mujoco"])
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "UNILAB_DP_LOG_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b,GPU-a")
    launch = MagicMock()
    monkeypatch.setattr(mod, "launch_torchrun_workers", launch)
    mod.main(cfg)
    launch.assert_called_once()
    assert launch.call_args.kwargs["world_size"] == 2


@pytest.mark.parametrize(
    ("rank", "local_rank", "world_size", "mask", "expected"),
    [
        (0, 0, 2, "3,1", "3"),
        (1, 1, 2, "3,1", "1"),
        (1, 1, 2, "GPU-x", "GPU-x"),
        (3, 1, 4, "GPU-a,GPU-b", "GPU-b"),
    ],
)
def test_ppo_worker_pins_before_cuda_without_relaunch(
    monkeypatch, rank, local_rank, world_size, mask, expected
):
    mod = _train_rsl_rl(monkeypatch)
    cfg = _ppo_cfg(["task=g1_walk_flat/mujoco"])
    for key, value in {
        "RANK": str(rank),
        "LOCAL_RANK": str(local_rank),
        "LOCAL_WORLD_SIZE": "2",
        "WORLD_SIZE": str(world_size),
        "UNILAB_DP_LOG_DIR": "shared",
        "CUDA_VISIBLE_DEVICES": mask,
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(mod, "launch_torchrun_workers", lambda **kw: pytest.fail("nested launch"))
    monkeypatch.setattr(mod, "ensure_registries", MagicMock(side_effect=RuntimeError("bootstrap")))
    with pytest.raises(RuntimeError, match="bootstrap"):
        mod.main(cfg)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
    assert os.environ["LOCAL_RANK"] == "0"
    assert os.environ["RANK"] == str(rank)
    assert os.environ["WORLD_SIZE"] == str(world_size)


def test_flashsac_colocated_runner_rejects_cpu_collector_with_cuda_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADR-0019: colocated_runner=true still enforces resolve_collector_tensor_placement."""
    mod = _offpolicy()
    cfg = _offpolicy_cfg(
        [
            "task=g1_walk_flat/mujoco",
            "training.colocated_runner=true",
            "training.collector_tensor_device=cpu",
        ],
        algo="flashsac",
    )
    monkeypatch.delenv("UNILAB_ALLOW_CUDA_LEARNER_CPU_CARRIER", raising=False)
    monkeypatch.delenv("UNILAB_DP_RANK", raising=False)
    monkeypatch.delenv("UNILAB_DP_WORLD_SIZE", raising=False)
    monkeypatch.setattr(mod, "rank_local_cuda_device", lambda rank: "cuda:0")
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cuda:0", raising=False)
    monkeypatch.setattr(mod, "configure_backend_process_device", lambda backend, device: None)
    monkeypatch.setattr(mod, "resolve_backend_process_device", lambda backend, device: device)
    monkeypatch.setattr(
        mod, "probe_cuda_process_sharing", lambda *args, **kwargs: types.SimpleNamespace()
    )

    with pytest.raises(ValueError, match="collector_tensor_device"):
        mod.build_runner("flashsac", cfg)


def test_offpolicy_play_env_cfg_override_disables_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Playback/eval disables MDP compilation and step CUDA graphs to keep vis state live."""
    mod = _offpolicy()
    cfg = _offpolicy_cfg(["task=g1_motion_tracking/mjwarp"], algo="flashsac")
    monkeypatch.delenv("UNILAB_DP_RANK", raising=False)
    monkeypatch.setattr(mod, "rank_local_cuda_device", lambda rank: "cuda:0")
    monkeypatch.setattr("unilab.utils.device.get_default_device", lambda: "cuda:0", raising=False)

    override = mod.build_offpolicy_play_env_cfg_override("flashsac", cfg)
    assert override is not None
    assert "compile" in override
    assert override["compile"]["mode"] == "eager"
    assert override["compile"]["whole_step_cuda_graph"] is False
