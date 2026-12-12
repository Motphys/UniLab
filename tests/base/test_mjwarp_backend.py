"""Real-CUDA integration tests for the ``mjwarp`` profile behind UniLab owners.

Only what UniLab owns is asserted here: its owner YAMLs through
``registry.make`` and the reset timing schema its runtime consumes. How the
adapter itself steps, resets and publishes state is owned and tested by unisim.

These are slow by design.  They fail when explicitly invoked without the
``mjwarp`` extra or CUDA on platforms where CUDA is supported; the normal
optional-backend unit lane deselects them instead of treating an unavailable
fake implementation as evidence.  On macOS they skip: the factory's CUDA-only
platform gate fail-closes there, so the lane can never run.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from unisim.backend.mjwarp.dependencies import load_mjwarp_dependencies
from unisim.backend.mjwarp.solver_capacity import MjwarpCapacityError

from unilab.base import registry
from unilab.base.backend_factory import create_backend
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.scene import SceneCfg

pytestmark = pytest.mark.slow
REPO_ROOT = Path(__file__).resolve().parents[2]
# The MJWarp contact solver is not bitwise reproducible from run to run: two
# eager runs of the same Manager trajectory already differ by about 1e-5 in
# the observations, and occasionally by about 6e-4 in post-reset joint
# velocities.  Compare observations at that reproducibility level (the same
# tolerance unisim uses for its reset-graph comparisons); rewards, termination,
# counters and RNG state stay exact.
_OBS_ATOL = 1e-3


def _require_cuda_mjwarp() -> None:
    if sys.platform == "darwin":
        pytest.skip("mjwarp is a CUDA-only backend; macOS has no supported CUDA runtime")
    dependencies = load_mjwarp_dependencies()
    if not bool(dependencies.warp.get_device().is_cuda):
        pytest.fail("mjwarp integration tests require an active CUDA Warp device")


def _scene() -> SceneCfg:
    from unilab.assets import ASSETS_ROOT_PATH

    return SceneCfg(model_file=str(ASSETS_ROOT_PATH / "robots" / "g1" / "scene_flat.xml"))


def _backend(num_envs: int = 3) -> Any:
    _require_cuda_mjwarp()
    return create_backend("mjwarp", _scene(), num_envs, 0.02 / 3.0, base_name="pelvis")


def test_set_state_tensor_returns_schema_conformant_timing() -> None:
    """Issue #1295: mjwarp reset reports only UniLab's whitelisted tensor sub-timings."""
    from unilab.base.backend_timing import RESET_DONE_DETAIL_TIMING_KEYS

    backend = _backend(2)
    stand_qpos = backend.get_keyframe_qpos("stand")
    device = torch.device(backend.get_tensor_capabilities().torch_devices[0])
    qpos = torch.as_tensor(
        np.tile(stand_qpos, (2, 1)).astype(np.float32), dtype=torch.float32, device=device
    )
    qvel = torch.zeros((2, backend.get_init_qvel().size), dtype=torch.float32, device=device)

    result = backend.set_state_tensor(torch.arange(2, dtype=torch.int64, device=device), qpos, qvel)
    timing = result["timing"]
    assert timing
    for key, value in timing.items():
        assert key in RESET_DONE_DETAIL_TIMING_KEYS, key
        assert isinstance(value, float), f"{key} must be float, got {type(value)!r}"
        assert value >= 0.0, f"{key} must be non-negative, got {value}"

    empty = backend.set_state_tensor(
        torch.zeros((0,), dtype=torch.int64, device=device),
        torch.zeros((0, qpos.shape[1]), dtype=torch.float32, device=device),
        torch.zeros((0, qvel.shape[1]), dtype=torch.float32, device=device),
    )
    assert all(value == 0.0 for value in empty["timing"].values())


@pytest.mark.parametrize(
    ("config_group", "overrides", "algo_name"),
    [
        pytest.param("ppo", ["task=g1_walk_flat/mjwarp"], "ppo", id="ppo"),
        pytest.param(
            "sac",
            ["task=g1_walk_flat/mjwarp"],
            "sac",
            id="sac",
        ),
    ],
)
def test_g1_walk_flat_owner_one_step(
    config_group: str,
    overrides: list[str],
    algo_name: str,
) -> None:
    _require_cuda_mjwarp()
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "src" / "unilab" / "conf" / config_group), version_base="1.3"
    ):
        cfg = compose("config", overrides=overrides)

    env_cfg_override = EnvConfigAdapter(
        cfg,
        root_dir=REPO_ROOT,
    ).build_task_env_cfg_override()
    registry.ensure_registries()
    env = registry.make(
        str(cfg.training.task_name),
        sim_backend=str(cfg.training.sim_backend),
        env_cfg_override=env_cfg_override,
        num_envs=2,
    )

    action_dim = int(env.action_space.shape[-1])
    state = env.step(torch.zeros((2, action_dim), dtype=torch.float32, device=env.device))

    assert set(state.obs) == {"obs", "critic"}
    assert state.obs["obs"].shape == (2, 98)
    assert state.obs["critic"].shape == (2, 101)
    assert torch.isfinite(state.obs["obs"]).all()
    assert torch.isfinite(state.obs["critic"]).all()
    assert torch.isfinite(state.reward).all()


@pytest.mark.parametrize("interval", [0, 1])
def test_g1_manager_publishes_capacity_overflow_on_first_control_step(interval: int) -> None:
    _require_cuda_mjwarp()
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "src" / "unilab" / "conf" / "ppo"),
        version_base="1.3",
    ):
        cfg = compose(
            "config",
            overrides=[
                "task=g1_walk_flat/mjwarp",
                "env.mjwarp_nconmax=1",
                f"env.mjwarp_overflow_check_interval={interval}",
            ],
        )
    env_cfg_override = EnvConfigAdapter(cfg, root_dir=REPO_ROOT).build_task_env_cfg_override()
    registry.ensure_registries()
    env = registry.make(
        str(cfg.training.task_name),
        sim_backend=str(cfg.training.sim_backend),
        env_cfg_override=env_cfg_override,
        num_envs=2,
    )
    try:
        action = torch.zeros((2, env.action_space.shape[-1]), device=env.device)
        if interval == 0:
            state = env.step(action)
            assert env.step_counter == 1
            assert torch.isfinite(state.reward).all()
            return

        with pytest.raises(MjwarpCapacityError) as exc_info:
            env.step(action)
        message = str(exc_info.value)
        assert "env=" in message
        assert "overflow=" in message
        assert "nacon=" in message
        assert "nefc=" in message
        assert env.step_counter == 0
    finally:
        env.close()


def test_g1_walk_flat_owner_eager_capture_warmup_and_replay_share_semantics() -> None:
    """The full Manager trajectory is invariant across MJWarp execution modes."""
    _require_cuda_mjwarp()
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "src" / "unilab" / "conf" / "ppo"),
        version_base="1.3",
    ):
        cfg = compose("config", overrides=["task=g1_walk_flat/mjwarp"])
    env_cfg_override = EnvConfigAdapter(
        cfg,
        root_dir=REPO_ROOT,
    ).build_task_env_cfg_override()
    registry.ensure_registries()

    references: dict[str, list[dict[str, object]]] = {}
    common_seed = 20261013
    controls = (0.1, -0.2, 0.3)
    masks = (
        torch.zeros(2, dtype=torch.bool),
        torch.tensor([False, True], dtype=torch.bool),
        torch.ones(2, dtype=torch.bool),
    )

    for mode in ("eager", "capture-warmup", "graph-replay"):
        env = registry.make(
            str(cfg.training.task_name),
            sim_backend=str(cfg.training.sim_backend),
            env_cfg_override=env_cfg_override,
            num_envs=2,
        )
        env.seed(common_seed)
        try:
            env.init_state()
            env.seed(common_seed)
            if mode == "eager":
                env.backend._disable_cuda_graphs("test requests eager execution")
            else:
                assert env.backend._cuda_graph_enabled

            action_dim = int(env.action_space.shape[-1])
            action = torch.zeros((2, action_dim), dtype=torch.float32, device=env.device)
            # This first public step is capture warmup for the graph backend;
            # forcing eager makes it the same semantic warmup boundary.
            env.step(action)

            trace: list[dict[str, object]] = []
            for control_value, reset_mask in zip(controls, masks, strict=True):
                action.fill_(control_value)
                state = env.step(action)
                reset_obs, _reset_info = env.reset(
                    env_ids=torch.nonzero(
                        reset_mask.to(device=env.device), as_tuple=False
                    ).flatten()
                )
                after_reset = env.step(torch.zeros_like(action))
                completion = after_reset.info.get("completion")
                assert completion is not None
                assert completion.operation == "step"
                assert completion.producer_id is not None
                trace.append(
                    {
                        "obs": {name: value.clone() for name, value in state.obs.items()},
                        "reward": state.reward.clone(),
                        "terminated": state.terminated.clone(),
                        "truncated": state.truncated.clone(),
                        "steps": state.info["steps"].clone(),
                        "reset_obs": {name: value.clone() for name, value in reset_obs.items()},
                        "after_obs": {
                            name: value.clone() for name, value in after_reset.obs.items()
                        },
                        "after_reward": after_reset.reward.clone(),
                        "rng_state": env.rng.get_state().clone(),
                    }
                )
            references[mode] = trace
        finally:
            env.close()

    eager = references["eager"]
    for graph_mode in ("capture-warmup", "graph-replay"):
        candidate = references[graph_mode]
        for expected, actual in zip(eager, candidate, strict=True):
            expected_row = cast(dict[str, object], expected)
            actual_row = cast(dict[str, object], actual)
            expected_obs = cast(dict[str, torch.Tensor], expected_row["obs"])
            actual_obs = cast(dict[str, torch.Tensor], actual_row["obs"])
            for name in expected_obs:
                torch.testing.assert_close(
                    expected_obs[name], actual_obs[name], atol=_OBS_ATOL, rtol=0
                )
            for field in ("reward", "terminated", "truncated", "steps"):
                torch.testing.assert_close(
                    cast(torch.Tensor, expected_row[field]), cast(torch.Tensor, actual_row[field])
                )
            for field in ("reset_obs", "after_obs"):
                expected_group = cast(dict[str, torch.Tensor], expected_row[field])
                actual_group = cast(dict[str, torch.Tensor], actual_row[field])
                for name in expected_group:
                    torch.testing.assert_close(
                        expected_group[name], actual_group[name], atol=_OBS_ATOL, rtol=0
                    )
            torch.testing.assert_close(
                cast(torch.Tensor, expected_row["after_reward"]),
                cast(torch.Tensor, actual_row["after_reward"]),
            )
            torch.testing.assert_close(
                cast(torch.Tensor, expected_row["rng_state"]),
                cast(torch.Tensor, actual_row["rng_state"]),
            )
