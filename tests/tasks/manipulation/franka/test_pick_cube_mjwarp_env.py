"""mjwarp runtime contract of the Franka pick-cube task.

Needs CUDA, Warp and the hub-hosted Franka meshes; skipped otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.config_adapter import EnvConfigAdapter

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
# Real-backend construction is CPU-bound on the single-core CI runner.
pytestmark = pytest.mark.slow
_NUM_ENVS = 32
_PICKED_BOX_POS = (0.6368, 0.0064, 0.1179)


def _env_override() -> dict[str, Any]:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=["task=franka_pick_cube_vision/mjwarp", "training.play_render_mode=none"],
        )
    env_override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    # Balance both reset branches so each has rows in every run.
    env_override["events"]["reset_scene"]["params"]["bootstrap_probability"] = 0.5
    return env_override


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mjwarp is CUDA-only")
def test_franka_pick_cube_env_resets_and_steps_on_mjwarp() -> None:
    pytest.importorskip("warp", reason="mjwarp needs Warp")
    meshes = ASSETS_ROOT_PATH / "robots" / "franka" / "assets" / "link0.stl"
    if not meshes.exists():
        pytest.skip("Franka meshes are hub-hosted and not materialized")
    registry.ensure_registries()
    try:
        env = registry.make(
            "FrankaPickCubeVision",
            sim_backend="mjwarp",
            env_cfg_override=_env_override(),
            num_envs=_NUM_ENVS,
        )
    except ImportError as exc:
        pytest.skip(f"mjwarp runtime unavailable: {exc}")

    try:
        obs, _info = env.reset(seed=512)
        # Policy: 9 joint positions, 9 joint velocities, 3 actions.
        assert obs["obs"].shape == (_NUM_ENVS, 21)
        # Critic: the policy observation plus the 12-wide privileged box state.
        assert obs["critic"].shape == (_NUM_ENVS, 33)
        assert env.action_manager.total_action_dim == 3

        def box_pos() -> torch.Tensor:
            return env.scene.read_plan.body_tensor_view("box", ("box",)).pos_w[:, 0, :]

        action = env.action_manager.get_term("arm")
        bootstrapped = action._reset_term.bootstrapped
        clean = ~bootstrapped
        assert 0 < int(clean.sum()) < _NUM_ENVS
        start_tip = action.tip_position[0]
        torch.testing.assert_close(
            box_pos()[clean, 0], start_tip[0].expand(int(clean.sum())) - 0.03
        )
        assert bool((box_pos()[clean, 1].abs() <= 0.05).all())
        torch.testing.assert_close(
            box_pos()[clean, 2], torch.zeros(int(clean.sum()), device=env.device)
        )
        torch.testing.assert_close(
            box_pos()[bootstrapped],
            torch.tensor(_PICKED_BOX_POS, device=env.device).expand(int(bootstrapped.sum()), -1),
        )
        # Clean rows start at the default pose; bootstrapped rows hold a closed gripper.
        torch.testing.assert_close(
            obs["obs"][clean, :9],
            torch.zeros(int(clean.sum()), 9, device=env.device),
            atol=1e-6,
            rtol=0.0,
        )
        torch.testing.assert_close(
            action.command[clean, 7], torch.full((int(clean.sum()),), 0.04, device=env.device)
        )
        torch.testing.assert_close(
            action.command[bootstrapped, 7], torch.zeros(int(bootstrapped.sum()), device=env.device)
        )

        # Descend with a closing gripper: the box leaves the floor in the first
        # control step and nothing diverges or falls out of bounds.
        finished = torch.zeros(_NUM_ENVS, dtype=torch.bool, device=env.device)
        for step in range(6):
            state = env.step(
                torch.tensor([[0.0, -4.0, -1.0]], device=env.device).repeat(_NUM_ENVS, 1)
            )
            assert bool(torch.isfinite(state.obs["obs"]).all())
            assert bool(torch.isfinite(state.obs["critic"]).all())
            assert bool(torch.isfinite(state.reward).all())
            assert not bool(env.termination_manager._term_dones["out_of_bounds"].any())
            if step == 0:
                assert bool((box_pos()[clean, 2] > 0.02).all())
            finished |= env.termination_manager.terminated | env.termination_manager.time_outs

        # A partial reset restarts only the selected rows.
        before = state.obs["obs"].clone()
        reset_rows = torch.nonzero(~finished, as_tuple=False).flatten()[:2]
        assert reset_rows.numel() == 2
        reset_obs, _reset_info = env.reset(env_ids=reset_rows)
        keep = torch.ones(_NUM_ENVS, dtype=torch.bool, device=env.device)
        keep[reset_rows] = False
        torch.testing.assert_close(reset_obs["obs"][keep], before[keep])
        assert not torch.equal(reset_obs["obs"][reset_rows], before[reset_rows])
    finally:
        env.close()
        env._backend.close()
