"""mjwarp runtime contracts of the Franka pick-cube tasks.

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
from unilab.base.contracts.env import get_obs_image_spec

ROOT_DIR = Path(__file__).parents[4]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
# Real-backend construction is CPU-bound on the single-core CI runner.
pytestmark = pytest.mark.slow
_NUM_ENVS = 32
_PICKED_BOX_POS = (0.6368, 0.0064, 0.1179)
_IMAGE_SIZE = 64 * 64 * 3
_VISION_ENVS = 8


def _env_override(task: str) -> dict[str, Any]:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose("config", overrides=[f"task={task}", "training.play_render_mode=none"])
    env_override = EnvConfigAdapter(cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    # Balance both reset branches so each has rows in every run.
    env_override["events"]["reset_scene"]["params"]["bootstrap_probability"] = 0.5
    return env_override


def _franka_mjwarp_available() -> bool:
    return (
        torch.cuda.is_available()
        and (ASSETS_ROOT_PATH / "robots" / "franka" / "assets" / "link0.stl").exists()
    )


@pytest.mark.skipif(
    not _franka_mjwarp_available(), reason="needs CUDA and the hub-hosted Franka meshes"
)
def test_franka_pick_cube_env_resets_and_steps_on_mjwarp() -> None:
    pytest.importorskip("warp", reason="mjwarp needs Warp")
    num_envs = _NUM_ENVS
    registry.ensure_registries()
    try:
        env = registry.make(
            "FrankaPickCubeState",
            sim_backend="mjwarp",
            env_cfg_override=_env_override("franka_pick_cube_state/mjwarp"),
            num_envs=num_envs,
        )
    except ImportError as exc:
        pytest.skip(f"mjwarp runtime unavailable: {exc}")

    try:
        obs, _info = env.reset(seed=512)
        # Policy: 9 joint positions, 9 joint velocities, 3 actions.
        assert obs["obs"].shape == (num_envs, 21)
        # Critic: the policy observation plus the 12-wide privileged box state.
        assert obs["critic"].shape == (num_envs, 33)
        assert not any(get_obs_image_spec(env).values())
        assert env.action_manager.total_action_dim == 3

        def box_pos() -> torch.Tensor:
            return env.scene.read_plan.body_tensor_view("box", ("box",)).pos_w[:, 0, :]

        action = env.action_manager.get_term("arm")
        bootstrapped = action._reset_term.bootstrapped
        clean = ~bootstrapped
        assert 0 < int(clean.sum()) < num_envs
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
        finished = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        for step in range(6):
            state = env.step(
                torch.tensor([[0.0, -4.0, -1.0]], device=env.device).repeat(num_envs, 1)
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
        keep = torch.ones(num_envs, dtype=torch.bool, device=env.device)
        keep[reset_rows] = False
        torch.testing.assert_close(reset_obs["obs"][keep], before[keep])
        assert not torch.equal(reset_obs["obs"][reset_rows], before[reset_rows])
    finally:
        env.close()
        env._backend.close()


@pytest.mark.skipif(
    not _franka_mjwarp_available(), reason="needs CUDA and the hub-hosted Franka meshes"
)
def test_franka_pick_cube_vision_env_observes_only_the_front_camera() -> None:
    """The pixels-only task renders through uniraster and publishes no other group."""
    pytest.importorskip("warp", reason="mjwarp needs Warp")
    pytest.importorskip("uniraster", reason="the camera image needs the uniraster renderer")
    from unilab.base.contracts.observations import ImageTermLayout
    from unilab.rl import RslRlVecEnvAdapter
    from unilab.rl.adapters.rsl_rl.vec_env import resolve_image_obs_models
    from unilab.training import algo_config_dict

    num_envs = _VISION_ENVS
    registry.ensure_registries()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=["task=franka_pick_cube_vision/mjwarp", "training.play_render_mode=none"],
        )
    try:
        env = registry.make(
            "FrankaPickCubeVision",
            sim_backend="mjwarp",
            env_cfg_override=_env_override("franka_pick_cube_vision/mjwarp"),
            num_envs=num_envs,
        )
    except ImportError as exc:
        pytest.skip(f"mjwarp runtime unavailable: {exc}")

    try:
        obs, _info = env.reset(seed=512)
        assert set(obs) == {"obs"}
        assert obs["obs"].shape == (num_envs, _IMAGE_SIZE)
        assert dict(env.obs_groups_spec) == {"obs": _IMAGE_SIZE}
        assert dict(get_obs_image_spec(env)) == {
            "obs": (ImageTermLayout(name="rgb", offset=0, shape=(3, 64, 64), history_length=1),)
        }
        image = obs["obs"].reshape(num_envs, 64, 64, 3)
        assert bool(torch.isfinite(image).all())
        assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0
        # The red box is in view of every environment at reset.
        red = (image[..., 0] > 0.5) & (image[..., 1] < 0.3) & (image[..., 2] < 0.3)
        assert bool((red.sum(dim=(1, 2)) > 0).all())

        # The gripper site still resolves through the pose-only robot read.
        action = env.action_manager.get_term("arm")
        assert bool(torch.isfinite(action.tip_position).all())

        # Descending moves the hand in the image of every environment.
        before = image.clone()
        for _ in range(4):
            state = env.step(
                torch.tensor([[0.0, -4.0, 0.0]], device=env.device).repeat(num_envs, 1)
            )
        assert bool(torch.isfinite(state.reward).all())
        after = state.obs["obs"].reshape(num_envs, 64, 64, 3).clone()
        assert bool(((after - before).abs().sum(dim=(1, 2, 3)) > 1.0).all())

        # The rsl-rl adapter hands the image to the model as its own entry and
        # the policy observation carries nothing else.
        algo = algo_config_dict(cfg)
        adapter = RslRlVecEnvAdapter(
            env, device=env.device, image_obs_models=resolve_image_obs_models(algo)
        )
        assert list(algo["obs_groups"]["actor"]) == ["actor/rgb"]
        tensordict = adapter._obs_to_tensordict(dict(state.obs))
        assert set(tensordict.keys()) == {"actor", "actor/rgb", "policy", "policy/rgb"}
        assert tuple(tensordict["actor"].shape) == (num_envs, 0)
        assert tuple(tensordict["policy"].shape) == (num_envs, 0)
        for entry in ("actor/rgb", "policy/rgb"):
            assert tuple(tensordict[entry].shape) == (num_envs, 3, 64, 64)
        torch.testing.assert_close(tensordict["actor/rgb"], after.permute(0, 3, 1, 2))
    finally:
        env.close()
        env._backend.close()
