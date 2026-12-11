"""End-to-end: camera pixels from a Manager env reach an rsl-rl CNN policy.

The simulator is the CPU MuJoCo host-bridge backend and the renderer is the
in-package UniSim reference renderer, so this runs without a GPU or a renderer
plugin while exercising the production path: Manager read plan, observation
term, flat group contract, adapter image entries, rsl-rl rollout storage and
``CNNModel`` update.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from rsl_rl.models import CNNModel
from rsl_rl.runners import OnPolicyRunner

from unilab.base.backend_factory import create_backend
from unilab.base.contracts.env import get_obs_image_spec
from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from unilab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from unilab.rl import ImageObsModels, RslRlVecEnvAdapter, resolve_image_obs_models

_WIDTH, _HEIGHT = 16, 12
_NUM_ENVS = 4


def _camera_term(**cfg_fields: Any) -> ObservationTermCfg:
    params = {"camera": "top", "renderer": "fake", "width": _WIDTH, "height": _HEIGHT}
    return ObservationTermCfg(func=mdp.CameraImage, params=params, **cfg_fields)


def _build_env(tmp_path: Path, *, image_only: bool = False) -> tuple[ManagerBasedRlEnv, Any]:
    """A sphere on a slide joint under a fixed top-down camera."""
    model = tmp_path / "camera-rollout-scene.xml"
    model.write_text(
        "<mujoco><worldbody><geom name='ground' type='plane' size='0 0 0.1'/>"
        "<camera name='top' pos='0 0 2'/>"
        "<body name='base' pos='0 0 1'><joint name='joint' type='slide' axis='1 0 0'/>"
        "<geom name='robot_sphere' type='sphere' size='0.1'/></body>"
        "</worldbody><actuator><motor name='motor' joint='joint' gear='20' "
        "ctrlrange='-1 1'/></actuator></mujoco>"
    )
    scene = SceneCfg(
        model_file=str(model),
        entities={
            "robot": EntityCfg(
                root_body_name="base",
                body_names=("base",),
                joint_names=("joint",),
                actuator_names=("motor",),
            )
        },
    )
    terms = {"rgb": _camera_term()}
    if not image_only:
        terms = {"joints": ObservationTermCfg(func=mdp.joint_pos_rel), **terms}
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        # Long episodes keep the random initial episode stagger from resetting
        # a row while a test follows its camera frames across steps.
        max_episode_seconds=60.0,
        autoreset_cuda_graph=False,
        observations={"policy": ObservationGroupCfg(terms=terms)},
        actions={"effort": mdp.JointEffortActionCfg(entity_name="robot", actuator_names=(".*",))},
        events={"default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="policy",
    )
    backend = create_backend(
        "mujoco", scene, _NUM_ENVS, cfg.sim_dt, base_name="base", add_body_sensors=True
    )
    try:
        return ManagerBasedRlEnv(cfg, backend, _NUM_ENVS), backend
    except BaseException:
        backend.close()
        raise


def _model_cfg(class_name: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "class_name": class_name,
        "hidden_dims": [32],
        "activation": "elu",
        "obs_normalization": False,
    }
    if class_name.endswith("CNNModel"):
        cfg["cnn_cfg"] = {
            "output_channels": [8],
            "kernel_size": [3],
            "stride": [2],
            "padding": "zeros",
        }
    return cfg


def _train_cfg(*, image_obs: bool) -> dict[str, Any]:
    """The ``conf/ppo/config.yaml`` ``algo`` block with CNN or MLP models."""
    policy_groups = ["policy", "policy/rgb"] if image_obs else ["policy"]
    return {
        "seed": 1,
        "num_steps_per_env": 4,
        "max_iterations": 2,
        "save_interval": 100,
        "obs_groups": {"actor": policy_groups, "critic": policy_groups},
        "actor": {
            **_model_cfg("rsl_rl.models.CNNModel" if image_obs else "rsl_rl.models.MLPModel"),
            "distribution_cfg": {
                "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": _model_cfg("rsl_rl.models.CNNModel" if image_obs else "rsl_rl.models.MLPModel"),
        "algorithm": {
            "class_name": "rsl_rl.algorithms:PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "learning_rate": 1.0e-3,
            "schedule": "fixed",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
        "logger": "none",
    }


def _pixels(obs: torch.Tensor, layout) -> torch.Tensor:
    """The ``(batch, channels, height, width)`` image inside a flat env group."""
    size = layout.shape[0] * layout.shape[1] * layout.shape[2]
    return (
        obs[:, layout.offset : layout.offset + size]
        .reshape(-1, layout.shape[1], layout.shape[2], layout.shape[0])
        .permute(0, 3, 1, 2)
    )


@pytest.mark.parametrize("image_only", [False, True], ids=["joints-and-image", "image-only"])
def test_camera_pixels_rollout_and_update_through_the_cnn_policy(
    tmp_path: Path, image_only: bool
) -> None:
    env, backend = _build_env(tmp_path, image_only=image_only)
    train_cfg = _train_cfg(image_obs=True)
    try:
        assert resolve_image_obs_models(train_cfg) == ImageObsModels(actor=True, critic=True)
        (layout,) = get_obs_image_spec(env)["obs"]
        vector_width = 0 if image_only else 1
        assert env.obs_groups_spec == {"obs": vector_width + 3 * _HEIGHT * _WIDTH}

        wrapped = RslRlVecEnvAdapter(
            env, device="cpu", image_obs_models=resolve_image_obs_models(train_cfg)
        )
        obs = wrapped.get_observations()

        assert set(obs.keys(True, True)) == {"actor", "policy", "actor/rgb", "policy/rgb"}
        assert obs["policy"].shape == (_NUM_ENVS, vector_width)
        assert obs["policy/rgb"].shape == (_NUM_ENVS, 3, _HEIGHT, _WIDTH)
        assert obs["policy/rgb"].dtype == torch.float32
        assert float(obs["policy/rgb"].min()) >= 0.0
        assert float(obs["policy/rgb"].max()) <= 1.0
        torch.testing.assert_close(obs["policy/rgb"], _pixels(env.state.obs["obs"], layout))

        runner = OnPolicyRunner(wrapped, train_cfg, log_dir=None, device="cpu")
        actor, critic = runner.alg.actor, runner.alg.critic
        assert isinstance(actor, CNNModel)
        assert actor.obs_groups_2d == ["policy/rgb"]
        assert actor.obs_groups == ["policy"]
        assert critic.obs_groups_2d == ["policy/rgb"]
        first_conv = next(iter(actor.cnns["policy/rgb"].parameters()))
        before = first_conv.detach().clone()

        runner.learn(num_learning_iterations=2)

        stored = runner.alg.storage.observations
        # The rollout stored every image as a (batch, channels, height, width) entry.
        assert tuple(stored["policy/rgb"].shape) == (4, _NUM_ENVS, 3, _HEIGHT, _WIDTH)
        assert tuple(stored["policy"].shape) == (4, _NUM_ENVS, vector_width)
        assert stored["policy/rgb"].shape[0] == train_cfg["num_steps_per_env"]
        assert bool(torch.isfinite(stored["policy/rgb"]).all())
        assert float(stored["policy/rgb"].min()) >= 0.0
        assert float(stored["policy/rgb"].max()) <= 1.0
        # The PPO update changed the encoder that consumes the camera image.
        assert not torch.equal(first_conv.detach(), before)

        # Inference runs the way playback does: under inference mode.
        policy = runner.get_inference_policy(device="cpu")
        with torch.inference_mode():
            actions = policy(wrapped.get_observations())
        assert actions.shape == (_NUM_ENVS, 1)
        assert bool(torch.isfinite(actions).all())
    finally:
        env.close()
        backend.close()


def test_mlp_models_keep_reading_the_flattened_pixels(tmp_path: Path) -> None:
    env, backend = _build_env(tmp_path)
    train_cfg = _train_cfg(image_obs=False)
    try:
        assert resolve_image_obs_models(train_cfg) == ImageObsModels()
        (layout,) = get_obs_image_spec(env)["obs"]

        wrapped = RslRlVecEnvAdapter(
            env, device="cpu", image_obs_models=resolve_image_obs_models(train_cfg)
        )
        obs = wrapped.get_observations()

        assert set(obs.keys(True, True)) == {"actor", "policy"}
        assert obs["policy"].shape == (_NUM_ENVS, 1 + 3 * _HEIGHT * _WIDTH)
        torch.testing.assert_close(obs["policy"], env.state.obs["obs"])
        pixels = obs["policy"][:, layout.offset :].reshape(_NUM_ENVS, _HEIGHT, _WIDTH, 3)
        assert float(pixels.min()) >= 0.0
        assert float(pixels.max()) <= 1.0
        # The camera follows the slide: the image differs once the sphere moved.
        initial = _pixels(env.state.obs["obs"], layout).clone()
        for _ in range(12):
            env.step(torch.ones((_NUM_ENVS, 1)))
        assert not torch.equal(_pixels(env.state.obs["obs"], layout), initial)

        runner = OnPolicyRunner(wrapped, train_cfg, log_dir=None, device="cpu")
        runner.learn(num_learning_iterations=1)

        assert not isinstance(runner.alg.actor, CNNModel)
        assert tuple(runner.alg.storage.observations["policy"].shape) == (
            4,
            _NUM_ENVS,
            1 + 3 * _HEIGHT * _WIDTH,
        )
    finally:
        env.close()
        backend.close()
