"""Image-shaped observation groups at the public RSL-RL adapter boundary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from rsl_rl.models import CNNModel

from unilab.base.contracts.observations import ImageTermLayout
from unilab.rl import ImageObsModels as ExportedImageObsModels
from unilab.rl import RslRlVecEnvAdapter
from unilab.rl import resolve_image_obs_models as exported_resolver
from unilab.rl.adapters.rsl_rl.vec_env import ImageObsModels, resolve_image_obs_models

_CHANNELS, _HEIGHT, _WIDTH = 3, 2, 2
_FRAME = _CHANNELS * _HEIGHT * _WIDTH


@pytest.fixture(params=["cpu", "mps"])
def policy_device(request):
    if request.param == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Apple MPS is unavailable")
    return request.param


def _flatten(images: torch.Tensor) -> torch.Tensor:
    """Flatten ``(batch, frames, channels, height, width)`` row-major per frame."""
    return images.permute(0, 1, 3, 4, 2).reshape(images.shape[0], -1)


class _ImageEnv:
    """``obs`` = [2 joints, image stack, 1 prop]; ``critic`` = [image stack, 1 flag]."""

    device = torch.device("cpu")
    num_envs = 2

    def __init__(self, *, history: int = 1, critic: bool = True, image_only: bool = False):
        generator = torch.Generator().manual_seed(11)
        self.cfg = SimpleNamespace(max_episode_seconds=10.0, ctrl_dt=0.02)
        self.observation_space = SimpleNamespace(shape=(1,))
        self.action_space = SimpleNamespace(shape=(1,))
        self.history = history
        self.rgb = torch.randn(2, history, _CHANNELS, _HEIGHT, _WIDTH, generator=generator)
        self.joints = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.prop = torch.tensor([[5.0], [6.0]])
        obs = _flatten(self.rgb)
        if not image_only:
            obs = torch.cat((self.joints, obs, self.prop), dim=-1)
        groups = {"obs": obs}
        layouts = {
            "obs": (
                ImageTermLayout(
                    "rgb", 0 if image_only else 2, (_CHANNELS, _HEIGHT, _WIDTH), history
                ),
            )
        }
        if critic:
            self.critic_rgb = torch.randn(
                2, history, _CHANNELS, _HEIGHT, _WIDTH, generator=generator
            )
            groups["critic"] = torch.cat(
                (_flatten(self.critic_rgb), torch.tensor([[7.0], [8.0]])), dim=-1
            )
            layouts["critic"] = (ImageTermLayout("rgb", 0, (_CHANNELS, _HEIGHT, _WIDTH), history),)
        self.obs_groups_spec = {name: values.shape[-1] for name, values in groups.items()}
        self.obs_image_spec = layouts
        self.state = SimpleNamespace(
            obs=groups,
            reward=torch.tensor([0.25, 0.5]),
            terminated=torch.tensor([False, False]),
            truncated=torch.tensor([False, False]),
            info={},
        )

    @property
    def stacked_rgb(self) -> torch.Tensor:
        """The image entry the adapter must publish: frames oldest first on channels."""
        return self.rgb.reshape(2, self.history * _CHANNELS, _HEIGHT, _WIDTH)

    @property
    def stacked_critic_rgb(self) -> torch.Tensor:
        return self.critic_rgb.reshape(2, self.history * _CHANNELS, _HEIGHT, _WIDTH)

    def reset(self):
        return self.state.obs, {}

    def step(self, actions):
        self.last_action = actions
        return self.state

    def close(self):
        pass


def test_default_adapter_keeps_flat_entries() -> None:
    env = _ImageEnv()
    wrapped = RslRlVecEnvAdapter(env)

    obs = wrapped.get_observations()

    assert set(obs.keys(True, True)) == {"actor", "policy", "critic"}
    for key, source in (
        ("actor", env.state.obs["obs"]),
        ("policy", env.state.obs["obs"]),
        ("critic", env.state.obs["critic"]),
    ):
        assert obs[key].shape == source.shape
        torch.testing.assert_close(obs[key], source)


def test_cnn_actor_splits_policy_images_and_keeps_mlp_critic_flat() -> None:
    env = _ImageEnv()
    wrapped = RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(actor=True))

    obs = wrapped.get_observations()

    assert set(obs.keys(True, True)) == {"actor", "policy", "critic", "actor/rgb", "policy/rgb"}
    expected_vector = torch.cat((env.joints, env.prop), dim=-1)
    for key in ("actor", "policy"):
        torch.testing.assert_close(obs[key], expected_vector)
        torch.testing.assert_close(obs[f"{key}/rgb"], env.stacked_rgb)
    assert obs["policy/rgb"].shape == (2, _CHANNELS, _HEIGHT, _WIDTH)
    torch.testing.assert_close(obs["critic"], env.state.obs["critic"])


def test_cnn_critic_splits_critic_images() -> None:
    env = _ImageEnv()
    wrapped = RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(critic=True))

    obs = wrapped.get_observations()

    assert set(obs.keys(True, True)) == {"actor", "policy", "critic", "critic/rgb"}
    torch.testing.assert_close(obs["critic"], torch.tensor([[7.0], [8.0]]))
    torch.testing.assert_close(obs["critic/rgb"], env.stacked_critic_rgb)
    torch.testing.assert_close(obs["actor"], env.state.obs["obs"])


def test_both_models_split_their_own_groups() -> None:
    env = _ImageEnv()
    wrapped = RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(actor=True, critic=True))

    obs = wrapped.get_observations()

    assert set(obs.keys(True, True)) == {
        "actor",
        "policy",
        "critic",
        "actor/rgb",
        "policy/rgb",
        "critic/rgb",
    }


def test_image_only_group_leaves_a_zero_width_vector() -> None:
    env = _ImageEnv(critic=False, image_only=True)
    wrapped = RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(actor=True))

    obs = wrapped.get_observations()

    assert obs["policy"].shape == (2, 0)
    assert obs["actor"].shape == (2, 0)
    torch.testing.assert_close(obs["policy/rgb"], env.stacked_rgb)


@pytest.mark.parametrize("history", [2, 3])
def test_frame_history_is_stacked_along_the_channel_axis(history: int) -> None:
    env = _ImageEnv(history=history, critic=False)
    wrapped = RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(actor=True))

    image = wrapped.get_observations()["policy/rgb"]

    assert image.shape == (2, history * _CHANNELS, _HEIGHT, _WIDTH)
    torch.testing.assert_close(image, env.stacked_rgb)
    for frame in range(history):
        torch.testing.assert_close(
            image[:, frame * _CHANNELS : (frame + 1) * _CHANNELS], env.rgb[:, frame]
        )


def test_actor_mode_splits_the_actor_group() -> None:
    env = _ImageEnv(critic=False)
    wrapped = RslRlVecEnvAdapter(
        env, policy_obs_mode="actor", image_obs_models=ImageObsModels(actor=True)
    )

    obs = wrapped.get_observations()

    assert set(obs.keys(True, True)) == {"actor", "policy", "actor/rgb", "policy/rgb"}
    torch.testing.assert_close(obs["policy/rgb"], env.stacked_rgb)
    assert obs["policy"].shape == (2, 3)


def test_images_are_published_through_reset_step_and_policy_device(policy_device) -> None:
    env = _ImageEnv(critic=False)
    wrapped = RslRlVecEnvAdapter(
        env, device=policy_device, image_obs_models=ImageObsModels(actor=True)
    )
    action = torch.zeros((2, 1), device=policy_device)

    reset_obs, _ = wrapped.reset()
    step_obs, _, _, _ = wrapped.step(action)

    for obs in (reset_obs, step_obs):
        assert obs["policy/rgb"].device.type == policy_device
        assert obs["policy/rgb"].dtype == torch.float32
        torch.testing.assert_close(obs["policy/rgb"].cpu(), env.stacked_rgb)


@pytest.mark.parametrize(
    "layout",
    [
        ImageTermLayout("rgb", 4, (_CHANNELS, _HEIGHT, _WIDTH)),
        ImageTermLayout("rgb", 2, (_CHANNELS, _HEIGHT, _WIDTH), history_length=2),
    ],
    ids=["past-group-end", "past-group-end-with-history"],
)
def test_adapter_rejects_image_layouts_outside_their_group(layout: ImageTermLayout) -> None:
    env = _ImageEnv()
    env.obs_image_spec = {"obs": (layout,)}

    with pytest.raises(ValueError, match="leaves the"):
        RslRlVecEnvAdapter(env)


def test_adapter_rejects_overlapping_image_layouts() -> None:
    env = _ImageEnv()
    env.obs_image_spec = {
        "obs": (
            ImageTermLayout("first", 0, (_CHANNELS, _HEIGHT, _WIDTH)),
            ImageTermLayout("second", _FRAME - 1, (_CHANNELS, _HEIGHT, _WIDTH)),
        )
    }

    with pytest.raises(ValueError, match="overlaps the previous term"):
        RslRlVecEnvAdapter(env)


def test_adapter_rejects_image_layouts_of_an_unknown_group() -> None:
    env = _ImageEnv()
    env.obs_image_spec = {"privileged": env.obs_image_spec["obs"]}

    with pytest.raises(KeyError, match="unknown observation group"):
        RslRlVecEnvAdapter(env)


def _env_with_second_policy_group() -> _ImageEnv:
    """``aux`` repeats the image of ``obs`` under another term name, plus a column."""
    env = _ImageEnv(critic=False)
    env.state.obs["aux"] = torch.cat((env.state.obs["obs"], torch.tensor([[9.0], [10.0]])), dim=-1)
    env.obs_groups_spec = {"obs": 15, "aux": 16}
    return env


def test_images_of_every_non_critic_group_feed_the_policy_entry() -> None:
    env = _env_with_second_policy_group()
    env.obs_image_spec["aux"] = (ImageTermLayout("depth", 2, (_CHANNELS, _HEIGHT, _WIDTH)),)
    wrapped = RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(actor=True))

    obs = wrapped.get_observations()

    assert set(obs.keys(True, True)) == {
        "actor",
        "policy",
        "actor/rgb",
        "policy/rgb",
        "policy/depth",
    }
    torch.testing.assert_close(
        obs["policy"],
        torch.cat(
            (env.joints, env.prop, env.joints, env.prop, torch.tensor([[9.0], [10.0]])), dim=-1
        ),
    )
    torch.testing.assert_close(obs["policy/depth"], env.stacked_rgb)


def test_adapter_rejects_colliding_image_names_across_policy_groups() -> None:
    env = _env_with_second_policy_group()
    env.obs_image_spec["aux"] = env.obs_image_spec["obs"]

    with pytest.raises(ValueError, match="'policy/rgb' is published twice"):
        RslRlVecEnvAdapter(env, image_obs_models=ImageObsModels(actor=True))


class _VisionCNN(CNNModel):
    """A task-owned CNN model: derives from ``rsl_rl.models.CNNModel``."""


@pytest.mark.parametrize(
    ("algo_config", "expected"),
    [
        (
            {
                "actor": {"class_name": "rsl_rl.models.MLPModel"},
                "critic": {"class_name": "rsl_rl.models.MLPModel"},
            },
            ImageObsModels(),
        ),
        (
            {
                "actor": {"class_name": "rsl_rl.models.CNNModel"},
                "critic": {"class_name": "rsl_rl.models.MLPModel"},
            },
            ImageObsModels(actor=True),
        ),
        (
            {
                "actor": {"class_name": "rsl_rl.models:CNNModel"},
                "critic": {"class_name": "CNNModel"},
            },
            ImageObsModels(actor=True, critic=True),
        ),
        (
            {
                "actor": {"class_name": f"{__name__}:_VisionCNN"},
                "critic": {"class_name": "no.such.module:Model"},
            },
            ImageObsModels(actor=True),
        ),
        ({"actor": {}, "critic": None}, ImageObsModels()),
        ({}, ImageObsModels()),
    ],
)
def test_resolve_image_obs_models_follows_the_rsl_rl_model_classes(
    algo_config: dict[str, Any], expected: ImageObsModels
) -> None:
    assert resolve_image_obs_models(algo_config) == expected


def test_image_obs_models_are_exported_from_unilab_rl() -> None:
    assert ExportedImageObsModels is ImageObsModels
    assert exported_resolver is resolve_image_obs_models
