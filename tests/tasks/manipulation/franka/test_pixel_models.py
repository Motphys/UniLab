"""Pixel policy models of the Franka pick-cube task.

The models port the vision network that MuJoCo Playground's
``brax_vision_ppo_config`` selects: two convolution blocks and a 128x128x128
swish MLP over one 64x64 RGB frame.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.modules.distribution import GaussianDistribution
from tensordict import TensorDict

from unilab.rl.adapters.rsl_rl.vec_env import ImageObsModels, resolve_image_obs_models
from unilab.tasks.manipulation.franka.pixel_models import PixelModel, PlaygroundVisionCnn

IMAGE_SHAPE = (3, 64, 64)
LATENT_DIM = 512
OWNER = "unilab.tasks.manipulation.franka.pixel_models.PixelModel"


def _obs(entry: str, batch: int, channels: int = 3, size: int = 64) -> TensorDict:
    return TensorDict({entry: torch.rand(batch, channels, size, size)}, batch_size=batch)


def _linears(model: PixelModel) -> list[nn.Linear]:
    return [layer for layer in model.mlp if isinstance(layer, nn.Linear)]


def _upstream_pipeline(image: torch.Tensor, encoder: PlaygroundVisionCnn) -> torch.Tensor:
    """Stride-2 SAME convolution, ELU and 2x2/2 max pooling, block by block."""
    hidden = image
    for conv, conv_pad, pool_pad in zip(
        encoder.convs, encoder.conv_paddings, encoder.pool_paddings, strict=True
    ):
        hidden = F.elu(conv(F.pad(hidden, conv_pad)))
        hidden = F.max_pool2d(F.pad(hidden, pool_pad), 2, 2)
    return hidden.flatten(start_dim=1)


@pytest.mark.parametrize(
    ("size", "conv_paddings", "pool_paddings", "latent_dim"),
    [
        # 64 -> conv 32 -> pool 16 -> conv 8 -> pool 4, times 32 filters. SAME
        # padding puts the larger part after the input: (1, 2) for 5x5/2 over
        # 64 and (0, 1) for 3x3/2 over 16.
        (64, ((1, 2, 1, 2), (0, 1, 0, 1)), ((0, 0, 0, 0), (0, 0, 0, 0)), 512),
        # 33 -> conv 17 -> pool 9 -> conv 5 -> pool 3.
        (33, ((2, 2, 2, 2), (1, 1, 1, 1)), ((0, 1, 0, 1), (0, 1, 0, 1)), 288),
    ],
)
def test_encoder_is_the_upstream_cnn(
    size: int,
    conv_paddings: tuple[tuple[int, int, int, int], ...],
    pool_paddings: tuple[tuple[int, int, int, int], ...],
    latent_dim: int,
) -> None:
    torch.manual_seed(11)
    encoder = PlaygroundVisionCnn((size, size), 3)
    image = torch.rand(4, 3, size, size)

    assert [
        (conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride)
        for conv in encoder.convs
    ] == [
        (3, 16, (5, 5), (2, 2)),
        (16, 32, (3, 3), (2, 2)),
    ]
    assert tuple(encoder.conv_paddings) == conv_paddings
    assert tuple(encoder.pool_paddings) == pool_paddings
    assert all(isinstance(pool, nn.MaxPool2d) and pool.kernel_size == 2 for pool in encoder.pools)
    assert isinstance(encoder.activation, nn.ELU)
    assert encoder.output_channels is None
    assert encoder.output_dim == latent_dim
    torch.testing.assert_close(encoder(image), _upstream_pipeline(image, encoder))
    assert encoder(image).shape == (4, latent_dim)


def test_skipped_pool_padding_and_in_place_elu_keep_the_upstream_cnn() -> None:
    """The empty pool padding is skipped and the ELU runs in place: the forward
    is the same to the last bit, and the gradient up to summation order."""
    torch.manual_seed(11)
    encoder = PlaygroundVisionCnn(IMAGE_SHAPE[1:], IMAGE_SHAPE[0])
    reference = copy.deepcopy(encoder)
    assert tuple(encoder.pool_paddings[0]) == (0, 0, 0, 0)
    assert isinstance(encoder.activation, nn.ELU) and encoder.activation.inplace
    image = torch.rand(4, *IMAGE_SHAPE, requires_grad=True)
    reference_image = image.detach().clone().requires_grad_(True)
    cotangent = torch.rand(4, encoder.output_dim)

    latent = encoder(image)
    reference_latent = _upstream_pipeline(reference_image, reference)
    (latent * cotangent).sum().backward()
    (reference_latent * cotangent).sum().backward()

    torch.testing.assert_close(latent, reference_latent, rtol=0, atol=0)
    torch.testing.assert_close(image.grad, reference_image.grad)
    for conv, reference_conv in zip(encoder.convs, reference.convs, strict=True):
        assert conv.weight.grad is not None and reference_conv.weight.grad is not None
        torch.testing.assert_close(conv.weight.grad, reference_conv.weight.grad)
        torch.testing.assert_close(conv.bias.grad, reference_conv.bias.grad)


def test_stock_encoder_cannot_express_the_upstream_pool() -> None:
    """rsl_rl.modules.CNN pools with a 3x3 window; upstream pools 2x2."""
    from rsl_rl.modules import CNN

    stock = CNN(
        input_dim=(64, 64),
        input_channels=3,
        output_channels=[16, 32],
        kernel_size=[5, 3],
        stride=[2, 2],
        padding="zeros",
        activation="elu",
        max_pool=True,
    )

    pools = [layer for layer in stock if isinstance(layer, nn.MaxPool2d)]
    assert [pool.kernel_size for pool in pools] == [3, 3]


def test_model_outputs_actions_from_pixels_only() -> None:
    obs = _obs("actor/rgb", 8)
    torch.manual_seed(7)
    model = PixelModel(
        obs,
        {"actor": ["actor/rgb"]},
        "actor",
        3,
        distribution_cfg={"class_name": GaussianDistribution, "init_std": 1.0},
    )

    assert isinstance(model.cnns["actor/rgb"], PlaygroundVisionCnn)
    assert model.obs_groups == []
    assert model.get_latent(obs).shape == (8, LATENT_DIM)
    deterministic = model(obs)
    assert deterministic.shape == (8, 3)
    torch.testing.assert_close(deterministic, model(obs))
    sampled = model(obs, stochastic_output=True)
    assert sampled.shape == (8, 3)
    assert not torch.equal(sampled, deterministic)
    assert model.get_output_log_prob(sampled).shape == (8,)
    # Three hidden layers of 128 with swish, then a linear output.
    assert [(layer.in_features, layer.out_features) for layer in _linears(model)] == [
        (LATENT_DIM, 128),
        (128, 128),
        (128, 128),
        (128, 3),
    ]
    assert all(isinstance(layer, nn.SiLU) for layer in model.mlp if layer not in _linears(model))


def test_model_accepts_vector_groups_beside_the_image() -> None:
    obs = TensorDict(
        {"actor/rgb": torch.rand(5, *IMAGE_SHAPE), "actor": torch.randn(5, 7)}, batch_size=5
    )
    torch.manual_seed(7)
    model = PixelModel(obs, {"actor": ["actor", "actor/rgb"]}, "actor", 3, distribution_cfg=None)

    assert model.obs_groups == ["actor"]
    latent = model.get_latent(obs)
    assert latent.shape == (5, LATENT_DIM + 7)
    # Vector groups come first, as in rsl_rl.models.CNNModel.
    torch.testing.assert_close(latent[:, :7], obs["actor"])
    assert model(obs).shape == (5, 3)


def test_value_model_is_deterministic() -> None:
    obs = _obs("critic/rgb", 6)
    torch.manual_seed(7)
    critic = PixelModel(obs, {"critic": ["critic/rgb"]}, "critic", 1)

    assert critic.distribution is None
    assert critic(obs).shape == (6, 1)
    assert [layer.out_features for layer in _linears(critic)] == [128, 128, 128, 1]


def test_weights_follow_the_upstream_initializers() -> None:
    torch.manual_seed(7)
    actor = PixelModel(
        _obs("actor/rgb", 4),
        {"actor": ["actor/rgb"]},
        "actor",
        3,
        distribution_cfg={"class_name": GaussianDistribution},
        output_init_gain=0.2,
    )
    critic = PixelModel(_obs("critic/rgb", 4), {"critic": ["critic/rgb"]}, "critic", 1)

    for model, output_gain in ((actor, 0.2), (critic, None)):
        (encoder,) = model.cnns.values()
        for conv in encoder.convs:
            # Orthogonal kernels with gain sqrt(2): variance 2 / fan_in.
            kernel = conv.weight.flatten(1)
            torch.testing.assert_close(
                kernel @ kernel.T, 2.0 * torch.eye(kernel.shape[0]), atol=1e-4, rtol=1e-4
            )
            assert torch.count_nonzero(conv.bias) == 0
        linears = _linears(model)
        for layer in linears[:-1]:
            # LeCun uniform: variance 1 / fan_in, zero bias.
            bound = math.sqrt(3.0 / layer.in_features)
            assert float(layer.weight.detach().abs().max()) <= bound
            assert layer.weight.var().item() == pytest.approx(1.0 / layer.in_features, rel=0.1)
            assert torch.count_nonzero(layer.bias) == 0
        output = linears[-1].weight.detach()
        if output_gain is not None:
            torch.testing.assert_close(
                output @ output.T,
                output_gain**2 * torch.eye(output.shape[0]),
                atol=1e-5,
                rtol=1e-4,
            )
        else:
            assert float(output.abs().max()) <= math.sqrt(3.0 / output.shape[1])
        assert torch.count_nonzero(linears[-1].bias) == 0

    # The actor and the critic do not share an encoder.
    assert actor.cnns["actor/rgb"] is not critic.cnns["critic/rgb"]


def test_policy_actor_exports_to_torchscript() -> None:
    """rsl_rl's `export_policy_to_jit` scripts `as_jit()`, encoder included."""
    torch.manual_seed(7)
    actor = PixelModel(
        _obs("actor/rgb", 3),
        {"actor": ["actor/rgb"]},
        "actor",
        3,
        distribution_cfg={"class_name": GaussianDistribution},
    )
    image = torch.rand(3, *IMAGE_SHAPE)
    expected = actor(TensorDict({"actor/rgb": image}, batch_size=3))

    scripted = torch.jit.script(actor.as_jit())

    # The vector entry is empty for a pixels-only policy.
    torch.testing.assert_close(scripted(torch.zeros(3, 0), [image]), expected)


def test_shared_encoders_are_reused() -> None:
    torch.manual_seed(7)
    actor = PixelModel(
        _obs("actor/rgb", 2),
        {"actor": ["actor/rgb"]},
        "actor",
        3,
        distribution_cfg={"class_name": GaussianDistribution},
    )
    critic = PixelModel(
        _obs("critic/rgb", 2),
        {"critic": ["critic/rgb"]},
        "critic",
        1,
        cnns={"critic/rgb": actor.cnns["actor/rgb"]},
    )

    assert critic.cnns["critic/rgb"] is actor.cnns["actor/rgb"]
    assert critic.cnn_latent_dim == LATENT_DIM


def test_adapter_publishes_images_for_the_model() -> None:
    pixels_actor = resolve_image_obs_models(
        {"actor": {"class_name": OWNER}, "critic": {"class_name": "rsl_rl.models.MLPModel"}}
    )
    pixels_critic = resolve_image_obs_models({"critic": {"class_name": OWNER}})
    mlp = resolve_image_obs_models({"actor": {"class_name": "rsl_rl.models.MLPModel"}})

    assert pixels_actor == ImageObsModels(actor=True, critic=False)
    assert pixels_critic == ImageObsModels(actor=False, critic=True)
    assert mlp == ImageObsModels()
