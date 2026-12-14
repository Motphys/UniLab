# Derived from google/brax @ v0.14.2, brax/training/networks.py (CNN, MLP,
# VisionMLP) and brax/training/agents/ppo/networks_vision.py, and from
# google-deepmind/mujoco_playground @ 6f0fd18,
# rss2025/mujoco_playground/config/manipulation_params.py
# (brax_vision_ppo_config). Copyright 2026 Google LLC.
# Modified by UniLab: the backbone runs in PyTorch as an rsl-rl model, the JAX
# SAME padding is written out explicitly and the tanh-normal output
# distribution stays with rsl-rl; Apache-2.0.
"""Pixel policy models of the Franka pick-cube task.

MuJoCo Playground trains ``PandaPickCubeCartesian`` (``vision=True``) with the
brax vision network of ``brax_vision_ppo_config``: the policy and the value
function read the same single RGB frame and share the architecture:

* two convolution blocks (16 filters at 5x5, then 32 filters at 3x3; stride 2,
  SAME padding, ELU, a 2x2 max pool with stride 2), flattened;
* a 128x128x128 MLP with swish activations.

:class:`PixelModel` ports that backbone for rsl-rl. It derives from
``rsl_rl.models.CNNModel`` so that ``unilab.rl.RslRlVecEnvAdapter`` publishes
the camera image as its own ``(batch, channels, height, width)`` entry, but
builds the encoder itself: ``rsl_rl.modules.CNN`` pools with a 3x3 window and
applies one activation to both the convolutions and the MLP, which cannot
express the upstream geometry. Unlike the stock model, a :class:`PixelModel`
accepts an observation set without a vector group, which is what a pixels-only
policy is.

The output distribution is the one given in ``distribution_cfg`` (rsl-rl
``GaussianDistribution`` by default); upstream uses brax's tanh-normal with a
state-dependent standard deviation.
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
from rsl_rl.models import CNNModel
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import HiddenState
from tensordict import TensorDict

_OUTPUT_CHANNELS = (16, 32)
"""Filters of the two convolution blocks."""

_BLOCKS = len(_OUTPUT_CHANNELS)
"""Convolution blocks; :meth:`PlaygroundVisionCnn.forward` unrolls them."""

_KERNEL_SIZES = (5, 3)
"""Spatial kernel size of each convolution block."""

_STRIDE = 2
"""Stride of each convolution and of each max pool."""

_POOL_SIZE = 2
"""Window of the max pool that follows every convolution."""

_CNN_INIT_GAIN = 1.41421356
"""Orthogonal gain of the convolution kernels (upstream ``cnn_kernel_init``)."""

_HIDDEN_INIT_VARIANCE = 1.0
"""Variance scale of the MLP hidden kernels (upstream ``lecun_uniform``)."""


def _same_padding(size: int, kernel: int, stride: int) -> tuple[int, int]:
    """Return the ``(before, after)`` SAME padding of one spatial dimension.

    SAME keeps ``ceil(size / stride)`` outputs and splits the missing input
    between both sides, the larger part after the input, as JAX does. A stride
    of two over an even size and an odd kernel pads one side only.
    """
    total = max((math.ceil(size / stride) - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


def _lecun_uniform_(weight: torch.Tensor) -> None:
    """Initialize ``weight`` in place with variance ``1 / fan_in``."""
    bound = math.sqrt(3.0 / weight.shape[1])
    with torch.no_grad():
        weight.uniform_(-bound, bound)


def _zero_bias(layer: nn.Conv2d | nn.Linear) -> None:
    """Zero the bias of ``layer``."""
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class PlaygroundVisionCnn(nn.Module):
    """Encoder of the upstream vision policy over one ``(batch, C, H, W)`` image.

    Every block is a stride-2 SAME convolution, ELU and a 2x2 max pool with
    stride 2. A 64x64 image leaves the two blocks at 16x16 and 4x4 and the
    flattened output is ``output_dim`` wide (512 for the upstream image).
    """

    output_channels: int | None = None
    """Always ``None``: the output is flattened (the ``CNNModel`` encoder contract)."""

    def __init__(self, input_dim: tuple[int, int], input_channels: int) -> None:
        """Create the encoder for images of ``input_dim`` ``(height, width)``.

        Args:
            input_dim: Height and width of the input image.
            input_channels: Channels of the input image.
        """
        super().__init__()
        height, width = input_dim
        conv_paddings: list[tuple[int, int, int, int]] = []
        pool_paddings: list[tuple[int, int, int, int]] = []
        convs: list[nn.Conv2d] = []
        channels = input_channels
        for filters, kernel in zip(_OUTPUT_CHANNELS, _KERNEL_SIZES, strict=True):
            top, bottom = _same_padding(height, kernel, _STRIDE)
            left, right = _same_padding(width, kernel, _STRIDE)
            conv_paddings.append((left, right, top, bottom))
            convs.append(nn.Conv2d(channels, filters, kernel_size=kernel, stride=_STRIDE))
            height, width = math.ceil(height / _STRIDE), math.ceil(width / _STRIDE)
            top, bottom = _same_padding(height, _POOL_SIZE, _STRIDE)
            left, right = _same_padding(width, _POOL_SIZE, _STRIDE)
            pool_paddings.append((left, right, top, bottom))
            height, width = math.ceil(height / _STRIDE), math.ceil(width / _STRIDE)
            channels = filters
        if len(convs) != _BLOCKS:
            raise RuntimeError(f"{type(self).__name__}.forward unrolls {_BLOCKS} blocks")
        # Lists, not tuples: TorchScript indexes them by block.
        self.conv_paddings: list[tuple[int, int, int, int]] = conv_paddings
        self.pool_paddings: list[tuple[int, int, int, int]] = pool_paddings
        self.convs = nn.ModuleList(convs)
        # In place on the convolution output: the same values without a second
        # activation-sized write, and the convolution needs only its input to
        # differentiate.
        self.activation = nn.ELU(inplace=True)
        self.pools = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=_POOL_SIZE, stride=_STRIDE) for _ in convs]
        )
        self.output_dim = channels * height * width

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Encode ``image`` into a ``(batch, output_dim)`` latent."""
        # Unrolled: TorchScript indexes a ModuleList with integer literals only.
        hidden = self._pool0(
            self.activation(self.convs[0](nn.functional.pad(image, self.conv_paddings[0])))
        )
        return self._pool1(
            self.activation(self.convs[1](nn.functional.pad(hidden, self.conv_paddings[1])))
        ).flatten(start_dim=1)

    def _pool0(self, hidden: torch.Tensor) -> torch.Tensor:
        """Max-pool the first block, padding first only when its SAME padding is not empty.

        For a 64x64 image the padding is empty, and an explicit pad would only
        copy the activation.
        """
        left, right, top, bottom = self.pool_paddings[0]
        if left == 0 and right == 0 and top == 0 and bottom == 0:
            return self.pools[0](hidden)
        return self.pools[0](nn.functional.pad(hidden, self.pool_paddings[0]))

    def _pool1(self, hidden: torch.Tensor) -> torch.Tensor:
        """Max-pool the second block the way :meth:`_pool0` pools the first."""
        left, right, top, bottom = self.pool_paddings[1]
        if left == 0 and right == 0 and top == 0 and bottom == 0:
            return self.pools[1](hidden)
        return self.pools[1](nn.functional.pad(hidden, self.pool_paddings[1]))

    # `drop=False` keeps the method callable from Python while TorchScript skips it.
    @torch.jit.ignore(drop=False)
    def init_weights(self) -> None:
        """Initialize the kernels orthogonally and the biases to zero."""
        for conv in self.convs:
            if isinstance(conv, nn.Conv2d):
                nn.init.orthogonal_(conv.weight, gain=_CNN_INIT_GAIN)
                _zero_bias(conv)


class PixelModel(CNNModel):
    """Pixel-only or pixel-and-vector policy or value model.

    Every image group of ``obs_groups[obs_set]`` goes through its own
    :class:`PlaygroundVisionCnn`; vector groups, if any, are concatenated after
    the encoder outputs and feed the MLP together with them.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (128, 128, 128),
        activation: str = "swish",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        cnns: nn.ModuleDict | dict[str, nn.Module] | None = None,
        output_init_gain: float | None = None,
    ) -> None:
        """Initialize the model.

        Args:
            obs: Observation dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set to use for this model (for example ``actor`` or ``critic``).
            output_dim: Dimension of the output.
            hidden_dims: Hidden dimensions of the MLP.
            activation: Activation function of the MLP.
            obs_normalization: Whether to normalize vector observations before the MLP.
            distribution_cfg: Configuration of the output distribution; ``None`` is deterministic.
            cnns: Encoders to reuse (one per image group); ``None`` creates new ones.
            output_init_gain: Orthogonal gain of the output layer; ``None`` initializes it
                like the hidden layers.
        """
        self._get_obs_dim(obs, obs_groups, obs_set)
        # Same as CNNModel.__init__, without its stock rsl_rl.modules.CNN.
        encoders: dict[str, PlaygroundVisionCnn] = (
            {
                group: PlaygroundVisionCnn(self.obs_dims_2d[index], self.obs_channels_2d[index])
                for index, group in enumerate(self.obs_groups_2d)
            }
            if cnns is None
            else {group: cast(PlaygroundVisionCnn, cnn) for group, cnn in cnns.items()}
        )
        self.cnn_latent_dim = 0
        for encoder in encoders.values():
            if encoder.output_channels is not None:
                raise ValueError("The output of the CNN must be flattened before the MLP.")
            self.cnn_latent_dim += encoder.output_dim
        MLPModel.__init__(
            self,
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        self.cnns = nn.ModuleDict(encoders)
        self._init_weights(output_init_gain)

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState | None = None,
    ) -> torch.Tensor:
        """Return the normalized vector groups followed by the encoder outputs."""
        latent = [cast(nn.Module, self.cnns[group])(obs[group]) for group in self.obs_groups_2d]
        if self.obs_groups:
            latent.insert(0, MLPModel.get_latent(self, obs, masks, hidden_state))
        return torch.cat(latent, dim=-1)

    def _init_weights(self, output_init_gain: float | None) -> None:
        """Apply the upstream initialization: orthogonal convolutions, LeCun-uniform MLP."""
        for encoder in self.cnns.values():
            cast(PlaygroundVisionCnn, encoder).init_weights()
        linears = [layer for layer in self.mlp if isinstance(layer, nn.Linear)]
        for layer in linears[:-1]:
            _lecun_uniform_(layer.weight)
            _zero_bias(layer)
        output = linears[-1]
        if output_init_gain is None:
            _lecun_uniform_(output.weight)
        else:
            nn.init.orthogonal_(output.weight, gain=output_init_gain)
        _zero_bias(output)


__all__ = ["PlaygroundVisionCnn", "PixelModel"]
