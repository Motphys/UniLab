"""Tests for unilab.base.contracts.observations.

Ported from unilab_rl ``tests/utils/test_observations.py`` (itself adapted from
UniLab's pre-split ``tests/utils/test_obs_utils.py``).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from unilab.base.contracts.observations import (
    ImageTermLayout,
    get_obs_dims,
    image_from_flat,
    split_obs_dict,
)


class TestSplitObsDict:
    """Unit tests for split_obs_dict."""

    def test_with_critic(self):
        obs = {"obs": np.ones((4, 8)), "critic": np.full((4, 3), 2.0)}
        obs_arr, critic_arr = split_obs_dict(obs)
        assert obs_arr.shape == (4, 8)
        assert critic_arr is not None
        assert critic_arr.shape == (4, 3)
        np.testing.assert_array_equal(obs_arr, 1.0)
        np.testing.assert_array_equal(critic_arr, 2.0)

    def test_no_critic(self):
        obs = {"obs": np.ones((4, 8))}
        obs_arr, critic_arr = split_obs_dict(obs)
        assert obs_arr.shape == (4, 8)
        assert critic_arr.shape == (4, 8)
        np.testing.assert_array_equal(critic_arr, obs_arr)


class TestGetObsDims:
    """Unit tests for get_obs_dims."""

    def test_with_critic(self):
        spec = {"obs": 49, "critic": 52}
        obs_dim, critic_dim = get_obs_dims(spec)
        assert obs_dim == 49
        assert critic_dim == 52

    def test_no_critic(self):
        spec = {"obs": 49}
        obs_dim, critic_dim = get_obs_dims(spec)
        assert obs_dim == 49
        assert critic_dim == 49


class TestImageTermLayout:
    """Unit tests for the flattened image term layout."""

    def test_size_counts_frames_and_pixels(self):
        layout = ImageTermLayout(name="rgb", offset=4, shape=(3, 6, 8), history_length=2)

        assert layout.size == 2 * 3 * 6 * 8

    def test_default_history_is_one_frame(self):
        assert ImageTermLayout(name="rgb", offset=0, shape=(4, 2, 2)).size == 16

    def test_is_frozen(self):
        layout = ImageTermLayout(name="rgb", offset=0, shape=(3, 2, 2))
        with pytest.raises(AttributeError):
            layout.offset = 4  # type: ignore[misc]


class TestImageFromFlat:
    """Unit tests for the flattened-group to (batch, channels, height, width) view."""

    @pytest.mark.parametrize("history", [1, 3])
    def test_returns_channel_first_frames_oldest_first(self, history: int):
        batch, channels, height, width = 2, 3, 2, 4
        size = history * channels * height * width
        values = torch.arange(batch * (size + 2), dtype=torch.float32).reshape(batch, size + 2)
        layout = ImageTermLayout(
            name="rgb", offset=1, shape=(channels, height, width), history_length=history
        )

        image = image_from_flat(values, layout)

        assert image.shape == (batch, history * channels, height, width)
        frames = values[:, 1 : 1 + size].reshape(batch, history, height, width, channels)
        torch.testing.assert_close(image, frames.permute(0, 1, 4, 2, 3).reshape(image.shape))
        # Channel ``frame * channels + channel`` is that channel of that frame at
        # the row-major pixel (row 1, column 3).
        for frame in range(history):
            for channel in range(channels):
                column = 1 + frame * channels * height * width + (1 * width + 3) * channels
                assert image[1, frame * channels + channel, 1, 3] == values[1, column + channel]

    def test_single_frame_is_a_view_of_the_group(self):
        values = torch.arange(2 * 14, dtype=torch.float32).reshape(2, 14)
        layout = ImageTermLayout(name="depth", offset=2, shape=(4, 1, 3))

        image = image_from_flat(values, layout)

        assert image.data_ptr() == values[:, 2:].data_ptr()
        values[0, 2] = 99.0
        assert image[0, 0, 0, 0] == 99.0

    def test_frame_stack_is_a_fresh_tensor(self):
        values = torch.arange(2 * 24, dtype=torch.float32).reshape(2, 24)
        layout = ImageTermLayout(name="rgb", offset=0, shape=(3, 2, 2), history_length=2)

        image = image_from_flat(values, layout)

        assert image.data_ptr() != values.data_ptr()
        assert image.data_ptr() != values.data_ptr()


def test_image_layout_names_are_exported_from_the_contracts_package() -> None:
    import unilab.base.contracts as contracts

    assert contracts.ImageTermLayout is ImageTermLayout
    assert contracts.image_from_flat is image_from_flat
