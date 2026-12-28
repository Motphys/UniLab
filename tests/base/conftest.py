"""Shared platform profiles for device and factory tests."""

from __future__ import annotations

import dataclasses

import pytest


@pytest.fixture
def cuda_host_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise CUDA-only host routing with either UniSim dependency profile."""
    from unilab.base import backend_factory, process_device

    profiles = process_device.get_tensor_platform_profiles()
    if "libuipc" not in profiles:
        bridge = dataclasses.replace(profiles["mujoco"], adapter="libuipc", torch_devices=("cuda",))
        inventory = {**profiles, "libuipc": bridge}
        for module in (backend_factory, process_device):
            monkeypatch.setattr(module, "get_tensor_platform_profiles", lambda: inventory)
