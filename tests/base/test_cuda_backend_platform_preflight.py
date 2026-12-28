"""Host-free platform and affinity checks for CUDA-only tensor backends."""

from __future__ import annotations

import sys

import pytest
import torch

import unilab.base.backend_factory as backend_factory
from unilab.base.base import EnvCfg
from unilab.base.process_device import (
    configure_backend_process_device,
    requested_cuda_only_device,
    resolve_backend_process_device,
)
from unilab.base.scene import SceneCfg


class _Scene:
    def __init__(self) -> None:
        self.model_file = "robot.xml"
        self.visual_model_file = None
        self.fragment_files: list[str] = []
        self.entity_assets: list[object] = []
        self.entity_variant = None


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch):
    set_calls: list[int] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", set_calls.append)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    return set_calls


@pytest.fixture
def backend_calls(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        backend_factory,
        "ensure_robot_assets_for_paths",
        lambda paths: None,
    )
    monkeypatch.setattr(
        backend_factory.unisim,
        "create_backend",
        lambda *args, **kwargs: calls.append({"args": args, "kwargs": kwargs}) or object(),
    )
    return calls


@pytest.mark.parametrize("engine", ["newton", "libuipc", "isaacsim"])
def test_coupled_scene_uses_normal_adapter_options(engine):
    import unisim

    if not hasattr(unisim, "DeformableMesh"):
        pytest.skip("Requires paired UniSim FEM contract")
    mesh = unisim.DeformableMesh(
        "tet", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2, 3]]
    )
    cfg = EnvCfg(
        scene=SceneCfg(model_file="arm.xml"),
        newton_device="cuda:0",
        libuipc_device_id=0,
        isaacsim_device_id=0,
        isaacsim_worker_timeout_s=45,
    )
    expected = backend_factory.env_backend_kwargs(cfg, engine)
    cfg.scene = SceneCfg(model_file="arm.xml", deformable_meshes=(mesh,))
    assert expected and all(key.startswith(engine + "_") for key in expected)
    assert backend_factory.env_backend_kwargs(cfg, engine) == expected


def test_host_bridge_backends_do_not_require_torch_cuda(
    monkeypatch: pytest.MonkeyPatch,
    backend_calls: list[dict[str, object]],
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    for backend in ("mujoco", "motrix"):
        backend_factory.create_backend(backend, _Scene(), 1, 0.005)

    assert len(backend_calls) == 2


@pytest.mark.parametrize(
    ("backend_type", "kwargs", "runtime_case", "reason"),
    [
        ("mtxwarp", {"mtxwarp_device": "cpu"}, "valid", "not supported"),
        ("mtxwarp", {"mtxwarp_device": "mps"}, "valid", "not supported"),
        ("mjwarp", {}, "darwin", "macOS"),
        ("mjwarp", {}, "hip", "ROCm/HIP"),
        ("newton", {"newton_device": "cuda:0"}, "hip", "ROCm/HIP"),
        ("isaacsim", {"isaacsim_device_id": 0}, "hip", "ROCm/HIP"),
        ("libuipc", {"libuipc_device_id": 0}, "hip", "ROCm/HIP"),
        ("libuipc", {"libuipc_device_id": 0}, "unavailable", "unavailable"),
        ("mtxwarp", {"mtxwarp_device": "cuda:0"}, "hip", "ROCm/HIP"),
        ("mjwarp", {}, "unavailable", "unavailable"),
        ("mtxwarp", {"mtxwarp_device": "cuda:2"}, "valid", "out of range"),
        ("mtxwarp", {"mtxwarp_device": "cuda:not-an-index"}, "valid", "not supported"),
    ],
)
@pytest.mark.usefixtures("cuda_host_bridge")
def test_cuda_only_failures_happen_before_construction(
    fake_cuda: list[int],
    backend_calls: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    backend_type: str,
    kwargs: dict[str, object],
    runtime_case: str,
    reason: str,
) -> None:
    if runtime_case == "darwin":
        monkeypatch.setattr(sys, "platform", "darwin")
    elif runtime_case == "hip":
        monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    elif runtime_case == "unavailable":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match=reason) as exc_info:
        backend_factory.create_backend(backend_type, _Scene(), 1, 0.005, **kwargs)

    message = str(exc_info.value)
    assert backend_type in message
    assert "visible_cuda_devices=" in message
    assert "torch=" in message
    assert "platform=" in message
    assert backend_calls == []
    assert fake_cuda == []


@pytest.mark.parametrize("backend", ["enjade", "libuipc"])
def test_missing_paired_adapter_fails_before_construction(
    backend: str, monkeypatch: pytest.MonkeyPatch, backend_calls: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(backend_factory, "get_tensor_platform_profiles", lambda: {})
    with pytest.raises(RuntimeError, match=f"paired UniSim build with the {backend} adapter"):
        backend_factory.create_backend(backend, _Scene(), 1, 0.005)
    assert backend_calls == []


@pytest.mark.parametrize("option", ["enjade_ignore_armature", "libuipc_ignore_armature"])
def test_armature_requires_explicit_opt_in(option: str) -> None:
    cfg = EnvCfg(scene=SceneCfg(model_file="robot.xml"))
    assert option not in backend_factory.env_backend_kwargs(cfg)
    setattr(cfg, option, True)
    cfg.validate()
    assert backend_factory.env_backend_kwargs(cfg)[option] is True
    setattr(cfg, option, "false")
    with pytest.raises(TypeError, match=option):
        cfg.validate()


def test_enjade_preflight_uses_the_fixed_ordinal(monkeypatch, fake_cuda, backend_calls) -> None:
    profile = backend_factory.get_tensor_platform_profiles()["mjwarp"]
    monkeypatch.setattr(
        backend_factory, "get_tensor_platform_profiles", lambda: {"enjade": profile}
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert requested_cuda_only_device("enjade", {}) == "cuda:0"
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        backend_factory.create_backend("enjade", _Scene(), 1, 0.005, enjade_device="cuda:1")
    assert backend_calls == []
    assert fake_cuda == []


def test_newton_rejects_explicit_selective_tracking(monkeypatch, backend_calls) -> None:
    monkeypatch.setattr(backend_factory, "_validate_cuda_only_backend_platform", lambda *_: None)
    with pytest.raises(TypeError, match="does not support selective tracked_body_names"):
        backend_factory.create_backend("newton", _Scene(), 1, 0.005, tracked_body_names=("tip",))
    assert backend_calls == []


def test_enjade_requests_independent_world_recovery(monkeypatch, backend_calls) -> None:
    monkeypatch.setattr(backend_factory, "_validate_cuda_only_backend_platform", lambda *_: None)
    scene = SceneCfg(model_file="robot.npz")
    backend_factory.create_backend("enjade", scene, 2, 0.005)
    assert backend_calls[0]["kwargs"]["enjade_recover_world_errors"] is True


def test_cuda_only_backend_can_construct_with_valid_cuda_device(
    fake_cuda: list[int],
    backend_calls: list[dict[str, object]],
) -> None:
    backend_factory.create_backend(
        "mtxwarp",
        _Scene(),
        1,
        0.005,
        mtxwarp_device="cuda:0",
    )

    assert len(backend_calls) == 1
    assert fake_cuda == []


@pytest.mark.parametrize("learner_device", ["cpu", "mps"])
def test_cuda_only_process_devices_reject_cpu_learner(learner_device: str) -> None:
    with pytest.raises(ValueError, match="requires a CUDA process device"):
        configure_backend_process_device("mjwarp", learner_device)


@pytest.mark.parametrize("learner_device", [None, "cpu", "cuda:0"])
def test_host_bridge_process_devices_do_not_receive_external_binding(
    learner_device: str | None,
) -> None:
    for backend in ("mujoco", "motrix"):
        assert resolve_backend_process_device(backend, learner_device) is None
