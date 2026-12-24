"""UniLab owner-layer assembly for UniSim physics backends.

This module owns only UniLab concerns: resolving hosted robot assets and
translating :class:`EnvCfg` backend options into the public ``unisim``
factory. Physics implementations and their public contract live in the
``unisim-core`` distribution.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import unisim
from unisim.backend.base import SimBackend, TensorExecution, validate_torch_device
from unisim.capabilities.inventory import get_tensor_platform_profiles

from unilab.assets.hub import ensure_robot_assets_for_paths
from unilab.base.process_device import unisim_adapter_name

if TYPE_CHECKING:
    from unilab.base.base import EnvCfg
    from unilab.base.scene import SceneCfg


SUPPORTED_BACKENDS = frozenset({"mujoco", "mjwarp", "motrix", "mtxwarp"})
SELECTIVE_TRACKED_BODY_BACKENDS = frozenset({"mujoco", "mjwarp"})


def _requested_cuda_only_device(backend_type: str, kwargs: dict[str, Any]) -> str:
    if backend_type == "mjwarp":
        return "cuda"
    if backend_type == "mtxwarp":
        device = kwargs.get("mtxwarp_device")
        return "cuda" if device is None else str(device)
    raise ValueError(
        f"{backend_type} is not a supported UniLab CUDA backend "
        f"(supported: {', '.join(sorted(SUPPORTED_BACKENDS))})."
    )


def _torch_cuda_runtime_state() -> tuple[dict[str, Any], int | None]:
    try:
        import torch

        available = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count()) if available else 0
        current = int(torch.cuda.current_device()) if available else None
        state = {
            "available": available,
            "visible_count": count,
            "current": current,
            "torch": torch.__version__,
            "torch_hip": getattr(getattr(torch, "version", None), "hip", None),
            "platform": sys.platform,
        }
        return state, current
    except Exception as exc:
        return {
            "available": False,
            "visible_count": 0,
            "current": None,
            "torch": f"import failed: {exc}",
            "torch_hip": "unknown",
            "platform": sys.platform,
        }, None


def _fail_closed_cuda_only(
    backend_type: str,
    requested_device: str,
    runtime_state: dict[str, Any],
    reason: str,
    next_step: str,
) -> RuntimeError:
    return RuntimeError(
        f"{backend_type} is a CUDA-only tensor backend and this request is unsupported: "
        f"{reason}. requested_device={requested_device!r}, "
        f"cuda_available={runtime_state['available']}, "
        f"visible_cuda_devices={runtime_state['visible_count']}, "
        f"current_cuda_device={runtime_state['current']}, "
        f"torch={runtime_state['torch']}, torch_hip={runtime_state['torch_hip']}, "
        f"platform={runtime_state['platform']}. {next_step}"
    )


def _validate_cuda_only_backend_platform(backend_type: str, kwargs: dict[str, Any]) -> None:
    """Fail closed before cold-path work on a non-CUDA platform or device."""
    profile = get_tensor_platform_profiles().get(unisim_adapter_name(backend_type))
    if profile is None or profile.execution is not TensorExecution.DEVICE_RESIDENT:
        return

    try:
        requested_device = _requested_cuda_only_device(backend_type, kwargs)
    except ValueError as exc:
        runtime_state, _ = _torch_cuda_runtime_state()
        raise _fail_closed_cuda_only(
            backend_type,
            "<invalid>",
            runtime_state,
            str(exc),
            "Use a supported CUDA backend.",
        ) from exc

    runtime_state, current_device = _torch_cuda_runtime_state()
    try:
        validate_torch_device(
            profile.torch_devices,
            requested_device,
            current_device=current_device,
            label=f"{backend_type} tensor runtime",
        )
    except ValueError as exc:
        raise _fail_closed_cuda_only(
            backend_type,
            requested_device,
            runtime_state,
            str(exc),
            "Use a Linux CUDA process; CPU, MPS, ROCm, and hidden fallbacks are unsupported.",
        ) from exc

    if sys.platform == "darwin":
        raise _fail_closed_cuda_only(
            backend_type,
            requested_device,
            runtime_state,
            "macOS has no supported CUDA runtime",
            "Use a CPU-authoritative host-bridge backend or a Linux CUDA runtime.",
        )
    if runtime_state["torch_hip"] not in (None, "None", "") and not (
        profile.rocm_tensor_profile.startswith("Supported:")
    ):
        raise _fail_closed_cuda_only(
            backend_type,
            requested_device,
            runtime_state,
            "this Torch build reports ROCm/HIP rather than CUDA",
            "Install a Linux CUDA Torch build or use a CPU-authoritative host-bridge backend.",
        )
    if not runtime_state["available"]:
        raise _fail_closed_cuda_only(
            backend_type,
            requested_device,
            runtime_state,
            "Torch CUDA is unavailable",
            "Check driver/runtime installation and CUDA_VISIBLE_DEVICES before construction.",
        )

    requested_parts = requested_device.lower().split(":", 1)
    explicit_index = int(requested_parts[1]) if len(requested_parts) == 2 else None
    requested_index = current_device if explicit_index is None else explicit_index
    if requested_index is None or requested_index >= int(runtime_state["visible_count"]):
        raise _fail_closed_cuda_only(
            backend_type,
            requested_device,
            runtime_state,
            "the requested CUDA ordinal is out of range",
            "Use an index below torch.cuda.device_count() after CUDA_VISIBLE_DEVICES remapping.",
        )


def _backend_accepts_kwarg(backend_type: str, kwarg_name: str) -> bool:
    """Cold-path capability check for optional UniSim backend constructor kwargs."""
    try:
        adapter_name = unisim_adapter_name(backend_type)
        if adapter_name == "mjwarp":
            from unisim.backend.mjwarp.backend import MjwarpBackend

            backend_cls: type[Any] = MjwarpBackend
        elif adapter_name == "mujoco":
            from unisim.backend.mujoco.backend import MuJoCoBackend

            backend_cls = MuJoCoBackend
        else:
            return False
        params = inspect.signature(backend_cls.__init__).parameters
        return kwarg_name in params
    except Exception:
        return False


def env_backend_kwargs(cfg: "EnvCfg") -> dict[str, Any]:
    """Translate ``EnvCfg`` backend knobs into UniSim adapter options."""
    result: dict[str, Any] = {
        "motrix_max_iterations": cfg.motrix_max_iterations,
        "mtxwarp_device": cfg.mtxwarp_device,
        "mtxwarp_max_contacts": cfg.mtxwarp_max_contacts,
        "mtxwarp_max_contact_constraints": cfg.mtxwarp_max_contact_constraints,
        "mtxwarp_max_convexhull_pairs": cfg.mtxwarp_max_convexhull_pairs,
        "cpu_ids": cfg.cpu_ids,
        "mjwarp_nconmax": cfg.mjwarp_nconmax,
        "mjwarp_njmax": cfg.mjwarp_njmax,
        "mjwarp_overflow_check_interval": cfg.mjwarp_overflow_check_interval,
    }
    for removed in ("mjwarp_validate_tensor_finite", "mjwarp_defer_tensor_validation"):
        if hasattr(cfg, removed):
            raise ValueError(
                f"{removed} was removed from the public config surface: MJWarp finite "
                "validation derives from env.finite_validation_mode "
                "('strict' -> immediate backend checks, 'deferred' -> device verdicts)"
            )
    mode = getattr(cfg, "finite_validation_mode", "deferred")
    if mode == "strict":
        result["mjwarp_validate_tensor_finite"] = True
    elif mode == "deferred":
        result["mjwarp_validate_tensor_finite"] = False
        result["mjwarp_defer_tensor_validation"] = True
    else:
        raise ValueError(f"finite_validation_mode must be 'strict' or 'deferred', got {mode!r}")
    return result


def create_backend(
    backend_type: str,
    scene: "SceneCfg",
    num_envs: int,
    sim_dt: float,
    *,
    body_state_required: bool = False,
    tracked_body_names: Sequence[str] | None = None,
    active_sensor_names: Sequence[str] | None = None,
    **kwargs: Any,
) -> SimBackend:
    """Prepare UniLab-owned assets and construct a UniSim backend."""
    if scene is None:
        raise ValueError("SceneCfg must be provided")
    if backend_type not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend_type!r}; supported backends are "
            f"{', '.join(sorted(SUPPORTED_BACKENDS))}"
        )
    _validate_cuda_only_backend_platform(backend_type, kwargs)
    paths = [scene.model_file, scene.visual_model_file, *scene.fragment_files]
    paths.extend(
        entity.source.model_file for entity in scene.entity_assets if entity.source is not None
    )
    if scene.entity_variant is not None:
        paths.extend(source.model_file for source in scene.entity_variant.plan.variants)
    fixed_variant_plan = getattr(scene, "fixed_variant_plan", None)
    if fixed_variant_plan is not None:
        paths.extend(source.model_file for source in fixed_variant_plan.variants)
    ensure_robot_assets_for_paths(list(dict.fromkeys(paths)))
    if backend_type in SELECTIVE_TRACKED_BODY_BACKENDS and (
        fixed_variant_plan is not None or scene.entity_variant is not None
    ):
        from unilab.base.scene import validate_fixed_variant_site_frames

        validate_fixed_variant_site_frames(scene)
    gpu_max_contacts = kwargs.pop("mtxwarp_max_contacts", None)
    gpu_max_contact_constraints = kwargs.pop("mtxwarp_max_contact_constraints", None)
    gpu_max_convexhull_pairs = kwargs.pop("mtxwarp_max_convexhull_pairs", None)
    gpu_device = kwargs.pop("mtxwarp_device", None)
    if backend_type == "mtxwarp":
        if gpu_device is not None:
            kwargs["device"] = gpu_device
        if gpu_max_contacts is not None:
            kwargs["max_contacts"] = gpu_max_contacts
        if gpu_max_contact_constraints is not None:
            kwargs["max_contact_constraints"] = gpu_max_contact_constraints
        if gpu_max_convexhull_pairs is not None:
            kwargs["max_convexhull_pairs"] = gpu_max_convexhull_pairs
    if tracked_body_names is not None and backend_type not in SELECTIVE_TRACKED_BODY_BACKENDS:
        raise TypeError(
            f"{backend_type} does not support selective tracked_body_names; "
            "selective body-state tracking is implemented by "
            f"{', '.join(sorted(SELECTIVE_TRACKED_BODY_BACKENDS))}"
        )
    if tracked_body_names is not None:
        if isinstance(tracked_body_names, (str, bytes)) or not isinstance(
            tracked_body_names, Sequence
        ):
            raise TypeError("tracked_body_names must be a sequence of body names or None")
        names = tuple(tracked_body_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("tracked_body_names must contain non-empty body names")
        if len(set(names)) != len(names):
            raise ValueError(f"tracked_body_names must be unique: {names}")
    kwargs["body_state_required"] = body_state_required
    if tracked_body_names is not None and backend_type in SELECTIVE_TRACKED_BODY_BACKENDS:
        kwargs["tracked_body_names"] = tracked_body_names
    if active_sensor_names is not None and _backend_accepts_kwarg(
        backend_type, "active_sensor_names"
    ):
        kwargs["active_sensor_names"] = tuple(dict.fromkeys(active_sensor_names))
    return unisim.create_backend(
        unisim_adapter_name(backend_type), scene, num_envs, sim_dt, **kwargs
    )


__all__ = [
    "SELECTIVE_TRACKED_BODY_BACKENDS",
    "SUPPORTED_BACKENDS",
    "SimBackend",
    "create_backend",
    "env_backend_kwargs",
]
