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
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import unisim
from unisim.backend.base import SimBackend, TensorExecution, validate_torch_device
from unisim.capabilities.inventory import get_tensor_platform_profiles

from unilab.assets.hub import ensure_robot_assets_for_paths
from unilab.base.backend_names import SUPPORTED_SIMS
from unilab.base.process_device import (
    requested_cuda_only_device,
    unisim_adapter_name,
)

if TYPE_CHECKING:
    from unilab.base.base import EnvCfg
    from unilab.base.scene import SceneCfg


SUPPORTED_BACKENDS = frozenset(SUPPORTED_SIMS)
SELECTIVE_TRACKED_BODY_BACKENDS = frozenset({"mujoco", "mjwarp", "enjade"})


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
    if profile is None and backend_type in {"enjade", "libuipc"}:
        raise RuntimeError(
            f"{backend_type} requires the paired UniSim build with the {backend_type} adapter. "
            "See docs/enjade.md or docs/deformable.md."
        )
    if profile is None or (
        profile.execution is not TensorExecution.DEVICE_RESIDENT
        and profile.torch_devices != ("cuda",)
    ):
        return

    try:
        requested_device = requested_cuda_only_device(backend_type, kwargs)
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
        elif adapter_name == "isaacsim":
            from unisim.backend.isaacsim import IsaacSimBackend

            backend_cls = IsaacSimBackend
        else:
            return False
        parameter = inspect.signature(backend_cls.__init__).parameters.get(kwarg_name)
        return parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    except Exception:
        return False


def env_backend_kwargs(cfg: "EnvCfg", backend_type: str | None = None) -> dict[str, Any]:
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
        "newton_device": cfg.newton_device,
        "newton_nconmax": cfg.newton_nconmax,
        "newton_njmax": cfg.newton_njmax,
        "newton_capacity_check_steps": cfg.newton_capacity_check_steps,
        "isaacsim_device_id": cfg.isaacsim_device_id,
        "isaacsim_worker_timeout_s": cfg.isaacsim_worker_timeout_s,
        "isaacsim_render_mode": cfg.isaacsim_render_mode,
        "isaacsim_render_width": cfg.isaacsim_render_width,
        "isaacsim_render_height": cfg.isaacsim_render_height,
    }
    for option in (
        "enjade_sensors",
        "enjade_sweeps",
        "enjade_solver_inner",
        "enjade_analytic",
        "enjade_analytic_static_boxes",
        "enjade_affine_stiffness",
        "enjade_self_collision",
    ):
        value = getattr(cfg, option)
        if value is not None:
            result[option] = value
    if cfg.isaacsim_tensor_cuda_ipc:
        result["isaacsim_tensor_cuda_ipc"] = True
    if cfg.isaacsim_share_friction_materials:
        result["share_friction_materials"] = True
    if cfg.isaacsim_env_spacing is not None:
        result["isaacsim_env_spacing"] = cfg.isaacsim_env_spacing
    if cfg.libuipc_device_id is not None:
        result["libuipc_device_id"] = cfg.libuipc_device_id
    if cfg.libuipc_device_io:
        result["libuipc_device_io"] = True
    for option in ("enjade_ignore_armature", "libuipc_ignore_armature"):
        if getattr(cfg, option):
            result[option] = True
    result["newton_use_cuda_graph"] = cfg.newton_use_cuda_graph
    # MJWarp finite validation derives from the env's single validation
    # strictness (``finite_validation_mode``); the removed ``mjwarp_*``
    # switches are no longer owner config. Strict mode keeps the backend's
    # per-call operand check immediate; deferred mode disables that duplicate
    # check and latches the backend's fail-closed checks into device verdicts
    # that the env publishes at its poll boundary. Other backends ignore
    # these options.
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
    if backend_type is None:
        return result
    # Only the owner can distinguish generated defaults from direct factory arguments.
    selected = {
        key: value
        for key, value in result.items()
        if value is not None and key.startswith(f"{backend_type}_")
    }
    if backend_type == "mtxwarp" and cfg.motrix_max_iterations is not None:
        selected["motrix_max_iterations"] = cfg.motrix_max_iterations
    if backend_type in {"mujoco", "motrix"}:
        selected["cpu_ids"] = cfg.cpu_ids
    if backend_type == "isaacsim" and cfg.isaacsim_share_friction_materials:
        selected["share_friction_materials"] = True
    return selected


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
    if (
        backend_type == "isaacsim"
        and kwargs.get("isaacsim_tensor_cuda_ipc", False)
        and not _backend_accepts_kwarg(backend_type, "tensor_cuda_ipc")
    ):
        raise RuntimeError(
            "isaacsim_tensor_cuda_ipc requires a unisim-core IsaacSim backend with the "
            "tensor_cuda_ipc constructor contract"
        )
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
    if backend_type == "enjade":
        kwargs.setdefault("enjade_recover_world_errors", True)
        # EntityCfg contains Manager selectors. Physical entities and scene
        # overrides are still validated by the adapter.
        scene = replace(scene, entities={})
        kwargs.pop("base_name", None)
        kwargs.pop("push_body_name", None)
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
    # Newton and libuipc reconstruct body state from native articulation
    # geometry and do not accept MuJoCo's synthetic body-sensor injection. Keep this
    # capability translation at the owner/backend boundary so env code remains
    # backend-agnostic.
    kwargs["body_state_required"] = body_state_required and backend_type not in {
        "newton",
        "libuipc",
    }
    if tracked_body_names is not None:
        kwargs["tracked_body_names"] = tracked_body_names
    if active_sensor_names is not None and _backend_accepts_kwarg(
        backend_type, "active_sensor_names"
    ):
        kwargs["active_sensor_names"] = tuple(dict.fromkeys(active_sensor_names))
    return unisim.create_backend(
        unisim_adapter_name(backend_type), scene, num_envs, sim_dt, **kwargs
    )


def close_backend(backend: SimBackend) -> None:
    """Release native resources before scene assets, including on older UniSim builds."""
    original = sys.exception()
    try:
        try:
            close = getattr(backend, "close", None)
            if callable(close):
                close()
        finally:
            backend.cleanup_scene_assets()
    except Exception as error:
        if original is None:
            raise
        original.add_note(f"Backend cleanup also failed: {error!r}")


__all__ = [
    "close_backend",
    "SELECTIVE_TRACKED_BODY_BACKENDS",
    "SUPPORTED_BACKENDS",
    "SimBackend",
    "create_backend",
    "env_backend_kwargs",
]
