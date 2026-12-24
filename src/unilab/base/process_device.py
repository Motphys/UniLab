"""Training-worker device routing for UniSim backends.

The learner device and the device consumed by a simulator are related, but
they do not always use the same index namespace. The helpers in this module
keep that translation on the cold path, next to the backend process binding
contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from unisim.backend.base import TensorExecution, validate_torch_device
from unisim.capabilities.inventory import TensorPlatformProfile, get_tensor_platform_profiles

from unilab.process_context import (
    CUDA_LEARNER_CPU_CARRIER_OPT_IN,
    cuda_learner_cpu_carrier_opted_in,
    visible_cuda_entries,
)

# Retained empty dict for callers inspecting integer-id device fields.
BACKEND_ENV_DEVICE_FIELDS: dict[str, str] = {}

# In-process adapters taking explicit ``cuda:N`` device strings receive the
# rank-local device through the environment override.
BACKEND_ENV_DEVICE_STR_FIELDS: dict[str, str] = {
    "mtxwarp": "mtxwarp_device",
}

_UNILAB_ADAPTER_NAME_MAP = {"mtxwarp": "motrix_gpu"}


def unisim_adapter_name(backend_type: str) -> str:
    """Map a UniLab backend name to the consuming UniSim adapter name."""
    return _UNILAB_ADAPTER_NAME_MAP.get(backend_type, backend_type)


def unilab_backend_name(adapter_name: str) -> str:
    """Map a UniSim adapter name to the UniLab backend name exposing it."""
    for unilab_name, unisim_name in _UNILAB_ADAPTER_NAME_MAP.items():
        if unisim_name == adapter_name:
            return unilab_name
    return adapter_name


def _normalize_backend(backend_type: str) -> str:
    if not isinstance(backend_type, str) or not backend_type.strip():
        raise ValueError(f"backend_type must be a non-empty string, got {backend_type!r}")
    return backend_type.strip().lower()


def _host_bridge_profile(backend_type: str) -> TensorPlatformProfile | None:
    """Return the public HOST_BRIDGE capability profile for a backend."""
    backend = _normalize_backend(backend_type)
    profile = get_tensor_platform_profiles().get(unisim_adapter_name(backend))
    if profile is None or profile.execution is not TensorExecution.HOST_BRIDGE:
        return None
    return profile


def is_host_bridge_backend(backend_type: str) -> bool:
    """Return whether the backend executes through the packed HOST_BRIDGE plane."""
    return _host_bridge_profile(backend_type) is not None


def _cuda_device_index(device: str | None) -> int | None:
    """Extract an integer CUDA index from a device string."""
    if device is None:
        return None
    value = str(device).strip().lower()
    if value == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.current_device())
        except (ImportError, RuntimeError):
            pass
        return 0
    if not value.startswith("cuda:"):
        return None
    index_text = value.split(":", 1)[1].strip()
    if not index_text:
        raise ValueError(f"CUDA device alias {device!r} has an empty index")
    try:
        index = int(index_text)
    except ValueError as exc:
        raise ValueError(f"CUDA device alias {device!r} has a non-integer index") from exc
    if index < 0:
        raise ValueError(f"CUDA device alias {device!r} has a negative index")
    return index


def resolve_backend_env_device_id(
    backend_type: str,
    *,
    learner_device: str | None = None,
) -> int | None:
    """Resolve the simulator payload id from the rank-local CUDA namespace."""
    backend = _normalize_backend(backend_type)
    field = BACKEND_ENV_DEVICE_FIELDS.get(backend) or BACKEND_ENV_DEVICE_STR_FIELDS.get(backend)
    if field is None:
        return None

    visible_entries = visible_cuda_entries()
    if len(visible_entries) == 1:
        return 0
    if visible_entries:
        raise ValueError(
            "A CUDA rank must own exactly one CUDA_VISIBLE_DEVICES entry; got "
            f"{','.join(visible_entries)!r}"
        )
    return _cuda_device_index(learner_device)


def apply_backend_env_device_override(
    env_cfg_override: Mapping[str, Any] | None,
    backend_type: str,
    *,
    learner_device: str | None = None,
) -> dict[str, Any]:
    """Return an env override carrying the rank-selected simulator device."""
    result = dict(env_cfg_override) if env_cfg_override is not None else {}
    backend = _normalize_backend(backend_type)
    int_field = BACKEND_ENV_DEVICE_FIELDS.get(backend)
    str_field = BACKEND_ENV_DEVICE_STR_FIELDS.get(backend)
    if int_field is None and str_field is None:
        return result
    device_id = resolve_backend_env_device_id(backend, learner_device=learner_device)
    if device_id is None:
        return result
    if str_field is not None:
        result[str_field] = f"cuda:{int(device_id)}"
    elif int_field is not None:
        result[int_field] = int(device_id)
    return result


def _cuda_learner_cpu_carrier_forbidden(learner_device: str | None) -> bool:
    if learner_device is None:
        return False
    if str(learner_device).strip().split(":", 1)[0].lower() != "cuda":
        return False
    import torch

    if getattr(torch.version, "hip", None):
        return False
    return not cuda_learner_cpu_carrier_opted_in()


def apply_collector_tensor_device_override(
    env_cfg_override: Mapping[str, Any] | None,
    backend_type: str,
    *,
    collector_tensor_device: str | None = None,
    learner_device: str | None = None,
) -> dict[str, Any]:
    """Return an env override selecting optional HOST_BRIDGE Torch carriers."""
    result = dict(env_cfg_override) if env_cfg_override is not None else {}
    if "manager_torch_device" in result:
        raise ValueError(
            "env.manager_torch_device was removed; use env.collector_tensor_device "
            "(accepted values: cpu, cuda, or cuda:<index>)"
        )
    if "sim_carrier_device" in result:
        raise ValueError(
            "env.sim_carrier_device was removed; use env.collector_tensor_device "
            "(accepted values: cpu, cuda, or cuda:<index>)"
        )
    profile = _host_bridge_profile(backend_type)
    if collector_tensor_device is not None:
        device = str(collector_tensor_device).strip().lower()
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(
                "training.collector_tensor_device must be 'auto', 'cpu', or 'cuda'; "
                f"got {collector_tensor_device!r}"
            )
        if profile is None:
            if device == "cuda":
                raise ValueError(
                    "training.collector_tensor_device=cuda requires a HOST_BRIDGE "
                    "backend that declares CUDA Torch carriers; got "
                    f"{backend_type!r}"
                )
            return result
        if device == "auto":
            return _apply_collector_tensor_device_auto(result, learner_device, profile=profile)
        if device == "cpu" and _cuda_learner_cpu_carrier_forbidden(learner_device):
            raise ValueError(
                f"training.collector_tensor_device=cpu with CUDA learner "
                f"{learner_device!r} is not supported: with a CUDA learner the CPU "
                "carrier is retained only for ROCm/HIP builds and non-CUDA "
                "accelerator learners (issue #2483). Use "
                "training.collector_tensor_device=auto/cuda, or export "
                f"{CUDA_LEARNER_CPU_CARRIER_OPT_IN}=1 for attribution-baseline/debug "
                "runs."
            )
        try:
            validate_torch_device(
                profile.torch_devices, device, label="training.collector_tensor_device"
            )
        except ValueError as exc:
            raise ValueError(
                f"training.collector_tensor_device={device!r} is not supported by "
                f"backend {backend_type!r}: {exc}"
            ) from exc
        result["collector_tensor_device"] = device
        return result

    if profile is None:
        return result
    return _apply_collector_tensor_device_auto(result, learner_device, profile=profile)


def _apply_collector_tensor_device_auto(
    result: dict[str, Any],
    learner_device: str | None,
    *,
    profile: TensorPlatformProfile,
) -> dict[str, Any]:
    if learner_device is None:
        return result
    device = str(learner_device).strip()
    if device.lower() == "mps":
        return result
    if device.lower() == "cpu":
        result["collector_tensor_device"] = "cpu"
        return result
    if not device or device.split(":", 1)[0].lower() != "cuda":
        result["collector_tensor_device"] = "cpu"
        return result
    try:
        validate_torch_device(
            profile.torch_devices, device, label="training.collector_tensor_device"
        )
    except ValueError as exc:
        raise ValueError(
            "training.collector_tensor_device=auto resolved to "
            f"{device!r}, which is not supported by the backend capability "
            f"declaration {tuple(profile.torch_devices)!r}"
        ) from exc
    result["collector_tensor_device"] = device
    return result


def canonicalize_collector_tensor_device(requested_device: str | None) -> str:
    """Return the concrete public-manager collector tensor device for a request."""
    import torch

    if requested_device is None:
        return "cpu"
    try:
        device = torch.device(str(requested_device).strip())
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"collector_tensor_device is not a valid Torch device: {requested_device!r}"
        ) from exc
    if device.type != "cuda":
        if device.type != "cpu":
            raise ValueError(
                f"collector_tensor_device must be cpu or cuda; got {requested_device!r}"
            )
        return "cpu"
    if not torch.cuda.is_available():
        raise ValueError(
            f"collector_tensor_device {requested_device!r} requires CUDA, but CUDA is unavailable"
        )
    index = device.index if device.index is not None else int(torch.cuda.current_device())
    if index >= int(torch.cuda.device_count()):
        raise ValueError(
            f"collector_tensor_device index {index} is out of range; "
            f"torch.cuda.device_count()={torch.cuda.device_count()}"
        )
    return f"cuda:{index}"


def resolve_backend_process_device(backend_type: str, learner_device: str | None) -> str | None:
    """Resolve the shared CUDA process device for device-resident backends."""
    backend = _normalize_backend(backend_type)
    if backend not in {"mjwarp", "mtxwarp"}:
        return None
    if learner_device is None:
        raise ValueError(f"{backend} requires an explicit CUDA process device")
    resolved = str(learner_device).strip()
    if resolved.split(":", 1)[0].lower() != "cuda":
        raise ValueError(
            f"{backend} requires a CUDA process device shared with its learner; got {resolved!r}"
        )
    return resolved


def configure_backend_process_device(
    backend_type: str,
    learner_device: str | None,
    *,
    backend_device_id: int | None = None,
) -> str | None:
    """Configure the process-local CUDA device for supported backends."""
    del backend_device_id
    resolved = resolve_backend_process_device(backend_type, learner_device)
    if resolved is None:
        return None
    return bind_backend_process_device(backend_type, resolved)


def bind_backend_process_device(backend_type: str, resolved: str) -> str | None:
    """Bind one backend's process-global accelerator device."""
    backend = _normalize_backend(backend_type)
    if backend == "mjwarp":
        from unisim.backend.mjwarp.runtime import bind_mjwarp_process_device

        return cast(str | None, bind_mjwarp_process_device(resolved))
    return None


__all__ = [
    "BACKEND_ENV_DEVICE_FIELDS",
    "BACKEND_ENV_DEVICE_STR_FIELDS",
    "apply_backend_env_device_override",
    "apply_collector_tensor_device_override",
    "bind_backend_process_device",
    "canonicalize_collector_tensor_device",
    "configure_backend_process_device",
    "is_host_bridge_backend",
    "resolve_backend_env_device_id",
    "resolve_backend_process_device",
    "unilab_backend_name",
    "unisim_adapter_name",
]
