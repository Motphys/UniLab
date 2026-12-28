"""Training-worker device routing for UniSim backends.

The learner device and the device consumed by a simulator are related, but
they do not always use the same index namespace.  In particular, the
off-policy launcher keeps the host-visible CUDA namespace while the PPO
``torchrun`` launcher remaps ``CUDA_VISIBLE_DEVICES`` and therefore exposes a
rank-local index to child processes.  The helpers in this module keep that
translation on the cold path, next to the backend process binding contract.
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

# These backends consume an explicit integer device id while materializing
# their simulator.  MuJoCo/Motrix run CPU-authoritative physics; their
# optional accelerator Manager buffers are selected separately through
# ``env.collector_tensor_device``.
BACKEND_ENV_DEVICE_FIELDS: dict[str, str] = {
    "isaacsim": "isaacsim_device_id",
    "libuipc": "libuipc_device_id",
}


# In-process adapters taking explicit ``cuda:N`` device strings receive the
# rank-local device through the environment override, including when the
# collector is spawned in a separate process.
BACKEND_ENV_DEVICE_STR_FIELDS: dict[str, str] = {
    "mtxwarp": "mtxwarp_device",
    "newton": "newton_device",
}

# These runtimes always address the first visible GPU. Resolve both
# preflight and process binding in the same rank-local namespace.
FIXED_CUDA_DEVICES = {"enjade": "cuda:0"}

# UniLab backend names that differ from the UniSim adapter name they consume.
# The upstream adapter keeps the ``motrix_gpu`` name until
# unilabsim/unisim#578 renames it; UniLab exposes the backend as ``mtxwarp``.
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


def _uses_device_io(backend_type: str, overrides: Mapping[str, Any] | None) -> bool:
    """Native libuipc I/O bypasses the default host bridge."""
    return (
        _normalize_backend(backend_type) == "libuipc"
        and overrides is not None
        and overrides.get("libuipc_device_io") is True
    )


def is_host_bridge_backend(
    backend_type: str, env_cfg_override: Mapping[str, Any] | None = None
) -> bool:
    """Check the effective host bridge after applying the scene options."""
    return (
        not _uses_device_io(backend_type, env_cfg_override)
        and _host_bridge_profile(backend_type) is not None
    )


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
            # Device discovery is only a fallback for an unindexed alias.  A
            # configured topology below remains authoritative if available.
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
    device_id = resolve_backend_env_device_id(backend, learner_device=learner_device)
    if device_id is None:
        return result
    if str_field is not None:
        result[str_field] = f"cuda:{int(device_id)}"
    elif int_field is not None:
        result[int_field] = int(device_id)
    return result


def _cuda_learner_cpu_carrier_forbidden(learner_device: str | None) -> bool:
    """Whether the CUDA-learner CPU-carrier prohibition (issue #2483) applies.

    The rule fires only for the ``cuda`` device family on a non-ROCm Torch
    build: CPU/torch.mps learners never match the family check, and ROCm/HIP
    builds keep the CPU carrier as their only process-sharing mitigation.
    Callers that do not know the learner device yet (``None``) cannot prove a
    violation and are left to the placement-layer guard.
    """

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
    if _uses_device_io(backend_type, result):
        # The ordinary libuipc owner supplies a CUDA carrier for host ingress.
        # Native device I/O instead owns its Torch state on the rank-local solver.
        result.pop("collector_tensor_device", None)
        if (
            collector_tensor_device is not None
            and str(collector_tensor_device).strip().lower() != "auto"
        ):
            raise ValueError("libuipc device I/O requires training.collector_tensor_device=auto")
        return result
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
    """Resolve the ``auto`` collector-tensor request from the learner device.

    A CUDA learner routes its rank-local (indexed) device string verbatim. When
    the backend supports a CPU carrier, a CPU learner routes CPU and a torch.mps
    learner retains the existing CPU mapping.
    ``None`` leaves the mapping unchanged for callers that do not know the learner
    device yet.
    """

    if learner_device is None:
        return result
    device = str(learner_device).strip()
    if device.lower() == "mps" and "cpu" in profile.torch_devices:
        return result
    if not device or device.split(":", 1)[0].lower() != "cuda":
        device = "cpu"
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


def requested_cuda_only_device(backend_type: str, kwargs: dict[str, Any]) -> str:
    if backend_type in FIXED_CUDA_DEVICES:
        fixed = FIXED_CUDA_DEVICES[backend_type]
        resolve_backend_process_device(backend_type, kwargs.get(f"{backend_type}_device", fixed))
        return fixed
    if backend_type == "mjwarp":
        return "cuda"
    if backend_type in BACKEND_ENV_DEVICE_STR_FIELDS:
        device = kwargs.get(BACKEND_ENV_DEVICE_STR_FIELDS[backend_type])
        return "cuda" if device is None else str(device)

    if backend_type not in BACKEND_ENV_DEVICE_FIELDS:
        raise ValueError(
            f"{backend_type} is a CUDA-only tensor backend without a UniLab "
            "EnvCfg device binding; it is shelved out of the Manager runtime "
            "(issue #1811)."
        )
    field = BACKEND_ENV_DEVICE_FIELDS[backend_type]
    device_id = kwargs.get(field)
    if device_id is None:
        return "cuda:0"
    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
        raise ValueError(f"{field} must be a non-negative integer or None, got {device_id!r}")
    return f"cuda:{device_id}"


def resolve_backend_process_device(backend_type: str, learner_device: str | None) -> str | None:
    backend = _normalize_backend(backend_type)
    if (
        backend != "mjwarp"
        and backend not in FIXED_CUDA_DEVICES
        and backend not in BACKEND_ENV_DEVICE_FIELDS
        and backend not in BACKEND_ENV_DEVICE_STR_FIELDS
    ):
        return None
    if learner_device is None:
        raise ValueError(f"{backend} requires an explicit CUDA process device")
    resolved = str(learner_device).strip()
    fixed = FIXED_CUDA_DEVICES.get(backend)
    if fixed is not None and resolved not in {"cuda", fixed}:
        raise ValueError(f"{backend} requires {fixed}. Select one GPU with CUDA_VISIBLE_DEVICES.")
    if resolved.split(":", 1)[0].lower() != "cuda":
        raise ValueError(
            f"{backend} requires a CUDA process device shared with its learner; got {resolved!r}"
        )
    return resolved


def _bind_torch_cuda_device(
    backend_type: str,
    resolved: str,
    *,
    backend_device_id: int | None = None,
) -> str:
    import torch

    learner_index = _cuda_device_index(resolved)
    if learner_index is None:
        raise ValueError(
            f"{backend_type} requires a CUDA process device shared with its learner; "
            f"got {resolved!r}"
        )
    if backend_device_id is not None:
        if (
            isinstance(backend_device_id, bool)
            or not isinstance(backend_device_id, int)
            or backend_device_id < 0
        ):
            raise ValueError(
                f"{backend_type} backend device id must be a non-negative integer or None, "
                f"got {backend_device_id!r}"
            )
        if backend_device_id != learner_index:
            raise ValueError(
                f"{backend_type} learner device {resolved!r} does not match its backend "
                f"payload device id {backend_device_id}; refusing to construct cross-device "
                "CUDA configuration"
            )
    if not torch.cuda.is_available():
        raise ValueError(
            f"{backend_type} requires CUDA device {resolved!r}, but CUDA is unavailable "
            "in this process"
        )
    visible_count = int(torch.cuda.device_count())
    if learner_index >= visible_count:
        raise ValueError(
            f"{backend_type} requires an available CUDA process device; "
            f"device index {learner_index} is out of range; "
            f"torch.cuda.device_count()={visible_count}"
        )
    torch.cuda.set_device(learner_index)
    return f"cuda:{learner_index}"


def configure_backend_process_device(
    backend_type: str,
    learner_device: str | None,
    *,
    backend_device_id: int | None = None,
) -> str | None:
    resolved = resolve_backend_process_device(backend_type, learner_device)
    if resolved is None:
        return None
    return bind_backend_process_device(backend_type, resolved, backend_device_id=backend_device_id)


def bind_backend_process_device(
    backend_type: str, resolved: str, *, backend_device_id: int | None = None
) -> str | None:
    """Bind one backend's process-global accelerator device."""
    backend = _normalize_backend(backend_type)
    if backend in FIXED_CUDA_DEVICES:
        import torch

        resolve_backend_process_device(backend, resolved)
        fixed = FIXED_CUDA_DEVICES[backend]
        index = _cuda_device_index(fixed)
        assert index is not None
        torch.cuda.set_device(index)
        return fixed
    if backend == "newton":
        from unisim.backend.newton.runtime import bind_newton_process_device

        return cast(str | None, bind_newton_process_device(resolved))
    if backend in BACKEND_ENV_DEVICE_FIELDS:
        return _bind_torch_cuda_device(backend, resolved, backend_device_id=backend_device_id)
    if backend == "mjwarp":
        from unisim.backend.mjwarp.runtime import bind_mjwarp_process_device

        return cast(str | None, bind_mjwarp_process_device(resolved))
    return None


__all__ = [
    "BACKEND_ENV_DEVICE_FIELDS",
    "BACKEND_ENV_DEVICE_STR_FIELDS",
    "FIXED_CUDA_DEVICES",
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
