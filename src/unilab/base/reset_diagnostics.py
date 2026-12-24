"""Device-resident interval diagnostics for fixed-shape autoreset."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import lru_cache
from typing import Any, cast

import torch

from unilab.base.backend_timing import RESET_DONE_DETAIL_TIMING_KEYS

_TOTAL_KEY = "reset_done_total_ms"
_CLOCK_SOURCE = r"""
extern "C" __global__ void record_clock(unsigned long long* output) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    output[0] = now;
}
extern "C" __global__ void accumulate_clock(
    const unsigned long long* start,
    double* total,
    double* latest
) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    double elapsed = (double)(now - start[0]) * 1.0e-6;
    total[0] += elapsed;
    latest[0] = elapsed;
}
"""


@lru_cache(maxsize=None)
def _clock_kernels(device_index: int) -> tuple[Any, Any] | None:
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if not callable(compile_kernel):
        raise RuntimeError(
            "fixed-shape CUDA reset timing requires torch.cuda._compile_kernel; "
            "CUDA events cannot accumulate elapsed time on the device"
        )
    with torch.cuda.device(device_index):
        try:
            return (
                compile_kernel(_CLOCK_SOURCE, "record_clock"),
                compile_kernel(_CLOCK_SOURCE, "accumulate_clock"),
            )
        except RuntimeError as error:
            # A driver older than PyTorch's NVRTC rejects the PTX it emits. The reset itself
            # does not need the clock; its timing keys then stay at zero.
            warnings.warn(
                f"fixed-shape CUDA reset timing is unavailable on cuda:{device_index}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None


class ResetDoneDiagnostics:
    """Accumulate reset counters and phase timings without hot-path host reads.

    ``TorchEnv`` passes ``enabled=self._enable_diagnostics`` (``False`` by
    default) so hot autoresets and captured CUDA graphs do not launch 33+
    ``record_clock`` / ``accumulate_clock`` GPU kernels per step unless
    ``env.enable_diagnostics=True``. Direct callers default to ``enabled=True``.
    """

    def __init__(self, device: torch.device, *, enabled: bool = True) -> None:
        self._device = device
        self._enabled = bool(enabled)
        self._keys = (*RESET_DONE_DETAIL_TIMING_KEYS, _TOTAL_KEY)
        self._indices = {key: index for index, key in enumerate(self._keys)}
        self._totals = torch.zeros(len(self._keys), dtype=torch.float64, device=device)
        self._latest = torch.zeros_like(self._totals)
        self._starts = torch.zeros(len(self._keys), dtype=torch.int64, device=device)
        self._cpu_starts = [0] * len(self._keys)
        self._instrumented: set[str] = set()

    @property
    def enabled(self) -> bool:
        """Whether reset-phase clock instrumentation is active."""
        return self._enabled

    def begin(self) -> None:
        """Start one reset invocation without clearing the interval totals."""
        if not self._enabled:
            return
        self._instrumented.clear()

    def measure(self, *keys: str) -> AbstractContextManager[None]:
        """Accumulate one wall/device span into each named timing key.

        On CUDA, if the device clock kernels cannot be compiled (for example a driver
        rejecting PyTorch's NVRTC PTX), warns once per device and leaves those timing
        keys at zero while still running the measured block.
        """
        if not self._enabled:
            return nullcontext()
        return self._measure_enabled(*keys)

    @contextmanager
    def _measure_enabled(self, *keys: str) -> Iterator[None]:
        if not keys:
            raise ValueError("reset timing measurement requires at least one key")
        primary = keys[0]
        start_index = self._indices[primary]
        self._instrumented.update(keys)
        if self._device.type == "cuda":
            kernels = _clock_kernels(self._device.index or 0)
            if kernels is None:
                yield
                return
            record, accumulate = kernels
            start = self._starts[start_index]
            record(grid=(1, 1, 1), block=(1, 1, 1), args=[start])
            try:
                yield
            finally:
                for key in keys:
                    index = self._indices[key]
                    accumulate(
                        grid=(1, 1, 1),
                        block=(1, 1, 1),
                        args=[start, self._totals[index], self._latest[index]],
                    )
            return
        self._cpu_starts[start_index] = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = (time.perf_counter_ns() - self._cpu_starts[start_index]) / 1.0e6
            for key in keys:
                index = self._indices[key]
                self._totals[index].add_(elapsed)
                self._latest[index].fill_(elapsed)

    def add_count(self, key: str, value: int | float | torch.Tensor) -> None:
        """Add a count whose value is already known without a device read."""
        if not self._enabled:
            return
        if not key.endswith("_count"):
            raise ValueError(f"reset diagnostic {key!r} is not a count")
        self._instrumented.add(key)
        self._totals[self._indices[key]].add_(value)

    def add_host_timings(self, timing: Mapping[str, float]) -> None:
        """Add current eager host timings, excluding explicitly measured phases."""
        if not self._enabled:
            return
        for key, value in timing.items():
            if key in self._instrumented or key not in self._indices:
                continue
            self._totals[self._indices[key]].add_(float(value))

    def record_internal_gap(self, attributed: tuple[str, ...]) -> None:
        """Record the total-span residual after the attributed reset phases."""
        if not self._enabled:
            return
        index = self._indices["reset_done_internal_gap_ms"]
        elapsed = self._latest[index]
        elapsed.copy_(self._latest[self._indices[_TOTAL_KEY]])
        for key in attributed:
            elapsed.sub_(self._latest[self._indices[key]])
        self._totals[index].add_(elapsed)
        self._instrumented.add("reset_done_internal_gap_ms")

    def publish(self) -> dict[str, float]:
        """Drain the completed interval at the environment's host poll boundary."""
        if not self._enabled:
            return {}
        values = self._totals.detach().cpu().tolist()
        self._totals.zero_()
        return {
            key: float(value)
            for key, value in zip(self._keys, values, strict=True)
            if key != _TOTAL_KEY
        }


def measure_reset_done(env: Any, *keys: str) -> AbstractContextManager[None]:
    """Use the env's optional reset timing protocol or a no-op context."""
    measure = getattr(env, "measure_reset_done", None)
    if measure is None:
        return nullcontext()
    return cast("Callable[..., AbstractContextManager[None]]", measure)(*keys)


def record_reset_done_count(env: Any, key: str, value: int | float | torch.Tensor) -> None:
    """Use the env's optional reset count protocol when it is available."""
    record = getattr(env, "record_reset_done_count", None)
    if record is not None:
        record(key, value)


__all__ = ["ResetDoneDiagnostics", "measure_reset_done", "record_reset_done_count"]
