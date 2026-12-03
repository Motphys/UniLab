"""Device-table Triton kernels shared by the off-policy learners.

The kernels address a list of existing tensors through small device tables (pointer and
shape per tensor, one entry per program), so each call is a handful of launches with stable
addresses and nothing on the host side that a CUDA graph capture would reject. The tables bake
in the tensor addresses: build them after the optimizers re-lay the parameters out, and rebuild
after anything that re-allocates a parameter (#2689).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import triton
import triton.language as tl

# ``triton`` is an optional dependency: where it is not installed (or not resolvable by the type
# checker) the decorated kernel is Unknown and its ``kernel[grid]`` launch does not type-check.
# Binding the kernel through an ``Any`` alias keeps both paths clean.
_lerp_rows: Any


@triton.jit
def _lerp_rows_fn(target, source, piece, offset, size, weight, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.load(piece + pid)
    start = tl.load(offset + pid)
    t_ptr = tl.load(target + i).to(tl.pointer_type(tl.float32)) + start
    s_ptr = tl.load(source + i).to(tl.pointer_type(tl.float32)) + start
    offs = tl.arange(0, BLOCK)
    valid = offs < tl.load(size + i) - start
    t = tl.load(t_ptr + offs, mask=valid)
    s = tl.load(s_ptr + offs, mask=valid)
    w = tl.load(weight)
    tl.store(t_ptr + offs, t + w * (s - t), mask=valid)


_lerp_rows = _lerp_rows_fn


class TableLerp:
    """``target_i += weight * (source_i - target_i)`` for every pair, in one kernel launch.

    ``torch._foreach_lerp_`` with a tensor weight performs a prohibited host sync while a CUDA
    graph is being captured, so the Polyak update of a device-gated ``tau`` falls back to one
    ``lerp_`` per parameter (19 kernels for the FlashSAC critic). This kernel does the same
    ``t + w * (s - t)`` arithmetic with the weight read from the device.
    """

    BLOCK = 2048

    def __init__(self, targets: list[torch.Tensor], sources: list[torch.Tensor]):
        if len(targets) != len(sources) or not targets:
            raise ValueError("TableLerp needs equally many targets and sources")
        if any(
            t.device != targets[0].device
            or t.dtype != torch.float32
            or s.dtype != torch.float32
            or t.shape != s.shape
            or not t.is_contiguous()
            or not s.is_contiguous()
            for t, s in zip(targets, sources, strict=True)
        ):
            raise ValueError("TableLerp needs contiguous float32 pairs of one device")
        device = targets[0].device
        # Host-side pointer snapshot (no device read): the tables bake in these addresses.
        self._pointers = [
            (t.data_ptr(), s.data_ptr()) for t, s in zip(targets, sources, strict=True)
        ]
        blocks = [
            (i, start) for i, t in enumerate(targets) for start in range(0, t.numel(), self.BLOCK)
        ]

        def column(values, dtype):
            return torch.tensor(values, dtype=dtype, device=device)

        self._tables = (
            column([t for t, _s in self._pointers], torch.int64),
            column([s for _t, s in self._pointers], torch.int64),
            column([i for i, _s in blocks], torch.int32),
            column([start for _i, start in blocks], torch.int32),
            column([t.numel() for t in targets], torch.int32),
        )
        self._targets, self._sources = targets, sources

    def __call__(self, weight: torch.Tensor) -> None:
        if [
            (t.data_ptr(), s.data_ptr()) for t, s in zip(self._targets, self._sources, strict=True)
        ] != self._pointers:
            raise RuntimeError("TableLerp tensors were re-allocated; rebuild the tables")
        target, source, piece, offset, size = self._tables
        _lerp_rows[(piece.numel(),)](
            target,
            source,
            piece,
            offset,
            size,
            weight,
            BLOCK=self.BLOCK,
            num_warps=4,
        )


def build_polyak_update(
    target: nn.Module, source: nn.Module
) -> Callable[[torch.Tensor], None] | None:
    """Return a one-kernel Polyak update for the parameter pairs, or ``None`` if unsupported."""
    try:
        return TableLerp(list(target.parameters()), list(source.parameters()))
    except ValueError:
        return None
