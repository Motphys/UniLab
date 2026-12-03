"""One Triton kernel for FlashSAC's post-step parameter normalization.

The kernel addresses a list of existing tensors through small device tables (pointer and
shape per tensor, one entry per program), so each call is a handful of launches with stable
addresses and nothing on the host side that a CUDA graph capture would reject. The tables bake
in the tensor addresses: build them after the optimizers re-lay the parameters out, and rebuild
after anything that re-allocates a parameter (#2689).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import triton
import triton.language as tl

from unilab.rl.algos.flash_sac import layers

EPS = 1e-8
# UnitLinear divides by max(||row||, eps); the normalization layers scale by sqrt(D) * rsqrt.
CLAMP, JOINT = tl.constexpr(1), 0
MAX_ROW = 4096  # elements per row the single-block-per-row kernel handles
_WARPS = {256: 2, 512: 4, 1024: 4, 2048: 8, 4096: 16}


# ``triton`` is an optional dependency: where it is not installed (or not resolvable by the type
# checker) the decorated kernel is Unknown and its ``kernel[grid]`` launch does not type-check.
# Binding the kernel through an ``Any`` alias keeps both paths clean.
_renorm_rows: Any


@triton.jit
def _renorm_rows_fn(base, joint, len_a, len_b, gain, eps, mode, group, row, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    g = tl.load(group + pid)
    r = tl.load(row + pid)
    la = tl.load(len_a + g)
    lb = tl.load(len_b + g)
    a_ptr = tl.load(base + g).to(tl.pointer_type(tl.float32)) + r * la
    b_ptr = tl.load(joint + g).to(tl.pointer_type(tl.float32)) + r * lb
    offs = tl.arange(0, BLOCK)
    in_a, in_b = offs < la, (offs >= la) & (offs < la + lb)
    a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
    b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
    total = tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
    e = tl.load(eps + g)
    denom = tl.maximum(tl.sqrt_rn(total), e)
    factor = tl.load(gain + g) * tl.rsqrt(total + e)
    clamp = tl.load(mode + g) == CLAMP
    # F.normalize divides; div_rn is the IEEE division ATen uses (Triton's "/" is div.full.f32).
    tl.store(a_ptr + offs, tl.where(clamp, tl.math.div_rn(a, denom), a * factor), mask=in_a)
    tl.store(b_ptr + offs - la, tl.where(clamp, tl.math.div_rn(b, denom), b * factor), mask=in_b)


_renorm_rows = _renorm_rows_fn


def _groups(module: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor | None, int, float]]:
    """Return ``(first array, joint array or None, mode, gain)`` in the eager walk's order.

    Every child that owns a ``normalize_parameters`` method has to be one of the unit-parameter
    layers the kernel knows; anything else raises so the caller keeps the eager walk.
    """
    out = []
    for child in module.modules():
        if child is module or not callable(getattr(child, "normalize_parameters", None)):
            continue
        if isinstance(child, (layers.UnitLinear, layers.EnsembleUnitLinear)):
            weight = child.w.weight if isinstance(child, layers.UnitLinear) else child.weight
            out.append((weight, None, CLAMP, 1.0))
        elif isinstance(child, (layers.UnitBatchNorm, layers.EnsembleUnitBatchNorm)):
            out.append((child.weight, child.bias, JOINT, math.sqrt(child.weight.shape[-1])))
        elif isinstance(child, (layers.UnitRMSNorm, layers.EnsembleUnitRMSNorm)):
            out.append((child.weight, None, JOINT, math.sqrt(child.weight.shape[-1])))
        else:
            raise TypeError(
                f"RowRenormalizer does not know how to fuse {type(child).__name__}"
                ".normalize_parameters"
            )
    return out


def _fusable(groups: list[tuple[torch.Tensor, torch.Tensor | None, int, float]]) -> bool:
    for first, joint, _mode, _gain in groups:
        width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
        if (
            first.device.type != "cuda"
            or first.dtype != torch.float32
            or not first.is_contiguous()
            or triton.next_power_of_2(width) > MAX_ROW
        ):
            return False
        if joint is not None and (
            joint.device != first.device
            or joint.dtype != torch.float32
            or joint.shape != first.shape
            or not joint.is_contiguous()
        ):
            return False
    return True


class RowRenormalizer:
    """Launch tables for one module; call to re-normalize all of its parameters in place.

    After every optimizer step FlashSAC calls ``module.normalize_parameters()``, which walks the
    module tree and runs each unit-parameter layer as eager ops: about 30 small kernels for the
    critic, each weight read and written three to five times. Every one of those operations is a
    row-wise rescale, so the whole module fits one kernel per row-length class; a program loads
    one row (a linear weight's row, or the (weight, bias) pair of a normalization layer),
    reduces its sum of squares and writes the rescaled row back. The arithmetic per element is
    the eager one; only the summation order of each row's sum of squares differs, so results
    agree to the last couple of ulps.
    """

    @classmethod
    def build(cls, module: nn.Module) -> RowRenormalizer | None:
        """Return a renormalizer for ``module``, or ``None`` when the eager walk has to stay."""
        groups = _groups(module)
        if not groups or not _fusable(groups):
            return None
        return cls(groups)

    def __init__(self, groups: list[tuple[torch.Tensor, torch.Tensor | None, int, float]]):
        device = groups[0][0].device

        def column(values, dtype):
            return torch.tensor(values, dtype=dtype, device=device)

        self._tables = (
            column([first.data_ptr() for first, _j, _m, _g in groups], torch.int64),
            column(
                [
                    (joint if joint is not None else first).data_ptr()
                    for first, joint, _m, _g in groups
                ],
                torch.int64,
            ),
            column([first.shape[-1] for first, _j, _m, _g in groups], torch.int32),
            column(
                [joint.shape[-1] if joint is not None else 0 for _f, joint, _m, _g in groups],
                torch.int32,
            ),
            column([gain for _f, _j, _m, gain in groups], torch.float32),
            column([EPS] * len(groups), torch.float32),
            column([mode for _f, _j, mode, _g in groups], torch.int32),
        )
        # Host-side pointer check (no device read): the tables bake in these addresses.
        self._pointers = [first.data_ptr() for first, _j, _m, _g in groups]
        self._launches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        classes: dict[int, list[tuple[int, int]]] = {}
        for index, (first, joint, _mode, _gain) in enumerate(groups):
            width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
            rows = first.numel() // first.shape[-1]
            classes.setdefault(triton.next_power_of_2(width), []).extend(
                (index, r) for r in range(rows)
            )
        for block, items in sorted(classes.items()):
            self._launches.append(
                (
                    column([g for g, _r in items], torch.int32),
                    column([r for _g, r in items], torch.int32),
                    block,
                )
            )

    def __call__(self) -> None:
        base, joint, len_a, len_b, gain, eps, mode = self._tables
        for group, row, block in self._launches:
            _renorm_rows[(row.numel(),)](
                base,
                joint,
                len_a,
                len_b,
                gain,
                eps,
                mode,
                group,
                row,
                BLOCK=block,
                num_warps=_WARPS.get(block, 16),
            )
