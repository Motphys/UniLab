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

_adam_scalars: Any
_adam_elements: Any
_cosine_lr_step: Any


@triton.jit
def _adam_scalars_fn(
    step_ptr,
    lr_ptr,
    found_inf_ptr,
    grad_scale_ptr,
    scalars_out_ptr,
    log_beta1,
    log_beta2,
):
    found_inf = tl.load(found_inf_ptr).to(tl.float32)
    skip = found_inf != 0.0
    step = tl.load(step_ptr).to(tl.float32)
    next_step = step + tl.where(skip, 0.0, 1.0)
    # Fast FP32 exp(step * log(beta)) avoids RTX 4090's slow FP64 pow library.
    bias1 = 1.0 - tl.exp(next_step * log_beta1)
    bias2_sqrt = tl.sqrt(1.0 - tl.exp(next_step * log_beta2))
    lr = tl.load(lr_ptr).to(tl.float32)
    step_size = lr / bias1
    inv_bias2_sqrt = 1.0 / bias2_sqrt
    grad_scale = tl.load(grad_scale_ptr).to(tl.float32)
    inv_grad_scale = 1.0 / grad_scale
    tl.store(step_ptr, next_step)
    tl.store(scalars_out_ptr + 0, step_size)
    tl.store(scalars_out_ptr + 1, inv_bias2_sqrt)
    tl.store(scalars_out_ptr + 2, inv_grad_scale)
    tl.store(scalars_out_ptr + 3, tl.where(skip, 1.0, 0.0).to(tl.float32))


@triton.jit
def _adam_elements_fn(
    p_ptr,
    g_ptr,
    m_ptr,
    v_ptr,
    scalars_ptr,
    beta1,
    one_minus_beta1,
    beta2,
    one_minus_beta2,
    eps,
    numel,
    BLOCK: tl.constexpr,
):
    skip = tl.load(scalars_ptr + 3) != 0.0
    if skip:
        return
    step_size = tl.load(scalars_ptr + 0)
    inv_bias2_sqrt = tl.load(scalars_ptr + 1)
    inv_grad_scale = tl.load(scalars_ptr + 2)

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    p = tl.load(p_ptr + offs, mask=mask)
    g = tl.load(g_ptr + offs, mask=mask) * inv_grad_scale
    m = tl.load(m_ptr + offs, mask=mask)
    v = tl.load(v_ptr + offs, mask=mask)

    m = beta1 * m + one_minus_beta1 * g
    v = beta2 * v + one_minus_beta2 * g * g
    denom = tl.sqrt(v) * inv_bias2_sqrt + eps
    p = p - step_size * (m / denom)

    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _cosine_lr_step_fn(
    epoch_ptr,
    lr_out_ptr,
    peak_lr,
    init_ratio,
    end_ratio,
    warmup_steps,
    decay_steps,
):
    epoch = tl.load(epoch_ptr).to(tl.int64)
    ep_f = epoch.to(tl.float32)
    wu_f = warmup_steps.to(tl.float32)
    dec_f = decay_steps.to(tl.float32)

    in_warmup = (warmup_steps > 0) & (epoch < warmup_steps)
    wu_denom = tl.maximum(wu_f, 1.0)
    wu_mult = init_ratio + (1.0 - init_ratio) * (ep_f / wu_denom)

    decay_span = tl.maximum(dec_f - wu_f, 1.0)
    prog = tl.minimum(tl.maximum((ep_f - wu_f) / decay_span, 0.0), 1.0)
    cosine = 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))
    dec_mult = end_ratio + (1.0 - end_ratio) * cosine

    lr = peak_lr * tl.where(in_warmup, wu_mult, dec_mult)
    tl.store(lr_out_ptr, lr.to(tl.float32))
    tl.store(epoch_ptr, epoch + 1)


_adam_scalars = _adam_scalars_fn
_adam_elements = _adam_elements_fn
_cosine_lr_step = _cosine_lr_step_fn


def launch_flat_adam_step(
    *,
    flat_p: torch.Tensor,
    flat_g: torch.Tensor,
    flat_m: torch.Tensor,
    flat_v: torch.Tensor,
    step: torch.Tensor,
    lr: torch.Tensor,
    found_inf: torch.Tensor,
    grad_scale: torch.Tensor,
    scalars_scratch: torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
) -> None:
    """Run FP64-scalar + pure-FP32 vectorized Triton Adam over flat buffers."""
    import math

    _adam_scalars[(1,)](
        step,
        lr,
        found_inf,
        grad_scale,
        scalars_scratch,
        float(math.log(beta1)),
        float(math.log(beta2)),
    )
    numel = int(flat_p.numel())
    block = 1024
    grid = ((numel + block - 1) // block,)
    _adam_elements[grid](
        flat_p,
        flat_g,
        flat_m,
        flat_v,
        scalars_scratch,
        float(beta1),
        float(1.0 - beta1),
        float(beta2),
        float(1.0 - beta2),
        float(eps),
        numel,
        BLOCK=block,
        num_warps=4,
    )


def launch_cosine_lr_step(
    *,
    epoch: torch.Tensor,
    lr_out: torch.Tensor,
    peak_lr: float,
    init_ratio: float,
    end_ratio: float,
    warmup_steps: int,
    decay_steps: int,
) -> None:
    """Compute cosine-annealed LR on GPU from ``epoch`` and advance ``epoch`` by 1 in place."""
    _cosine_lr_step[(1,)](
        epoch,
        lr_out,
        float(peak_lr),
        float(init_ratio),
        float(end_ratio),
        int(warmup_steps),
        int(decay_steps),
    )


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
