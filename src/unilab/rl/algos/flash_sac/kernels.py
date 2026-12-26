"""One Triton kernel for FlashSAC's post-step parameter normalization.

The kernel addresses a list of existing tensors through small device tables (pointer and
shape per tensor, one entry per program), so each call is a handful of launches with stable
addresses and nothing on the host side that a CUDA graph capture would reject. The tables bake
in the tensor addresses: build them after the optimizers re-lay the parameters out, and rebuild
after anything that re-allocates a parameter (#2689).
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn as nn
import triton
import triton.language as tl

from unilab.rl.algos.flash_sac import layers

EPS = 1e-8
# UnitLinear divides by max(||row||, eps); normalization layers scale by sqrt(D) * rsqrt;
# NONE skips row renormalization (e.g., 1D policy/logit bias vectors in fused optimizer step).
CLAMP, JOINT, RENORM_NONE = tl.constexpr(1), 0, tl.constexpr(2)
FLT_MAX_FINITE = tl.constexpr(3.4028234e38)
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
    total_len = la + lb
    a_ptr = tl.load(base + g).to(tl.pointer_type(tl.float32)) + r * la
    b_ptr = tl.load(joint + g).to(tl.pointer_type(tl.float32)) + r * lb
    e = tl.load(eps + g)
    gain_val = tl.load(gain + g)
    clamp = tl.load(mode + g) == CLAMP
    tile = tl.arange(0, BLOCK)

    if total_len <= BLOCK:
        in_a = tile < la
        in_b = (tile >= la) & (tile < total_len)
        a = tl.load(a_ptr + tile, mask=in_a, other=0.0)
        b = tl.load(b_ptr + tile - la, mask=in_b, other=0.0)
        total = tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
        denom = tl.maximum(tl.sqrt_rn(total), e)
        factor = gain_val * tl.rsqrt(total + e)
        tl.store(a_ptr + tile, tl.where(clamp, tl.math.div_rn(a, denom), a * factor), mask=in_a)
        tl.store(
            b_ptr + tile - la,
            tl.where(clamp, tl.math.div_rn(b, denom), b * factor),
            mask=in_b,
        )
    else:
        total = tl.zeros((), dtype=tl.float32)
        off = 0
        while off < total_len:
            offs = off + tile
            in_a = offs < la
            in_b = (offs >= la) & (offs < total_len)
            a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
            b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
            total += tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
            off += BLOCK
        denom = tl.maximum(tl.sqrt_rn(total), e)
        factor = gain_val * tl.rsqrt(total + e)
        off = 0
        while off < total_len:
            offs = off + tile
            in_a = offs < la
            in_b = (offs >= la) & (offs < total_len)
            a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
            b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
            tl.store(
                a_ptr + offs,
                tl.where(clamp, tl.math.div_rn(a, denom), a * factor),
                mask=in_a,
            )
            tl.store(
                b_ptr + offs - la,
                tl.where(clamp, tl.math.div_rn(b, denom), b * factor),
                mask=in_b,
            )
            off += BLOCK


_renorm_rows = _renorm_rows_fn

_explore_step: Any


@triton.jit
def _explore_step_fn(
    mean_ptr,
    std_ptr,
    dones_ptr,
    zeta_cdf_ptr,
    noise_ptr,
    repeat_count_ptr,
    repeat_target_ptr,
    rng_counter_ptr,
    out_action_ptr,
    seed,
    action_dim,
    HAS_DONES: tl.constexpr,
    ZETA_MAX: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_Z: tl.constexpr,
):
    row = tl.program_id(0)
    step = tl.load(rng_counter_ptr)
    step_lo = (step & 0xFFFFFFFF).to(tl.int32)
    step_hi = ((step >> 32) & 0xFFFFFFFF).to(tl.int32)
    step_seed = seed ^ (step_lo * 1664525 + 1013904223) ^ (step_hi * 22695477 + 1)

    if HAS_DONES:
        done_flag = tl.load(dones_ptr + row).to(tl.float32) > 0.5
    else:
        done_flag = False

    rc = tl.load(repeat_count_ptr + row)
    rt = tl.load(repeat_target_ptr + row)
    reinit = done_flag | (rc <= 0) | (rc >= rt)

    u = tl.rand(step_seed ^ 0x517CC1B7, row)
    z_offs = tl.arange(0, BLOCK_Z)
    z_mask = z_offs < ZETA_MAX
    cdf = tl.load(zeta_cdf_ptr + z_offs, mask=z_mask, other=2.0)
    idx = tl.sum((z_mask & (cdf < u)).to(tl.int32), axis=0)
    new_target = tl.minimum(idx + 1, ZETA_MAX)

    offs = tl.arange(0, BLOCK_A)
    mask = offs < action_dim
    row_off = row * action_dim + offs

    new_noise = tl.randn(step_seed, row_off)
    cur_noise = tl.load(noise_ptr + row_off, mask=mask, other=0.0)
    noise = tl.where(reinit, new_noise, cur_noise)
    tl.store(noise_ptr + row_off, noise, mask=mask)

    tl.store(repeat_target_ptr + row, tl.where(reinit, new_target, rt))
    tl.store(repeat_count_ptr + row, tl.where(reinit, 1, rc + 1))

    mean = tl.load(mean_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    std = tl.load(std_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    act = tl.extra.cuda.libdevice.tanh(mean + std * noise)  # pyright: ignore[reportAttributeAccessIssue]
    tl.store(out_action_ptr + row_off, act, mask=mask)


_explore_step = _explore_step_fn

_ebn_bwd_reduce_p1: Any
_ebn_bwd_reduce_merge: Any
_ebn_bwd_dx: Any


@triton.jit
def _ebn_bwd_reduce_p1_fn(
    x_ptr,
    dy_ptr,
    mean_ptr,
    rstd_ptr,
    weight_ptr,
    bias_ptr,
    part_dw_ptr,
    part_db_ptr,
    stride_e,
    E,
    B,
    C,
    APPLY_RELU: tl.constexpr,
    SPLIT_B: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0)
    c_blk = tl.program_id(1)
    s = tl.program_id(2)

    c_offs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    ec_offs = e * C + c_offs
    mean = tl.load(mean_ptr + ec_offs, mask=c_mask, other=0.0)
    rstd = tl.load(rstd_ptr + ec_offs, mask=c_mask, other=1.0)
    w = tl.load(weight_ptr + ec_offs, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + ec_offs, mask=c_mask, other=0.0)

    rows_per_split = (B + SPLIT_B - 1) // SPLIT_B
    b_start = s * rows_per_split
    b_end = tl.minimum(b_start + rows_per_split, B)

    # Accumulate 2D [BLOCK_B, BLOCK_C] in registers and run tl.sum ONCE after the loop.
    acc_dw = tl.zeros((BLOCK_B, BLOCK_C), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_B, BLOCK_C), dtype=tl.float32)

    x_e_base = e.to(tl.int64) * stride_e
    dy_e_base = e.to(tl.int64) * B * C
    b_tile = tl.arange(0, BLOCK_B)

    b = b_start
    while b < b_end:
        b_offs = b + b_tile
        b_mask = b_offs < b_end
        mask = b_mask[:, None] & c_mask[None, :]
        rc_offs = b_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        x = tl.load(x_ptr + x_e_base + rc_offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + dy_e_base + rc_offs, mask=mask, other=0.0).to(tl.float32)
        xhat = (x - mean[None, :]) * rstd[None, :]
        if APPLY_RELU:
            pre_relu = xhat * w[None, :] + bias[None, :]
            dy = tl.where(pre_relu > 0.0, dy, 0.0)
        dy = tl.where(mask, dy, 0.0)
        acc_db += dy
        acc_dw += dy * xhat
        b += BLOCK_B

    out_base = (s * E + e) * C + c_offs
    tl.store(part_dw_ptr + out_base, tl.sum(acc_dw, axis=0), mask=c_mask)
    tl.store(part_db_ptr + out_base, tl.sum(acc_db, axis=0), mask=c_mask)


@triton.jit
def _ebn_bwd_reduce_merge_fn(
    part_dw_ptr,
    part_db_ptr,
    dw_out_ptr,
    db_out_ptr,
    E,
    C,
    SPLIT_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0)
    c_blk = tl.program_id(1)
    c_offs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    acc_dw = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for s in tl.static_range(0, SPLIT_B):  # pyright: ignore[reportGeneralTypeIssues]
        idx = (s * E + e) * C + c_offs
        acc_dw += tl.load(part_dw_ptr + idx, mask=c_mask, other=0.0)
        acc_db += tl.load(part_db_ptr + idx, mask=c_mask, other=0.0)

    ec_offs = e * C + c_offs
    tl.store(dw_out_ptr + ec_offs, acc_dw, mask=c_mask)
    tl.store(db_out_ptr + ec_offs, acc_db, mask=c_mask)


@triton.jit
def _ebn_bwd_dx_fn(
    x_ptr,
    dy_ptr,
    mean_ptr,
    rstd_ptr,
    weight_ptr,
    bias_ptr,
    dw_ptr,
    db_ptr,
    dx_ptr,
    B,
    C,
    APPLY_RELU: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0)
    b_blk = tl.program_id(1)
    c_blk = tl.program_id(2)

    b_offs = b_blk * BLOCK_B + tl.arange(0, BLOCK_B)
    c_offs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    b_mask = b_offs < B
    c_mask = c_offs < C

    ec_offs = e * C + c_offs
    mean = tl.load(mean_ptr + ec_offs, mask=c_mask, other=0.0)
    rstd = tl.load(rstd_ptr + ec_offs, mask=c_mask, other=1.0)
    w = tl.load(weight_ptr + ec_offs, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + ec_offs, mask=c_mask, other=0.0)
    dw = tl.load(dw_ptr + ec_offs, mask=c_mask, other=0.0)
    db = tl.load(db_ptr + ec_offs, mask=c_mask, other=0.0)

    inv_b = 1.0 / B.to(tl.float32)
    w_rstd = w * rstd
    mean_dy = db * inv_b
    mean_dy_xhat = dw * inv_b

    e_base = e.to(tl.int64) * B * C
    ptrs = e_base + b_offs[:, None].to(tl.int64) * C + c_offs[None, :]
    mask = b_mask[:, None] & c_mask[None, :]
    x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    xhat = (x - mean[None, :]) * rstd[None, :]
    if APPLY_RELU:
        pre_relu = xhat * w[None, :] + bias[None, :]
        dy = tl.where(pre_relu > 0.0, dy, 0.0)
    dx = w_rstd[None, :] * (dy - mean_dy[None, :] - xhat * mean_dy_xhat[None, :])
    tl.store(dx_ptr + ptrs, dx, mask=mask)


_ebn_bwd_reduce_p1 = _ebn_bwd_reduce_p1_fn
_ebn_bwd_reduce_merge = _ebn_bwd_reduce_merge_fn
_ebn_bwd_dx = _ebn_bwd_dx_fn


@torch.library.custom_op("unilab_flashsac::ensemble_bn_bwd", mutates_args=())
def _ensemble_bn_bwd_op(
    x: torch.Tensor,
    dy: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    apply_relu: bool,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E, B, C = x.shape
    if x.stride(1) != C or x.stride(2) != 1 or x.stride(0) not in (0, B * C):
        x = x.contiguous()
    if need_dx and x.stride(0) == 0:
        x = x.contiguous()
    stride_e = int(x.stride(0))
    dy = dy.contiguous()
    device = x.device
    # Narrow channels (C <= 256) need SPLIT_B=32 to saturate SMs; wide channels use SPLIT_B=16.
    split_b = 32 if C <= 256 else 16
    block_b = 16 if C <= 256 else 8
    part_dw = torch.empty((split_b, E, C), dtype=torch.float32, device=device)
    part_db = torch.empty((split_b, E, C), dtype=torch.float32, device=device)
    dw = torch.empty((E, C), dtype=torch.float32, device=device)
    db = torch.empty((E, C), dtype=torch.float32, device=device)

    _ebn_bwd_reduce_p1[(E, triton.cdiv(C, 64), split_b)](
        x,
        dy,
        mean,
        rstd,
        weight,
        bias,
        part_dw,
        part_db,
        stride_e,
        E,
        B,
        C,
        APPLY_RELU=bool(apply_relu),
        SPLIT_B=split_b,
        BLOCK_B=block_b,
        BLOCK_C=64,
        num_warps=4,
    )
    _ebn_bwd_reduce_merge[(E, triton.cdiv(C, 64))](
        part_dw,
        part_db,
        dw,
        db,
        E,
        C,
        SPLIT_B=split_b,
        BLOCK_C=64,
        num_warps=4,
    )
    if need_dx:
        dx = torch.empty_like(x)
        _ebn_bwd_dx[(E, triton.cdiv(B, 32), triton.cdiv(C, 64))](
            x,
            dy,
            mean,
            rstd,
            weight,
            bias,
            dw,
            db,
            dx,
            B,
            C,
            APPLY_RELU=bool(apply_relu),
            BLOCK_B=32,
            BLOCK_C=64,
            num_warps=4,
        )
    else:
        dx = torch.empty(0, dtype=x.dtype, device=device)
    return dx, dw, db


@_ensemble_bn_bwd_op.register_fake
def _ensemble_bn_bwd_fake(
    x: torch.Tensor,
    dy: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    apply_relu: bool,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dy, mean, rstd, weight, bias, apply_relu, need_dw
    E, _B, C = x.shape
    dx = torch.empty_like(x) if need_dx else torch.empty(0, dtype=x.dtype, device=x.device)
    return (
        dx,
        torch.empty((E, C), dtype=torch.float32, device=x.device),
        torch.empty((E, C), dtype=torch.float32, device=x.device),
    )


def fused_ensemble_bn_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    apply_relu: bool,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton backward for ``EnsembleUnitBatchNorm`` (+ optional ReLU) with zero ``dy`` HBM write."""
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        _ensemble_bn_bwd_op(
            x, dy, mean, rstd, weight, bias, bool(apply_relu), bool(need_dx), bool(need_dw)
        ),
    )


def fused_explore_step(
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    dones: torch.Tensor | None,
    zeta_cdf: torch.Tensor,
    noise: torch.Tensor,
    repeat_count: torch.Tensor,
    repeat_target: torch.Tensor,
    rng_counter: torch.Tensor,
    out_action: torch.Tensor,
    seed: int,
) -> None:
    """Update zeta-repeat exploration noise and write ``tanh(mean + std * noise)`` in one kernel.

    Fully branchless, fixed-address, and CUDA-graph capturable using Triton's
    device-side Philox counter-based PRNG.
    """
    batch_size, action_dim = mean.shape
    zeta_max = int(zeta_cdf.numel())
    block_a = max(16, int(triton.next_power_of_2(action_dim)))
    block_z = max(16, int(triton.next_power_of_2(zeta_max)))
    has_dones = dones is not None
    dones_arg = dones if dones is not None else repeat_count
    _explore_step[(batch_size,)](
        mean,
        std,
        dones_arg,
        zeta_cdf,
        noise,
        repeat_count,
        repeat_target,
        rng_counter,
        out_action,
        int(seed) & 0x7FFFFFFF,
        action_dim,
        HAS_DONES=has_dones,
        ZETA_MAX=zeta_max,
        BLOCK_A=block_a,
        BLOCK_Z=block_z,
        num_warps=2 if block_a <= 64 else 4,
    )
    rng_counter.add_(1)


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
        items: list[tuple[int, int]] = []
        max_width = 0
        for index, (first, joint, _mode, _gain) in enumerate(groups):
            width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
            max_width = max(max_width, width)
            rows = first.numel() // first.shape[-1]
            items.extend((index, r) for r in range(rows))
        block = min(512, max(64, int(triton.next_power_of_2(max_width))))
        self._group_ids = column([g for g, _r in items], torch.int32)
        self._row_ids = column([r for _g, r in items], torch.int32)
        self._block = block

    def __call__(self) -> None:
        base, joint, len_a, len_b, gain, eps, mode = self._tables
        _renorm_rows[(self._row_ids.numel(),)](
            base,
            joint,
            len_a,
            len_b,
            gain,
            eps,
            mode,
            self._group_ids,
            self._row_ids,
            BLOCK=self._block,
            num_warps=_WARPS.get(self._block, 4),
        )


_fused_step_prep: Any
_fused_adam_renorm_polyak: Any
_fused_temp_adam_step: Any


@triton.jit
def _fused_step_prep_fn(
    loss_ptr,
    dp_found_inf_ptr,
    grad_scale_ptr,
    epoch_ptr,
    lr_in_ptr,
    lr_scale_ptr,
    step_ptr,
    scalars_out_ptr,
    finite_out_ptr,
    log_beta1,
    log_beta2,
    tau,
    peak_lr,
    init_ratio,
    end_ratio,
    warmup_steps,
    decay_steps,
    CHECK_DP_FOUND_INF: tl.constexpr,
    ADVANCE_COSINE_LR: tl.constexpr,
    WRITE_FINITE_FLAG: tl.constexpr,
):
    loss_val = tl.load(loss_ptr).to(tl.float32)
    loss_finite = (loss_val == loss_val) & (tl.abs(loss_val) <= FLT_MAX_FINITE)
    if CHECK_DP_FOUND_INF:
        dp_bad = tl.load(dp_found_inf_ptr).to(tl.float32) != 0.0
        skip = (~loss_finite) | dp_bad
    else:
        skip = ~loss_finite

    if WRITE_FINITE_FLAG:
        tl.store(finite_out_ptr, tl.where(skip, 0.0, 1.0).to(tl.float32))

    if ADVANCE_COSINE_LR:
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
        lr_scale = tl.load(lr_scale_ptr).to(tl.float32)
        lr = peak_lr * tl.where(in_warmup, wu_mult, dec_mult) * lr_scale
        tl.store(lr_in_ptr, lr.to(tl.float32))
        tl.store(epoch_ptr, epoch + 1)
    else:
        lr = tl.load(lr_in_ptr).to(tl.float32)

    step = tl.load(step_ptr).to(tl.float32)
    next_step = step + tl.where(skip, 0.0, 1.0)
    bias1 = tl.maximum(1.0 - tl.exp(next_step * log_beta1), 1e-12)
    bias2 = tl.maximum(1.0 - tl.exp(next_step * log_beta2), 1e-12)
    bias2_sqrt = tl.sqrt(bias2)
    step_size = lr / bias1
    inv_bias2_sqrt = 1.0 / bias2_sqrt
    grad_scale = tl.load(grad_scale_ptr).to(tl.float32)
    inv_grad_scale = 1.0 / grad_scale
    eff_tau = tl.where(skip, 0.0, tau).to(tl.float32)

    tl.store(step_ptr, next_step)
    tl.store(scalars_out_ptr + 0, step_size)
    tl.store(scalars_out_ptr + 1, inv_bias2_sqrt)
    tl.store(scalars_out_ptr + 2, inv_grad_scale)
    tl.store(scalars_out_ptr + 3, tl.where(skip, 1.0, 0.0).to(tl.float32))
    tl.store(scalars_out_ptr + 4, eff_tau)


@triton.jit
def _fused_adam_renorm_polyak_fn(
    flat_p_ptr,
    flat_g_ptr,
    flat_m_ptr,
    flat_v_ptr,
    scalars_ptr,
    off_a_ptr,
    off_b_ptr,
    len_a_ptr,
    len_b_ptr,
    gain_ptr,
    mode_ptr,
    tgt_a_ptr,
    tgt_b_ptr,
    group_ptr,
    row_ptr,
    beta1,
    one_minus_beta1,
    beta2,
    one_minus_beta2,
    adam_eps,
    renorm_eps,
    HAS_POLYAK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    skip = tl.load(scalars_ptr + 3) != 0.0
    if skip:
        return
    step_size = tl.load(scalars_ptr + 0)
    inv_bias2_sqrt = tl.load(scalars_ptr + 1)
    inv_grad_scale = tl.load(scalars_ptr + 2)
    eff_tau = tl.load(scalars_ptr + 4)

    pid = tl.program_id(0)
    g = tl.load(group_ptr + pid)
    r = tl.load(row_ptr + pid)
    la = tl.load(len_a_ptr + g)
    lb = tl.load(len_b_ptr + g)
    total_len = la + lb
    base_a = tl.load(off_a_ptr + g).to(tl.int64) + r.to(tl.int64) * la.to(tl.int64)
    base_b = tl.load(off_b_ptr + g).to(tl.int64) + r.to(tl.int64) * lb.to(tl.int64)
    mode = tl.load(mode_ptr + g)
    gain_val = tl.load(gain_ptr + g)
    do_renorm = mode != RENORM_NONE
    clamp = mode == CLAMP

    ta_ptr = flat_p_ptr
    tb_ptr = flat_p_ptr
    if HAS_POLYAK:
        ta_ptr = tl.load(tgt_a_ptr + g).to(tl.pointer_type(tl.float32)) + r.to(tl.int64) * la.to(
            tl.int64
        )
        tb_ptr = tl.load(tgt_b_ptr + g).to(tl.pointer_type(tl.float32)) + r.to(tl.int64) * lb.to(
            tl.int64
        )

    tile = tl.arange(0, BLOCK)
    if total_len <= BLOCK:
        in_a = tile < la
        in_b = (tile >= la) & (tile < total_len)
        b_tile = tile - la

        pa = tl.load(flat_p_ptr + base_a + tile, mask=in_a, other=0.0)
        ga = tl.load(flat_g_ptr + base_a + tile, mask=in_a, other=0.0) * inv_grad_scale
        ma = tl.load(flat_m_ptr + base_a + tile, mask=in_a, other=0.0)
        va = tl.load(flat_v_ptr + base_a + tile, mask=in_a, other=0.0)
        ma = beta1 * ma + one_minus_beta1 * ga
        va = beta2 * va + one_minus_beta2 * ga * ga
        pa = pa - step_size * (ma / (tl.sqrt(va) * inv_bias2_sqrt + adam_eps))
        tl.store(flat_m_ptr + base_a + tile, ma, mask=in_a)
        tl.store(flat_v_ptr + base_a + tile, va, mask=in_a)

        pb = tl.load(flat_p_ptr + base_b + b_tile, mask=in_b, other=0.0)
        if lb > 0:
            gb = tl.load(flat_g_ptr + base_b + b_tile, mask=in_b, other=0.0) * inv_grad_scale
            mb = tl.load(flat_m_ptr + base_b + b_tile, mask=in_b, other=0.0)
            vb = tl.load(flat_v_ptr + base_b + b_tile, mask=in_b, other=0.0)
            mb = beta1 * mb + one_minus_beta1 * gb
            vb = beta2 * vb + one_minus_beta2 * gb * gb
            pb = pb - step_size * (mb / (tl.sqrt(vb) * inv_bias2_sqrt + adam_eps))
            tl.store(flat_m_ptr + base_b + b_tile, mb, mask=in_b)
            tl.store(flat_v_ptr + base_b + b_tile, vb, mask=in_b)

        if do_renorm:
            sq_a = tl.where(in_a, pa * pa, 0.0)
            sq_b = tl.where(in_b, pb * pb, 0.0)
            total = tl.sum(sq_a, axis=0) + tl.sum(sq_b, axis=0)
            denom = tl.maximum(tl.sqrt_rn(total), renorm_eps)
            factor = gain_val * tl.rsqrt(total + renorm_eps)
            pa = tl.where(clamp, tl.math.div_rn(pa, denom), pa * factor)
            pb = tl.where(clamp, tl.math.div_rn(pb, denom), pb * factor)

        tl.store(flat_p_ptr + base_a + tile, pa, mask=in_a)
        if lb > 0:
            tl.store(flat_p_ptr + base_b + b_tile, pb, mask=in_b)

        if HAS_POLYAK:
            ta = tl.load(ta_ptr + tile, mask=in_a, other=0.0)
            tl.store(ta_ptr + tile, ta + eff_tau * (pa - ta), mask=in_a)
            if lb > 0:
                tb = tl.load(tb_ptr + b_tile, mask=in_b, other=0.0)
                tl.store(tb_ptr + b_tile, tb + eff_tau * (pb - tb), mask=in_b)
    else:
        total = tl.zeros((), dtype=tl.float32)
        off = 0
        while off < total_len:
            offs = off + tile
            in_a = offs < la
            in_b = (offs >= la) & (offs < total_len)
            b_offs = offs - la

            pa = tl.load(flat_p_ptr + base_a + offs, mask=in_a, other=0.0)
            ga = tl.load(flat_g_ptr + base_a + offs, mask=in_a, other=0.0) * inv_grad_scale
            ma = tl.load(flat_m_ptr + base_a + offs, mask=in_a, other=0.0)
            va = tl.load(flat_v_ptr + base_a + offs, mask=in_a, other=0.0)
            ma = beta1 * ma + one_minus_beta1 * ga
            va = beta2 * va + one_minus_beta2 * ga * ga
            pa = pa - step_size * (ma / (tl.sqrt(va) * inv_bias2_sqrt + adam_eps))
            tl.store(flat_m_ptr + base_a + offs, ma, mask=in_a)
            tl.store(flat_v_ptr + base_a + offs, va, mask=in_a)
            tl.store(flat_p_ptr + base_a + offs, pa, mask=in_a)

            pb = tl.load(flat_p_ptr + base_b + b_offs, mask=in_b, other=0.0)
            if lb > 0:
                gb = tl.load(flat_g_ptr + base_b + b_offs, mask=in_b, other=0.0) * inv_grad_scale
                mb = tl.load(flat_m_ptr + base_b + b_offs, mask=in_b, other=0.0)
                vb = tl.load(flat_v_ptr + base_b + b_offs, mask=in_b, other=0.0)
                mb = beta1 * mb + one_minus_beta1 * gb
                vb = beta2 * vb + one_minus_beta2 * gb * gb
                pb = pb - step_size * (mb / (tl.sqrt(vb) * inv_bias2_sqrt + adam_eps))
                tl.store(flat_m_ptr + base_b + b_offs, mb, mask=in_b)
                tl.store(flat_v_ptr + base_b + b_offs, vb, mask=in_b)
                tl.store(flat_p_ptr + base_b + b_offs, pb, mask=in_b)

            if do_renorm:
                total += tl.sum(tl.where(in_a, pa * pa, 0.0), axis=0) + tl.sum(
                    tl.where(in_b, pb * pb, 0.0), axis=0
                )
            elif HAS_POLYAK:
                ta = tl.load(ta_ptr + offs, mask=in_a, other=0.0)
                tl.store(ta_ptr + offs, ta + eff_tau * (pa - ta), mask=in_a)
                if lb > 0:
                    tb = tl.load(tb_ptr + b_offs, mask=in_b, other=0.0)
                    tl.store(tb_ptr + b_offs, tb + eff_tau * (pb - tb), mask=in_b)
            off += BLOCK

        if do_renorm:
            denom = tl.maximum(tl.sqrt_rn(total), renorm_eps)
            factor = gain_val * tl.rsqrt(total + renorm_eps)
            off = 0
            while off < total_len:
                offs = off + tile
                in_a = offs < la
                in_b = (offs >= la) & (offs < total_len)
                b_offs = offs - la
                pa = tl.load(flat_p_ptr + base_a + offs, mask=in_a, other=0.0)
                pa = tl.where(clamp, tl.math.div_rn(pa, denom), pa * factor)
                tl.store(flat_p_ptr + base_a + offs, pa, mask=in_a)
                if HAS_POLYAK:
                    ta = tl.load(ta_ptr + offs, mask=in_a, other=0.0)
                    tl.store(ta_ptr + offs, ta + eff_tau * (pa - ta), mask=in_a)
                if lb > 0:
                    pb = tl.load(flat_p_ptr + base_b + b_offs, mask=in_b, other=0.0)
                    pb = tl.where(clamp, tl.math.div_rn(pb, denom), pb * factor)
                    tl.store(flat_p_ptr + base_b + b_offs, pb, mask=in_b)
                    if HAS_POLYAK:
                        tb = tl.load(tb_ptr + b_offs, mask=in_b, other=0.0)
                        tl.store(tb_ptr + b_offs, tb + eff_tau * (pb - tb), mask=in_b)
                off += BLOCK


@triton.jit
def _fused_temp_adam_step_fn(
    log_temp_ptr,
    m_ptr,
    v_ptr,
    step_ptr,
    epoch_ptr,
    lr_in_ptr,
    lr_scale_ptr,
    entropy_ptr,
    temp_loss_out_ptr,
    post_temp_out_ptr,
    target_entropy,
    beta1,
    one_minus_beta1,
    beta2,
    one_minus_beta2,
    log_beta1,
    log_beta2,
    adam_eps,
    peak_lr,
    init_ratio,
    end_ratio,
    warmup_steps,
    decay_steps,
    ADVANCE_COSINE_LR: tl.constexpr,
):
    lt = tl.load(log_temp_ptr).to(tl.float32)
    tv = tl.exp(lt)
    ent = tl.load(entropy_ptr).to(tl.float32)
    tloss = tv * (ent - target_entropy)
    tl.store(temp_loss_out_ptr, tloss)

    is_finite = (tloss == tloss) & (tl.abs(tloss) <= FLT_MAX_FINITE)
    if ADVANCE_COSINE_LR:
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
        lr_scale = tl.load(lr_scale_ptr).to(tl.float32)
        lr = peak_lr * tl.where(in_warmup, wu_mult, dec_mult) * lr_scale
        tl.store(lr_in_ptr, lr.to(tl.float32))
        tl.store(epoch_ptr, epoch + 1)
    else:
        lr = tl.load(lr_in_ptr).to(tl.float32)

    if is_finite:
        step = tl.load(step_ptr).to(tl.float32) + 1.0
        bias1 = 1.0 - tl.exp(step * log_beta1)
        bias2_sqrt = tl.sqrt(1.0 - tl.exp(step * log_beta2))
        g = tloss
        m = beta1 * tl.load(m_ptr).to(tl.float32) + one_minus_beta1 * g
        v = beta2 * tl.load(v_ptr).to(tl.float32) + one_minus_beta2 * g * g
        new_lt = lt - (lr / bias1) * (m / (tl.sqrt(v) / bias2_sqrt + adam_eps))
        tl.store(step_ptr, step)
        tl.store(m_ptr, m)
        tl.store(v_ptr, v)
        tl.store(log_temp_ptr, new_lt)
        tl.store(post_temp_out_ptr, tl.exp(new_lt))
    else:
        tl.store(post_temp_out_ptr, tv)


_fused_step_prep = _fused_step_prep_fn
_fused_adam_renorm_polyak = _fused_adam_renorm_polyak_fn
_fused_temp_adam_step = _fused_temp_adam_step_fn


def launch_fused_temp_adam_step(
    *,
    flat_adam: Any,
    epoch: torch.Tensor,
    lr_in: torch.Tensor,
    lr_scale: torch.Tensor,
    entropy: torch.Tensor,
    temp_loss_out: torch.Tensor,
    post_temp_out: torch.Tensor,
    target_entropy: float,
    peak_lr: float,
    init_ratio: float,
    end_ratio: float,
    warmup_steps: int,
    decay_steps: int,
    advance_cosine_lr: bool,
) -> None:
    """Fuse temperature loss, analytical backward, cosine LR, Adam update, and post-exp into 1 kernel."""
    _fused_temp_adam_step[(1,)](
        flat_adam._flat["p"],
        flat_adam._flat["m"],
        flat_adam._flat["v"],
        flat_adam._step,
        epoch,
        lr_in,
        lr_scale,
        entropy,
        temp_loss_out,
        post_temp_out,
        float(target_entropy),
        float(flat_adam._beta1),
        float(1.0 - flat_adam._beta1),
        float(flat_adam._beta2),
        float(1.0 - flat_adam._beta2),
        float(math.log(flat_adam._beta1)),
        float(math.log(flat_adam._beta2)),
        float(flat_adam._eps_float),
        float(peak_lr),
        float(init_ratio),
        float(end_ratio),
        int(warmup_steps),
        int(decay_steps),
        ADVANCE_COSINE_LR=bool(advance_cosine_lr),
    )


class FusedAdamRenormPolyak:
    """One-pass Triton mega-kernel fusing FlatAdam + RowRenormalizer + Polyak EMA + finite gate."""

    @classmethod
    def build(
        cls,
        *,
        module: nn.Module,
        optimizer: Any,
        normalize: bool,
        target_module: nn.Module | None = None,
    ) -> FusedAdamRenormPolyak | None:
        """Build device tables covering every parameter of ``optimizer``, or ``None`` if unsupported."""
        from unilab.rl.algos.common.flat_adam import FlatAdam  # noqa: PLC0415

        if not isinstance(optimizer, FlatAdam):
            return None
        seg_by_ptr: dict[int, tuple[torch.Tensor, int, int]] = {
            p.data_ptr(): (p, off, numel) for p, off, numel in optimizer._segments
        }
        tgt_by_src_ptr: dict[int, torch.Tensor] = {}
        if target_module is not None:
            src_params = list(module.parameters())
            tgt_params = list(target_module.parameters())
            if len(src_params) != len(tgt_params):
                return None
            for sp, tp in zip(src_params, tgt_params, strict=True):
                if (
                    tp.device != sp.device
                    or tp.dtype != torch.float32
                    or tp.shape != sp.shape
                    or not tp.is_contiguous()
                ):
                    return None
                tgt_by_src_ptr[sp.data_ptr()] = tp

        covered: set[int] = set()
        groups: list[tuple[torch.Tensor, torch.Tensor | None, int, float]] = []
        if normalize:
            try:
                renorm_groups = _groups(module)
            except TypeError:
                return None
            if not _fusable(renorm_groups):
                return None
            for first, joint, mode, gain in renorm_groups:
                if first.data_ptr() not in seg_by_ptr:
                    return None
                if joint is not None and joint.data_ptr() not in seg_by_ptr:
                    return None
                groups.append((first, joint, int(mode), float(gain)))
                covered.add(first.data_ptr())
                if joint is not None:
                    covered.add(joint.data_ptr())

        # Cover all remaining parameters (e.g., 1D biases or all params when normalize=False).
        for p, _off, _numel in optimizer._segments:
            if p.data_ptr() in covered:
                continue
            width = p.shape[-1] if p.ndim >= 1 else 1
            if triton.next_power_of_2(width) > MAX_ROW:
                return None
            groups.append((p, None, int(RENORM_NONE), 0.0))
            covered.add(p.data_ptr())

        if len(covered) != len(optimizer._segments):
            return None
        return cls(
            optimizer=optimizer,
            groups=groups,
            seg_by_ptr=seg_by_ptr,
            tgt_by_src_ptr=tgt_by_src_ptr if target_module is not None else None,
        )

    def __init__(
        self,
        *,
        optimizer: Any,
        groups: list[tuple[torch.Tensor, torch.Tensor | None, int, float]],
        seg_by_ptr: dict[int, tuple[torch.Tensor, int, int]],
        tgt_by_src_ptr: dict[int, torch.Tensor] | None,
    ) -> None:
        self._optimizer = optimizer
        self._has_target = tgt_by_src_ptr is not None
        device = optimizer._step.device
        self._scalars = torch.zeros(5, dtype=torch.float32, device=device)

        def col(values: list[Any], dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=device)

        off_a: list[int] = []
        off_b: list[int] = []
        len_a: list[int] = []
        len_b: list[int] = []
        gains: list[float] = []
        modes: list[int] = []
        tgt_a: list[int] = []
        tgt_b: list[int] = []
        items: list[tuple[int, int]] = []
        max_width = 0

        for idx, (first, joint, mode, gain) in enumerate(groups):
            _, oa, _ = seg_by_ptr[first.data_ptr()]
            la = int(first.shape[-1]) if first.ndim >= 1 else 1
            if joint is not None:
                _, ob, _ = seg_by_ptr[joint.data_ptr()]
                lb = int(joint.shape[-1])
            else:
                ob, lb = oa, 0
            off_a.append(oa)
            off_b.append(ob)
            len_a.append(la)
            len_b.append(lb)
            gains.append(gain)
            modes.append(mode)
            if tgt_by_src_ptr is not None:
                ta = tgt_by_src_ptr[first.data_ptr()]
                tb = tgt_by_src_ptr[joint.data_ptr()] if joint is not None else ta
                tgt_a.append(ta.data_ptr())
                tgt_b.append(tb.data_ptr())
            else:
                tgt_a.append(first.data_ptr())
                tgt_b.append(first.data_ptr())
            width = la + lb
            max_width = max(max_width, width)
            rows = max(1, first.numel() // la)
            items.extend((idx, r) for r in range(rows))

        self._off_a = col(off_a, torch.int32)
        self._off_b = col(off_b, torch.int32)
        self._len_a = col(len_a, torch.int32)
        self._len_b = col(len_b, torch.int32)
        self._gains = col(gains, torch.float32)
        self._modes = col(modes, torch.int32)
        self._tgt_a = col(tgt_a, torch.int64)
        self._tgt_b = col(tgt_b, torch.int64)
        self._group_ids = col([g for g, _r in items], torch.int32)
        self._row_ids = col([r for _g, r in items], torch.int32)
        self._block = min(512, max(64, int(triton.next_power_of_2(max_width))))

    def step(
        self,
        *,
        loss: torch.Tensor,
        dp_found_inf: torch.Tensor,
        check_dp_found_inf: bool,
        grad_scale: torch.Tensor,
        epoch: torch.Tensor,
        lr_in: torch.Tensor,
        lr_scale: torch.Tensor,
        advance_cosine_lr: bool,
        finite_out: torch.Tensor,
        write_finite_flag: bool,
        tau: float,
        apply_polyak: bool,
        peak_lr: float,
        init_ratio: float,
        end_ratio: float,
        warmup_steps: int,
        decay_steps: int,
    ) -> None:
        """Fold gradients and run fused finite-gate + cosine-LR + Adam + RowRenorm + Polyak."""
        opt = self._optimizer
        opt._adopt_state(stepping=True)
        use_polyak = bool(apply_polyak and self._has_target)
        _fused_step_prep[(1,)](
            loss,
            dp_found_inf,
            grad_scale,
            epoch,
            lr_in,
            lr_scale,
            opt._step,
            self._scalars,
            finite_out,
            float(math.log(opt._beta1)),
            float(math.log(opt._beta2)),
            float(tau if use_polyak else 0.0),
            float(peak_lr),
            float(init_ratio),
            float(end_ratio),
            int(warmup_steps),
            int(decay_steps),
            CHECK_DP_FOUND_INF=bool(check_dp_found_inf),
            ADVANCE_COSINE_LR=bool(advance_cosine_lr),
            WRITE_FINITE_FLAG=bool(write_finite_flag),
        )
        _fused_adam_renorm_polyak[(self._row_ids.numel(),)](
            opt._flat["p"],
            opt._flat["g"],
            opt._flat["m"],
            opt._flat["v"],
            self._scalars,
            self._off_a,
            self._off_b,
            self._len_a,
            self._len_b,
            self._gains,
            self._modes,
            self._tgt_a,
            self._tgt_b,
            self._group_ids,
            self._row_ids,
            float(opt._beta1),
            float(1.0 - opt._beta1),
            float(opt._beta2),
            float(1.0 - opt._beta2),
            float(opt._eps_float),
            float(EPS),
            HAS_POLYAK=use_polyak,
            BLOCK=self._block,
            num_warps=_WARPS.get(self._block, 4),
        )
