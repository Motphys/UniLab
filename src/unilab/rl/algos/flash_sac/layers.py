"""FlashSAC layers and lightweight normalization helpers."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Stable log|det J_tanh(x)| term."""
    return cast(torch.Tensor, 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x)))


class UnitLinear(nn.Module):
    """Linear layer with post-step weight normalization."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.w(x))

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
    """BatchNorm variant with normalized affine parameters."""

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(self, input_dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("running_mean", torch.zeros(input_dim))
        self.register_buffer("running_var", torch.ones(input_dim))
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=training,
            momentum=self.momentum,
            eps=self.eps,
        )

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight + self.bias * self.bias, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + 1e-8)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class UnitRMSNorm(nn.Module):
    """RMSNorm with unit-length scale vector."""

    def __init__(self, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + 1e-8)
            self.weight.mul_(norm_factor)


class FlashSACEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = UnitBatchNorm(input_dim)
        self.w = UnitLinear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class FlashSACBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.norm1 = UnitBatchNorm(hidden_dim * expansion)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm2 = UnitBatchNorm(hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        x = self.w1(x)
        x = self.norm1(x, training=training)
        x = F.relu(x)
        x = self.w2(x)
        x = self.norm2(x, training=training)
        x = F.relu(x)
        return x + residual


class NormalTanhPolicy(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.mean_w = UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.std_w = UnitLinear(hidden_dim, action_dim)
        self.std_bias = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = F.linear(x, self.mean_w.w.weight, self.mean_bias)
        raw_log_std = F.linear(x, self.std_w.w.weight, self.std_bias)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std)
        )
        std = torch.exp(log_std)
        return mean, std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mean, std = self.get_mean_and_std(x)
        # ``std`` is positive by construction (exp of bounded log_std). The
        # distribution's generic validation performs a GPU-to-host truth check,
        # which CUDA forbids while this actor is captured into an optimizer graph.
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        raw_action = dist.rsample()
        tanh_action = torch.tanh(raw_action)
        log_prob = dist.log_prob(raw_action)
        log_prob = log_prob - safe_tanh_log_det_jacobian(raw_action)
        log_prob = log_prob.sum(dim=-1)
        return tanh_action, {"log_prob": log_prob, "mean": mean, "std": std}


class EnsembleUnitLinear(nn.Module):
    def __init__(self, num_ensemble: int, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ensemble, output_dim, input_dim))
        for idx in range(num_ensemble):
            nn.init.orthogonal_(self.weight[idx], gain=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nbi,noi->nbo", x, self.weight)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class _BlockLinear(torch.autograd.Function):
    """``bmm(x, w^T)`` for ``x[ensemble, rows, in]`` and ``w[ensemble, out, in]``.

    The compiled backward of the einsum path delivers the bmm's weight gradient to
    AccumulateGrad as a transposed view, which AccumulateGrad cannot adopt: every block weight
    gradient (2.1M elements, four per critic update) is cloned. This Function runs the same
    three GEMMs with the same shapes and layouts and returns the weight gradient contiguous in
    ``[ensemble, out, in]``. Like the einsum path it saves the autocast operands the forward
    GEMM consumed, so the backward GEMMs need no extra casts.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.weight_dtype = weight.dtype
        weight = weight.to(x.dtype)
        ctx.save_for_backward(x, weight)
        return torch.bmm(x, weight.transpose(1, 2))

    @staticmethod
    def backward(
        ctx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x, weight = ctx.saved_tensors
        grad_out = grad_outputs[0].to(x.dtype)
        grad_x = torch.bmm(grad_out, weight) if ctx.needs_input_grad[0] else None
        grad_w = torch.bmm(grad_out.transpose(1, 2), x) if ctx.needs_input_grad[1] else None
        if grad_w is not None:
            grad_w = grad_w.to(ctx.weight_dtype)
        return grad_x, grad_w


class EnsembleBlockLinear(EnsembleUnitLinear):
    """Residual-block linear whose weight gradient is produced contiguous (#2690).

    The embedder and the categorical head stay on the einsum path: their narrow weights save
    in the contiguous orientation about as much as the separate backward costs them.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The cast autocast would apply inside the matmul, made explicit so that the Function
        # can save the cast operand for its backward.
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            x = x.to(torch.get_autocast_dtype(device_type))
        return cast(torch.Tensor, _BlockLinear.apply(x, self.weight))


class _HybridEnsembleBN(torch.autograd.Function):
    """Inductor-fusable EnsembleUnitBatchNorm apply with fused Triton backward.

    Batch statistics and running-stat ``lerp_`` updates run in pure PyTorch
    outside this Function so Inductor fuses them directly into the stats
    reduction kernel (and skips autograd entirely under ``torch.no_grad()``).
    Forward applies the affine + optional ReLU in pure PyTorch so Inductor
    fuses BN+ReLU into adjacent ``bmm`` kernels; backward runs our exact
    analytical BN Jacobian in Triton without materializing FP32 ``dy``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        apply_relu: bool,
    ) -> torch.Tensor:
        y = (x.float() - mean.unsqueeze(1)) * rstd.unsqueeze(1) * weight.unsqueeze(
            1
        ) + bias.unsqueeze(1)
        if apply_relu:
            y = F.relu(y)
        y = y.to(x.dtype)
        ctx.save_for_backward(x, mean, rstd, weight, bias)
        ctx.apply_relu = bool(apply_relu)
        return y

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        x, mean, rstd, weight, bias = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        if (
            x.device.type == "cuda"
            and x.ndim == 3
            and x.dtype in (torch.bfloat16, torch.float32)
            and weight.dtype == torch.float32
            and bias.dtype == torch.float32
        ):
            from unilab.rl.algos.flash_sac.kernels import fused_ensemble_bn_bwd  # noqa: PLC0415

            dx, dw, db = fused_ensemble_bn_bwd(
                x,
                grad_out,
                mean,
                rstd,
                weight,
                bias,
                apply_relu=ctx.apply_relu,
                need_dx=need_dx,
                need_dw=need_dw,
            )
            return (
                dx if need_dx else None,
                dw if ctx.needs_input_grad[1] else None,
                db if ctx.needs_input_grad[2] else None,
                None,
                None,
                None,
            )
        xhat = (x.float() - mean.unsqueeze(1)) * rstd.unsqueeze(1)
        dy = grad_out.float()
        if ctx.apply_relu:
            pre_relu = xhat * weight.unsqueeze(1) + bias.unsqueeze(1)
            dy = torch.where(pre_relu > 0.0, dy, 0.0)
        db = dy.sum(dim=1)
        dw = (dy * xhat).sum(dim=1)
        dx_out: torch.Tensor | None = None
        if need_dx:
            inv_b = 1.0 / float(x.shape[1])
            dx_out = (
                (weight * rstd).unsqueeze(1)
                * (dy - db.unsqueeze(1) * inv_b - xhat * (dw.unsqueeze(1) * inv_b))
            ).to(x.dtype)
        return (
            dx_out,
            dw if ctx.needs_input_grad[1] else None,
            db if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
        )


class EnsembleUnitBatchNorm(nn.Module):
    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(
        self, num_ensemble: int, input_dim: int, momentum: float = 0.01, eps: float = 1e-5
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, input_dim))
        self.register_buffer("running_mean", torch.zeros(num_ensemble, input_dim))
        self.register_buffer("running_var", torch.ones(num_ensemble, input_dim))
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: torch.Tensor, training: bool, *, apply_relu: bool = False) -> torch.Tensor:
        if training:
            with torch.no_grad():
                xf = x.float()
                mean = xf.mean(dim=1)
                var = xf.var(dim=1, correction=0)
                rstd = torch.rsqrt(var + self.eps)
                batch_size = max(x.shape[1], 1)
                correction = batch_size / max(batch_size - 1, 1)
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * correction, self.momentum)
            if torch.is_grad_enabled():
                return cast(
                    torch.Tensor,
                    _HybridEnsembleBN.apply(
                        x,
                        self.weight,
                        self.bias,
                        mean,
                        rstd,
                        apply_relu,
                    ),
                )
            y = (x.float() - mean.unsqueeze(1)) * rstd.unsqueeze(1) * self.weight.unsqueeze(
                1
            ) + self.bias.unsqueeze(1)
            if apply_relu:
                y = F.relu(y)
            return y.to(x.dtype)
        normed = (x.float() - self.running_mean.unsqueeze(1)) * torch.rsqrt(
            self.running_var.unsqueeze(1) + self.eps
        )
        out = normed * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)
        if apply_relu:
            out = F.relu(out)
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(
                self.weight * self.weight + self.bias * self.bias, dim=-1, keepdim=True
            )
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + 1e-8)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class EnsembleUnitRMSNorm(nn.Module):
    def __init__(self, num_ensemble: int, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight.unsqueeze(1)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight, dim=-1, keepdim=True)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + 1e-8)
            self.weight.mul_(norm_factor)


class EnsembleEmbedder(nn.Module):
    def __init__(self, num_ensemble: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = EnsembleUnitBatchNorm(num_ensemble, input_dim)
        self.w = EnsembleUnitLinear(num_ensemble, input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class EnsembleBlock(nn.Module):
    def __init__(self, num_ensemble: int, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = EnsembleBlockLinear(num_ensemble, hidden_dim, hidden_dim * expansion)
        self.norm1 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim * expansion)
        self.w2 = EnsembleBlockLinear(num_ensemble, hidden_dim * expansion, hidden_dim)
        self.norm2 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        x = self.w1(x)
        x = self.norm1(x, training=training, apply_relu=True)
        x = self.w2(x)
        x = self.norm2(x, training=training, apply_relu=True)
        return x + residual


class EnsembleCategoricalValue(nn.Module):
    support: torch.Tensor

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
    ):
        super().__init__()
        self.logit_w = EnsembleUnitLinear(num_ensemble, hidden_dim, num_bins)
        self.logit_bias = nn.Parameter(torch.zeros(num_ensemble, num_bins))
        self.register_buffer("support", torch.linspace(min_v, max_v, num_bins))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits = self.logit_w(x) + self.logit_bias.unsqueeze(1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        support = self.support.view(1, 1, -1)
        values = cast(torch.Tensor, torch.sum(probs * support, dim=-1))
        return values, {"log_prob": log_probs}
