"""Observation normalization for RL training."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of observations using running statistics."""

    _mean: torch.Tensor
    _var: torch.Tensor
    _std: torch.Tensor
    count: torch.Tensor

    def __init__(self, shape, device, eps=1e-2):
        super().__init__()
        self.eps = eps
        self.device = device
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0).to(device))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long).to(device))

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    @torch.no_grad()
    def forward(self, x: torch.Tensor, center: bool = True, update: bool = True) -> torch.Tensor:
        if self.training and update:
            self.update(x)
        if center:
            return (x - self._mean) / (self._std + self.eps)
        else:
            return x / (self._std + self.eps)

    def update(self, x):
        batch_size = x.shape[0]
        batch_mean = torch.mean(x, dim=0, keepdim=True)
        batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)
        self.update_from_moments(batch_mean, batch_var, batch_size)

    @torch.no_grad()
    def update_from_moments(
        self,
        batch_mean: torch.Tensor,
        batch_var: torch.Tensor,
        batch_count: int | torch.Tensor,
    ) -> None:
        """Update running stats from precomputed batch moments."""
        batch_mean = batch_mean.to(device=self._mean.device, dtype=self._mean.dtype).view_as(
            self._mean
        )
        batch_var = batch_var.to(device=self._var.device, dtype=self._var.dtype).view_as(self._var)
        count_val: int | torch.Tensor
        if isinstance(batch_count, torch.Tensor):
            count_val = batch_count.to(device=self.count.device, dtype=self.count.dtype)
        else:
            # Keep Python int scalars off the CPU->CUDA copy path so Welford updates
            # remain safe inside CUDA graph capture.
            count_val = int(batch_count)

        new_count = self.count + count_val

        # Welford's online algorithm
        delta = batch_mean - self._mean
        self._mean.copy_(self._mean + delta * (count_val / new_count))
        delta2 = batch_mean - self._mean
        m_a = self._var * self.count
        m_b = batch_var * count_val
        M2 = m_a + m_b + delta * delta2 * count_val
        self._var.copy_(M2 / new_count)
        self._std.copy_(self._var.sqrt())
        self.count.copy_(new_count)
