"""Adam over one flat buffer per parameter group, for whole-cycle CUDA graphs.

UniLab arms every optimizer step on device: ``found_inf`` / ``grad_scale`` live on the
optimizer, ``lr`` is staged as a CUDA tensor before each captured ``step()``, and a non-finite
loss has to leave parameters, moments and step counters untouched.
``torch.optim.Adam(fused=True, capturable=True)`` meets that contract, but its multi-tensor
kernel is latency bound at FlashSAC's sizes: it gives one 512-thread block to each 16k-element
chunk, so a step costs about the same for the actor's 1.2M and the critic's 9M elements.
:class:`FlatAdam` keeps the contract, the state layout and ``state_dict`` while laying the
group's parameters, gradients and moments out as 16-element aligned segments of one flat CUDA
buffer each, so a single compiled kernel serves the whole group.

The re-layout happens before anything is compiled or captured: parameters keep their identity
and ``p.data`` becomes a view, autograd accumulates into gradient views, and ``state[p]`` holds
views plus the group's shared step counter.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.optim.optimizer import (
    _use_grad_for_differentiable,  # pyright: ignore[reportPrivateImportUsage]
)

ALIGN = 16  # elements per segment boundary: 64-byte aligned starts for every parameter


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


class FlatAdam(torch.optim.Adam):
    """``torch.optim.Adam`` whose group state lives in one flat CUDA buffer per role.

    The optimizer contract of the capturable fused Adam is unchanged: ``found_inf`` and
    ``grad_scale`` are read from the optimizer at every step, ``lr`` may be a device tensor,
    and a checkpoint written by either optimizer loads into the other. Construction re-lays
    the parameters out, so it has to happen before anything captures their addresses.
    """

    def __init__(self, params, **kwargs) -> None:
        for name in ("amsgrad", "maximize", "decoupled_weight_decay"):
            if kwargs.get(name):
                raise ValueError(f"FlatAdam does not support {name}")
        if kwargs.get("weight_decay", 0):
            raise ValueError("FlatAdam does not support weight_decay")
        super().__init__(params, capturable=True, foreach=False, fused=False, **kwargs)
        (group,) = self.param_groups
        # Keep the fused optimizer's flags in param_groups: they are part of the checkpoint and
        # a stock fused Adam resuming this state must stay fused.
        group.update(fused=True, foreach=None)
        device = group["params"][0].device
        self._never = torch.zeros((), device=device)
        self._ones = torch.ones((), device=device)
        betas = group["betas"]
        self._beta1 = float(betas[0])
        self._beta2 = float(betas[1])
        self._eps_float = float(group["eps"])
        self._step = torch.zeros((), dtype=torch.float32, device=device)
        self._scalars_scratch = torch.zeros(4, dtype=torch.float32, device=device)
        self._segments: list[tuple[torch.Tensor, int, int]] = []  # (parameter, offset, numel)
        self._relayout()

    @property
    def _params(self) -> list[torch.Tensor]:
        return [p for group in self.param_groups for p in group["params"]]

    def _relayout(self) -> None:
        params = self._params
        if any(
            p.device.type != "cuda" or p.dtype != torch.float32 or not p.is_contiguous()
            for p in params
        ):
            raise ValueError("FlatAdam needs contiguous float32 CUDA parameters")
        self._segments, total = [], 0
        for p in params:
            self._segments.append((p, total, p.numel()))
            total = _round_up(total + p.numel(), ALIGN)
        self._flat = {
            name: torch.zeros(total, device=params[0].device) for name in ("p", "g", "m", "v")
        }
        with torch.no_grad():
            for p, offset, numel in self._segments:
                flat_p = self._flat["p"][offset : offset + numel]
                flat_p.copy_(p.detach().reshape(-1))
                p.data = flat_p.view(p.shape)
        self._adopt_state(stepping=False)

    def _adopt_state(self, *, stepping: bool) -> None:
        """Point ``state[p]`` and ``p.grad`` at flat views, folding tensors that are not views.

        UniLab replaces ``p.grad`` with plain tensors in its cold paths and autograd hands over
        a fresh tensor whenever ``.grad`` was unset before the backward; both are copied into
        the flat gradient buffer here, in one ``_foreach_copy_`` launch.
        """
        flat_g, stale = self._flat["g"], []
        for p, offset, numel in self._segments:
            entry = self.state.get(p)
            if entry and entry["exp_avg"].data_ptr() != self._flat["m"].data_ptr() + 4 * offset:
                self._flat["m"][offset : offset + numel].copy_(entry["exp_avg"].reshape(-1))
                self._flat["v"][offset : offset + numel].copy_(entry["exp_avg_sq"].reshape(-1))
                self._step.copy_(entry["step"])
            self.state[p] = {
                "step": self._step,
                "exp_avg": self._flat["m"][offset : offset + numel].view(p.shape),
                "exp_avg_sq": self._flat["v"][offset : offset + numel].view(p.shape),
            }
            if p.grad is None:
                if stepping:
                    raise RuntimeError(
                        f"FlatAdam: parameter of shape {tuple(p.shape)} has no gradient"
                    )
            elif p.grad.data_ptr() != flat_g.data_ptr() + 4 * offset:
                stale.append((p.grad.reshape(-1), flat_g[offset : offset + numel]))
            p.grad = flat_g[offset : offset + numel].view(p.shape)
        if stale:
            torch._foreach_copy_(
                [destination for _source, destination in stale],
                [source for source, _destination in stale],
            )

    def state_dict(self) -> dict[str, Any]:
        """Return the fused Adam checkpoint layout: standalone tensors, one step per parameter.

        The update works on shared flat buffers and one step counter.  Handing those objects
        out would make a stock Adam that resumes the checkpoint misbehave: its foreach
        kernels coalesce state tensors that are views of one storage, and it would advance a
        shared step counter once per parameter.
        """
        packed: dict[str, Any] = super().state_dict()
        packed["state"] = {
            key: {name: value.clone() for name, value in entry.items()}
            for key, entry in packed["state"].items()
        }
        for entry in packed["state"].values():
            entry["step"] = self._step.clone()
        return packed

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self._adopt_state(stepping=False)

    @_use_grad_for_differentiable
    def step(self, closure=None):
        from unilab.rl.algos.common.kernels import launch_flat_adam_step  # noqa: PLC0415

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        (group,) = self.param_groups
        lr = group["lr"]
        if not torch.is_tensor(lr):
            lr = torch.tensor(float(lr), device=self._step.device)
        self._adopt_state(stepping=True)
        found_inf = getattr(self, "found_inf", self._never)
        grad_scale = getattr(self, "grad_scale", self._ones)
        launch_flat_adam_step(
            flat_p=self._flat["p"],
            flat_g=self._flat["g"],
            flat_m=self._flat["m"],
            flat_v=self._flat["v"],
            step=self._step,
            lr=lr,
            found_inf=found_inf,
            grad_scale=grad_scale,
            scalars_scratch=self._scalars_scratch,
            beta1=self._beta1,
            beta2=self._beta2,
            eps=self._eps_float,
        )
        return loss
