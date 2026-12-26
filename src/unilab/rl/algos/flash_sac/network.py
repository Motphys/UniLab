"""FlashSAC actor, critic, and temperature modules."""

from __future__ import annotations

import copy
import math
from typing import Any, cast

import torch
import torch.nn as nn

from unilab.rl.algos.flash_sac.layers import (
    EnsembleBlock,
    EnsembleCategoricalValue,
    EnsembleEmbedder,
    EnsembleUnitRMSNorm,
    FlashSACBlock,
    FlashSACEmbedder,
    NormalTanhPolicy,
    UnitRMSNorm,
)


def _normalize_module_tree(module: nn.Module) -> None:
    with torch.no_grad():
        for child in module.modules():
            if child is module:
                continue
            normalize = getattr(child, "normalize_parameters", None)
            if callable(normalize):
                normalize()


class FlashSACActor(nn.Module):
    zeta_cdf: torch.Tensor
    _noise: torch.Tensor
    _repeat_count: torch.Tensor
    _repeat_target: torch.Tensor
    _rng_counter: torch.Tensor

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        noise_zeta_mu: float = 2.0,
        noise_zeta_max: int = 16,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.embedder = FlashSACEmbedder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim=hidden_dim, action_dim=action_dim)
        self.noise_zeta_mu = noise_zeta_mu
        self.noise_zeta_max = noise_zeta_max
        ns = torch.arange(1, noise_zeta_max + 1, dtype=torch.float32)
        pmf = ns.pow(-noise_zeta_mu)
        self.register_buffer("zeta_cdf", torch.cumsum(pmf / pmf.sum(), dim=0))
        self.register_buffer("_noise", torch.zeros(0), persistent=False)
        self.register_buffer("_repeat_count", torch.zeros(0, dtype=torch.int32), persistent=False)
        self.register_buffer("_repeat_target", torch.zeros(0, dtype=torch.int32), persistent=False)
        self.register_buffer("_rng_counter", torch.zeros(1, dtype=torch.int64), persistent=False)
        self._rng_seed: int = 0
        self._weight_sync_cache: tuple[int, list[torch.Tensor], list[torch.Tensor]] | None = None
        self.to(device)
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        _normalize_module_tree(self)

    def inference_startup_memory_categories(self, batch_size: int) -> dict[str, int]:
        """Return inference-only persistent tensor bytes for a collector batch."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("FlashSAC inference batch size must be an integer")
        if batch_size <= 0:
            raise ValueError("FlashSAC inference batch size must be positive")
        # Persistent exploration state is lazily allocated by the first actor
        # call: float32 noise plus two int32 repeat counters per environment.
        return {"persistent_exploration_scratch": batch_size * (self.action_dim * 4 + 2 * 4)}

    def _encode_trunk(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embedder(observations, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return cast(torch.Tensor, x)

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(torch.Tensor, self.post_norm(self._encode_trunk(observations, training)))

    def get_mean_and_std(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self._encode(observations, training=training)
        return self.predictor.get_mean_and_std(encoded)

    def forward(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = self._encode(observations, training=training)
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(encoded))

    def forward_prefix(
        self, observations: torch.Tensor, *, training: bool, output_rows: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run joint-batch trunk (BatchNorm over all rows) and predict on ``[:output_rows]``."""
        trunk = self._encode_trunk(observations, training=training)
        encoded = self.post_norm(trunk[:output_rows])
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(encoded))

    def as_export_module(self) -> "nn.Module":
        """Return a single-input/single-output wrapper suitable for torch.onnx.export."""
        actor = self

        class _Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = actor

            def forward(self, obs: torch.Tensor) -> torch.Tensor:
                mean, _std = self.base.get_mean_and_std(obs, training=False)
                return cast(torch.Tensor, torch.tanh(mean))

        return _Wrapper()

    def seed_exploration(self, seed: int) -> None:
        """Set the device PRNG seed and reset the step counter for exploration."""
        self._rng_seed = int(seed) & 0x7FFFFFFF
        self._rng_counter.zero_()

    def prepare_exploration_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Preallocate fixed-address exploration buffers before CUDA graph capture."""
        target_device = device if device is not None else self.zeta_cdf.device
        self._ensure_exploration_state(int(batch_size), self.action_dim, target_device, dtype)
        self.reset_exploration_state()

    def reset_exploration_state(self) -> None:
        """Zero exploration noise and repeat counters in place without reallocating."""
        self._noise.zero_()
        self._repeat_count.zero_()
        self._repeat_target.zero_()

    def _ensure_exploration_state(
        self, batch_size: int, action_dim: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        if (
            self._noise.shape == (batch_size, action_dim)
            and self._noise.device == device
            and self._noise.dtype == dtype
            and self._repeat_count.shape == (batch_size,)
            and self._repeat_count.device == device
            and self._repeat_target.shape == (batch_size,)
            and self._repeat_target.device == device
            and self._rng_counter.device == device
        ):
            return
        self._noise = torch.zeros(batch_size, action_dim, device=device, dtype=dtype)
        self._repeat_count = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self._repeat_target = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self._rng_counter = torch.zeros(1, device=device, dtype=torch.int64)

    def _sample_repeat_targets(self, batch_size: int, device: torch.device) -> torch.Tensor:
        draws = torch.rand(batch_size, device=device)
        cdf = self.zeta_cdf.to(device)
        return cast(
            torch.Tensor,
            torch.searchsorted(cdf, draws).to(torch.int32).add_(1).clamp_(max=self.noise_zeta_max),
        )

    @torch.no_grad()
    def explore_in_place(
        self,
        obs: torch.Tensor,
        out_action: torch.Tensor,
        dones: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Branchless, fixed-address, CUDA-graph-capturable exploration writing into ``out_action``."""
        if use_amp and obs.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                mean, std = self.get_mean_and_std(obs, training=False)
        else:
            mean, std = self.get_mean_and_std(obs, training=False)

        if deterministic:
            mean_out = mean if mean.dtype == out_action.dtype else mean.to(out_action.dtype)
            torch.tanh(mean_out, out=out_action)
            return out_action

        batch_size, action_dim = mean.shape
        self._ensure_exploration_state(batch_size, action_dim, out_action.device, torch.float32)

        if (
            out_action.device.type == "cuda"
            and out_action.dtype == torch.float32
            and out_action.is_contiguous()
            and mean.is_contiguous()
            and std.is_contiguous()
        ):
            from unilab.rl.algos.flash_sac.kernels import fused_explore_step  # noqa: PLC0415

            dones_arg = (
                dones.reshape(-1).contiguous()
                if dones is not None and dones.device == out_action.device
                else (
                    dones.to(device=out_action.device).reshape(-1).contiguous()
                    if dones is not None
                    else None
                )
            )
            fused_explore_step(
                mean=mean,
                std=std,
                dones=dones_arg,
                zeta_cdf=self.zeta_cdf,
                noise=self._noise,
                repeat_count=self._repeat_count,
                repeat_target=self._repeat_target,
                rng_counter=self._rng_counter,
                out_action=out_action,
                seed=self._rng_seed,
            )
            return out_action

        if dones is None:
            done_mask = torch.zeros(batch_size, device=out_action.device, dtype=torch.bool)
        elif dones.dtype == torch.bool:
            done_mask = dones.to(device=out_action.device).reshape(-1)
        else:
            done_mask = dones.to(device=out_action.device).reshape(-1) > 0.5

        reinit = done_mask | (self._repeat_count <= 0) | (self._repeat_count >= self._repeat_target)
        new_noise = torch.randn(
            batch_size, action_dim, device=out_action.device, dtype=torch.float32
        )
        new_target = self._sample_repeat_targets(batch_size, out_action.device)
        self._noise.copy_(torch.where(reinit.unsqueeze(-1), new_noise, self._noise))
        self._repeat_target.copy_(torch.where(reinit, new_target, self._repeat_target))
        self._repeat_count.copy_(
            torch.where(reinit, torch.ones_like(self._repeat_count), self._repeat_count + 1)
        )
        mean_f32 = mean if mean.dtype == torch.float32 else mean.float()
        std_f32 = std if std.dtype == torch.float32 else std.float()
        pre_action = mean_f32 + std_f32 * self._noise
        if out_action.dtype == torch.float32:
            torch.tanh(pre_action, out=out_action)
        else:
            out_action.copy_(torch.tanh(pre_action).to(out_action.dtype))
        return out_action

    @torch.no_grad()
    def explore(
        self,
        obs: torch.Tensor,
        dones: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        out_action = torch.empty(
            (obs.shape[0], self.action_dim),
            device=obs.device,
            dtype=torch.float32,
        )
        return self.explore_in_place(obs, out_action, dones=dones, deterministic=deterministic)

    @torch.no_grad()
    def sync_rollout_actor_from(self, source: "FlashSACActor") -> None:
        """Copy all parameters and persistent BN buffers from ``source`` in one fused launch."""
        source_id = id(source)
        cache = self._weight_sync_cache
        if cache is None or cache[0] != source_id:
            dst_tensors: list[torch.Tensor] = []
            src_tensors: list[torch.Tensor] = []
            for dst_p, src_p in zip(self.parameters(), source.parameters(), strict=True):
                dst_tensors.append(dst_p.data)
                src_tensors.append(src_p.data)
            for (dst_name, dst_b), (src_name, src_b) in zip(
                self.named_buffers(), source.named_buffers(), strict=True
            ):
                if dst_name != src_name:
                    raise RuntimeError(
                        f"Rollout actor buffer mismatch: {dst_name!r} != {src_name!r}"
                    )
                # Skip exploration runtime scratch buffers (non-persistent); copy BN stats & CDF.
                if dst_name in ("_noise", "_repeat_count", "_repeat_target", "_rng_counter"):
                    continue
                if dst_b.shape != src_b.shape or dst_b.dtype != src_b.dtype:
                    raise RuntimeError(f"Rollout actor buffer {dst_name!r} layout mismatch")
                dst_tensors.append(dst_b)
                src_tensors.append(src_b)
            cache = (source_id, dst_tensors, src_tensors)
            self._weight_sync_cache = cache
        torch._foreach_copy_(cache[1], cache[2])

    def build_rollout_copy(self, *, compile_inference: bool = False) -> "FlashSACActor":
        """Build a dedicated eval-mode copy for concurrent rollout-stream execution."""
        rollout = copy.deepcopy(self)
        rollout.eval()
        for param in rollout.parameters():
            param.requires_grad_(False)
        rollout._weight_sync_cache = None
        if compile_inference and rollout.zeta_cdf.device.type == "cuda":
            setattr(
                rollout,
                "get_mean_and_std",
                torch.compile(
                    rollout.get_mean_and_std,
                    dynamic=False,
                    mode="max-autotune-no-cudagraphs",
                ),
            )
        return rollout


class FlashSACDoubleCritic(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.embedder = EnsembleEmbedder(num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList([EnsembleBlock(num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(
            num_ensemble=num_qs,
            hidden_dim=hidden_dim,
            num_bins=num_bins,
            min_v=min_v,
            max_v=max_v,
        )
        self.to(device)
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        _normalize_module_tree(self)

    def _encode_trunk(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> torch.Tensor:
        x = torch.cat((observations, actions), dim=-1)
        x = x.unsqueeze(0).expand(self.predictor.logit_w.weight.shape[0], -1, -1)
        x = self.embedder(x, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return cast(torch.Tensor, x)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self._encode_trunk(observations, actions, training=training)
        x = self.post_norm(x)
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(x))

    def forward_slice(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool,
        start_row: int,
        end_row: int,
        return_values: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run joint-batch trunk (BatchNorm over all rows) and predict on ``[start_row:end_row]``."""
        x = self._encode_trunk(observations, actions, training=training)
        x = self.post_norm(x[:, start_row:end_row, :])
        logits = self.predictor.logit_w(x) + self.predictor.logit_bias.unsqueeze(1)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        if not return_values:
            return None, log_probs
        probs = log_probs.exp()
        support = self.predictor.support.view(1, 1, -1)
        values = cast(torch.Tensor, torch.sum(probs * support, dim=-1))
        return values, log_probs

    def forward_values_only(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Compute expected Q values without materializing log-probabilities."""
        x = self._encode_trunk(observations, actions, training=training)
        x = self.post_norm(x)
        logits = self.predictor.logit_w(x) + self.predictor.logit_bias.unsqueeze(1)
        probs = torch.nn.functional.softmax(logits, dim=-1)
        support = self.predictor.support.view(1, 1, -1)
        return cast(torch.Tensor, torch.sum(probs * support, dim=-1))


class FlashSACTemperature(nn.Module):
    def __init__(self, initial_value: float = 0.01):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([math.log(initial_value)], dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)
