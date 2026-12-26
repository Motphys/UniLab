"""FlashSAC learner adapted to UniLab's off-policy contract."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Sequence, cast

import torch
import torch.nn as nn
import torch.optim as optim

from unilab.rl.algos.common.compile import get_torch_compile_for_device
from unilab.rl.algos.common.flat_adam import FlatAdam
from unilab.rl.algos.common.learner_base import (
    WholeCycleLearnerMixin,
    fused_adam_supported,
    mps_bf16_autocast_supported,
    resolve_amp_selection,
    resolve_finite_check_flags,
    validate_amp_compile_paths,
)
from unilab.rl.algos.common.normalization import EmpiricalNormalization
from unilab.rl.algos.common.performance import resolve_learner_performance_tier
from unilab.rl.algos.flash_sac.actor_spec import (
    FlashSACActorSpec,
    build_builtin_actor_semantics,
    build_custom_actor,
    build_custom_actor_semantics,
    validate_actor_semantics,
    validate_aux_losses,
)
from unilab.rl.algos.flash_sac.layers import UnitBatchNorm, UnitLinear, UnitRMSNorm
from unilab.rl.algos.flash_sac.network import (
    FlashSACActor,
    FlashSACDoubleCritic,
    FlashSACTemperature,
)
from unilab.rl.algos.flash_sac.objectives import (
    build_lr_lambda,
    compute_categorical_td_target,
    resolve_target_entropy,
    select_min_q_log_probs,
)


@dataclass
class RunningMeanStd:
    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    @classmethod
    def create(cls, device: torch.device) -> "RunningMeanStd":
        return cls(
            mean=torch.zeros(1, device=device, dtype=torch.float32),
            var=torch.ones(1, device=device, dtype=torch.float32),
            count=torch.tensor(1e-4, device=device, dtype=torch.float32),
        )

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1).to(dtype=torch.float32)
        if x.numel() == 0:
            return
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = torch.tensor(float(x.numel()), device=x.device, dtype=torch.float32)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        correction = delta.pow(2) * self.count * batch_count / total_count
        new_var = (m_a + m_b + correction) / total_count

        # Keep the original storage alive.  A whole-cycle CUDA Graph captures
        # these addresses, while the runner continues to update reward
        # statistics between learner cycles.
        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(total_count)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.mean.copy_(state_dict["mean"])
        self.var.copy_(state_dict["var"])
        self.count.copy_(state_dict["count"])


class RewardNormalizer:
    """Adaptive reward scaling with running discounted-return statistics."""

    def __init__(
        self,
        gamma: float,
        g_max: float,
        device: torch.device,
        eps: float = 1e-8,
    ):
        self.gamma = gamma
        self.g_max = g_max
        self.eps = eps
        self.device = device
        self.rms = RunningMeanStd.create(device)
        self.g_r = torch.zeros(0, device=device, dtype=torch.float32)
        self.g_r_max = torch.tensor(0.0, device=device, dtype=torch.float32)

    def _ensure_g_r_shape(self, num_envs: int) -> None:
        if self.g_r.shape == (num_envs,):
            return
        self.g_r = torch.zeros(num_envs, device=self.device, dtype=torch.float32)

    def update_from_transitions(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        rewards = rewards.to(device=self.device, dtype=torch.float32)
        dones = dones.to(device=self.device, dtype=torch.float32)

        if rewards.ndim == 1:
            rewards = rewards.unsqueeze(0)
            dones = dones.unsqueeze(0)
        if rewards.numel() == 0:
            return

        num_envs = int(rewards.shape[-1])
        self._ensure_g_r_shape(num_envs)
        done = torch.clamp(dones, min=0.0, max=1.0)

        for step in range(rewards.shape[0]):
            self.g_r.mul_(self.gamma * (1.0 - done[step])).add_(rewards[step])
            self.g_r_max.copy_(torch.maximum(self.g_r_max, self.g_r.abs().max()))
            self.rms.update(self.g_r)

    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        denominator = torch.maximum(
            torch.sqrt(self.rms.var + self.eps),
            self.g_r_max / max(self.g_max, self.eps),
        )
        return rewards / denominator

    def state_dict(self) -> dict[str, Any]:
        return {
            "rms": self.rms.state_dict(),
            "g_r": self.g_r,
            "g_r_max": self.g_r_max,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.rms.load_state_dict(state_dict["rms"])
        if self.g_r.shape != state_dict["g_r"].shape:
            self.g_r = torch.empty_like(state_dict["g_r"], device=self.device)
        self.g_r.copy_(state_dict["g_r"])
        self.g_r_max.copy_(state_dict["g_r_max"])


def _disable_parameter_normalization(module: nn.Module) -> None:
    """Restore FlashSAC's pre-normalization parameter layout."""
    with torch.no_grad():
        for child in module.modules():
            if isinstance(child, UnitLinear):
                nn.init.orthogonal_(child.w.weight)
            elif isinstance(child, UnitBatchNorm):
                child.weight.fill_(1.0)
                child.bias.zero_()
            elif isinstance(child, UnitRMSNorm):
                child.weight.fill_(1.0)


def _noop_normalize_parameters() -> None:
    """Instance-level no-op used when parameter normalization is disabled."""


class FlashSACLearner(WholeCycleLearnerMixin):
    supports_deferred_update_metrics = True

    def inference_startup_memory_categories(self, batch_size: int) -> dict[str, int]:
        """Expose exact inference-owned persistent scratch before collection."""
        return cast(
            dict[str, int],
            cast(Any, self.actor).inference_startup_memory_categories(batch_size),
        )

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        critic_obs_dim: int,
        device: str = "cpu",
        gamma: float = 0.99,
        tau: float = 0.01,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        actor_hidden_dim: int = 128,
        critic_hidden_dim: int = 256,
        actor_num_blocks: int = 2,
        critic_num_blocks: int = 2,
        num_atoms: int = 101,
        critic_min_v: float = -5.0,
        critic_max_v: float = 5.0,
        temp_initial_value: float = 0.01,
        temp_target_sigma: float = 0.15,
        temp_target_entropy: float | None = None,
        actor_bc_alpha: float = 0.0,
        actor_noise_zeta_mu: float = 2.0,
        actor_noise_zeta_max: int = 16,
        learning_rate_init: float = 3e-4,
        learning_rate_peak: float = 3e-4,
        learning_rate_end: float = 1.5e-4,
        learning_rate_warmup_steps: int = 0,
        learning_rate_decay_steps: int = 500000,
        normalize_reward: bool = True,
        normalized_g_max: float = 5.0,
        n_step: int = 1,
        obs_normalization: bool = False,
        use_amp: bool = False,
        amp_dtype: str = "auto",
        use_compile: bool | None = None,
        compile_full_objectives: bool | None = None,
        use_whole_cycle_cuda_graph: bool | None = None,
        dp_whole_cycle_cuda_graph: bool = False,
        actor_normalize_parameters: bool = True,
        critic_normalize_parameters: bool = True,
        fuse_learner_steps: bool = False,
        actor_config: Mapping[str, Any] | None = None,
    ):
        self.actor_normalize_parameters = bool(actor_normalize_parameters)
        self.critic_normalize_parameters = bool(critic_normalize_parameters)
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.n_step = n_step
        self.actor_bc_alpha = actor_bc_alpha
        self.obs_dim = obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim
        self.update_count = 0
        self._device_type = self.device.type
        self._performance_tier = resolve_learner_performance_tier(self.device)
        self._nvidia_cuda = self._performance_tier.supports_whole_cycle_graph
        amp_selection = resolve_amp_selection(
            device_type=self._device_type,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            learner_name="FlashSAC",
        )
        self.use_amp = amp_selection.use_amp
        self.amp_policy = amp_selection.manifest()
        if self._device_type == "mps" and self.use_amp and not mps_bf16_autocast_supported():
            raise RuntimeError(
                "FlashSAC MPS BF16 AMP was requested, but this Torch/MPS runtime "
                "cannot execute BF16 autocast"
            )
        self.amp_dtype = amp_dtype
        self._amp_dtype = self._resolve_amp_dtype(amp_dtype, self.device.type)
        compile_requested = self._nvidia_cuda if use_compile is None else bool(use_compile)
        compile_fn = (
            get_torch_compile_for_device(self.device, warn=not self._nvidia_cuda)
            if compile_requested
            else None
        )
        if compile_requested and self._nvidia_cuda and compile_fn is None:
            raise RuntimeError("FlashSAC requires CUDA Inductor/Triton on NVIDIA CUDA")
        # ``None`` is the auto policy (compile requested on the validated
        # NVIDIA CUDA tier, off elsewhere); an explicit ``False`` opts out of
        # compile for debugging on any tier.
        self.use_compile = bool(compile_requested and compile_fn is not None)
        validate_amp_compile_paths(
            device_type=self._device_type,
            use_compile=self.use_compile,
            use_amp=self.use_amp,
            learner_name="FlashSAC",
        )
        full_objectives_requested = (
            self._nvidia_cuda if compile_full_objectives is None else bool(compile_full_objectives)
        )
        self.compile_full_objectives = bool(full_objectives_requested and self.use_compile)
        # Host-side ``Tensor.item``/truth checks synchronize the device.  The
        # compiled CUDA path uses the fused optimizer's device gate; MPS has no
        # device-side skip (its fused Adam kernel ignores ``found_inf``), so
        # host checks there run only on the metrics-reading update of each
        # iteration — see `resolve_finite_check_flags`.  CPU/eager CUDA paths
        # retain the explicit per-update safety behavior.
        self._host_finite_checks, self._metrics_finite_checks = resolve_finite_check_flags(
            self._device_type,
            device_gated=self._device_type == "cuda" and self.use_compile,
        )
        self._gradient_sync: Callable[[Iterable[torch.Tensor]], None] | None = None
        self._dp_whole_cycle_cuda_graph = bool(dp_whole_cycle_cuda_graph)
        self._gradient_graph_hooks: tuple[Callable[[], None], ...] | None = None
        self._gradient_loss_flag = torch.empty(
            (), device=device, dtype=torch.float32, requires_grad=True
        )
        self._gradient_loss_flag.grad = torch.zeros_like(self._gradient_loss_flag)
        self._actor_spec = (
            FlashSACActorSpec.from_config(actor_config) if actor_config is not None else None
        )
        graph_requested = (
            self._nvidia_cuda
            if use_whole_cycle_cuda_graph is None
            else bool(use_whole_cycle_cuda_graph)
        )
        if self._actor_spec is not None:
            if not self.actor_normalize_parameters:
                raise ValueError(
                    "actor_normalize_parameters only applies to the built-in "
                    "FlashSAC actor; custom actors (actor_config) own their "
                    "parameter normalization"
                )
            if graph_requested:
                raise ValueError(
                    "FlashSAC custom actors (actor_config) do not support the "
                    "whole-cycle CUDA graph; set "
                    "algo.algo_params.use_whole_cycle_cuda_graph=false"
                )
        self._aux_loss_names: tuple[str, ...] | None = None
        if self._actor_spec is not None:
            self.actor = build_custom_actor(
                self._actor_spec,
                obs_dim=obs_dim,
                action_dim=action_dim,
                device=self.device,
            )
            self._actor_semantics = build_custom_actor_semantics(
                self._actor_spec,
                obs_dim=obs_dim,
                action_dim=action_dim,
                action_transform_id=cast(str, cast(Any, self.actor).action_transform_id),
            )
        else:
            self.actor = FlashSACActor(
                num_blocks=actor_num_blocks,
                input_dim=obs_dim,
                hidden_dim=actor_hidden_dim,
                action_dim=action_dim,
                noise_zeta_mu=actor_noise_zeta_mu,
                noise_zeta_max=actor_noise_zeta_max,
                device=self.device,
            )
            self._actor_semantics = build_builtin_actor_semantics(
                obs_dim=obs_dim,
                action_dim=action_dim,
                num_blocks=actor_num_blocks,
                hidden_dim=actor_hidden_dim,
                noise_zeta_mu=actor_noise_zeta_mu,
                noise_zeta_max=actor_noise_zeta_max,
            )
        self.critic = FlashSACDoubleCritic(
            num_blocks=critic_num_blocks,
            input_dim=self.critic_obs_dim + action_dim,
            hidden_dim=critic_hidden_dim,
            num_bins=num_atoms,
            min_v=critic_min_v,
            max_v=critic_max_v,
            device=self.device,
        )
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_critic.eval()
        if not self.actor_normalize_parameters:
            _disable_parameter_normalization(self.actor)
            cast(Any, self.actor).normalize_parameters = _noop_normalize_parameters
        if not self.critic_normalize_parameters:
            _disable_parameter_normalization(self.critic)
            self.target_critic.load_state_dict(self.critic.state_dict())
            cast(Any, self.critic).normalize_parameters = _noop_normalize_parameters
        self.temperature = FlashSACTemperature(temp_initial_value).to(self.device)
        self._optimizer_grad_scale = torch.ones((), device=self.device)
        self._optimizer_found_inf = torch.zeros((), device=self.device)

        self.target_entropy = resolve_target_entropy(
            action_dim=action_dim,
            target_sigma=temp_target_sigma,
            target_entropy=temp_target_entropy,
        )

        self.obs_normalizer: EmpiricalNormalization | nn.Identity
        if obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=obs_dim, device=self.device)
        else:
            self.obs_normalizer = nn.Identity()

        self.reward_normalizer = (
            RewardNormalizer(gamma=self.gamma, g_max=normalized_g_max, device=self.device)
            if normalize_reward
            else None
        )

        # GradScaler is only needed for fp16 (cuda); bf16 doesn't need it.
        self.scaler: Any | None = (
            getattr(torch.amp, "GradScaler")("cuda")
            if self._should_use_grad_scaler(self.use_amp, self.device.type, self._amp_dtype)
            else None
        )
        lr_peak = learning_rate_peak if learning_rate_peak > 0 else actor_lr
        # Whole-cycle capture wraps compiled objectives, so disabling compile
        # also disables this dependent layer.  The graph switch otherwise does
        # not change which objective boundary Inductor compiles.
        self._compile_full_update_cycle = bool(
            graph_requested and self.use_compile and self._nvidia_cuda
        )
        # Fused learner steps (#2689) fuse the non-GEMM steps of an update into
        # a few kernels.  They only exist on the NVIDIA CUDA whole-cycle path.
        self._fuse_learner_steps = bool(fuse_learner_steps and self._compile_full_update_cycle)
        if self._fuse_learner_steps:
            self.actor_optimizer: optim.Optimizer = FlatAdam(self.actor.parameters(), lr=lr_peak)
            self.critic_optimizer = FlatAdam(self.critic.parameters(), lr=lr_peak)
            self.temperature_optimizer = FlatAdam(self.temperature.parameters(), lr=lr_peak)
        else:
            # Fused Adam collapses the per-parameter host loop (and its per-param
            # blocking `.item()` syncs on MPS) into one kernel; `capturable`
            # stays CUDA-only.
            _fused = fused_adam_supported(self.device.type)
            optimizer_kwargs: dict[str, Any] = {"fused": _fused}
            if _fused and self._performance_tier.supports_capturable_optimizer:
                optimizer_kwargs["capturable"] = True
            self.actor_optimizer = optim.Adam(
                self.actor.parameters(), lr=lr_peak, **optimizer_kwargs
            )
            self.critic_optimizer = optim.Adam(
                self.critic.parameters(), lr=lr_peak, **optimizer_kwargs
            )
            self.temperature_optimizer = optim.Adam(
                self.temperature.parameters(), lr=lr_peak, **optimizer_kwargs
            )
        self._pending_actor_metric_values: torch.Tensor | None = None

        scheduler_fn = build_lr_lambda(
            init_lr=learning_rate_init,
            peak_lr=lr_peak,
            end_lr=learning_rate_end,
            warmup_steps=learning_rate_warmup_steps,
            decay_steps=learning_rate_decay_steps,
        )
        self.actor_scheduler = optim.lr_scheduler.LambdaLR(self.actor_optimizer, scheduler_fn)
        self.critic_scheduler = optim.lr_scheduler.LambdaLR(self.critic_optimizer, scheduler_fn)
        self.temperature_scheduler = optim.lr_scheduler.LambdaLR(
            self.temperature_optimizer, scheduler_fn
        )

        self._lr_schedule_fn = scheduler_fn
        self._lr_peak = float(lr_peak)
        self._lr_init_ratio = float(learning_rate_init / lr_peak) if lr_peak > 0 else 1.0
        self._lr_end_ratio = float(learning_rate_end / lr_peak) if lr_peak > 0 else 1.0
        self._lr_warmup_steps = max(int(learning_rate_warmup_steps), 0)
        self._lr_decay_steps = max(int(learning_rate_decay_steps), self._lr_warmup_steps + 1)
        self._device_lr_epochs: dict[int, torch.Tensor] = {
            id(opt): torch.zeros(1, device=self.device, dtype=torch.int64)
            for opt in (self.critic_optimizer, self.actor_optimizer, self.temperature_optimizer)
        }
        self._device_lr_tensors: dict[int, torch.Tensor] = {
            id(opt): torch.empty((), device=self.device, dtype=torch.float32)
            for opt in (self.critic_optimizer, self.actor_optimizer, self.temperature_optimizer)
        }
        self._bound_critic_optimizer: optim.Optimizer = self.critic_optimizer
        self._bound_actor_optimizer: optim.Optimizer = self.actor_optimizer
        self._bound_temperature_optimizer: optim.Optimizer = self.temperature_optimizer
        self._zero_lr_tensor = torch.zeros((), device=self.device, dtype=torch.float32)
        self._lr_scale_tensor = torch.ones((), device=self.device, dtype=torch.float32)
        self._temp_loss_buf = torch.empty((), device=self.device, dtype=torch.float32)
        self._post_temp_buf = torch.empty((), device=self.device, dtype=torch.float32)
        self._warmup_zero_lr = False
        self._critic_fused_step: Any | None = None
        self._actor_fused_step: Any | None = None
        self._pending_cycle_critic_metric_values: torch.Tensor | None = None
        self._pending_cycle_metric_values: torch.Tensor | None = None
        self._critic_update_finite = torch.ones((), device=self.device)
        self._target_tau = torch.full((), tau, device=self.device)
        self._update_cycle_graph: torch.cuda.CUDAGraph | None = None
        self._update_cycle_graph_cache_key: tuple[object, ...] | None = None
        self._update_cycle_static_batch: dict[str, torch.Tensor] | None = None
        self._update_cycle_graph_metric_values: torch.Tensor | None = None
        self._direct_cycle_graph: torch.cuda.CUDAGraph | None = None
        self._direct_cycle_batch: dict[str, torch.Tensor] | None = None
        self._direct_cycle_metric_values: torch.Tensor | None = None
        self._update_cycle_lr_specs: list[
            tuple[optim.Optimizer, optim.lr_scheduler.LambdaLR, torch.Tensor, int]
        ] = []
        self._update_cycle_lr_cursors: dict[int, int] = {}
        self._update_cycle_scheduler_counts: list[tuple[optim.lr_scheduler.LambdaLR, int]] = []
        self._capture_update_cycle = False
        self._update_cycle_capture_failed = False
        self._target_polyak: Callable[[torch.Tensor], None] | None = None
        if self._fuse_learner_steps:
            self._install_fused_learner_steps()
        if self._compile_full_update_cycle and self.scaler is not None:
            raise ValueError(
                "FlashSAC CUDA compile mode requires bf16 (or fp32); "
                "fp16 GradScaler is incompatible with the whole-cycle graph"
            )
        if self._compile_full_update_cycle:
            if obs_normalization:
                raise ValueError(
                    "FlashSAC whole-cycle CUDA graphs do not yet support obs normalization"
                )
        if self.use_compile:
            if self._compile_full_update_cycle:
                self._materialize_capturable_optimizer_state()
            self._compile_training_methods()

    @property
    def use_update_cycle(self) -> bool:
        """Whether this learner owns the whole-cycle update orchestration."""
        return bool(
            self._compile_full_update_cycle
            and (
                self._gradient_sync is None
                or (self._dp_whole_cycle_cuda_graph and self._gradient_graph_hooks is not None)
            )
        )

    def _whole_cycle_optimizers(self) -> tuple[optim.Optimizer, ...]:
        return (self.critic_optimizer, self.actor_optimizer, self.temperature_optimizer)

    def _whole_cycle_modules(self) -> tuple[nn.Module, ...]:
        return (self.actor, self.critic, self.target_critic, self.temperature)

    def _whole_cycle_schedulers(self) -> tuple[Any, ...]:
        return (self.critic_scheduler, self.actor_scheduler, self.temperature_scheduler)

    def _whole_cycle_finite_gate(self) -> torch.Tensor:
        return self._critic_update_finite

    def _whole_cycle_target_modules(self) -> tuple[nn.Module, nn.Module]:
        return self.target_critic, self.critic

    @staticmethod
    def _clear_module_row_renormalizer(module: nn.Module) -> None:
        """Drop an instance-level ``RowRenormalizer`` while keeping ``_noop_normalize_parameters``."""
        override = module.__dict__.get("normalize_parameters")
        if override is not None and override is not _noop_normalize_parameters:
            module.__dict__.pop("normalize_parameters", None)

    def _rebind_module_row_renormalizer(self, module: nn.Module, *, normalize: bool) -> None:
        """Bind or clear the Triton row renormalizer against ``module``'s current parameters."""
        if not normalize:
            return
        self._clear_module_row_renormalizer(module)
        if not (self._device_type == "cuda" and self._fuse_learner_steps):
            return
        from unilab.rl.algos.flash_sac.kernels import RowRenormalizer  # noqa: PLC0415

        try:
            renormalizer = RowRenormalizer.build(module)
        except TypeError:
            renormalizer = None
        if renormalizer is not None:
            cast(Any, module).normalize_parameters = renormalizer

    def _rebind_critic_fused_steps(self) -> None:
        """Bind or clear critic ``RowRenormalizer``, Polyak table, and ``FusedAdamRenormPolyak``."""
        self._rebind_module_row_renormalizer(
            self.critic, normalize=self.critic_normalize_parameters
        )
        if not (self._device_type == "cuda" and self._fuse_learner_steps):
            self._target_polyak = None
            self._critic_fused_step = None
            return
        from unilab.rl.algos.common.kernels import build_polyak_update  # noqa: PLC0415
        from unilab.rl.algos.flash_sac.kernels import FusedAdamRenormPolyak  # noqa: PLC0415

        target, source = self._whole_cycle_target_modules()
        self._target_polyak = build_polyak_update(target, source)
        self._critic_fused_step = (
            FusedAdamRenormPolyak.build(
                module=self.critic,
                optimizer=self.critic_optimizer,
                normalize=self.critic_normalize_parameters,
                target_module=self.target_critic,
            )
            if isinstance(self.critic_optimizer, FlatAdam)
            else None
        )

    def _rebind_actor_fused_steps(self) -> None:
        """Bind or clear actor ``RowRenormalizer`` and ``FusedAdamRenormPolyak``."""
        self._rebind_module_row_renormalizer(self.actor, normalize=self.actor_normalize_parameters)
        if not (self._device_type == "cuda" and self._fuse_learner_steps):
            self._actor_fused_step = None
            return
        from unilab.rl.algos.flash_sac.kernels import FusedAdamRenormPolyak  # noqa: PLC0415

        self._actor_fused_step = (
            FusedAdamRenormPolyak.build(
                module=self.actor,
                optimizer=self.actor_optimizer,
                normalize=self.actor_normalize_parameters,
                target_module=None,
            )
            if isinstance(self.actor_optimizer, FlatAdam)
            else None
        )

    def _install_fused_learner_steps(self) -> None:
        """Bind the one-kernel parameter normalization, Polyak, and fused Adam tables (#2689).

        All bake parameter addresses into device tables, so they are built after the flat
        optimizers re-lay the parameters out.  A module whose layers the normalization kernel
        does not cover keeps the eager walk; so does a non-CUDA device.
        """
        self._rebind_actor_fused_steps()
        self._rebind_critic_fused_steps()

    def _ensure_step_optimizer_caches(self) -> None:
        """Rebind whole-cycle LR buffers and fused steps after optimizer replacement.

        ``_device_lr_*`` maps key by ``id(optimizer)``, ``RowRenormalizer`` and
        ``TableLerp`` bake parameter addresses, and ``FusedAdamRenormPolyak``
        bakes ``FlatAdam`` segment pointers at build time; all are bound to the
        initial optimizers in ``__init__``.  Skips CUDA graph capture so refresh
        never allocates inside an active capture.
        """
        if self._capture_update_cycle:
            return
        critic_opt = self.critic_optimizer
        actor_opt = self.actor_optimizer
        temp_opt = self.temperature_optimizer
        optimizers = (critic_opt, actor_opt, temp_opt)

        critic_replaced = self._bound_critic_optimizer is not critic_opt
        actor_replaced = self._bound_actor_optimizer is not actor_opt
        temp_replaced = self._bound_temperature_optimizer is not temp_opt
        stale_critic = (
            self._critic_fused_step is not None
            and getattr(self._critic_fused_step, "_optimizer", None) is not critic_opt
        )
        stale_actor = (
            self._actor_fused_step is not None
            and getattr(self._actor_fused_step, "_optimizer", None) is not actor_opt
        )
        missing_lr = any(
            id(opt) not in self._device_lr_tensors or id(opt) not in self._device_lr_epochs
            for opt in optimizers
        )
        if not (
            critic_replaced
            or actor_replaced
            or temp_replaced
            or stale_critic
            or stale_actor
            or missing_lr
        ):
            return

        current_ids = {id(opt) for opt in optimizers}
        for stale_id in list(self._device_lr_epochs):
            if stale_id not in current_ids:
                self._device_lr_epochs.pop(stale_id, None)
        for stale_id in list(self._device_lr_tensors):
            if stale_id not in current_ids:
                self._device_lr_tensors.pop(stale_id, None)
        for opt in optimizers:
            opt_id = id(opt)
            if opt_id not in self._device_lr_epochs:
                self._device_lr_epochs[opt_id] = torch.zeros(
                    1, device=self.device, dtype=torch.int64
                )
            if opt_id not in self._device_lr_tensors:
                self._device_lr_tensors[opt_id] = torch.empty(
                    (), device=self.device, dtype=torch.float32
                )

        if critic_replaced or stale_critic:
            self._rebind_critic_fused_steps()
        if actor_replaced or stale_actor:
            self._rebind_actor_fused_steps()
        if (critic_replaced or actor_replaced or temp_replaced) and (
            self._update_cycle_graph is not None or self._direct_cycle_graph is not None
        ):
            self._reset_update_cycle_graph()

        self._bound_critic_optimizer = critic_opt
        self._bound_actor_optimizer = actor_opt
        self._bound_temperature_optimizer = temp_opt

    def _materialize_missing_optimizer_state(self) -> None:
        """Materialize Adam state for replaced capturable optimizers before graph capture."""
        if not (self._compile_full_update_cycle and self._device_type == "cuda"):
            return
        empty = tuple(opt for opt in self._whole_cycle_optimizers() if not opt.state)
        if not empty:
            return
        saved_groups = self._snapshot_optimizer_groups(empty)
        try:
            for optimizer in empty:
                for group in optimizer.param_groups:
                    for name in self._materialize_optimizer_hyperparameters():
                        group[name] = 0.0
                    for parameter in group["params"]:
                        parameter.grad = torch.zeros_like(parameter)
                optimizer.step()
        finally:
            self._restore_optimizer_groups(empty, saved_groups)
            for optimizer in empty:
                for group in optimizer.param_groups:
                    for parameter in group["params"]:
                        if parameter.grad is not None:
                            parameter.grad.zero_()
                for state in optimizer.state.values():
                    for value in state.values():
                        if isinstance(value, torch.Tensor):
                            value.zero_()

    def _zero_optimizer_gradients(self, optimizer: optim.Optimizer) -> None:
        """Drop gradients on the fused path so autograd hands its fresh tensors to ``.grad``.

        AccumulateGrad adopts the backward's output tensor when ``.grad`` is unset, and the
        flat optimizer copies it into its buffer.  In-place zeroing would instead make the
        engine add every parameter's gradient onto a zero buffer (12 instead of 8 bytes per
        critic element, plus a kernel per parameter).
        """
        if not (self._fuse_learner_steps and isinstance(optimizer, FlatAdam)):
            super()._zero_optimizer_gradients(optimizer)
            return
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = None

    def soft_update_target(self) -> None:
        """Polyak-average the target critic, gated by critic-update finiteness."""
        self._ensure_step_optimizer_caches()
        if self._target_polyak is None:
            super().soft_update_target()
            return
        with self._whole_cycle_target_update_range():
            weight = self._target_tau * self._whole_cycle_finite_gate().to(self._target_tau.dtype)
            self._target_polyak(weight)

    def set_gradient_sync(self, sync: Callable[[Iterable[torch.Tensor]], None] | None) -> None:
        """Attach DP reduction; graph collectives require explicit opt-in hooks."""
        if sync != self._gradient_sync:
            self._reset_update_cycle_graph()
            self._gradient_graph_hooks = None
        if (
            sync is not None
            and self._compile_full_update_cycle
            and not self._dp_whole_cycle_cuda_graph
        ):
            self._compile_full_update_cycle = False
            self._reset_update_cycle_graph()
        self._gradient_sync = sync

    def _compile_training_methods(self) -> None:
        compile_fn = get_torch_compile_for_device(self.device, warn=True)
        if compile_fn is None:
            return

        if self._compile_full_update_cycle:
            # The raw whole-cycle graph must not nest Inductor CUDA Graph Trees.
            # Architecture-portable max-autotune lets Triton select kernels on
            # the installed GPU instead of restoring Ada/Blackwell learner paths.
            compile_kwargs = {
                "dynamic": False,
                "mode": "max-autotune-no-cudagraphs",
            }
        else:
            compile_kwargs = {
                "dynamic": False,
                "options": {
                    "triton.cudagraphs": True,
                },
            }
        if self.compile_full_objectives:
            self._full_critic_objective = compile_fn(  # type: ignore[method-assign]
                self._full_critic_objective, **compile_kwargs
            )
            self._full_actor_objective = compile_fn(  # type: ignore[method-assign]
                self._full_actor_objective, **compile_kwargs
            )
            return
        self.actor.get_mean_and_std = compile_fn(  # type: ignore[method-assign]
            self.actor.get_mean_and_std, **compile_kwargs
        )
        self.__dict__["_critic_objective"] = compile_fn(
            self._critic_objective,
            **compile_kwargs,
        )
        self.__dict__["_actor_objective"] = compile_fn(
            self._actor_objective,
            **compile_kwargs,
        )

    def _arm_optimizer_finite_gate(
        self,
        optimizer: optim.Optimizer,
        loss: torch.Tensor,
    ) -> None:
        """Arm a persistent graph-safe gate for fused CUDA Adam."""
        if self._host_finite_checks or self._device_type != "cuda":
            return
        found_inf = self._optimizer_found_inf
        found_inf.copy_(torch.logical_not(torch.isfinite(loss.detach()).all()))
        if self._gradient_sync is not None:
            if self.scaler is None:
                assert self._gradient_loss_flag.grad is not None
                found_inf.copy_(self._gradient_loss_flag.grad > 0)
            gradients = [
                parameter.grad
                for group in optimizer.param_groups
                for parameter in group["params"]
                if parameter.grad is not None
            ]
            if gradients:
                torch._amp_foreach_non_finite_check_and_unscale_(
                    gradients,
                    found_inf,
                    self._optimizer_grad_scale,
                )
        if optimizer is self.critic_optimizer:
            self._critic_update_finite.copy_(torch.logical_not(found_inf.detach()))
        setattr(optimizer, "grad_scale", self._optimizer_grad_scale)
        setattr(optimizer, "found_inf", found_inf)

    def _stage_update_cycle_lr(self, optimizer: optim.Optimizer) -> None:
        """Compute and bind the per-step device LR tensor inside the captured cycle."""
        if not self._capture_update_cycle:
            return
        if self._device_type == "cuda":
            if self._warmup_zero_lr:
                optimizer.param_groups[0]["lr"] = self._zero_lr_tensor
                return
            from unilab.rl.algos.common.kernels import launch_cosine_lr_step  # noqa: PLC0415

            opt_id = id(optimizer)
            lr_tensor = self._device_lr_tensors[opt_id]
            launch_cosine_lr_step(
                epoch=self._device_lr_epochs[opt_id],
                lr_out=lr_tensor,
                peak_lr=self._lr_peak,
                init_ratio=self._lr_init_ratio,
                end_ratio=self._lr_end_ratio,
                warmup_steps=self._lr_warmup_steps,
                decay_steps=self._lr_decay_steps,
            )
            optimizer.param_groups[0]["lr"] = lr_tensor
            return
        cursor = self._update_cycle_lr_cursors.get(id(optimizer), 0)
        specs = [spec for spec in self._update_cycle_lr_specs if spec[0] is optimizer]
        if cursor >= len(specs):
            raise RuntimeError("FlashSAC update-cycle LR staging exhausted")
        optimizer.param_groups[0]["lr"] = specs[cursor][2]
        self._update_cycle_lr_cursors[id(optimizer)] = cursor + 1

    def _maybe_normalize_obs(self, obs: torch.Tensor, *, update: bool) -> torch.Tensor:
        if isinstance(self.obs_normalizer, nn.Identity):
            return obs
        normalizer = cast(EmpiricalNormalization, self.obs_normalizer)
        if update:
            self._update_obs_normalizer(obs)
            return cast(torch.Tensor, normalizer(obs, update=False))
        return cast(torch.Tensor, normalizer(obs, update=False))

    def update_reward_stats(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        if self.reward_normalizer is None:
            return
        self.reward_normalizer.update_from_transitions(rewards, dones)

    def _critic_objective(
        self,
        next_q_values: torch.Tensor,
        next_q_log_probs_full: torch.Tensor,
        support: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        actor_entropy: torch.Tensor,
        pred_log_probs: torch.Tensor,
        gamma: float,
    ) -> torch.Tensor:
        next_q_log_probs = select_min_q_log_probs(next_q_values, next_q_log_probs_full)
        target_probs = compute_categorical_td_target(
            support=support,
            target_log_probs=next_q_log_probs,
            reward=rewards,
            dones=dones,
            truncated=truncated,
            actor_entropy=actor_entropy,
            gamma=gamma,
        )
        return cast(torch.Tensor, -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean())

    def _actor_objective(
        self,
        log_probs: torch.Tensor,
        q_values: torch.Tensor,
        actions: torch.Tensor,
        expert_actions: torch.Tensor,
        temp_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        min_q = torch.min(q_values[0], q_values[1])
        actor_loss = (temp_value.detach() * log_probs - min_q).mean()
        if self.actor_bc_alpha > 0:
            bc_loss = torch.mean((actions - expert_actions) ** 2)
            actor_loss = actor_loss + self.actor_bc_alpha * min_q.abs().mean().detach() * bc_loss
        entropy = -log_probs.detach().mean()
        return actor_loss, entropy

    def _full_critic_objective(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full critic forward/target/projection/loss objective."""
        gamma = self.gamma**self.n_step
        batch_size = int(critic_obs.shape[0])
        if self.reward_normalizer is not None:
            rewards = self.reward_normalizer.normalize(rewards)
        obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)

        with torch.no_grad():
            with self._autocast():
                next_actions, actor_info = self.actor(next_obs, training=False)
                actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                act_all = torch.cat([actions, next_actions], dim=0)
                next_q_values, next_q_log_probs_full = self.target_critic.forward_slice(
                    obs_all,
                    act_all,
                    training=True,
                    start_row=batch_size,
                    end_row=2 * batch_size,
                    return_values=True,
                )
                assert next_q_values is not None
                support = cast(torch.Tensor, self.target_critic.predictor.support)

        with self._autocast():
            _, pred_log_probs = self.critic.forward_slice(
                obs_all,
                act_all,
                training=True,
                start_row=0,
                end_row=batch_size,
                return_values=False,
            )
            critic_loss = self._critic_objective(
                next_q_values,
                next_q_log_probs_full,
                support,
                rewards,
                dones,
                truncated,
                actor_entropy,
                pred_log_probs,
                gamma,
            )
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std

    def _full_actor_objective(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        expert_actions: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Full actor/critic forward and actor objective.

        The third return value carries the actor-owned auxiliary losses
        (empty for the built-in actor); they are already included in
        ``actor_loss`` and are returned separately only for diagnostics.
        """
        batch_size = int(obs.shape[0])
        obs_all = torch.cat([obs, next_obs], dim=0)
        with self._autocast():
            if self._actor_spec is None and isinstance(self.actor, FlashSACActor):
                actions, actor_info_all = self.actor.forward_prefix(
                    obs_all, training=True, output_rows=batch_size
                )
                log_probs = actor_info_all["log_prob"]
            else:
                actions_all, actor_info_all = self.actor(obs_all, training=True)
                actions = actions_all.chunk(2, dim=0)[0]
                log_probs = actor_info_all["log_prob"].chunk(2, dim=0)[0]
            q_values = self.critic.forward_values_only(critic_obs, actions, training=False)
            actor_loss, entropy = self._actor_objective(
                log_probs, q_values, actions, expert_actions, self.temperature()
            )
            aux_losses = validate_aux_losses(
                actor_info_all.get("aux_losses"), context="FlashSAC actor"
            )
            for aux_loss in aux_losses.values():
                actor_loss = actor_loss + aux_loss
        return actor_loss, entropy, dict(aux_losses)

    def update_critic(
        self,
        batch: dict[str, torch.Tensor],
        *,
        read_metrics: bool = True,
        fuse_target_polyak: bool = False,
    ) -> dict[str, float]:
        obs = batch["obs"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        dones = batch["dones"].to(self.device)
        truncated = batch["truncated"].to(self.device)
        critic_obs = batch["critic"].to(self.device)
        critic_next_obs = batch["next_critic"].to(self.device)
        self._ensure_step_optimizer_caches()

        obs = self._maybe_normalize_obs(obs, update=True)
        next_obs = self._maybe_normalize_obs(next_obs, update=False)

        critic_loss, reward_scale_std = self._full_critic_objective(
            actions, rewards, next_obs, dones, truncated, critic_obs, critic_next_obs
        )

        self._zero_optimizer_gradients(self.critic_optimizer)
        critic_fused_step = (
            self._critic_fused_step if self.scaler is None and not read_metrics else None
        )
        if critic_fused_step is not None:
            critic_loss.backward()
            has_dp = self._gradient_sync is not None
            if has_dp:
                self._sync_loss_gradients(self.critic.parameters(), critic_loss)
                self._arm_optimizer_finite_gate(self.critic_optimizer, critic_loss)
            opt_id = id(self.critic_optimizer)
            lr_tensor = self._device_lr_tensors[opt_id]
            if not self._capture_update_cycle:
                lr_val = self.critic_optimizer.param_groups[0]["lr"]
                lr_tensor.fill_(float(lr_val.item() if torch.is_tensor(lr_val) else lr_val))
            critic_fused_step.step(
                loss=critic_loss,
                dp_found_inf=self._optimizer_found_inf,
                check_dp_found_inf=has_dp,
                grad_scale=self._optimizer_grad_scale,
                epoch=self._device_lr_epochs[opt_id],
                lr_in=lr_tensor,
                lr_scale=self._lr_scale_tensor,
                advance_cosine_lr=self._capture_update_cycle,
                finite_out=self._critic_update_finite,
                write_finite_flag=True,
                tau=self.tau,
                apply_polyak=fuse_target_polyak,
                peak_lr=self._lr_peak,
                init_ratio=self._lr_init_ratio,
                end_ratio=self._lr_end_ratio,
                warmup_steps=self._lr_warmup_steps,
                decay_steps=self._lr_decay_steps,
            )
            if not self._capture_update_cycle:
                self.critic_scheduler.step()
        else:
            if self._finite_check_ok(critic_loss, read_metrics):
                if self.scaler is not None:
                    self.scaler.scale(critic_loss).backward()
                    self._sync_loss_gradients(self.critic.parameters(), critic_loss)
                    self.scaler.unscale_(self.critic_optimizer)
                    self.scaler.step(self.critic_optimizer)
                    self.scaler.update()
                else:
                    critic_loss.backward()
                    self._sync_loss_gradients(self.critic.parameters(), critic_loss)
                    self._arm_optimizer_finite_gate(self.critic_optimizer, critic_loss)
                    self._stage_update_cycle_lr(self.critic_optimizer)
                    self.critic_optimizer.step()
            if not self._capture_update_cycle:
                self.critic_scheduler.step()
            self.critic.normalize_parameters()

        if not read_metrics:
            critic_tensors: tuple[torch.Tensor, ...] = (critic_loss,)
            if self.reward_normalizer is not None:
                critic_tensors = (*critic_tensors, reward_scale_std)
            self._pending_cycle_critic_metric_values = torch.stack(
                [tensor.detach().reshape(()) for tensor in critic_tensors]
            )
            return {}
        metric_names: tuple[str, ...] = ("Loss/critic",)
        metric_tensors: tuple[torch.Tensor, ...] = (critic_loss,)
        if self.reward_normalizer is not None:
            metric_names = (*metric_names, "Train/reward_scale_std")
            metric_tensors = (*metric_tensors, reward_scale_std)
        return self._read_metric_tensors(
            metric_names,
            metric_tensors,
        )

    def update_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        read_metrics: bool = True,
    ) -> dict[str, float]:
        if self._fuse_learner_steps:
            # No critic weight gradients while the actor updates (#2689).  The loss comes
            # from a compiled joint graph whose backward computes every input gradient
            # before the engine drops the critic's; freezing the critic parameters removes
            # those GEMMs from the compiled backward.  The actor gradients are unchanged.
            critic_parameters = list(self.critic.parameters())
            requires_grad = [parameter.requires_grad for parameter in critic_parameters]
            for parameter in critic_parameters:
                parameter.requires_grad_(False)
            try:
                return self._update_actor(batch, read_metrics=read_metrics)
            finally:
                for parameter, flag in zip(critic_parameters, requires_grad, strict=True):
                    parameter.requires_grad_(flag)
        return self._update_actor(batch, read_metrics=read_metrics)

    def _update_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        read_metrics: bool = True,
    ) -> dict[str, float]:
        obs = batch["obs"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        expert_actions = batch["actions"].to(self.device)
        critic_obs = batch["critic"].to(self.device)
        self._ensure_step_optimizer_caches()

        obs = self._maybe_normalize_obs(obs, update=False)
        next_obs = self._maybe_normalize_obs(next_obs, update=False)

        self._pending_actor_metric_values = None
        actor_loss, entropy, aux_losses = self._full_actor_objective(
            obs,
            next_obs,
            expert_actions,
            critic_obs,
        )
        aux_names = tuple(sorted(aux_losses))
        if self._aux_loss_names is None:
            self._aux_loss_names = aux_names
        elif aux_names != self._aux_loss_names:
            raise RuntimeError(
                "FlashSAC actor auxiliary loss names changed between updates: "
                f"expected {self._aux_loss_names}, got {aux_names}. Auxiliary "
                "losses must be structurally stable across training."
            )

        self._zero_optimizer_gradients(self.actor_optimizer)
        actor_fused_step = (
            self._actor_fused_step if self.scaler is None and not read_metrics else None
        )
        if actor_fused_step is not None:
            actor_loss.backward(inputs=list(self.actor.parameters()))
            has_dp = self._gradient_sync is not None
            if has_dp:
                self._sync_loss_gradients(self.actor.parameters(), actor_loss)
                self._arm_optimizer_finite_gate(self.actor_optimizer, actor_loss)
            opt_id = id(self.actor_optimizer)
            lr_tensor = self._device_lr_tensors[opt_id]
            if not self._capture_update_cycle:
                lr_val = self.actor_optimizer.param_groups[0]["lr"]
                lr_tensor.fill_(float(lr_val.item() if torch.is_tensor(lr_val) else lr_val))
            actor_fused_step.step(
                loss=actor_loss,
                dp_found_inf=self._optimizer_found_inf,
                check_dp_found_inf=has_dp,
                grad_scale=self._optimizer_grad_scale,
                epoch=self._device_lr_epochs[opt_id],
                lr_in=lr_tensor,
                lr_scale=self._lr_scale_tensor,
                advance_cosine_lr=self._capture_update_cycle,
                finite_out=self._optimizer_found_inf,
                write_finite_flag=False,
                tau=0.0,
                apply_polyak=False,
                peak_lr=self._lr_peak,
                init_ratio=self._lr_init_ratio,
                end_ratio=self._lr_end_ratio,
                warmup_steps=self._lr_warmup_steps,
                decay_steps=self._lr_decay_steps,
            )
            if not self._capture_update_cycle:
                self.actor_scheduler.step()
        else:
            if self._finite_check_ok(actor_loss, read_metrics):
                if self.scaler is not None:
                    self.scaler.scale(actor_loss).backward()
                    self._sync_loss_gradients(self.actor.parameters(), actor_loss)
                    self.scaler.unscale_(self.actor_optimizer)
                    self.scaler.step(self.actor_optimizer)
                    self.scaler.update()
                else:
                    actor_loss.backward(inputs=list(self.actor.parameters()))
                    self._sync_loss_gradients(self.actor.parameters(), actor_loss)
                    self._arm_optimizer_finite_gate(self.actor_optimizer, actor_loss)
                    self._stage_update_cycle_lr(self.actor_optimizer)
                    self.actor_optimizer.step()
            if not self._capture_update_cycle:
                self.actor_scheduler.step()
            cast(Any, self.actor).normalize_parameters()

        use_fused_temp = (
            self._fuse_learner_steps
            and self._gradient_sync is None
            and self.scaler is None
            and not read_metrics
            and isinstance(self.temperature_optimizer, FlatAdam)
        )
        if use_fused_temp:
            from unilab.rl.algos.flash_sac.kernels import (  # noqa: PLC0415
                launch_fused_temp_adam_step,
            )

            temp_opt_id = id(self.temperature_optimizer)
            temp_lr_tensor = self._device_lr_tensors[temp_opt_id]
            if not self._capture_update_cycle:
                lr_val = self.temperature_optimizer.param_groups[0]["lr"]
                temp_lr_tensor.fill_(float(lr_val.item() if torch.is_tensor(lr_val) else lr_val))
            launch_fused_temp_adam_step(
                flat_adam=self.temperature_optimizer,
                epoch=self._device_lr_epochs[temp_opt_id],
                lr_in=temp_lr_tensor,
                lr_scale=self._lr_scale_tensor,
                entropy=entropy,
                temp_loss_out=self._temp_loss_buf,
                post_temp_out=self._post_temp_buf,
                target_entropy=self.target_entropy,
                peak_lr=self._lr_peak,
                init_ratio=self._lr_init_ratio,
                end_ratio=self._lr_end_ratio,
                warmup_steps=self._lr_warmup_steps,
                decay_steps=self._lr_decay_steps,
                advance_cosine_lr=self._capture_update_cycle,
            )
            if not self._capture_update_cycle:
                self.temperature_scheduler.step()
            temp_loss = self._temp_loss_buf
            post_update_temperature = self._post_temp_buf
        else:
            temp_value = self.temperature()
            temp_loss = temp_value * (entropy - self.target_entropy)
            self._zero_optimizer_gradients(self.temperature_optimizer)
            if self._finite_check_ok(temp_loss, read_metrics):
                temp_loss.backward(inputs=list(self.temperature.parameters()))
                self._sync_loss_gradients(self.temperature.parameters(), temp_loss)
                self._arm_optimizer_finite_gate(self.temperature_optimizer, temp_loss)
                self._stage_update_cycle_lr(self.temperature_optimizer)
                self.temperature_optimizer.step()
            if not self._capture_update_cycle:
                self.temperature_scheduler.step()

            post_update_temperature = self.temperature()
        actor_metric_tensors = (actor_loss, entropy, post_update_temperature, temp_loss)
        if not read_metrics:
            # Keep a private device-side snapshot.  The cycle-end drain below
            # performs the only D2H read, after all compiled replays finish.
            # Auxiliary-loss diagnostics only exist on the metrics-reading
            # path; their values remain part of Loss/actor here.
            self._pending_actor_metric_values = torch.stack(
                [tensor.detach().reshape(()) for tensor in actor_metric_tensors]
            )
            return {}
        aux_metric_names = tuple(f"Loss/aux_{name}" for name in aux_names)
        aux_metric_tensors = tuple(aux_losses[name] for name in aux_names)
        return self._read_metric_tensors(
            (
                "Loss/actor",
                "Loss/entropy",
                "Policy/temperature",
                "Loss/temperature",
                *aux_metric_names,
            ),
            (*actor_metric_tensors, *aux_metric_tensors),
        )

    def read_deferred_actor_metrics(self) -> dict[str, float]:
        values = self._pending_actor_metric_values
        self._pending_actor_metric_values = None
        if values is None:
            return {}
        return {
            name: float(value)
            for name, value in zip(
                (
                    "Loss/actor",
                    "Loss/entropy",
                    "Policy/temperature",
                    "Loss/temperature",
                ),
                values.cpu().tolist(),
                strict=True,
            )
        }

    def read_deferred_cycle_metrics(self) -> dict[str, float]:
        values = self._pending_cycle_metric_values
        critic_metric_count = 2 if self.reward_normalizer is not None else 1
        has_actor = values is not None and values.numel() == critic_metric_count + 4
        self._pending_cycle_critic_metric_values = None
        self._pending_actor_metric_values = None
        self._pending_cycle_metric_values = None
        if values is None:
            return {}
        metric_names: tuple[str, ...] = ("Loss/critic",)
        if self.reward_normalizer is not None:
            metric_names = (*metric_names, "Train/reward_scale_std")
        if has_actor:
            metric_names = metric_names + (
                "Loss/actor",
                "Loss/entropy",
                "Policy/temperature",
                "Loss/temperature",
            )
        return {
            name: float(value)
            for name, value in zip(metric_names, values.cpu().tolist(), strict=True)
        }

    def _begin_update_cycle_metrics(self) -> None:
        self._pending_actor_metric_values = None
        self._pending_cycle_critic_metric_values = None
        self._pending_cycle_metric_values = None
        self._update_cycle_lr_cursors = {}

    def _update_cycle_graph_key(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
    ) -> tuple[object, ...]:
        reward_state_shape = (
            tuple(self.reward_normalizer.g_r.shape) if self.reward_normalizer is not None else None
        )
        return (
            *super()._update_cycle_graph_key(
                large_batch,
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                target_frequency=target_frequency,
                policy_before_critic=policy_before_critic,
            ),
            reward_state_shape,
        )

    def _prepare_update_cycle_lr_specs(
        self,
        *,
        updates_per_step: int,
        policy_frequency: int,
    ) -> None:
        self._ensure_step_optimizer_caches()
        actor_updates = len(range(0, updates_per_step, policy_frequency))
        self._update_cycle_scheduler_counts = [
            (self.critic_scheduler, updates_per_step),
            (self.actor_scheduler, actor_updates),
            (self.temperature_scheduler, actor_updates),
        ]
        if self._device_type == "cuda":
            from unilab.rl.algos.common.kernels import launch_cosine_lr_step  # noqa: PLC0415

            for opt, sched in (
                (self.critic_optimizer, self.critic_scheduler),
                (self.actor_optimizer, self.actor_scheduler),
                (self.temperature_optimizer, self.temperature_scheduler),
            ):
                opt_id = id(opt)
                self._device_lr_epochs[opt_id].fill_(int(sched.last_epoch))
                # Pre-compile the 1-thread Triton cosine LR kernel outside capture, then restore.
                launch_cosine_lr_step(
                    epoch=self._device_lr_epochs[opt_id],
                    lr_out=self._device_lr_tensors[opt_id],
                    peak_lr=self._lr_peak,
                    init_ratio=self._lr_init_ratio,
                    end_ratio=self._lr_end_ratio,
                    warmup_steps=self._lr_warmup_steps,
                    decay_steps=self._lr_decay_steps,
                )
                self._device_lr_epochs[opt_id].fill_(int(sched.last_epoch))
            self._update_cycle_lr_specs = []
            return

        self._update_cycle_lr_specs = []
        for scheduler, optimizer, count in (
            (self.critic_scheduler, self.critic_optimizer, updates_per_step),
            (self.actor_scheduler, self.actor_optimizer, actor_updates),
            (self.temperature_scheduler, self.temperature_optimizer, actor_updates),
        ):
            for offset in range(count):
                tensor = torch.empty((), device=self.device, dtype=torch.float32)
                self._update_cycle_lr_specs.append((optimizer, scheduler, tensor, offset))

    def _run_update_cycle_core(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
    ) -> None:
        self._begin_update_cycle_metrics()
        batch_size = int(next(iter(large_batch.values())).shape[0]) // updates_per_step
        can_fuse_polyak = self._critic_fused_step is not None and self.scaler is None
        for update_idx in range(updates_per_step):
            start = update_idx * batch_size
            end = start + batch_size
            batch = {key: value[start:end] for key, value in large_batch.items()}
            do_actor_update = update_idx % policy_frequency == 0
            do_target_update = update_idx % target_frequency == 0
            fuse_polyak = bool(do_target_update and can_fuse_polyak)
            if policy_before_critic and do_actor_update:
                self.update_actor(batch, read_metrics=False)
            self.update_critic(batch, read_metrics=False, fuse_target_polyak=fuse_polyak)
            if not policy_before_critic and do_actor_update:
                self.update_actor(batch, read_metrics=False)
            if do_target_update and not fuse_polyak:
                self.soft_update_target()

        critic_values = self._pending_cycle_critic_metric_values
        actor_values = self._pending_actor_metric_values
        if critic_values is None:
            return
        self._pending_cycle_metric_values = (
            torch.cat((critic_values, actor_values)) if actor_values is not None else critic_values
        )

    def _fill_update_cycle_lr_specs(self, *, zero: bool) -> None:
        if self._device_type == "cuda":
            self._warmup_zero_lr = bool(zero)
            self._lr_scale_tensor.fill_(0.0 if zero else 1.0)
            return
        for _optimizer, scheduler, tensor, offset in self._update_cycle_lr_specs:
            if zero:
                tensor.zero_()
                continue
            lr = self._lr_peak * self._lr_schedule_fn(scheduler.last_epoch + offset)
            tensor.fill_(float(lr))

    def _advance_update_cycle_schedulers(self) -> None:
        for scheduler, count in self._update_cycle_scheduler_counts:
            for _ in range(count):
                scheduler.step()

    def _prepare_update_cycle_warmup(self, *, updates_per_step: int, policy_frequency: int) -> None:
        self._prepare_update_cycle_lr_specs(
            updates_per_step=updates_per_step,
            policy_frequency=policy_frequency,
        )
        self._fill_update_cycle_lr_specs(zero=True)

    def _before_update_cycle_capture(
        self,
        saved_groups: Sequence[dict[str, Any]],
        *,
        updates_per_step: int,
        policy_frequency: int,
    ) -> tuple[int, ...]:
        del saved_groups
        self._ensure_step_optimizer_caches()
        self._materialize_missing_optimizer_state()
        if self._gradient_graph_hooks is not None:
            self._gradient_graph_hooks[0]()
        return (updates_per_step, policy_frequency)

    def _prepare_update_cycle_capture(self, *capture_state: Any) -> None:
        updates_per_step, policy_frequency = capture_state
        self._prepare_update_cycle_lr_specs(
            updates_per_step=updates_per_step,
            policy_frequency=policy_frequency,
        )
        self._fill_update_cycle_lr_specs(zero=False)

    def _finish_update_cycle_capture(self, saved_groups: Sequence[dict[str, Any]]) -> None:
        self._warmup_zero_lr = False
        try:
            self._restore_optimizer_groups(self._whole_cycle_optimizers(), saved_groups)
        finally:
            if self._gradient_graph_hooks is not None:
                self._gradient_graph_hooks[1]()

    def prepare_direct_update_cycle(
        self,
        direct_replay: Any,
        *,
        batch_size: int,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture one learner CUDA graph combining GPU replay sampling and full update cycle."""
        self.release_cuda_graphs()
        self._ensure_step_optimizer_caches()
        self._materialize_missing_optimizer_state()
        sample_count = int(batch_size) * int(updates_per_step)
        static_batch = direct_replay.allocate_batch_buffers(sample_count)
        self._direct_cycle_batch = static_batch
        if not self.use_update_cycle:
            return

        optimizers = self._whole_cycle_optimizers()
        modules = self._whole_cycle_modules()
        schedulers = self._whole_cycle_schedulers()
        saved_groups = self._snapshot_optimizer_groups(optimizers)
        capture_state = self._before_update_cycle_capture(
            saved_groups,
            updates_per_step=updates_per_step,
            policy_frequency=policy_frequency,
        )
        capture_stream = stream if stream is not None else torch.cuda.Stream(device=self.device)
        saved_models = [copy.deepcopy(m.state_dict()) for m in modules]
        saved_optimizers = [copy.deepcopy(o.state_dict()) for o in optimizers]
        saved_schedulers = [copy.deepcopy(s.state_dict()) for s in schedulers]
        saved_obs = (
            copy.deepcopy(self.obs_normalizer.state_dict())
            if not isinstance(self.obs_normalizer, nn.Identity)
            else None
        )
        saved_sample_step = direct_replay.sample_step_counter.detach().clone()
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device)
        try:
            try:
                self._prepare_update_cycle_warmup(
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                )
                self._capture_update_cycle = True
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.device(self.device), torch.cuda.stream(capture_stream):
                    direct_replay.sample_into(static_batch)
                    self._run_update_cycle_core(
                        static_batch,
                        updates_per_step=updates_per_step,
                        policy_frequency=policy_frequency,
                        target_frequency=target_frequency,
                        policy_before_critic=policy_before_critic,
                    )
                torch.cuda.current_stream(self.device).wait_stream(capture_stream)
                torch.cuda.synchronize(self.device)
            finally:
                self._capture_update_cycle = False
                self._warmup_zero_lr = False
                self._restore_optimizer_groups(optimizers, saved_groups)
                for m, sd in zip(modules, saved_models, strict=True):
                    m.load_state_dict(sd)
                for o, sd in zip(optimizers, saved_optimizers, strict=True):
                    o.load_state_dict(sd)
                for s, sd in zip(schedulers, saved_schedulers, strict=True):
                    s.load_state_dict(sd)
                if saved_obs is not None:
                    self.obs_normalizer.load_state_dict(saved_obs)
                direct_replay.sample_step_counter.copy_(saved_sample_step)
                torch.random.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng, self.device)
                for o in optimizers:
                    self._zero_optimizer_gradients(o)
                torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            self._prepare_update_cycle_capture(*capture_state)
            self._capture_update_cycle = True
            with (
                torch.cuda.device(self.device),
                torch.cuda.graph(
                    graph,
                    stream=capture_stream,
                    capture_error_mode=self._update_cycle_capture_error_mode,
                ),
            ):
                direct_replay.sample_into(static_batch)
                self._run_update_cycle_core(
                    static_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                )
            self._direct_cycle_graph = graph
            self._direct_cycle_metric_values = self._pending_cycle_metric_values
        except BaseException:
            self._direct_cycle_graph = None
            self._direct_cycle_metric_values = None
            raise
        finally:
            self._capture_update_cycle = False
            self._finish_update_cycle_capture(saved_groups)

    def replay_direct_update_cycle(self) -> None:
        """Replay the captured direct-replay learner graph with zero host copies or syncs."""
        assert self._direct_cycle_graph is not None
        if self._gradient_graph_hooks is not None:
            self._gradient_graph_hooks[2]()
        self._direct_cycle_graph.replay()
        self._advance_update_cycle_schedulers()
        self._pending_cycle_metric_values = self._direct_cycle_metric_values

    def release_cuda_graphs(self) -> None:
        """Release all captured CUDA graphs (must run before closing DP process groups)."""
        self._direct_cycle_graph = None
        self._direct_cycle_batch = None
        self._direct_cycle_metric_values = None
        self._reset_update_cycle_graph()

    @property
    def _update_cycle_capture_error_mode(self) -> str:
        return "thread_local"

    @property
    def _whole_cycle_capture_fallback(self) -> bool:
        # Mixed eager/graph collectives across ranks can deadlock or diverge.
        return not (self._gradient_sync is not None and self._dp_whole_cycle_cuda_graph)

    def _whole_cycle_capture_failure_message(self) -> str:
        return (
            "FlashSAC whole-cycle CUDA graph capture failed; falling back to "
            "eager update-cycle execution for the rest of training."
        )

    def update_cycle(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
        read_metrics: bool = False,
    ) -> None:
        """Run the complete learner block used by the off-policy runner."""
        del read_metrics
        if not self.use_update_cycle:
            raise RuntimeError(
                "FlashSAC update_cycle() requires the NVIDIA CUDA whole-cycle path; "
                "use the per-update methods on the compatibility performance tiers"
            )
        self._ensure_step_optimizer_caches()
        if not self._update_cycle_capture_failed:
            self._ensure_update_cycle_graph(
                large_batch,
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                target_frequency=target_frequency,
                policy_before_critic=policy_before_critic,
            )
        if self._update_cycle_capture_failed:
            # Eager fallback after a failed capture: the compiled objectives stay
            # active, only graph replay is lost. Schedulers step inside the
            # per-update methods on this path (not capturing).
            self._run_update_cycle_core(
                large_batch,
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                target_frequency=target_frequency,
                policy_before_critic=policy_before_critic,
            )
            return
        assert self._update_cycle_graph is not None
        self._fill_update_cycle_lr_specs(zero=False)
        if self._gradient_graph_hooks is not None:
            self._gradient_graph_hooks[2]()
        self._update_cycle_graph.replay()
        self._advance_update_cycle_schedulers()
        self._pending_cycle_metric_values = self._update_cycle_graph_metric_values

    def _reset_update_cycle_graph(self) -> None:
        """Invalidate captured storage after checkpoint or DP state changes."""
        self._update_cycle_capture_failed = False
        super()._reset_update_cycle_graph()
        self._direct_cycle_graph = None
        self._direct_cycle_batch = None
        self._direct_cycle_metric_values = None
        self._update_cycle_lr_specs = []
        self._update_cycle_lr_cursors = {}
        self._update_cycle_scheduler_counts = []

    def dp_initial_sync(self) -> dict[str, torch.Tensor]:
        """Model state broadcast once from rank 0 before collection starts.

        The values alias the parameter/buffer storage of ``actor``, ``critic``,
        ``target_critic`` and ``temperature`` rather than copies. Optimizer
        state starts empty and remains aligned because every actual optimizer
        update uses the same cross-rank mean gradient. Observation/reward
        normalizer statistics remain rank-local.
        """
        tensors: dict[str, torch.Tensor] = {}
        for prefix, module in (
            ("actor", self.actor),
            ("critic", self.critic),
            ("target_critic", self.target_critic),
            ("temperature", self.temperature),
        ):
            for key, value in module.state_dict().items():
                tensors[f"{prefix}.{key}"] = value
        return tensors

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "temperature": self.temperature.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temperature_optimizer": self.temperature_optimizer.state_dict(),
            "actor_scheduler": self.actor_scheduler.state_dict(),
            "critic_scheduler": self.critic_scheduler.state_dict(),
            "temperature_scheduler": self.temperature_scheduler.state_dict(),
            # Actor construction/observation/action semantics, validated
            # fail-closed on load (see unilab.rl.algos.flash_sac.actor_spec).
            "actor_semantics": copy.deepcopy(self._actor_semantics),
            "obs_normalizer": (
                self.obs_normalizer.state_dict()
                if hasattr(self.obs_normalizer, "state_dict")
                else None
            ),
            "reward_normalizer": (
                self.reward_normalizer.state_dict() if self.reward_normalizer is not None else None
            ),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        validate_actor_semantics(state_dict.get("actor_semantics"), self._actor_semantics)
        self.actor.load_state_dict(state_dict["actor"])
        self.critic.load_state_dict(state_dict["critic"])
        self.target_critic.load_state_dict(state_dict["target_critic"])
        self.temperature.load_state_dict(state_dict["temperature"])
        self.actor_optimizer.load_state_dict(state_dict["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state_dict["critic_optimizer"])
        self.temperature_optimizer.load_state_dict(state_dict["temperature_optimizer"])
        self.actor_scheduler.load_state_dict(state_dict["actor_scheduler"])
        self.critic_scheduler.load_state_dict(state_dict["critic_scheduler"])
        self.temperature_scheduler.load_state_dict(state_dict["temperature_scheduler"])
        if state_dict.get("obs_normalizer") and hasattr(self.obs_normalizer, "load_state_dict"):
            self.obs_normalizer.load_state_dict(state_dict["obs_normalizer"])
        if self.reward_normalizer is not None and state_dict.get("reward_normalizer"):
            self.reward_normalizer.load_state_dict(state_dict["reward_normalizer"])
        self.update_count = int(state_dict.get("update_count", 0))
        self._reset_update_cycle_graph()
