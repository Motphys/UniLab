"""Configuration schema for the UniLab MDP compiler and compiled runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CompileMode = Literal["eager", "inductor", "triton", "warp", "agent_cuda", "custom"]
_VALID_COMPILE_MODES = frozenset({"eager", "inductor", "triton", "warp", "agent_cuda", "custom"})


@dataclass
class CompileCfg:
    """Configuration for MDP compilation and whole-step CUDA graph execution.

    Attributes:
        mode: Compilation backend to execute MDP stages.
            - ``"eager"``: Tier 0 Python/Torch Manager reference runtime
              (``ManagerBasedRlEnv._build_compiled_runtime`` is not called).
            - ``"inductor"``: Route A whole-stage ``torch.compile(fullgraph=True)``.
            - ``"triton"``: Route B1 deterministic disk-cached ``@triton.jit`` megakernels.
            - ``"warp"``: Route B2 deterministic disk-cached ``@wp.kernel`` megakernels.
            - ``"agent_cuda"``: Route C agent-synthesized custom CUDA kernels.
            - ``"custom"``: Reserved for task-owned compiled runtimes supplied by
              overriding ``ManagerBasedRlEnv._build_compiled_runtime()`` (for example,
              multi-entity scenes that single-entity ``CompiledTaskRuntime`` does not
              lower). The default ``CompiledTaskRuntime`` fails closed on ``"custom"``.
              Subclasses overriding ``_build_compiled_runtime()`` also receive any other
              non-``"eager"`` mode and may delegate built-in modes to ``super()``.
        whole_step_cuda_graph: Capture the entire ``step_in_place()`` (action +
            physics + compiled MDP + masked autoreset + post-reset refresh) into
            one standalone CUDA graph when calling ``env.step(action)`` on a
            ``DEVICE_RESIDENT`` CUDA backend. Raw ``step_in_place()`` remains
            directly capturable by external callers (e.g. unified rollout graphs).
        verify_capture: When ``True``, run automated differential capture checks
            comparing eager vs CUDA-graph-replayed outputs on first capture.
        cache_dir: Optional directory for persistent Inductor, Triton, and Warp
            code-generation caches. Defaults to ``~/.cache/unilab/mdp_compiler``.
        rng_seed: Optional seed for the counter-based GPU PRNG. When ``None``,
            inherits ``env.cfg.seed``.
        enable_noise: Whether compiled observation noise terms emit PRNG noise.
            Defaults to ``True``; set ``False`` for deterministic zero-noise
            parity verification against the Tier 0 eager reference.
        lazy_metrics: Defer diagnostic command error metrics off the hot step
            path unless ``env.enable_diagnostics`` is enabled.
        cuda_graph_warmup: Number of eager warmup steps before capturing the
            standalone whole-step CUDA graph.
    """

    mode: CompileMode = "eager"
    whole_step_cuda_graph: bool = False
    verify_capture: bool = False
    cache_dir: str | None = None
    rng_seed: int | None = None
    enable_noise: bool = True
    lazy_metrics: bool = True
    cuda_graph_warmup: int = 2

    def validate(self) -> None:
        """Validate compiler configuration fields fail-closed."""
        if self.mode not in _VALID_COMPILE_MODES:
            raise ValueError(
                f"CompileCfg mode must be one of {sorted(_VALID_COMPILE_MODES)}, got {self.mode!r}"
            )
        for name in ("whole_step_cuda_graph", "verify_capture", "enable_noise", "lazy_metrics"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(
                    f"CompileCfg {name} must be bool, got {type(getattr(self, name)).__name__}"
                )
        if self.cache_dir is not None and (
            not isinstance(self.cache_dir, str) or not self.cache_dir.strip()
        ):
            raise ValueError("CompileCfg cache_dir must be a non-empty string or None")
        if self.rng_seed is not None and (
            isinstance(self.rng_seed, bool)
            or not isinstance(self.rng_seed, int)
            or self.rng_seed < 0
        ):
            raise ValueError(
                f"CompileCfg rng_seed must be a non-negative integer or None, got {self.rng_seed!r}"
            )
        if (
            isinstance(self.cuda_graph_warmup, bool)
            or not isinstance(self.cuda_graph_warmup, int)
            or self.cuda_graph_warmup < 1
        ):
            raise ValueError(
                f"CompileCfg cuda_graph_warmup must be an integer >= 1, got {self.cuda_graph_warmup!r}"
            )

    def resolved_cache_dir(self) -> Path:
        """Return the resolved persistent cache directory path."""
        if self.cache_dir is not None:
            return Path(self.cache_dir).expanduser().resolve()
        return (Path.home() / ".cache" / "unilab" / "mdp_compiler").resolve()


__all__ = ["CompileCfg", "CompileMode"]
