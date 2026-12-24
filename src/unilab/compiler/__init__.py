"""UniLab Multi-Backend MDP Compiler & Compiled Runtime.

Automatically compiles existing Python/Torch Manager-Based RL tasks into fused
whole-stage Inductor (Route A), deterministic Triton megakernels (Route B1),
or deterministic NVIDIA Warp megakernels (Route B2), with zero dual term
implementations and full whole-step CUDA Graph capture.
"""

from __future__ import annotations

from unilab.compiler.config import CompileCfg, CompileMode
from unilab.compiler.ir import (
    ActionTermIR,
    CounterRngSpec,
    CSEPlan,
    ObsGroupIR,
    ObsTermIR,
    OpaqueFallbackNode,
    RewardTermIR,
    ScratchArenaSpec,
    SimStateRead,
    StageKind,
    TaskIR,
    TensorSpec,
    TerminationTermIR,
)
from unilab.compiler.passes import (
    allocate_scratch_arena,
    common_subexpression_elimination,
    dead_code_elimination,
    optimize_task_ir,
    plan_masked_post_reset,
)
from unilab.compiler.runtime import CompiledTaskRuntime, allocate_rollout_buffers
from unilab.compiler.tracer import CompiledBindings, trace_custom_torch_term, trace_task_ir
from unilab.compiler.verifier import (
    CaptureVerificationReport,
    ParityReport,
    verify_capture,
    verify_compiled_vs_reference,
)

__all__ = [
    "ActionTermIR",
    "CSEPlan",
    "CaptureVerificationReport",
    "CompileCfg",
    "CompileMode",
    "CompiledBindings",
    "CompiledTaskRuntime",
    "CounterRngSpec",
    "ObsGroupIR",
    "ObsTermIR",
    "OpaqueFallbackNode",
    "ParityReport",
    "RewardTermIR",
    "ScratchArenaSpec",
    "SimStateRead",
    "StageKind",
    "TaskIR",
    "TensorSpec",
    "TerminationTermIR",
    "allocate_rollout_buffers",
    "allocate_scratch_arena",
    "common_subexpression_elimination",
    "dead_code_elimination",
    "optimize_task_ir",
    "plan_masked_post_reset",
    "trace_custom_torch_term",
    "trace_task_ir",
    "verify_capture",
    "verify_compiled_vs_reference",
]
