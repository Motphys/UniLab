"""UniLab Multi-Backend MDP Compiler & Compiled Runtime.

Automatically compiles existing Python/Torch Manager-Based RL tasks into fused
whole-stage Inductor (Route A), deterministic Triton megakernels (Route B1),
deterministic NVIDIA Warp megakernels (Route B2), or agent-synthesized CUDA
megakernels (Route C), with zero dual term implementations and full whole-step
CUDA Graph capture.

This package uses PEP 562 lazy loading so importing lightweight config symbols
such as :class:`CompileCfg` does not eagerly import compiler backends or runtime
machinery on ``compile.mode="eager"`` paths.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from unilab.compiler.config import CompileCfg, CompileMode

if TYPE_CHECKING:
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

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActionTermIR": ("unilab.compiler.ir", "ActionTermIR"),
    "CSEPlan": ("unilab.compiler.ir", "CSEPlan"),
    "CounterRngSpec": ("unilab.compiler.ir", "CounterRngSpec"),
    "ObsGroupIR": ("unilab.compiler.ir", "ObsGroupIR"),
    "ObsTermIR": ("unilab.compiler.ir", "ObsTermIR"),
    "OpaqueFallbackNode": ("unilab.compiler.ir", "OpaqueFallbackNode"),
    "RewardTermIR": ("unilab.compiler.ir", "RewardTermIR"),
    "ScratchArenaSpec": ("unilab.compiler.ir", "ScratchArenaSpec"),
    "SimStateRead": ("unilab.compiler.ir", "SimStateRead"),
    "StageKind": ("unilab.compiler.ir", "StageKind"),
    "TaskIR": ("unilab.compiler.ir", "TaskIR"),
    "TensorSpec": ("unilab.compiler.ir", "TensorSpec"),
    "TerminationTermIR": ("unilab.compiler.ir", "TerminationTermIR"),
    "allocate_scratch_arena": ("unilab.compiler.passes", "allocate_scratch_arena"),
    "common_subexpression_elimination": (
        "unilab.compiler.passes",
        "common_subexpression_elimination",
    ),
    "dead_code_elimination": ("unilab.compiler.passes", "dead_code_elimination"),
    "optimize_task_ir": ("unilab.compiler.passes", "optimize_task_ir"),
    "plan_masked_post_reset": ("unilab.compiler.passes", "plan_masked_post_reset"),
    "CompiledTaskRuntime": ("unilab.compiler.runtime", "CompiledTaskRuntime"),
    "allocate_rollout_buffers": ("unilab.compiler.runtime", "allocate_rollout_buffers"),
    "CompiledBindings": ("unilab.compiler.tracer", "CompiledBindings"),
    "trace_custom_torch_term": ("unilab.compiler.tracer", "trace_custom_torch_term"),
    "trace_task_ir": ("unilab.compiler.tracer", "trace_task_ir"),
    "CaptureVerificationReport": ("unilab.compiler.verifier", "CaptureVerificationReport"),
    "ParityReport": ("unilab.compiler.verifier", "ParityReport"),
    "verify_capture": ("unilab.compiler.verifier", "verify_capture"),
    "verify_compiled_vs_reference": ("unilab.compiler.verifier", "verify_compiled_vs_reference"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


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
