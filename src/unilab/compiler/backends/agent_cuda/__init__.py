"""Route C hardware-specialized CUDA C++ megakernel synthesizer package."""

from unilab.compiler.backends.agent_cuda.codegen import (
    SynthesizedCudaSources,
    synthesize_cuda_sources,
)
from unilab.compiler.backends.agent_cuda.eligibility import (
    BaseComResetSpec,
    EligibilityResult,
    EncoderBiasResetSpec,
    GeomFrictionResetSpec,
    ResetPlan,
    check_eligibility,
)
from unilab.compiler.backends.agent_cuda.jit_cache import (
    CODE_VERSION,
    KernelPtxasStats,
    compile_and_load_cuda_module,
    compute_cache_key,
    detect_sm_arch,
    inspect_ptxas_stats,
    parse_ptxas_output,
)

__all__ = [
    "CODE_VERSION",
    "BaseComResetSpec",
    "EligibilityResult",
    "EncoderBiasResetSpec",
    "GeomFrictionResetSpec",
    "KernelPtxasStats",
    "ResetPlan",
    "SynthesizedCudaSources",
    "check_eligibility",
    "compile_and_load_cuda_module",
    "compute_cache_key",
    "detect_sm_arch",
    "inspect_ptxas_stats",
    "parse_ptxas_output",
    "synthesize_cuda_sources",
]
