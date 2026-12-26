"""Content-addressed CUDA C++ JIT compilation, atomic locking, and ptxas diagnostics.

Compiles synthesized ``sm_XX`` CUDA C++ megakernels via
``torch.utils.cpp_extension.load_inline`` into a persistent content-addressed
cache keyed by ``(ir_hash, sm_arch, code_version, source_sha256)``. Multi-rank
distributed training processes synchronize with an exclusive ``fcntl.flock``
lock and PID+UUID temporary staging before publishing compiled shared objects.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

CODE_VERSION = "agent_cuda_v3"

# Process-local module cache to avoid re-invoking load_inline on repeated envs.
_LOADED_MODULES: dict[str, Any] = {}


@dataclass(frozen=True)
class KernelPtxasStats:
    """Register, spill, and shared-memory statistics reported by ``ptxas -v``."""

    kernel_name: str
    registers: int
    stack_frame_bytes: int
    spill_stores_bytes: int
    spill_loads_bytes: int
    smem_bytes: int
    cmem_bytes: int


def detect_sm_arch(device: torch.device | None = None) -> str:
    """Return the CUDA SM architecture string (e.g. ``'sm_89'``) for ``device``."""
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm_{major}{minor}"


def compute_cache_key(
    ir_hash: str,
    sm_arch: str,
    cuda_source: str,
    cpp_source: str,
    extra_flags: tuple[str, ...],
) -> str:
    """Compute a deterministic content-addressed key for one compiled CUDA module."""
    h = hashlib.sha256()
    h.update(CODE_VERSION.encode("utf-8"))
    h.update(b"|")
    h.update(ir_hash.encode("utf-8"))
    h.update(b"|")
    h.update(sm_arch.encode("utf-8"))
    h.update(b"|")
    h.update(torch.__version__.encode("utf-8"))
    h.update(b"|")
    h.update(str(torch.version.cuda).encode("utf-8"))
    h.update(b"|")
    h.update(" ".join(extra_flags).encode("utf-8"))
    h.update(b"|")
    h.update(cpp_source.encode("utf-8"))
    h.update(b"|")
    h.update(cuda_source.encode("utf-8"))
    return f"{ir_hash[:12]}_{sm_arch}_{h.hexdigest()[:16]}"


def compile_and_load_cuda_module(
    *,
    cache_root: Path,
    ir_hash: str,
    sm_arch: str,
    cpp_source: str,
    cuda_source: str,
    use_fast_math: bool = True,
    verbose: bool = False,
) -> tuple[Any, Path]:
    """Compile (or reuse cached) CUDA C++ extension module with atomic multi-rank locking.

    Args:
        cache_root: Persistent base directory (e.g. ``cfg.resolved_cache_dir() / "agent_cuda"``).
        ir_hash: Content hash from ``TaskIR.content_hash()``.
        sm_arch: Target architecture such as ``"sm_89"``.
        cpp_source: PyBind11 / C++ launch declaration stub.
        cuda_source: Generated CUDA C++ kernel & launcher definitions.
        use_fast_math: Whether to enable ``--use_fast_math`` on ``nvcc`` (defaults
            to ``True`` to match ``AgentCudaStageBackend``). Enables fast FP32
            transcendentals/``rsqrtf`` while keeping NaN/Inf latching exact via the
            IEEE-754 bitwise exponent check ``_is_finite_f32``.
        verbose: Pass ``verbose=True`` to ``load_inline``.

    Returns:
        Tuple of ``(loaded_extension_module, build_directory)``.
    """
    extra_cuda_flags = [
        "-O3",
        f"-arch={sm_arch}",
        "--ptxas-options=-v",
        "-lineinfo",
        "--expt-relaxed-constexpr",
    ]
    if use_fast_math:
        extra_cuda_flags.append("--use_fast_math")

    cache_key = compute_cache_key(
        ir_hash=ir_hash,
        sm_arch=sm_arch,
        cuda_source=cuda_source,
        cpp_source=cpp_source,
        extra_flags=tuple(extra_cuda_flags),
    )
    if cache_key in _LOADED_MODULES:
        return _LOADED_MODULES[cache_key], cache_root / cache_key

    cache_root.mkdir(parents=True, exist_ok=True)
    build_dir = cache_root / cache_key
    lock_path = cache_root / f".{cache_key}.lock"
    mod_name = f"_unilab_agent_cuda_{cache_key}"

    with lock_path.open("w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if cache_key in _LOADED_MODULES:
                return _LOADED_MODULES[cache_key], build_dir

            # Write generated source snapshot atomically for inspection/reproducibility
            build_dir.mkdir(parents=True, exist_ok=True)
            src_snapshot = build_dir / "synthesized_kernels.cu"
            if not src_snapshot.exists() or src_snapshot.read_text(encoding="utf-8") != cuda_source:
                tmp_src = build_dir / f".synthesized_{os.getpid()}_{uuid.uuid4().hex[:8]}.cu.tmp"
                tmp_src.write_text(cuda_source, encoding="utf-8")
                tmp_src.replace(src_snapshot)

            module = load_inline(
                name=mod_name,
                cpp_sources=cpp_source,
                cuda_sources=cuda_source,
                extra_cflags=["-O3"],
                extra_cuda_cflags=extra_cuda_flags,
                build_directory=str(build_dir),
                with_cuda=True,
                verbose=verbose,
            )
            _LOADED_MODULES[cache_key] = module
            return module, build_dir
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


_PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_STACK_RE = re.compile(
    r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes smem")
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes cmem\[0\]")


def parse_ptxas_output(text: str) -> list[KernelPtxasStats]:
    """Parse ``nvcc --ptxas-options=-v`` output into per-kernel register/spill stats."""
    results: list[KernelPtxasStats] = []
    cur_name: str | None = None
    stack_b = 0
    spill_s = 0
    spill_l = 0
    for line in text.splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            cur_name = m_fn.group(1)
            stack_b = 0
            spill_s = 0
            spill_l = 0
            continue
        if cur_name is None:
            continue
        m_st = _PTXAS_STACK_RE.search(line)
        if m_st:
            stack_b = int(m_st.group(1))
            spill_s = int(m_st.group(2))
            spill_l = int(m_st.group(3))
            continue
        m_rg = _PTXAS_REGS_RE.search(line)
        if m_rg:
            regs = int(m_rg.group(1))
            m_sm = _PTXAS_SMEM_RE.search(line)
            m_cm = _PTXAS_CMEM_RE.search(line)
            results.append(
                KernelPtxasStats(
                    kernel_name=cur_name,
                    registers=regs,
                    stack_frame_bytes=stack_b,
                    spill_stores_bytes=spill_s,
                    spill_loads_bytes=spill_l,
                    smem_bytes=int(m_sm.group(1)) if m_sm else 0,
                    cmem_bytes=int(m_cm.group(1)) if m_cm else 0,
                )
            )
            cur_name = None
    return results


def inspect_ptxas_stats(
    cuda_source: str,
    *,
    sm_arch: str | None = None,
    use_fast_math: bool = True,
) -> list[KernelPtxasStats]:
    """Compile device kernels to cubin in a temporary directory and return ``ptxas -v`` stats.

    Strips PyTorch C++ host binding wrappers (everything after ``// HOST_BINDINGS_BEGIN``)
    so ``nvcc`` compiles pure device kernels cleanly in < 1 second for closed-loop
    register/spill tuning. Defaults to ``use_fast_math=True`` (consistent with
    ``AgentCudaStageBackend`` and ``compile_and_load_cuda_module``).
    """
    arch = sm_arch or detect_sm_arch()
    marker = "// HOST_BINDINGS_BEGIN"
    device_only = cuda_source.split(marker, maxsplit=1)[0]
    with tempfile.TemporaryDirectory(prefix="unilab_ptxas_") as tmpdir:
        cu_path = Path(tmpdir) / "kernels.cu"
        cubin_path = Path(tmpdir) / "kernels.cubin"
        cu_path.write_text(device_only, encoding="utf-8")
        cmd = [
            "nvcc",
            "-cubin",
            "-O3",
            f"-arch={arch}",
            "--ptxas-options=-v",
            "--expt-relaxed-constexpr",
            str(cu_path),
            "-o",
            str(cubin_path),
        ]
        if use_fast_math:
            cmd.insert(3, "--use_fast_math")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc ptxas inspection failed (rc={proc.returncode}):\n{proc.stderr}"
            )
        return parse_ptxas_output(proc.stderr + "\n" + proc.stdout)


__all__ = [
    "CODE_VERSION",
    "KernelPtxasStats",
    "compile_and_load_cuda_module",
    "compute_cache_key",
    "detect_sm_arch",
    "inspect_ptxas_stats",
    "parse_ptxas_output",
]
