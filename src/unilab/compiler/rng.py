"""Stateless counter-based PRNG primitives for Torch, Triton, and Warp.

Every compiled backend uses a fast, CUDA-graph-safe, stateless counter-based
PRNG keyed by ``(seed, step_counter_tensor, env_id, channel_id)``. Because the
counter lives in a fixed-address device tensor incremented in place inside the
captured graph, every replay automatically draws fresh, independent noise with
zero host synchronization and zero ``torch.Generator`` state mutation hazards.
"""

from __future__ import annotations

import torch

# High-avalanche 31-bit odd bijective mixing constants (strictly <= 0x7FFFFFFF
# so TorchInductor, Triton 3.8, and Warp all parse literals cleanly as int32
# before unsigned 32-bit modular arithmetic, producing bit-identical streams
# across all three compiled backends).
_K1 = 0x045D9F3B  # 73244475  (Mueller bijective 32-bit hash constant)
_K2 = 0x27D4EB2D  # 668265261 (xxHash32 / Murmur3 prime)
_INV_2P24 = 1.0 / 16777216.0  # 2^-24 for exact float32 uniform in [0, 1)

# Domain separation tag XOR'd into the 32-bit step counter during post-reset
# observation refresh so post-reset obs noise NEVER collides with step t+1
# post-step obs noise (fits in positive signed int32 for Torch/Triton/Warp).
POST_RESET_PRNG_DOMAIN_TAG = 0x5A5A5A5A  # 1515870810

# Shared float32 finiteness magnitude bound across Triton and Warp emitters.
FLT_MAX_FINITE_BOUND = 3.4028234e38


def _u32_hash_torch(
    seed: int | torch.Tensor,
    step_counter: torch.Tensor,
    env_ids: torch.Tensor,
    channel_ids: torch.Tensor,
) -> torch.Tensor:
    """Stateless 32-bit integer counter hash in pure traceable Torch.

    Uses native two's-complement ``int32`` arithmetic with logical-shift masks
    (``(h >> 16) & 0xFFFF``) so it is 2x faster on GPU ALU, bit-identical to
    unsigned ``uint32`` arithmetic in Triton and Warp, and compiles cleanly
    under ``torch.compile(fullgraph=True)`` on both CPU and CUDA.
    """
    if isinstance(seed, torch.Tensor):
        s32: int | torch.Tensor = seed.to(torch.int32) & 0x7FFFFFFF
    else:
        s32 = int(seed) & 0x7FFFFFFF
    h = step_counter.to(torch.int32) ^ s32
    h = (h ^ ((h >> 16) & 0xFFFF)) * _K1
    h = (h ^ env_ids.to(torch.int32)) * _K2
    h = (h ^ ((h >> 16) & 0xFFFF)) ^ channel_ids.to(torch.int32)
    h = (h ^ ((h >> 16) & 0xFFFF)) * _K1
    h = (h ^ ((h >> 16) & 0xFFFF)) * _K2
    h = h ^ ((h >> 16) & 0xFFFF)
    return h


def counter_uniform_torch(
    seed: int | torch.Tensor,
    step_counter: torch.Tensor,
    num_envs: int,
    width: int,
    channel_offset: int,
    low: float | torch.Tensor,
    high: float | torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Draw float32 uniform samples in ``[low, high)`` with a stateless counter."""
    env_ids = torch.arange(num_envs, dtype=torch.int32, device=device)[:, None]
    chan_ids = torch.arange(
        channel_offset, channel_offset + width, dtype=torch.int32, device=device
    )[None, :]
    bits = _u32_hash_torch(seed, step_counter, env_ids, chan_ids)
    unit = ((bits >> 8) & 0xFFFFFF).to(torch.float32) * _INV_2P24
    return unit * (high - low) + low


def counter_normal_torch(
    seed: int | torch.Tensor,
    step_counter: torch.Tensor,
    num_envs: int,
    width: int,
    channel_offset: int,
    mean: float | torch.Tensor,
    std: float | torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Draw float32 Gaussian samples via Box-Muller from stateless counter hashes."""
    env_ids = torch.arange(num_envs, dtype=torch.int32, device=device)[:, None]
    chan0 = torch.arange(channel_offset, channel_offset + width, dtype=torch.int32, device=device)[
        None, :
    ]
    chan1 = chan0 + 0x400000
    u1 = (
        ((_u32_hash_torch(seed, step_counter, env_ids, chan0) >> 8) & 0xFFFFFF).to(torch.float32)
        + 0.5
    ) * _INV_2P24
    u2 = ((_u32_hash_torch(seed, step_counter, env_ids, chan1) >> 8) & 0xFFFFFF).to(
        torch.float32
    ) * _INV_2P24
    radius = torch.sqrt(-2.0 * torch.log(u1.clamp(min=1.0e-7)))
    z = radius * torch.cos(6.283185307179586 * u2)
    return mean + std * z


TRITON_PRNG_HELPER = """
@triton.jit
def _prng_u32(seed, step, env_id, chan):
    h = tl.cast(seed, tl.uint32) ^ tl.cast(step, tl.uint32)
    h = (h ^ (h >> tl.cast(16, tl.uint32))) * tl.cast(73244475, tl.uint32)
    h = (h ^ tl.cast(env_id, tl.uint32)) * tl.cast(668265261, tl.uint32)
    h = (h ^ (h >> tl.cast(16, tl.uint32))) ^ tl.cast(chan, tl.uint32)
    h = (h ^ (h >> tl.cast(16, tl.uint32))) * tl.cast(73244475, tl.uint32)
    h = (h ^ (h >> tl.cast(16, tl.uint32))) * tl.cast(668265261, tl.uint32)
    h = h ^ (h >> tl.cast(16, tl.uint32))
    return h


@triton.jit
def _prng_uniform(seed, step, env_id, chan, low, high):
    bits = _prng_u32(seed, step, env_id, chan)
    unit = (bits >> tl.cast(8, tl.uint32)).to(tl.float32) * (1.0 / 16777216.0)
    return unit * (high - low) + low


@triton.jit
def _prng_normal(seed, step, env_id, chan, mean, std):
    b0 = _prng_u32(seed, step, env_id, chan)
    b1 = _prng_u32(seed, step, env_id, tl.cast(chan, tl.uint32) + tl.cast(4194304, tl.uint32))
    u1 = ((b0 >> tl.cast(8, tl.uint32)).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
    u1 = tl.maximum(u1, 1.0e-7)
    u2 = (b1 >> tl.cast(8, tl.uint32)).to(tl.float32) * (1.0 / 16777216.0)
    r = tl.sqrt(-2.0 * tl.log(u1))
    z = r * tl.cos(6.283185307179586 * u2)
    return mean + std * z
"""


WARP_PRNG_HELPER = """
@wp.func
def _prng_u32(seed: wp.uint32, step: wp.uint32, env_id: wp.uint32, chan: wp.uint32) -> wp.uint32:
    h = seed ^ step
    h = (h ^ (h >> wp.uint32(16))) * wp.uint32(73244475)
    h = (h ^ env_id) * wp.uint32(668265261)
    h = (h ^ (h >> wp.uint32(16))) ^ chan
    h = (h ^ (h >> wp.uint32(16))) * wp.uint32(73244475)
    h = (h ^ (h >> wp.uint32(16))) * wp.uint32(668265261)
    h = h ^ (h >> wp.uint32(16))
    return h


@wp.func
def _prng_uniform(
    seed: wp.uint32,
    step: wp.uint32,
    env_id: wp.uint32,
    chan: wp.uint32,
    low: float,
    high: float,
) -> float:
    bits = _prng_u32(seed, step, env_id, chan)
    unit = float(bits >> wp.uint32(8)) * (1.0 / 16777216.0)
    return unit * (high - low) + low


@wp.func
def _prng_normal(
    seed: wp.uint32,
    step: wp.uint32,
    env_id: wp.uint32,
    chan: wp.uint32,
    mean: float,
    std: float,
) -> float:
    b0 = _prng_u32(seed, step, env_id, chan)
    b1 = _prng_u32(seed, step, env_id, chan + wp.uint32(4194304))
    u1 = (float(b0 >> wp.uint32(8)) + 0.5) * (1.0 / 16777216.0)
    if u1 < 1.0e-7:
        u1 = 1.0e-7
    u2 = float(b1 >> wp.uint32(8)) * (1.0 / 16777216.0)
    r = wp.sqrt(-2.0 * wp.log(u1))
    z = r * wp.cos(6.283185307179586 * u2)
    return mean + std * z
"""


__all__ = [
    "FLT_MAX_FINITE_BOUND",
    "POST_RESET_PRNG_DOMAIN_TAG",
    "TRITON_PRNG_HELPER",
    "WARP_PRNG_HELPER",
    "counter_normal_torch",
    "counter_uniform_torch",
]
