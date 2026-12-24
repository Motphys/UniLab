"""Hardware-specialized ``sm_XX`` CUDA C++ megakernel synthesizer from ``TaskIR``.

Target architecture is selected dynamically via ``detect_sm_arch()``.

Synthesizes four warp-cooperative (1 warp = 32 lanes per environment) CUDA C++
megakernels tailored statically to a ``TaskIR`` and ``ResetPlan``:

1. ``cuda_action_process_kernel`` (Stage ``0_pre_action``):
   1 warp/env action finite check (1-instruction ``__all_sync`` ballot), history
   shift, affine transform, optional clip, encoder/default bias adjustment, and
   ``ctrl`` store.
2. ``cuda_post_step_mega_kernel`` + 1-warp ``cuda_post_step_epilogue_kernel``
   (Fuses Stages ``3_term_rew`` + ``4_cmd_obs`` into 1 warp-cooperative megakernel):
   - Lanes ``0..NB-1`` load tracked body kinematics (``float4`` quaternion loads,
     compile-time ``BODY_IDS``/``ROOT_IDS``), compute all body tracking errors,
     subset terminations (``__any_sync``), and undesired contacts (``__popc(__ballot_sync)``)
     in parallel, then reduce via 4-cycle ``__shfl_down_sync``.
   - Lanes ``0..NJ-1`` load ``qpos``/``qvel``/``cur_act``/``prev_act`` ONCE into
     registers, reduce joint/action rewards in 5 cycles, and keep those registers
     live for observation emission.
   - Advances motion command frame, performs **coalesced** warp-wide loads from
     ``m_feat[nf, :]`` (all 32 lanes share the same ``nf``!), computes yaw-aligned
     relative transforms with ``__shfl_sync`` anchor broadcasts (zero shared mem!),
     and emits actor & critic observations directly from registers with inline
     stateless counter-PRNG noise.
   - Accumulates adaptive failure histogram via low-contention atomics (~4% rows),
     finalized + ``prng_step_counter += 1`` in a 1-warp epilogue kernel.
3. ``cuda_fused_autoreset_mega_kernel`` (Fuses ``5_ar_events`` + ``6_ar_cmd_reset``
   + ``8_ar_clear`` into 1 early-exit warp-cooperative megakernel):
   - Cycle-1 warp early exit (``if (!reset_mask[e]) return;``) skips ~96% of warps!
   - Inline counter-PRNG motion frame sampling (including in-warp ``__shfl_up_sync``
     CDF scan + ``__ballot_sync``/``__ffs`` multinomial draw for ``bin_count <= 32``!),
     coalesced motion packet ingest, root/joint perturbation + root-body-frame
     angular velocity encoding directly into ``reset_qpos``/``reset_qvel``, inline
     ``base_com``/``foot_friction``/``encoder_bias`` DR writes, and inline state clear.
4. ``cuda_post_reset_obs_mega_kernel`` (Stage ``10_post_reset_obs``):
   - Cycle-1 warp early exit skips ~96% of warps; for reset warps, recomputes
     kinematics, relative transforms, and actor/critic observations warp-cooperatively.
"""

from __future__ import annotations

from dataclasses import dataclass

from unilab.compiler.backends.agent_cuda.eligibility import ResetPlan
from unilab.compiler.ir import ObsTermIR, TaskIR


@dataclass(frozen=True)
class SynthesizedCudaSources:
    """Generated CUDA C++ device/launcher source and PyBind11 C++ header stub."""

    cuda_source: str
    cpp_source: str


_CUDA_DEVICE_PREAMBLE = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;

__device__ __forceinline__ bool _is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float4 _load_f4(const float* __restrict__ base, int idx4) {
    if ((reinterpret_cast<uintptr_t>(base) & 15u) == 0u) {
        return reinterpret_cast<const float4*>(base)[idx4];
    }
    const float* p = base + idx4 * 4;
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void _store_f4(float* __restrict__ base, int idx4, float4 v) {
    if ((reinterpret_cast<uintptr_t>(base) & 15u) == 0u) {
        reinterpret_cast<float4*>(base)[idx4] = v;
        return;
    }
    float* p = base + idx4 * 4;
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
}

__device__ __forceinline__ uint32_t _prng_u32(
    uint32_t seed, uint32_t step, uint32_t env_id, uint32_t chan) {
    uint32_t h = seed ^ step;
    h = (h ^ (h >> 16)) * 73244475u;
    h = (h ^ env_id) * 668265261u;
    h = (h ^ (h >> 16)) ^ chan;
    h = (h ^ (h >> 16)) * 73244475u;
    h = (h ^ (h >> 16)) * 668265261u;
    h = h ^ (h >> 16);
    return h;
}

__device__ __forceinline__ float _prng_uniform01(
    uint32_t seed, uint32_t step, uint32_t env_id, uint32_t chan) {
    uint32_t bits = _prng_u32(seed, step, env_id, chan);
    return static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float _prng_uniform(
    uint32_t seed, uint32_t step, uint32_t env_id, uint32_t chan, float lo, float hi) {
    return fmaf(_prng_uniform01(seed, step, env_id, chan), hi - lo, lo);
}

__device__ __forceinline__ float _prng_normal(
    uint32_t seed, uint32_t step, uint32_t env_id, uint32_t chan, float mean, float std) {
    uint32_t b0 = _prng_u32(seed, step, env_id, chan);
    uint32_t b1 = _prng_u32(seed, step, env_id, chan + 4194304u);
    float u1 = (static_cast<float>(b0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    u1 = fmaxf(u1, 1.0e-7f);
    float u2 = static_cast<float>(b1 >> 8) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(u1));
    float z = r * cosf(6.283185307179586f * u2);
    return fmaf(std, z, mean);
}

__device__ __forceinline__ void _qmul(
    float w1, float x1, float y1, float z1,
    float w2, float x2, float y2, float z2,
    float& ow, float& ox, float& oy, float& oz) {
    ow = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
    ox = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
    oy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
    oz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
}

__device__ __forceinline__ void _qapply(
    float w, float x, float y, float z,
    float vx, float vy, float vz,
    float& ox, float& oy, float& oz) {
    float tx = 2.0f * (y * vz - z * vy);
    float ty = 2.0f * (z * vx - x * vz);
    float tz = 2.0f * (x * vy - y * vx);
    ox = vx + w * tx + (y * tz - z * ty);
    oy = vy + w * ty + (z * tx - x * tz);
    oz = vz + w * tz + (x * ty - y * tx);
}

__device__ __forceinline__ void _qapply_inv(
    float w, float x, float y, float z,
    float vx, float vy, float vz,
    float& ox, float& oy, float& oz) {
    _qapply(w, -x, -y, -z, vx, vy, vz, ox, oy, oz);
}

__device__ __forceinline__ float _qerr_sq(
    float w1, float x1, float y1, float z1,
    float w2, float x2, float y2, float z2) {
    float rw, rx, ry, rz;
    _qmul(w1, -x1, -y1, -z1, w2, x2, y2, z2, rw, rx, ry, rz);
    float xyz = sqrtf(rx * rx + ry * ry + rz * rz);
    float aw = fminf(fabsf(rw), 1.0f);
    float ang = 2.0f * atan2f(xyz, aw);
    return ang * ang;
}

__device__ __forceinline__ void _qrot6(
    float r, float i, float j, float k,
    float& o0, float& o1, float& o2, float& o3, float& o4, float& o5) {
    float two_s = 2.0f / (r * r + i * i + j * j + k * k);
    o0 = 1.0f - two_s * (j * j + k * k);
    o1 = two_s * (i * j - k * r);
    o2 = two_s * (i * j + k * r);
    o3 = 1.0f - two_s * (i * i + k * k);
    o4 = two_s * (i * k - j * r);
    o5 = two_s * (j * k + i * r);
}

__device__ __forceinline__ void _qeuler_xyz(
    float roll, float pitch, float yaw,
    float& qw, float& qx, float& qy, float& qz) {
    float cr = cosf(roll * 0.5f);
    float sr = sinf(roll * 0.5f);
    float cp = cosf(pitch * 0.5f);
    float sp = sinf(pitch * 0.5f);
    float cy = cosf(yaw * 0.5f);
    float sy = sinf(yaw * 0.5f);
    qw = cr * cp * cy + sr * sp * sy;
    qx = sr * cp * cy - cr * sp * sy;
    qy = cr * sp * cy + sr * cp * sy;
    qz = cr * cp * sy - sr * sp * cy;
}

__device__ __forceinline__ float _bezier_foot_h(float phase, float swing_height) {
    constexpr float two_pi = 6.283185307179586f;
    constexpr float pi = 3.141592653589793f;
    float v = phase + pi;
    float rem = v - floorf(v / two_pi) * two_pi;
    float x = rem / two_pi;
    float st = fminf(2.0f * x, 1.0f);
    float sw = fmaxf(2.0f * x - 1.0f, 0.0f);
    float b1 = st * st * st + 3.0f * st * st * (1.0f - st);
    float b2 = 1.0f - (sw * sw * sw + 3.0f * sw * sw * (1.0f - sw));
    return swing_height * (x <= 0.5f ? b1 : b2);
}

__device__ __forceinline__ float _warp_sum32(float v) {
    v += __shfl_down_sync(FULL_MASK, v, 16);
    v += __shfl_down_sync(FULL_MASK, v, 8);
    v += __shfl_down_sync(FULL_MASK, v, 4);
    v += __shfl_down_sync(FULL_MASK, v, 2);
    v += __shfl_down_sync(FULL_MASK, v, 1);
    return v;
}

__device__ __forceinline__ float _warp_sum16(float v) {
    v += __shfl_down_sync(FULL_MASK, v, 8);
    v += __shfl_down_sync(FULL_MASK, v, 4);
    v += __shfl_down_sync(FULL_MASK, v, 2);
    v += __shfl_down_sync(FULL_MASK, v, 1);
    return v;
}

}  // namespace
"""


def _f32(val: float) -> str:
    """Format a Python float as an exact C++ float32 literal."""
    s = f"{float(val):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _subset_u64_mask(subset: tuple[int, ...], total: int) -> int:
    if not subset:
        return (1 << total) - 1
    mask = 0
    for idx in subset:
        mask |= 1 << idx
    return mask


def _emit_obs_noise_clip_scale_cuda(
    var: str,
    term: ObsTermIR,
    env_u32: str,
    col_u32: str,
    step_u32: str,
    indent: str,
) -> list[str]:
    """Emit inline CUDA C++ noise, clip, and scalar scale transforms for one obs value."""
    out: list[str] = []
    n = term.noise
    if n.dist == "uniform":
        out.append(
            f"{indent}float _nv = _prng_uniform(SEED_U32, {step_u32}, {env_u32}, "
            f"{n.channel_offset}u + static_cast<uint32_t>({col_u32}), {_f32(n.param0)}, {_f32(n.param1)});"
        )
        if n.operation == "add":
            out.append(f"{indent}{var} += _nv;")
        elif n.operation == "scale":
            out.append(f"{indent}{var} *= _nv;")
        else:
            out.append(f"{indent}{var} = _nv;")
    elif n.dist == "gaussian":
        out.append(
            f"{indent}float _nv = _prng_normal(SEED_U32, {step_u32}, {env_u32}, "
            f"{n.channel_offset}u + static_cast<uint32_t>({col_u32}), {_f32(n.param0)}, {_f32(n.param1)});"
        )
        if n.operation == "add":
            out.append(f"{indent}{var} += _nv;")
        elif n.operation == "scale":
            out.append(f"{indent}{var} *= _nv;")
        else:
            out.append(f"{indent}{var} = _nv;")
    if term.clip is not None:
        out.append(
            f"{indent}{var} = fminf(fmaxf({var}, {_f32(term.clip[0])}), {_f32(term.clip[1])});"
        )
    if term.scale_scalar is not None:
        out.append(f"{indent}{var} *= {_f32(term.scale_scalar)};")
    return out


def _emit_obs_store_cuda(
    group_key: str,
    col_expr: str,
    val_expr: str,
    *,
    write_next: bool,
    indent: str,
) -> list[str]:
    out: list[str] = []
    if group_key == "obs":
        if write_next:
            out.append(f"{indent}next_actor_ptr[e * ACTOR_DIM + ({col_expr})] = {val_expr};")
        out.append(f"{indent}obs_actor_ptr[e * ACTOR_DIM + ({col_expr})] = {val_expr};")
    else:
        if write_next:
            out.append(f"{indent}next_critic_ptr[e * CRITIC_DIM + ({col_expr})] = {val_expr};")
        out.append(f"{indent}obs_critic_ptr[e * CRITIC_DIM + ({col_expr})] = {val_expr};")
    out.append(f"{indent}lane_ok = lane_ok && _is_finite_f32({val_expr});")
    return out


def synthesize_cuda_sources(
    ir: TaskIR,
    reset_plan: ResetPlan,
    *,
    seed: int,
    tracked_body_root_ids: tuple[int, ...] = (),
    warps_per_block: int = 4,
) -> SynthesizedCudaSources:
    """Synthesize complete CUDA C++ megakernels + PyBind11 launchers from ``TaskIR``."""
    nj = ir.sim_state.num_joints
    qpos_start = ir.sim_state.qpos_start if ir.sim_state.qpos_start is not None else 0
    qvel_start = ir.sim_state.qvel_start if ir.sim_state.qvel_start is not None else 0
    mref = ir.motion_ref
    has_motion = mref is not None
    nb = mref.num_bodies if mref is not None else max(1, len(ir.sim_state.tracked_body_names))
    anchor_idx = mref.anchor_body_idx if mref is not None else 0
    has_jdb = bool(mref.has_joint_default_bias) if mref is not None else False
    use_dk = ir.sim_state.use_direct_kinematics
    act_dim = ir.total_action_dim
    actor_dim = ir.actor_obs_dim
    critic_dim = ir.critic_obs_dim
    seed_u32 = int(seed) & 0x7FFFFFFF
    scale_dt = ir.step_dt if ir.scale_rewards_by_dt else 1.0
    block_threads = warps_per_block * 32

    sensor_widths = ir.sim_state.sensor_widths
    sensor_offsets: list[int] = []
    total_sensor_w = 0
    for w in sensor_widths:
        sensor_offsets.append(total_sensor_w)
        total_sensor_w += w

    # Group obs terms by category so we emit direct-from-register stores
    obs_terms_all: list[tuple[str, ObsTermIR]] = [
        (g.output_key, t) for g in ir.obs_groups for t in g.terms
    ]

    # Compile-time body IDs / root IDs for direct kinematics
    body_ids_tuple = ir.sim_state.tracked_body_ids
    all_roots_same = (
        use_dk and len(tracked_body_root_ids) == nb and len(set(tracked_body_root_ids)) == 1
    )
    common_root_id = tracked_body_root_ids[0] if all_roots_same else -1

    lines: list[str] = [
        "// Auto-synthesized Route C CUDA C++ MDP megakernels (target arch via detect_sm_arch()).",
        _CUDA_DEVICE_PREAMBLE.strip(),
        "",
        f"static constexpr uint32_t SEED_U32 = {seed_u32}u;",
        f"static constexpr int WARPS_PER_BLOCK = {warps_per_block};",
        f"[[maybe_unused]] static constexpr int BLOCK_THREADS = {block_threads};",
        f"static constexpr int NB_TRK = {nb};",
        f"static constexpr int NJ = {nj};",
        f"static constexpr int ACT_DIM = {act_dim};",
        f"static constexpr int ACTOR_DIM = {actor_dim};",
        f"static constexpr int CRITIC_DIM = {critic_dim};",
        f"static constexpr int QPOS_START = {qpos_start};",
        f"static constexpr int QVEL_START = {qvel_start};",
        f"static constexpr int ANCHOR_IDX = {anchor_idx};",
        f"[[maybe_unused]] static constexpr int TOTAL_SENSOR_W = {total_sensor_w};",
    ]
    if use_dk and len(body_ids_tuple) == nb:
        bid_init = ", ".join(str(x) for x in body_ids_tuple)
        lines.append(f"__constant__ int kBodyIds[NB_TRK] = {{{bid_init}}};")
        if not all_roots_same and len(tracked_body_root_ids) == nb:
            rid_init = ", ".join(str(x) for x in tracked_body_root_ids)
            lines.append(f"__constant__ int kRootIds[NB_TRK] = {{{rid_init}}};")
    if has_motion and reset_plan.eligible:
        for idx_eb, eb_spec in enumerate(reset_plan.encoder_bias):
            if not eb_spec.full_width_natural:
                jlist = ", ".join(str(x) for x in eb_spec.joint_ids)
                lines.append(
                    f"__constant__ int kEbIds_{idx_eb}[{len(eb_spec.joint_ids)}] = {{{jlist}}};"
                )
        for idx_gf, gf_spec in enumerate(reset_plan.geom_friction):
            gids = gf_spec.backend_geom_ids
            gid_init = ", ".join(str(x) for x in gids)
            lines.append(f"__constant__ int kFgIds_{idx_gf}[{len(gids)}] = {{{gid_init}}};")
            for ax_i in range(len(gf_spec.axes)):
                if gf_spec.shared_random:
                    for grp_i, (_, _, grp_idxs) in enumerate(gf_spec.shared_groups[ax_i]):
                        if len(grp_idxs) != len(gids):
                            gidx_init = ", ".join(str(gids[idx]) for idx in grp_idxs)
                            lines.append(
                                f"__constant__ int kFgGrp_{idx_gf}_{ax_i}_{grp_i}[{len(grp_idxs)}] = {{{gidx_init}}};"
                            )
                else:
                    lo_init = ", ".join(_f32(gf_spec.bounds_lo[k][ax_i]) for k in range(len(gids)))
                    hi_init = ", ".join(_f32(gf_spec.bounds_hi[k][ax_i]) for k in range(len(gids)))
                    lines.append(
                        f"__constant__ float kFgLo_{idx_gf}_{ax_i}[{len(gids)}] = {{{lo_init}}};"
                    )
                    lines.append(
                        f"__constant__ float kFgHi_{idx_gf}_{ax_i}[{len(gids)}] = {{{hi_init}}};"
                    )
    lines.append("")

    # ==================================================================
    # KERNEL 1: cuda_action_process_kernel (0_pre_action, 1 warp/env)
    # ==================================================================
    act = ir.actions[0]
    lines.extend(
        [
            f"__global__ __launch_bounds__({block_threads}, 4)",
            "void cuda_action_process_kernel(",
            "    const float* __restrict__ action_ptr,",
            "    float* __restrict__ prev_prev_ptr,",
            "    float* __restrict__ prev_ptr,",
            "    float* __restrict__ cur_ptr,",
            "    float* __restrict__ term_raw_ptr,",
            "    float* __restrict__ term_prev_raw_ptr,",
            "    float* __restrict__ term_proc_ptr,",
            "    const float* __restrict__ offset_ptr,",
            "    const float* __restrict__ scale_ptr,",
            "    const float* __restrict__ clip_ptr,",
            "    const float* __restrict__ encoder_bias_ptr,",
            "    const float* __restrict__ jdb_ptr,",
            "    float* __restrict__ ctrl_ptr,",
            "    uint8_t* __restrict__ finite_ok_ptr,",
            "    int N",
            ") {",
            "    const int warp_id = threadIdx.x >> 5;",
            "    const int lane = threadIdx.x & 31;",
            "    const int e = blockIdx.x * WARPS_PER_BLOCK + warp_id;",
            "    if (e >= N) return;",
            "    bool lane_ok = true;",
            "    const int base = e * ACT_DIM;",
            "    #pragma unroll",
            "    for (int d = lane; d < ACT_DIM; d += 32) {",
            "        const int off = base + d;",
            "        const float a = action_ptr[off];",
            "        lane_ok = lane_ok && _is_finite_f32(a);",
            "        const float p = prev_ptr[off];",
            "        const float c = cur_ptr[off];",
            "        prev_prev_ptr[off] = p;",
            "        prev_ptr[off] = c;",
            "        cur_ptr[off] = a;",
        ]
    )
    if act.kind == "motion_joint_position":
        lines.append("        const float old_raw = term_raw_ptr[off];")
        lines.append("        term_prev_raw_ptr[off] = old_raw;")
        lines.append("        term_raw_ptr[off] = a;")
        src_expr = "old_raw" if act.simulate_action_latency else "a"
    else:
        lines.append("        term_raw_ptr[off] = a;")
        src_expr = "a"
    scale_expr = _f32(act.scale_scalar) if act.scale_is_scalar else "__ldg(scale_ptr + d)"
    lines.append(f"        float proc = fmaf({src_expr}, {scale_expr}, __ldg(offset_ptr + d));")
    if act.has_clip:
        lines.append(
            "        proc = fminf(fmaxf(proc, __ldg(clip_ptr + d * 2)), __ldg(clip_ptr + d * 2 + 1));"
        )
    lines.append("        term_proc_ptr[off] = proc;")
    lines.append("        const float eb = encoder_bias_ptr[off];")
    if act.has_joint_default_bias:
        lines.append("        const float ctrl = proc + (jdb_ptr[off] - eb);")
    else:
        lines.append("        const float ctrl = proc - eb;")
    lines.extend(
        [
            "        ctrl_ptr[off] = ctrl;",
            "        lane_ok = lane_ok && _is_finite_f32(ctrl);",
            "    }",
            "    if (!__all_sync(FULL_MASK, lane_ok)) {",
            "        if (lane == 0) *finite_ok_ptr = 0u;",
            "    }",
            "}",
            "",
        ]
    )

    # ==================================================================
    # KERNEL 2: cuda_post_step_mega_kernel (fuses 3_term_rew + 4_cmd_obs!)
    # ==================================================================
    active_rews = ir.active_rewards()
    rew_kinds_set = {r.kind for r in active_rews}
    term_kinds_set = {t.kind for t in ir.terminations}
    use_adaptive_fail = has_motion and (
        reset_plan.sampling_mode == "adaptive"
        if reset_plan.eligible
        else (mref is not None and mref.sampling_mode == "adaptive")
    )
    warp_body_sum = "_warp_sum16" if nb <= 16 else "_warp_sum32"
    warp_joint_sum = "_warp_sum32"

    # Helper to emit direct body read for a single lane b (where b < NB_TRK)
    def _emit_lane_body_read(
        b_var: str,
        indent: str,
        *,
        load_vel: bool,
        store_rb: bool,
    ) -> list[str]:
        out: list[str] = []
        if use_dk:
            if len(body_ids_tuple) == nb:
                out.append(f"{indent}const int _bid = kBodyIds[{b_var}];")
            else:
                out.append(
                    f"{indent}const int _bid = static_cast<int>(__ldg(body_ids_ptr + {b_var}));"
                )
            out.append(f"{indent}const int _b3 = (e * NB_ALL + _bid) * 3;")
            out.append(f"{indent}const int _b4_idx = e * NB_ALL + _bid;")
            out.append(f"{indent}rb_px = xpos_ptr[_b3 + 0];")
            out.append(f"{indent}rb_py = xpos_ptr[_b3 + 1];")
            out.append(f"{indent}rb_pz = xpos_ptr[_b3 + 2];")
            out.append(f"{indent}const float4 _q4 = _load_f4(xquat_ptr, _b4_idx);")
            out.append(f"{indent}rb_qw = _q4.x; rb_qx = _q4.y; rb_qy = _q4.z; rb_qz = _q4.w;")
            if load_vel:
                out.append(f"{indent}const int _b6 = (e * NB_ALL + _bid) * 6;")
                out.append(f"{indent}rb_wx = cvel_ptr[_b6 + 0];")
                out.append(f"{indent}rb_wy = cvel_ptr[_b6 + 1];")
                out.append(f"{indent}rb_wz = cvel_ptr[_b6 + 2];")
                out.append(f"{indent}const float _clx = cvel_ptr[_b6 + 3];")
                out.append(f"{indent}const float _cly = cvel_ptr[_b6 + 4];")
                out.append(f"{indent}const float _clz = cvel_ptr[_b6 + 5];")
                if all_roots_same:
                    out.append(f"{indent}const float _ox = rb_px - scom_x;")
                    out.append(f"{indent}const float _oy = rb_py - scom_y;")
                    out.append(f"{indent}const float _oz = rb_pz - scom_z;")
                else:
                    if len(tracked_body_root_ids) == nb:
                        out.append(f"{indent}const int _rid = kRootIds[{b_var}];")
                    else:
                        out.append(
                            f"{indent}const int _rid = static_cast<int>(__ldg(body_root_ids_ptr + {b_var}));"
                        )
                    out.append(f"{indent}const int _r3 = (e * NB_ALL + _rid) * 3;")
                    out.append(f"{indent}const float _ox = rb_px - subtree_com_ptr[_r3 + 0];")
                    out.append(f"{indent}const float _oy = rb_py - subtree_com_ptr[_r3 + 1];")
                    out.append(f"{indent}const float _oz = rb_pz - subtree_com_ptr[_r3 + 2];")
                out.append(f"{indent}rb_vx = _clx - (_oy * rb_wz - _oz * rb_wy);")
                out.append(f"{indent}rb_vy = _cly - (_oz * rb_wx - _ox * rb_wz);")
                out.append(f"{indent}rb_vz = _clz - (_ox * rb_wy - _oy * rb_wx);")
        else:
            out.append(f"{indent}const int _b3 = (e * NB_TRK + {b_var}) * 3;")
            out.append(f"{indent}const int _b4_idx = e * NB_TRK + {b_var};")
            out.append(f"{indent}rb_px = in_bpos_ptr[_b3 + 0];")
            out.append(f"{indent}rb_py = in_bpos_ptr[_b3 + 1];")
            out.append(f"{indent}rb_pz = in_bpos_ptr[_b3 + 2];")
            out.append(f"{indent}const float4 _q4 = _load_f4(in_bquat_ptr, _b4_idx);")
            out.append(f"{indent}rb_qw = _q4.x; rb_qx = _q4.y; rb_qy = _q4.z; rb_qz = _q4.w;")
            if load_vel:
                out.append(f"{indent}rb_vx = in_blin_ptr[_b3 + 0];")
                out.append(f"{indent}rb_vy = in_blin_ptr[_b3 + 1];")
                out.append(f"{indent}rb_vz = in_blin_ptr[_b3 + 2];")
                out.append(f"{indent}rb_wx = in_bang_ptr[_b3 + 0];")
                out.append(f"{indent}rb_wy = in_bang_ptr[_b3 + 1];")
                out.append(f"{indent}rb_wz = in_bang_ptr[_b3 + 2];")
        if store_rb:
            out.append(f"{indent}const int _so3 = (e * NB_TRK + {b_var}) * 3;")
            out.append(f"{indent}const int _so4_idx = e * NB_TRK + {b_var};")
            out.append(f"{indent}rb_pos_out_ptr[_so3 + 0] = rb_px;")
            out.append(f"{indent}rb_pos_out_ptr[_so3 + 1] = rb_py;")
            out.append(f"{indent}rb_pos_out_ptr[_so3 + 2] = rb_pz;")
            out.append(
                f"{indent}_store_f4(rb_quat_out_ptr, _so4_idx, make_float4(rb_qw, rb_qx, rb_qy, rb_qz));"
            )
            if load_vel:
                out.append(f"{indent}rb_lin_out_ptr[_so3 + 0] = rb_vx;")
                out.append(f"{indent}rb_lin_out_ptr[_so3 + 1] = rb_vy;")
                out.append(f"{indent}rb_lin_out_ptr[_so3 + 2] = rb_vz;")
                out.append(f"{indent}rb_ang_out_ptr[_so3 + 0] = rb_wx;")
                out.append(f"{indent}rb_ang_out_ptr[_so3 + 1] = rb_wy;")
                out.append(f"{indent}rb_ang_out_ptr[_so3 + 2] = rb_wz;")
        return out

    lines.extend(
        [
            f"__global__ __launch_bounds__({block_threads}, 4)",
            "void cuda_post_step_mega_kernel(",
            "    const float* __restrict__ qpos_ptr,",
            "    const float* __restrict__ qvel_ptr,",
            "    int qpos_stride, int qvel_stride,",
            "    const float* __restrict__ xpos_ptr,",
            "    const float* __restrict__ xquat_ptr,",
            "    const float* __restrict__ cvel_ptr,",
            "    const float* __restrict__ subtree_com_ptr,",
            "    const int64_t* __restrict__ body_ids_ptr,",
            "    const int64_t* __restrict__ body_root_ids_ptr,",
            "    const float* __restrict__ in_bpos_ptr,",
            "    const float* __restrict__ in_bquat_ptr,",
            "    const float* __restrict__ in_blin_ptr,",
            "    const float* __restrict__ in_bang_ptr,",
            "    const float* __restrict__ sensors_ptr, int sensor_stride,",
            "    int64_t* __restrict__ ep_len_ptr,",
            "    int64_t* __restrict__ steps_ptr,",
            "    uint8_t* __restrict__ term_out_ptr,",
            "    uint8_t* __restrict__ trunc_out_ptr,",
            "    uint8_t* __restrict__ done_out_ptr,",
            "    float* __restrict__ rew_out_ptr,",
            "    float* __restrict__ step_rew_ptr,",
            "    uint8_t* __restrict__ finite_ok_ptr,",
            "    const float* __restrict__ cur_act_ptr,",
            "    const float* __restrict__ prev_act_ptr,",
            "    const float* __restrict__ prev_prev_act_ptr,",
            "    const float* __restrict__ def_jpos_ptr,",
            "    const float* __restrict__ def_jvel_ptr,",
            "    const float* __restrict__ soft_lim_ptr,",
            "    const float* __restrict__ encoder_bias_ptr,",
            "    const float* __restrict__ jdb_ptr,",
            "    const float* __restrict__ rew_weights_ptr,",
            "    const float* __restrict__ pose_weights_ptr,",
            "    const float* __restrict__ env_origins_ptr,",
            "    const int64_t* __restrict__ step_ctr_ptr,",
            "    float* __restrict__ next_actor_ptr,",
            "    float* __restrict__ next_critic_ptr,",
            "    float* __restrict__ obs_actor_ptr,",
            "    float* __restrict__ obs_critic_ptr,",
            "    const float* __restrict__ m_feat_ptr, int m_feat_stride,",
            "    const int32_t* __restrict__ m_fclip_ptr,",
            "    int32_t* __restrict__ m_tsteps_ptr,",
            "    int32_t* __restrict__ m_cclip_ptr,",
            "    float* __restrict__ m_jpos_ptr,",
            "    float* __restrict__ m_jvel_ptr,",
            "    float* __restrict__ m_bpos_loc_ptr,",
            "    float* __restrict__ m_bpos_w_ptr,",
            "    float* __restrict__ m_bquat_w_ptr,",
            "    float* __restrict__ m_blin_w_ptr,",
            "    float* __restrict__ m_bang_w_ptr,",
            "    float* __restrict__ m_cmd_ptr,",
            "    float* __restrict__ rb_pos_out_ptr,",
            "    float* __restrict__ rb_quat_out_ptr,",
            "    float* __restrict__ rb_lin_out_ptr,",
            "    float* __restrict__ rb_ang_out_ptr,",
            "    float* __restrict__ m_bpos_rel_ptr,",
            "    float* __restrict__ m_bquat_rel_ptr,",
            "    float* __restrict__ m_apos_b_ptr,",
            "    float* __restrict__ m_aori_b_ptr,",
            "    float* __restrict__ m_rbpos_b_ptr,",
            "    float* __restrict__ m_rbori_b_ptr,",
            "    int32_t* __restrict__ fail_counts_ptr,",
            "    int32_t* __restrict__ any_term_flag_ptr,",
            "    const float* __restrict__ vel_cmd_ptr,",
            "    float* __restrict__ gait_phase_ptr,",
            "    int N, int NB_ALL, int num_frames, int bin_count",
            ") {",
            "    const int warp_id = threadIdx.x >> 5;",
            "    const int lane = threadIdx.x & 31;",
            "    const int e = blockIdx.x * WARPS_PER_BLOCK + warp_id;",
            "    if (e >= N) return;",
            "    const uint32_t eu = static_cast<uint32_t>(e);",
            "    const uint32_t step_u32 = static_cast<uint32_t>(*step_ctr_ptr);",
            "    bool lane_ok = true;",
        ]
    )

    if ir.gait_phase is not None:
        lines.extend(
            [
                "    float gp0 = 0.0f, gp1 = 0.0f;",
                "    if (lane == 0) {",
                f"        gp0 = gait_phase_ptr[e * 2 + 0] + {_f32(ir.gait_phase.delta)};",
                f"        gp1 = gait_phase_ptr[e * 2 + 1] + {_f32(ir.gait_phase.delta)};",
                "        constexpr float two_pi = 6.283185307179586f;",
                "        gp0 -= floorf(gp0 / two_pi) * two_pi;",
                "        gp1 -= floorf(gp1 / two_pi) * two_pi;",
                "        gait_phase_ptr[e * 2 + 0] = gp0;",
                "        gait_phase_ptr[e * 2 + 1] = gp1;",
                "    }",
            ]
        )

    # Phase A: Body kinematics + body rewards & terminations (warp-cooperative!)
    if has_motion:
        assert mref is not None
        if all_roots_same:
            lines.extend(
                [
                    "    float scom_x = 0.0f, scom_y = 0.0f, scom_z = 0.0f;",
                    "    if (lane == 0) {",
                    f"        const int _r3 = (e * NB_ALL + {common_root_id}) * 3;",
                    "        scom_x = subtree_com_ptr[_r3 + 0];",
                    "        scom_y = subtree_com_ptr[_r3 + 1];",
                    "        scom_z = subtree_com_ptr[_r3 + 2];",
                    "    }",
                    "    scom_x = __shfl_sync(FULL_MASK, scom_x, 0);",
                    "    scom_y = __shfl_sync(FULL_MASK, scom_y, 0);",
                    "    scom_z = __shfl_sync(FULL_MASK, scom_z, 0);",
                ]
            )

        # Keep robot body pose in registers if NB_TRK <= 32 (true for G1: NB=14!)
        if nb <= 32:
            lines.extend(
                [
                    "    float rb_px = 0.0f, rb_py = 0.0f, rb_pz = 0.0f;",
                    "    float rb_qw = 1.0f, rb_qx = 0.0f, rb_qy = 0.0f, rb_qz = 0.0f;",
                    "    float bpos_sq = 0.0f, bori_sq = 0.0f, blin_sq = 0.0f, bang_sq = 0.0f;",
                    "    float dpz_rel = 0.0f;",
                    "    float anchor_pos_sq = 0.0f, anchor_dz = 0.0f;",
                    "    float anchor_ori_sq = 0.0f, anchor_ori_zdiff = 0.0f;",
                    "    if (lane < NB_TRK) {",
                    "        float rb_vx, rb_vy, rb_vz, rb_wx, rb_wy, rb_wz;",
                ]
            )
            lines.extend(
                _emit_lane_body_read(
                    "lane", "        ", load_vel=True, store_rb=(not ir.lazy_metrics)
                )
            )
            lines.extend(
                [
                    "        const int _o3 = (e * NB_TRK + lane) * 3;",
                    "        const int _o4_idx = e * NB_TRK + lane;",
                    "        // OLD relative body pos/ori errors",
                    "        const float _dpx = m_bpos_rel_ptr[_o3 + 0] - rb_px;",
                    "        const float _dpy = m_bpos_rel_ptr[_o3 + 1] - rb_py;",
                    "        dpz_rel = m_bpos_rel_ptr[_o3 + 2] - rb_pz;",
                    "        bpos_sq = _dpx * _dpx + _dpy * _dpy + dpz_rel * dpz_rel;",
                    "        const float4 _rq = _load_f4(m_bquat_rel_ptr, _o4_idx);",
                    "        bori_sq = _qerr_sq(_rq.x, _rq.y, _rq.z, _rq.w, rb_qw, rb_qx, rb_qy, rb_qz);",
                    "        // OLD global body lin/ang vel errors",
                    "        const float _dvx = m_blin_w_ptr[_o3 + 0] - rb_vx;",
                    "        const float _dvy = m_blin_w_ptr[_o3 + 1] - rb_vy;",
                    "        const float _dvz = m_blin_w_ptr[_o3 + 2] - rb_vz;",
                    "        blin_sq = _dvx * _dvx + _dvy * _dvy + _dvz * _dvz;",
                    "        const float _dwx = m_bang_w_ptr[_o3 + 0] - rb_wx;",
                    "        const float _dwy = m_bang_w_ptr[_o3 + 1] - rb_wy;",
                    "        const float _dwz = m_bang_w_ptr[_o3 + 2] - rb_wz;",
                    "        bang_sq = _dwx * _dwx + _dwy * _dwy + _dwz * _dwz;",
                    "        if (lane == ANCHOR_IDX) {",
                    "            const float _adx = m_bpos_w_ptr[_o3 + 0] - rb_px;",
                    "            const float _ady = m_bpos_w_ptr[_o3 + 1] - rb_py;",
                    "            const float _adz = m_bpos_w_ptr[_o3 + 2] - rb_pz;",
                    "            anchor_pos_sq = _adx * _adx + _ady * _ady + _adz * _adz;",
                    "            anchor_dz = fabsf(_adz);",
                    "            const float4 _mq = _load_f4(m_bquat_w_ptr, _o4_idx);",
                    "            anchor_ori_sq = _qerr_sq(_mq.x, _mq.y, _mq.z, _mq.w, rb_qw, rb_qx, rb_qy, rb_qz);",
                    "            const float _mz = 2.0f * (_mq.y * _mq.y + _mq.z * _mq.z) - 1.0f;",
                    "            const float _rz = 2.0f * (rb_qx * rb_qx + rb_qy * rb_qy) - 1.0f;",
                    "            anchor_ori_zdiff = fabsf(_mz - _rz);",
                    "        }",
                    "    }",
                    "    anchor_pos_sq = __shfl_sync(FULL_MASK, anchor_pos_sq, ANCHOR_IDX);",
                    "    anchor_dz = __shfl_sync(FULL_MASK, anchor_dz, ANCHOR_IDX);",
                    "    anchor_ori_sq = __shfl_sync(FULL_MASK, anchor_ori_sq, ANCHOR_IDX);",
                    "    anchor_ori_zdiff = __shfl_sync(FULL_MASK, anchor_ori_zdiff, ANCHOR_IDX);",
                ]
            )
            # Reduce each active body reward term honoring exact body_subset bitmask (P0-5!)
            for idx_r, r in enumerate(active_rews):
                if r.kind in (
                    "motion_rel_body_pos_exp",
                    "motion_rel_body_ori_exp",
                    "motion_global_body_lin_vel_exp",
                    "motion_global_body_ang_vel_exp",
                ):
                    src_var = {
                        "motion_rel_body_pos_exp": "bpos_sq",
                        "motion_rel_body_ori_exp": "bori_sq",
                        "motion_global_body_lin_vel_exp": "blin_sq",
                        "motion_global_body_ang_vel_exp": "bang_sq",
                    }[r.kind]
                    mask_u32 = _subset_u64_mask(r.body_subset, nb)
                    if mask_u32 == (1 << nb) - 1:
                        lines.append(
                            f"    const float rew_acc_{idx_r} = {warp_body_sum}({src_var});"
                        )
                    else:
                        lines.append(
                            f"    const float rew_acc_{idx_r} = {warp_body_sum}("
                            f"(((0x{mask_u32:X}u >> lane) & 1u) != 0u) ? {src_var} : 0.0f);"
                        )
                elif r.kind == "undesired_body_contacts":
                    mask_u32 = _subset_u64_mask(r.body_subset, nb)
                    thresh = _f32(float(r.params["threshold"]))
                    lines.append(
                        f"    const float rew_acc_{idx_r} = static_cast<float>(__popc(__ballot_sync("
                        f"FULL_MASK, (lane < NB_TRK) && (((0x{mask_u32:X}u >> lane) & 1u) != 0u) && (rb_pz < {thresh}))));"
                    )
            for idx_t, t in enumerate(ir.terminations):
                if t.kind == "bad_motion_body_pos_z":
                    mask_u32 = _subset_u64_mask(t.body_subset, nb)
                    thresh = _f32(float(t.params["threshold"]))
                    lines.append(
                        f"    const int term_bz_{idx_t} = __any_sync(FULL_MASK, "
                        f"(lane < NB_TRK) && (((0x{mask_u32:X}u >> lane) & 1u) != 0u) && (fabsf(dpz_rel) > {thresh})) ? 1 : 0;"
                    )
        else:
            # General loop for 32 < NB_TRK <= 64
            lines.extend(
                [
                    "    float anchor_pos_sq = 0.0f, anchor_dz = 0.0f;",
                    "    float anchor_ori_sq = 0.0f, anchor_ori_zdiff = 0.0f;",
                ]
            )
            for idx_r, r in enumerate(active_rews):
                if r.kind in (
                    "motion_rel_body_pos_exp",
                    "motion_rel_body_ori_exp",
                    "motion_global_body_lin_vel_exp",
                    "motion_global_body_ang_vel_exp",
                    "undesired_body_contacts",
                ):
                    lines.append(f"    float rew_acc_{idx_r} = 0.0f;")
            for idx_t, t in enumerate(ir.terminations):
                if t.kind == "bad_motion_body_pos_z":
                    lines.append(f"    int term_bz_{idx_t} = 0;")
            lines.extend(
                [
                    "    for (int b = lane; b < NB_TRK; b += 32) {",
                    "        float rb_px, rb_py, rb_pz, rb_qw, rb_qx, rb_qy, rb_qz;",
                    "        float rb_vx, rb_vy, rb_vz, rb_wx, rb_wy, rb_wz;",
                ]
            )
            lines.extend(_emit_lane_body_read("b", "        ", load_vel=True, store_rb=True))
            lines.extend(
                [
                    "        const int _o3 = (e * NB_TRK + b) * 3;",
                    "        const int _o4_idx = e * NB_TRK + b;",
                    "        const float _dpx = m_bpos_rel_ptr[_o3 + 0] - rb_px;",
                    "        const float _dpy = m_bpos_rel_ptr[_o3 + 1] - rb_py;",
                    "        const float _dpz = m_bpos_rel_ptr[_o3 + 2] - rb_pz;",
                    "        const float _bpos_sq = _dpx * _dpx + _dpy * _dpy + _dpz * _dpz;",
                    "        const float4 _rq = _load_f4(m_bquat_rel_ptr, _o4_idx);",
                    "        const float _bori_sq = _qerr_sq(_rq.x, _rq.y, _rq.z, _rq.w, rb_qw, rb_qx, rb_qy, rb_qz);",
                    "        const float _dvx = m_blin_w_ptr[_o3 + 0] - rb_vx;",
                    "        const float _dvy = m_blin_w_ptr[_o3 + 1] - rb_vy;",
                    "        const float _dvz = m_blin_w_ptr[_o3 + 2] - rb_vz;",
                    "        const float _blin_sq = _dvx * _dvx + _dvy * _dvy + _dvz * _dvz;",
                    "        const float _dwx = m_bang_w_ptr[_o3 + 0] - rb_wx;",
                    "        const float _dwy = m_bang_w_ptr[_o3 + 1] - rb_wy;",
                    "        const float _dwz = m_bang_w_ptr[_o3 + 2] - rb_wz;",
                    "        const float _bang_sq = _dwx * _dwx + _dwy * _dwy + _dwz * _dwz;",
                ]
            )
            for idx_r, r in enumerate(active_rews):
                if r.kind in (
                    "motion_rel_body_pos_exp",
                    "motion_rel_body_ori_exp",
                    "motion_global_body_lin_vel_exp",
                    "motion_global_body_ang_vel_exp",
                ):
                    src_var = {
                        "motion_rel_body_pos_exp": "_bpos_sq",
                        "motion_rel_body_ori_exp": "_bori_sq",
                        "motion_global_body_lin_vel_exp": "_blin_sq",
                        "motion_global_body_ang_vel_exp": "_bang_sq",
                    }[r.kind]
                    mask_u64 = _subset_u64_mask(r.body_subset, nb)
                    lines.append(
                        f"        if (((0x{mask_u64:X}ULL >> b) & 1ULL) != 0ULL) rew_acc_{idx_r} += {src_var};"
                    )
                elif r.kind == "undesired_body_contacts":
                    mask_u64 = _subset_u64_mask(r.body_subset, nb)
                    thresh = _f32(float(r.params["threshold"]))
                    lines.append(
                        f"        if (((0x{mask_u64:X}ULL >> b) & 1ULL) != 0ULL && rb_pz < {thresh}) rew_acc_{idx_r} += 1.0f;"
                    )
            for idx_t, t in enumerate(ir.terminations):
                if t.kind == "bad_motion_body_pos_z":
                    mask_u64 = _subset_u64_mask(t.body_subset, nb)
                    thresh = _f32(float(t.params["threshold"]))
                    lines.append(
                        f"        if (((0x{mask_u64:X}ULL >> b) & 1ULL) != 0ULL && fabsf(_dpz) > {thresh}) term_bz_{idx_t} = 1;"
                    )
            lines.extend(
                [
                    "        if (b == ANCHOR_IDX) {",
                    "            const float _adx = m_bpos_w_ptr[_o3 + 0] - rb_px;",
                    "            const float _ady = m_bpos_w_ptr[_o3 + 1] - rb_py;",
                    "            const float _adz = m_bpos_w_ptr[_o3 + 2] - rb_pz;",
                    "            anchor_pos_sq = _adx * _adx + _ady * _ady + _adz * _adz;",
                    "            anchor_dz = fabsf(_adz);",
                    "            const float4 _mq = _load_f4(m_bquat_w_ptr, _o4_idx);",
                    "            anchor_ori_sq = _qerr_sq(_mq.x, _mq.y, _mq.z, _mq.w, rb_qw, rb_qx, rb_qy, rb_qz);",
                    "            const float _mz = 2.0f * (_mq.y * _mq.y + _mq.z * _mq.z) - 1.0f;",
                    "            const float _rz = 2.0f * (rb_qx * rb_qx + rb_qy * rb_qy) - 1.0f;",
                    "            anchor_ori_zdiff = fabsf(_mz - _rz);",
                    "        }",
                    "    }",
                ]
            )
            anchor_lane = anchor_idx & 31
            lines.extend(
                [
                    f"    anchor_pos_sq = __shfl_sync(FULL_MASK, anchor_pos_sq, {anchor_lane});",
                    f"    anchor_dz = __shfl_sync(FULL_MASK, anchor_dz, {anchor_lane});",
                    f"    anchor_ori_sq = __shfl_sync(FULL_MASK, anchor_ori_sq, {anchor_lane});",
                    f"    anchor_ori_zdiff = __shfl_sync(FULL_MASK, anchor_ori_zdiff, {anchor_lane});",
                ]
            )
            for idx_r, r in enumerate(active_rews):
                if r.kind in (
                    "motion_rel_body_pos_exp",
                    "motion_rel_body_ori_exp",
                    "motion_global_body_lin_vel_exp",
                    "motion_global_body_ang_vel_exp",
                    "undesired_body_contacts",
                ):
                    lines.append(f"    rew_acc_{idx_r} = _warp_sum32(rew_acc_{idx_r});")
            for idx_t, t in enumerate(ir.terminations):
                if t.kind == "bad_motion_body_pos_z":
                    lines.append(
                        f"    term_bz_{idx_t} = __any_sync(FULL_MASK, term_bz_{idx_t}) ? 1 : 0;"
                    )
    else:
        if "g1_base_height_below_min" in term_kinds_set or "base_height_l2" in rew_kinds_set:
            lines.append("    float root_pz = 0.0f;")
            lines.append("    if (lane == 0) {")
            if use_dk:
                if len(body_ids_tuple) >= 1:
                    lines.append(
                        f"        root_pz = xpos_ptr[(e * NB_ALL + {body_ids_tuple[0]}) * 3 + 2];"
                    )
                else:
                    lines.append("        const int _bid = static_cast<int>(__ldg(body_ids_ptr));")
                    lines.append("        root_pz = xpos_ptr[(e * NB_ALL + _bid) * 3 + 2];")
            else:
                lines.append("        root_pz = in_bpos_ptr[(e * NB_TRK) * 3 + 2];")
            lines.append("    }")

    # Phase B: Joint & action loads + reductions (keep jp, jv, def_jp, ca in regs when NJ <= 32!)
    need_joint_obs = any(
        t.kind
        in (
            "motion_joint_pos_rel",
            "motion_joint_pos_rel_biased",
            "joint_pos_rel",
            "joint_vel_rel",
            "last_action",
        )
        for _, t in obs_terms_all
    )
    need_joint_rew = bool(
        rew_kinds_set
        & {
            "action_rate_l2",
            "action_acc_l2",
            "motion_joint_pos_limits",
            "joint_pos_limits",
            "joint_vel_l2",
            "motion_joint_pos_exp",
            "motion_joint_vel_exp",
            "weighted_pose",
        }
    )

    if nj <= 32 and (need_joint_obs or need_joint_rew):
        lines.extend(
            [
                "    float reg_jp = 0.0f, reg_jv = 0.0f, reg_def_jp = 0.0f, reg_ca = 0.0f;",
                "    if (lane < NJ) {",
                "        reg_jp = qpos_ptr[e * qpos_stride + QPOS_START + lane];",
                "        reg_jv = qvel_ptr[e * qvel_stride + QVEL_START + lane];",
                "        reg_def_jp = __ldg(def_jpos_ptr + lane);",
                "        reg_ca = cur_act_ptr[e * ACT_DIM + lane];",
                "    }",
            ]
        )
        for idx_r, r in enumerate(active_rews):
            if r.kind == "action_rate_l2":
                lines.extend(
                    [
                        "    float _ar_v = 0.0f;",
                        "    if (lane < ACT_DIM) {",
                        "        const float _da = reg_ca - prev_act_ptr[e * ACT_DIM + lane];",
                        "        _ar_v = _da * _da;",
                        "    }",
                        f"    const float rew_acc_{idx_r} = {warp_joint_sum}(_ar_v);",
                    ]
                )
            elif r.kind == "action_acc_l2":
                lines.extend(
                    [
                        "    float _aa_v = 0.0f;",
                        "    if (lane < ACT_DIM) {",
                        "        const float _acc = reg_ca - 2.0f * prev_act_ptr[e * ACT_DIM + lane] + prev_prev_act_ptr[e * ACT_DIM + lane];",
                        "        _aa_v = _acc * _acc;",
                        "    }",
                        f"    const float rew_acc_{idx_r} = {warp_joint_sum}(_aa_v);",
                    ]
                )
            elif r.kind in ("motion_joint_pos_limits", "joint_pos_limits"):
                jmask = _subset_u64_mask(r.joint_subset or (), nj)
                sq_expr = "_v * _v" if r.kind == "motion_joint_pos_limits" else "_v"
                lines.extend(
                    [
                        f"    float _jl_v_{idx_r} = 0.0f;",
                        f"    if (lane < NJ && (((0x{jmask:X}u >> lane) & 1u) != 0u)) {{",
                        "        const float _lo = __ldg(soft_lim_ptr + lane * 2 + 0);",
                        "        const float _hi = __ldg(soft_lim_ptr + lane * 2 + 1);",
                        "        const float _v = fmaxf(_lo - reg_jp, 0.0f) + fmaxf(reg_jp - _hi, 0.0f);",
                        f"        _jl_v_{idx_r} = {sq_expr};",
                        "    }",
                        f"    const float rew_acc_{idx_r} = {warp_joint_sum}(_jl_v_{idx_r});",
                    ]
                )
            elif r.kind == "joint_vel_l2":
                jmask = _subset_u64_mask(r.joint_subset or (), nj)
                lines.append(
                    f"    const float rew_acc_{idx_r} = {warp_joint_sum}("
                    f"(lane < NJ && (((0x{jmask:X}u >> lane) & 1u) != 0u)) ? (reg_jv * reg_jv) : 0.0f);"
                )
            elif r.kind == "motion_joint_pos_exp":
                lines.extend(
                    [
                        f"    float _mjp_v_{idx_r} = 0.0f;",
                        "    if (lane < NJ) {",
                        "        const float _dj = m_jpos_ptr[e * NJ + lane] - reg_jp;",
                        f"        _mjp_v_{idx_r} = _dj * _dj;",
                        "    }",
                        f"    const float rew_acc_{idx_r} = {warp_joint_sum}(_mjp_v_{idx_r});",
                    ]
                )
            elif r.kind == "motion_joint_vel_exp":
                lines.extend(
                    [
                        f"    float _mjv_v_{idx_r} = 0.0f;",
                        "    if (lane < NJ) {",
                        "        const float _dj = m_jvel_ptr[e * NJ + lane] - reg_jv;",
                        f"        _mjv_v_{idx_r} = _dj * _dj;",
                        "    }",
                        f"    const float rew_acc_{idx_r} = {warp_joint_sum}(_mjv_v_{idx_r});",
                    ]
                )
            elif r.kind == "weighted_pose":
                lines.extend(
                    [
                        f"    float _wp_v_{idx_r} = 0.0f;",
                        "    if (lane < NJ) {",
                        "        const float _dj = reg_jp - reg_def_jp;",
                        f"        _wp_v_{idx_r} = __ldg(pose_weights_ptr + lane) * _dj * _dj;",
                        "    }",
                        f"    const float rew_acc_{idx_r} = {warp_joint_sum}(_wp_v_{idx_r});",
                    ]
                )
    elif need_joint_rew:
        # General NJ > 32 loop for joint rewards
        for idx_r, r in enumerate(active_rews):
            if r.kind in (
                "action_rate_l2",
                "action_acc_l2",
                "motion_joint_pos_limits",
                "joint_pos_limits",
                "joint_vel_l2",
                "motion_joint_pos_exp",
                "motion_joint_vel_exp",
                "weighted_pose",
            ):
                lines.append(f"    float rew_acc_{idx_r} = 0.0f;")
        lines.append("    for (int j = lane; j < NJ; j += 32) {")
        lines.append("        const float _jp = qpos_ptr[e * qpos_stride + QPOS_START + j];")
        lines.append("        const float _jv = qvel_ptr[e * qvel_stride + QVEL_START + j];")
        lines.append("        const float _ca = cur_act_ptr[e * ACT_DIM + j];")
        for idx_r, r in enumerate(active_rews):
            if r.kind == "action_rate_l2":
                lines.append(
                    f"        {{ float _da = _ca - prev_act_ptr[e * ACT_DIM + j]; rew_acc_{idx_r} += _da * _da; }}"
                )
            elif r.kind == "action_acc_l2":
                lines.append(
                    f"        {{ float _acc = _ca - 2.0f * prev_act_ptr[e * ACT_DIM + j] + prev_prev_act_ptr[e * ACT_DIM + j]; rew_acc_{idx_r} += _acc * _acc; }}"
                )
            elif r.kind in ("motion_joint_pos_limits", "joint_pos_limits"):
                jmask = _subset_u64_mask(r.joint_subset or (), nj)
                sq = "_v * _v" if r.kind == "motion_joint_pos_limits" else "_v"
                lines.append(
                    f"        if (((0x{jmask:X}ULL >> j) & 1ULL) != 0ULL) {{ "
                    f"float _v = fmaxf(__ldg(soft_lim_ptr + j * 2) - _jp, 0.0f) + fmaxf(_jp - __ldg(soft_lim_ptr + j * 2 + 1), 0.0f); "
                    f"rew_acc_{idx_r} += {sq}; }}"
                )
            elif r.kind == "joint_vel_l2":
                jmask = _subset_u64_mask(r.joint_subset or (), nj)
                lines.append(
                    f"        if (((0x{jmask:X}ULL >> j) & 1ULL) != 0ULL) rew_acc_{idx_r} += _jv * _jv;"
                )
            elif r.kind == "motion_joint_pos_exp":
                lines.append(
                    f"        {{ float _dj = m_jpos_ptr[e * NJ + j] - _jp; rew_acc_{idx_r} += _dj * _dj; }}"
                )
            elif r.kind == "motion_joint_vel_exp":
                lines.append(
                    f"        {{ float _dj = m_jvel_ptr[e * NJ + j] - _jv; rew_acc_{idx_r} += _dj * _dj; }}"
                )
            elif r.kind == "weighted_pose":
                lines.append(
                    f"        {{ float _dj = _jp - __ldg(def_jpos_ptr + j); rew_acc_{idx_r} += __ldg(pose_weights_ptr + j) * _dj * _dj; }}"
                )
        lines.append("    }")
        for idx_r, r in enumerate(active_rews):
            if r.kind in (
                "action_rate_l2",
                "action_acc_l2",
                "motion_joint_pos_limits",
                "joint_pos_limits",
                "joint_vel_l2",
                "motion_joint_pos_exp",
                "motion_joint_vel_exp",
                "weighted_pose",
            ):
                lines.append(f"    rew_acc_{idx_r} = _warp_sum32(rew_acc_{idx_r});")

    # Phase C: Lane 0 computes terminations, reward sum, failure histogram, and next frame nf
    lines.extend(
        [
            "    int32_t nf = 0;",
            "    if (lane == 0) {",
            "        const int64_t step_v = steps_ptr[e] + 1;",
            "        steps_ptr[e] = step_v;",
            "        ep_len_ptr[e] = step_v;",
            "        int is_term = 0;",
            "        int is_trunc = 0;",
        ]
    )
    if has_motion:
        lines.append("        const int32_t old_ts = m_tsteps_ptr[e];")
        lines.append("        const int32_t cur_ce = m_cclip_ptr[e];")

    for idx_t, t in enumerate(ir.terminations):
        dst = "is_trunc" if t.is_timeout else "is_term"
        if t.kind == "time_out":
            lines.append(f"        if (step_v >= {ir.max_episode_length}) {dst} = 1;")
        elif t.kind == "motion_clip_end":
            lines.append(f"        if (old_ts >= cur_ce) {dst} = 1;")
        elif t.kind == "bad_anchor_pos_z":
            lines.append(
                f"        if (anchor_dz > {_f32(float(t.params['threshold']))}) {dst} = 1;"
            )
        elif t.kind == "bad_anchor_ori":
            lines.append(
                f"        if (anchor_ori_zdiff > {_f32(float(t.params['threshold']))}) {dst} = 1;"
            )
        elif t.kind == "bad_motion_body_pos_z":
            lines.append(f"        if (term_bz_{idx_t} != 0) {dst} = 1;")
        elif t.kind == "g1_tilt_exceeded":
            soff = sensor_offsets[t.sensor_index]
            lines.append(
                f"        {{ float _upz = fminf(fmaxf(sensors_ptr[e * sensor_stride + {soff + 2}], -1.0f), 1.0f); "
                f"if (acosf(_upz) > {_f32(float(t.params['max_tilt_rad']))}) {dst} = 1; }}"
            )
        elif t.kind == "g1_base_height_below_min":
            lines.append(
                f"        if (root_pz < {_f32(float(t.params['minimum_height']))}) {dst} = 1;"
            )

    if ir.is_finite_horizon:
        lines.append("        is_term |= is_trunc;")
        lines.append("        is_trunc = 0;")
    lines.extend(
        [
            "        const int is_done = is_term | is_trunc;",
            "        term_out_ptr[e] = static_cast<uint8_t>(is_term);",
            "        trunc_out_ptr[e] = static_cast<uint8_t>(is_trunc);",
            "        done_out_ptr[e] = static_cast<uint8_t>(is_done);",
            "        float rew = 0.0f;",
        ]
    )

    num_rew_terms = max(1, len(ir.rewards))
    for idx_r, r in enumerate(active_rews):
        raw_w_expr = (
            f"__ldg(rew_weights_ptr + {r.term_index})"
            if ir.has_dynamic_reward_weights
            else _f32(r.weight)
        )
        lines.append("        {")
        lines.append("            float _rv = 0.0f;")
        if r.kind == "motion_global_anchor_pos_exp":
            inv = _f32(1.0 / (float(r.params["std"]) ** 2))
            lines.append(f"            _rv = expf(-anchor_pos_sq * {inv});")
        elif r.kind == "motion_global_anchor_ori_exp":
            inv = _f32(1.0 / (float(r.params["std"]) ** 2))
            lines.append(f"            _rv = expf(-anchor_ori_sq * {inv});")
        elif r.kind in (
            "motion_rel_body_pos_exp",
            "motion_rel_body_ori_exp",
            "motion_global_body_lin_vel_exp",
            "motion_global_body_ang_vel_exp",
        ):
            div_n = len(r.body_subset) if r.body_subset else nb
            inv = _f32(1.0 / (div_n * float(r.params["std"]) ** 2))
            lines.append(f"            _rv = expf(-rew_acc_{idx_r} * {inv});")
        elif r.kind in ("motion_joint_pos_exp", "motion_joint_vel_exp"):
            inv = _f32(1.0 / (nj * float(r.params["std"]) ** 2))
            lines.append(f"            _rv = expf(-rew_acc_{idx_r} * {inv});")
        elif r.kind in (
            "undesired_body_contacts",
            "action_rate_l2",
            "action_acc_l2",
            "motion_joint_pos_limits",
            "joint_pos_limits",
            "joint_vel_l2",
            "weighted_pose",
        ):
            lines.append(f"            _rv = rew_acc_{idx_r};")
        elif r.kind == "track_lin_vel_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            inv = _f32(1.0 / float(r.params["sigma"]))
            lines.append(
                f"            float _dx = vel_cmd_ptr[e * 3 + 0] - sensors_ptr[e * sensor_stride + {soff}]; "
                f"float _dy = vel_cmd_ptr[e * 3 + 1] - sensors_ptr[e * sensor_stride + {soff + 1}]; "
                f"_rv = expf(-(_dx * _dx + _dy * _dy) * {inv});"
            )
        elif r.kind == "track_ang_vel_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            inv = _f32(1.0 / float(r.params["sigma"]))
            lines.append(
                f"            float _dz = vel_cmd_ptr[e * 3 + 2] - sensors_ptr[e * sensor_stride + {soff + 2}]; "
                f"_rv = expf(-(_dz * _dz) * {inv});"
            )
        elif r.kind == "ang_vel_xy_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.append(
                f"            float _x = sensors_ptr[e * sensor_stride + {soff}]; "
                f"float _y = sensors_ptr[e * sensor_stride + {soff + 1}]; "
                f"_rv = _x * _x + _y * _y;"
            )
        elif r.kind == "lin_vel_z_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.append(
                f"            float _z = sensors_ptr[e * sensor_stride + {soff + 2}]; _rv = _z * _z;"
            )
        elif r.kind == "orientation_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.append(
                f"            float _x = sensors_ptr[e * sensor_stride + {soff}]; "
                f"float _y = sensors_ptr[e * sensor_stride + {soff + 1}]; "
                f"_rv = _x * _x + _y * _y;"
            )
        elif r.kind == "base_height_l2":
            th = _f32(float(r.params["target_height"]))
            lines.append(f"            float _dh = root_pz - {th}; _rv = _dh * _dh;")
        elif r.kind == "penalty_feet_ori":
            sl = sensor_offsets[r.sensor_indices[0]]
            sr = sensor_offsets[r.sensor_indices[1]]
            lines.append(
                f"            float _l1 = sensors_ptr[e * sensor_stride + {sl + 1}]; "
                f"float _l2 = sensors_ptr[e * sensor_stride + {sl + 2}]; "
                f"float _r1 = sensors_ptr[e * sensor_stride + {sr + 1}]; "
                f"float _r2 = sensors_ptr[e * sensor_stride + {sr + 2}]; "
                f"_rv = _l1 * _l1 + _l2 * _l2 + _r1 * _r1 + _r2 * _r2;"
            )
        elif r.kind == "feet_phase":
            sl = sensor_offsets[r.sensor_indices[0]]
            sr = sensor_offsets[r.sensor_indices[1]]
            sv = sensor_offsets[r.sensor_indices[2]]
            inv = _f32(1.0 / float(r.params["sigma"]))
            sh = _f32(float(r.params["swing_height"]))
            mfs = _f32(float(r.params["min_forward_speed"]))
            lines.append(
                f"            float _lh = sensors_ptr[e * sensor_stride + {sl + 2}]; "
                f"float _rh = sensors_ptr[e * sensor_stride + {sr + 2}]; "
                f"float _fv = sensors_ptr[e * sensor_stride + {sv}]; "
                f"float _lt = _bezier_foot_h(gp0, {sh}); float _rt = _bezier_foot_h(gp1, {sh}); "
                f"float _err = (_lh - _lt) * (_lh - _lt) + (_rh - _rt) * (_rh - _rt); "
                f"float _gate = (fmaxf(_fv, 0.0f) >= {mfs}) ? 1.0f : 0.0f; "
                f"_rv = expf(-_err * {inv}) * _gate;"
            )
        elif r.kind == "alive":
            lines.append("            _rv = 1.0f;")
        elif r.kind == "is_alive":
            lines.append("            _rv = is_term ? 0.0f : 1.0f;")
        elif r.kind == "is_terminated":
            lines.append("            _rv = is_term ? 1.0f : 0.0f;")
        lines.append(f"            const float _rw_unscaled = _rv * {raw_w_expr};")
        lines.append(
            f"            step_rew_ptr[e * {num_rew_terms} + {r.term_index}] = _rw_unscaled;"
        )
        lines.append(f"            rew = fmaf(_rw_unscaled, {_f32(scale_dt)}, rew);")
        lines.append("        }")

    lines.append("        rew_out_ptr[e] = rew;")
    lines.append("        lane_ok = lane_ok && _is_finite_f32(rew);")

    if has_motion:
        if use_adaptive_fail:
            lines.extend(
                [
                    "        if (is_term != 0) {",
                    "            int32_t _bidx = static_cast<int32_t>((static_cast<int64_t>(old_ts) * bin_count) / (num_frames > 1 ? num_frames : 1));",
                    "            if (_bidx >= bin_count) _bidx = bin_count - 1;",
                    "            if (_bidx < 0) _bidx = 0;",
                    "            atomicAdd(fail_counts_ptr + _bidx, 1);",
                    "            atomicOr(any_term_flag_ptr, 1);",
                    "        }",
                ]
            )
        lines.extend(
            [
                "        const int32_t _ce = __ldg(m_fclip_ptr + old_ts);",
                "        const int32_t _act = is_done ? 0 : 1;",
                "        nf = old_ts + _act;",
                "        if (nf > _ce) nf = _ce;",
                "        m_tsteps_ptr[e] = nf;",
                "        if (_act != 0) m_cclip_ptr[e] = _ce;",
            ]
        )
    lines.append("    }")  # end if (lane == 0)

    # Phase D: Motion advance + coalesced feature gather + relative transforms + direct body obs
    if has_motion:
        j_end = nj
        v_end = nj * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        lines.extend(
            [
                "    nf = __shfl_sync(FULL_MASK, nf, 0);",
                "    const float* __restrict__ feat_row = m_feat_ptr + static_cast<int64_t>(nf) * m_feat_stride;",
                "    float ox = 0.0f, oy = 0.0f, oz = 0.0f;",
                "    if (lane == 0) {",
                "        ox = __ldg(env_origins_ptr + e * 3 + 0);",
                "        oy = __ldg(env_origins_ptr + e * 3 + 1);",
                "        oz = __ldg(env_origins_ptr + e * 3 + 2);",
                "    }",
                "    ox = __shfl_sync(FULL_MASK, ox, 0);",
                "    oy = __shfl_sync(FULL_MASK, oy, 0);",
                "    oz = __shfl_sync(FULL_MASK, oz, 0);",
            ]
        )
        # Coalesced joint motion gather + direct command obs emit!
        store_m_jpos = (not ir.lazy_metrics) or ("motion_joint_pos_exp" in rew_kinds_set)
        store_m_jvel = (not ir.lazy_metrics) or ("motion_joint_vel_exp" in rew_kinds_set)
        store_m_cmd = not ir.lazy_metrics
        lines.extend(
            [
                "    #pragma unroll",
                "    for (int j = lane; j < NJ; j += 32) {",
                "        const float _mjp = __ldg(feat_row + j);",
                f"        const float _mjv = __ldg(feat_row + {j_end} + j);",
            ]
        )
        if store_m_jpos:
            lines.append("        m_jpos_ptr[e * NJ + j] = _mjp;")
        if store_m_jvel:
            lines.append("        m_jvel_ptr[e * NJ + j] = _mjv;")
        if store_m_cmd:
            lines.append(f"        m_cmd_ptr[e * {v_end} + j] = _mjp;")
            lines.append(f"        m_cmd_ptr[e * {v_end} + {j_end} + j] = _mjv;")
        for gkey, ot in obs_terms_all:
            if (
                ot.kind == "generated_commands"
                and mref is not None
                and ot.command_name == mref.command_name
            ):
                lines.append("        {")
                lines.append("            float _v0 = _mjp;")
                lines.extend(
                    _emit_obs_noise_clip_scale_cuda(
                        "_v0", ot, "eu", "j", "step_u32", "            "
                    )
                )
                lines.extend(
                    _emit_obs_store_cuda(
                        gkey, f"{ot.offset} + j", "_v0", write_next=True, indent="            "
                    )
                )
                lines.append("            float _v1 = _mjv;")
                lines.extend(
                    _emit_obs_noise_clip_scale_cuda(
                        "_v1", ot, "eu", f"{j_end} + j", "step_u32", "            "
                    )
                )
                lines.extend(
                    _emit_obs_store_cuda(
                        gkey,
                        f"{ot.offset + j_end} + j",
                        "_v1",
                        write_next=True,
                        indent="            ",
                    )
                )
                lines.append("        }")
        lines.append("    }")

        # Coalesced body motion gather + relative transforms + direct body obs emit!
        if nb <= 32:
            lines.extend(
                [
                    "    float bpx = 0.0f, bpy = 0.0f, bpz = 0.0f;",
                    "    float bqw = 1.0f, bqx = 0.0f, bqy = 0.0f, bqz = 0.0f;",
                    "    if (lane < NB_TRK) {",
                    "        const int _o3 = (e * NB_TRK + lane) * 3;",
                    "        const int _o4_idx = e * NB_TRK + lane;",
                    f"        bpx = __ldg(feat_row + {v_end} + lane * 3 + 0);",
                    f"        bpy = __ldg(feat_row + {v_end} + lane * 3 + 1);",
                    f"        bpz = __ldg(feat_row + {v_end} + lane * 3 + 2);",
                    f"        bqw = __ldg(feat_row + {bp_end} + lane * 4 + 0);",
                    f"        bqx = __ldg(feat_row + {bp_end} + lane * 4 + 1);",
                    f"        bqy = __ldg(feat_row + {bp_end} + lane * 4 + 2);",
                    f"        bqz = __ldg(feat_row + {bp_end} + lane * 4 + 3);",
                    f"        const float blx = __ldg(feat_row + {bq_end} + lane * 3 + 0);",
                    f"        const float bly = __ldg(feat_row + {bq_end} + lane * 3 + 1);",
                    f"        const float blz = __ldg(feat_row + {bq_end} + lane * 3 + 2);",
                    f"        const float bax = __ldg(feat_row + {bl_end} + lane * 3 + 0);",
                    f"        const float bay = __ldg(feat_row + {bl_end} + lane * 3 + 1);",
                    f"        const float baz = __ldg(feat_row + {bl_end} + lane * 3 + 2);",
                    *(
                        [
                            "        m_bpos_loc_ptr[_o3 + 0] = bpx;",
                            "        m_bpos_loc_ptr[_o3 + 1] = bpy;",
                            "        m_bpos_loc_ptr[_o3 + 2] = bpz;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                    "        m_bpos_w_ptr[_o3 + 0] = bpx + ox;",
                    "        m_bpos_w_ptr[_o3 + 1] = bpy + oy;",
                    "        m_bpos_w_ptr[_o3 + 2] = bpz + oz;",
                    "        _store_f4(m_bquat_w_ptr, _o4_idx, make_float4(bqw, bqx, bqy, bqz));",
                    "        m_blin_w_ptr[_o3 + 0] = blx;",
                    "        m_blin_w_ptr[_o3 + 1] = bly;",
                    "        m_blin_w_ptr[_o3 + 2] = blz;",
                    "        m_bang_w_ptr[_o3 + 0] = bax;",
                    "        m_bang_w_ptr[_o3 + 1] = bay;",
                    "        m_bang_w_ptr[_o3 + 2] = baz;",
                    "    }",
                    "    // Anchor relative transforms via warp shuffle (zero shared memory!)",
                    "    const float rapx = __shfl_sync(FULL_MASK, rb_px, ANCHOR_IDX);",
                    "    const float rapy = __shfl_sync(FULL_MASK, rb_py, ANCHOR_IDX);",
                    "    const float rapz = __shfl_sync(FULL_MASK, rb_pz, ANCHOR_IDX);",
                    "    const float raqw = __shfl_sync(FULL_MASK, rb_qw, ANCHOR_IDX);",
                    "    const float raqx = __shfl_sync(FULL_MASK, rb_qx, ANCHOR_IDX);",
                    "    const float raqy = __shfl_sync(FULL_MASK, rb_qy, ANCHOR_IDX);",
                    "    const float raqz = __shfl_sync(FULL_MASK, rb_qz, ANCHOR_IDX);",
                    "    const float mapx = __shfl_sync(FULL_MASK, bpx, ANCHOR_IDX);",
                    "    const float mapy = __shfl_sync(FULL_MASK, bpy, ANCHOR_IDX);",
                    "    const float mapz = __shfl_sync(FULL_MASK, bpz, ANCHOR_IDX);",
                    "    float dw = 1.0f, dz = 0.0f;",
                    "    if (lane == ANCHOR_IDX) {",
                    "        float yw, yx, yy, yz;",
                    "        _qmul(raqw, raqx, raqy, raqz, bqw, -bqx, -bqy, -bqz, yw, yx, yy, yz);",
                    "        const float yaw = atan2f(2.0f * (yw * yz + yx * yy), 1.0f - 2.0f * (yy * yy + yz * yz));",
                    "        dw = cosf(0.25f * yaw);",
                    "        dz = sinf(0.25f * yaw);",
                    "        float apbx, apby, apbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, (bpx + ox) - rapx, (bpy + oy) - rapy, (bpz + oz) - rapz, apbx, apby, apbz);",
                    *(
                        [
                            "        m_apos_b_ptr[e * 3 + 0] = apbx;",
                            "        m_apos_b_ptr[e * 3 + 1] = apby;",
                            "        m_apos_b_ptr[e * 3 + 2] = apbz;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                    "        float aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, bqw, bqx, bqy, bqz, aqw, aqx, aqy, aqz);",
                    "        _qrot6(aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5);",
                    *(
                        [
                            "        m_aori_b_ptr[e * 6 + 0] = ao0;",
                            "        m_aori_b_ptr[e * 6 + 1] = ao1;",
                            "        m_aori_b_ptr[e * 6 + 2] = ao2;",
                            "        m_aori_b_ptr[e * 6 + 3] = ao3;",
                            "        m_aori_b_ptr[e * 6 + 4] = ao4;",
                            "        m_aori_b_ptr[e * 6 + 5] = ao5;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "motion_anchor_pos_b":
                    for c, vname in enumerate(("apbx", "apby", "apbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=True, indent="        "
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "motion_anchor_ori_b":
                    for c, vname in enumerate(("ao0", "ao1", "ao2", "ao3", "ao4", "ao5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=True, indent="        "
                            )
                        )
                        lines.append("        }")
            lines.extend(
                [
                    "    }",
                    "    dw = __shfl_sync(FULL_MASK, dw, ANCHOR_IDX);",
                    "    dz = __shfl_sync(FULL_MASK, dz, ANCHOR_IDX);",
                    "    if (lane < NB_TRK) {",
                    "        const int _o3 = (e * NB_TRK + lane) * 3;",
                    "        const int _o4_idx = e * NB_TRK + lane;",
                    "        const int _o6 = (e * NB_TRK + lane) * 6;",
                    "        float rqw, rqx, rqy, rqz;",
                    "        _qmul(dw, 0.0f, 0.0f, dz, bqw, bqx, bqy, bqz, rqw, rqx, rqy, rqz);",
                    "        _store_f4(m_bquat_rel_ptr, _o4_idx, make_float4(rqw, rqx, rqy, rqz));",
                    "        float rx, ry, rz;",
                    "        _qapply(dw, 0.0f, 0.0f, dz, bpx - mapx, bpy - mapy, bpz - mapz, rx, ry, rz);",
                    "        m_bpos_rel_ptr[_o3 + 0] = rx + rapx;",
                    "        m_bpos_rel_ptr[_o3 + 1] = ry + rapy;",
                    "        m_bpos_rel_ptr[_o3 + 2] = bpz;",
                    "        float pbx, pby, pbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, rb_px - rapx, rb_py - rapy, rb_pz - rapz, pbx, pby, pbz);",
                    *(
                        [
                            "        m_rbpos_b_ptr[_o3 + 0] = pbx;",
                            "        m_rbpos_b_ptr[_o3 + 1] = pby;",
                            "        m_rbpos_b_ptr[_o3 + 2] = pbz;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                    "        float oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, rb_qw, rb_qx, rb_qy, rb_qz, oqw, oqx, oqy, oqz);",
                    "        _qrot6(oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5);",
                    *(
                        [
                            "        m_rbori_b_ptr[_o6 + 0] = r0;",
                            "        m_rbori_b_ptr[_o6 + 1] = r1;",
                            "        m_rbori_b_ptr[_o6 + 2] = r2;",
                            "        m_rbori_b_ptr[_o6 + 3] = r3;",
                            "        m_rbori_b_ptr[_o6 + 4] = r4;",
                            "        m_rbori_b_ptr[_o6 + 5] = r5;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "robot_body_pos_b":
                    for c, vname in enumerate(("pbx", "pby", "pbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"lane * 3 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + lane * 3 + {c}",
                                "_v",
                                write_next=True,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "robot_body_ori_b":
                    for c, vname in enumerate(("r0", "r1", "r2", "r3", "r4", "r5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"lane * 6 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + lane * 6 + {c}",
                                "_v",
                                write_next=True,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
            lines.append("    }")
        else:
            # General 32 < NB_TRK <= 64 path (reads anchor from rb_pos_out_ptr / feat_row)
            lines.extend(
                [
                    "    float rapx = 0.0f, rapy = 0.0f, rapz = 0.0f;",
                    "    float raqw = 1.0f, raqx = 0.0f, raqy = 0.0f, raqz = 0.0f;",
                    "    float mapx = 0.0f, mapy = 0.0f, mapz = 0.0f;",
                    "    float dw = 1.0f, dz = 0.0f;",
                    "    if (lane == 0) {",
                    "        const int _a3 = (e * NB_TRK + ANCHOR_IDX) * 3;",
                    "        const int _a4 = e * NB_TRK + ANCHOR_IDX;",
                    "        rapx = rb_pos_out_ptr[_a3 + 0]; rapy = rb_pos_out_ptr[_a3 + 1]; rapz = rb_pos_out_ptr[_a3 + 2];",
                    "        const float4 _raq = _load_f4(rb_quat_out_ptr, _a4);",
                    "        raqw = _raq.x; raqx = _raq.y; raqy = _raq.z; raqz = _raq.w;",
                    f"        mapx = __ldg(feat_row + {v_end} + ANCHOR_IDX * 3 + 0);",
                    f"        mapy = __ldg(feat_row + {v_end} + ANCHOR_IDX * 3 + 1);",
                    f"        mapz = __ldg(feat_row + {v_end} + ANCHOR_IDX * 3 + 2);",
                    f"        const float maqw = __ldg(feat_row + {bp_end} + ANCHOR_IDX * 4 + 0);",
                    f"        const float maqx = __ldg(feat_row + {bp_end} + ANCHOR_IDX * 4 + 1);",
                    f"        const float maqy = __ldg(feat_row + {bp_end} + ANCHOR_IDX * 4 + 2);",
                    f"        const float maqz = __ldg(feat_row + {bp_end} + ANCHOR_IDX * 4 + 3);",
                    "        float yw, yx, yy, yz;",
                    "        _qmul(raqw, raqx, raqy, raqz, maqw, -maqx, -maqy, -maqz, yw, yx, yy, yz);",
                    "        const float yaw = atan2f(2.0f * (yw * yz + yx * yy), 1.0f - 2.0f * (yy * yy + yz * yz));",
                    "        dw = cosf(0.25f * yaw); dz = sinf(0.25f * yaw);",
                    "        float apbx, apby, apbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, (mapx + ox) - rapx, (mapy + oy) - rapy, (mapz + oz) - rapz, apbx, apby, apbz);",
                    "        m_apos_b_ptr[e * 3 + 0] = apbx; m_apos_b_ptr[e * 3 + 1] = apby; m_apos_b_ptr[e * 3 + 2] = apbz;",
                    "        float aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, maqw, maqx, maqy, maqz, aqw, aqx, aqy, aqz);",
                    "        _qrot6(aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5);",
                    "        m_aori_b_ptr[e * 6 + 0] = ao0; m_aori_b_ptr[e * 6 + 1] = ao1; m_aori_b_ptr[e * 6 + 2] = ao2;",
                    "        m_aori_b_ptr[e * 6 + 3] = ao3; m_aori_b_ptr[e * 6 + 4] = ao4; m_aori_b_ptr[e * 6 + 5] = ao5;",
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "motion_anchor_pos_b":
                    for c, vname in enumerate(("apbx", "apby", "apbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=True, indent="        "
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "motion_anchor_ori_b":
                    for c, vname in enumerate(("ao0", "ao1", "ao2", "ao3", "ao4", "ao5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=True, indent="        "
                            )
                        )
                        lines.append("        }")
            lines.extend(
                [
                    "    }",
                    "    rapx = __shfl_sync(FULL_MASK, rapx, 0); rapy = __shfl_sync(FULL_MASK, rapy, 0); rapz = __shfl_sync(FULL_MASK, rapz, 0);",
                    "    raqw = __shfl_sync(FULL_MASK, raqw, 0); raqx = __shfl_sync(FULL_MASK, raqx, 0); raqy = __shfl_sync(FULL_MASK, raqy, 0); raqz = __shfl_sync(FULL_MASK, raqz, 0);",
                    "    mapx = __shfl_sync(FULL_MASK, mapx, 0); mapy = __shfl_sync(FULL_MASK, mapy, 0); mapz = __shfl_sync(FULL_MASK, mapz, 0);",
                    "    dw = __shfl_sync(FULL_MASK, dw, 0); dz = __shfl_sync(FULL_MASK, dz, 0);",
                    "    for (int b = lane; b < NB_TRK; b += 32) {",
                    "        const int _o3 = (e * NB_TRK + b) * 3;",
                    "        const int _o4_idx = e * NB_TRK + b;",
                    "        const int _o6 = (e * NB_TRK + b) * 6;",
                    f"        const float bpx = __ldg(feat_row + {v_end} + b * 3 + 0);",
                    f"        const float bpy = __ldg(feat_row + {v_end} + b * 3 + 1);",
                    f"        const float bpz = __ldg(feat_row + {v_end} + b * 3 + 2);",
                    f"        const float bqw = __ldg(feat_row + {bp_end} + b * 4 + 0);",
                    f"        const float bqx = __ldg(feat_row + {bp_end} + b * 4 + 1);",
                    f"        const float bqy = __ldg(feat_row + {bp_end} + b * 4 + 2);",
                    f"        const float bqz = __ldg(feat_row + {bp_end} + b * 4 + 3);",
                    "        m_bpos_loc_ptr[_o3 + 0] = bpx; m_bpos_loc_ptr[_o3 + 1] = bpy; m_bpos_loc_ptr[_o3 + 2] = bpz;",
                    "        m_bpos_w_ptr[_o3 + 0] = bpx + ox; m_bpos_w_ptr[_o3 + 1] = bpy + oy; m_bpos_w_ptr[_o3 + 2] = bpz + oz;",
                    "        _store_f4(m_bquat_w_ptr, _o4_idx, make_float4(bqw, bqx, bqy, bqz));",
                    f"        m_blin_w_ptr[_o3 + 0] = __ldg(feat_row + {bq_end} + b * 3 + 0);",
                    f"        m_blin_w_ptr[_o3 + 1] = __ldg(feat_row + {bq_end} + b * 3 + 1);",
                    f"        m_blin_w_ptr[_o3 + 2] = __ldg(feat_row + {bq_end} + b * 3 + 2);",
                    f"        m_bang_w_ptr[_o3 + 0] = __ldg(feat_row + {bl_end} + b * 3 + 0);",
                    f"        m_bang_w_ptr[_o3 + 1] = __ldg(feat_row + {bl_end} + b * 3 + 1);",
                    f"        m_bang_w_ptr[_o3 + 2] = __ldg(feat_row + {bl_end} + b * 3 + 2);",
                    "        float rqw, rqx, rqy, rqz;",
                    "        _qmul(dw, 0.0f, 0.0f, dz, bqw, bqx, bqy, bqz, rqw, rqx, rqy, rqz);",
                    "        _store_f4(m_bquat_rel_ptr, _o4_idx, make_float4(rqw, rqx, rqy, rqz));",
                    "        float rx, ry, rz;",
                    "        _qapply(dw, 0.0f, 0.0f, dz, bpx - mapx, bpy - mapy, bpz - mapz, rx, ry, rz);",
                    "        m_bpos_rel_ptr[_o3 + 0] = rx + rapx; m_bpos_rel_ptr[_o3 + 1] = ry + rapy; m_bpos_rel_ptr[_o3 + 2] = bpz;",
                    "        const float _cbpx = rb_pos_out_ptr[_o3 + 0], _cbpy = rb_pos_out_ptr[_o3 + 1], _cbpz = rb_pos_out_ptr[_o3 + 2];",
                    "        float pbx, pby, pbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, _cbpx - rapx, _cbpy - rapy, _cbpz - rapz, pbx, pby, pbz);",
                    "        m_rbpos_b_ptr[_o3 + 0] = pbx; m_rbpos_b_ptr[_o3 + 1] = pby; m_rbpos_b_ptr[_o3 + 2] = pbz;",
                    "        const float4 _cbq = _load_f4(rb_quat_out_ptr, _o4_idx);",
                    "        float oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, _cbq.x, _cbq.y, _cbq.z, _cbq.w, oqw, oqx, oqy, oqz);",
                    "        _qrot6(oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5);",
                    "        m_rbori_b_ptr[_o6 + 0] = r0; m_rbori_b_ptr[_o6 + 1] = r1; m_rbori_b_ptr[_o6 + 2] = r2;",
                    "        m_rbori_b_ptr[_o6 + 3] = r3; m_rbori_b_ptr[_o6 + 4] = r4; m_rbori_b_ptr[_o6 + 5] = r5;",
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "robot_body_pos_b":
                    for c, vname in enumerate(("pbx", "pby", "pbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"b * 3 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + b * 3 + {c}",
                                "_v",
                                write_next=True,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "robot_body_ori_b":
                    for c, vname in enumerate(("r0", "r1", "r2", "r3", "r4", "r5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"b * 6 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + b * 6 + {c}",
                                "_v",
                                write_next=True,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
            lines.append("    }")

    # Phase E: Remaining observation terms (joint_pos, joint_vel, last_action, sensors, vel_cmd, gait_phase)
    def _emit_joint_sensor_obs_block(
        *, write_next: bool, step_expr: str, use_regs_nj: bool
    ) -> list[str]:
        out: list[str] = []
        joint_obs = [
            (gkey, ot)
            for gkey, ot in obs_terms_all
            if ot.kind
            in (
                "motion_joint_pos_rel",
                "motion_joint_pos_rel_biased",
                "joint_pos_rel",
                "joint_vel_rel",
                "last_action",
            )
        ]
        if joint_obs:
            if use_regs_nj:
                out.append("    if (lane < NJ) {")
                jvar = "lane"
                jp_expr = "reg_jp - reg_def_jp"
                jv_expr = "reg_jv - __ldg(def_jvel_ptr + lane)"
                ca_expr = "reg_ca"
            else:
                out.append("    for (int j = lane; j < NJ; j += 32) {")
                jvar = "j"
                jp_expr = "qpos_ptr[e * qpos_stride + QPOS_START + j] - __ldg(def_jpos_ptr + j)"
                jv_expr = "qvel_ptr[e * qvel_stride + QVEL_START + j] - __ldg(def_jvel_ptr + j)"
                ca_expr = "cur_act_ptr[e * ACT_DIM + j]"
            has_jp_obs = any(
                ot.kind in ("motion_joint_pos_rel", "motion_joint_pos_rel_biased", "joint_pos_rel")
                for _, ot in joint_obs
            )
            has_eb_obs = any(ot.kind == "motion_joint_pos_rel_biased" for _, ot in joint_obs)
            has_jv_obs = any(ot.kind == "joint_vel_rel" for _, ot in joint_obs)
            has_ca_obs = any(ot.kind == "last_action" for _, ot in joint_obs)
            if has_jp_obs:
                out.append(f"        const float _jpr = {jp_expr};")
                if has_jdb:
                    out.append(f"        const float _jdb = jdb_ptr[e * NJ + {jvar}];")
                if has_eb_obs:
                    out.append(f"        const float _eb = encoder_bias_ptr[e * NJ + {jvar}];")
            if has_jv_obs:
                out.append(f"        const float _jvr = {jv_expr};")
            if has_ca_obs:
                out.append(f"        const float _la = {ca_expr};")
            for gkey, ot in joint_obs:
                if ot.kind == "joint_pos_rel":
                    base_val = "_jpr"
                elif ot.kind == "motion_joint_pos_rel":
                    base_val = "(_jpr - _jdb)" if has_jdb else "_jpr"
                elif ot.kind == "motion_joint_pos_rel_biased":
                    base_val = "(_jpr + _eb - _jdb)" if has_jdb else "(_jpr + _eb)"
                elif ot.kind == "joint_vel_rel":
                    base_val = "_jvr"
                else:
                    base_val = "_la"
                out.append(f"        {{ float _v = {base_val};")
                out.extend(
                    _emit_obs_noise_clip_scale_cuda("_v", ot, "eu", jvar, step_expr, "        ")
                )
                out.extend(
                    _emit_obs_store_cuda(
                        gkey,
                        f"{ot.offset} + {jvar}",
                        "_v",
                        write_next=write_next,
                        indent="        ",
                    )
                )
                out.append("        }")
            out.append("    }")

        # Sensors (parallel across lanes 0..TOTAL_SENSOR_W-1 or lane 0 per small sensor)
        sensor_obs = [
            (gkey, ot)
            for gkey, ot in obs_terms_all
            if ot.kind in ("builtin_sensor", "projected_gravity_from_sensor")
        ]
        if sensor_obs:
            # Emit per-sensor lane-parallel writes (each sensor width is typically 3 or 4)
            for gkey, ot in sensor_obs:
                soff = sensor_offsets[ot.sensor_index]
                sign = "-" if ot.kind == "projected_gravity_from_sensor" else ""
                out.append(f"    if (lane < {ot.width}) {{")
                out.append(
                    f"        float _v = {sign}sensors_ptr[e * sensor_stride + {soff} + lane];"
                )
                out.extend(
                    _emit_obs_noise_clip_scale_cuda("_v", ot, "eu", "lane", step_expr, "        ")
                )
                out.extend(
                    _emit_obs_store_cuda(
                        gkey, f"{ot.offset} + lane", "_v", write_next=write_next, indent="        "
                    )
                )
                out.append("    }")

        # Velocity command obs & gait phase obs
        for gkey, ot in obs_terms_all:
            if ot.kind == "generated_commands" and not (
                mref is not None and ot.command_name == mref.command_name
            ):
                out.append(f"    if (lane < {ot.width}) {{")
                out.append(f"        float _v = vel_cmd_ptr[e * {ot.width} + lane];")
                out.extend(
                    _emit_obs_noise_clip_scale_cuda("_v", ot, "eu", "lane", step_expr, "        ")
                )
                out.extend(
                    _emit_obs_store_cuda(
                        gkey, f"{ot.offset} + lane", "_v", write_next=write_next, indent="        "
                    )
                )
                out.append("    }")
            elif ot.kind == "g1_gait_phase":
                out.append("    if (lane < 2) {")
                out.append("        float _v = gait_phase_ptr[e * 2 + lane];")
                out.extend(
                    _emit_obs_noise_clip_scale_cuda("_v", ot, "eu", "lane", step_expr, "        ")
                )
                out.extend(
                    _emit_obs_store_cuda(
                        gkey, f"{ot.offset} + lane", "_v", write_next=write_next, indent="        "
                    )
                )
                out.append("    }")
        return out

    lines.extend(
        _emit_joint_sensor_obs_block(
            write_next=True,
            step_expr="step_u32",
            use_regs_nj=(nj <= 32 and (need_joint_obs or need_joint_rew)),
        )
    )
    lines.extend(
        [
            "    if (!__all_sync(FULL_MASK, lane_ok)) {",
            "        if (lane == 0) *finite_ok_ptr = 0u;",
            "    }",
            "}",
            "",
        ]
    )

    # ==================================================================
    # KERNEL 2b (1-warp epilogue): cuda_post_step_epilogue_kernel (~1.5 us)
    # ==================================================================
    adaptive_alpha = reset_plan.adaptive_alpha if reset_plan.eligible else 0.001
    lines.extend(
        [
            "__global__ __launch_bounds__(32, 1)",
            "void cuda_post_step_epilogue_kernel(",
            "    int64_t* __restrict__ step_ctr_ptr,",
            "    int32_t* __restrict__ fail_counts_ptr,",
            "    int32_t* __restrict__ any_term_flag_ptr,",
            "    float* __restrict__ bin_failed_ptr,",
            "    int bin_count,",
            "    float adaptive_alpha,",
            "    int do_adaptive",
            ") {",
            "    const int lane = threadIdx.x;",
            "    if (lane == 0) {",
            "        step_ctr_ptr[0] += 1;",
            "    }",
            "    if (do_adaptive) {",
            "        const int any_t = *any_term_flag_ptr;",
            "        const float keep = 1.0f - adaptive_alpha;",
            "        for (int b = lane; b < bin_count; b += 32) {",
            "            const int cnt = fail_counts_ptr[b];",
            "            if (any_t != 0) {",
            "                bin_failed_ptr[b] = fmaf(bin_failed_ptr[b], keep, static_cast<float>(cnt) * adaptive_alpha);",
            "            }",
            "            fail_counts_ptr[b] = 0;",
            "        }",
            "        __syncwarp();",
            "        if (lane == 0) *any_term_flag_ptr = 0;",
            "    }",
            "}",
            "",
        ]
    )
    _ = adaptive_alpha

    # ==================================================================
    # KERNEL 3a: cuda_build_adaptive_cdf_kernel (only needed if bin_count > 32 or ksize > 1)
    # ==================================================================
    lines.extend(
        [
            "__global__ __launch_bounds__(32, 1)",
            "void cuda_build_adaptive_cdf_kernel(",
            "    const float* __restrict__ bin_failed_ptr,",
            "    const float* __restrict__ adaptive_kernel_ptr,",
            "    float* __restrict__ cdf_out_ptr,",
            "    int bin_count,",
            "    int ksize,",
            "    float unif_ratio",
            ") {",
            "    if (threadIdx.x != 0) return;",
            "    const float add_u = unif_ratio / static_cast<float>(bin_count);",
            "    const float last_p = bin_failed_ptr[bin_count - 1] + add_u;",
            "    float total = 0.0f;",
            "    for (int b = 0; b < bin_count; ++b) {",
            "        float p = 0.0f;",
            "        if (ksize <= 1) {",
            "            p = bin_failed_ptr[b] + add_u;",
            "        } else {",
            "            for (int k = 0; k < ksize; ++k) {",
            "                const int idx = b + k;",
            "                const float v = (idx < bin_count) ? (bin_failed_ptr[idx] + add_u) : last_p;",
            "                p = fmaf(v, adaptive_kernel_ptr[k], p);",
            "            }",
            "        }",
            "        total += p;",
            "        cdf_out_ptr[b] = total;",
            "    }",
            "    if (total > 0.0f) {",
            "        const float inv_t = 1.0f / total;",
            "        for (int b = 0; b < bin_count - 1; ++b) {",
            "            cdf_out_ptr[b] *= inv_t;",
            "        }",
            "    } else {",
            "        const float inv_b = 1.0f / static_cast<float>(bin_count);",
            "        for (int b = 0; b < bin_count - 1; ++b) {",
            "            cdf_out_ptr[b] = static_cast<float>(b + 1) * inv_b;",
            "        }",
            "    }",
            "    cdf_out_ptr[bin_count - 1] = 1.0f;",
            "}",
            "",
        ]
    )

    # ==================================================================
    # KERNEL 3b: cuda_fused_autoreset_mega_kernel (5_ar_events + 6_ar_cmd_reset + 8_ar_clear!)
    # ==================================================================
    if has_motion and reset_plan.eligible:
        assert mref is not None
        j_end = nj
        v_end = nj * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        p_lo = mref.pose_range_min
        p_hi = mref.pose_range_max
        v_lo = mref.velocity_range_min
        v_hi = mref.velocity_range_max
        j_lo, j_hi = mref.joint_pos_range
        jdb_lo, jdb_hi = reset_plan.joint_default_bias_range

        lines.extend(
            [
                f"__global__ __launch_bounds__({block_threads}, 4)",
                "void cuda_fused_autoreset_mega_kernel(",
                "    const uint8_t* __restrict__ reset_mask_ptr,",
                "    const float* __restrict__ m_feat_ptr, int m_feat_stride,",
                "    const int32_t* __restrict__ m_fclip_ptr,",
                "    const float* __restrict__ bin_failed_ptr,",
                "    const float* __restrict__ cdf_buf_ptr,",
                "    const float* __restrict__ env_origins_ptr,",
                "    const float* __restrict__ soft_lim_ptr,",
                "    const int64_t* __restrict__ step_ctr_ptr,",
                "    int32_t* __restrict__ m_tsteps_ptr,",
                "    int32_t* __restrict__ m_cclip_ptr,",
                "    float* __restrict__ m_jpos_ptr,",
                "    float* __restrict__ m_jvel_ptr,",
                "    float* __restrict__ m_bpos_loc_ptr,",
                "    float* __restrict__ m_bpos_w_ptr,",
                "    float* __restrict__ m_bquat_w_ptr,",
                "    float* __restrict__ m_blin_w_ptr,",
                "    float* __restrict__ m_bang_w_ptr,",
                "    float* __restrict__ m_cmd_ptr,",
                "    float* __restrict__ jdb_ptr,",
                "    float* __restrict__ reset_qpos_ptr,",
                "    float* __restrict__ reset_qvel_ptr,",
                "    float* __restrict__ encoder_bias_ptr,",
                "    float* __restrict__ dr_body_ipos_ptr,",
                "    float* __restrict__ dr_geom_friction_ptr,",
                "    const float* __restrict__ def_geom_friction_ptr,",
                "    int64_t* __restrict__ ep_len_ptr,",
                "    int64_t* __restrict__ steps_ptr,",
                "    float* __restrict__ control_ptr,",
                "    float* __restrict__ am_action_ptr,",
                "    float* __restrict__ am_prev_action_ptr,",
                "    float* __restrict__ am_prev_prev_action_ptr,",
                "    float* __restrict__ term_raw_ptr,",
                "    float* __restrict__ term_prev_raw_ptr,",
                "    int N",
                ") {",
                "    const int warp_id = threadIdx.x >> 5;",
                "    const int lane = threadIdx.x & 31;",
                "    const int e = blockIdx.x * WARPS_PER_BLOCK + warp_id;",
                "    if (e >= N) return;",
                "    // Uniform warp early-exit: ~96% of warps return on cycle 1!",
                "    if (reset_mask_ptr[e] == 0u) return;",
                "    const uint32_t eu = static_cast<uint32_t>(e);",
                "    // Distinct domain tag avoids PRNG correlation with post_step and post_reset_obs.",
                "    const uint32_t step_u32 = static_cast<uint32_t>(*step_ctr_ptr) ^ 0xA5A5A5A5u;",
            ]
        )

        # Part A: Inline motion frame sampling
        smode = reset_plan.sampling_mode
        nframes = reset_plan.num_frames
        bcount = reset_plan.bin_count
        lines.append("    int32_t fr = 0;")
        if smode == "start":
            lines.append("    fr = 0;")
        elif smode == "uniform":
            lines.extend(
                [
                    "    if (lane == 0) {",
                    "        const uint32_t bits = _prng_u32(SEED_U32, step_u32, eu, 128u);",
                    f"        fr = static_cast<int32_t>((static_cast<uint64_t>(bits) * {nframes}ULL) >> 32);",
                    "    }",
                ]
            )
        elif smode == "mixed":
            lines.extend(
                [
                    "    if (lane == 0) {",
                    "        const float ug = _prng_uniform01(SEED_U32, step_u32, eu, 128u);",
                    f"        if (ug < {_f32(reset_plan.start_ratio)}) {{",
                    "            fr = 0;",
                    "        } else {",
                    "            const uint32_t bits = _prng_u32(SEED_U32, step_u32, eu, 129u);",
                    f"            fr = static_cast<int32_t>((static_cast<uint64_t>(bits) * {nframes}ULL) >> 32);",
                    "        }",
                    "    }",
                ]
            )
        elif smode == "adaptive" and bcount <= 32 and reset_plan.adaptive_kernel_size <= 1:
            # In-warp register-resident CDF scan + 1-instruction ballot multinomial!
            add_u = reset_plan.adaptive_uniform_ratio / float(bcount)
            lines.extend(
                [
                    f"    float _p = (lane < {bcount}) ? (__ldg(bin_failed_ptr + lane) + {_f32(add_u)}) : 0.0f;",
                    "    float _pref = _p;",
                    "    { float _t = __shfl_up_sync(FULL_MASK, _pref, 1);  if (lane >= 1)  _pref += _t; }",
                    "    { float _t = __shfl_up_sync(FULL_MASK, _pref, 2);  if (lane >= 2)  _pref += _t; }",
                    "    { float _t = __shfl_up_sync(FULL_MASK, _pref, 4);  if (lane >= 4)  _pref += _t; }",
                    "    { float _t = __shfl_up_sync(FULL_MASK, _pref, 8);  if (lane >= 8)  _pref += _t; }",
                    "    { float _t = __shfl_up_sync(FULL_MASK, _pref, 16); if (lane >= 16) _pref += _t; }",
                    f"    const float _tot = __shfl_sync(FULL_MASK, _pref, {bcount - 1});",
                    f"    const float _cdf = (_tot > 0.0f) ? (_pref / _tot) : (static_cast<float>(lane + 1) * {_f32(1.0 / float(bcount))});",
                    "    float _u_bin = 0.0f, _u_off = 0.0f;",
                    "    if (lane == 0) {",
                    "        _u_bin = _prng_uniform01(SEED_U32, step_u32, eu, 128u);",
                    "        _u_off = _prng_uniform01(SEED_U32, step_u32, eu, 129u);",
                    "    }",
                    "    _u_bin = __shfl_sync(FULL_MASK, _u_bin, 0);",
                    f"    const uint32_t _ge = __ballot_sync(FULL_MASK, (lane < {bcount}) && (_u_bin < _cdf));",
                    "    if (lane == 0) {",
                    f"        const int _bin = (_ge != 0u) ? (__ffs(_ge) - 1) : {bcount - 1};",
                    f"        fr = static_cast<int32_t>(((static_cast<float>(_bin) + _u_off) * {_f32(float(nframes - 1) / float(bcount))}));",
                    f"        if (fr < 0) fr = 0; if (fr >= {nframes}) fr = {nframes - 1};",
                    "    }",
                ]
            )
        else:
            # General adaptive path using precomputed cdf_buf_ptr
            lines.extend(
                [
                    "    if (lane == 0) {",
                    "        const float _u_bin = _prng_uniform01(SEED_U32, step_u32, eu, 128u);",
                    "        const float _u_off = _prng_uniform01(SEED_U32, step_u32, eu, 129u);",
                    f"        int lo = 0, hi = {bcount - 1};",
                    "        while (lo < hi) {",
                    "            int mid = (lo + hi) >> 1;",
                    "            if (_u_bin < __ldg(cdf_buf_ptr + mid)) hi = mid; else lo = mid + 1;",
                    "        }",
                    f"        fr = static_cast<int32_t>(((static_cast<float>(lo) + _u_off) * {_f32(float(nframes - 1) / float(bcount))}));",
                    f"        if (fr < 0) fr = 0; if (fr >= {nframes}) fr = {nframes - 1};",
                    "    }",
                ]
            )

        lines.extend(
            [
                "    if (lane == 0) {",
                "        m_tsteps_ptr[e] = fr;",
                "        m_cclip_ptr[e] = __ldg(m_fclip_ptr + fr);",
                "        ep_len_ptr[e] = 0;",
                "        steps_ptr[e] = 0;",
                "    }",
                "    fr = __shfl_sync(FULL_MASK, fr, 0);",
                "    const float* __restrict__ feat_row = m_feat_ptr + static_cast<int64_t>(fr) * m_feat_stride;",
                "    // Part B1: Coalesced joints -> motion carriers + reset_qpos/qvel + clear action state",
                "    #pragma unroll",
                "    for (int j = lane; j < NJ; j += 32) {",
                "        const float _jp = __ldg(feat_row + j);",
                f"        const float _jv = __ldg(feat_row + {j_end} + j);",
                "        m_jpos_ptr[e * NJ + j] = _jp;",
                "        m_jvel_ptr[e * NJ + j] = _jv;",
                f"        m_cmd_ptr[e * {v_end} + j] = _jp;",
                f"        m_cmd_ptr[e * {v_end} + {j_end} + j] = _jv;",
                f"        const float _jn = _prng_uniform(SEED_U32, step_u32, eu, 32u + static_cast<uint32_t>(j), {_f32(j_lo)}, {_f32(j_hi)});",
                "        const float _lo = __ldg(soft_lim_ptr + j * 2 + 0);",
                "        const float _hi = __ldg(soft_lim_ptr + j * 2 + 1);",
                f"        reset_qpos_ptr[e * {reset_plan.nq} + QPOS_START + j] = fminf(fmaxf(_jp + _jn, _lo), _hi);",
                f"        reset_qvel_ptr[e * {reset_plan.nv} + QVEL_START + j] = _jv;",
                "        control_ptr[e * ACT_DIM + j] = 0.0f;",
                "        am_action_ptr[e * ACT_DIM + j] = 0.0f;",
                "        am_prev_action_ptr[e * ACT_DIM + j] = 0.0f;",
                "        am_prev_prev_action_ptr[e * ACT_DIM + j] = 0.0f;",
                "        term_raw_ptr[e * ACT_DIM + j] = 0.0f;",
            ]
        )
        if act.kind == "motion_joint_position":
            lines.append("        term_prev_raw_ptr[e * ACT_DIM + j] = 0.0f;")
        if reset_plan.has_joint_default_bias:
            lines.append(
                f"        jdb_ptr[e * NJ + j] = _prng_uniform(SEED_U32, step_u32, eu, "
                f"512u + static_cast<uint32_t>(j), {_f32(jdb_lo)}, {_f32(jdb_hi)});"
            )
        lines.append("    }")

        # Part B2: Coalesced bodies -> motion carriers + root pose/vel into reset_qpos/qvel
        lines.extend(
            [
                "    float ox = 0.0f, oy = 0.0f, oz = 0.0f;",
                "    if (lane == 0) {",
                "        ox = __ldg(env_origins_ptr + e * 3 + 0);",
                "        oy = __ldg(env_origins_ptr + e * 3 + 1);",
                "        oz = __ldg(env_origins_ptr + e * 3 + 2);",
                "    }",
                "    ox = __shfl_sync(FULL_MASK, ox, 0);",
                "    oy = __shfl_sync(FULL_MASK, oy, 0);",
                "    oz = __shfl_sync(FULL_MASK, oz, 0);",
                "    #pragma unroll",
                "    for (int b = lane; b < NB_TRK; b += 32) {",
                "        const int _o3 = (e * NB_TRK + b) * 3;",
                "        const int _o4_idx = e * NB_TRK + b;",
                f"        const float _px = __ldg(feat_row + {v_end} + b * 3 + 0);",
                f"        const float _py = __ldg(feat_row + {v_end} + b * 3 + 1);",
                f"        const float _pz = __ldg(feat_row + {v_end} + b * 3 + 2);",
                f"        const float _qw = __ldg(feat_row + {bp_end} + b * 4 + 0);",
                f"        const float _qx = __ldg(feat_row + {bp_end} + b * 4 + 1);",
                f"        const float _qy = __ldg(feat_row + {bp_end} + b * 4 + 2);",
                f"        const float _qz = __ldg(feat_row + {bp_end} + b * 4 + 3);",
                f"        const float _lx = __ldg(feat_row + {bq_end} + b * 3 + 0);",
                f"        const float _ly = __ldg(feat_row + {bq_end} + b * 3 + 1);",
                f"        const float _lz = __ldg(feat_row + {bq_end} + b * 3 + 2);",
                f"        const float _ax = __ldg(feat_row + {bl_end} + b * 3 + 0);",
                f"        const float _ay = __ldg(feat_row + {bl_end} + b * 3 + 1);",
                f"        const float _az = __ldg(feat_row + {bl_end} + b * 3 + 2);",
                "        m_bpos_loc_ptr[_o3 + 0] = _px;",
                "        m_bpos_loc_ptr[_o3 + 1] = _py;",
                "        m_bpos_loc_ptr[_o3 + 2] = _pz;",
                "        m_bpos_w_ptr[_o3 + 0] = _px + ox;",
                "        m_bpos_w_ptr[_o3 + 1] = _py + oy;",
                "        m_bpos_w_ptr[_o3 + 2] = _pz + oz;",
                "        _store_f4(m_bquat_w_ptr, _o4_idx, make_float4(_qw, _qx, _qy, _qz));",
                "        m_blin_w_ptr[_o3 + 0] = _lx;",
                "        m_blin_w_ptr[_o3 + 1] = _ly;",
                "        m_blin_w_ptr[_o3 + 2] = _lz;",
                "        m_bang_w_ptr[_o3 + 0] = _ax;",
                "        m_bang_w_ptr[_o3 + 1] = _ay;",
                "        m_bang_w_ptr[_o3 + 2] = _az;",
                "        if (b == 0) {",
                f"            const float _dx = _prng_uniform(SEED_U32, step_u32, eu, 0u, {_f32(p_lo[0])}, {_f32(p_hi[0])});",
                f"            const float _dy = _prng_uniform(SEED_U32, step_u32, eu, 1u, {_f32(p_lo[1])}, {_f32(p_hi[1])});",
                f"            const float _dz = _prng_uniform(SEED_U32, step_u32, eu, 2u, {_f32(p_lo[2])}, {_f32(p_hi[2])});",
                f"            const float _dr = _prng_uniform(SEED_U32, step_u32, eu, 3u, {_f32(p_lo[3])}, {_f32(p_hi[3])});",
                f"            const float _dp = _prng_uniform(SEED_U32, step_u32, eu, 4u, {_f32(p_lo[4])}, {_f32(p_hi[4])});",
                f"            const float _dw = _prng_uniform(SEED_U32, step_u32, eu, 5u, {_f32(p_lo[5])}, {_f32(p_hi[5])});",
                "            float pqw, pqx, pqy, pqz, rqw, rqx, rqy, rqz;",
                "            _qeuler_xyz(_dr, _dp, _dw, pqw, pqx, pqy, pqz);",
                "            _qmul(pqw, pqx, pqy, pqz, _qw, _qx, _qy, _qz, rqw, rqx, rqy, rqz);",
                "            const float inv_qn = rsqrtf(rqw * rqw + rqx * rqx + rqy * rqy + rqz * rqz);",
                "            rqw *= inv_qn; rqx *= inv_qn; rqy *= inv_qn; rqz *= inv_qn;",
                f"            const float _vx = _prng_uniform(SEED_U32, step_u32, eu, 16u, {_f32(v_lo[0])}, {_f32(v_hi[0])});",
                f"            const float _vy = _prng_uniform(SEED_U32, step_u32, eu, 17u, {_f32(v_lo[1])}, {_f32(v_hi[1])});",
                f"            const float _vz = _prng_uniform(SEED_U32, step_u32, eu, 18u, {_f32(v_lo[2])}, {_f32(v_hi[2])});",
                f"            const float _wx = _prng_uniform(SEED_U32, step_u32, eu, 19u, {_f32(v_lo[3])}, {_f32(v_hi[3])});",
                f"            const float _wy = _prng_uniform(SEED_U32, step_u32, eu, 20u, {_f32(v_lo[4])}, {_f32(v_hi[4])});",
                f"            const float _wz = _prng_uniform(SEED_U32, step_u32, eu, 21u, {_f32(v_lo[5])}, {_f32(v_hi[5])});",
                "            // Generalized free-root qvel: world linear vel, root-body-frame angular vel",
                "            float wbx, wby, wbz;",
                "            _qapply_inv(rqw, rqx, rqy, rqz, _ax + _wx, _ay + _wy, _az + _wz, wbx, wby, wbz);",
                f"            const int _rq = e * {reset_plan.nq} + {reset_plan.root_qpos_start};",
                f"            const int _rv = e * {reset_plan.nv} + {reset_plan.root_qvel_start};",
                "            reset_qpos_ptr[_rq + 0] = _px + ox + _dx;",
                "            reset_qpos_ptr[_rq + 1] = _py + oy + _dy;",
                "            reset_qpos_ptr[_rq + 2] = _pz + oz + _dz;",
                "            reset_qpos_ptr[_rq + 3] = rqw;",
                "            reset_qpos_ptr[_rq + 4] = rqx;",
                "            reset_qpos_ptr[_rq + 5] = rqy;",
                "            reset_qpos_ptr[_rq + 6] = rqz;",
                "            reset_qvel_ptr[_rv + 0] = _lx + _vx;",
                "            reset_qvel_ptr[_rv + 1] = _ly + _vy;",
                "            reset_qvel_ptr[_rv + 2] = _lz + _vz;",
                "            reset_qvel_ptr[_rv + 3] = wbx;",
                "            reset_qvel_ptr[_rv + 4] = wby;",
                "            reset_qvel_ptr[_rv + 5] = wbz;",
                "        }",
                "    }",
            ]
        )

        # Part C: Inline Reset DR (encoder_bias, base_com, foot_friction)
        eb_chan = 256
        for idx_eb, eb_spec in enumerate(reset_plan.encoder_bias):
            if eb_spec.full_width_natural:
                lines.extend(
                    [
                        "    #pragma unroll",
                        "    for (int j = lane; j < NJ; j += 32) {",
                        f"        encoder_bias_ptr[e * NJ + j] = _prng_uniform("
                        f"SEED_U32, step_u32, eu, {eb_chan}u + static_cast<uint32_t>(j), "
                        f"{_f32(eb_spec.bias_min)}, {_f32(eb_spec.bias_max)});",
                        "    }",
                    ]
                )
            else:
                lines.append(f"    for (int k = lane; k < {len(eb_spec.joint_ids)}; k += 32) {{")
                lines.append(
                    f"        encoder_bias_ptr[e * NJ + kEbIds_{idx_eb}[k]] = _prng_uniform("
                    f"SEED_U32, step_u32, eu, {eb_chan}u + static_cast<uint32_t>(k), "
                    f"{_f32(eb_spec.bias_min)}, {_f32(eb_spec.bias_max)});"
                )
                lines.append("    }")
            eb_chan += len(eb_spec.joint_ids)

        bc_chan = 320
        for bc_spec in reset_plan.base_com:
            lines.extend(
                [
                    "    if (lane == 0) {",
                    f"        const float _cdx = _prng_uniform(SEED_U32, step_u32, eu, {bc_chan}u, {_f32(bc_spec.com_range_min[0])}, {_f32(bc_spec.com_range_max[0])});",
                    f"        const float _cdy = _prng_uniform(SEED_U32, step_u32, eu, {bc_chan + 1}u, {_f32(bc_spec.com_range_min[1])}, {_f32(bc_spec.com_range_max[1])});",
                    f"        const float _cdz = _prng_uniform(SEED_U32, step_u32, eu, {bc_chan + 2}u, {_f32(bc_spec.com_range_min[2])}, {_f32(bc_spec.com_range_max[2])});",
                ]
            )
            for bid, (dx0, dy0, dz0) in zip(
                bc_spec.backend_body_ids, bc_spec.default_ipos, strict=True
            ):
                lines.append(
                    f"        dr_body_ipos_ptr[(e * {reset_plan.nbody_total} + {bid}) * 3 + 0] = {_f32(dx0)} + _cdx;"
                )
                lines.append(
                    f"        dr_body_ipos_ptr[(e * {reset_plan.nbody_total} + {bid}) * 3 + 1] = {_f32(dy0)} + _cdy;"
                )
                lines.append(
                    f"        dr_body_ipos_ptr[(e * {reset_plan.nbody_total} + {bid}) * 3 + 2] = {_f32(dz0)} + _cdz;"
                )
            lines.append("    }")
            bc_chan += 4

        fr_chan = 384
        for idx_gf, gf_spec in enumerate(reset_plan.geom_friction):
            gids = gf_spec.backend_geom_ids
            ng = len(gids)
            for ax_i, ax in enumerate(gf_spec.axes):
                if gf_spec.shared_random:
                    for grp_i, (grp_lo, grp_hi, grp_idxs) in enumerate(gf_spec.shared_groups[ax_i]):
                        lines.extend(
                            [
                                "    {",
                                "        float _fv = 0.0f;",
                                "        if (lane == 0) {",
                                f"            _fv = _prng_uniform(SEED_U32, step_u32, eu, {fr_chan}u, {_f32(grp_lo)}, {_f32(grp_hi)});",
                                "        }",
                                "        _fv = __shfl_sync(FULL_MASK, _fv, 0);",
                            ]
                        )
                        if len(grp_idxs) == ng:
                            lines.append(f"        for (int k = lane; k < {ng}; k += 32) {{")
                            lines.append(f"            const int _gid = kFgIds_{idx_gf}[k];")
                        else:
                            lines.append(
                                f"        for (int k = lane; k < {len(grp_idxs)}; k += 32) {{"
                            )
                            lines.append(
                                f"            const int _gid = kFgGrp_{idx_gf}_{ax_i}_{grp_i}[k];"
                            )
                        if gf_spec.operation == "abs":
                            out_val = "_fv"
                        elif gf_spec.operation == "add":
                            out_val = (
                                f"fmaxf(__ldg(def_geom_friction_ptr + _gid * 3 + {ax}) + _fv, 0.0f)"
                            )
                        else:
                            out_val = (
                                f"fmaxf(__ldg(def_geom_friction_ptr + _gid * 3 + {ax}) * _fv, 0.0f)"
                            )
                        lines.append(
                            f"            dr_geom_friction_ptr[(e * {reset_plan.ngeom_total} + _gid) * 3 + {ax}] = {out_val};"
                        )
                        lines.append("        }")
                        lines.append("    }")
                        fr_chan += 1
                else:
                    lines.extend(
                        [
                            f"    for (int k = lane; k < {ng}; k += 32) {{",
                            f"        const int _gid = kFgIds_{idx_gf}[k];",
                            f"        const float _fv = _prng_uniform(SEED_U32, step_u32, eu, {fr_chan}u + static_cast<uint32_t>(k), kFgLo_{idx_gf}_{ax_i}[k], kFgHi_{idx_gf}_{ax_i}[k]);",
                        ]
                    )
                    if gf_spec.operation == "abs":
                        out_val = "_fv"
                    elif gf_spec.operation == "add":
                        out_val = (
                            f"fmaxf(__ldg(def_geom_friction_ptr + _gid * 3 + {ax}) + _fv, 0.0f)"
                        )
                    else:
                        out_val = (
                            f"fmaxf(__ldg(def_geom_friction_ptr + _gid * 3 + {ax}) * _fv, 0.0f)"
                        )
                    lines.append(
                        f"        dr_geom_friction_ptr[(e * {reset_plan.ngeom_total} + _gid) * 3 + {ax}] = {out_val};"
                    )
                    lines.append("    }")
                    fr_chan += ng

        lines.extend(["}", ""])

    # ==================================================================
    # KERNEL 3c: cuda_masked_reset_prep_kernel (standard frames-based fallback)
    # ==================================================================
    if has_motion:
        assert mref is not None
        j_end = nj
        v_end = nj * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        p_lo = mref.pose_range_min
        p_hi = mref.pose_range_max
        v_lo = mref.velocity_range_min
        v_hi = mref.velocity_range_max
        j_lo, j_hi = mref.joint_pos_range
        jdb_lo, jdb_hi = mref.joint_default_position_range
        lines.extend(
            [
                f"__global__ __launch_bounds__({block_threads}, 4)",
                "void cuda_masked_reset_prep_kernel(",
                "    const uint8_t* __restrict__ mask_ptr,",
                "    const int32_t* __restrict__ frames_ptr,",
                "    const float* __restrict__ m_feat_ptr, int m_feat_stride,",
                "    const float* __restrict__ env_origins_ptr,",
                "    const float* __restrict__ soft_lim_ptr,",
                "    const int64_t* __restrict__ step_ctr_ptr,",
                "    float* __restrict__ jpos_out_ptr,",
                "    float* __restrict__ jvel_out_ptr,",
                "    float* __restrict__ root_out_ptr,",
                "    float* __restrict__ m_jpos_ptr,",
                "    float* __restrict__ m_jvel_ptr,",
                "    float* __restrict__ m_bpos_loc_ptr,",
                "    float* __restrict__ m_bquat_w_ptr,",
                "    float* __restrict__ m_blin_w_ptr,",
                "    float* __restrict__ m_bang_w_ptr,",
                "    float* __restrict__ m_bpos_w_ptr,",
                "    float* __restrict__ m_cmd_ptr,",
                "    float* __restrict__ jdb_ptr,",
                "    int N",
                ") {",
                "    const int warp_id = threadIdx.x >> 5;",
                "    const int lane = threadIdx.x & 31;",
                "    const int e = blockIdx.x * WARPS_PER_BLOCK + warp_id;",
                "    if (e >= N || mask_ptr[e] == 0u) return;",
                "    const uint32_t eu = static_cast<uint32_t>(e);",
                "    // Distinct domain tag avoids PRNG correlation with post_step and post_reset_obs.",
                "    const uint32_t step_u32 = static_cast<uint32_t>(*step_ctr_ptr) ^ 0xA5A5A5A5u;",
                "    const int64_t fr = static_cast<int64_t>(frames_ptr[e]);",
                "    const float* __restrict__ feat_row = m_feat_ptr + fr * m_feat_stride;",
                "    #pragma unroll",
                "    for (int j = lane; j < NJ; j += 32) {",
                "        const float _jp = __ldg(feat_row + j);",
                f"        const float _jv = __ldg(feat_row + {j_end} + j);",
                "        m_jpos_ptr[e * NJ + j] = _jp;",
                "        m_jvel_ptr[e * NJ + j] = _jv;",
                f"        m_cmd_ptr[e * {v_end} + j] = _jp;",
                f"        m_cmd_ptr[e * {v_end} + {j_end} + j] = _jv;",
                f"        const float _jn = _prng_uniform(SEED_U32, step_u32, eu, 32u + static_cast<uint32_t>(j), {_f32(j_lo)}, {_f32(j_hi)});",
                "        const float _lo = __ldg(soft_lim_ptr + j * 2 + 0);",
                "        const float _hi = __ldg(soft_lim_ptr + j * 2 + 1);",
                "        jpos_out_ptr[e * NJ + j] = fminf(fmaxf(_jp + _jn, _lo), _hi);",
                "        jvel_out_ptr[e * NJ + j] = _jv;",
            ]
        )
        if mref.has_joint_default_bias:
            lines.append(
                f"        jdb_ptr[e * NJ + j] = _prng_uniform(SEED_U32, step_u32, eu, "
                f"512u + static_cast<uint32_t>(j), {_f32(jdb_lo)}, {_f32(jdb_hi)});"
            )
        lines.extend(
            [
                "    }",
                "    float ox = 0.0f, oy = 0.0f, oz = 0.0f;",
                "    if (lane == 0) {",
                "        ox = __ldg(env_origins_ptr + e * 3 + 0);",
                "        oy = __ldg(env_origins_ptr + e * 3 + 1);",
                "        oz = __ldg(env_origins_ptr + e * 3 + 2);",
                "    }",
                "    ox = __shfl_sync(FULL_MASK, ox, 0);",
                "    oy = __shfl_sync(FULL_MASK, oy, 0);",
                "    oz = __shfl_sync(FULL_MASK, oz, 0);",
                "    #pragma unroll",
                "    for (int b = lane; b < NB_TRK; b += 32) {",
                "        const int _o3 = (e * NB_TRK + b) * 3;",
                "        const int _o4_idx = e * NB_TRK + b;",
                f"        const float _px = __ldg(feat_row + {v_end} + b * 3 + 0);",
                f"        const float _py = __ldg(feat_row + {v_end} + b * 3 + 1);",
                f"        const float _pz = __ldg(feat_row + {v_end} + b * 3 + 2);",
                f"        const float _qw = __ldg(feat_row + {bp_end} + b * 4 + 0);",
                f"        const float _qx = __ldg(feat_row + {bp_end} + b * 4 + 1);",
                f"        const float _qy = __ldg(feat_row + {bp_end} + b * 4 + 2);",
                f"        const float _qz = __ldg(feat_row + {bp_end} + b * 4 + 3);",
                f"        const float _lx = __ldg(feat_row + {bq_end} + b * 3 + 0);",
                f"        const float _ly = __ldg(feat_row + {bq_end} + b * 3 + 1);",
                f"        const float _lz = __ldg(feat_row + {bq_end} + b * 3 + 2);",
                f"        const float _ax = __ldg(feat_row + {bl_end} + b * 3 + 0);",
                f"        const float _ay = __ldg(feat_row + {bl_end} + b * 3 + 1);",
                f"        const float _az = __ldg(feat_row + {bl_end} + b * 3 + 2);",
                "        m_bpos_loc_ptr[_o3 + 0] = _px; m_bpos_loc_ptr[_o3 + 1] = _py; m_bpos_loc_ptr[_o3 + 2] = _pz;",
                "        m_bpos_w_ptr[_o3 + 0] = _px + ox; m_bpos_w_ptr[_o3 + 1] = _py + oy; m_bpos_w_ptr[_o3 + 2] = _pz + oz;",
                "        _store_f4(m_bquat_w_ptr, _o4_idx, make_float4(_qw, _qx, _qy, _qz));",
                "        m_blin_w_ptr[_o3 + 0] = _lx; m_blin_w_ptr[_o3 + 1] = _ly; m_blin_w_ptr[_o3 + 2] = _lz;",
                "        m_bang_w_ptr[_o3 + 0] = _ax; m_bang_w_ptr[_o3 + 1] = _ay; m_bang_w_ptr[_o3 + 2] = _az;",
                "        if (b == 0) {",
                f"            const float _dx = _prng_uniform(SEED_U32, step_u32, eu, 0u, {_f32(p_lo[0])}, {_f32(p_hi[0])});",
                f"            const float _dy = _prng_uniform(SEED_U32, step_u32, eu, 1u, {_f32(p_lo[1])}, {_f32(p_hi[1])});",
                f"            const float _dz = _prng_uniform(SEED_U32, step_u32, eu, 2u, {_f32(p_lo[2])}, {_f32(p_hi[2])});",
                f"            const float _dr = _prng_uniform(SEED_U32, step_u32, eu, 3u, {_f32(p_lo[3])}, {_f32(p_hi[3])});",
                f"            const float _dp = _prng_uniform(SEED_U32, step_u32, eu, 4u, {_f32(p_lo[4])}, {_f32(p_hi[4])});",
                f"            const float _dw = _prng_uniform(SEED_U32, step_u32, eu, 5u, {_f32(p_lo[5])}, {_f32(p_hi[5])});",
                "            float pqw, pqx, pqy, pqz, rqw, rqx, rqy, rqz;",
                "            _qeuler_xyz(_dr, _dp, _dw, pqw, pqx, pqy, pqz);",
                "            _qmul(pqw, pqx, pqy, pqz, _qw, _qx, _qy, _qz, rqw, rqx, rqy, rqz);",
                "            const float inv_qn = rsqrtf(rqw * rqw + rqx * rqx + rqy * rqy + rqz * rqz);",
                "            rqw *= inv_qn; rqx *= inv_qn; rqy *= inv_qn; rqz *= inv_qn;",
                f"            const float _vx = _prng_uniform(SEED_U32, step_u32, eu, 16u, {_f32(v_lo[0])}, {_f32(v_hi[0])});",
                f"            const float _vy = _prng_uniform(SEED_U32, step_u32, eu, 17u, {_f32(v_lo[1])}, {_f32(v_hi[1])});",
                f"            const float _vz = _prng_uniform(SEED_U32, step_u32, eu, 18u, {_f32(v_lo[2])}, {_f32(v_hi[2])});",
                f"            const float _wx = _prng_uniform(SEED_U32, step_u32, eu, 19u, {_f32(v_lo[3])}, {_f32(v_hi[3])});",
                f"            const float _wy = _prng_uniform(SEED_U32, step_u32, eu, 20u, {_f32(v_lo[4])}, {_f32(v_hi[4])});",
                f"            const float _wz = _prng_uniform(SEED_U32, step_u32, eu, 21u, {_f32(v_lo[5])}, {_f32(v_hi[5])});",
                "            root_out_ptr[e * 13 + 0] = _px + ox + _dx;",
                "            root_out_ptr[e * 13 + 1] = _py + oy + _dy;",
                "            root_out_ptr[e * 13 + 2] = _pz + oz + _dz;",
                "            root_out_ptr[e * 13 + 3] = rqw;",
                "            root_out_ptr[e * 13 + 4] = rqx;",
                "            root_out_ptr[e * 13 + 5] = rqy;",
                "            root_out_ptr[e * 13 + 6] = rqz;",
                "            root_out_ptr[e * 13 + 7] = _lx + _vx;",
                "            root_out_ptr[e * 13 + 8] = _ly + _vy;",
                "            root_out_ptr[e * 13 + 9] = _lz + _vz;",
                "            root_out_ptr[e * 13 + 10] = _ax + _wx;",
                "            root_out_ptr[e * 13 + 11] = _ay + _wy;",
                "            root_out_ptr[e * 13 + 12] = _az + _wz;",
                "        }",
                "    }",
                "}",
                "",
            ]
        )

    # ==================================================================
    # KERNEL 4: cuda_post_reset_obs_mega_kernel (10_post_reset_obs, 1 warp/env!)
    # ==================================================================
    lines.extend(
        [
            f"__global__ __launch_bounds__({block_threads}, 4)",
            "void cuda_post_reset_obs_mega_kernel(",
            "    const uint8_t* __restrict__ mask_ptr,",
            "    const float* __restrict__ qpos_ptr,",
            "    const float* __restrict__ qvel_ptr,",
            "    int qpos_stride, int qvel_stride,",
            "    const float* __restrict__ xpos_ptr,",
            "    const float* __restrict__ xquat_ptr,",
            "    const float* __restrict__ cvel_ptr,",
            "    const float* __restrict__ subtree_com_ptr,",
            "    const int64_t* __restrict__ body_ids_ptr,",
            "    const int64_t* __restrict__ body_root_ids_ptr,",
            "    const float* __restrict__ in_bpos_ptr,",
            "    const float* __restrict__ in_bquat_ptr,",
            "    const float* __restrict__ in_blin_ptr,",
            "    const float* __restrict__ in_bang_ptr,",
            "    const float* __restrict__ sensors_ptr, int sensor_stride,",
            "    const float* __restrict__ cur_act_ptr,",
            "    const float* __restrict__ def_jpos_ptr,",
            "    const float* __restrict__ def_jvel_ptr,",
            "    const float* __restrict__ encoder_bias_ptr,",
            "    const float* __restrict__ jdb_ptr,",
            "    const int64_t* __restrict__ step_ctr_ptr,",
            "    float* __restrict__ obs_actor_ptr,",
            "    float* __restrict__ obs_critic_ptr,",
            "    uint8_t* __restrict__ finite_ok_ptr,",
            "    const float* __restrict__ m_bpos_loc_ptr,",
            "    const float* __restrict__ m_bpos_w_ptr,",
            "    const float* __restrict__ m_bquat_w_ptr,",
            "    const float* __restrict__ m_cmd_ptr,",
            "    float* __restrict__ rb_pos_out_ptr,",
            "    float* __restrict__ rb_quat_out_ptr,",
            "    float* __restrict__ rb_lin_out_ptr,",
            "    float* __restrict__ rb_ang_out_ptr,",
            "    float* __restrict__ m_bpos_rel_ptr,",
            "    float* __restrict__ m_bquat_rel_ptr,",
            "    float* __restrict__ m_apos_b_ptr,",
            "    float* __restrict__ m_aori_b_ptr,",
            "    float* __restrict__ m_rbpos_b_ptr,",
            "    float* __restrict__ m_rbori_b_ptr,",
            "    const float* __restrict__ vel_cmd_ptr,",
            "    const float* __restrict__ gait_phase_ptr,",
            "    int N, int NB_ALL",
            ") {",
            "    const int warp_id = threadIdx.x >> 5;",
            "    const int lane = threadIdx.x & 31;",
            "    const int e = blockIdx.x * WARPS_PER_BLOCK + warp_id;",
            "    if (e >= N || mask_ptr[e] == 0u) return;",
            "    const uint32_t eu = static_cast<uint32_t>(e);",
            "    // Distinct domain tag avoids noise correlation with next step's post_step obs.",
            "    const uint32_t step_u32 = static_cast<uint32_t>(*step_ctr_ptr) ^ 0x5A5A5A5Au;",
            "    bool lane_ok = true;",
        ]
    )

    if has_motion:
        assert mref is not None
        if all_roots_same:
            lines.extend(
                [
                    "    float scom_x = 0.0f, scom_y = 0.0f, scom_z = 0.0f;",
                    "    if (lane == 0) {",
                    f"        const int _r3 = (e * NB_ALL + {common_root_id}) * 3;",
                    "        scom_x = subtree_com_ptr[_r3 + 0];",
                    "        scom_y = subtree_com_ptr[_r3 + 1];",
                    "        scom_z = subtree_com_ptr[_r3 + 2];",
                    "    }",
                    "    scom_x = __shfl_sync(FULL_MASK, scom_x, 0);",
                    "    scom_y = __shfl_sync(FULL_MASK, scom_y, 0);",
                    "    scom_z = __shfl_sync(FULL_MASK, scom_z, 0);",
                ]
            )
        if nb <= 32:
            lines.extend(
                [
                    "    float rb_px = 0.0f, rb_py = 0.0f, rb_pz = 0.0f;",
                    "    float rb_qw = 1.0f, rb_qx = 0.0f, rb_qy = 0.0f, rb_qz = 0.0f;",
                    "    float bpx = 0.0f, bpy = 0.0f, bpz = 0.0f;",
                    "    float bqw = 1.0f, bqx = 0.0f, bqy = 0.0f, bqz = 0.0f;",
                    "    if (lane < NB_TRK) {",
                    *(
                        ["        float rb_vx, rb_vy, rb_vz, rb_wx, rb_wy, rb_wz;"]
                        if not ir.lazy_metrics
                        else []
                    ),
                ]
            )
            lines.extend(
                _emit_lane_body_read(
                    "lane",
                    "        ",
                    load_vel=(not ir.lazy_metrics),
                    store_rb=(not ir.lazy_metrics),
                )
            )
            lines.extend(
                [
                    "        const int _o3 = (e * NB_TRK + lane) * 3;",
                    "        const int _o4_idx = e * NB_TRK + lane;",
                    "        bpx = m_bpos_loc_ptr[_o3 + 0];",
                    "        bpy = m_bpos_loc_ptr[_o3 + 1];",
                    "        bpz = m_bpos_loc_ptr[_o3 + 2];",
                    "        const float4 _mq = _load_f4(m_bquat_w_ptr, _o4_idx);",
                    "        bqw = _mq.x; bqx = _mq.y; bqy = _mq.z; bqz = _mq.w;",
                    "    }",
                    "    const float rapx = __shfl_sync(FULL_MASK, rb_px, ANCHOR_IDX);",
                    "    const float rapy = __shfl_sync(FULL_MASK, rb_py, ANCHOR_IDX);",
                    "    const float rapz = __shfl_sync(FULL_MASK, rb_pz, ANCHOR_IDX);",
                    "    const float raqw = __shfl_sync(FULL_MASK, rb_qw, ANCHOR_IDX);",
                    "    const float raqx = __shfl_sync(FULL_MASK, rb_qx, ANCHOR_IDX);",
                    "    const float raqy = __shfl_sync(FULL_MASK, rb_qy, ANCHOR_IDX);",
                    "    const float raqz = __shfl_sync(FULL_MASK, rb_qz, ANCHOR_IDX);",
                    "    const float mapx = __shfl_sync(FULL_MASK, bpx, ANCHOR_IDX);",
                    "    const float mapy = __shfl_sync(FULL_MASK, bpy, ANCHOR_IDX);",
                    "    const float mapz = __shfl_sync(FULL_MASK, bpz, ANCHOR_IDX);",
                    "    float dw = 1.0f, dz = 0.0f;",
                    "    if (lane == ANCHOR_IDX) {",
                    "        const int _a3 = (e * NB_TRK + ANCHOR_IDX) * 3;",
                    "        const float mwpx = m_bpos_w_ptr[_a3 + 0];",
                    "        const float mwpy = m_bpos_w_ptr[_a3 + 1];",
                    "        const float mwpz = m_bpos_w_ptr[_a3 + 2];",
                    "        float yw, yx, yy, yz;",
                    "        _qmul(raqw, raqx, raqy, raqz, bqw, -bqx, -bqy, -bqz, yw, yx, yy, yz);",
                    "        const float yaw = atan2f(2.0f * (yw * yz + yx * yy), 1.0f - 2.0f * (yy * yy + yz * yz));",
                    "        dw = cosf(0.25f * yaw);",
                    "        dz = sinf(0.25f * yaw);",
                    "        float apbx, apby, apbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, mwpx - rapx, mwpy - rapy, mwpz - rapz, apbx, apby, apbz);",
                    *(
                        [
                            "        m_apos_b_ptr[e * 3 + 0] = apbx;",
                            "        m_apos_b_ptr[e * 3 + 1] = apby;",
                            "        m_apos_b_ptr[e * 3 + 2] = apbz;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                    "        float aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, bqw, bqx, bqy, bqz, aqw, aqx, aqy, aqz);",
                    "        _qrot6(aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5);",
                    *(
                        [
                            "        m_aori_b_ptr[e * 6 + 0] = ao0;",
                            "        m_aori_b_ptr[e * 6 + 1] = ao1;",
                            "        m_aori_b_ptr[e * 6 + 2] = ao2;",
                            "        m_aori_b_ptr[e * 6 + 3] = ao3;",
                            "        m_aori_b_ptr[e * 6 + 4] = ao4;",
                            "        m_aori_b_ptr[e * 6 + 5] = ao5;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "motion_anchor_pos_b":
                    for c, vname in enumerate(("apbx", "apby", "apbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=False, indent="        "
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "motion_anchor_ori_b":
                    for c, vname in enumerate(("ao0", "ao1", "ao2", "ao3", "ao4", "ao5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=False, indent="        "
                            )
                        )
                        lines.append("        }")
            lines.extend(
                [
                    "    }",
                    "    dw = __shfl_sync(FULL_MASK, dw, ANCHOR_IDX);",
                    "    dz = __shfl_sync(FULL_MASK, dz, ANCHOR_IDX);",
                    "    if (lane < NB_TRK) {",
                    "        const int _o3 = (e * NB_TRK + lane) * 3;",
                    "        const int _o4_idx = e * NB_TRK + lane;",
                    "        const int _o6 = (e * NB_TRK + lane) * 6;",
                    "        float rqw, rqx, rqy, rqz;",
                    "        _qmul(dw, 0.0f, 0.0f, dz, bqw, bqx, bqy, bqz, rqw, rqx, rqy, rqz);",
                    "        _store_f4(m_bquat_rel_ptr, _o4_idx, make_float4(rqw, rqx, rqy, rqz));",
                    "        float rx, ry, rz;",
                    "        _qapply(dw, 0.0f, 0.0f, dz, bpx - mapx, bpy - mapy, bpz - mapz, rx, ry, rz);",
                    "        m_bpos_rel_ptr[_o3 + 0] = rx + rapx;",
                    "        m_bpos_rel_ptr[_o3 + 1] = ry + rapy;",
                    "        m_bpos_rel_ptr[_o3 + 2] = bpz;",
                    "        float pbx, pby, pbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, rb_px - rapx, rb_py - rapy, rb_pz - rapz, pbx, pby, pbz);",
                    *(
                        [
                            "        m_rbpos_b_ptr[_o3 + 0] = pbx;",
                            "        m_rbpos_b_ptr[_o3 + 1] = pby;",
                            "        m_rbpos_b_ptr[_o3 + 2] = pbz;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                    "        float oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, rb_qw, rb_qx, rb_qy, rb_qz, oqw, oqx, oqy, oqz);",
                    "        _qrot6(oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5);",
                    *(
                        [
                            "        m_rbori_b_ptr[_o6 + 0] = r0;",
                            "        m_rbori_b_ptr[_o6 + 1] = r1;",
                            "        m_rbori_b_ptr[_o6 + 2] = r2;",
                            "        m_rbori_b_ptr[_o6 + 3] = r3;",
                            "        m_rbori_b_ptr[_o6 + 4] = r4;",
                            "        m_rbori_b_ptr[_o6 + 5] = r5;",
                        ]
                        if not ir.lazy_metrics
                        else []
                    ),
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "robot_body_pos_b":
                    for c, vname in enumerate(("pbx", "pby", "pbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"lane * 3 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + lane * 3 + {c}",
                                "_v",
                                write_next=False,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "robot_body_ori_b":
                    for c, vname in enumerate(("r0", "r1", "r2", "r3", "r4", "r5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"lane * 6 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + lane * 6 + {c}",
                                "_v",
                                write_next=False,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
            lines.append("    }")
        else:
            # General 32 < NB_TRK <= 64 post-reset body loop
            lines.extend(
                [
                    "    for (int b = lane; b < NB_TRK; b += 32) {",
                    "        float rb_px, rb_py, rb_pz, rb_qw, rb_qx, rb_qy, rb_qz;",
                    "        float rb_vx, rb_vy, rb_vz, rb_wx, rb_wy, rb_wz;",
                ]
            )
            lines.extend(_emit_lane_body_read("b", "        ", load_vel=True, store_rb=True))
            lines.extend(
                [
                    "    }",
                    "    __syncwarp();",
                    "    float rapx = 0.0f, rapy = 0.0f, rapz = 0.0f;",
                    "    float raqw = 1.0f, raqx = 0.0f, raqy = 0.0f, raqz = 0.0f;",
                    "    float mapx = 0.0f, mapy = 0.0f, mapz = 0.0f, dw = 1.0f, dz = 0.0f;",
                    "    if (lane == 0) {",
                    "        const int _a3 = (e * NB_TRK + ANCHOR_IDX) * 3;",
                    "        const int _a4 = e * NB_TRK + ANCHOR_IDX;",
                    "        rapx = rb_pos_out_ptr[_a3 + 0]; rapy = rb_pos_out_ptr[_a3 + 1]; rapz = rb_pos_out_ptr[_a3 + 2];",
                    "        const float4 _raq = _load_f4(rb_quat_out_ptr, _a4);",
                    "        raqw = _raq.x; raqx = _raq.y; raqy = _raq.z; raqz = _raq.w;",
                    "        mapx = m_bpos_loc_ptr[_a3 + 0]; mapy = m_bpos_loc_ptr[_a3 + 1]; mapz = m_bpos_loc_ptr[_a3 + 2];",
                    "        const float mwpx = m_bpos_w_ptr[_a3 + 0], mwpy = m_bpos_w_ptr[_a3 + 1], mwpz = m_bpos_w_ptr[_a3 + 2];",
                    "        const float4 _maq = _load_f4(m_bquat_w_ptr, _a4);",
                    "        float yw, yx, yy, yz;",
                    "        _qmul(raqw, raqx, raqy, raqz, _maq.x, -_maq.y, -_maq.z, -_maq.w, yw, yx, yy, yz);",
                    "        const float yaw = atan2f(2.0f * (yw * yz + yx * yy), 1.0f - 2.0f * (yy * yy + yz * yz));",
                    "        dw = cosf(0.25f * yaw); dz = sinf(0.25f * yaw);",
                    "        float apbx, apby, apbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, mwpx - rapx, mwpy - rapy, mwpz - rapz, apbx, apby, apbz);",
                    "        m_apos_b_ptr[e * 3 + 0] = apbx; m_apos_b_ptr[e * 3 + 1] = apby; m_apos_b_ptr[e * 3 + 2] = apbz;",
                    "        float aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, _maq.x, _maq.y, _maq.z, _maq.w, aqw, aqx, aqy, aqz);",
                    "        _qrot6(aqw, aqx, aqy, aqz, ao0, ao1, ao2, ao3, ao4, ao5);",
                    "        m_aori_b_ptr[e * 6 + 0] = ao0; m_aori_b_ptr[e * 6 + 1] = ao1; m_aori_b_ptr[e * 6 + 2] = ao2;",
                    "        m_aori_b_ptr[e * 6 + 3] = ao3; m_aori_b_ptr[e * 6 + 4] = ao4; m_aori_b_ptr[e * 6 + 5] = ao5;",
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "motion_anchor_pos_b":
                    for c, vname in enumerate(("apbx", "apby", "apbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=False, indent="        "
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "motion_anchor_ori_b":
                    for c, vname in enumerate(("ao0", "ao1", "ao2", "ao3", "ao4", "ao5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"{c}u", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey, str(ot.offset + c), "_v", write_next=False, indent="        "
                            )
                        )
                        lines.append("        }")
            lines.extend(
                [
                    "    }",
                    "    rapx = __shfl_sync(FULL_MASK, rapx, 0); rapy = __shfl_sync(FULL_MASK, rapy, 0); rapz = __shfl_sync(FULL_MASK, rapz, 0);",
                    "    raqw = __shfl_sync(FULL_MASK, raqw, 0); raqx = __shfl_sync(FULL_MASK, raqx, 0); raqy = __shfl_sync(FULL_MASK, raqy, 0); raqz = __shfl_sync(FULL_MASK, raqz, 0);",
                    "    mapx = __shfl_sync(FULL_MASK, mapx, 0); mapy = __shfl_sync(FULL_MASK, mapy, 0); mapz = __shfl_sync(FULL_MASK, mapz, 0);",
                    "    dw = __shfl_sync(FULL_MASK, dw, 0); dz = __shfl_sync(FULL_MASK, dz, 0);",
                    "    for (int b = lane; b < NB_TRK; b += 32) {",
                    "        const int _o3 = (e * NB_TRK + b) * 3;",
                    "        const int _o4_idx = e * NB_TRK + b;",
                    "        const int _o6 = (e * NB_TRK + b) * 6;",
                    "        const float bpx = m_bpos_loc_ptr[_o3 + 0], bpy = m_bpos_loc_ptr[_o3 + 1], bpz = m_bpos_loc_ptr[_o3 + 2];",
                    "        const float4 _bq = _load_f4(m_bquat_w_ptr, _o4_idx);",
                    "        float rqw, rqx, rqy, rqz;",
                    "        _qmul(dw, 0.0f, 0.0f, dz, _bq.x, _bq.y, _bq.z, _bq.w, rqw, rqx, rqy, rqz);",
                    "        _store_f4(m_bquat_rel_ptr, _o4_idx, make_float4(rqw, rqx, rqy, rqz));",
                    "        float rx, ry, rz;",
                    "        _qapply(dw, 0.0f, 0.0f, dz, bpx - mapx, bpy - mapy, bpz - mapz, rx, ry, rz);",
                    "        m_bpos_rel_ptr[_o3 + 0] = rx + rapx; m_bpos_rel_ptr[_o3 + 1] = ry + rapy; m_bpos_rel_ptr[_o3 + 2] = bpz;",
                    "        const float _cbpx = rb_pos_out_ptr[_o3 + 0], _cbpy = rb_pos_out_ptr[_o3 + 1], _cbpz = rb_pos_out_ptr[_o3 + 2];",
                    "        float pbx, pby, pbz;",
                    "        _qapply_inv(raqw, raqx, raqy, raqz, _cbpx - rapx, _cbpy - rapy, _cbpz - rapz, pbx, pby, pbz);",
                    "        m_rbpos_b_ptr[_o3 + 0] = pbx; m_rbpos_b_ptr[_o3 + 1] = pby; m_rbpos_b_ptr[_o3 + 2] = pbz;",
                    "        const float4 _cbq = _load_f4(rb_quat_out_ptr, _o4_idx);",
                    "        float oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5;",
                    "        _qmul(raqw, -raqx, -raqy, -raqz, _cbq.x, _cbq.y, _cbq.z, _cbq.w, oqw, oqx, oqy, oqz);",
                    "        _qrot6(oqw, oqx, oqy, oqz, r0, r1, r2, r3, r4, r5);",
                    "        m_rbori_b_ptr[_o6 + 0] = r0; m_rbori_b_ptr[_o6 + 1] = r1; m_rbori_b_ptr[_o6 + 2] = r2;",
                    "        m_rbori_b_ptr[_o6 + 3] = r3; m_rbori_b_ptr[_o6 + 4] = r4; m_rbori_b_ptr[_o6 + 5] = r5;",
                ]
            )
            for gkey, ot in obs_terms_all:
                if ot.kind == "robot_body_pos_b":
                    for c, vname in enumerate(("pbx", "pby", "pbz")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"b * 3 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + b * 3 + {c}",
                                "_v",
                                write_next=False,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
                elif ot.kind == "robot_body_ori_b":
                    for c, vname in enumerate(("r0", "r1", "r2", "r3", "r4", "r5")):
                        lines.append(f"        {{ float _v = {vname};")
                        lines.extend(
                            _emit_obs_noise_clip_scale_cuda(
                                "_v", ot, "eu", f"b * 6 + {c}", "step_u32", "        "
                            )
                        )
                        lines.extend(
                            _emit_obs_store_cuda(
                                gkey,
                                f"{ot.offset} + b * 6 + {c}",
                                "_v",
                                write_next=False,
                                indent="        ",
                            )
                        )
                        lines.append("        }")
            lines.append("    }")

        # Post-reset motion command obs (read from m_cmd_ptr)
        motion_cmd_obs = [
            (gkey, ot)
            for gkey, ot in obs_terms_all
            if ot.kind == "generated_commands" and ot.command_name == mref.command_name
        ]
        if motion_cmd_obs:
            lines.append(f"    for (int k = lane; k < {nj * 2}; k += 32) {{")
            lines.append(f"        const float _cv = m_cmd_ptr[e * {nj * 2} + k];")
            for gkey, ot in motion_cmd_obs:
                lines.append("        { float _v = _cv;")
                lines.extend(
                    _emit_obs_noise_clip_scale_cuda("_v", ot, "eu", "k", "step_u32", "        ")
                )
                lines.extend(
                    _emit_obs_store_cuda(
                        gkey, f"{ot.offset} + k", "_v", write_next=False, indent="        "
                    )
                )
                lines.append("        }")
            lines.append("    }")

    lines.extend(
        _emit_joint_sensor_obs_block(write_next=False, step_expr="step_u32", use_regs_nj=False)
    )
    lines.extend(
        [
            "    if (!__all_sync(FULL_MASK, lane_ok)) {",
            "        if (lane == 0) *finite_ok_ptr = 0u;",
            "    }",
            "}",
            "",
        ]
    )

    # ==================================================================
    # KERNEL 5: vectorized float4 copy_next_to_obs helper (optional API)
    # ==================================================================
    lines.extend(
        [
            "__global__ __launch_bounds__(256, 4)",
            "void cuda_copy_f32_vec4_kernel(",
            "    const float* __restrict__ src,",
            "    float* __restrict__ dst,",
            "    int total_elems",
            ") {",
            "    const int tid = blockIdx.x * blockDim.x + threadIdx.x;",
            "    const bool aligned16 =",
            "        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&",
            "        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);",
            "    if (aligned16) {",
            "        const int vec_n = total_elems >> 2;",
            "        if (tid < vec_n) {",
            "            reinterpret_cast<float4*>(dst)[tid] = reinterpret_cast<const float4*>(src)[tid];",
            "        }",
            "        const int tail_base = vec_n << 2;",
            "        if (tid < total_elems - tail_base) {",
            "            dst[tail_base + tid] = src[tail_base + tid];",
            "        }",
            "    } else {",
            "        const int stride = gridDim.x * blockDim.x;",
            "        for (int i = tid; i < total_elems; i += stride) {",
            "            dst[i] = src[i];",
            "        }",
            "    }",
            "}",
            "",
        ]
    )

    # ==================================================================
    # HOST BINDINGS (PyTorch ATen launchers on current CUDA stream!)
    # ==================================================================
    lines.extend(
        [
            "// HOST_BINDINGS_BEGIN",
            "#include <torch/extension.h>",
            "#include <ATen/cuda/CUDAContext.h>",
            "",
            "static inline void _check_contig(const torch::Tensor& t, const char* name) {",
            '    TORCH_CHECK(t.is_contiguous(), "agent_cuda expected contiguous tensor for ", name);',
            "}",
            "",
            "static inline void _check_inner_contig(const torch::Tensor& t, const char* name) {",
            "    TORCH_CHECK(",
            "        t.dim() == 0 || t.stride(t.dim() - 1) == 1,",
            '        "agent_cuda expected unit inner stride for ", name',
            "    );",
            "}",
            "",
            "void launch_action_process(",
            "    torch::Tensor action, torch::Tensor prev_prev, torch::Tensor prev, torch::Tensor cur,",
            "    torch::Tensor term_raw, torch::Tensor term_prev_raw, torch::Tensor term_proc,",
            "    torch::Tensor offset, torch::Tensor scale, torch::Tensor clip,",
            "    torch::Tensor encoder_bias, torch::Tensor jdb, torch::Tensor ctrl,",
            "    torch::Tensor finite_ok, int64_t N",
            ") {",
            '    _check_contig(action, "action");',
            '    _check_contig(ctrl, "ctrl");',
            '    _check_contig(finite_ok, "finite_ok");',
            "    auto stream = at::cuda::getCurrentCUDAStream();",
            "    const int grid = static_cast<int>((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);",
            "    cuda_action_process_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(",
            "        action.data_ptr<float>(), prev_prev.data_ptr<float>(),",
            "        prev.data_ptr<float>(), cur.data_ptr<float>(),",
            "        term_raw.data_ptr<float>(), term_prev_raw.data_ptr<float>(),",
            "        term_proc.data_ptr<float>(), offset.data_ptr<float>(),",
            "        scale.data_ptr<float>(), clip.data_ptr<float>(),",
            "        encoder_bias.data_ptr<float>(), jdb.data_ptr<float>(),",
            "        ctrl.data_ptr<float>(), finite_ok.data_ptr<uint8_t>(),",
            "        static_cast<int>(N)",
            "    );",
            "}",
            "",
            "void launch_post_step_mega(",
            "    torch::Tensor qpos, torch::Tensor qvel, int64_t qpos_stride, int64_t qvel_stride,",
            "    torch::Tensor xpos, torch::Tensor xquat, torch::Tensor cvel, torch::Tensor scom,",
            "    torch::Tensor body_ids, torch::Tensor body_root_ids,",
            "    torch::Tensor in_bpos, torch::Tensor in_bquat, torch::Tensor in_blin, torch::Tensor in_bang,",
            "    torch::Tensor sensors, int64_t sensor_stride,",
            "    torch::Tensor ep_len, torch::Tensor steps,",
            "    torch::Tensor term_out, torch::Tensor trunc_out, torch::Tensor done_out,",
            "    torch::Tensor rew_out, torch::Tensor step_rew, torch::Tensor finite_ok,",
            "    torch::Tensor cur_act, torch::Tensor prev_act, torch::Tensor prev_prev_act,",
            "    torch::Tensor def_jpos, torch::Tensor def_jvel, torch::Tensor soft_lim,",
            "    torch::Tensor encoder_bias, torch::Tensor jdb,",
            "    torch::Tensor rew_weights, torch::Tensor pose_weights,",
            "    torch::Tensor env_origins, torch::Tensor step_ctr,",
            "    torch::Tensor next_actor, torch::Tensor next_critic,",
            "    torch::Tensor obs_actor, torch::Tensor obs_critic,",
            "    torch::Tensor m_feat, int64_t m_feat_stride, torch::Tensor m_fclip,",
            "    torch::Tensor m_tsteps, torch::Tensor m_cclip,",
            "    torch::Tensor m_jpos, torch::Tensor m_jvel,",
            "    torch::Tensor m_bpos_loc, torch::Tensor m_bpos_w, torch::Tensor m_bquat_w,",
            "    torch::Tensor m_blin_w, torch::Tensor m_bang_w, torch::Tensor m_cmd,",
            "    torch::Tensor rb_pos_out, torch::Tensor rb_quat_out, torch::Tensor rb_lin_out, torch::Tensor rb_ang_out,",
            "    torch::Tensor m_bpos_rel, torch::Tensor m_bquat_rel,",
            "    torch::Tensor m_apos_b, torch::Tensor m_aori_b, torch::Tensor m_rbpos_b, torch::Tensor m_rbori_b,",
            "    torch::Tensor fail_counts, torch::Tensor any_term_flag, torch::Tensor bin_failed,",
            "    torch::Tensor vel_cmd, torch::Tensor gait_phase,",
            "    int64_t N, int64_t NB_ALL, int64_t num_frames, int64_t bin_count,",
            "    double adaptive_alpha, int64_t do_adaptive",
            ") {",
            '    _check_inner_contig(qpos, "qpos");',
            '    _check_inner_contig(qvel, "qvel");',
            '    _check_inner_contig(sensors, "sensors");',
            '    _check_inner_contig(m_feat, "m_feat");',
            '    _check_contig(term_out, "term_out");',
            '    _check_contig(trunc_out, "trunc_out");',
            '    _check_contig(done_out, "done_out");',
            '    _check_contig(rew_out, "rew_out");',
            '    _check_contig(finite_ok, "finite_ok");',
            '    _check_contig(next_actor, "next_actor");',
            '    _check_contig(next_critic, "next_critic");',
            '    _check_contig(obs_actor, "obs_actor");',
            '    _check_contig(obs_critic, "obs_critic");',
            "    auto stream = at::cuda::getCurrentCUDAStream();",
            "    const int grid = static_cast<int>((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);",
            "    cuda_post_step_mega_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(",
            "        qpos.data_ptr<float>(), qvel.data_ptr<float>(),",
            "        static_cast<int>(qpos_stride), static_cast<int>(qvel_stride),",
            "        xpos.data_ptr<float>(), xquat.data_ptr<float>(),",
            "        cvel.data_ptr<float>(), scom.data_ptr<float>(),",
            "        body_ids.data_ptr<int64_t>(), body_root_ids.data_ptr<int64_t>(),",
            "        in_bpos.data_ptr<float>(), in_bquat.data_ptr<float>(),",
            "        in_blin.data_ptr<float>(), in_bang.data_ptr<float>(),",
            "        sensors.data_ptr<float>(), static_cast<int>(sensor_stride),",
            "        ep_len.data_ptr<int64_t>(), steps.data_ptr<int64_t>(),",
            "        term_out.data_ptr<uint8_t>(), trunc_out.data_ptr<uint8_t>(),",
            "        done_out.data_ptr<uint8_t>(), rew_out.data_ptr<float>(),",
            "        step_rew.data_ptr<float>(), finite_ok.data_ptr<uint8_t>(),",
            "        cur_act.data_ptr<float>(), prev_act.data_ptr<float>(), prev_prev_act.data_ptr<float>(),",
            "        def_jpos.data_ptr<float>(), def_jvel.data_ptr<float>(), soft_lim.data_ptr<float>(),",
            "        encoder_bias.data_ptr<float>(), jdb.data_ptr<float>(),",
            "        rew_weights.data_ptr<float>(), pose_weights.data_ptr<float>(),",
            "        env_origins.data_ptr<float>(), step_ctr.data_ptr<int64_t>(),",
            "        next_actor.data_ptr<float>(), next_critic.data_ptr<float>(),",
            "        obs_actor.data_ptr<float>(), obs_critic.data_ptr<float>(),",
            "        m_feat.data_ptr<float>(), static_cast<int>(m_feat_stride),",
            "        m_fclip.data_ptr<int32_t>(), m_tsteps.data_ptr<int32_t>(), m_cclip.data_ptr<int32_t>(),",
            "        m_jpos.data_ptr<float>(), m_jvel.data_ptr<float>(),",
            "        m_bpos_loc.data_ptr<float>(), m_bpos_w.data_ptr<float>(), m_bquat_w.data_ptr<float>(),",
            "        m_blin_w.data_ptr<float>(), m_bang_w.data_ptr<float>(), m_cmd.data_ptr<float>(),",
            "        rb_pos_out.data_ptr<float>(), rb_quat_out.data_ptr<float>(),",
            "        rb_lin_out.data_ptr<float>(), rb_ang_out.data_ptr<float>(),",
            "        m_bpos_rel.data_ptr<float>(), m_bquat_rel.data_ptr<float>(),",
            "        m_apos_b.data_ptr<float>(), m_aori_b.data_ptr<float>(),",
            "        m_rbpos_b.data_ptr<float>(), m_rbori_b.data_ptr<float>(),",
            "        fail_counts.data_ptr<int32_t>(), any_term_flag.data_ptr<int32_t>(),",
            "        vel_cmd.data_ptr<float>(), gait_phase.data_ptr<float>(),",
            "        static_cast<int>(N), static_cast<int>(NB_ALL),",
            "        static_cast<int>(num_frames), static_cast<int>(bin_count)",
            "    );",
            "    cuda_post_step_epilogue_kernel<<<1, 32, 0, stream>>>(",
            "        step_ctr.data_ptr<int64_t>(),",
            "        fail_counts.data_ptr<int32_t>(),",
            "        any_term_flag.data_ptr<int32_t>(),",
            "        bin_failed.data_ptr<float>(),",
            "        static_cast<int>(bin_count),",
            "        static_cast<float>(adaptive_alpha),",
            "        static_cast<int>(do_adaptive)",
            "    );",
            "}",
            "",
        ]
    )

    if has_motion and reset_plan.eligible:
        need_ext_cdf = reset_plan.sampling_mode == "adaptive" and (
            reset_plan.bin_count > 32 or reset_plan.adaptive_kernel_size > 1
        )
        lines.extend(
            [
                "void launch_fused_autoreset(",
                "    torch::Tensor reset_mask,",
                "    torch::Tensor m_feat, int64_t m_feat_stride, torch::Tensor m_fclip,",
                "    torch::Tensor bin_failed, torch::Tensor adaptive_kernel, torch::Tensor cdf_buf,",
                "    torch::Tensor env_origins, torch::Tensor soft_lim, torch::Tensor step_ctr,",
                "    torch::Tensor m_tsteps, torch::Tensor m_cclip,",
                "    torch::Tensor m_jpos, torch::Tensor m_jvel,",
                "    torch::Tensor m_bpos_loc, torch::Tensor m_bpos_w, torch::Tensor m_bquat_w,",
                "    torch::Tensor m_blin_w, torch::Tensor m_bang_w, torch::Tensor m_cmd,",
                "    torch::Tensor jdb,",
                "    torch::Tensor reset_qpos, torch::Tensor reset_qvel,",
                "    torch::Tensor encoder_bias, torch::Tensor dr_body_ipos,",
                "    torch::Tensor dr_geom_friction, torch::Tensor def_geom_friction,",
                "    torch::Tensor ep_len, torch::Tensor steps, torch::Tensor control,",
                "    torch::Tensor am_action, torch::Tensor am_prev_action, torch::Tensor am_prev_prev_action,",
                "    torch::Tensor term_raw, torch::Tensor term_prev_raw,",
                "    int64_t N",
                ") {",
                '    _check_contig(reset_mask, "reset_mask");',
                '    _check_inner_contig(m_feat, "m_feat");',
                '    _check_contig(reset_qpos, "reset_qpos");',
                '    _check_contig(reset_qvel, "reset_qvel");',
                "    auto stream = at::cuda::getCurrentCUDAStream();",
            ]
        )
        if need_ext_cdf:
            lines.extend(
                [
                    "    cuda_build_adaptive_cdf_kernel<<<1, 32, 0, stream>>>(",
                    "        bin_failed.data_ptr<float>(), adaptive_kernel.data_ptr<float>(),",
                    f"        cdf_buf.data_ptr<float>(), {reset_plan.bin_count}, "
                    f"{reset_plan.adaptive_kernel_size}, {_f32(reset_plan.adaptive_uniform_ratio)}",
                    "    );",
                ]
            )
        lines.extend(
            [
                "    const int grid = static_cast<int>((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);",
                "    cuda_fused_autoreset_mega_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(",
                "        reset_mask.data_ptr<uint8_t>(),",
                "        m_feat.data_ptr<float>(), static_cast<int>(m_feat_stride),",
                "        m_fclip.data_ptr<int32_t>(),",
                "        bin_failed.data_ptr<float>(), cdf_buf.data_ptr<float>(),",
                "        env_origins.data_ptr<float>(), soft_lim.data_ptr<float>(),",
                "        step_ctr.data_ptr<int64_t>(),",
                "        m_tsteps.data_ptr<int32_t>(), m_cclip.data_ptr<int32_t>(),",
                "        m_jpos.data_ptr<float>(), m_jvel.data_ptr<float>(),",
                "        m_bpos_loc.data_ptr<float>(), m_bpos_w.data_ptr<float>(), m_bquat_w.data_ptr<float>(),",
                "        m_blin_w.data_ptr<float>(), m_bang_w.data_ptr<float>(), m_cmd.data_ptr<float>(),",
                "        jdb.data_ptr<float>(),",
                "        reset_qpos.data_ptr<float>(), reset_qvel.data_ptr<float>(),",
                "        encoder_bias.data_ptr<float>(), dr_body_ipos.data_ptr<float>(),",
                "        dr_geom_friction.data_ptr<float>(), def_geom_friction.data_ptr<float>(),",
                "        ep_len.data_ptr<int64_t>(), steps.data_ptr<int64_t>(), control.data_ptr<float>(),",
                "        am_action.data_ptr<float>(), am_prev_action.data_ptr<float>(), am_prev_prev_action.data_ptr<float>(),",
                "        term_raw.data_ptr<float>(), term_prev_raw.data_ptr<float>(),",
                "        static_cast<int>(N)",
                "    );",
                "}",
                "",
            ]
        )

    if has_motion:
        lines.extend(
            [
                "void launch_masked_reset_prep(",
                "    torch::Tensor mask, torch::Tensor frames,",
                "    torch::Tensor m_feat, int64_t m_feat_stride,",
                "    torch::Tensor env_origins, torch::Tensor soft_lim, torch::Tensor step_ctr,",
                "    torch::Tensor jpos_out, torch::Tensor jvel_out, torch::Tensor root_out,",
                "    torch::Tensor m_jpos, torch::Tensor m_jvel, torch::Tensor m_bpos_loc,",
                "    torch::Tensor m_bquat_w, torch::Tensor m_blin_w, torch::Tensor m_bang_w,",
                "    torch::Tensor m_bpos_w, torch::Tensor m_cmd, torch::Tensor jdb, int64_t N",
                ") {",
                '    _check_contig(mask, "mask");',
                '    _check_contig(frames, "frames");',
                '    _check_inner_contig(m_feat, "m_feat");',
                '    _check_contig(jdb, "jdb");',
                "    auto stream = at::cuda::getCurrentCUDAStream();",
                "    const int grid = static_cast<int>((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);",
                "    cuda_masked_reset_prep_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(",
                "        mask.data_ptr<uint8_t>(), frames.data_ptr<int32_t>(),",
                "        m_feat.data_ptr<float>(), static_cast<int>(m_feat_stride),",
                "        env_origins.data_ptr<float>(), soft_lim.data_ptr<float>(), step_ctr.data_ptr<int64_t>(),",
                "        jpos_out.data_ptr<float>(), jvel_out.data_ptr<float>(), root_out.data_ptr<float>(),",
                "        m_jpos.data_ptr<float>(), m_jvel.data_ptr<float>(), m_bpos_loc.data_ptr<float>(),",
                "        m_bquat_w.data_ptr<float>(), m_blin_w.data_ptr<float>(), m_bang_w.data_ptr<float>(),",
                "        m_bpos_w.data_ptr<float>(), m_cmd.data_ptr<float>(), jdb.data_ptr<float>(), static_cast<int>(N)",
                "    );",
                "}",
                "",
            ]
        )

    lines.extend(
        [
            "void launch_post_reset_obs(",
            "    torch::Tensor mask,",
            "    torch::Tensor qpos, torch::Tensor qvel, int64_t qpos_stride, int64_t qvel_stride,",
            "    torch::Tensor xpos, torch::Tensor xquat, torch::Tensor cvel, torch::Tensor scom,",
            "    torch::Tensor body_ids, torch::Tensor body_root_ids,",
            "    torch::Tensor in_bpos, torch::Tensor in_bquat, torch::Tensor in_blin, torch::Tensor in_bang,",
            "    torch::Tensor sensors, int64_t sensor_stride,",
            "    torch::Tensor cur_act, torch::Tensor def_jpos, torch::Tensor def_jvel,",
            "    torch::Tensor encoder_bias, torch::Tensor jdb, torch::Tensor step_ctr,",
            "    torch::Tensor obs_actor, torch::Tensor obs_critic, torch::Tensor finite_ok,",
            "    torch::Tensor m_bpos_loc, torch::Tensor m_bpos_w, torch::Tensor m_bquat_w, torch::Tensor m_cmd,",
            "    torch::Tensor rb_pos_out, torch::Tensor rb_quat_out, torch::Tensor rb_lin_out, torch::Tensor rb_ang_out,",
            "    torch::Tensor m_bpos_rel, torch::Tensor m_bquat_rel,",
            "    torch::Tensor m_apos_b, torch::Tensor m_aori_b, torch::Tensor m_rbpos_b, torch::Tensor m_rbori_b,",
            "    torch::Tensor vel_cmd, torch::Tensor gait_phase,",
            "    int64_t N, int64_t NB_ALL",
            ") {",
            '    _check_contig(mask, "mask");',
            '    _check_inner_contig(qpos, "qpos");',
            '    _check_inner_contig(qvel, "qvel");',
            '    _check_inner_contig(sensors, "sensors");',
            '    _check_contig(obs_actor, "obs_actor");',
            '    _check_contig(obs_critic, "obs_critic");',
            '    _check_contig(finite_ok, "finite_ok");',
            "    auto stream = at::cuda::getCurrentCUDAStream();",
            "    const int grid = static_cast<int>((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);",
            "    cuda_post_reset_obs_mega_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(",
            "        mask.data_ptr<uint8_t>(),",
            "        qpos.data_ptr<float>(), qvel.data_ptr<float>(),",
            "        static_cast<int>(qpos_stride), static_cast<int>(qvel_stride),",
            "        xpos.data_ptr<float>(), xquat.data_ptr<float>(),",
            "        cvel.data_ptr<float>(), scom.data_ptr<float>(),",
            "        body_ids.data_ptr<int64_t>(), body_root_ids.data_ptr<int64_t>(),",
            "        in_bpos.data_ptr<float>(), in_bquat.data_ptr<float>(),",
            "        in_blin.data_ptr<float>(), in_bang.data_ptr<float>(),",
            "        sensors.data_ptr<float>(), static_cast<int>(sensor_stride),",
            "        cur_act.data_ptr<float>(), def_jpos.data_ptr<float>(), def_jvel.data_ptr<float>(),",
            "        encoder_bias.data_ptr<float>(), jdb.data_ptr<float>(), step_ctr.data_ptr<int64_t>(),",
            "        obs_actor.data_ptr<float>(), obs_critic.data_ptr<float>(), finite_ok.data_ptr<uint8_t>(),",
            "        m_bpos_loc.data_ptr<float>(), m_bpos_w.data_ptr<float>(), m_bquat_w.data_ptr<float>(), m_cmd.data_ptr<float>(),",
            "        rb_pos_out.data_ptr<float>(), rb_quat_out.data_ptr<float>(),",
            "        rb_lin_out.data_ptr<float>(), rb_ang_out.data_ptr<float>(),",
            "        m_bpos_rel.data_ptr<float>(), m_bquat_rel.data_ptr<float>(),",
            "        m_apos_b.data_ptr<float>(), m_aori_b.data_ptr<float>(),",
            "        m_rbpos_b.data_ptr<float>(), m_rbori_b.data_ptr<float>(),",
            "        vel_cmd.data_ptr<float>(), gait_phase.data_ptr<float>(),",
            "        static_cast<int>(N), static_cast<int>(NB_ALL)",
            "    );",
            "}",
            "",
            "void launch_copy_f32_vec4(torch::Tensor src, torch::Tensor dst) {",
            '    _check_contig(src, "src");',
            '    _check_contig(dst, "dst");',
            '    TORCH_CHECK(src.numel() == dst.numel(), "agent_cuda copy size mismatch");',
            "    auto stream = at::cuda::getCurrentCUDAStream();",
            "    const int total = static_cast<int>(src.numel());",
            "    const int vec_n = total >> 2;",
            "    const int work = vec_n > (total - (vec_n << 2)) ? vec_n : (total - (vec_n << 2));",
            "    if (work <= 0) return;",
            "    const int grid = (work + 255) / 256;",
            "    cuda_copy_f32_vec4_kernel<<<grid, 256, 0, stream>>>(",
            "        src.data_ptr<float>(), dst.data_ptr<float>(), total",
            "    );",
            "}",
            "",
        ]
    )

    # C++ PyBind11 declaration & module binding stub
    cpp_lines = [
        "#include <torch/extension.h>",
        "",
        "void launch_action_process(",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, int64_t);",
        "",
        "void launch_post_step_mega(",
        "    torch::Tensor, torch::Tensor, int64_t, int64_t,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, int64_t,",
        "    torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, int64_t, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor,",
        "    int64_t, int64_t, int64_t, int64_t, double, int64_t);",
        "",
        "void launch_post_reset_obs(",
        "    torch::Tensor,",
        "    torch::Tensor, torch::Tensor, int64_t, int64_t,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, int64_t,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
        "    torch::Tensor, torch::Tensor, int64_t, int64_t);",
        "",
        "void launch_copy_f32_vec4(torch::Tensor, torch::Tensor);",
    ]
    if has_motion and reset_plan.eligible:
        cpp_lines.extend(
            [
                "",
                "void launch_fused_autoreset(",
                "    torch::Tensor,",
                "    torch::Tensor, int64_t, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor,",
                "    torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, int64_t);",
            ]
        )
    if has_motion:
        cpp_lines.extend(
            [
                "",
                "void launch_masked_reset_prep(",
                "    torch::Tensor, torch::Tensor,",
                "    torch::Tensor, int64_t,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor,",
                "    torch::Tensor, torch::Tensor, torch::Tensor, int64_t);",
            ]
        )

    cpp_lines.extend(
        [
            "",
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {",
            '    m.def("launch_action_process", &launch_action_process, "Stage 0 action megakernel");',
            '    m.def("launch_post_step_mega", &launch_post_step_mega, "Fused Stage 3+4 post-step megakernel");',
            '    m.def("launch_post_reset_obs", &launch_post_reset_obs, "Stage 10 masked post-reset obs megakernel");',
            '    m.def("launch_copy_f32_vec4", &launch_copy_f32_vec4, "Vectorized float4 copy");',
        ]
    )
    if has_motion and reset_plan.eligible:
        cpp_lines.append(
            '    m.def("launch_fused_autoreset", &launch_fused_autoreset, "Fused Stage 5+6+8 autoreset megakernel");'
        )
    if has_motion:
        cpp_lines.append(
            '    m.def("launch_masked_reset_prep", &launch_masked_reset_prep, "Warp-cooperative masked reset prep");'
        )
    cpp_lines.append("}")

    return SynthesizedCudaSources(
        cuda_source="\n".join(lines) + "\n",
        cpp_source="\n".join(cpp_lines) + "\n",
    )


__all__ = ["SynthesizedCudaSources", "synthesize_cuda_sources"]
