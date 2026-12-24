"""Route B2 — Deterministic NVIDIA Warp Kernel Emitter from ``TaskIR``.

Emits standalone, content-addressed, disk-cached ``@wp.kernel`` modules directly
from ``TaskIR`` (1 CUDA thread per environment, inline stateless counter PRNG,
native CUDA/NVRTC compilation, zero-copy ``wp.from_torch`` view cache, and
stream-ordered ``wp.stream_from_torch`` launch for seamless ``torch.cuda.CUDAGraph``
capture). Enables direct RTX 4090 A/B comparison against Route A (Inductor) and
Route B1 (Triton).
"""

from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING, Any

import torch

from unilab.compiler.backends.inductor_backend import (
    InductorStageBackend,
    advance_velocity_command,
)
from unilab.compiler.backends.triton_emitter import (
    _load_cached_module,
    _triton_unsupported_reason,
)
from unilab.compiler.config import CompileCfg
from unilab.compiler.ir import ObsTermIR, TaskIR
from unilab.compiler.rng import (
    FLT_MAX_FINITE_BOUND,
    POST_RESET_PRNG_DOMAIN_TAG,
    WARP_PRNG_HELPER,
)
from unilab.compiler.tracer import CompiledBindings

if TYPE_CHECKING:
    from unilab.base.contracts.rollout import RolloutTensorBuffers

logger = logging.getLogger(__name__)


_WARP_MATH_HELPERS = (
    """
@wp.func
def _qmul_wxyz(q1: wp.vec4, q2: wp.vec4) -> wp.vec4:
    return wp.vec4(
        q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3],
        q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2],
        q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1],
        q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0],
    )


@wp.func
def _qconj_wxyz(q: wp.vec4) -> wp.vec4:
    return wp.vec4(q[0], -q[1], -q[2], -q[3])


@wp.func
def _qapply_wxyz(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return wp.vec3(
        v[0] + w * tx + y * tz - z * ty,
        v[1] + w * ty + z * tx - x * tz,
        v[2] + w * tz + x * ty - y * tx,
    )


@wp.func
def _qapply_inv_wxyz(q: wp.vec4, v: wp.vec3) -> wp.vec3:
    return _qapply_wxyz(_qconj_wxyz(q), v)


@wp.func
def _qerr_sq_wxyz(q1: wp.vec4, q2: wp.vec4) -> float:
    rel = _qmul_wxyz(_qconj_wxyz(q1), q2)
    xyz = wp.sqrt(rel[1] * rel[1] + rel[2] * rel[2] + rel[3] * rel[3])
    aw = wp.min(wp.abs(rel[0]), 1.0)
    ang = 2.0 * wp.atan2(xyz, aw)
    return ang * ang


@wp.func
def _qeuler_xyz_wxyz(roll: float, pitch: float, yaw: float) -> wp.vec4:
    cr = wp.cos(roll * 0.5)
    sr = wp.sin(roll * 0.5)
    cp = wp.cos(pitch * 0.5)
    sp = wp.sin(pitch * 0.5)
    cy = wp.cos(yaw * 0.5)
    sy = wp.sin(yaw * 0.5)
    return wp.vec4(
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


@wp.func
def _bezier_foot_h(phase: float, swing_height: float) -> float:
    two_pi = 6.283185307179586
    pi = 3.141592653589793
    v = phase + pi
    rem = v - wp.floor(v / two_pi) * two_pi
    x = rem / two_pi
    if x <= 0.5:
        st = wp.min(2.0 * x, 1.0)
        return swing_height * (st * st * st + 3.0 * st * st * (1.0 - st))
    sw = wp.max(2.0 * x - 1.0, 0.0)
    return swing_height * (1.0 - (sw * sw * sw + 3.0 * sw * sw * (1.0 - sw)))


@wp.func
def _is_finite_f32(x: float) -> int:
"""
    + f"    if x == x and wp.abs(x) < {FLT_MAX_FINITE_BOUND!r}:\n"
    + "        return 1\n"
    + "    return 0\n"
)


def _emit_wp_obs_noise_scale(
    var: str,
    term: ObsTermIR,
    env_u32: str,
    col_u32: str,
    indent: str,
) -> list[str]:
    lines: list[str] = []
    n = term.noise
    if n.dist == "uniform":
        lines.append(
            f"{indent}_nv = _prng_uniform(wp.uint32(SEED_U32), step_u32, {env_u32}, "
            f"wp.uint32({n.channel_offset}) + wp.uint32({col_u32}), {n.param0!r}, {n.param1!r})"
        )
        if n.operation == "add":
            lines.append(f"{indent}{var} = {var} + _nv")
        elif n.operation == "scale":
            lines.append(f"{indent}{var} = {var} * _nv")
        else:
            lines.append(f"{indent}{var} = _nv")
    elif n.dist == "gaussian":
        lines.append(
            f"{indent}_nv = _prng_normal(wp.uint32(SEED_U32), step_u32, {env_u32}, "
            f"wp.uint32({n.channel_offset}) + wp.uint32({col_u32}), {n.param0!r}, {n.param1!r})"
        )
        if n.operation == "add":
            lines.append(f"{indent}{var} = {var} + _nv")
        elif n.operation == "scale":
            lines.append(f"{indent}{var} = {var} * _nv")
        else:
            lines.append(f"{indent}{var} = _nv")
    if term.clip is not None:
        lines.append(f"{indent}{var} = wp.clamp({var}, {term.clip[0]!r}, {term.clip[1]!r})")
    if term.scale_scalar is not None:
        lines.append(f"{indent}{var} = {var} * {term.scale_scalar!r}")
    return lines


def _emit_warp_module_source(ir: TaskIR, seed: int) -> str:
    """Deterministically emit the complete NVIDIA Warp kernel module for ``ir``."""
    nj = ir.sim_state.num_joints
    qpos_start = ir.sim_state.qpos_start if ir.sim_state.qpos_start is not None else 0
    qvel_start = ir.sim_state.qvel_start if ir.sim_state.qvel_start is not None else 0
    mref = ir.motion_ref
    has_motion = mref is not None
    nb = mref.num_bodies if mref is not None else max(1, len(ir.sim_state.tracked_body_names))
    anchor_idx = mref.anchor_body_idx if mref is not None else 0
    has_jdb = bool(mref.has_joint_default_bias) if mref is not None else False
    use_dk = ir.sim_state.use_direct_kinematics
    sensor_offsets: list[int] = []
    s_acc = 0
    for w in ir.sim_state.sensor_widths:
        sensor_offsets.append(s_acc)
        s_acc += w

    single_act = (
        len(ir.actions) == 1
        and ir.actions[0].kind in ("joint_position", "motion_joint_position")
        and ir.actions[0].full_width_natural
        and ir.actions[0].scale_is_scalar
        and not ir.actions[0].has_clip
    )
    act_dim = ir.total_action_dim
    scale_dt = ir.step_dt if ir.scale_rewards_by_dt else 1.0

    lines: list[str] = [
        '"""Auto-generated deterministic NVIDIA Warp MDP megakernel module."""',
        "from __future__ import annotations",
        "",
        "import warp as wp",
        "",
        f"SEED_U32 = wp.constant(wp.uint32({int(seed) & 0x7FFFFFFF}))",
        WARP_PRNG_HELPER.strip(),
        "",
        _WARP_MATH_HELPERS.strip(),
        "",
    ]

    # ------------------------------------------------------------------
    # Kernel 1: action_process_wp (1 thread per env)
    # ------------------------------------------------------------------
    if single_act:
        act = ir.actions[0]
        lines.extend(
            [
                "@wp.kernel",
                "def action_process_wp(",
                "    action: wp.array2d(dtype=float),",
                "    prev_prev: wp.array2d(dtype=float),",
                "    prev: wp.array2d(dtype=float),",
                "    cur: wp.array2d(dtype=float),",
                "    term_raw: wp.array2d(dtype=float),",
                "    term_prev_raw: wp.array2d(dtype=float),",
                "    term_proc: wp.array2d(dtype=float),",
                "    offset_1d: wp.array(dtype=float),",
                "    encoder_bias: wp.array2d(dtype=float),",
                "    jdb: wp.array2d(dtype=float),",
                "    ctrl: wp.array2d(dtype=float),",
                "    finite_ok: wp.array(dtype=wp.uint8),",
                "):",
                "    e = wp.tid()",
                "    ok = int(1)",
                f"    for d in range({act_dim}):",
                "        a = action[e, d]",
                "        ok = ok & _is_finite_f32(a)",
                "        prev_prev[e, d] = prev[e, d]",
                "        prev[e, d] = cur[e, d]",
                "        cur[e, d] = a",
            ]
        )
        if act.kind == "motion_joint_position":
            lines.append("        old_raw = term_raw[e, d]")
            lines.append("        term_prev_raw[e, d] = old_raw")
            lines.append("        term_raw[e, d] = a")
            src_var = "old_raw" if act.simulate_action_latency else "a"
        else:
            lines.append("        term_raw[e, d] = a")
            src_var = "a"
        lines.append(f"        proc = {src_var} * {act.scale_scalar!r} + offset_1d[d]")
        lines.append("        term_proc[e, d] = proc")
        if act.has_joint_default_bias:
            lines.append("        c = proc + (jdb[e, d] - encoder_bias[e, d])")
        else:
            lines.append("        c = proc - encoder_bias[e, d]")
        lines.extend(
            [
                "        ctrl[e, d] = c",
                "        ok = ok & _is_finite_f32(c)",
                "    if ok == 0:",
                "        finite_ok[0] = wp.uint8(0)",
                "",
            ]
        )

    def _wp_body_read(b_expr: str, indent: str, prefix: str = "rb") -> list[str]:
        if use_dk:
            return [
                f"{indent}_bid = body_ids[{b_expr}]",
                f"{indent}_rid = body_root_ids[{b_expr}]",
                f"{indent}{prefix}_pos = wp.vec3(xpos[e, _bid, 0], xpos[e, _bid, 1], xpos[e, _bid, 2])",
                f"{indent}{prefix}_quat = wp.vec4(xquat[e, _bid, 0], xquat[e, _bid, 1], xquat[e, _bid, 2], xquat[e, _bid, 3])",
                f"{indent}{prefix}_ang = wp.vec3(cvel[e, _bid, 0], cvel[e, _bid, 1], cvel[e, _bid, 2])",
                f"{indent}_clin = wp.vec3(cvel[e, _bid, 3], cvel[e, _bid, 4], cvel[e, _bid, 5])",
                f"{indent}_rcom = wp.vec3(subtree_com[e, _rid, 0], subtree_com[e, _rid, 1], subtree_com[e, _rid, 2])",
                f"{indent}{prefix}_lin = _clin - wp.cross({prefix}_pos - _rcom, {prefix}_ang)",
            ]
        return [
            f"{indent}{prefix}_pos = wp.vec3(in_bpos[e, {b_expr}, 0], in_bpos[e, {b_expr}, 1], in_bpos[e, {b_expr}, 2])",
            f"{indent}{prefix}_quat = wp.vec4(in_bquat[e, {b_expr}, 0], in_bquat[e, {b_expr}, 1], in_bquat[e, {b_expr}, 2], in_bquat[e, {b_expr}, 3])",
            f"{indent}{prefix}_lin = wp.vec3(in_blin[e, {b_expr}, 0], in_blin[e, {b_expr}, 1], in_blin[e, {b_expr}, 2])",
            f"{indent}{prefix}_ang = wp.vec3(in_bang[e, {b_expr}, 0], in_bang[e, {b_expr}, 1], in_bang[e, {b_expr}, 2])",
        ]

    # ------------------------------------------------------------------
    # Kernel 2a: post_step_term_rew_wp (1 thread per env)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "@wp.kernel",
            "def post_step_term_rew_wp(",
            "    qpos: wp.array2d(dtype=float),",
            "    qvel: wp.array2d(dtype=float),",
            "    xpos: wp.array3d(dtype=float),",
            "    xquat: wp.array3d(dtype=float),",
            "    cvel: wp.array3d(dtype=float),",
            "    subtree_com: wp.array3d(dtype=float),",
            "    body_ids: wp.array(dtype=wp.int64),",
            "    body_root_ids: wp.array(dtype=wp.int64),",
            "    in_bpos: wp.array3d(dtype=float),",
            "    in_bquat: wp.array3d(dtype=float),",
            "    in_blin: wp.array3d(dtype=float),",
            "    in_bang: wp.array3d(dtype=float),",
            "    sensors: wp.array2d(dtype=float),",
            "    ep_len: wp.array(dtype=wp.int64),",
            "    steps: wp.array(dtype=wp.int64),",
            "    term_out: wp.array(dtype=wp.uint8),",
            "    trunc_out: wp.array(dtype=wp.uint8),",
            "    done_out: wp.array(dtype=wp.uint8),",
            "    rew_out: wp.array(dtype=float),",
            "    step_rew: wp.array2d(dtype=float),",
            "    finite_ok: wp.array(dtype=wp.uint8),",
            "    cur_act: wp.array2d(dtype=float),",
            "    prev_act: wp.array2d(dtype=float),",
            "    def_jpos: wp.array(dtype=float),",
            "    soft_lim: wp.array2d(dtype=float),",
            "    rew_weights: wp.array(dtype=float),",
            "    pose_weights: wp.array(dtype=float),",
            "    m_bpos_w: wp.array3d(dtype=float),",
            "    m_bquat_w: wp.array3d(dtype=float),",
            "    m_blin_w: wp.array3d(dtype=float),",
            "    m_bang_w: wp.array3d(dtype=float),",
            "    m_bpos_rel: wp.array3d(dtype=float),",
            "    m_bquat_rel: wp.array3d(dtype=float),",
            "    m_tsteps: wp.array(dtype=wp.int32),",
            "    m_clip_ends: wp.array(dtype=wp.int32),",
            "    rb_pos_out: wp.array3d(dtype=float),",
            "    rb_quat_out: wp.array3d(dtype=float),",
            "    rb_lin_out: wp.array3d(dtype=float),",
            "    rb_ang_out: wp.array3d(dtype=float),",
            "    vel_cmd: wp.array2d(dtype=float),",
            "    gait_phase: wp.array2d(dtype=float),",
            "):",
            "    e = wp.tid()",
            "    sv = steps[e] + wp.int64(1)",
            "    steps[e] = sv",
            "    ep_len[e] = sv",
            "    is_term = int(0)",
            "    is_trunc = int(0)",
            "    rew = float(0.0)",
        ]
    )

    if ir.gait_phase is not None:
        lines.extend(
            [
                "    _two_pi = 6.283185307179586",
                f"    _gp0 = gait_phase[e, 0] + {ir.gait_phase.delta!r}",
                f"    _gp1 = gait_phase[e, 1] + {ir.gait_phase.delta!r}",
                "    _gp0 = _gp0 - wp.floor(_gp0 / _two_pi) * _two_pi",
                "    _gp1 = _gp1 - wp.floor(_gp1 / _two_pi) * _two_pi",
                "    gait_phase[e, 0] = _gp0",
                "    gait_phase[e, 1] = _gp1",
            ]
        )

    if has_motion:
        active_rews = ir.active_rewards()
        rew_kinds = {r.kind: r for r in active_rews}
        undesired_r = rew_kinds.get("undesired_body_contacts")
        undesired_mask = 0
        undesired_thresh = 0.05
        if undesired_r is not None:
            for bi in undesired_r.body_subset:
                undesired_mask |= 1 << bi
            undesired_thresh = float(undesired_r.params["threshold"])
        bad_bz_t = next((t for t in ir.terminations if t.kind == "bad_motion_body_pos_z"), None)
        bad_bz_mask = 0
        bad_bz_thresh = 0.5
        if bad_bz_t is not None:
            for bi in bad_bz_t.body_subset:
                bad_bz_mask |= 1 << bi
            bad_bz_thresh = float(bad_bz_t.params["threshold"])

        lines.extend(
            [
                "    acc_bpos_err = float(0.0)",
                "    acc_bori_err = float(0.0)",
                "    acc_blin_err = float(0.0)",
                "    acc_bang_err = float(0.0)",
                "    acc_undesired = float(0.0)",
                "    bad_body_z = int(0)",
                "    anchor_pos_sq = float(0.0)",
                "    anchor_dz = float(0.0)",
                "    anchor_ori_sq = float(0.0)",
                "    anchor_ori_zdiff = float(0.0)",
                f"    for b in range({nb}):",
            ]
        )
        lines.extend(_wp_body_read("b", "        ", "rb"))
        lines.extend(
            [
                "        rb_pos_out[e, b, 0] = rb_pos[0]",
                "        rb_pos_out[e, b, 1] = rb_pos[1]",
                "        rb_pos_out[e, b, 2] = rb_pos[2]",
                "        rb_quat_out[e, b, 0] = rb_quat[0]",
                "        rb_quat_out[e, b, 1] = rb_quat[1]",
                "        rb_quat_out[e, b, 2] = rb_quat[2]",
                "        rb_quat_out[e, b, 3] = rb_quat[3]",
                "        rb_lin_out[e, b, 0] = rb_lin[0]",
                "        rb_lin_out[e, b, 1] = rb_lin[1]",
                "        rb_lin_out[e, b, 2] = rb_lin[2]",
                "        rb_ang_out[e, b, 0] = rb_ang[0]",
                "        rb_ang_out[e, b, 1] = rb_ang[1]",
                "        rb_ang_out[e, b, 2] = rb_ang[2]",
                "        _dp = wp.vec3(m_bpos_rel[e, b, 0], m_bpos_rel[e, b, 1], m_bpos_rel[e, b, 2]) - rb_pos",
                "        acc_bpos_err = acc_bpos_err + wp.dot(_dp, _dp)",
                "        _rq = wp.vec4(m_bquat_rel[e, b, 0], m_bquat_rel[e, b, 1], m_bquat_rel[e, b, 2], m_bquat_rel[e, b, 3])",
                "        acc_bori_err = acc_bori_err + _qerr_sq_wxyz(_rq, rb_quat)",
                "        _dv = wp.vec3(m_blin_w[e, b, 0], m_blin_w[e, b, 1], m_blin_w[e, b, 2]) - rb_lin",
                "        acc_blin_err = acc_blin_err + wp.dot(_dv, _dv)",
                "        _dw = wp.vec3(m_bang_w[e, b, 0], m_bang_w[e, b, 1], m_bang_w[e, b, 2]) - rb_ang",
                "        acc_bang_err = acc_bang_err + wp.dot(_dw, _dw)",
            ]
        )
        if undesired_mask:
            lines.extend(
                [
                    f"        if (({undesired_mask} >> b) & 1) != 0 and rb_pos[2] < {undesired_thresh!r}:",
                    "            acc_undesired = acc_undesired + 1.0",
                ]
            )
        if bad_bz_mask:
            lines.extend(
                [
                    f"        if (({bad_bz_mask} >> b) & 1) != 0 and wp.abs(_dp[2]) > {bad_bz_thresh!r}:",
                    "            bad_body_z = int(1)",
                ]
            )
        lines.extend(
            [
                f"        if b == {anchor_idx}:",
                "            _ad = wp.vec3(m_bpos_w[e, b, 0], m_bpos_w[e, b, 1], m_bpos_w[e, b, 2]) - rb_pos",
                "            anchor_pos_sq = wp.dot(_ad, _ad)",
                "            anchor_dz = wp.abs(_ad[2])",
                "            _mq = wp.vec4(m_bquat_w[e, b, 0], m_bquat_w[e, b, 1], m_bquat_w[e, b, 2], m_bquat_w[e, b, 3])",
                "            anchor_ori_sq = _qerr_sq_wxyz(_mq, rb_quat)",
                "            _mz = 2.0 * (_mq[1] * _mq[1] + _mq[2] * _mq[2]) - 1.0",
                "            _rz = 2.0 * (rb_quat[1] * rb_quat[1] + rb_quat[2] * rb_quat[2]) - 1.0",
                "            anchor_ori_zdiff = wp.abs(_mz - _rz)",
            ]
        )
    elif any(t.kind == "g1_base_height_below_min" for t in ir.terminations) or any(
        r.kind == "base_height_l2" for r in ir.active_rewards()
    ):
        lines.extend(_wp_body_read("0", "    ", "root"))

    # Terminations
    for t in ir.terminations:
        if t.kind == "opaque":
            continue
        dst = "is_trunc" if t.is_timeout else "is_term"
        if t.kind == "time_out":
            lines.append(f"    if sv >= wp.int64({ir.max_episode_length}):")
            lines.append(f"        {dst} = int(1)")
        elif t.kind == "motion_clip_end":
            lines.append("    if m_tsteps[e] >= m_clip_ends[e]:")
            lines.append(f"        {dst} = int(1)")
        elif t.kind == "bad_anchor_pos_z":
            lines.append(f"    if anchor_dz > {float(t.params['threshold'])!r}:")
            lines.append(f"        {dst} = int(1)")
        elif t.kind == "bad_anchor_ori":
            lines.append(f"    if anchor_ori_zdiff > {float(t.params['threshold'])!r}:")
            lines.append(f"        {dst} = int(1)")
        elif t.kind == "bad_motion_body_pos_z":
            lines.append("    if bad_body_z != 0:")
            lines.append(f"        {dst} = int(1)")
        elif t.kind == "g1_tilt_exceeded":
            soff = sensor_offsets[t.sensor_index]
            lines.append(
                f"    if wp.acos(wp.clamp(sensors[e, {soff + 2}], -1.0, 1.0)) > {float(t.params['max_tilt_rad'])!r}:"
            )
            lines.append(f"        {dst} = int(1)")
        elif t.kind == "g1_base_height_below_min":
            lines.append(f"    if root_pos[2] < {float(t.params['minimum_height'])!r}:")
            lines.append(f"        {dst} = int(1)")
        else:
            raise NotImplementedError(f"Warp emitter does not support termination kind {t.kind!r}")

    if ir.is_finite_horizon:
        lines.append("    is_term = is_term | is_trunc")
        lines.append("    is_trunc = int(0)")
    lines.extend(
        [
            "    is_done = is_term | is_trunc",
            "    term_out[e] = wp.uint8(is_term)",
            "    trunc_out[e] = wp.uint8(is_trunc)",
            "    done_out[e] = wp.uint8(is_done)",
        ]
    )

    # Rewards
    for r in ir.active_rewards():
        if r.kind == "opaque":
            continue
        raw_w_expr = (
            f"rew_weights[{r.term_index}]" if ir.has_dynamic_reward_weights else f"{r.weight!r}"
        )
        if r.kind == "motion_global_anchor_pos_exp":
            inv = 1.0 / (float(r.params["std"]) ** 2)
            lines.append(f"    _rv = wp.exp(-anchor_pos_sq * {inv!r})")
        elif r.kind == "motion_global_anchor_ori_exp":
            inv = 1.0 / (float(r.params["std"]) ** 2)
            lines.append(f"    _rv = wp.exp(-anchor_ori_sq * {inv!r})")
        elif r.kind == "motion_rel_body_pos_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = wp.exp(-acc_bpos_err * {inv!r})")
        elif r.kind == "motion_rel_body_ori_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = wp.exp(-acc_bori_err * {inv!r})")
        elif r.kind == "motion_global_body_lin_vel_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = wp.exp(-acc_blin_err * {inv!r})")
        elif r.kind == "motion_global_body_ang_vel_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = wp.exp(-acc_bang_err * {inv!r})")
        elif r.kind == "undesired_body_contacts":
            lines.append("    _rv = acc_undesired")
        elif r.kind == "action_rate_l2":
            lines.extend(
                [
                    "    _ar = float(0.0)",
                    f"    for _a in range({act_dim}):",
                    "        _da = cur_act[e, _a] - prev_act[e, _a]",
                    "        _ar = _ar + _da * _da",
                    "    _rv = _ar",
                ]
            )
        elif r.kind == "motion_joint_pos_limits":
            lines.extend(
                [
                    "    _jl = float(0.0)",
                    f"    for _j in range({nj}):",
                    f"        _jp = qpos[e, {qpos_start} + _j]",
                    "        _v = wp.max(soft_lim[_j, 0] - _jp, 0.0) + wp.max(_jp - soft_lim[_j, 1], 0.0)",
                    "        _jl = _jl + _v * _v",
                    "    _rv = _jl",
                ]
            )
        elif r.kind == "track_lin_vel_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            inv = 1.0 / float(r.params["sigma"])
            lines.extend(
                [
                    f"    _dx = vel_cmd[e, 0] - sensors[e, {soff + 0}]",
                    f"    _dy = vel_cmd[e, 1] - sensors[e, {soff + 1}]",
                    f"    _rv = wp.exp(-(_dx * _dx + _dy * _dy) * {inv!r})",
                ]
            )
        elif r.kind == "track_ang_vel_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            inv = 1.0 / float(r.params["sigma"])
            lines.extend(
                [
                    f"    _dz = vel_cmd[e, 2] - sensors[e, {soff + 2}]",
                    f"    _rv = wp.exp(-(_dz * _dz) * {inv!r})",
                ]
            )
        elif r.kind == "ang_vel_xy_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.append(
                f"    _rv = sensors[e, {soff}] * sensors[e, {soff}] + sensors[e, {soff + 1}] * sensors[e, {soff + 1}]"
            )
        elif r.kind == "lin_vel_z_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.append(f"    _rv = sensors[e, {soff + 2}] * sensors[e, {soff + 2}]")
        elif r.kind == "orientation_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.append(
                f"    _rv = sensors[e, {soff}] * sensors[e, {soff}] + sensors[e, {soff + 1}] * sensors[e, {soff + 1}]"
            )
        elif r.kind == "base_height_l2":
            lines.append(f"    _bh = root_pos[2] - {float(r.params['target_height'])!r}")
            lines.append("    _rv = _bh * _bh")
        elif r.kind == "weighted_pose":
            lines.extend(
                [
                    "    _wp = float(0.0)",
                    f"    for _j in range({nj}):",
                    f"        _dj = qpos[e, {qpos_start} + _j] - def_jpos[_j]",
                    "        _wp = _wp + pose_weights[_j] * _dj * _dj",
                    "    _rv = _wp",
                ]
            )
        elif r.kind == "penalty_feet_ori":
            sl = sensor_offsets[r.sensor_indices[0]]
            sr = sensor_offsets[r.sensor_indices[1]]
            lines.append(
                f"    _rv = sensors[e, {sl + 1}] * sensors[e, {sl + 1}] + sensors[e, {sl + 2}] * sensors[e, {sl + 2}] + sensors[e, {sr + 1}] * sensors[e, {sr + 1}] + sensors[e, {sr + 2}] * sensors[e, {sr + 2}]"
            )
        elif r.kind == "feet_phase":
            sl = sensor_offsets[r.sensor_indices[0]]
            sr = sensor_offsets[r.sensor_indices[1]]
            sv = sensor_offsets[r.sensor_indices[2]]
            inv = 1.0 / float(r.params["sigma"])
            sh = float(r.params["swing_height"])
            mfs = float(r.params["min_forward_speed"])
            lines.extend(
                [
                    f"    _lt = _bezier_foot_h(_gp0, {sh!r})",
                    f"    _rt = _bezier_foot_h(_gp1, {sh!r})",
                    f"    _fe = (sensors[e, {sl + 2}] - _lt) * (sensors[e, {sl + 2}] - _lt) + (sensors[e, {sr + 2}] - _rt) * (sensors[e, {sr + 2}] - _rt)",
                    "    _rv = float(0.0)",
                    f"    if wp.max(sensors[e, {sv}], 0.0) >= {mfs!r}:",
                    f"        _rv = wp.exp(-_fe * {inv!r})",
                ]
            )
        elif r.kind == "alive":
            lines.append("    _rv = float(1.0)")
        elif r.kind == "is_alive":
            lines.append("    _rv = float(1 - is_term)")
        elif r.kind == "is_terminated":
            lines.append("    _rv = float(is_term)")
        else:
            raise NotImplementedError(f"Warp emitter does not support reward kind {r.kind!r}")
        lines.extend(
            [
                f"    _rw_unscaled = _rv * {raw_w_expr}",
                f"    step_rew[e, {r.term_index}] = _rw_unscaled",
                f"    rew = rew + _rw_unscaled * {scale_dt!r}",
            ]
        )

    lines.extend(
        [
            "    rew_out[e] = rew",
            "    if _is_finite_f32(rew) == 0:",
            "        finite_ok[0] = wp.uint8(0)",
            "",
        ]
    )

    def _emit_wp_obs_block(indent: str, write_next: bool) -> list[str]:
        out: list[str] = [f"{indent}_ok = int(1)", f"{indent}eu = wp.uint32(e)"]

        def _store(gkey: str, col_expr: str, v: str, st_ind: str) -> None:
            if gkey == "obs":
                if write_next:
                    out.append(f"{st_ind}next_actor[e, {col_expr}] = {v}")
                out.append(f"{st_ind}obs_actor[e, {col_expr}] = {v}")
            else:
                if write_next:
                    out.append(f"{st_ind}next_critic[e, {col_expr}] = {v}")
                out.append(f"{st_ind}obs_critic[e, {col_expr}] = {v}")
            out.append(f"{st_ind}_ok = _ok & _is_finite_f32({v})")

        for group in ir.obs_groups:
            gkey = group.output_key
            for term in group.terms:
                if term.kind == "opaque":
                    continue
                off = term.offset
                w = term.width
                if term.kind == "generated_commands":
                    src = (
                        "m_cmd"
                        if (mref is not None and term.command_name == mref.command_name)
                        else "vel_cmd"
                    )
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(f"{indent}    _v = {src}[e, _k]")
                    out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", "_k", indent + "    "))
                    _store(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "motion_anchor_pos_b":
                    for c in range(3):
                        out.append(f"{indent}_v = m_apos_b[e, {c}]")
                        out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", str(c), indent))
                        _store(gkey, str(off + c), "_v", indent)
                elif term.kind == "motion_anchor_ori_b":
                    for c in range(6):
                        out.append(f"{indent}_v = m_aori_b[e, {c}]")
                        out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", str(c), indent))
                        _store(gkey, str(off + c), "_v", indent)
                elif term.kind == "robot_body_pos_b":
                    out.append(f"{indent}for _b in range({nb}):")
                    out.append(f"{indent}    for _c in range(3):")
                    out.append(f"{indent}        _k = _b * 3 + _c")
                    out.append(f"{indent}        _v = m_rbpos_b[e, _b, _c]")
                    out.extend(
                        _emit_wp_obs_noise_scale("_v", term, "eu", "_k", indent + "        ")
                    )
                    _store(gkey, f"{off} + _k", "_v", indent + "        ")
                elif term.kind == "robot_body_ori_b":
                    out.append(f"{indent}for _b in range({nb}):")
                    out.append(f"{indent}    for _c in range(6):")
                    out.append(f"{indent}        _k = _b * 6 + _c")
                    out.append(f"{indent}        _v = m_rbori_b[e, _b, _c]")
                    out.extend(
                        _emit_wp_obs_noise_scale("_v", term, "eu", "_k", indent + "        ")
                    )
                    _store(gkey, f"{off} + _k", "_v", indent + "        ")
                elif term.kind in ("builtin_sensor", "projected_gravity_from_sensor"):
                    soff = sensor_offsets[term.sensor_index]
                    sign = "-" if term.kind == "projected_gravity_from_sensor" else ""
                    for c in range(w):
                        out.append(f"{indent}_v = {sign}sensors[e, {soff + c}]")
                        out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", str(c), indent))
                        _store(gkey, str(off + c), "_v", indent)
                elif term.kind in (
                    "motion_joint_pos_rel",
                    "motion_joint_pos_rel_biased",
                    "joint_pos_rel",
                ):
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(f"{indent}    _v = qpos[e, {qpos_start} + _k] - def_jpos[_k]")
                    if term.kind == "motion_joint_pos_rel_biased":
                        out.append(f"{indent}    _v = _v + encoder_bias[e, _k]")
                    if has_jdb and term.kind in (
                        "motion_joint_pos_rel",
                        "motion_joint_pos_rel_biased",
                    ):
                        out.append(f"{indent}    _v = _v - jdb[e, _k]")
                    out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", "_k", indent + "    "))
                    _store(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "joint_vel_rel":
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(f"{indent}    _v = qvel[e, {qvel_start} + _k] - def_jvel[_k]")
                    out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", "_k", indent + "    "))
                    _store(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "last_action":
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(f"{indent}    _v = cur_act[e, _k]")
                    out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", "_k", indent + "    "))
                    _store(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "g1_gait_phase":
                    for c in range(2):
                        out.append(f"{indent}_v = gait_phase[e, {c}]")
                        out.extend(_emit_wp_obs_noise_scale("_v", term, "eu", str(c), indent))
                        _store(gkey, str(off + c), "_v", indent)
                else:
                    raise NotImplementedError(
                        f"Warp emitter does not support obs kind {term.kind!r}"
                    )

        out.extend(
            [
                f"{indent}if _ok == 0:",
                f"{indent}    finite_ok[0] = wp.uint8(0)",
            ]
        )
        return out

    # ------------------------------------------------------------------
    # Kernel 2b: post_step_cmd_obs_wp (1 thread per env)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "@wp.kernel",
            "def post_step_cmd_obs_wp(",
            "    qpos: wp.array2d(dtype=float),",
            "    qvel: wp.array2d(dtype=float),",
            "    sensors: wp.array2d(dtype=float),",
            "    done: wp.array(dtype=wp.uint8),",
            "    cur_act: wp.array2d(dtype=float),",
            "    def_jpos: wp.array(dtype=float),",
            "    def_jvel: wp.array(dtype=float),",
            "    encoder_bias: wp.array2d(dtype=float),",
            "    jdb: wp.array2d(dtype=float),",
            "    env_origins: wp.array2d(dtype=float),",
            "    step_ctr: wp.array(dtype=wp.int64),",
            "    next_actor: wp.array2d(dtype=float),",
            "    next_critic: wp.array2d(dtype=float),",
            "    obs_actor: wp.array2d(dtype=float),",
            "    obs_critic: wp.array2d(dtype=float),",
            "    finite_ok: wp.array(dtype=wp.uint8),",
            "    m_feat: wp.array2d(dtype=float),",
            "    m_fclip: wp.array(dtype=wp.int32),",
            "    m_tsteps: wp.array(dtype=wp.int32),",
            "    m_cclip: wp.array(dtype=wp.int32),",
            "    m_jpos: wp.array2d(dtype=float),",
            "    m_jvel: wp.array2d(dtype=float),",
            "    m_bpos_loc: wp.array3d(dtype=float),",
            "    m_bquat_w: wp.array3d(dtype=float),",
            "    m_blin_w: wp.array3d(dtype=float),",
            "    m_bang_w: wp.array3d(dtype=float),",
            "    m_bpos_w: wp.array3d(dtype=float),",
            "    m_cmd: wp.array2d(dtype=float),",
            "    rb_pos: wp.array3d(dtype=float),",
            "    rb_quat: wp.array3d(dtype=float),",
            "    m_bpos_rel: wp.array3d(dtype=float),",
            "    m_bquat_rel: wp.array3d(dtype=float),",
            "    m_apos_b: wp.array2d(dtype=float),",
            "    m_aori_b: wp.array2d(dtype=float),",
            "    m_rbpos_b: wp.array3d(dtype=float),",
            "    m_rbori_b: wp.array3d(dtype=float),",
            "    vel_cmd: wp.array2d(dtype=float),",
            "    gait_phase: wp.array2d(dtype=float),",
            "):",
            "    e = wp.tid()",
            "    step_u32 = wp.uint32(step_ctr[0])",
        ]
    )

    if has_motion:
        j_end = nj
        v_end = nj * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        lines.extend(
            [
                "    active = int(done[e] == wp.uint8(0))",
                "    ts = int(m_tsteps[e])",
                "    ce = int(m_fclip[ts])",
                "    nf = wp.min(ts + active, ce)",
                "    m_tsteps[e] = wp.int32(nf)",
                "    if active != 0:",
                "        m_cclip[e] = wp.int32(ce)",
                f"    for _j in range({nj}):",
                "        _jp = m_feat[nf, _j]",
                f"        _jv = m_feat[nf, {j_end} + _j]",
                "        m_jpos[e, _j] = _jp",
                "        m_jvel[e, _j] = _jv",
                "        m_cmd[e, _j] = _jp",
                f"        m_cmd[e, {j_end} + _j] = _jv",
                "    orig = wp.vec3(env_origins[e, 0], env_origins[e, 1], env_origins[e, 2])",
                f"    _map = wp.vec3(m_feat[nf, {v_end + anchor_idx * 3}], m_feat[nf, {v_end + anchor_idx * 3 + 1}], m_feat[nf, {v_end + anchor_idx * 3 + 2}])",
                f"    _maq = wp.vec4(m_feat[nf, {bp_end + anchor_idx * 4}], m_feat[nf, {bp_end + anchor_idx * 4 + 1}], m_feat[nf, {bp_end + anchor_idx * 4 + 2}], m_feat[nf, {bp_end + anchor_idx * 4 + 3}])",
                f"    _rap = wp.vec3(rb_pos[e, {anchor_idx}, 0], rb_pos[e, {anchor_idx}, 1], rb_pos[e, {anchor_idx}, 2])",
                f"    _raq = wp.vec4(rb_quat[e, {anchor_idx}, 0], rb_quat[e, {anchor_idx}, 1], rb_quat[e, {anchor_idx}, 2], rb_quat[e, {anchor_idx}, 3])",
                "    _yq = _qmul_wxyz(_raq, _qconj_wxyz(_maq))",
                "    _yaw = wp.atan2(2.0 * (_yq[0] * _yq[3] + _yq[1] * _yq[2]), 1.0 - 2.0 * (_yq[2] * _yq[2] + _yq[3] * _yq[3]))",
                "    _dq = wp.vec4(wp.cos(0.25 * _yaw), 0.0, 0.0, wp.sin(0.25 * _yaw))",
                "    _apb = _qapply_inv_wxyz(_raq, (_map + orig) - _rap)",
                "    m_apos_b[e, 0] = _apb[0]",
                "    m_apos_b[e, 1] = _apb[1]",
                "    m_apos_b[e, 2] = _apb[2]",
                "    _aq = _qmul_wxyz(_qconj_wxyz(_raq), _maq)",
                "    _ts_a = 2.0 / (_aq[0] * _aq[0] + _aq[1] * _aq[1] + _aq[2] * _aq[2] + _aq[3] * _aq[3])",
                "    m_aori_b[e, 0] = 1.0 - _ts_a * (_aq[2] * _aq[2] + _aq[3] * _aq[3])",
                "    m_aori_b[e, 1] = _ts_a * (_aq[1] * _aq[2] - _aq[3] * _aq[0])",
                "    m_aori_b[e, 2] = _ts_a * (_aq[1] * _aq[2] + _aq[3] * _aq[0])",
                "    m_aori_b[e, 3] = 1.0 - _ts_a * (_aq[1] * _aq[1] + _aq[3] * _aq[3])",
                "    m_aori_b[e, 4] = _ts_a * (_aq[1] * _aq[3] - _aq[2] * _aq[0])",
                "    m_aori_b[e, 5] = _ts_a * (_aq[2] * _aq[3] + _aq[1] * _aq[0])",
                f"    for b in range({nb}):",
                f"        _bp = wp.vec3(m_feat[nf, {v_end} + b * 3], m_feat[nf, {v_end} + b * 3 + 1], m_feat[nf, {v_end} + b * 3 + 2])",
                f"        _bq = wp.vec4(m_feat[nf, {bp_end} + b * 4], m_feat[nf, {bp_end} + b * 4 + 1], m_feat[nf, {bp_end} + b * 4 + 2], m_feat[nf, {bp_end} + b * 4 + 3])",
                "        m_bpos_loc[e, b, 0] = _bp[0]",
                "        m_bpos_loc[e, b, 1] = _bp[1]",
                "        m_bpos_loc[e, b, 2] = _bp[2]",
                "        m_bpos_w[e, b, 0] = _bp[0] + orig[0]",
                "        m_bpos_w[e, b, 1] = _bp[1] + orig[1]",
                "        m_bpos_w[e, b, 2] = _bp[2] + orig[2]",
                "        m_bquat_w[e, b, 0] = _bq[0]",
                "        m_bquat_w[e, b, 1] = _bq[1]",
                "        m_bquat_w[e, b, 2] = _bq[2]",
                "        m_bquat_w[e, b, 3] = _bq[3]",
                f"        m_blin_w[e, b, 0] = m_feat[nf, {bq_end} + b * 3]",
                f"        m_blin_w[e, b, 1] = m_feat[nf, {bq_end} + b * 3 + 1]",
                f"        m_blin_w[e, b, 2] = m_feat[nf, {bq_end} + b * 3 + 2]",
                f"        m_bang_w[e, b, 0] = m_feat[nf, {bl_end} + b * 3]",
                f"        m_bang_w[e, b, 1] = m_feat[nf, {bl_end} + b * 3 + 1]",
                f"        m_bang_w[e, b, 2] = m_feat[nf, {bl_end} + b * 3 + 2]",
                "        _rq = _qmul_wxyz(_dq, _bq)",
                "        m_bquat_rel[e, b, 0] = _rq[0]",
                "        m_bquat_rel[e, b, 1] = _rq[1]",
                "        m_bquat_rel[e, b, 2] = _rq[2]",
                "        m_bquat_rel[e, b, 3] = _rq[3]",
                "        _rp = _qapply_wxyz(_dq, _bp - _map) + _rap",
                "        m_bpos_rel[e, b, 0] = _rp[0]",
                "        m_bpos_rel[e, b, 1] = _rp[1]",
                "        m_bpos_rel[e, b, 2] = _bp[2]",
                "        _cbp = wp.vec3(rb_pos[e, b, 0], rb_pos[e, b, 1], rb_pos[e, b, 2])",
                "        _pb = _qapply_inv_wxyz(_raq, _cbp - _rap)",
                "        m_rbpos_b[e, b, 0] = _pb[0]",
                "        m_rbpos_b[e, b, 1] = _pb[1]",
                "        m_rbpos_b[e, b, 2] = _pb[2]",
                "        _cbq = wp.vec4(rb_quat[e, b, 0], rb_quat[e, b, 1], rb_quat[e, b, 2], rb_quat[e, b, 3])",
                "        _oq = _qmul_wxyz(_qconj_wxyz(_raq), _cbq)",
                "        _ts_o = 2.0 / (_oq[0] * _oq[0] + _oq[1] * _oq[1] + _oq[2] * _oq[2] + _oq[3] * _oq[3])",
                "        m_rbori_b[e, b, 0] = 1.0 - _ts_o * (_oq[2] * _oq[2] + _oq[3] * _oq[3])",
                "        m_rbori_b[e, b, 1] = _ts_o * (_oq[1] * _oq[2] - _oq[3] * _oq[0])",
                "        m_rbori_b[e, b, 2] = _ts_o * (_oq[1] * _oq[2] + _oq[3] * _oq[0])",
                "        m_rbori_b[e, b, 3] = 1.0 - _ts_o * (_oq[1] * _oq[1] + _oq[3] * _oq[3])",
                "        m_rbori_b[e, b, 4] = _ts_o * (_oq[1] * _oq[3] - _oq[2] * _oq[0])",
                "        m_rbori_b[e, b, 5] = _ts_o * (_oq[2] * _oq[3] + _oq[1] * _oq[0])",
            ]
        )
    lines.extend(_emit_wp_obs_block("    ", write_next=True))
    lines.append("")

    # ------------------------------------------------------------------
    # Kernel 3: masked_reset_prep_wp (MotionCommand, instant early exit!)
    # ------------------------------------------------------------------
    if has_motion:
        assert ir.motion_ref is not None
        j_end = nj
        v_end = nj * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        p_lo = ir.motion_ref.pose_range_min
        p_hi = ir.motion_ref.pose_range_max
        v_lo = ir.motion_ref.velocity_range_min
        v_hi = ir.motion_ref.velocity_range_max
        j_lo, j_hi = ir.motion_ref.joint_pos_range
        jdb_lo, jdb_hi = ir.motion_ref.joint_default_position_range
        lines.extend(
            [
                "@wp.kernel",
                "def masked_reset_prep_wp(",
                "    mask: wp.array(dtype=wp.uint8),",
                "    frames: wp.array(dtype=wp.int32),",
                "    m_feat: wp.array2d(dtype=float),",
                "    env_origins: wp.array2d(dtype=float),",
                "    soft_lim: wp.array2d(dtype=float),",
                "    step_ctr: wp.array(dtype=wp.int64),",
                "    jpos_out: wp.array2d(dtype=float),",
                "    jvel_out: wp.array2d(dtype=float),",
                "    root_out: wp.array2d(dtype=float),",
                "    m_jpos: wp.array2d(dtype=float),",
                "    m_jvel: wp.array2d(dtype=float),",
                "    m_bpos_loc: wp.array3d(dtype=float),",
                "    m_bquat_w: wp.array3d(dtype=float),",
                "    m_blin_w: wp.array3d(dtype=float),",
                "    m_bang_w: wp.array3d(dtype=float),",
                "    m_bpos_w: wp.array3d(dtype=float),",
                "    m_cmd: wp.array2d(dtype=float),",
                "    jdb: wp.array2d(dtype=float),",
                "):",
                "    e = wp.tid()",
                "    if mask[e] == wp.uint8(0):",
                "        return",
                "    step_u32 = wp.uint32(step_ctr[0])",
                "    eu = wp.uint32(e)",
                "    fr = int(frames[e])",
                f"    for _j in range({nj}):",
                "        _jp = m_feat[fr, _j]",
                f"        _jv = m_feat[fr, {j_end} + _j]",
                "        m_jpos[e, _j] = _jp",
                "        m_jvel[e, _j] = _jv",
                "        m_cmd[e, _j] = _jp",
                f"        m_cmd[e, {j_end} + _j] = _jv",
                f"        _jn = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(32 + _j), {j_lo!r}, {j_hi!r})",
                "        jpos_out[e, _j] = wp.clamp(_jp + _jn, soft_lim[_j, 0], soft_lim[_j, 1])",
                "        jvel_out[e, _j] = _jv",
                *(
                    [
                        f"        jdb[e, _j] = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(64 + _j), {jdb_lo!r}, {jdb_hi!r})",
                    ]
                    if has_jdb
                    else []
                ),
                "    orig = wp.vec3(env_origins[e, 0], env_origins[e, 1], env_origins[e, 2])",
                f"    for b in range({nb}):",
                f"        _px = m_feat[fr, {v_end} + b * 3]",
                f"        _py = m_feat[fr, {v_end} + b * 3 + 1]",
                f"        _pz = m_feat[fr, {v_end} + b * 3 + 2]",
                f"        _qw = m_feat[fr, {bp_end} + b * 4]",
                f"        _qx = m_feat[fr, {bp_end} + b * 4 + 1]",
                f"        _qy = m_feat[fr, {bp_end} + b * 4 + 2]",
                f"        _qz = m_feat[fr, {bp_end} + b * 4 + 3]",
                f"        _lx = m_feat[fr, {bq_end} + b * 3]",
                f"        _ly = m_feat[fr, {bq_end} + b * 3 + 1]",
                f"        _lz = m_feat[fr, {bq_end} + b * 3 + 2]",
                f"        _ax = m_feat[fr, {bl_end} + b * 3]",
                f"        _ay = m_feat[fr, {bl_end} + b * 3 + 1]",
                f"        _az = m_feat[fr, {bl_end} + b * 3 + 2]",
                "        m_bpos_loc[e, b, 0] = _px",
                "        m_bpos_loc[e, b, 1] = _py",
                "        m_bpos_loc[e, b, 2] = _pz",
                "        m_bpos_w[e, b, 0] = _px + orig[0]",
                "        m_bpos_w[e, b, 1] = _py + orig[1]",
                "        m_bpos_w[e, b, 2] = _pz + orig[2]",
                "        m_bquat_w[e, b, 0] = _qw",
                "        m_bquat_w[e, b, 1] = _qx",
                "        m_bquat_w[e, b, 2] = _qy",
                "        m_bquat_w[e, b, 3] = _qz",
                "        m_blin_w[e, b, 0] = _lx",
                "        m_blin_w[e, b, 1] = _ly",
                "        m_blin_w[e, b, 2] = _lz",
                "        m_bang_w[e, b, 0] = _ax",
                "        m_bang_w[e, b, 1] = _ay",
                "        m_bang_w[e, b, 2] = _az",
                "        if b == 0:",
                f"            _dx = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(0), {p_lo[0]!r}, {p_hi[0]!r})",
                f"            _dy = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(1), {p_lo[1]!r}, {p_hi[1]!r})",
                f"            _dz = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(2), {p_lo[2]!r}, {p_hi[2]!r})",
                f"            _dr = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(3), {p_lo[3]!r}, {p_hi[3]!r})",
                f"            _dp = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(4), {p_lo[4]!r}, {p_hi[4]!r})",
                f"            _dw = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(5), {p_lo[5]!r}, {p_hi[5]!r})",
                "            _rq = _qmul_wxyz(_qeuler_xyz_wxyz(_dr, _dp, _dw), wp.vec4(_qw, _qx, _qy, _qz))",
                f"            _vx = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(16), {v_lo[0]!r}, {v_hi[0]!r})",
                f"            _vy = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(17), {v_lo[1]!r}, {v_hi[1]!r})",
                f"            _vz = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(18), {v_lo[2]!r}, {v_hi[2]!r})",
                f"            _wx = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(19), {v_lo[3]!r}, {v_hi[3]!r})",
                f"            _wy = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(20), {v_lo[4]!r}, {v_hi[4]!r})",
                f"            _wz = _prng_uniform(wp.uint32(SEED_U32), step_u32, eu, wp.uint32(21), {v_lo[5]!r}, {v_hi[5]!r})",
                "            root_out[e, 0] = _px + orig[0] + _dx",
                "            root_out[e, 1] = _py + orig[1] + _dy",
                "            root_out[e, 2] = _pz + orig[2] + _dz",
                "            root_out[e, 3] = _rq[0]",
                "            root_out[e, 4] = _rq[1]",
                "            root_out[e, 5] = _rq[2]",
                "            root_out[e, 6] = _rq[3]",
                "            root_out[e, 7] = _lx + _vx",
                "            root_out[e, 8] = _ly + _vy",
                "            root_out[e, 9] = _lz + _vz",
                "            root_out[e, 10] = _ax + _wx",
                "            root_out[e, 11] = _ay + _wy",
                "            root_out[e, 12] = _az + _wz",
                "",
            ]
        )

    # ------------------------------------------------------------------
    # Kernel 4: masked_post_reset_obs_wp (1 thread/env, 95.5% early exit!)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "@wp.kernel",
            "def masked_post_reset_obs_wp(",
            "    mask: wp.array(dtype=wp.uint8),",
            "    qpos: wp.array2d(dtype=float),",
            "    qvel: wp.array2d(dtype=float),",
            "    xpos: wp.array3d(dtype=float),",
            "    xquat: wp.array3d(dtype=float),",
            "    cvel: wp.array3d(dtype=float),",
            "    subtree_com: wp.array3d(dtype=float),",
            "    body_ids: wp.array(dtype=wp.int64),",
            "    body_root_ids: wp.array(dtype=wp.int64),",
            "    in_bpos: wp.array3d(dtype=float),",
            "    in_bquat: wp.array3d(dtype=float),",
            "    in_blin: wp.array3d(dtype=float),",
            "    in_bang: wp.array3d(dtype=float),",
            "    sensors: wp.array2d(dtype=float),",
            "    cur_act: wp.array2d(dtype=float),",
            "    def_jpos: wp.array(dtype=float),",
            "    def_jvel: wp.array(dtype=float),",
            "    encoder_bias: wp.array2d(dtype=float),",
            "    jdb: wp.array2d(dtype=float),",
            "    step_ctr: wp.array(dtype=wp.int64),",
            "    obs_actor: wp.array2d(dtype=float),",
            "    obs_critic: wp.array2d(dtype=float),",
            "    finite_ok: wp.array(dtype=wp.uint8),",
            "    m_bpos_loc: wp.array3d(dtype=float),",
            "    m_bpos_w: wp.array3d(dtype=float),",
            "    m_bquat_w: wp.array3d(dtype=float),",
            "    m_cmd: wp.array2d(dtype=float),",
            "    rb_pos: wp.array3d(dtype=float),",
            "    rb_quat: wp.array3d(dtype=float),",
            "    rb_lin: wp.array3d(dtype=float),",
            "    rb_ang: wp.array3d(dtype=float),",
            "    m_bpos_rel: wp.array3d(dtype=float),",
            "    m_bquat_rel: wp.array3d(dtype=float),",
            "    m_apos_b: wp.array2d(dtype=float),",
            "    m_aori_b: wp.array2d(dtype=float),",
            "    m_rbpos_b: wp.array3d(dtype=float),",
            "    m_rbori_b: wp.array3d(dtype=float),",
            "    vel_cmd: wp.array2d(dtype=float),",
            "    gait_phase: wp.array2d(dtype=float),",
            "):",
            "    e = wp.tid()",
            "    if mask[e] == wp.uint8(0):",
            "        return",
            f"    step_u32 = wp.uint32(step_ctr[0]) ^ wp.uint32({POST_RESET_PRNG_DOMAIN_TAG})",
        ]
    )

    if has_motion:
        lines.append(f"    for b in range({nb}):")
        lines.extend(_wp_body_read("b", "        ", "rb"))
        lines.extend(
            [
                "        rb_pos[e, b, 0] = rb_pos_v[0]"
                if False
                else "        rb_pos[e, b, 0] = rb_pos[0]",
            ]
        )
        # Wait: rb_pos is BOTH a parameter name and local prefix — use 'crb' prefix!
        lines.pop()
        lines.pop()
        del lines[-len(_wp_body_read("b", "        ", "rb")) :]
        lines.append(f"    for b in range({nb}):")
        lines.extend(_wp_body_read("b", "        ", "crb"))
        lines.extend(
            [
                "        rb_pos[e, b, 0] = crb_pos[0]",
                "        rb_pos[e, b, 1] = crb_pos[1]",
                "        rb_pos[e, b, 2] = crb_pos[2]",
                "        rb_quat[e, b, 0] = crb_quat[0]",
                "        rb_quat[e, b, 1] = crb_quat[1]",
                "        rb_quat[e, b, 2] = crb_quat[2]",
                "        rb_quat[e, b, 3] = crb_quat[3]",
                "        rb_lin[e, b, 0] = crb_lin[0]",
                "        rb_lin[e, b, 1] = crb_lin[1]",
                "        rb_lin[e, b, 2] = crb_lin[2]",
                "        rb_ang[e, b, 0] = crb_ang[0]",
                "        rb_ang[e, b, 1] = crb_ang[1]",
                "        rb_ang[e, b, 2] = crb_ang[2]",
                f"    _map = wp.vec3(m_bpos_loc[e, {anchor_idx}, 0], m_bpos_loc[e, {anchor_idx}, 1], m_bpos_loc[e, {anchor_idx}, 2])",
                f"    _mwp = wp.vec3(m_bpos_w[e, {anchor_idx}, 0], m_bpos_w[e, {anchor_idx}, 1], m_bpos_w[e, {anchor_idx}, 2])",
                f"    _maq = wp.vec4(m_bquat_w[e, {anchor_idx}, 0], m_bquat_w[e, {anchor_idx}, 1], m_bquat_w[e, {anchor_idx}, 2], m_bquat_w[e, {anchor_idx}, 3])",
                f"    _rap = wp.vec3(rb_pos[e, {anchor_idx}, 0], rb_pos[e, {anchor_idx}, 1], rb_pos[e, {anchor_idx}, 2])",
                f"    _raq = wp.vec4(rb_quat[e, {anchor_idx}, 0], rb_quat[e, {anchor_idx}, 1], rb_quat[e, {anchor_idx}, 2], rb_quat[e, {anchor_idx}, 3])",
                "    _yq = _qmul_wxyz(_raq, _qconj_wxyz(_maq))",
                "    _yaw = wp.atan2(2.0 * (_yq[0] * _yq[3] + _yq[1] * _yq[2]), 1.0 - 2.0 * (_yq[2] * _yq[2] + _yq[3] * _yq[3]))",
                "    _dq = wp.vec4(wp.cos(0.25 * _yaw), 0.0, 0.0, wp.sin(0.25 * _yaw))",
                "    _apb = _qapply_inv_wxyz(_raq, _mwp - _rap)",
                "    m_apos_b[e, 0] = _apb[0]",
                "    m_apos_b[e, 1] = _apb[1]",
                "    m_apos_b[e, 2] = _apb[2]",
                "    _aq = _qmul_wxyz(_qconj_wxyz(_raq), _maq)",
                "    _ts_a = 2.0 / (_aq[0] * _aq[0] + _aq[1] * _aq[1] + _aq[2] * _aq[2] + _aq[3] * _aq[3])",
                "    m_aori_b[e, 0] = 1.0 - _ts_a * (_aq[2] * _aq[2] + _aq[3] * _aq[3])",
                "    m_aori_b[e, 1] = _ts_a * (_aq[1] * _aq[2] - _aq[3] * _aq[0])",
                "    m_aori_b[e, 2] = _ts_a * (_aq[1] * _aq[2] + _aq[3] * _aq[0])",
                "    m_aori_b[e, 3] = 1.0 - _ts_a * (_aq[1] * _aq[1] + _aq[3] * _aq[3])",
                "    m_aori_b[e, 4] = _ts_a * (_aq[1] * _aq[3] - _aq[2] * _aq[0])",
                "    m_aori_b[e, 5] = _ts_a * (_aq[2] * _aq[3] + _aq[1] * _aq[0])",
                f"    for b in range({nb}):",
                "        _bp = wp.vec3(m_bpos_loc[e, b, 0], m_bpos_loc[e, b, 1], m_bpos_loc[e, b, 2])",
                "        _bq = wp.vec4(m_bquat_w[e, b, 0], m_bquat_w[e, b, 1], m_bquat_w[e, b, 2], m_bquat_w[e, b, 3])",
                "        _rq = _qmul_wxyz(_dq, _bq)",
                "        m_bquat_rel[e, b, 0] = _rq[0]",
                "        m_bquat_rel[e, b, 1] = _rq[1]",
                "        m_bquat_rel[e, b, 2] = _rq[2]",
                "        m_bquat_rel[e, b, 3] = _rq[3]",
                "        _rp = _qapply_wxyz(_dq, _bp - _map) + _rap",
                "        m_bpos_rel[e, b, 0] = _rp[0]",
                "        m_bpos_rel[e, b, 1] = _rp[1]",
                "        m_bpos_rel[e, b, 2] = _bp[2]",
                "        _cbp = wp.vec3(rb_pos[e, b, 0], rb_pos[e, b, 1], rb_pos[e, b, 2])",
                "        _pb = _qapply_inv_wxyz(_raq, _cbp - _rap)",
                "        m_rbpos_b[e, b, 0] = _pb[0]",
                "        m_rbpos_b[e, b, 1] = _pb[1]",
                "        m_rbpos_b[e, b, 2] = _pb[2]",
                "        _cbq = wp.vec4(rb_quat[e, b, 0], rb_quat[e, b, 1], rb_quat[e, b, 2], rb_quat[e, b, 3])",
                "        _oq = _qmul_wxyz(_qconj_wxyz(_raq), _cbq)",
                "        _ts_o = 2.0 / (_oq[0] * _oq[0] + _oq[1] * _oq[1] + _oq[2] * _oq[2] + _oq[3] * _oq[3])",
                "        m_rbori_b[e, b, 0] = 1.0 - _ts_o * (_oq[2] * _oq[2] + _oq[3] * _oq[3])",
                "        m_rbori_b[e, b, 1] = _ts_o * (_oq[1] * _oq[2] - _oq[3] * _oq[0])",
                "        m_rbori_b[e, b, 2] = _ts_o * (_oq[1] * _oq[2] + _oq[3] * _oq[0])",
                "        m_rbori_b[e, b, 3] = 1.0 - _ts_o * (_oq[1] * _oq[1] + _oq[3] * _oq[3])",
                "        m_rbori_b[e, b, 4] = _ts_o * (_oq[1] * _oq[3] - _oq[2] * _oq[0])",
                "        m_rbori_b[e, b, 5] = _ts_o * (_oq[2] * _oq[3] + _oq[1] * _oq[0])",
            ]
        )

    lines.extend(_emit_wp_obs_block("    ", write_next=False))
    lines.append("")
    return "\n".join(lines)


class WarpStageBackend:
    """Route B2 deterministic NVIDIA Warp megakernel backend."""

    def __init__(
        self,
        ir: TaskIR,
        bindings: CompiledBindings,
        cfg: CompileCfg,
    ) -> None:
        """Emit, cache on disk, and load deterministic ``@wp.kernel`` modules."""
        self._ir = ir
        self._bindings = bindings
        self._cfg = cfg
        self._seed = int(
            cfg.rng_seed
            if cfg.rng_seed is not None
            else (getattr(bindings.env.cfg, "seed", None) or 0)
        )
        self._fallback = InductorStageBackend(ir, bindings, cfg)
        self._wp: Any = None
        self._mod: Any = None
        self._wp_cache: dict[
            tuple[int, int, tuple[int, ...], tuple[int, ...], Any],
            tuple[weakref.ref[torch.Tensor], Any],
        ] = {}
        self._generated_source = ""

        self._fallback_reason = _triton_unsupported_reason(ir, bindings.device)
        self._can_use_warp = self._fallback_reason is None
        self._dummy_1d_f32 = torch.zeros((1,), dtype=torch.float32, device=bindings.device)
        self._dummy_2d_f32 = torch.zeros((1, 1), dtype=torch.float32, device=bindings.device)
        self._dummy_3d_f32 = torch.zeros((1, 1, 1), dtype=torch.float32, device=bindings.device)
        self._dummy_1d_i64 = torch.zeros((1,), dtype=torch.int64, device=bindings.device)
        self._dummy_1d_i32 = torch.zeros((1,), dtype=torch.int32, device=bindings.device)
        total_sw = sum(ir.sim_state.sensor_widths)
        self._packed_sensors = torch.zeros(
            (ir.num_envs, max(1, total_sw)), dtype=torch.float32, device=bindings.device
        )
        self._sensor_slices: list[tuple[str, int, int]] = []
        off = 0
        for name, w in zip(ir.sim_state.sensor_names, ir.sim_state.sensor_widths, strict=True):
            self._sensor_slices.append((name, off, off + w))
            off += w

        # Zero-copy fast path when backend sensordata already matches our packed layout
        self._direct_sensordata: torch.Tensor | None = None
        if self._sensor_slices:
            backend = bindings.env._backend
            caps = backend.get_tensor_capabilities()
            if "sensordata" in caps.state_fields:
                try:
                    sd = backend.get_state_views(("sensordata",), device=bindings.device)[
                        "sensordata"
                    ]
                    if (
                        sd.ndim == 2
                        and sd.shape == (ir.num_envs, total_sw)
                        and sd.dtype == torch.float32
                        and sd.is_contiguous()
                    ):
                        base_ptr = sd.data_ptr()
                        elem_bytes = sd.element_size()
                        if all(
                            (sv := backend.get_sensor_view(name, device=bindings.device)).dtype
                            == torch.float32
                            and sv.shape == (ir.num_envs, s1 - s0)
                            and sv.stride() == (total_sw, 1)
                            and sv.data_ptr() == base_ptr + s0 * elem_bytes
                            for name, s0, s1 in self._sensor_slices
                        ):
                            self._direct_sensordata = sd
                except Exception:
                    self._direct_sensordata = None

        if self._can_use_warp:
            try:
                import warp as wp

                wp.init()
                self._wp = wp
                source = _emit_warp_module_source(ir, self._seed)
                self._generated_source = source
                self._mod = _load_cached_module(
                    cfg.resolved_cache_dir() / "warp", f"warp_{ir.content_hash()}", source
                )
            except Exception as exc:
                self._mod = None
                self._can_use_warp = False
                self._fallback_reason = f"Warp compilation/load failed ({exc})"
                logger.warning(
                    "WarpStageBackend falling back to InductorStageBackend: %s",
                    self._fallback_reason,
                )
        else:
            logger.warning(
                "WarpStageBackend falling back to InductorStageBackend: %s",
                self._fallback_reason,
            )

    @property
    def backend_name(self) -> str:
        """Return ``'warp'``."""
        return "warp"

    @property
    def generated_source(self) -> str:
        """Return the emitted Warp kernel Python source code."""
        return self._generated_source

    def _as_wp(self, tensor: torch.Tensor) -> Any:
        key = (
            id(tensor),
            tensor.data_ptr(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
        )
        entry = self._wp_cache.get(key)
        if entry is not None:
            ref, arr = entry
            if ref() is tensor:
                return arr
        if len(self._wp_cache) >= 256:
            # Drop stale entries whose referent tensor has been garbage-collected
            self._wp_cache = {k: v for k, v in self._wp_cache.items() if v[0]() is not None}
            if len(self._wp_cache) >= 256:
                self._wp_cache.clear()
        arr = self._wp.from_torch(tensor)
        self._wp_cache[key] = (weakref.ref(tensor), arr)
        return arr

    def _stream(self) -> Any:
        if torch.cuda.is_current_stream_capturing():
            return self._wp.get_stream(str(self._bindings.device))
        from unisim.backend.graph_capture import warp_stream_from_torch

        return warp_stream_from_torch(self._wp, torch.cuda.current_stream(self._bindings.device))

    def _pack_sensors(self) -> torch.Tensor:
        if self._direct_sensordata is not None:
            return self._direct_sensordata
        if not self._sensor_slices:
            return self._packed_sensors
        read_plan = self._bindings.env.scene.read_plan
        assert read_plan is not None
        robot = self._bindings.env.scene["robot"]
        views = read_plan.sensor_tensor_views(robot, self._ir.sim_state.sensor_names).values
        for name, s0, s1 in self._sensor_slices:
            self._packed_sensors[:, s0:s1].copy_(views[name])
        return self._packed_sensors

    def _body_tensors(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        ir = self._ir
        b = self._bindings
        if ir.sim_state.use_direct_kinematics:
            assert (
                b.xpos_view is not None
                and b.xquat_view is not None
                and b.cvel_view is not None
                and b.subtree_com_view is not None
                and b.tracked_body_ids_tensor is not None
                and b.tracked_body_root_ids_tensor is not None
            )
            return (
                b.xpos_view,
                b.xquat_view,
                b.cvel_view,
                b.subtree_com_view,
                b.tracked_body_ids_tensor,
                b.tracked_body_root_ids_tensor,
                self._dummy_3d_f32,
                self._dummy_3d_f32,
                self._dummy_3d_f32,
                self._dummy_3d_f32,
            )
        read_plan = b.env.scene.read_plan
        assert read_plan is not None
        robot = b.env.scene["robot"]
        view = read_plan.body_tensor_view(robot, ir.sim_state.tracked_body_names)
        assert view.pos_w is not None and view.quat_w is not None
        lin = view.lin_vel_w if view.lin_vel_w is not None else self._dummy_3d_f32
        ang = view.ang_vel_w if view.ang_vel_w is not None else self._dummy_3d_f32
        return (
            self._dummy_3d_f32,
            self._dummy_3d_f32,
            self._dummy_3d_f32,
            self._dummy_3d_f32,
            self._dummy_1d_i64,
            self._dummy_1d_i64,
            view.pos_w.contiguous(),
            view.quat_w.contiguous(),
            lin.contiguous(),
            ang.contiguous(),
        )

    def run_pre_step_action(self, buffers: RolloutTensorBuffers) -> None:
        """Launch Warp Stage 0 action kernel on current Torch CUDA stream."""
        if self._mod is None or not hasattr(self._mod, "action_process_wp"):
            self._fallback.run_pre_step_action(buffers)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        am = env.action_manager
        act_ir = ir.actions[0]
        term: Any = am.get_term(act_ir.name)
        offset_t = b.action_offset_tensors[act_ir.name]
        offset_1d = offset_t[0].contiguous() if offset_t.ndim == 2 else offset_t.contiguous()
        jdb = b.motion_cmd.joint_default_bias if b.motion_cmd is not None else self._dummy_2d_f32
        prev_raw = getattr(term, "_previous_raw_actions", self._dummy_2d_f32)
        assert b.encoder_bias is not None
        self._wp.launch(
            self._mod.action_process_wp,
            dim=ir.num_envs,
            inputs=[
                self._as_wp(buffers.action),
                self._as_wp(am._prev_prev_action),
                self._as_wp(am._prev_action),
                self._as_wp(am._action),
                self._as_wp(term._raw_actions),
                self._as_wp(prev_raw),
                self._as_wp(term._processed_actions),
                self._as_wp(offset_1d),
                self._as_wp(b.encoder_bias),
                self._as_wp(jdb),
                self._as_wp(env._control),
                self._as_wp(buffers.finite_ok.view(torch.uint8)),
            ],
            stream=self._stream(),
        )

    def run_post_step_term_rew(self, buffers: RolloutTensorBuffers) -> None:
        """Launch Warp Stage 1a termination + reward megakernel."""
        if self._mod is None:
            self._fallback.run_post_step_term_rew(buffers)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None and env._state is not None
        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        xpos, xquat, cvel, scom, bids, rids, in_bpos, in_bquat, in_blin, in_bang = (
            self._body_tensors()
        )
        sensors = self._pack_sensors()
        mc = b.motion_cmd
        vc = b.velocity_cmd
        gc = b.gait_context
        pose_w = next(
            (
                b.reward_aux_tensors[r.name]
                for r in ir.active_rewards()
                if r.kind == "weighted_pose"
            ),
            self._dummy_1d_f32,
        )
        assert (
            b.default_joint_pos is not None
            and b.soft_joint_limits is not None
            and b.reward_weights_tensor is not None
        )
        if ir.has_dynamic_reward_weights and hasattr(
            env.reward_manager, "refresh_weight_tensor_from_cfg"
        ):
            env.reward_manager.refresh_weight_tensor_from_cfg()
        step_rew_t = env.reward_manager._step_reward if ir.rewards else self._dummy_2d_f32
        self._wp.launch(
            self._mod.post_step_term_rew_wp,
            dim=ir.num_envs,
            inputs=[
                self._as_wp(qpos),
                self._as_wp(qvel),
                self._as_wp(xpos),
                self._as_wp(xquat),
                self._as_wp(cvel),
                self._as_wp(scom),
                self._as_wp(bids),
                self._as_wp(rids),
                self._as_wp(in_bpos),
                self._as_wp(in_bquat),
                self._as_wp(in_blin),
                self._as_wp(in_bang),
                self._as_wp(sensors),
                self._as_wp(env.episode_length_buf),
                self._as_wp(env._state.info["steps"]),
                self._as_wp(buffers.terminated.view(torch.uint8)),
                self._as_wp(buffers.truncated.view(torch.uint8)),
                self._as_wp(buffers.done.view(torch.uint8)),
                self._as_wp(buffers.reward),
                self._as_wp(step_rew_t),
                self._as_wp(buffers.finite_ok.view(torch.uint8)),
                self._as_wp(env.action_manager._action),
                self._as_wp(env.action_manager._prev_action),
                self._as_wp(b.default_joint_pos[0].contiguous()),
                self._as_wp(b.soft_joint_limits.contiguous()),
                self._as_wp(b.reward_weights_tensor),
                self._as_wp(pose_w),
                self._as_wp(mc._body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._motion_data.body_quat_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(
                    mc._motion_data.body_lin_vel_w if mc is not None else self._dummy_3d_f32
                ),
                self._as_wp(
                    mc._motion_data.body_ang_vel_w if mc is not None else self._dummy_3d_f32
                ),
                self._as_wp(mc.body_pos_relative_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.body_quat_relative_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.time_steps if mc is not None else self._dummy_1d_i32),
                self._as_wp(mc.current_clip_end_frames if mc is not None else self._dummy_1d_i32),
                self._as_wp(mc._robot_body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_quat_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_lin_vel_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_ang_vel_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(vc.command if vc is not None else self._dummy_2d_f32),
                self._as_wp(gc.phase if gc is not None else self._dummy_2d_f32),
            ],
            stream=self._stream(),
        )
        if gc is not None:
            gc.last_counter = env.common_step_counter
        if env.reset_terminated.data_ptr() != buffers.terminated.data_ptr():
            env.reset_terminated.copy_(buffers.terminated)
        if env.reset_time_outs.data_ptr() != buffers.truncated.data_ptr():
            env.reset_time_outs.copy_(buffers.truncated)
        if env.reset_buf.data_ptr() != buffers.done.data_ptr():
            env.reset_buf.copy_(buffers.done)
        if env.termination_manager._terminated_buf.data_ptr() != buffers.terminated.data_ptr():
            env.termination_manager._terminated_buf.copy_(buffers.terminated)
        if env.termination_manager._truncated_buf.data_ptr() != buffers.truncated.data_ptr():
            env.termination_manager._truncated_buf.copy_(buffers.truncated)
        if env.termination_manager._dones_buf.data_ptr() != buffers.done.data_ptr():
            env.termination_manager._dones_buf.copy_(buffers.done)
        if env.reward_buf.data_ptr() != buffers.reward.data_ptr():
            env.reward_buf.copy_(buffers.reward)

    def run_post_step_cmd_obs(self, buffers: RolloutTensorBuffers) -> None:
        """Launch Warp Stage 1b command + relative kinematics + obs megakernel."""
        if self._mod is None:
            self._fallback.run_post_step_cmd_obs(buffers)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None
        mc = b.motion_cmd
        if mc is not None:
            mc.tensor_sampler.update_failure_stats(buffers.terminated)
        elif b.velocity_cmd is not None:
            advance_velocity_command(b.velocity_cmd, b, ir)

        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        sensors = self._pack_sensors()
        vc = b.velocity_cmd
        gc = b.gait_context
        assert (
            b.default_joint_pos is not None
            and b.default_joint_vel is not None
            and b.encoder_bias is not None
            and b.env_origins is not None
            and b.prng_step_counter is not None
        )
        self._wp.launch(
            self._mod.post_step_cmd_obs_wp,
            dim=ir.num_envs,
            inputs=[
                self._as_wp(qpos),
                self._as_wp(qvel),
                self._as_wp(sensors),
                self._as_wp(buffers.done.view(torch.uint8)),
                self._as_wp(env.action_manager._action),
                self._as_wp(b.default_joint_pos[0].contiguous()),
                self._as_wp(b.default_joint_vel[0].contiguous()),
                self._as_wp(b.encoder_bias),
                self._as_wp(mc.joint_default_bias if mc is not None else self._dummy_2d_f32),
                self._as_wp(b.env_origins),
                self._as_wp(b.prng_step_counter),
                self._as_wp(buffers.next_obs_actor),
                self._as_wp(buffers.next_obs_critic),
                self._as_wp(buffers.obs_actor),
                self._as_wp(buffers.obs_critic),
                self._as_wp(buffers.finite_ok.view(torch.uint8)),
                self._as_wp(mc._motion_features if mc is not None else self._dummy_2d_f32),
                self._as_wp(
                    mc.tensor_sampler._frame_clip_ends if mc is not None else self._dummy_1d_i32
                ),
                self._as_wp(mc.time_steps if mc is not None else self._dummy_1d_i32),
                self._as_wp(mc.current_clip_end_frames if mc is not None else self._dummy_1d_i32),
                self._as_wp(mc._motion_data.joint_pos if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc._motion_data.joint_vel if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc._motion_data.body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._motion_data.body_quat_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(
                    mc._motion_data.body_lin_vel_w if mc is not None else self._dummy_3d_f32
                ),
                self._as_wp(
                    mc._motion_data.body_ang_vel_w if mc is not None else self._dummy_3d_f32
                ),
                self._as_wp(mc._body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._command if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc._robot_body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_quat_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.body_pos_relative_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.body_quat_relative_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.motion_anchor_pos_b if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc.motion_anchor_ori_b if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc.robot_body_pos_b if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.robot_body_ori_b if mc is not None else self._dummy_3d_f32),
                self._as_wp(vc.command if vc is not None else self._dummy_2d_f32),
                self._as_wp(gc.phase if gc is not None else self._dummy_2d_f32),
            ],
            stream=self._stream(),
        )
        b.prng_step_counter.add_(1)

    def run_masked_reset_prep(
        self,
        buffers: RolloutTensorBuffers,
        reset_mask: torch.Tensor,
        *,
        frames: torch.Tensor | None = None,
    ) -> bool:
        """Launch early-exit Warp masked MotionCommand reset-prep kernel."""
        del buffers
        mc = self._bindings.motion_cmd
        if (
            self._mod is None
            or not hasattr(self._mod, "masked_reset_prep_wp")
            or mc is None
            or frames is None
        ):
            return False
        ir = self._ir
        b = self._bindings
        assert (
            b.env_origins is not None
            and b.soft_joint_limits is not None
            and b.prng_step_counter is not None
        )
        self._wp.launch(
            self._mod.masked_reset_prep_wp,
            dim=ir.num_envs,
            inputs=[
                self._as_wp(reset_mask.view(torch.uint8)),
                self._as_wp(frames),
                self._as_wp(mc._motion_features),
                self._as_wp(b.env_origins),
                self._as_wp(b.soft_joint_limits.contiguous()),
                self._as_wp(b.prng_step_counter),
                self._as_wp(mc._reset_joint_values_scratch),
                self._as_wp(mc._reset_packet_velocity),
                self._as_wp(mc._reset_root_state_scratch),
                self._as_wp(mc._motion_data.joint_pos),
                self._as_wp(mc._motion_data.joint_vel),
                self._as_wp(mc._motion_data.body_pos_w),
                self._as_wp(mc._motion_data.body_quat_w),
                self._as_wp(mc._motion_data.body_lin_vel_w),
                self._as_wp(mc._motion_data.body_ang_vel_w),
                self._as_wp(mc._body_pos_w),
                self._as_wp(mc._command),
                self._as_wp(mc.joint_default_bias),
            ],
            stream=self._stream(),
        )
        return True

    def run_post_reset_refresh(
        self, buffers: RolloutTensorBuffers, reset_mask: torch.Tensor
    ) -> None:
        """Launch early-exit Warp masked post-reset obs refresh (~95.5% skip!)."""
        if self._mod is None:
            self._fallback.run_post_reset_refresh(buffers, reset_mask)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None
        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        xpos, xquat, cvel, scom, bids, rids, in_bpos, in_bquat, in_blin, in_bang = (
            self._body_tensors()
        )
        sensors = self._pack_sensors()
        mc = b.motion_cmd
        vc = b.velocity_cmd
        gc = b.gait_context
        assert (
            b.default_joint_pos is not None
            and b.default_joint_vel is not None
            and b.encoder_bias is not None
            and b.prng_step_counter is not None
        )
        self._wp.launch(
            self._mod.masked_post_reset_obs_wp,
            dim=ir.num_envs,
            inputs=[
                self._as_wp(reset_mask.view(torch.uint8)),
                self._as_wp(qpos),
                self._as_wp(qvel),
                self._as_wp(xpos),
                self._as_wp(xquat),
                self._as_wp(cvel),
                self._as_wp(scom),
                self._as_wp(bids),
                self._as_wp(rids),
                self._as_wp(in_bpos),
                self._as_wp(in_bquat),
                self._as_wp(in_blin),
                self._as_wp(in_bang),
                self._as_wp(sensors),
                self._as_wp(env.action_manager._action),
                self._as_wp(b.default_joint_pos[0].contiguous()),
                self._as_wp(b.default_joint_vel[0].contiguous()),
                self._as_wp(b.encoder_bias),
                self._as_wp(mc.joint_default_bias if mc is not None else self._dummy_2d_f32),
                self._as_wp(b.prng_step_counter),
                self._as_wp(buffers.obs_actor),
                self._as_wp(buffers.obs_critic),
                self._as_wp(buffers.finite_ok.view(torch.uint8)),
                self._as_wp(mc._motion_data.body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._motion_data.body_quat_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._command if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc._robot_body_pos_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_quat_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_lin_vel_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc._robot_body_ang_vel_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.body_pos_relative_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.body_quat_relative_w if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.motion_anchor_pos_b if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc.motion_anchor_ori_b if mc is not None else self._dummy_2d_f32),
                self._as_wp(mc.robot_body_pos_b if mc is not None else self._dummy_3d_f32),
                self._as_wp(mc.robot_body_ori_b if mc is not None else self._dummy_3d_f32),
                self._as_wp(vc.command if vc is not None else self._dummy_2d_f32),
                self._as_wp(gc.phase if gc is not None else self._dummy_2d_f32),
            ],
            stream=self._stream(),
        )


__all__ = ["WarpStageBackend"]
