"""Route B1 — Deterministic Triton Megakernel Emitter from ``TaskIR``.

Emits standalone, content-addressed, disk-cached ``@triton.jit`` kernel modules
directly from ``TaskIR``:
- **Kernel 1 (``action_process_kernel``)**: 1 warp per env (``BLOCK_D = next_pow2(act_dim)``)
  for action finite check, history shift, affine transform, clip, encoder/default
  bias adjustment, and ``ctrl`` store.
- **Kernel 2a (``post_step_term_rew_kernel``)**: vectorized over ``BLOCK_E = 32`` envs;
  fuses direct kinematics (``cvel - cross(xpos - subtree_com[root], ang_vel)``) or
  packed body reads, all terminations, and all active rewards in registers.
- **Kernel 2b (``post_step_cmd_obs_kernel``)**: vectorized over ``BLOCK_E = 32`` envs;
  fuses command frame advance, motion packet ingest, yaw-aligned relative transforms,
  shared actor/critic observations with inline stateless counter-PRNG noise, and
  single-pass writes to both ``next_obs_*`` and continuing-row ``obs_*``.
- **Kernel 3 (``masked_reset_prep_kernel``)**: 1 block per env with instant cycle-1
  early exit (``if is_done == 0: return``) so ~95.5% of blocks perform zero work;
  fuses motion reset root/joint synthesis with inline PRNG + fixed-address packet ingest.
- **Kernel 4 (``masked_post_reset_obs_kernel``)**: 1 block per env with instant cycle-1
  early exit (``if is_done == 0: return``); recomputes post-reset kinematics, relative
  transforms, and ``obs_actor``/``obs_critic`` ONLY for reset worlds!

Any stage with unsupported ops or CPU execution degrades cleanly to
:class:`~unilab.compiler.backends.inductor_backend.InductorStageBackend`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from unilab.compiler.backends.inductor_backend import (
    InductorStageBackend,
    advance_velocity_command,
)
from unilab.compiler.config import CompileCfg
from unilab.compiler.ir import ObsGroupIR, ObsTermIR, RewardTermIR, TaskIR, TerminationTermIR
from unilab.compiler.rng import (
    FLT_MAX_FINITE_BOUND,
    POST_RESET_PRNG_DOMAIN_TAG,
    TRITON_PRNG_HELPER,
)
from unilab.compiler.tracer import CompiledBindings

if TYPE_CHECKING:
    from unilab.base.contracts.rollout import RolloutTensorBuffers

logger = logging.getLogger(__name__)

_SUPPORTED_TERMINATION_KINDS = frozenset(
    {
        "time_out",
        "motion_clip_end",
        "bad_anchor_pos_z",
        "bad_anchor_ori",
        "bad_motion_body_pos_z",
        "g1_tilt_exceeded",
        "g1_base_height_below_min",
    }
)
_SUPPORTED_REWARD_KINDS = frozenset(
    {
        "motion_global_anchor_pos_exp",
        "motion_global_anchor_ori_exp",
        "motion_rel_body_pos_exp",
        "motion_rel_body_ori_exp",
        "motion_global_body_lin_vel_exp",
        "motion_global_body_ang_vel_exp",
        "undesired_body_contacts",
        "action_rate_l2",
        "motion_joint_pos_limits",
        "track_lin_vel_sensor",
        "track_ang_vel_sensor",
        "ang_vel_xy_sensor",
        "lin_vel_z_sensor",
        "orientation_sensor",
        "base_height_l2",
        "weighted_pose",
        "penalty_feet_ori",
        "feet_phase",
        "alive",
        "is_alive",
        "is_terminated",
    }
)
_SUPPORTED_OBS_KINDS = frozenset(
    {
        "generated_commands",
        "motion_anchor_pos_b",
        "motion_anchor_ori_b",
        "robot_body_pos_b",
        "robot_body_ori_b",
        "builtin_sensor",
        "projected_gravity_from_sensor",
        "motion_joint_pos_rel",
        "motion_joint_pos_rel_biased",
        "joint_pos_rel",
        "joint_vel_rel",
        "last_action",
        "g1_gait_phase",
    }
)


def _triton_unsupported_reason(ir: TaskIR, device: torch.device) -> str | None:
    """Return a human-readable fallback reason if ``ir`` cannot be emitted natively."""
    if device.type != "cuda":
        return f"CUDA device required (got {device})"
    if ir.sim_state.qpos_start is None or ir.sim_state.qvel_start is None:
        return "non-contiguous joint qpos/qvel slices"
    if ir.sim_state.use_direct_kinematics and ir.sim_state.direct_kinematics_has_direct_vel:
        return "direct link-velocity kinematics views not emitted in Triton"
    if not ir.single_pass_masked_reset:
        return "temporal observations require Inductor fallback"
    if ir.opaque_nodes:
        names = ", ".join(n.term_name for n in ir.opaque_nodes)
        return f"opaque terms present ({names})"
    if ir.motion_ref is not None and not ir.motion_ref.truncate_on_clip_end:
        return "MotionCommand truncate_on_clip_end=False requires Inductor clip-wrap path"

    nb = (
        ir.motion_ref.num_bodies
        if ir.motion_ref is not None
        else max(1, len(ir.sim_state.tracked_body_names))
    )
    nj = ir.sim_state.num_joints
    full_bodies = tuple(range(nb))
    full_joints = tuple(range(nj))

    bad_bz_count = 0
    for t in ir.terminations:
        if t.kind not in _SUPPORTED_TERMINATION_KINDS:
            return f"unsupported termination '{t.name}' (kind={t.kind!r})"
        if t.kind == "bad_motion_body_pos_z":
            bad_bz_count += 1
            if bad_bz_count > 1:
                return "multiple bad_motion_body_pos_z termination terms"
            if t.body_subset and max(t.body_subset) >= 62:
                return f"termination '{t.name}' body_subset exceeds 62-bit mask"
        elif t.kind != "g1_base_height_below_min" and t.body_subset:
            return f"termination '{t.name}' uses unsupported body_subset"

    weighted_pose_count = 0
    undesired_count = 0
    for r in ir.active_rewards():
        if r.kind not in _SUPPORTED_REWARD_KINDS:
            return f"unsupported reward '{r.name}' (kind={r.kind!r})"
        if r.kind == "undesired_body_contacts":
            undesired_count += 1
            if undesired_count > 1:
                return "multiple undesired_body_contacts reward terms"
            if r.body_subset and max(r.body_subset) >= 62:
                return f"reward '{r.name}' body_subset exceeds 62-bit mask"
        elif r.body_subset and r.body_subset != full_bodies:
            return f"reward '{r.name}' uses partial body_subset {r.body_subset}"
        if r.joint_subset is not None and r.joint_subset != full_joints:
            return f"reward '{r.name}' uses partial joint_subset {r.joint_subset}"
        if r.kind == "weighted_pose":
            weighted_pose_count += 1
            if weighted_pose_count > 1:
                return "multiple weighted_pose reward terms"

    for group in ir.obs_groups:
        for term in group.terms:
            if term.kind not in _SUPPORTED_OBS_KINDS:
                return f"unsupported obs '{group.group_name}/{term.term_name}' (kind={term.kind!r})"
            if term.has_scale_tensor:
                return f"obs '{group.group_name}/{term.term_name}' uses vector scale tensor"
            if term.has_temporal:
                return f"obs '{group.group_name}/{term.term_name}' uses temporal buffer"
    return None


_TRITON_MATH_HELPERS = (
    """
@triton.jit
def _qmul(w1, x1, y1, z1, w2, x2, y2, z2):
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


@triton.jit
def _qapply(w, x, y, z, vx, vy, vz):
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


@triton.jit
def _qapply_inv(w, x, y, z, vx, vy, vz):
    return _qapply(w, -x, -y, -z, vx, vy, vz)


@triton.jit
def _qerr_sq(w1, x1, y1, z1, w2, x2, y2, z2):
    rw, rx, ry, rz = _qmul(w1, -x1, -y1, -z1, w2, x2, y2, z2)
    xyz = tl.sqrt(rx * rx + ry * ry + rz * rz)
    aw = tl.minimum(tl.abs(rw), 1.0)
    ang = 2.0 * libdevice.atan2(xyz, aw)
    return ang * ang


@triton.jit
def _qrot6(r, i, j, k):
    two_s = 2.0 / (r * r + i * i + j * j + k * k)
    return (
        1.0 - two_s * (j * j + k * k),
        two_s * (i * j - k * r),
        two_s * (i * j + k * r),
        1.0 - two_s * (i * i + k * k),
        two_s * (i * k - j * r),
        two_s * (j * k + i * r),
    )


@triton.jit
def _qeuler_xyz(roll, pitch, yaw):
    cr = tl.cos(roll * 0.5)
    sr = tl.sin(roll * 0.5)
    cp = tl.cos(pitch * 0.5)
    sp = tl.sin(pitch * 0.5)
    cy = tl.cos(yaw * 0.5)
    sy = tl.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


@triton.jit
def _bezier_foot_h(phase, swing_height):
    two_pi = 6.283185307179586
    pi = 3.141592653589793
    v = phase + pi
    rem = v - tl.floor(v / two_pi) * two_pi
    x = rem / two_pi
    st = tl.minimum(2.0 * x, 1.0)
    sw = tl.maximum(2.0 * x - 1.0, 0.0)
    b1 = st * st * st + 3.0 * st * st * (1.0 - st)
    b2 = 1.0 - (sw * sw * sw + 3.0 * sw * sw * (1.0 - sw))
    return swing_height * tl.where(x <= 0.5, b1, b2)


@triton.jit
def _is_finite_f32(x):
"""
    + f"    return (x == x) & (tl.abs(x) < {FLT_MAX_FINITE_BOUND!r})\n"
)


def _next_pow2(n: int) -> int:
    p = 1
    while p < max(1, n):
        p <<= 1
    return p


def _emit_obs_noise_scale_expr(
    var: str,
    term: ObsTermIR,
    env_expr: str,
    col_expr: str,
    seed_expr: str,
    step_expr: str,
    indent: str,
) -> list[str]:
    lines: list[str] = []
    n = term.noise
    if n.dist == "uniform":
        lines.append(
            f"{indent}_nval = _prng_uniform({seed_expr}, {step_expr}, {env_expr}, "
            f"{n.channel_offset} + ({col_expr}), {n.param0!r}, {n.param1!r})"
        )
        if n.operation == "add":
            lines.append(f"{indent}{var} = {var} + _nval")
        elif n.operation == "scale":
            lines.append(f"{indent}{var} = {var} * _nval")
        else:
            lines.append(f"{indent}{var} = _nval")
    elif n.dist == "gaussian":
        lines.append(
            f"{indent}_nval = _prng_normal({seed_expr}, {step_expr}, {env_expr}, "
            f"{n.channel_offset} + ({col_expr}), {n.param0!r}, {n.param1!r})"
        )
        if n.operation == "add":
            lines.append(f"{indent}{var} = {var} + _nval")
        elif n.operation == "scale":
            lines.append(f"{indent}{var} = {var} * _nval")
        else:
            lines.append(f"{indent}{var} = _nval")
    if term.clip is not None:
        lines.append(f"{indent}{var} = tl.clamp({var}, {term.clip[0]!r}, {term.clip[1]!r})")
    if term.scale_scalar is not None:
        lines.append(f"{indent}{var} = {var} * {term.scale_scalar!r}")
    return lines


def _emit_triton_module_source(ir: TaskIR, seed: int) -> str:
    """Deterministically generate the complete Triton Python module for ``ir``."""
    num_joints = ir.sim_state.num_joints
    qpos_start = ir.sim_state.qpos_start if ir.sim_state.qpos_start is not None else 0
    qvel_start = ir.sim_state.qvel_start if ir.sim_state.qvel_start is not None else 0
    mref = ir.motion_ref
    has_motion = mref is not None
    nb = mref.num_bodies if mref is not None else max(1, len(ir.sim_state.tracked_body_names))
    anchor_idx = mref.anchor_body_idx if mref is not None else 0
    has_jdb = bool(mref.has_joint_default_bias) if mref is not None else False
    use_dk = ir.sim_state.use_direct_kinematics
    sensor_widths = ir.sim_state.sensor_widths
    sensor_offsets: list[int] = []
    s_acc = 0
    for w in sensor_widths:
        sensor_offsets.append(s_acc)
        s_acc += w

    # Single-action fast-path eligibility (covers G1MotionTracking, G1WalkFlat, Go2, etc.)
    single_act = (
        len(ir.actions) == 1
        and ir.actions[0].kind in ("joint_position", "motion_joint_position")
        and ir.actions[0].full_width_natural
        and ir.actions[0].scale_is_scalar
        and not ir.actions[0].has_clip
    )
    act_dim = ir.total_action_dim

    lines: list[str] = [
        '"""Auto-generated deterministic Triton MDP megakernel module."""',
        "from __future__ import annotations",
        "",
        "import triton",
        "import triton.language as tl",
        "from triton.language.extra import libdevice",
        "",
        f"SEED_U32 = tl.constexpr({int(seed) & 0x7FFFFFFF})",
        TRITON_PRNG_HELPER.strip(),
        "",
        _TRITON_MATH_HELPERS.strip(),
        "",
    ]

    # ------------------------------------------------------------------
    # Kernel 1: action_process_kernel (1 warp per env, coalesced over D)
    # ------------------------------------------------------------------
    if single_act:
        act = ir.actions[0]
        lines.extend(
            [
                "@triton.jit",
                "def action_process_kernel(",
                "    action_ptr, prev_prev_ptr, prev_ptr, cur_ptr,",
                "    term_raw_ptr, term_prev_raw_ptr, term_proc_ptr,",
                "    offset_ptr, encoder_bias_ptr, jdb_ptr, ctrl_ptr, finite_ok_ptr,",
                "    N: tl.constexpr,",
                "    D: tl.constexpr,",
                "    BLOCK_D: tl.constexpr,",
                "):",
                "    e = tl.program_id(0)",
                "    if e >= N:",
                "        return",
                "    d = tl.arange(0, BLOCK_D)",
                "    m = d < D",
                "    off = e * D + d",
                "    a = tl.load(action_ptr + off, mask=m, other=0.0)",
                "    ok_a = tl.min(tl.where(m, _is_finite_f32(a).to(tl.int32), 1), axis=0)",
                "    prev = tl.load(prev_ptr + off, mask=m, other=0.0)",
                "    cur = tl.load(cur_ptr + off, mask=m, other=0.0)",
                "    tl.store(prev_prev_ptr + off, prev, mask=m)",
                "    tl.store(prev_ptr + off, cur, mask=m)",
                "    tl.store(cur_ptr + off, a, mask=m)",
            ]
        )
        if act.kind == "motion_joint_position":
            lines.append("    old_raw = tl.load(term_raw_ptr + off, mask=m, other=0.0)")
            lines.append("    tl.store(term_prev_raw_ptr + off, old_raw, mask=m)")
            lines.append("    tl.store(term_raw_ptr + off, a, mask=m)")
            src_var = "old_raw" if act.simulate_action_latency else "a"
        else:
            lines.append("    tl.store(term_raw_ptr + off, a, mask=m)")
            src_var = "a"
        lines.extend(
            [
                "    bias_off = tl.load(offset_ptr + d, mask=m, other=0.0)",
                f"    proc = {src_var} * {act.scale_scalar!r} + bias_off",
                "    tl.store(term_proc_ptr + off, proc, mask=m)",
                "    eb = tl.load(encoder_bias_ptr + off, mask=m, other=0.0)",
            ]
        )
        if act.has_joint_default_bias:
            lines.append("    jdb = tl.load(jdb_ptr + off, mask=m, other=0.0)")
            lines.append("    ctrl = proc + (jdb - eb)")
        else:
            lines.append("    ctrl = proc - eb")
        lines.extend(
            [
                "    tl.store(ctrl_ptr + off, ctrl, mask=m)",
                "    ok_c = tl.min(tl.where(m, _is_finite_f32(ctrl).to(tl.int32), 1), axis=0)",
                "    if (ok_a & ok_c) == 0:",
                "        tl.store(finite_ok_ptr, tl.cast(0, tl.uint8))",
                "",
            ]
        )

    # ------------------------------------------------------------------
    # Helper codegen for body kinematics read (direct MJWarp or packed views)
    # ------------------------------------------------------------------
    def _body_read_lines(
        b_idx_expr: str,
        e_expr: str,
        emask_expr: str,
        indent: str,
        prefix: str = "rb",
    ) -> list[str]:
        if use_dk:
            return [
                f"{indent}_bid = tl.load(body_ids_ptr + ({b_idx_expr}))",
                f"{indent}_rid = tl.load(body_root_ids_ptr + ({b_idx_expr}))",
                f"{indent}_b3 = ({e_expr}) * NB_ALL * 3 + _bid * 3",
                f"{indent}_b4 = ({e_expr}) * NB_ALL * 4 + _bid * 4",
                f"{indent}_b6 = ({e_expr}) * NB_ALL * 6 + _bid * 6",
                f"{indent}_r3 = ({e_expr}) * NB_ALL * 3 + _rid * 3",
                f"{indent}{prefix}_px = tl.load(xpos_ptr + _b3 + 0, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_py = tl.load(xpos_ptr + _b3 + 1, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_pz = tl.load(xpos_ptr + _b3 + 2, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_qw = tl.load(xquat_ptr + _b4 + 0, mask={emask_expr}, other=1.0)",
                f"{indent}{prefix}_qx = tl.load(xquat_ptr + _b4 + 1, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_qy = tl.load(xquat_ptr + _b4 + 2, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_qz = tl.load(xquat_ptr + _b4 + 3, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_wx = tl.load(cvel_ptr + _b6 + 0, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_wy = tl.load(cvel_ptr + _b6 + 1, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_wz = tl.load(cvel_ptr + _b6 + 2, mask={emask_expr}, other=0.0)",
                f"{indent}_clx = tl.load(cvel_ptr + _b6 + 3, mask={emask_expr}, other=0.0)",
                f"{indent}_cly = tl.load(cvel_ptr + _b6 + 4, mask={emask_expr}, other=0.0)",
                f"{indent}_clz = tl.load(cvel_ptr + _b6 + 5, mask={emask_expr}, other=0.0)",
                f"{indent}_ox = {prefix}_px - tl.load(subtree_com_ptr + _r3 + 0, mask={emask_expr}, other=0.0)",
                f"{indent}_oy = {prefix}_py - tl.load(subtree_com_ptr + _r3 + 1, mask={emask_expr}, other=0.0)",
                f"{indent}_oz = {prefix}_pz - tl.load(subtree_com_ptr + _r3 + 2, mask={emask_expr}, other=0.0)",
                f"{indent}{prefix}_vx = _clx - (_oy * {prefix}_wz - _oz * {prefix}_wy)",
                f"{indent}{prefix}_vy = _cly - (_oz * {prefix}_wx - _ox * {prefix}_wz)",
                f"{indent}{prefix}_vz = _clz - (_ox * {prefix}_wy - _oy * {prefix}_wx)",
            ]
        return [
            f"{indent}_b3 = ({e_expr}) * NB_TRK * 3 + ({b_idx_expr}) * 3",
            f"{indent}_b4 = ({e_expr}) * NB_TRK * 4 + ({b_idx_expr}) * 4",
            f"{indent}{prefix}_px = tl.load(in_bpos_ptr + _b3 + 0, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_py = tl.load(in_bpos_ptr + _b3 + 1, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_pz = tl.load(in_bpos_ptr + _b3 + 2, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_qw = tl.load(in_bquat_ptr + _b4 + 0, mask={emask_expr}, other=1.0)",
            f"{indent}{prefix}_qx = tl.load(in_bquat_ptr + _b4 + 1, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_qy = tl.load(in_bquat_ptr + _b4 + 2, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_qz = tl.load(in_bquat_ptr + _b4 + 3, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_vx = tl.load(in_blin_ptr + _b3 + 0, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_vy = tl.load(in_blin_ptr + _b3 + 1, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_vz = tl.load(in_blin_ptr + _b3 + 2, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_wx = tl.load(in_bang_ptr + _b3 + 0, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_wy = tl.load(in_bang_ptr + _b3 + 1, mask={emask_expr}, other=0.0)",
            f"{indent}{prefix}_wz = tl.load(in_bang_ptr + _b3 + 2, mask={emask_expr}, other=0.0)",
        ]

    # ------------------------------------------------------------------
    # Kernel 2a: post_step_term_rew_kernel (BLOCK_E = 32 vectorized over envs)
    # ------------------------------------------------------------------
    scale_dt = ir.step_dt if ir.scale_rewards_by_dt else 1.0
    lines.extend(
        [
            "@triton.jit",
            "def post_step_term_rew_kernel(",
            "    qpos_ptr, qvel_ptr, QPOS_STRIDE: tl.constexpr, QVEL_STRIDE: tl.constexpr,",
            "    xpos_ptr, xquat_ptr, cvel_ptr, subtree_com_ptr, body_ids_ptr, body_root_ids_ptr,",
            "    in_bpos_ptr, in_bquat_ptr, in_blin_ptr, in_bang_ptr,",
            "    sensors_ptr, SENSOR_STRIDE: tl.constexpr,",
            "    ep_len_ptr, steps_ptr,",
            "    term_out_ptr, trunc_out_ptr, done_out_ptr, rew_out_ptr, step_rew_ptr, finite_ok_ptr,",
            "    cur_act_ptr, prev_act_ptr, prev_prev_act_ptr,",
            "    def_jpos_ptr, soft_lim_ptr, rew_weights_ptr, pose_weights_ptr,",
            "    m_bpos_w_ptr, m_bquat_w_ptr, m_blin_w_ptr, m_bang_w_ptr,",
            "    m_bpos_rel_ptr, m_bquat_rel_ptr, m_jpos_ptr, m_jvel_ptr,",
            "    m_tsteps_ptr, m_clip_ends_ptr,",
            "    rb_pos_out_ptr, rb_quat_out_ptr, rb_lin_out_ptr, rb_ang_out_ptr,",
            "    vel_cmd_ptr, gait_phase_ptr,",
            "    N: tl.constexpr, NB_ALL: tl.constexpr, NB_TRK: tl.constexpr,",
            "    NJ: tl.constexpr, ACT_DIM: tl.constexpr, NUM_REW_TERMS: tl.constexpr, BLOCK_E: tl.constexpr,",
            "):",
            "    pid = tl.program_id(0)",
            "    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)",
            "    emask = e < N",
            "    step_v = tl.load(steps_ptr + e, mask=emask, other=0) + 1",
            "    tl.store(steps_ptr + e, step_v, mask=emask)",
            "    tl.store(ep_len_ptr + e, step_v, mask=emask)",
            "    is_term = tl.zeros((BLOCK_E,), dtype=tl.int32)",
            "    is_trunc = tl.zeros((BLOCK_E,), dtype=tl.int32)",
            "    rew = tl.zeros((BLOCK_E,), dtype=tl.float32)",
        ]
    )

    if ir.gait_phase is not None:
        lines.extend(
            [
                "    # Advance gait phase once before feet_phase reward & obs",
                f"    _gp0 = tl.load(gait_phase_ptr + e * 2 + 0, mask=emask, other=0.0) + {ir.gait_phase.delta!r}",
                f"    _gp1 = tl.load(gait_phase_ptr + e * 2 + 1, mask=emask, other=0.0) + {ir.gait_phase.delta!r}",
                "    _two_pi = 6.283185307179586",
                "    _gp0 = _gp0 - tl.floor(_gp0 / _two_pi) * _two_pi",
                "    _gp1 = _gp1 - tl.floor(_gp1 / _two_pi) * _two_pi",
                "    tl.store(gait_phase_ptr + e * 2 + 0, _gp0, mask=emask)",
                "    tl.store(gait_phase_ptr + e * 2 + 1, _gp1, mask=emask)",
            ]
        )

    # If motion task: fuse body kinematics copy + body rewards + body terminations in ONE body loop!
    if has_motion:
        active_rews = ir.active_rewards()
        rew_kinds = {r.kind: r for r in active_rews}
        lines.extend(
            [
                "    acc_bpos_err = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    acc_bori_err = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    acc_blin_err = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    acc_bang_err = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    acc_undesired = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    bad_body_z = tl.zeros((BLOCK_E,), dtype=tl.int32)",
                "    anchor_pos_sq = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    anchor_dz = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    anchor_ori_sq = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                "    anchor_ori_zdiff = tl.zeros((BLOCK_E,), dtype=tl.float32)",
            ]
        )
        # Precompute bitmasks for subset-based body terms (UndesiredBodyContacts, BadMotionBodyPosZOnly)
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

        lines.append(f"    for b in range({nb}):")
        lines.extend(_body_read_lines("b", "e", "emask", "        ", "rb"))
        lines.extend(
            [
                "        _o3 = e * NB_TRK * 3 + b * 3",
                "        _o4 = e * NB_TRK * 4 + b * 4",
                "        tl.store(rb_pos_out_ptr + _o3 + 0, rb_px, mask=emask)",
                "        tl.store(rb_pos_out_ptr + _o3 + 1, rb_py, mask=emask)",
                "        tl.store(rb_pos_out_ptr + _o3 + 2, rb_pz, mask=emask)",
                "        tl.store(rb_quat_out_ptr + _o4 + 0, rb_qw, mask=emask)",
                "        tl.store(rb_quat_out_ptr + _o4 + 1, rb_qx, mask=emask)",
                "        tl.store(rb_quat_out_ptr + _o4 + 2, rb_qy, mask=emask)",
                "        tl.store(rb_quat_out_ptr + _o4 + 3, rb_qz, mask=emask)",
                "        tl.store(rb_lin_out_ptr + _o3 + 0, rb_vx, mask=emask)",
                "        tl.store(rb_lin_out_ptr + _o3 + 1, rb_vy, mask=emask)",
                "        tl.store(rb_lin_out_ptr + _o3 + 2, rb_vz, mask=emask)",
                "        tl.store(rb_ang_out_ptr + _o3 + 0, rb_wx, mask=emask)",
                "        tl.store(rb_ang_out_ptr + _o3 + 1, rb_wy, mask=emask)",
                "        tl.store(rb_ang_out_ptr + _o3 + 2, rb_wz, mask=emask)",
                "        # Relative body position & orientation errors",
                "        _rpx = tl.load(m_bpos_rel_ptr + _o3 + 0, mask=emask, other=0.0)",
                "        _rpy = tl.load(m_bpos_rel_ptr + _o3 + 1, mask=emask, other=0.0)",
                "        _rpz = tl.load(m_bpos_rel_ptr + _o3 + 2, mask=emask, other=0.0)",
                "        _dpx = _rpx - rb_px",
                "        _dpy = _rpy - rb_py",
                "        _dpz = _rpz - rb_pz",
                "        acc_bpos_err += _dpx * _dpx + _dpy * _dpy + _dpz * _dpz",
                "        _rqw = tl.load(m_bquat_rel_ptr + _o4 + 0, mask=emask, other=1.0)",
                "        _rqx = tl.load(m_bquat_rel_ptr + _o4 + 1, mask=emask, other=0.0)",
                "        _rqy = tl.load(m_bquat_rel_ptr + _o4 + 2, mask=emask, other=0.0)",
                "        _rqz = tl.load(m_bquat_rel_ptr + _o4 + 3, mask=emask, other=0.0)",
                "        acc_bori_err += _qerr_sq(_rqw, _rqx, _rqy, _rqz, rb_qw, rb_qx, rb_qy, rb_qz)",
                "        # Global body linear & angular velocity errors",
                "        _mvx = tl.load(m_blin_w_ptr + _o3 + 0, mask=emask, other=0.0)",
                "        _mvy = tl.load(m_blin_w_ptr + _o3 + 1, mask=emask, other=0.0)",
                "        _mvz = tl.load(m_blin_w_ptr + _o3 + 2, mask=emask, other=0.0)",
                "        _dvx = _mvx - rb_vx",
                "        _dvy = _mvy - rb_vy",
                "        _dvz = _mvz - rb_vz",
                "        acc_blin_err += _dvx * _dvx + _dvy * _dvy + _dvz * _dvz",
                "        _mwx = tl.load(m_bang_w_ptr + _o3 + 0, mask=emask, other=0.0)",
                "        _mwy = tl.load(m_bang_w_ptr + _o3 + 1, mask=emask, other=0.0)",
                "        _mwz = tl.load(m_bang_w_ptr + _o3 + 2, mask=emask, other=0.0)",
                "        _dwx = _mwx - rb_wx",
                "        _dwy = _mwy - rb_wy",
                "        _dwz = _mwz - rb_wz",
                "        acc_bang_err += _dwx * _dwx + _dwy * _dwy + _dwz * _dwz",
            ]
        )
        if undesired_mask:
            lines.extend(
                [
                    f"        if (({undesired_mask} >> b) & 1) != 0:",
                    f"            acc_undesired += (rb_pz < {undesired_thresh!r}).to(tl.float32)",
                ]
            )
        if bad_bz_mask:
            lines.extend(
                [
                    f"        if (({bad_bz_mask} >> b) & 1) != 0:",
                    f"            bad_body_z = bad_body_z | (tl.abs(_dpz) > {bad_bz_thresh!r}).to(tl.int32)",
                ]
            )
        # Anchor rewards & terminations directly from anchor_idx
        lines.extend(
            [
                f"        if b == {anchor_idx}:",
                "            _mpx = tl.load(m_bpos_w_ptr + _o3 + 0, mask=emask, other=0.0)",
                "            _mpy = tl.load(m_bpos_w_ptr + _o3 + 1, mask=emask, other=0.0)",
                "            _mpz = tl.load(m_bpos_w_ptr + _o3 + 2, mask=emask, other=0.0)",
                "            _adx = _mpx - rb_px",
                "            _ady = _mpy - rb_py",
                "            _adz = _mpz - rb_pz",
                "            anchor_pos_sq = _adx * _adx + _ady * _ady + _adz * _adz",
                "            anchor_dz = tl.abs(_adz)",
                "            _mqw = tl.load(m_bquat_w_ptr + _o4 + 0, mask=emask, other=1.0)",
                "            _mqx = tl.load(m_bquat_w_ptr + _o4 + 1, mask=emask, other=0.0)",
                "            _mqy = tl.load(m_bquat_w_ptr + _o4 + 2, mask=emask, other=0.0)",
                "            _mqz = tl.load(m_bquat_w_ptr + _o4 + 3, mask=emask, other=0.0)",
                "            anchor_ori_sq = _qerr_sq(_mqw, _mqx, _mqy, _mqz, rb_qw, rb_qx, rb_qy, rb_qz)",
                "            _mz = 2.0 * (_mqx * _mqx + _mqy * _mqy) - 1.0",
                "            _rz = 2.0 * (rb_qx * rb_qx + rb_qy * rb_qy) - 1.0",
                "            anchor_ori_zdiff = tl.abs(_mz - _rz)",
            ]
        )
    else:
        # Read root body height if needed by g1_base_height_below_min or base_height_l2
        if any(t.kind == "g1_base_height_below_min" for t in ir.terminations) or any(
            r.kind == "base_height_l2" for r in ir.active_rewards()
        ):
            lines.extend(_body_read_lines("0", "e", "emask", "    ", "root"))

    # Emit terminations
    for t in ir.terminations:
        if t.kind == "opaque":
            continue
        dst = "is_trunc" if t.is_timeout else "is_term"
        if t.kind == "time_out":
            lines.append(f"    {dst} = {dst} | (step_v >= {ir.max_episode_length}).to(tl.int32)")
        elif t.kind == "motion_clip_end":
            lines.extend(
                [
                    "    _ts = tl.load(m_tsteps_ptr + e, mask=emask, other=0)",
                    "    _ce = tl.load(m_clip_ends_ptr + e, mask=emask, other=0)",
                    f"    {dst} = {dst} | (_ts >= _ce).to(tl.int32)",
                ]
            )
        elif t.kind == "bad_anchor_pos_z":
            lines.append(
                f"    {dst} = {dst} | (anchor_dz > {float(t.params['threshold'])!r}).to(tl.int32)"
            )
        elif t.kind == "bad_anchor_ori":
            lines.append(
                f"    {dst} = {dst} | (anchor_ori_zdiff > {float(t.params['threshold'])!r}).to(tl.int32)"
            )
        elif t.kind == "bad_motion_body_pos_z":
            lines.append(f"    {dst} = {dst} | bad_body_z")
        elif t.kind == "g1_tilt_exceeded":
            soff = sensor_offsets[t.sensor_index]
            lines.extend(
                [
                    f"    _upz = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 2}, mask=emask, other=1.0)",
                    f"    {dst} = {dst} | (libdevice.acos(tl.clamp(_upz, -1.0, 1.0)) > {float(t.params['max_tilt_rad'])!r}).to(tl.int32)",
                ]
            )
        elif t.kind == "g1_base_height_below_min":
            lines.append(
                f"    {dst} = {dst} | (root_pz < {float(t.params['minimum_height'])!r}).to(tl.int32)"
            )
        else:
            raise NotImplementedError(
                f"Triton emitter does not support termination kind {t.kind!r}"
            )

    if ir.is_finite_horizon:
        lines.append("    is_term = is_term | is_trunc")
        lines.append("    is_trunc = tl.zeros((BLOCK_E,), dtype=tl.int32)")
    lines.extend(
        [
            "    is_done = is_term | is_trunc",
            "    tl.store(term_out_ptr + e, is_term.to(tl.uint8), mask=emask)",
            "    tl.store(trunc_out_ptr + e, is_trunc.to(tl.uint8), mask=emask)",
            "    tl.store(done_out_ptr + e, is_done.to(tl.uint8), mask=emask)",
        ]
    )

    # Emit rewards (active only — 0-weight already pruned by DCE!)
    for r in ir.active_rewards():
        if r.kind == "opaque":
            continue
        raw_w_expr = (
            f"tl.load(rew_weights_ptr + {r.term_index})"
            if ir.has_dynamic_reward_weights
            else f"{r.weight!r}"
        )
        if r.kind == "motion_global_anchor_pos_exp":
            inv = 1.0 / (float(r.params["std"]) ** 2)
            lines.append(f"    _rv = tl.exp(-anchor_pos_sq * {inv!r})")
        elif r.kind == "motion_global_anchor_ori_exp":
            inv = 1.0 / (float(r.params["std"]) ** 2)
            lines.append(f"    _rv = tl.exp(-anchor_ori_sq * {inv!r})")
        elif r.kind == "motion_rel_body_pos_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = tl.exp(-acc_bpos_err * {inv!r})")
        elif r.kind == "motion_rel_body_ori_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = tl.exp(-acc_bori_err * {inv!r})")
        elif r.kind == "motion_global_body_lin_vel_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = tl.exp(-acc_blin_err * {inv!r})")
        elif r.kind == "motion_global_body_ang_vel_exp":
            inv = 1.0 / (nb * float(r.params["std"]) ** 2)
            lines.append(f"    _rv = tl.exp(-acc_bang_err * {inv!r})")
        elif r.kind == "undesired_body_contacts":
            lines.append("    _rv = acc_undesired")
        elif r.kind == "action_rate_l2":
            lines.extend(
                [
                    "    _ar_acc = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                    f"    for _a in range({act_dim}):",
                    "        _ca = tl.load(cur_act_ptr + e * ACT_DIM + _a, mask=emask, other=0.0)",
                    "        _pa = tl.load(prev_act_ptr + e * ACT_DIM + _a, mask=emask, other=0.0)",
                    "        _da = _ca - _pa",
                    "        _ar_acc += _da * _da",
                    "    _rv = _ar_acc",
                ]
            )
        elif r.kind == "motion_joint_pos_limits":
            lines.extend(
                [
                    "    _jl_acc = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                    f"    for _j in range({num_joints}):",
                    f"        _jp = tl.load(qpos_ptr + e * QPOS_STRIDE + {qpos_start} + _j, mask=emask, other=0.0)",
                    "        _lo = tl.load(soft_lim_ptr + _j * 2 + 0)",
                    "        _hi = tl.load(soft_lim_ptr + _j * 2 + 1)",
                    "        _v = tl.maximum(_lo - _jp, 0.0) + tl.maximum(_jp - _hi, 0.0)",
                    "        _jl_acc += _v * _v",
                    "    _rv = _jl_acc",
                ]
            )
        elif r.kind == "track_lin_vel_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            inv = 1.0 / float(r.params["sigma"])
            lines.extend(
                [
                    "    _cx = tl.load(vel_cmd_ptr + e * 3 + 0, mask=emask, other=0.0)",
                    "    _cy = tl.load(vel_cmd_ptr + e * 3 + 1, mask=emask, other=0.0)",
                    f"    _lvx = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 0}, mask=emask, other=0.0)",
                    f"    _lvy = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 1}, mask=emask, other=0.0)",
                    f"    _rv = tl.exp(-((_cx - _lvx) * (_cx - _lvx) + (_cy - _lvy) * (_cy - _lvy)) * {inv!r})",
                ]
            )
        elif r.kind == "track_ang_vel_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            inv = 1.0 / float(r.params["sigma"])
            lines.extend(
                [
                    "    _cz = tl.load(vel_cmd_ptr + e * 3 + 2, mask=emask, other=0.0)",
                    f"    _gz = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 2}, mask=emask, other=0.0)",
                    f"    _rv = tl.exp(-((_cz - _gz) * (_cz - _gz)) * {inv!r})",
                ]
            )
        elif r.kind == "ang_vel_xy_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.extend(
                [
                    f"    _gx = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 0}, mask=emask, other=0.0)",
                    f"    _gy = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 1}, mask=emask, other=0.0)",
                    "    _rv = _gx * _gx + _gy * _gy",
                ]
            )
        elif r.kind == "lin_vel_z_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.extend(
                [
                    f"    _lvz = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 2}, mask=emask, other=0.0)",
                    "    _rv = _lvz * _lvz",
                ]
            )
        elif r.kind == "orientation_sensor":
            soff = sensor_offsets[r.sensor_indices[0]]
            lines.extend(
                [
                    f"    _ux = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 0}, mask=emask, other=0.0)",
                    f"    _uy = tl.load(sensors_ptr + e * SENSOR_STRIDE + {soff + 1}, mask=emask, other=0.0)",
                    "    _rv = _ux * _ux + _uy * _uy",
                ]
            )
        elif r.kind == "base_height_l2":
            lines.extend(
                [
                    f"    _bh = root_pz - {float(r.params['target_height'])!r}",
                    "    _rv = _bh * _bh",
                ]
            )
        elif r.kind == "weighted_pose":
            lines.extend(
                [
                    "    _wp_acc = tl.zeros((BLOCK_E,), dtype=tl.float32)",
                    f"    for _j in range({num_joints}):",
                    f"        _jp = tl.load(qpos_ptr + e * QPOS_STRIDE + {qpos_start} + _j, mask=emask, other=0.0)",
                    "        _dp = tl.load(def_jpos_ptr + _j)",
                    "        _pw = tl.load(pose_weights_ptr + _j)",
                    "        _dj = _jp - _dp",
                    "        _wp_acc += _pw * _dj * _dj",
                    "    _rv = _wp_acc",
                ]
            )
        elif r.kind == "penalty_feet_ori":
            sl = sensor_offsets[r.sensor_indices[0]]
            sr = sensor_offsets[r.sensor_indices[1]]
            lines.extend(
                [
                    f"    _lq1 = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sl + 1}, mask=emask, other=0.0)",
                    f"    _lq2 = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sl + 2}, mask=emask, other=0.0)",
                    f"    _rq1 = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sr + 1}, mask=emask, other=0.0)",
                    f"    _rq2 = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sr + 2}, mask=emask, other=0.0)",
                    "    _rv = _lq1 * _lq1 + _lq2 * _lq2 + _rq1 * _rq1 + _rq2 * _rq2",
                ]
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
                    f"    _lh = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sl + 2}, mask=emask, other=0.0)",
                    f"    _rh = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sr + 2}, mask=emask, other=0.0)",
                    f"    _fv = tl.load(sensors_ptr + e * SENSOR_STRIDE + {sv + 0}, mask=emask, other=0.0)",
                    f"    _lt = _bezier_foot_h(_gp0, {sh!r})",
                    f"    _rt = _bezier_foot_h(_gp1, {sh!r})",
                    "    _fperr = (_lh - _lt) * (_lh - _lt) + (_rh - _rt) * (_rh - _rt)",
                    f"    _gate = (tl.maximum(_fv, 0.0) >= {mfs!r}).to(tl.float32)",
                    f"    _rv = tl.exp(-_fperr * {inv!r}) * _gate",
                ]
            )
        elif r.kind == "alive":
            lines.append("    _rv = tl.full((BLOCK_E,), 1.0, dtype=tl.float32)")
        elif r.kind == "is_alive":
            lines.append("    _rv = (1 - is_term).to(tl.float32)")
        elif r.kind == "is_terminated":
            lines.append("    _rv = is_term.to(tl.float32)")
        else:
            raise NotImplementedError(f"Triton emitter does not support reward kind {r.kind!r}")
        lines.extend(
            [
                f"    _rw_unscaled = _rv * {raw_w_expr}",
                f"    tl.store(step_rew_ptr + e * NUM_REW_TERMS + {r.term_index}, _rw_unscaled, mask=emask)",
                f"    rew += _rw_unscaled * {scale_dt!r}",
            ]
        )

    lines.extend(
        [
            "    tl.store(rew_out_ptr + e, rew, mask=emask)",
            "    _ok = tl.min(tl.where(emask, _is_finite_f32(rew).to(tl.int32), 1), axis=0)",
            "    if _ok == 0:",
            "        tl.store(finite_ok_ptr, tl.cast(0, tl.uint8))",
            "",
        ]
    )

    # ------------------------------------------------------------------
    # Helper to emit observation writing for both POST_STEP and POST_RESET
    # ------------------------------------------------------------------
    def _emit_obs_writer_block(
        indent: str,
        e_expr: str,
        emask_expr: str,
        write_next: bool,
        scalar_env: bool,
    ) -> list[str]:
        out: list[str] = []
        if scalar_env:
            out.append(f"{indent}_ok_obs = 1")
            load_m = ""
            store_m = ""
        else:
            out.append(f"{indent}_ok_obs = tl.full((BLOCK_E,), 1, dtype=tl.int32)")
            load_m = f", mask={emask_expr}, other=0.0"
            store_m = f", mask={emask_expr}"

        def _store_obs(
            group_key: str, col_expr: str, val_var: str, st_indent: str = indent
        ) -> None:
            if group_key == "obs":
                if write_next:
                    out.append(
                        f"{st_indent}tl.store(next_actor_ptr + ({e_expr}) * ACTOR_DIM + ({col_expr}), {val_var}{store_m})"
                    )
                    out.append(
                        f"{st_indent}tl.store(obs_actor_ptr + ({e_expr}) * ACTOR_DIM + ({col_expr}), {val_var}{store_m})"
                    )
                else:
                    out.append(
                        f"{st_indent}tl.store(obs_actor_ptr + ({e_expr}) * ACTOR_DIM + ({col_expr}), {val_var}{store_m})"
                    )
            else:
                if write_next:
                    out.append(
                        f"{st_indent}tl.store(next_critic_ptr + ({e_expr}) * CRITIC_DIM + ({col_expr}), {val_var}{store_m})"
                    )
                    out.append(
                        f"{st_indent}tl.store(obs_critic_ptr + ({e_expr}) * CRITIC_DIM + ({col_expr}), {val_var}{store_m})"
                    )
                else:
                    out.append(
                        f"{st_indent}tl.store(obs_critic_ptr + ({e_expr}) * CRITIC_DIM + ({col_expr}), {val_var}{store_m})"
                    )
            if scalar_env:
                out.append(f"{st_indent}_ok_obs = _ok_obs & _is_finite_f32({val_var}).to(tl.int32)")
            else:
                out.append(
                    f"{st_indent}_ok_obs = _ok_obs & tl.where({emask_expr}, _is_finite_f32({val_var}).to(tl.int32), 1)"
                )

        for group in ir.obs_groups:
            gkey = group.output_key
            for term in group.terms:
                if term.kind == "opaque":
                    continue
                off = term.offset
                w = term.width
                if term.kind == "generated_commands":
                    src = (
                        "m_cmd_ptr"
                        if (mref is not None and term.command_name == mref.command_name)
                        else "vel_cmd_ptr"
                    )
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(f"{indent}    _v = tl.load({src} + ({e_expr}) * {w} + _k{load_m})")
                    out.extend(
                        _emit_obs_noise_scale_expr(
                            "_v", term, e_expr, "_k", "SEED_U32", "step_u32", indent + "    "
                        )
                    )
                    _store_obs(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "motion_anchor_pos_b":
                    for c in range(3):
                        out.append(
                            f"{indent}_v = tl.load(m_apos_b_ptr + ({e_expr}) * 3 + {c}{load_m})"
                        )
                        out.extend(
                            _emit_obs_noise_scale_expr(
                                "_v", term, e_expr, str(c), "SEED_U32", "step_u32", indent
                            )
                        )
                        _store_obs(gkey, str(off + c), "_v")
                elif term.kind == "motion_anchor_ori_b":
                    for c in range(6):
                        out.append(
                            f"{indent}_v = tl.load(m_aori_b_ptr + ({e_expr}) * 6 + {c}{load_m})"
                        )
                        out.extend(
                            _emit_obs_noise_scale_expr(
                                "_v", term, e_expr, str(c), "SEED_U32", "step_u32", indent
                            )
                        )
                        _store_obs(gkey, str(off + c), "_v")
                elif term.kind == "robot_body_pos_b":
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(
                        f"{indent}    _v = tl.load(m_rbpos_b_ptr + ({e_expr}) * {w} + _k{load_m})"
                    )
                    out.extend(
                        _emit_obs_noise_scale_expr(
                            "_v", term, e_expr, "_k", "SEED_U32", "step_u32", indent + "    "
                        )
                    )
                    _store_obs(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "robot_body_ori_b":
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(
                        f"{indent}    _v = tl.load(m_rbori_b_ptr + ({e_expr}) * {w} + _k{load_m})"
                    )
                    out.extend(
                        _emit_obs_noise_scale_expr(
                            "_v", term, e_expr, "_k", "SEED_U32", "step_u32", indent + "    "
                        )
                    )
                    _store_obs(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind in ("builtin_sensor", "projected_gravity_from_sensor"):
                    soff = sensor_offsets[term.sensor_index]
                    sign = "-" if term.kind == "projected_gravity_from_sensor" else ""
                    for c in range(w):
                        out.append(
                            f"{indent}_v = {sign}tl.load(sensors_ptr + ({e_expr}) * SENSOR_STRIDE + {soff + c}{load_m})"
                        )
                        out.extend(
                            _emit_obs_noise_scale_expr(
                                "_v", term, e_expr, str(c), "SEED_U32", "step_u32", indent
                            )
                        )
                        _store_obs(gkey, str(off + c), "_v")
                elif term.kind in (
                    "motion_joint_pos_rel",
                    "motion_joint_pos_rel_biased",
                    "joint_pos_rel",
                ):
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(
                        f"{indent}    _v = tl.load(qpos_ptr + ({e_expr}) * QPOS_STRIDE + {qpos_start} + _k{load_m}) - tl.load(def_jpos_ptr + _k)"
                    )
                    if term.kind == "motion_joint_pos_rel_biased":
                        out.append(
                            f"{indent}    _v = _v + tl.load(encoder_bias_ptr + ({e_expr}) * NJ + _k{load_m})"
                        )
                    if has_jdb and term.kind in (
                        "motion_joint_pos_rel",
                        "motion_joint_pos_rel_biased",
                    ):
                        out.append(
                            f"{indent}    _v = _v - tl.load(jdb_ptr + ({e_expr}) * NJ + _k{load_m})"
                        )
                    out.extend(
                        _emit_obs_noise_scale_expr(
                            "_v", term, e_expr, "_k", "SEED_U32", "step_u32", indent + "    "
                        )
                    )
                    _store_obs(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "joint_vel_rel":
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(
                        f"{indent}    _v = tl.load(qvel_ptr + ({e_expr}) * QVEL_STRIDE + {qvel_start} + _k{load_m}) - tl.load(def_jvel_ptr + _k)"
                    )
                    out.extend(
                        _emit_obs_noise_scale_expr(
                            "_v", term, e_expr, "_k", "SEED_U32", "step_u32", indent + "    "
                        )
                    )
                    _store_obs(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "last_action":
                    out.append(f"{indent}for _k in range({w}):")
                    out.append(
                        f"{indent}    _v = tl.load(cur_act_ptr + ({e_expr}) * ACT_DIM + _k{load_m})"
                    )
                    out.extend(
                        _emit_obs_noise_scale_expr(
                            "_v", term, e_expr, "_k", "SEED_U32", "step_u32", indent + "    "
                        )
                    )
                    _store_obs(gkey, f"{off} + _k", "_v", indent + "    ")
                elif term.kind == "g1_gait_phase":
                    for c in range(2):
                        out.append(
                            f"{indent}_v = tl.load(gait_phase_ptr + ({e_expr}) * 2 + {c}{load_m})"
                        )
                        out.extend(
                            _emit_obs_noise_scale_expr(
                                "_v", term, e_expr, str(c), "SEED_U32", "step_u32", indent
                            )
                        )
                        _store_obs(gkey, str(off + c), "_v")
                else:
                    raise NotImplementedError(
                        f"Triton emitter does not support obs kind {term.kind!r}"
                    )

        if scalar_env:
            out.extend(
                [
                    f"{indent}if _ok_obs == 0:",
                    f"{indent}    tl.store(finite_ok_ptr, tl.cast(0, tl.uint8))",
                ]
            )
        else:
            out.extend(
                [
                    f"{indent}if tl.min(_ok_obs, axis=0) == 0:",
                    f"{indent}    tl.store(finite_ok_ptr, tl.cast(0, tl.uint8))",
                ]
            )
        return out

    # ------------------------------------------------------------------
    # Kernel 2b: post_step_cmd_obs_kernel (BLOCK_E = 32 vectorized over envs)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "@triton.jit",
            "def post_step_cmd_obs_kernel(",
            "    qpos_ptr, qvel_ptr, QPOS_STRIDE: tl.constexpr, QVEL_STRIDE: tl.constexpr,",
            "    sensors_ptr, SENSOR_STRIDE: tl.constexpr,",
            "    done_ptr, cur_act_ptr, def_jpos_ptr, def_jvel_ptr, encoder_bias_ptr, jdb_ptr,",
            "    env_origins_ptr, step_ctr_ptr,",
            "    next_actor_ptr, next_critic_ptr, obs_actor_ptr, obs_critic_ptr, finite_ok_ptr,",
            "    m_feat_ptr, M_FEAT_STRIDE: tl.constexpr, m_fclip_ptr,",
            "    m_tsteps_ptr, m_cclip_ptr,",
            "    m_jpos_ptr, m_jvel_ptr, m_bpos_loc_ptr, m_bquat_w_ptr,",
            "    m_blin_w_ptr, m_bang_w_ptr, m_bpos_w_ptr, m_cmd_ptr,",
            "    rb_pos_ptr, rb_quat_ptr,",
            "    m_bpos_rel_ptr, m_bquat_rel_ptr, m_apos_b_ptr, m_aori_b_ptr,",
            "    m_rbpos_b_ptr, m_rbori_b_ptr,",
            "    vel_cmd_ptr, gait_phase_ptr,",
            "    N: tl.constexpr, NB_TRK: tl.constexpr, NJ: tl.constexpr,",
            "    ACT_DIM: tl.constexpr, ACTOR_DIM: tl.constexpr, CRITIC_DIM: tl.constexpr,",
            "    BLOCK_E: tl.constexpr,",
            "):",
            "    pid = tl.program_id(0)",
            "    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)",
            "    emask = e < N",
            "    step_u32 = tl.load(step_ctr_ptr).to(tl.uint32)",
        ]
    )
    if has_motion:
        j_end = num_joints
        v_end = num_joints * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        lines.extend(
            [
                "    is_done = tl.load(done_ptr + e, mask=emask, other=0) != 0",
                "    active = (~is_done).to(tl.int32)",
                "    ts = tl.load(m_tsteps_ptr + e, mask=emask, other=0)",
                "    ce = tl.load(m_fclip_ptr + ts, mask=emask, other=0)",
                "    nf = tl.minimum(ts + active, ce)",
                "    tl.store(m_tsteps_ptr + e, nf, mask=emask)",
                "    old_ce = tl.load(m_cclip_ptr + e, mask=emask, other=0)",
                "    tl.store(m_cclip_ptr + e, tl.where(active != 0, ce, old_ce), mask=emask)",
                "    # Gather motion packet row directly into fixed-address carriers",
                "    fbase = nf.to(tl.int64) * M_FEAT_STRIDE",
                f"    for _j in range({num_joints}):",
                "        _jp = tl.load(m_feat_ptr + fbase + _j, mask=emask, other=0.0)",
                f"        _jv = tl.load(m_feat_ptr + fbase + {j_end} + _j, mask=emask, other=0.0)",
                "        tl.store(m_jpos_ptr + e * NJ + _j, _jp, mask=emask)",
                "        tl.store(m_jvel_ptr + e * NJ + _j, _jv, mask=emask)",
                f"        tl.store(m_cmd_ptr + e * {v_end} + _j, _jp, mask=emask)",
                f"        tl.store(m_cmd_ptr + e * {v_end} + {j_end} + _j, _jv, mask=emask)",
                "    ox = tl.load(env_origins_ptr + e * 3 + 0, mask=emask, other=0.0)",
                "    oy = tl.load(env_origins_ptr + e * 3 + 1, mask=emask, other=0.0)",
                "    oz = tl.load(env_origins_ptr + e * 3 + 2, mask=emask, other=0.0)",
                "    # Load anchor motion & robot poses first for fused relative transforms",
                f"    _mapx = tl.load(m_feat_ptr + fbase + {v_end + anchor_idx * 3 + 0}, mask=emask, other=0.0)",
                f"    _mapy = tl.load(m_feat_ptr + fbase + {v_end + anchor_idx * 3 + 1}, mask=emask, other=0.0)",
                f"    _mapz = tl.load(m_feat_ptr + fbase + {v_end + anchor_idx * 3 + 2}, mask=emask, other=0.0)",
                f"    _maqw = tl.load(m_feat_ptr + fbase + {bp_end + anchor_idx * 4 + 0}, mask=emask, other=1.0)",
                f"    _maqx = tl.load(m_feat_ptr + fbase + {bp_end + anchor_idx * 4 + 1}, mask=emask, other=0.0)",
                f"    _maqy = tl.load(m_feat_ptr + fbase + {bp_end + anchor_idx * 4 + 2}, mask=emask, other=0.0)",
                f"    _maqz = tl.load(m_feat_ptr + fbase + {bp_end + anchor_idx * 4 + 3}, mask=emask, other=0.0)",
                f"    _rapx = tl.load(rb_pos_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 0}, mask=emask, other=0.0)",
                f"    _rapy = tl.load(rb_pos_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 1}, mask=emask, other=0.0)",
                f"    _rapz = tl.load(rb_pos_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 2}, mask=emask, other=0.0)",
                f"    _raqw = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 0}, mask=emask, other=1.0)",
                f"    _raqx = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 1}, mask=emask, other=0.0)",
                f"    _raqy = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 2}, mask=emask, other=0.0)",
                f"    _raqz = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 3}, mask=emask, other=0.0)",
                "    _yw, _yx, _yy, _yz = _qmul(_raqw, _raqx, _raqy, _raqz, _maqw, -_maqx, -_maqy, -_maqz)",
                "    _yaw = libdevice.atan2(2.0 * (_yw * _yz + _yx * _yy), 1.0 - 2.0 * (_yy * _yy + _yz * _yz))",
                "    _dw = tl.cos(0.25 * _yaw)",
                "    _dz = tl.sin(0.25 * _yaw)",
                "    # Anchor relative observations",
                "    _apbx, _apby, _apbz = _qapply_inv(_raqw, _raqx, _raqy, _raqz, (_mapx + ox) - _rapx, (_mapy + oy) - _rapy, (_mapz + oz) - _rapz)",
                "    tl.store(m_apos_b_ptr + e * 3 + 0, _apbx, mask=emask)",
                "    tl.store(m_apos_b_ptr + e * 3 + 1, _apby, mask=emask)",
                "    tl.store(m_apos_b_ptr + e * 3 + 2, _apbz, mask=emask)",
                "    _aqw, _aqx, _aqy, _aqz = _qmul(_raqw, -_raqx, -_raqy, -_raqz, _maqw, _maqx, _maqy, _maqz)",
                "    _ao0, _ao1, _ao2, _ao3, _ao4, _ao5 = _qrot6(_aqw, _aqx, _aqy, _aqz)",
                "    tl.store(m_aori_b_ptr + e * 6 + 0, _ao0, mask=emask)",
                "    tl.store(m_aori_b_ptr + e * 6 + 1, _ao1, mask=emask)",
                "    tl.store(m_aori_b_ptr + e * 6 + 2, _ao2, mask=emask)",
                "    tl.store(m_aori_b_ptr + e * 6 + 3, _ao3, mask=emask)",
                "    tl.store(m_aori_b_ptr + e * 6 + 4, _ao4, mask=emask)",
                "    tl.store(m_aori_b_ptr + e * 6 + 5, _ao5, mask=emask)",
                f"    for b in range({nb}):",
                "        _o3 = e * NB_TRK * 3 + b * 3",
                "        _o4 = e * NB_TRK * 4 + b * 4",
                "        _o6 = e * NB_TRK * 6 + b * 6",
                f"        _bpx = tl.load(m_feat_ptr + fbase + {v_end} + b * 3 + 0, mask=emask, other=0.0)",
                f"        _bpy = tl.load(m_feat_ptr + fbase + {v_end} + b * 3 + 1, mask=emask, other=0.0)",
                f"        _bpz = tl.load(m_feat_ptr + fbase + {v_end} + b * 3 + 2, mask=emask, other=0.0)",
                f"        _bqw = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 0, mask=emask, other=1.0)",
                f"        _bqx = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 1, mask=emask, other=0.0)",
                f"        _bqy = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 2, mask=emask, other=0.0)",
                f"        _bqz = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 3, mask=emask, other=0.0)",
                f"        _blx = tl.load(m_feat_ptr + fbase + {bq_end} + b * 3 + 0, mask=emask, other=0.0)",
                f"        _bly = tl.load(m_feat_ptr + fbase + {bq_end} + b * 3 + 1, mask=emask, other=0.0)",
                f"        _blz = tl.load(m_feat_ptr + fbase + {bq_end} + b * 3 + 2, mask=emask, other=0.0)",
                f"        _bax = tl.load(m_feat_ptr + fbase + {bl_end} + b * 3 + 0, mask=emask, other=0.0)",
                f"        _bay = tl.load(m_feat_ptr + fbase + {bl_end} + b * 3 + 1, mask=emask, other=0.0)",
                f"        _baz = tl.load(m_feat_ptr + fbase + {bl_end} + b * 3 + 2, mask=emask, other=0.0)",
                "        tl.store(m_bpos_loc_ptr + _o3 + 0, _bpx, mask=emask)",
                "        tl.store(m_bpos_loc_ptr + _o3 + 1, _bpy, mask=emask)",
                "        tl.store(m_bpos_loc_ptr + _o3 + 2, _bpz, mask=emask)",
                "        tl.store(m_bpos_w_ptr + _o3 + 0, _bpx + ox, mask=emask)",
                "        tl.store(m_bpos_w_ptr + _o3 + 1, _bpy + oy, mask=emask)",
                "        tl.store(m_bpos_w_ptr + _o3 + 2, _bpz + oz, mask=emask)",
                "        tl.store(m_bquat_w_ptr + _o4 + 0, _bqw, mask=emask)",
                "        tl.store(m_bquat_w_ptr + _o4 + 1, _bqx, mask=emask)",
                "        tl.store(m_bquat_w_ptr + _o4 + 2, _bqy, mask=emask)",
                "        tl.store(m_bquat_w_ptr + _o4 + 3, _bqz, mask=emask)",
                "        tl.store(m_blin_w_ptr + _o3 + 0, _blx, mask=emask)",
                "        tl.store(m_blin_w_ptr + _o3 + 1, _bly, mask=emask)",
                "        tl.store(m_blin_w_ptr + _o3 + 2, _blz, mask=emask)",
                "        tl.store(m_bang_w_ptr + _o3 + 0, _bax, mask=emask)",
                "        tl.store(m_bang_w_ptr + _o3 + 1, _bay, mask=emask)",
                "        tl.store(m_bang_w_ptr + _o3 + 2, _baz, mask=emask)",
                "        _rqw, _rqx, _rqy, _rqz = _qmul(_dw, 0.0, 0.0, _dz, _bqw, _bqx, _bqy, _bqz)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 0, _rqw, mask=emask)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 1, _rqx, mask=emask)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 2, _rqy, mask=emask)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 3, _rqz, mask=emask)",
                "        _rx, _ry, _rz = _qapply(_dw, 0.0, 0.0, _dz, _bpx - _mapx, _bpy - _mapy, _bpz - _mapz)",
                "        tl.store(m_bpos_rel_ptr + _o3 + 0, _rx + _rapx, mask=emask)",
                "        tl.store(m_bpos_rel_ptr + _o3 + 1, _ry + _rapy, mask=emask)",
                "        tl.store(m_bpos_rel_ptr + _o3 + 2, _bpz, mask=emask)",
                "        _cbpx = tl.load(rb_pos_ptr + _o3 + 0, mask=emask, other=0.0)",
                "        _cbpy = tl.load(rb_pos_ptr + _o3 + 1, mask=emask, other=0.0)",
                "        _cbpz = tl.load(rb_pos_ptr + _o3 + 2, mask=emask, other=0.0)",
                "        _pbx, _pby, _pbz = _qapply_inv(_raqw, _raqx, _raqy, _raqz, _cbpx - _rapx, _cbpy - _rapy, _cbpz - _rapz)",
                "        tl.store(m_rbpos_b_ptr + _o3 + 0, _pbx, mask=emask)",
                "        tl.store(m_rbpos_b_ptr + _o3 + 1, _pby, mask=emask)",
                "        tl.store(m_rbpos_b_ptr + _o3 + 2, _pbz, mask=emask)",
                "        _cbqw = tl.load(rb_quat_ptr + _o4 + 0, mask=emask, other=1.0)",
                "        _cbqx = tl.load(rb_quat_ptr + _o4 + 1, mask=emask, other=0.0)",
                "        _cbqy = tl.load(rb_quat_ptr + _o4 + 2, mask=emask, other=0.0)",
                "        _cbqz = tl.load(rb_quat_ptr + _o4 + 3, mask=emask, other=0.0)",
                "        _oqw, _oqx, _oqy, _oqz = _qmul(_raqw, -_raqx, -_raqy, -_raqz, _cbqw, _cbqx, _cbqy, _cbqz)",
                "        _r0, _r1, _r2, _r3, _r4, _r5 = _qrot6(_oqw, _oqx, _oqy, _oqz)",
                "        tl.store(m_rbori_b_ptr + _o6 + 0, _r0, mask=emask)",
                "        tl.store(m_rbori_b_ptr + _o6 + 1, _r1, mask=emask)",
                "        tl.store(m_rbori_b_ptr + _o6 + 2, _r2, mask=emask)",
                "        tl.store(m_rbori_b_ptr + _o6 + 3, _r3, mask=emask)",
                "        tl.store(m_rbori_b_ptr + _o6 + 4, _r4, mask=emask)",
                "        tl.store(m_rbori_b_ptr + _o6 + 5, _r5, mask=emask)",
            ]
        )

    lines.extend(_emit_obs_writer_block("    ", "e", "emask", write_next=True, scalar_env=False))
    lines.append("")

    # ------------------------------------------------------------------
    # Kernel 3: masked_reset_prep_kernel (MotionCommand, 1 block/env, early exit!)
    # ------------------------------------------------------------------
    if has_motion:
        assert ir.motion_ref is not None
        j_end = num_joints
        v_end = num_joints * 2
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
                "@triton.jit",
                "def masked_reset_prep_kernel(",
                "    mask_ptr, frames_ptr, m_feat_ptr, M_FEAT_STRIDE: tl.constexpr,",
                "    env_origins_ptr, soft_lim_ptr, step_ctr_ptr,",
                "    jpos_out_ptr, jvel_out_ptr, root_out_ptr,",
                "    m_jpos_ptr, m_jvel_ptr, m_bpos_loc_ptr, m_bquat_w_ptr,",
                "    m_blin_w_ptr, m_bang_w_ptr, m_bpos_w_ptr, m_cmd_ptr, jdb_ptr,",
                "    N: tl.constexpr, NB_TRK: tl.constexpr, NJ: tl.constexpr,",
                "):",
                "    e = tl.program_id(0)",
                "    if e >= N:",
                "        return",
                "    if tl.load(mask_ptr + e) == 0:",
                "        return",
                "    step_u32 = tl.load(step_ctr_ptr).to(tl.uint32)",
                "    eu = e.to(tl.uint32)",
                "    fr = tl.load(frames_ptr + e).to(tl.int64)",
                "    fbase = fr * M_FEAT_STRIDE",
                f"    for _j in range({num_joints}):",
                "        _jp = tl.load(m_feat_ptr + fbase + _j)",
                f"        _jv = tl.load(m_feat_ptr + fbase + {j_end} + _j)",
                "        tl.store(m_jpos_ptr + e * NJ + _j, _jp)",
                "        tl.store(m_jvel_ptr + e * NJ + _j, _jv)",
                f"        tl.store(m_cmd_ptr + e * {v_end} + _j, _jp)",
                f"        tl.store(m_cmd_ptr + e * {v_end} + {j_end} + _j, _jv)",
                f"        _jn = _prng_uniform(SEED_U32, step_u32, eu, 32 + _j, {j_lo!r}, {j_hi!r})",
                "        _lo = tl.load(soft_lim_ptr + _j * 2 + 0)",
                "        _hi = tl.load(soft_lim_ptr + _j * 2 + 1)",
                "        tl.store(jpos_out_ptr + e * NJ + _j, tl.clamp(_jp + _jn, _lo, _hi))",
                "        tl.store(jvel_out_ptr + e * NJ + _j, _jv)",
                *(
                    [
                        f"        _jdb = _prng_uniform(SEED_U32, step_u32, eu, 64 + _j, {jdb_lo!r}, {jdb_hi!r})",
                        "        tl.store(jdb_ptr + e * NJ + _j, _jdb)",
                    ]
                    if has_jdb
                    else []
                ),
                "    ox = tl.load(env_origins_ptr + e * 3 + 0)",
                "    oy = tl.load(env_origins_ptr + e * 3 + 1)",
                "    oz = tl.load(env_origins_ptr + e * 3 + 2)",
                f"    for b in range({nb}):",
                "        _o3 = e * NB_TRK * 3 + b * 3",
                "        _o4 = e * NB_TRK * 4 + b * 4",
                f"        _px = tl.load(m_feat_ptr + fbase + {v_end} + b * 3 + 0)",
                f"        _py = tl.load(m_feat_ptr + fbase + {v_end} + b * 3 + 1)",
                f"        _pz = tl.load(m_feat_ptr + fbase + {v_end} + b * 3 + 2)",
                f"        _qw = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 0)",
                f"        _qx = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 1)",
                f"        _qy = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 2)",
                f"        _qz = tl.load(m_feat_ptr + fbase + {bp_end} + b * 4 + 3)",
                f"        _lx = tl.load(m_feat_ptr + fbase + {bq_end} + b * 3 + 0)",
                f"        _ly = tl.load(m_feat_ptr + fbase + {bq_end} + b * 3 + 1)",
                f"        _lz = tl.load(m_feat_ptr + fbase + {bq_end} + b * 3 + 2)",
                f"        _ax = tl.load(m_feat_ptr + fbase + {bl_end} + b * 3 + 0)",
                f"        _ay = tl.load(m_feat_ptr + fbase + {bl_end} + b * 3 + 1)",
                f"        _az = tl.load(m_feat_ptr + fbase + {bl_end} + b * 3 + 2)",
                "        tl.store(m_bpos_loc_ptr + _o3 + 0, _px)",
                "        tl.store(m_bpos_loc_ptr + _o3 + 1, _py)",
                "        tl.store(m_bpos_loc_ptr + _o3 + 2, _pz)",
                "        tl.store(m_bpos_w_ptr + _o3 + 0, _px + ox)",
                "        tl.store(m_bpos_w_ptr + _o3 + 1, _py + oy)",
                "        tl.store(m_bpos_w_ptr + _o3 + 2, _pz + oz)",
                "        tl.store(m_bquat_w_ptr + _o4 + 0, _qw)",
                "        tl.store(m_bquat_w_ptr + _o4 + 1, _qx)",
                "        tl.store(m_bquat_w_ptr + _o4 + 2, _qy)",
                "        tl.store(m_bquat_w_ptr + _o4 + 3, _qz)",
                "        tl.store(m_blin_w_ptr + _o3 + 0, _lx)",
                "        tl.store(m_blin_w_ptr + _o3 + 1, _ly)",
                "        tl.store(m_blin_w_ptr + _o3 + 2, _lz)",
                "        tl.store(m_bang_w_ptr + _o3 + 0, _ax)",
                "        tl.store(m_bang_w_ptr + _o3 + 1, _ay)",
                "        tl.store(m_bang_w_ptr + _o3 + 2, _az)",
                "        if b == 0:",
                f"            _dx = _prng_uniform(SEED_U32, step_u32, eu, 0, {p_lo[0]!r}, {p_hi[0]!r})",
                f"            _dy = _prng_uniform(SEED_U32, step_u32, eu, 1, {p_lo[1]!r}, {p_hi[1]!r})",
                f"            _dz = _prng_uniform(SEED_U32, step_u32, eu, 2, {p_lo[2]!r}, {p_hi[2]!r})",
                f"            _dr = _prng_uniform(SEED_U32, step_u32, eu, 3, {p_lo[3]!r}, {p_hi[3]!r})",
                f"            _dp = _prng_uniform(SEED_U32, step_u32, eu, 4, {p_lo[4]!r}, {p_hi[4]!r})",
                f"            _dw = _prng_uniform(SEED_U32, step_u32, eu, 5, {p_lo[5]!r}, {p_hi[5]!r})",
                "            _pqw, _pqx, _pqy, _pqz = _qeuler_xyz(_dr, _dp, _dw)",
                "            _rqw, _rqx, _rqy, _rqz = _qmul(_pqw, _pqx, _pqy, _pqz, _qw, _qx, _qy, _qz)",
                f"            _vx = _prng_uniform(SEED_U32, step_u32, eu, 16, {v_lo[0]!r}, {v_hi[0]!r})",
                f"            _vy = _prng_uniform(SEED_U32, step_u32, eu, 17, {v_lo[1]!r}, {v_hi[1]!r})",
                f"            _vz = _prng_uniform(SEED_U32, step_u32, eu, 18, {v_lo[2]!r}, {v_hi[2]!r})",
                f"            _wx = _prng_uniform(SEED_U32, step_u32, eu, 19, {v_lo[3]!r}, {v_hi[3]!r})",
                f"            _wy = _prng_uniform(SEED_U32, step_u32, eu, 20, {v_lo[4]!r}, {v_hi[4]!r})",
                f"            _wz = _prng_uniform(SEED_U32, step_u32, eu, 21, {v_lo[5]!r}, {v_hi[5]!r})",
                "            tl.store(root_out_ptr + e * 13 + 0, _px + ox + _dx)",
                "            tl.store(root_out_ptr + e * 13 + 1, _py + oy + _dy)",
                "            tl.store(root_out_ptr + e * 13 + 2, _pz + oz + _dz)",
                "            tl.store(root_out_ptr + e * 13 + 3, _rqw)",
                "            tl.store(root_out_ptr + e * 13 + 4, _rqx)",
                "            tl.store(root_out_ptr + e * 13 + 5, _rqy)",
                "            tl.store(root_out_ptr + e * 13 + 6, _rqz)",
                "            tl.store(root_out_ptr + e * 13 + 7, _lx + _vx)",
                "            tl.store(root_out_ptr + e * 13 + 8, _ly + _vy)",
                "            tl.store(root_out_ptr + e * 13 + 9, _lz + _vz)",
                "            tl.store(root_out_ptr + e * 13 + 10, _ax + _wx)",
                "            tl.store(root_out_ptr + e * 13 + 11, _ay + _wy)",
                "            tl.store(root_out_ptr + e * 13 + 12, _az + _wz)",
                "",
            ]
        )

    # ------------------------------------------------------------------
    # Kernel 4: masked_post_reset_obs_kernel (1 block/env, 95.5% early exit!)
    # ------------------------------------------------------------------
    lines.extend(
        [
            "@triton.jit",
            "def masked_post_reset_obs_kernel(",
            "    mask_ptr,",
            "    qpos_ptr, qvel_ptr, QPOS_STRIDE: tl.constexpr, QVEL_STRIDE: tl.constexpr,",
            "    xpos_ptr, xquat_ptr, cvel_ptr, subtree_com_ptr, body_ids_ptr, body_root_ids_ptr,",
            "    in_bpos_ptr, in_bquat_ptr, in_blin_ptr, in_bang_ptr,",
            "    sensors_ptr, SENSOR_STRIDE: tl.constexpr,",
            "    cur_act_ptr, def_jpos_ptr, def_jvel_ptr, encoder_bias_ptr, jdb_ptr,",
            "    step_ctr_ptr, obs_actor_ptr, obs_critic_ptr, finite_ok_ptr,",
            "    m_bpos_loc_ptr, m_bpos_w_ptr, m_bquat_w_ptr, m_cmd_ptr,",
            "    rb_pos_ptr, rb_quat_ptr, rb_lin_ptr, rb_ang_ptr,",
            "    m_bpos_rel_ptr, m_bquat_rel_ptr, m_apos_b_ptr, m_aori_b_ptr,",
            "    m_rbpos_b_ptr, m_rbori_b_ptr,",
            "    vel_cmd_ptr, gait_phase_ptr,",
            "    N: tl.constexpr, NB_ALL: tl.constexpr, NB_TRK: tl.constexpr, NJ: tl.constexpr,",
            "    ACT_DIM: tl.constexpr, ACTOR_DIM: tl.constexpr, CRITIC_DIM: tl.constexpr,",
            "):",
            "    e = tl.program_id(0)",
            "    if e >= N:",
            "        return",
            "    if tl.load(mask_ptr + e) == 0:",
            "        return",
            f"    step_u32 = tl.load(step_ctr_ptr).to(tl.uint32) ^ tl.cast({POST_RESET_PRNG_DOMAIN_TAG}, tl.uint32)",
        ]
    )
    if has_motion:
        lines.extend(
            [
                f"    for b in range({nb}):",
                *[
                    ln.replace(", mask=True, other=0.0", "").replace(", mask=True, other=1.0", "")
                    for ln in _body_read_lines("b", "e", "True", "        ", "rb")
                ],
                "        _o3 = e * NB_TRK * 3 + b * 3",
                "        _o4 = e * NB_TRK * 4 + b * 4",
                "        tl.store(rb_pos_ptr + _o3 + 0, rb_px)",
                "        tl.store(rb_pos_ptr + _o3 + 1, rb_py)",
                "        tl.store(rb_pos_ptr + _o3 + 2, rb_pz)",
                "        tl.store(rb_quat_ptr + _o4 + 0, rb_qw)",
                "        tl.store(rb_quat_ptr + _o4 + 1, rb_qx)",
                "        tl.store(rb_quat_ptr + _o4 + 2, rb_qy)",
                "        tl.store(rb_quat_ptr + _o4 + 3, rb_qz)",
                "        tl.store(rb_lin_ptr + _o3 + 0, rb_vx)",
                "        tl.store(rb_lin_ptr + _o3 + 1, rb_vy)",
                "        tl.store(rb_lin_ptr + _o3 + 2, rb_vz)",
                "        tl.store(rb_ang_ptr + _o3 + 0, rb_wx)",
                "        tl.store(rb_ang_ptr + _o3 + 1, rb_wy)",
                "        tl.store(rb_ang_ptr + _o3 + 2, rb_wz)",
                f"    _mapx = tl.load(m_bpos_loc_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 0})",
                f"    _mapy = tl.load(m_bpos_loc_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 1})",
                f"    _mapz = tl.load(m_bpos_loc_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 2})",
                f"    _mwpx = tl.load(m_bpos_w_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 0})",
                f"    _mwpy = tl.load(m_bpos_w_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 1})",
                f"    _mwpz = tl.load(m_bpos_w_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 2})",
                f"    _maqw = tl.load(m_bquat_w_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 0})",
                f"    _maqx = tl.load(m_bquat_w_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 1})",
                f"    _maqy = tl.load(m_bquat_w_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 2})",
                f"    _maqz = tl.load(m_bquat_w_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 3})",
                f"    _rapx = tl.load(rb_pos_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 0})",
                f"    _rapy = tl.load(rb_pos_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 1})",
                f"    _rapz = tl.load(rb_pos_ptr + e * NB_TRK * 3 + {anchor_idx * 3 + 2})",
                f"    _raqw = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 0})",
                f"    _raqx = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 1})",
                f"    _raqy = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 2})",
                f"    _raqz = tl.load(rb_quat_ptr + e * NB_TRK * 4 + {anchor_idx * 4 + 3})",
                "    _yw, _yx, _yy, _yz = _qmul(_raqw, _raqx, _raqy, _raqz, _maqw, -_maqx, -_maqy, -_maqz)",
                "    _yaw = libdevice.atan2(2.0 * (_yw * _yz + _yx * _yy), 1.0 - 2.0 * (_yy * _yy + _yz * _yz))",
                "    _dw = tl.cos(0.25 * _yaw)",
                "    _dz = tl.sin(0.25 * _yaw)",
                "    _apbx, _apby, _apbz = _qapply_inv(_raqw, _raqx, _raqy, _raqz, _mwpx - _rapx, _mwpy - _rapy, _mwpz - _rapz)",
                "    tl.store(m_apos_b_ptr + e * 3 + 0, _apbx)",
                "    tl.store(m_apos_b_ptr + e * 3 + 1, _apby)",
                "    tl.store(m_apos_b_ptr + e * 3 + 2, _apbz)",
                "    _aqw, _aqx, _aqy, _aqz = _qmul(_raqw, -_raqx, -_raqy, -_raqz, _maqw, _maqx, _maqy, _maqz)",
                "    _ao0, _ao1, _ao2, _ao3, _ao4, _ao5 = _qrot6(_aqw, _aqx, _aqy, _aqz)",
                "    tl.store(m_aori_b_ptr + e * 6 + 0, _ao0)",
                "    tl.store(m_aori_b_ptr + e * 6 + 1, _ao1)",
                "    tl.store(m_aori_b_ptr + e * 6 + 2, _ao2)",
                "    tl.store(m_aori_b_ptr + e * 6 + 3, _ao3)",
                "    tl.store(m_aori_b_ptr + e * 6 + 4, _ao4)",
                "    tl.store(m_aori_b_ptr + e * 6 + 5, _ao5)",
                f"    for b in range({nb}):",
                "        _o3 = e * NB_TRK * 3 + b * 3",
                "        _o4 = e * NB_TRK * 4 + b * 4",
                "        _o6 = e * NB_TRK * 6 + b * 6",
                "        _bpx = tl.load(m_bpos_loc_ptr + _o3 + 0)",
                "        _bpy = tl.load(m_bpos_loc_ptr + _o3 + 1)",
                "        _bpz = tl.load(m_bpos_loc_ptr + _o3 + 2)",
                "        _bqw = tl.load(m_bquat_w_ptr + _o4 + 0)",
                "        _bqx = tl.load(m_bquat_w_ptr + _o4 + 1)",
                "        _bqy = tl.load(m_bquat_w_ptr + _o4 + 2)",
                "        _bqz = tl.load(m_bquat_w_ptr + _o4 + 3)",
                "        _rqw, _rqx, _rqy, _rqz = _qmul(_dw, 0.0, 0.0, _dz, _bqw, _bqx, _bqy, _bqz)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 0, _rqw)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 1, _rqx)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 2, _rqy)",
                "        tl.store(m_bquat_rel_ptr + _o4 + 3, _rqz)",
                "        _rx, _ry, _rz = _qapply(_dw, 0.0, 0.0, _dz, _bpx - _mapx, _bpy - _mapy, _bpz - _mapz)",
                "        tl.store(m_bpos_rel_ptr + _o3 + 0, _rx + _rapx)",
                "        tl.store(m_bpos_rel_ptr + _o3 + 1, _ry + _rapy)",
                "        tl.store(m_bpos_rel_ptr + _o3 + 2, _bpz)",
                "        _cbpx = tl.load(rb_pos_ptr + _o3 + 0)",
                "        _cbpy = tl.load(rb_pos_ptr + _o3 + 1)",
                "        _cbpz = tl.load(rb_pos_ptr + _o3 + 2)",
                "        _pbx, _pby, _pbz = _qapply_inv(_raqw, _raqx, _raqy, _raqz, _cbpx - _rapx, _cbpy - _rapy, _cbpz - _rapz)",
                "        tl.store(m_rbpos_b_ptr + _o3 + 0, _pbx)",
                "        tl.store(m_rbpos_b_ptr + _o3 + 1, _pby)",
                "        tl.store(m_rbpos_b_ptr + _o3 + 2, _pbz)",
                "        _cbqw = tl.load(rb_quat_ptr + _o4 + 0)",
                "        _cbqx = tl.load(rb_quat_ptr + _o4 + 1)",
                "        _cbqy = tl.load(rb_quat_ptr + _o4 + 2)",
                "        _cbqz = tl.load(rb_quat_ptr + _o4 + 3)",
                "        _oqw, _oqx, _oqy, _oqz = _qmul(_raqw, -_raqx, -_raqy, -_raqz, _cbqw, _cbqx, _cbqy, _cbqz)",
                "        _r0, _r1, _r2, _r3, _r4, _r5 = _qrot6(_oqw, _oqx, _oqy, _oqz)",
                "        tl.store(m_rbori_b_ptr + _o6 + 0, _r0)",
                "        tl.store(m_rbori_b_ptr + _o6 + 1, _r1)",
                "        tl.store(m_rbori_b_ptr + _o6 + 2, _r2)",
                "        tl.store(m_rbori_b_ptr + _o6 + 3, _r3)",
                "        tl.store(m_rbori_b_ptr + _o6 + 4, _r4)",
                "        tl.store(m_rbori_b_ptr + _o6 + 5, _r5)",
            ]
        )
    lines.extend(_emit_obs_writer_block("    ", "e", "True", write_next=False, scalar_env=True))
    lines.append("")

    return "\n".join(lines)


_MOD_LOAD_LOCK = threading.Lock()


def _load_cached_module(cache_dir: Path, prefix: str, source: str) -> Any:
    """Write ``source`` to a content-addressed file atomically and import it."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"_unilab_mdp_{prefix}_{digest}"
    with _MOD_LOAD_LOCK:
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        path = cache_dir / f"{mod_name}.py"
        if not path.exists() or path.read_text(encoding="utf-8") != source:
            tmp = path.parent / f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            try:
                tmp.write_text(source, encoding="utf-8")
                os.replace(tmp, path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load generated kernel module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(mod_name, None)
            raise
        return module


class TritonStageBackend:
    """Route B1 deterministic Triton megakernel backend."""

    def __init__(
        self,
        ir: TaskIR,
        bindings: CompiledBindings,
        cfg: CompileCfg,
    ) -> None:
        """Emit, cache on disk, and load deterministic ``@triton.jit`` kernels."""
        self._ir = ir
        self._bindings = bindings
        self._cfg = cfg
        self._seed = int(
            cfg.rng_seed
            if cfg.rng_seed is not None
            else (getattr(bindings.env.cfg, "seed", None) or 0)
        )
        self._fallback = InductorStageBackend(ir, bindings, cfg)
        self._fallback_reason = _triton_unsupported_reason(ir, bindings.device)
        self._can_use_triton = self._fallback_reason is None
        self._mod: Any | None = None
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=bindings.device)
        self._dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=bindings.device)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=bindings.device)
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

        if self._can_use_triton:
            source = _emit_triton_module_source(ir, self._seed)
            self._generated_source = source
            self._mod = _load_cached_module(
                cfg.resolved_cache_dir() / "triton", f"triton_{ir.content_hash()}", source
            )
        else:
            self._generated_source = ""
            logger.warning(
                "TritonStageBackend falling back to InductorStageBackend: %s",
                self._fallback_reason,
            )

    @property
    def backend_name(self) -> str:
        """Return ``'triton'``."""
        return "triton"

    @property
    def generated_source(self) -> str:
        """Return the emitted Triton kernel Python source code."""
        return self._generated_source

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

    def _body_ptrs(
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
        int,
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
                self._dummy_f32,
                self._dummy_f32,
                self._dummy_f32,
                self._dummy_f32,
                int(b.xpos_view.shape[1]),
            )
        read_plan = b.env.scene.read_plan
        assert read_plan is not None
        robot = b.env.scene["robot"]
        view = read_plan.body_tensor_view(robot, ir.sim_state.tracked_body_names)
        assert view.pos_w is not None and view.quat_w is not None
        lin = view.lin_vel_w if view.lin_vel_w is not None else self._dummy_f32
        ang = view.ang_vel_w if view.ang_vel_w is not None else self._dummy_f32
        return (
            self._dummy_f32,
            self._dummy_f32,
            self._dummy_f32,
            self._dummy_f32,
            self._dummy_i64,
            self._dummy_i64,
            view.pos_w.contiguous(),
            view.quat_w.contiguous(),
            lin.contiguous(),
            ang.contiguous(),
            1,
        )

    def run_pre_step_action(self, buffers: RolloutTensorBuffers) -> None:
        """Launch single-kernel Triton action processor (or fallback if unsupported)."""
        if self._mod is None or not hasattr(self._mod, "action_process_kernel"):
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
        jdb = b.motion_cmd.joint_default_bias if b.motion_cmd is not None else self._dummy_f32
        prev_raw = getattr(term, "_previous_raw_actions", self._dummy_f32)
        assert b.encoder_bias is not None
        self._mod.action_process_kernel[(ir.num_envs,)](
            buffers.action,
            am._prev_prev_action,
            am._prev_action,
            am._action,
            term._raw_actions,
            prev_raw,
            term._processed_actions,
            offset_1d,
            b.encoder_bias,
            jdb,
            env._control,
            buffers.finite_ok.view(torch.uint8),
            N=ir.num_envs,
            D=ir.total_action_dim,
            BLOCK_D=_next_pow2(ir.total_action_dim),
            num_warps=1,
        )

    def run_post_step_term_rew(self, buffers: RolloutTensorBuffers) -> None:
        """Launch single-kernel Triton termination + reward megakernel."""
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
        (
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            nb_all,
        ) = self._body_ptrs()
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
            self._dummy_f32,
        )
        nb_trk = max(1, len(ir.sim_state.tracked_body_names))
        block_e = 32
        grid = ((ir.num_envs + block_e - 1) // block_e,)
        assert (
            b.default_joint_pos is not None
            and b.soft_joint_limits is not None
            and b.reward_weights_tensor is not None
        )
        if ir.has_dynamic_reward_weights and hasattr(
            env.reward_manager, "refresh_weight_tensor_from_cfg"
        ):
            env.reward_manager.refresh_weight_tensor_from_cfg()
        step_rew_t = env.reward_manager._step_reward if ir.rewards else self._dummy_f32
        num_rew_terms = max(1, len(ir.rewards))
        self._mod.post_step_term_rew_kernel[grid](
            qpos,
            qvel,
            int(qpos.stride(0)),
            int(qvel.stride(0)),
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            sensors,
            int(sensors.stride(0)),
            env.episode_length_buf,
            env._state.info["steps"],
            buffers.terminated.view(torch.uint8),
            buffers.truncated.view(torch.uint8),
            buffers.done.view(torch.uint8),
            buffers.reward,
            step_rew_t,
            buffers.finite_ok.view(torch.uint8),
            env.action_manager._action,
            env.action_manager._prev_action,
            env.action_manager._prev_prev_action,
            b.default_joint_pos[0].contiguous(),
            b.soft_joint_limits.contiguous(),
            b.reward_weights_tensor,
            pose_w,
            mc._body_pos_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_quat_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_ang_vel_w if mc is not None else self._dummy_f32,
            mc.body_pos_relative_w if mc is not None else self._dummy_f32,
            mc.body_quat_relative_w if mc is not None else self._dummy_f32,
            mc._motion_data.joint_pos if mc is not None else self._dummy_f32,
            mc._motion_data.joint_vel if mc is not None else self._dummy_f32,
            mc.time_steps if mc is not None else self._dummy_i32,
            mc.current_clip_end_frames if mc is not None else self._dummy_i32,
            mc._robot_body_pos_w if mc is not None else self._dummy_f32,
            mc._robot_body_quat_w if mc is not None else self._dummy_f32,
            mc._robot_body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._robot_body_ang_vel_w if mc is not None else self._dummy_f32,
            vc.command if vc is not None else self._dummy_f32,
            gc.phase if gc is not None else self._dummy_f32,
            N=ir.num_envs,
            NB_ALL=nb_all,
            NB_TRK=nb_trk,
            NJ=ir.sim_state.num_joints,
            ACT_DIM=ir.total_action_dim,
            NUM_REW_TERMS=num_rew_terms,
            BLOCK_E=block_e,
            num_warps=2,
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
        """Launch single-kernel Triton command advance + relative transform + obs writer."""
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
        nb_trk = max(1, len(ir.sim_state.tracked_body_names))
        block_e = 32
        grid = ((ir.num_envs + block_e - 1) // block_e,)
        assert (
            b.default_joint_pos is not None
            and b.default_joint_vel is not None
            and b.encoder_bias is not None
            and b.env_origins is not None
            and b.prng_step_counter is not None
        )
        self._mod.post_step_cmd_obs_kernel[grid](
            qpos,
            qvel,
            int(qpos.stride(0)),
            int(qvel.stride(0)),
            sensors,
            int(sensors.stride(0)),
            buffers.done.view(torch.uint8),
            env.action_manager._action,
            b.default_joint_pos[0].contiguous(),
            b.default_joint_vel[0].contiguous(),
            b.encoder_bias,
            mc.joint_default_bias if mc is not None else self._dummy_f32,
            b.env_origins,
            b.prng_step_counter,
            buffers.next_obs_actor,
            buffers.next_obs_critic,
            buffers.obs_actor,
            buffers.obs_critic,
            buffers.finite_ok.view(torch.uint8),
            mc._motion_features if mc is not None else self._dummy_f32,
            int(mc._motion_features.stride(0)) if mc is not None else 1,
            mc.tensor_sampler._frame_clip_ends if mc is not None else self._dummy_i32,
            mc.time_steps if mc is not None else self._dummy_i32,
            mc.current_clip_end_frames if mc is not None else self._dummy_i32,
            mc._motion_data.joint_pos if mc is not None else self._dummy_f32,
            mc._motion_data.joint_vel if mc is not None else self._dummy_f32,
            mc._motion_data.body_pos_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_quat_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_ang_vel_w if mc is not None else self._dummy_f32,
            mc._body_pos_w if mc is not None else self._dummy_f32,
            mc._command if mc is not None else self._dummy_f32,
            mc._robot_body_pos_w if mc is not None else self._dummy_f32,
            mc._robot_body_quat_w if mc is not None else self._dummy_f32,
            mc.body_pos_relative_w if mc is not None else self._dummy_f32,
            mc.body_quat_relative_w if mc is not None else self._dummy_f32,
            mc.motion_anchor_pos_b if mc is not None else self._dummy_f32,
            mc.motion_anchor_ori_b if mc is not None else self._dummy_f32,
            mc.robot_body_pos_b if mc is not None else self._dummy_f32,
            mc.robot_body_ori_b if mc is not None else self._dummy_f32,
            vc.command if vc is not None else self._dummy_f32,
            gc.phase if gc is not None else self._dummy_f32,
            N=ir.num_envs,
            NB_TRK=nb_trk,
            NJ=ir.sim_state.num_joints,
            ACT_DIM=ir.total_action_dim,
            ACTOR_DIM=ir.actor_obs_dim,
            CRITIC_DIM=ir.critic_obs_dim,
            BLOCK_E=block_e,
            num_warps=2,
        )
        b.prng_step_counter.add_(1)

    def run_masked_reset_prep(
        self,
        buffers: RolloutTensorBuffers,
        reset_mask: torch.Tensor,
        *,
        frames: torch.Tensor | None = None,
    ) -> bool:
        """Launch early-exit Triton masked MotionCommand reset-prep kernel."""
        del buffers
        mc = self._bindings.motion_cmd
        if (
            self._mod is None
            or not hasattr(self._mod, "masked_reset_prep_kernel")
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
        nb_trk = max(1, len(ir.sim_state.tracked_body_names))
        self._mod.masked_reset_prep_kernel[(ir.num_envs,)](
            reset_mask.view(torch.uint8),
            frames,
            mc._motion_features,
            int(mc._motion_features.stride(0)),
            b.env_origins,
            b.soft_joint_limits.contiguous(),
            b.prng_step_counter,
            mc._reset_joint_values_scratch,
            mc._reset_packet_velocity,
            mc._reset_root_state_scratch,
            mc._motion_data.joint_pos,
            mc._motion_data.joint_vel,
            mc._motion_data.body_pos_w,
            mc._motion_data.body_quat_w,
            mc._motion_data.body_lin_vel_w,
            mc._motion_data.body_ang_vel_w,
            mc._body_pos_w,
            mc._command,
            mc.joint_default_bias,
            N=ir.num_envs,
            NB_TRK=nb_trk,
            NJ=ir.sim_state.num_joints,
            num_warps=1,
        )
        return True

    def run_post_reset_refresh(
        self, buffers: RolloutTensorBuffers, reset_mask: torch.Tensor
    ) -> None:
        """Launch early-exit Triton masked post-reset obs refresh (~95.5% skip!)."""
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
        (
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            nb_all,
        ) = self._body_ptrs()
        sensors = self._pack_sensors()
        mc = b.motion_cmd
        vc = b.velocity_cmd
        gc = b.gait_context
        nb_trk = max(1, len(ir.sim_state.tracked_body_names))
        assert (
            b.default_joint_pos is not None
            and b.default_joint_vel is not None
            and b.encoder_bias is not None
            and b.prng_step_counter is not None
        )
        self._mod.masked_post_reset_obs_kernel[(ir.num_envs,)](
            reset_mask.view(torch.uint8),
            qpos,
            qvel,
            int(qpos.stride(0)),
            int(qvel.stride(0)),
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            sensors,
            int(sensors.stride(0)),
            env.action_manager._action,
            b.default_joint_pos[0].contiguous(),
            b.default_joint_vel[0].contiguous(),
            b.encoder_bias,
            mc.joint_default_bias if mc is not None else self._dummy_f32,
            b.prng_step_counter,
            buffers.obs_actor,
            buffers.obs_critic,
            buffers.finite_ok.view(torch.uint8),
            mc._motion_data.body_pos_w if mc is not None else self._dummy_f32,
            mc._body_pos_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_quat_w if mc is not None else self._dummy_f32,
            mc._command if mc is not None else self._dummy_f32,
            mc._robot_body_pos_w if mc is not None else self._dummy_f32,
            mc._robot_body_quat_w if mc is not None else self._dummy_f32,
            mc._robot_body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._robot_body_ang_vel_w if mc is not None else self._dummy_f32,
            mc.body_pos_relative_w if mc is not None else self._dummy_f32,
            mc.body_quat_relative_w if mc is not None else self._dummy_f32,
            mc.motion_anchor_pos_b if mc is not None else self._dummy_f32,
            mc.motion_anchor_ori_b if mc is not None else self._dummy_f32,
            mc.robot_body_pos_b if mc is not None else self._dummy_f32,
            mc.robot_body_ori_b if mc is not None else self._dummy_f32,
            vc.command if vc is not None else self._dummy_f32,
            gc.phase if gc is not None else self._dummy_f32,
            N=ir.num_envs,
            NB_ALL=nb_all,
            NB_TRK=nb_trk,
            NJ=ir.sim_state.num_joints,
            ACT_DIM=ir.total_action_dim,
            ACTOR_DIM=ir.actor_obs_dim,
            CRITIC_DIM=ir.critic_obs_dim,
            num_warps=1,
        )


__all__ = ["TritonStageBackend"]
