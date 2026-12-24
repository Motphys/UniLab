"""Route A — Whole-Stage TorchInductor backend (``torch.compile(fullgraph=True)``).

Builds pure-Torch stage functions directly from ``TaskIR`` (using
``unilab.utils.math`` for rotation primitives — ADR-0022 — and stateless
counter-based PRNG from ``unilab.compiler.rng``), compiles each pure stage
with ``torch.compile(fullgraph=True, mode="default")``, and interleaves any
``OpaqueFallbackNode``s cleanly. Works on both CUDA (``mjwarp``/``mtxwarp``)
and CPU/CUDA (``mujoco``/``motrix``).
"""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Any, Callable, cast

import torch

from unilab.base.reset_selection import ResetSelection
from unilab.compiler.config import CompileCfg
from unilab.compiler.ir import CounterRngSpec, ObsGroupIR, ObsTermIR, TaskIR
from unilab.compiler.rng import (
    POST_RESET_PRNG_DOMAIN_TAG,
    counter_normal_torch,
    counter_uniform_torch,
)
from unilab.compiler.tracer import CompiledBindings
from unilab.managers._noise.noise_cfg import NoiseCfg, NoiseModelCfg
from unilab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_euler_xyz,
    quat_mul,
    quat_to_rot6,
    yaw_from_quat,
    yaw_to_quat,
)

if TYPE_CHECKING:
    from unilab.base.contracts.rollout import RolloutTensorBuffers

logger = logging.getLogger(__name__)


def _root_quat_w(bindings: CompiledBindings, ir: TaskIR) -> torch.Tensor:
    """Return root body world quaternion ``(N, 4)`` wxyz from active state views."""
    if (
        ir.sim_state.use_direct_kinematics
        and bindings.xquat_view is not None
        and ir.sim_state.tracked_body_ids
    ):
        return bindings.xquat_view[:, ir.sim_state.tracked_body_ids[0], :]
    read_plan = bindings.env.scene.read_plan
    assert read_plan is not None
    robot = bindings.env.scene["robot"]
    root_name = robot.root_body_name
    assert isinstance(root_name, str) and root_name
    quat_w = read_plan.body_tensor_view(robot, (root_name,)).quat_w
    assert quat_w is not None
    return quat_w[:, 0, :]


def refresh_velocity_command_frame(vc: Any, bindings: CompiledBindings, ir: TaskIR) -> None:
    """Apply heading control, world-to-body rotation, and standing zeroing in place."""
    tensor = vc._tensor_command
    if tensor is None:
        return
    cfg = vc.cfg
    needs_heading = bool(cfg.heading_command) or float(cfg.rel_world_envs) > 0.0
    heading: torch.Tensor | None = None
    if needs_heading:
        quat = _root_quat_w(bindings, ir)
        heading = yaw_from_quat(quat).to(dtype=torch.float32)

    if cfg.heading_command:
        assert heading is not None
        heading_error = (
            torch.remainder(vc._heading_target - heading + math.pi, 2.0 * math.pi) - math.pi
        )
        controlled_yaw = torch.clamp(
            cfg.heading_control_stiffness * heading_error,
            min=cfg.ranges.ang_vel_z[0],
            max=cfg.ranges.ang_vel_z[1],
        )
        tensor[:, 2] = torch.where(vc._is_heading_env, controlled_yaw, tensor[:, 2])

    if float(cfg.rel_world_envs) > 0.0:
        assert heading is not None
        cos_h = torch.cos(heading)
        sin_h = torch.sin(heading)
        vx_w = vc._world_command[:, 0]
        vy_w = vc._world_command[:, 1]
        vx_b = cos_h * vx_w + sin_h * vy_w
        vy_b = -sin_h * vx_w + cos_h * vy_w
        tensor[:, 0] = torch.where(vc._is_world_env, vx_b, tensor[:, 0])
        tensor[:, 1] = torch.where(vc._is_world_env, vy_b, tensor[:, 1])

    if float(cfg.rel_standing_envs) > 0.0:
        standing = vc._is_standing_env[:, None]
        zeros = torch.zeros_like(tensor)
        torch.where(standing, zeros, tensor, out=tensor)
        torch.where(standing, zeros, vc._world_command, out=vc._world_command)


def advance_velocity_command(vc: Any, bindings: CompiledBindings, ir: TaskIR) -> None:
    """Fixed-shape, CUDA-graph-capturable ``UniformVelocityCommand`` step update.

    Handles timer countdown, masked resampling when ``time_left <= 0``, heading
    yaw control, world-frame velocity transformation, and standing zeroing
    without any host synchronization.
    """
    env = bindings.env
    vc.time_left.sub_(env.step_dt)
    expired = vc.time_left <= 0.0
    lo, hi = vc.cfg.resampling_time_range
    sampled_t = env.rng.uniform(lo, hi, (env.num_envs,), dtype=torch.float32)
    vc.time_left.copy_(torch.where(expired, sampled_t, vc.time_left))
    vc._resample_command(expired)
    refresh_velocity_command_frame(vc, bindings, ir)


def _slice_or_gather(
    src: torch.Tensor, start: int | None, width: int, index: torch.Tensor
) -> torch.Tensor:
    if start is not None:
        return src[:, start : start + width]
    return src.index_select(1, index)


def _direct_body_kinematics(
    xpos: torch.Tensor,
    xquat: torch.Tensor,
    cvel: torch.Tensor,
    subtree_com: torch.Tensor,
    body_ids: torch.Tensor,
    body_root_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive world-frame body pose and origin velocity from native MJWarp views."""
    pos_w = xpos.index_select(1, body_ids)
    quat_w = xquat.index_select(1, body_ids)
    body_cvel = cvel.index_select(1, body_ids)
    ang_vel_w = body_cvel[..., :3]
    root_com = subtree_com.index_select(1, body_root_ids)
    offset = pos_w - root_com
    # v_origin = cvel_lin - (p_origin - subtree_com[root]) x omega
    lin_vel_w = body_cvel[..., 3:6] - torch.cross(offset, ang_vel_w, dim=-1)
    return pos_w, quat_w, lin_vel_w, ang_vel_w


def _quat_error_sq(ref: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    rel = quat_mul(quat_conjugate(ref), act)
    xyz = torch.linalg.vector_norm(rel[..., 1:4], dim=-1)
    angle = 2.0 * torch.atan2(xyz, rel[..., 0].abs().clamp(max=1.0))
    return angle.square()


def _cubic_bezier_foot_targets(
    phase: torch.Tensor, swing_height: float
) -> tuple[torch.Tensor, torch.Tensor]:
    phi = torch.remainder(phase + math.pi, 2.0 * math.pi) - math.pi
    x = (phi + math.pi) / (2.0 * math.pi)
    stance_t = (2.0 * x).clamp(max=1.0)
    swing_t = (2.0 * x - 1.0).clamp(min=0.0)
    bezier = torch.where(
        x <= 0.5,
        stance_t * stance_t * stance_t + 3.0 * stance_t * stance_t * (1.0 - stance_t),
        1.0 - (swing_t * swing_t * swing_t + 3.0 * swing_t * swing_t * (1.0 - swing_t)),
    )
    targets = swing_height * bezier
    return targets[:, 0], targets[:, 1]


def _apply_obs_pipeline_torch(
    raw: torch.Tensor,
    term: ObsTermIR,
    *,
    seed: int | torch.Tensor,
    step_counter: torch.Tensor,
    num_envs: int,
    scale_tensor: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    val = raw
    noise: CounterRngSpec = term.noise
    if noise.dist == "uniform":
        draw = counter_uniform_torch(
            seed,
            step_counter,
            num_envs,
            term.width,
            noise.channel_offset,
            noise.param0,
            noise.param1,
            device=device,
        )
        if noise.operation == "add":
            val = val + draw
        elif noise.operation == "scale":
            val = val * draw
        else:
            val = draw
    elif noise.dist == "gaussian":
        draw = counter_normal_torch(
            seed,
            step_counter,
            num_envs,
            term.width,
            noise.channel_offset,
            noise.param0,
            noise.param1,
            device=device,
        )
        if noise.operation == "add":
            val = val + draw
        elif noise.operation == "scale":
            val = val * draw
        else:
            val = draw
    if term.clip is not None:
        val = val.clamp(min=term.clip[0], max=term.clip[1])
    if term.scale_scalar is not None:
        val = val * term.scale_scalar
    elif scale_tensor is not None:
        val = val * scale_tensor
    return val


class InductorStageBackend:
    """Route A compiled MDP backend using ``torch.compile(fullgraph=True)``."""

    def __init__(
        self,
        ir: TaskIR,
        bindings: CompiledBindings,
        cfg: CompileCfg,
    ) -> None:
        """Build and compile whole-stage Torch functions from ``TaskIR``."""
        self._ir = ir
        self._bindings = bindings
        self._cfg = cfg
        self._seed = int(
            cfg.rng_seed
            if cfg.rng_seed is not None
            else (getattr(bindings.env.cfg, "seed", None) or 0)
        )
        self._seed_tensor = torch.tensor(
            self._seed & 0x7FFFFFFF, dtype=torch.int32, device=bindings.device
        )
        cache_dir = cfg.resolved_cache_dir() / "inductor"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_dir))

        self._reward_subset_tensors: dict[str, torch.Tensor] = {}
        for r in ir.rewards:
            if r.body_subset:
                self._reward_subset_tensors[f"b:{r.name}"] = torch.tensor(
                    r.body_subset, dtype=torch.int64, device=bindings.device
                )
            if r.joint_subset is not None:
                self._reward_subset_tensors[f"j:{r.name}"] = torch.tensor(
                    r.joint_subset, dtype=torch.int64, device=bindings.device
                )
        self._term_subset_tensors: dict[str, torch.Tensor] = {}
        for t in ir.terminations:
            if t.body_subset:
                self._term_subset_tensors[t.name] = torch.tensor(
                    t.body_subset, dtype=torch.int64, device=bindings.device
                )

        self._compiled_action = self._compile_fn(self._action_stage_impl)
        self._compiled_term_rew = self._compile_fn(self._term_rew_stage_impl)
        self._compiled_cmd_obs = self._compile_fn(self._cmd_obs_stage_impl)
        self._compiled_post_reset = self._compile_fn(self._post_reset_stage_impl)
        self._compiled_reset_prep = (
            self._compile_fn(self._motion_reset_prep_impl) if ir.motion_ref is not None else None
        )

    @property
    def backend_name(self) -> str:
        """Return ``'inductor'``."""
        return "inductor"

    def _compile_fn(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        if not hasattr(torch, "compile"):
            logger.warning(
                "InductorStageBackend: torch.compile unavailable for %s; falling back to eager Torch",
                fn.__name__,
            )
            return fn
        try:
            return cast(Callable[..., Any], torch.compile(fn, fullgraph=True, mode="default"))
        except Exception as exc:
            logger.warning(
                "InductorStageBackend: torch.compile failed for %s (%s); falling back to eager Torch",
                fn.__name__,
                exc,
            )
            return fn

    def _collect_sensors(self) -> tuple[torch.Tensor, ...]:
        ir = self._ir
        if not ir.sim_state.sensor_names:
            return ()
        read_plan = self._bindings.env.scene.read_plan
        assert read_plan is not None
        robot = self._bindings.env.scene["robot"]
        sviews = read_plan.sensor_tensor_views(robot, ir.sim_state.sensor_names).values
        return tuple(sviews[name] for name in ir.sim_state.sensor_names)

    def _collect_body_state(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ir = self._ir
        b = self._bindings
        if ir.sim_state.use_direct_kinematics:
            assert (
                b.xpos_view is not None
                and b.xquat_view is not None
                and b.tracked_body_ids_tensor is not None
            )
            if ir.sim_state.direct_kinematics_has_direct_vel:
                assert b.lin_vel_w_view is not None and b.ang_vel_w_view is not None
                bids = b.tracked_body_ids_tensor
                return (
                    b.xpos_view.index_select(1, bids),
                    b.xquat_view.index_select(1, bids),
                    b.lin_vel_w_view.index_select(1, bids),
                    b.ang_vel_w_view.index_select(1, bids),
                )
            assert (
                b.cvel_view is not None
                and b.subtree_com_view is not None
                and b.tracked_body_root_ids_tensor is not None
            )
            return _direct_body_kinematics(
                b.xpos_view,
                b.xquat_view,
                b.cvel_view,
                b.subtree_com_view,
                b.tracked_body_ids_tensor,
                b.tracked_body_root_ids_tensor,
            )
        read_plan = b.env.scene.read_plan
        assert read_plan is not None
        robot = b.env.scene["robot"]
        view = read_plan.body_tensor_view(robot, ir.sim_state.tracked_body_names)
        assert view.pos_w is not None and view.quat_w is not None
        lin = view.lin_vel_w if view.lin_vel_w is not None else torch.zeros_like(view.pos_w)
        ang = view.ang_vel_w if view.ang_vel_w is not None else torch.zeros_like(view.pos_w)
        return view.pos_w, view.quat_w, lin, ang

    # ------------------------------------------------------------------
    # Stage 0: PRE_STEP_ACTION
    # ------------------------------------------------------------------

    def _action_stage_impl(
        self,
        action: torch.Tensor,
        prev_prev_action: torch.Tensor,
        prev_action: torch.Tensor,
        cur_action: torch.Tensor,
        control: torch.Tensor,
        encoder_bias: torch.Tensor,
        finite_ok: torch.Tensor,
        term_raws: tuple[torch.Tensor, ...],
        term_prev_raws: tuple[torch.Tensor | None, ...],
        term_procs: tuple[torch.Tensor, ...],
        term_offsets: tuple[torch.Tensor, ...],
        term_scales: tuple[torch.Tensor | None, ...],
        term_clips: tuple[torch.Tensor | None, ...],
        term_targets: tuple[torch.Tensor, ...],
        joint_default_bias: torch.Tensor | None,
    ) -> None:
        ok = torch.isfinite(action).all()
        prev_prev_action.copy_(prev_action)
        prev_action.copy_(cur_action)
        cur_action.copy_(action)
        for idx, act_ir in enumerate(self._ir.actions):
            if act_ir.kind == "opaque":
                continue
            sl = action[:, act_ir.action_offset : act_ir.action_offset + act_ir.action_dim]
            raw = term_raws[idx]
            prev_raw = term_prev_raws[idx]
            proc = term_procs[idx]
            if prev_raw is not None:
                prev_raw.copy_(raw)
            raw.copy_(sl)
            src = prev_raw if (act_ir.simulate_action_latency and prev_raw is not None) else raw
            scale_t = term_scales[idx]
            scaled = src * act_ir.scale_scalar if scale_t is None else src * scale_t
            out = scaled + term_offsets[idx]
            clip_t = term_clips[idx]
            if clip_t is not None:
                out = out.clamp(min=clip_t[..., 0], max=clip_t[..., 1])
            proc.copy_(out)
            if act_ir.full_width_natural:
                eb = encoder_bias
            else:
                eb = encoder_bias.index_select(1, term_targets[idx])
            if act_ir.has_joint_default_bias and joint_default_bias is not None:
                db = (
                    joint_default_bias
                    if act_ir.full_width_natural
                    else joint_default_bias.index_select(1, term_targets[idx])
                )
                target = out + (db - eb)
            else:
                target = out - eb
            if act_ir.full_width_natural:
                control.copy_(target)
            else:
                control[:, term_targets[idx]] = target
        ok = ok & torch.isfinite(control).all()
        finite_ok[0] = finite_ok[0] & ok

    def run_pre_step_action(self, buffers: RolloutTensorBuffers) -> None:
        """Run compiled Stage 0 action processing + any opaque action fallback."""
        env = self._bindings.env
        am = env.action_manager
        b = self._bindings
        term_raws: list[torch.Tensor] = []
        term_prev_raws: list[torch.Tensor | None] = []
        term_procs: list[torch.Tensor] = []
        term_offsets: list[torch.Tensor] = []
        term_scales: list[torch.Tensor | None] = []
        term_clips: list[torch.Tensor | None] = []
        term_targets: list[torch.Tensor] = []
        has_opaque = False
        for act_ir in self._ir.actions:
            if act_ir.kind == "opaque":
                has_opaque = True
                empty = torch.empty(0, device=b.device)
                term_raws.append(empty)
                term_prev_raws.append(None)
                term_procs.append(empty)
                term_offsets.append(empty)
                term_scales.append(None)
                term_clips.append(None)
                term_targets.append(empty)
                continue
            term: Any = am.get_term(act_ir.name)
            term_raws.append(term._raw_actions)
            term_prev_raws.append(getattr(term, "_previous_raw_actions", None))
            term_procs.append(term._processed_actions)
            term_offsets.append(b.action_offset_tensors[act_ir.name])
            term_scales.append(b.action_scale_tensors[act_ir.name])
            term_clips.append(b.action_clip_tensors[act_ir.name])
            term_targets.append(b.action_target_indices[act_ir.name])
        jdb = b.motion_cmd.joint_default_bias if b.motion_cmd is not None else None
        assert b.encoder_bias is not None
        self._compiled_action(
            buffers.action,
            am._prev_prev_action,
            am._prev_action,
            am._action,
            env._control,
            b.encoder_bias,
            buffers.finite_ok,
            tuple(term_raws),
            tuple(term_prev_raws),
            tuple(term_procs),
            tuple(term_offsets),
            tuple(term_scales),
            tuple(term_clips),
            tuple(term_targets),
            jdb,
        )
        if has_opaque:
            idx = 0
            for act_ir in self._ir.actions:
                if act_ir.kind == "opaque":
                    opaque_term: Any = am.get_term(act_ir.name)
                    opaque_term.process_actions(buffers.action[:, idx : idx + act_ir.action_dim])
                    opaque_term.apply_actions()
                idx += act_ir.action_dim

    # ------------------------------------------------------------------
    # Stage 1a: POST_STEP_TERM_REW
    # ------------------------------------------------------------------

    def _term_rew_stage_impl(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        body_pos_w: torch.Tensor,
        body_quat_w: torch.Tensor,
        body_lin_vel_w: torch.Tensor,
        body_ang_vel_w: torch.Tensor,
        sensors: tuple[torch.Tensor, ...],
        episode_length_buf: torch.Tensor,
        steps_buf: torch.Tensor,
        terminated_out: torch.Tensor,
        truncated_out: torch.Tensor,
        done_out: torch.Tensor,
        reward_out: torch.Tensor,
        step_reward_out: torch.Tensor,
        finite_ok: torch.Tensor,
        cur_action: torch.Tensor,
        prev_action: torch.Tensor,
        prev_prev_action: torch.Tensor,
        default_joint_pos: torch.Tensor,
        soft_joint_limits: torch.Tensor,
        reward_weights: torch.Tensor,
        # Optional motion carriers
        m_body_pos_w: torch.Tensor | None,
        m_body_quat_w: torch.Tensor | None,
        m_body_lin_vel_w: torch.Tensor | None,
        m_body_ang_vel_w: torch.Tensor | None,
        m_body_pos_rel_w: torch.Tensor | None,
        m_body_quat_rel_w: torch.Tensor | None,
        m_joint_pos: torch.Tensor | None,
        m_joint_vel: torch.Tensor | None,
        m_time_steps: torch.Tensor | None,
        m_clip_ends: torch.Tensor | None,
        m_robot_body_pos: torch.Tensor | None,
        m_robot_body_quat: torch.Tensor | None,
        m_robot_body_lin: torch.Tensor | None,
        m_robot_body_ang: torch.Tensor | None,
        # Optional velocity / gait carriers
        vel_command: torch.Tensor | None,
        gait_phase: torch.Tensor | None,
        aux_tensors: tuple[torch.Tensor, ...],
    ) -> None:
        ir = self._ir
        b = self._bindings
        joint_pos = _slice_or_gather(
            qpos, ir.sim_state.qpos_start, ir.sim_state.num_joints, b.qpos_index_tensor
        )
        joint_vel = _slice_or_gather(
            qvel, ir.sim_state.qvel_start, ir.sim_state.num_joints, b.qvel_index_tensor
        )

        # Advance episode counters
        steps_buf.add_(1)
        episode_length_buf.copy_(steps_buf)

        # Refresh motion robot body cache in-place
        if m_robot_body_pos is not None:
            m_robot_body_pos.copy_(body_pos_w)
            assert (
                m_robot_body_quat is not None
                and m_robot_body_lin is not None
                and m_robot_body_ang is not None
            )
            m_robot_body_quat.copy_(body_quat_w)
            m_robot_body_lin.copy_(body_lin_vel_w)
            m_robot_body_ang.copy_(body_ang_vel_w)

        # Advance gait phase once before feet_phase reward & observations
        if gait_phase is not None and ir.gait_phase is not None:
            gait_phase.add_(ir.gait_phase.delta).remainder_(2.0 * math.pi)

        # --- Terminations ---
        terminated = torch.zeros_like(terminated_out)
        truncated = torch.zeros_like(truncated_out)
        anchor_idx = ir.motion_ref.anchor_body_idx if ir.motion_ref is not None else 0

        for t in ir.terminations:
            if t.kind == "opaque":
                continue
            if t.kind == "time_out":
                val = episode_length_buf >= ir.max_episode_length
            elif t.kind == "motion_clip_end":
                assert m_time_steps is not None and m_clip_ends is not None
                val = m_time_steps >= m_clip_ends
            elif t.kind == "bad_anchor_pos_z":
                assert m_body_pos_w is not None
                val = (m_body_pos_w[:, anchor_idx, 2] - body_pos_w[:, anchor_idx, 2]).abs() > float(
                    t.params["threshold"]
                )
            elif t.kind == "bad_anchor_ori":
                assert m_body_quat_w is not None
                mq = m_body_quat_w[:, anchor_idx]
                rq = body_quat_w[:, anchor_idx]
                mz = 2.0 * (mq[:, 1] * mq[:, 1] + mq[:, 2] * mq[:, 2]) - 1.0
                rz = 2.0 * (rq[:, 1] * rq[:, 1] + rq[:, 2] * rq[:, 2]) - 1.0
                val = (mz - rz).abs() > float(t.params["threshold"])
            elif t.kind == "bad_motion_body_pos_z":
                assert m_body_pos_rel_w is not None
                sub = self._term_subset_tensors[t.name]
                err = (
                    m_body_pos_rel_w.index_select(1, sub)[..., 2]
                    - body_pos_w.index_select(1, sub)[..., 2]
                ).abs()
                val = (err > float(t.params["threshold"])).any(dim=-1)
            elif t.kind == "g1_tilt_exceeded":
                upv = sensors[t.sensor_index]
                z = upv[:, 2].clamp(min=-1.0, max=1.0)
                val = torch.acos(z) > float(t.params["max_tilt_rad"])
            elif t.kind == "g1_base_height_below_min":
                val = body_pos_w[:, 0, 2] < float(t.params["minimum_height"])
            else:
                continue
            if t.is_timeout:
                truncated = truncated | val
            else:
                terminated = terminated | val

        if ir.is_finite_horizon:
            terminated = terminated | truncated
            truncated = torch.zeros_like(truncated)
        terminated_out.copy_(terminated)
        truncated_out.copy_(truncated)
        torch.logical_or(terminated_out, truncated_out, out=done_out)

        # --- Rewards (register-accumulated, 0-weight already pruned by DCE!) ---
        scale = ir.step_dt if ir.scale_rewards_by_dt else 1.0
        rew_sum = torch.zeros_like(reward_out)
        aux_idx = 0
        for r in ir.active_rewards():
            if r.kind == "opaque":
                continue
            raw_w = reward_weights[r.term_index] if ir.has_dynamic_reward_weights else r.weight
            w = raw_w * scale
            if r.kind == "motion_global_anchor_pos_exp":
                assert m_body_pos_w is not None
                inv_s2 = 1.0 / (float(r.params["std"]) ** 2)
                diff = m_body_pos_w[:, anchor_idx] - body_pos_w[:, anchor_idx]
                val = torch.exp(-(diff * diff).sum(dim=-1) * inv_s2)
            elif r.kind == "motion_global_anchor_ori_exp":
                assert m_body_quat_w is not None
                inv_s2 = 1.0 / (float(r.params["std"]) ** 2)
                err = _quat_error_sq(m_body_quat_w[:, anchor_idx], body_quat_w[:, anchor_idx])
                val = torch.exp(-err * inv_s2)
            elif r.kind == "motion_rel_body_pos_exp":
                assert m_body_pos_rel_w is not None
                sub = self._reward_subset_tensors.get(f"b:{r.name}")
                ref = (
                    m_body_pos_rel_w
                    if sub is None or len(r.body_subset) == m_body_pos_rel_w.shape[1]
                    else m_body_pos_rel_w.index_select(1, sub)
                )
                act = (
                    body_pos_w
                    if sub is None or len(r.body_subset) == body_pos_w.shape[1]
                    else body_pos_w.index_select(1, sub)
                )
                diff = ref - act
                err = (diff * diff).sum(dim=-1).sum(dim=-1)
                inv = 1.0 / (ref.shape[1] * float(r.params["std"]) ** 2)
                val = torch.exp(-err * inv)
            elif r.kind == "motion_rel_body_ori_exp":
                assert m_body_quat_rel_w is not None
                sub = self._reward_subset_tensors.get(f"b:{r.name}")
                ref = (
                    m_body_quat_rel_w
                    if sub is None or len(r.body_subset) == m_body_quat_rel_w.shape[1]
                    else m_body_quat_rel_w.index_select(1, sub)
                )
                act = (
                    body_quat_w
                    if sub is None or len(r.body_subset) == body_quat_w.shape[1]
                    else body_quat_w.index_select(1, sub)
                )
                err = _quat_error_sq(ref, act).sum(dim=-1)
                inv = 1.0 / (ref.shape[1] * float(r.params["std"]) ** 2)
                val = torch.exp(-err * inv)
            elif r.kind == "motion_global_body_lin_vel_exp":
                assert m_body_lin_vel_w is not None
                sub = self._reward_subset_tensors.get(f"b:{r.name}")
                ref = (
                    m_body_lin_vel_w
                    if sub is None or len(r.body_subset) == m_body_lin_vel_w.shape[1]
                    else m_body_lin_vel_w.index_select(1, sub)
                )
                act = (
                    body_lin_vel_w
                    if sub is None or len(r.body_subset) == body_lin_vel_w.shape[1]
                    else body_lin_vel_w.index_select(1, sub)
                )
                diff = ref - act
                err = (diff * diff).sum(dim=-1).sum(dim=-1)
                inv = 1.0 / (ref.shape[1] * float(r.params["std"]) ** 2)
                val = torch.exp(-err * inv)
            elif r.kind == "motion_global_body_ang_vel_exp":
                assert m_body_ang_vel_w is not None
                sub = self._reward_subset_tensors.get(f"b:{r.name}")
                ref = (
                    m_body_ang_vel_w
                    if sub is None or len(r.body_subset) == m_body_ang_vel_w.shape[1]
                    else m_body_ang_vel_w.index_select(1, sub)
                )
                act = (
                    body_ang_vel_w
                    if sub is None or len(r.body_subset) == body_ang_vel_w.shape[1]
                    else body_ang_vel_w.index_select(1, sub)
                )
                diff = ref - act
                err = (diff * diff).sum(dim=-1).sum(dim=-1)
                inv = 1.0 / (ref.shape[1] * float(r.params["std"]) ** 2)
                val = torch.exp(-err * inv)
            elif r.kind == "motion_joint_pos_exp":
                assert m_joint_pos is not None
                err = (m_joint_pos - joint_pos).square().mean(dim=-1)
                val = torch.exp(-err / (float(r.params["std"]) ** 2))
            elif r.kind == "motion_joint_vel_exp":
                assert m_joint_vel is not None
                err = (m_joint_vel - joint_vel).square().mean(dim=-1)
                val = torch.exp(-err / (float(r.params["std"]) ** 2))
            elif r.kind == "action_rate_l2":
                delta = cur_action - prev_action
                val = (delta * delta).sum(dim=-1)
            elif r.kind == "action_acc_l2":
                acc = cur_action - 2.0 * prev_action + prev_prev_action
                val = (acc * acc).sum(dim=-1)
            elif r.kind == "motion_joint_pos_limits":
                jsub = self._reward_subset_tensors.get(f"j:{r.name}")
                jp = joint_pos if jsub is None else joint_pos.index_select(1, jsub)
                lim = soft_joint_limits if jsub is None else soft_joint_limits.index_select(0, jsub)
                lo = (lim[:, 0] - jp).clamp(min=0.0)
                hi = (jp - lim[:, 1]).clamp(min=0.0)
                val = (lo + hi).square().sum(dim=-1)
            elif r.kind == "joint_pos_limits":
                jsub = self._reward_subset_tensors.get(f"j:{r.name}")
                jp = joint_pos if jsub is None else joint_pos.index_select(1, jsub)
                lim = soft_joint_limits if jsub is None else soft_joint_limits.index_select(0, jsub)
                lo = (lim[None, :, 0] - jp).clamp(min=0.0)
                hi = (jp - lim[None, :, 1]).clamp(min=0.0)
                val = (lo + hi).sum(dim=-1)
            elif r.kind == "joint_vel_l2":
                jsub = self._reward_subset_tensors.get(f"j:{r.name}")
                jv = joint_vel if jsub is None else joint_vel.index_select(1, jsub)
                val = (jv * jv).sum(dim=-1)
            elif r.kind == "undesired_body_contacts":
                sub = self._reward_subset_tensors[f"b:{r.name}"]
                z = body_pos_w.index_select(1, sub)[..., 2]
                val = (z < float(r.params["threshold"])).sum(dim=-1).to(torch.float32)
            elif r.kind == "track_lin_vel_sensor":
                assert vel_command is not None
                lv = sensors[r.sensor_indices[0]]
                err = (vel_command[:, :2] - lv[:, :2]).square().sum(dim=-1)
                val = torch.exp(-err / float(r.params["sigma"]))
            elif r.kind == "track_ang_vel_sensor":
                assert vel_command is not None
                gy = sensors[r.sensor_indices[0]]
                err = (vel_command[:, 2] - gy[:, 2]).square()
                val = torch.exp(-err / float(r.params["sigma"]))
            elif r.kind == "ang_vel_xy_sensor":
                gy = sensors[r.sensor_indices[0]]
                val = (gy[:, :2] * gy[:, :2]).sum(dim=-1)
            elif r.kind == "lin_vel_z_sensor":
                lv = sensors[r.sensor_indices[0]]
                val = lv[:, 2] * lv[:, 2]
            elif r.kind == "orientation_sensor":
                upv = sensors[r.sensor_indices[0]]
                val = (upv[:, :2] * upv[:, :2]).sum(dim=-1)
            elif r.kind == "base_height_l2":
                val = (body_pos_w[:, 0, 2] - float(r.params["target_height"])).square()
            elif r.kind == "weighted_pose":
                pw = aux_tensors[aux_idx]
                aux_idx += 1
                jsub = self._reward_subset_tensors.get(f"j:{r.name}")
                jp = joint_pos if jsub is None else joint_pos.index_select(1, jsub)
                dp = default_joint_pos if jsub is None else default_joint_pos.index_select(1, jsub)
                val = (pw * (jp - dp).square()).sum(dim=-1)
            elif r.kind == "penalty_feet_ori":
                lq = sensors[r.sensor_indices[0]]
                rq = sensors[r.sensor_indices[1]]
                val = (
                    lq[:, 1] * lq[:, 1]
                    + lq[:, 2] * lq[:, 2]
                    + rq[:, 1] * rq[:, 1]
                    + rq[:, 2] * rq[:, 2]
                )
            elif r.kind == "feet_phase":
                assert gait_phase is not None
                lpos = sensors[r.sensor_indices[0]]
                rpos = sensors[r.sensor_indices[1]]
                lv = sensors[r.sensor_indices[2]]
                lt, rt = _cubic_bezier_foot_targets(gait_phase, float(r.params["swing_height"]))
                err = (lpos[:, 2] - lt).square() + (rpos[:, 2] - rt).square()
                gate = (lv[:, 0].clamp(min=0.0) >= float(r.params["min_forward_speed"])).to(
                    torch.float32
                )
                val = torch.exp(-err / float(r.params["sigma"])) * gate
            elif r.kind == "alive":
                val = torch.ones_like(reward_out)
            elif r.kind == "is_alive":
                val = (~terminated_out).to(torch.float32)
            elif r.kind == "is_terminated":
                val = terminated_out.to(torch.float32)
            else:
                continue
            step_reward_out[:, r.term_index] = val * raw_w
            rew_sum = rew_sum + val * w

        reward_out.copy_(rew_sum)
        finite_ok[0] = finite_ok[0] & torch.isfinite(reward_out).all()

    def run_post_step_term_rew(self, buffers: RolloutTensorBuffers) -> None:
        """Execute Stage 1a (terminations + rewards) + any opaque fallback."""
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None
        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        pos_w, quat_w, lin_w, ang_w = self._collect_body_state()
        sensors = self._collect_sensors()

        if ir.has_dynamic_reward_weights and hasattr(
            env.reward_manager, "refresh_weight_tensor_from_cfg"
        ):
            env.reward_manager.refresh_weight_tensor_from_cfg()

        mc = b.motion_cmd
        vc = b.velocity_cmd
        gc = b.gait_context
        aux_list = [
            b.reward_aux_tensors[r.name] for r in ir.active_rewards() if r.kind == "weighted_pose"
        ]
        assert (
            b.default_joint_pos is not None
            and b.soft_joint_limits is not None
            and b.reward_weights_tensor is not None
        )
        assert env._state is not None
        self._compiled_term_rew(
            qpos,
            qvel,
            pos_w,
            quat_w,
            lin_w,
            ang_w,
            sensors,
            env.episode_length_buf,
            env._state.info["steps"],
            buffers.terminated,
            buffers.truncated,
            buffers.done,
            buffers.reward,
            env.reward_manager._step_reward,
            buffers.finite_ok,
            env.action_manager._action,
            env.action_manager._prev_action,
            env.action_manager._prev_prev_action,
            b.default_joint_pos,
            b.soft_joint_limits,
            b.reward_weights_tensor,
            mc._body_pos_w if mc is not None else None,
            mc._motion_data.body_quat_w if mc is not None else None,
            mc._motion_data.body_lin_vel_w if mc is not None else None,
            mc._motion_data.body_ang_vel_w if mc is not None else None,
            mc.body_pos_relative_w if mc is not None else None,
            mc.body_quat_relative_w if mc is not None else None,
            mc._motion_data.joint_pos if mc is not None else None,
            mc._motion_data.joint_vel if mc is not None else None,
            mc.time_steps if mc is not None else None,
            mc.current_clip_end_frames if mc is not None else None,
            mc._robot_body_pos_w if mc is not None else None,
            mc._robot_body_quat_w if mc is not None else None,
            mc._robot_body_lin_vel_w if mc is not None else None,
            mc._robot_body_ang_vel_w if mc is not None else None,
            vc.command if vc is not None else None,
            gc.phase if gc is not None else None,
            tuple(aux_list),
        )
        if gc is not None:
            gc.last_counter = env.common_step_counter
        # Mirror into env manager flags for downstream reset participants
        env.reset_terminated.copy_(buffers.terminated)
        env.reset_time_outs.copy_(buffers.truncated)
        env.reset_buf.copy_(buffers.done)
        env.termination_manager._terminated_buf.copy_(buffers.terminated)
        env.termination_manager._truncated_buf.copy_(buffers.truncated)
        env.termination_manager._dones_buf.copy_(buffers.done)
        env.reward_buf.copy_(buffers.reward)
        # Execute opaque termination / reward fallbacks if any exist
        scale = ir.step_dt if ir.scale_rewards_by_dt else 1.0
        for t in ir.terminations:
            if t.kind == "opaque" and t.opaque_term_name is not None:
                tcfg = env.termination_manager.get_term_cfg(t.opaque_term_name)
                val = tcfg.func(env, **tcfg.params)
                if t.is_timeout and not ir.is_finite_horizon:
                    buffers.truncated.logical_or_(val)
                else:
                    buffers.terminated.logical_or_(val)
                torch.logical_or(buffers.terminated, buffers.truncated, out=buffers.done)
                env.reset_terminated.copy_(buffers.terminated)
                env.reset_time_outs.copy_(buffers.truncated)
                env.reset_buf.copy_(buffers.done)
        for r in ir.active_rewards():
            if r.kind == "opaque" and r.opaque_term_name is not None:
                rcfg = env.reward_manager.get_term_cfg(r.opaque_term_name)
                val = rcfg.func(env, **rcfg.params)
                if ir.has_dynamic_reward_weights and b.reward_weights_tensor is not None:
                    raw_w_t = b.reward_weights_tensor[r.term_index]
                    env.reward_manager._step_reward[:, r.term_index] = val * raw_w_t
                    buffers.reward.add_(val * (raw_w_t * scale))
                else:
                    raw_w = float(rcfg.weight)
                    env.reward_manager._step_reward[:, r.term_index] = val * raw_w
                    buffers.reward.add_(val * (raw_w * scale))
                env.reward_buf.copy_(buffers.reward)

    # ------------------------------------------------------------------
    # Stage 1b: POST_STEP_CMD_OBS
    # ------------------------------------------------------------------

    def _compute_obs_groups_torch(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        body_pos_w: torch.Tensor,
        body_quat_w: torch.Tensor,
        body_lin_vel_w: torch.Tensor,
        body_ang_vel_w: torch.Tensor,
        sensors: tuple[torch.Tensor, ...],
        cur_action: torch.Tensor,
        default_joint_pos: torch.Tensor,
        default_joint_vel: torch.Tensor,
        encoder_bias: torch.Tensor,
        gravity_vec_w: torch.Tensor,
        step_counter: torch.Tensor,
        m_command: torch.Tensor | None,
        m_anchor_pos_b: torch.Tensor | None,
        m_anchor_ori_b: torch.Tensor | None,
        m_robot_body_pos_b: torch.Tensor | None,
        m_robot_body_ori_b: torch.Tensor | None,
        m_joint_default_bias: torch.Tensor | None,
        vel_command: torch.Tensor | None,
        gait_phase: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        ir = self._ir
        b = self._bindings
        joint_pos = _slice_or_gather(
            qpos, ir.sim_state.qpos_start, ir.sim_state.num_joints, b.qpos_index_tensor
        )
        joint_vel = _slice_or_gather(
            qvel, ir.sim_state.qvel_start, ir.sim_state.num_joints, b.qvel_index_tensor
        )
        # Cross-group GVN/CSE cache: compute each raw term value ONCE across actor & critic
        cse_cache: dict[str, torch.Tensor] = {}

        def _eval_raw(term: ObsTermIR) -> torch.Tensor:
            cached = cse_cache.get(term.cse_key)
            if cached is not None:
                return cached
            k = term.kind
            if k == "generated_commands":
                if ir.motion_ref is not None and term.command_name == ir.motion_ref.command_name:
                    assert m_command is not None
                    val = m_command
                else:
                    assert vel_command is not None
                    val = vel_command
            elif k == "motion_anchor_pos_b":
                assert m_anchor_pos_b is not None
                val = m_anchor_pos_b
            elif k == "motion_anchor_ori_b":
                assert m_anchor_ori_b is not None
                val = m_anchor_ori_b
            elif k == "robot_body_pos_b":
                assert m_robot_body_pos_b is not None
                val = m_robot_body_pos_b.reshape(ir.num_envs, -1)
            elif k == "robot_body_ori_b":
                assert m_robot_body_ori_b is not None
                val = m_robot_body_ori_b.reshape(ir.num_envs, -1)
            elif k == "builtin_sensor":
                val = sensors[term.sensor_index]
            elif k == "projected_gravity_from_sensor":
                val = -sensors[term.sensor_index]
            elif k == "motion_joint_pos_rel":
                val = joint_pos - default_joint_pos
                if ir.motion_ref is not None and ir.motion_ref.has_joint_default_bias:
                    assert m_joint_default_bias is not None
                    val = val - m_joint_default_bias
            elif k == "motion_joint_pos_rel_biased":
                val = joint_pos + encoder_bias - default_joint_pos
                if ir.motion_ref is not None and ir.motion_ref.has_joint_default_bias:
                    assert m_joint_default_bias is not None
                    val = val - m_joint_default_bias
            elif k == "joint_pos_rel":
                val = joint_pos - default_joint_pos
            elif k == "joint_vel_rel":
                val = joint_vel - default_joint_vel
            elif k == "last_action":
                val = cur_action
            elif k == "g1_gait_phase":
                assert gait_phase is not None
                val = gait_phase
            elif k == "base_lin_vel":
                val = quat_apply_inverse(body_quat_w[:, 0, :], body_lin_vel_w[:, 0, :])
            elif k == "base_ang_vel":
                val = quat_apply_inverse(body_quat_w[:, 0, :], body_ang_vel_w[:, 0, :])
            elif k == "projected_gravity":
                val = quat_apply_inverse(
                    body_quat_w[:, 0, :], gravity_vec_w.expand((ir.num_envs, 3))
                )
            else:
                val = torch.zeros((ir.num_envs, term.width), dtype=torch.float32, device=b.device)
            cse_cache[term.cse_key] = val
            return val

        outputs: dict[str, torch.Tensor] = {}
        for group in ir.obs_groups:
            parts: list[torch.Tensor] = []
            for term in group.terms:
                raw = _eval_raw(term)
                scale_t = b.obs_scale_tensors.get((group.group_name, term.term_name))
                parts.append(
                    _apply_obs_pipeline_torch(
                        raw,
                        term,
                        seed=self._seed_tensor,
                        step_counter=step_counter,
                        num_envs=ir.num_envs,
                        scale_tensor=scale_t,
                        device=b.device,
                    )
                )
            outputs[group.output_key] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return outputs

    def _compute_motion_relative_inplace(
        self,
        anchor_idx: int,
        motion_body_pos_local: torch.Tensor,
        motion_body_pos_w: torch.Tensor,
        motion_body_quat_w: torch.Tensor,
        robot_body_pos_w: torch.Tensor,
        robot_body_quat_w: torch.Tensor,
        body_pos_rel_out: torch.Tensor,
        body_quat_rel_out: torch.Tensor,
        anchor_pos_b_out: torch.Tensor,
        anchor_ori_b_out: torch.Tensor,
        robot_body_pos_b_out: torch.Tensor,
        robot_body_ori_b_out: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        m_apos = motion_body_pos_local[:, anchor_idx]
        m_aquat = motion_body_quat_w[:, anchor_idx]
        r_apos = robot_body_pos_w[:, anchor_idx]
        r_aquat = robot_body_quat_w[:, anchor_idx]

        yaw = quat_mul(r_aquat, quat_conjugate(m_aquat))
        delta = yaw_to_quat(0.5 * yaw_from_quat(yaw))
        delta_b = delta[:, None, :]
        rel_quat = quat_mul(delta_b, motion_body_quat_w)

        local = motion_body_pos_local - m_apos[:, None, :]
        rel_pos = quat_apply(delta_b, local) + r_apos[:, None, :]
        rel_pos = torch.cat((rel_pos[..., :2], motion_body_pos_local[..., 2:3]), dim=-1)

        a_pos_b = quat_apply_inverse(r_aquat, motion_body_pos_w[:, anchor_idx] - r_apos)
        a_ori_b = quat_to_rot6(quat_mul(quat_conjugate(r_aquat), m_aquat))

        r_local = robot_body_pos_w - r_apos[:, None, :]
        r_pos_b = quat_apply_inverse(r_aquat[:, None, :], r_local)
        r_ori_b = quat_to_rot6(quat_mul(quat_conjugate(r_aquat[:, None, :]), robot_body_quat_w))

        if mask is None:
            body_pos_rel_out.copy_(rel_pos)
            body_quat_rel_out.copy_(rel_quat)
            anchor_pos_b_out.copy_(a_pos_b)
            anchor_ori_b_out.copy_(a_ori_b)
            robot_body_pos_b_out.copy_(r_pos_b)
            robot_body_ori_b_out.copy_(r_ori_b)
        else:
            m2 = mask[:, None]
            m3 = mask[:, None, None]
            torch.where(m3, rel_pos, body_pos_rel_out, out=body_pos_rel_out)
            torch.where(m3, rel_quat, body_quat_rel_out, out=body_quat_rel_out)
            torch.where(m2, a_pos_b, anchor_pos_b_out, out=anchor_pos_b_out)
            torch.where(m2, a_ori_b, anchor_ori_b_out, out=anchor_ori_b_out)
            torch.where(m3, r_pos_b, robot_body_pos_b_out, out=robot_body_pos_b_out)
            torch.where(m3, r_ori_b, robot_body_ori_b_out, out=robot_body_ori_b_out)

    def _cmd_obs_stage_impl(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        body_pos_w: torch.Tensor,
        body_quat_w: torch.Tensor,
        body_lin_vel_w: torch.Tensor,
        body_ang_vel_w: torch.Tensor,
        sensors: tuple[torch.Tensor, ...],
        done_mask: torch.Tensor,
        cur_action: torch.Tensor,
        default_joint_pos: torch.Tensor,
        default_joint_vel: torch.Tensor,
        encoder_bias: torch.Tensor,
        gravity_vec_w: torch.Tensor,
        env_origins: torch.Tensor,
        step_counter: torch.Tensor,
        next_obs_actor: torch.Tensor,
        next_obs_critic: torch.Tensor,
        obs_actor: torch.Tensor,
        obs_critic: torch.Tensor,
        finite_ok: torch.Tensor,
        # Motion carriers
        m_features: torch.Tensor | None,
        m_frame_clip_ends: torch.Tensor | None,
        m_time_steps: torch.Tensor | None,
        m_cur_clip_ends: torch.Tensor | None,
        m_joint_pos: torch.Tensor | None,
        m_joint_vel: torch.Tensor | None,
        m_body_pos_local: torch.Tensor | None,
        m_body_quat_w: torch.Tensor | None,
        m_body_lin_vel_w: torch.Tensor | None,
        m_body_ang_vel_w: torch.Tensor | None,
        m_body_pos_w: torch.Tensor | None,
        m_command: torch.Tensor | None,
        m_body_pos_rel_w: torch.Tensor | None,
        m_body_quat_rel_w: torch.Tensor | None,
        m_anchor_pos_b: torch.Tensor | None,
        m_anchor_ori_b: torch.Tensor | None,
        m_robot_body_pos_b: torch.Tensor | None,
        m_robot_body_ori_b: torch.Tensor | None,
        m_joint_default_bias: torch.Tensor | None,
        vel_command: torch.Tensor | None,
        gait_phase: torch.Tensor | None,
    ) -> None:
        ir = self._ir
        # Advance motion frame for continuing (~done) rows & refresh relative kinematics
        if ir.motion_ref is not None:
            assert (
                m_features is not None
                and m_frame_clip_ends is not None
                and m_time_steps is not None
                and m_cur_clip_ends is not None
                and m_joint_pos is not None
                and m_joint_vel is not None
                and m_body_pos_local is not None
                and m_body_quat_w is not None
                and m_body_lin_vel_w is not None
                and m_body_ang_vel_w is not None
                and m_body_pos_w is not None
                and m_command is not None
                and m_body_pos_rel_w is not None
                and m_body_quat_rel_w is not None
                and m_anchor_pos_b is not None
                and m_anchor_ori_b is not None
                and m_robot_body_pos_b is not None
                and m_robot_body_ori_b is not None
            )
            if ir.motion_ref.truncate_on_clip_end:
                active = ~done_mask
                clip_ends = m_frame_clip_ends.index_select(0, m_time_steps.to(torch.int64))
                next_frames = torch.minimum(m_time_steps + active.to(torch.int32), clip_ends)
                m_time_steps.copy_(next_frames)
                torch.where(active, clip_ends, m_cur_clip_ends, out=m_cur_clip_ends)
            else:
                next_frames = m_time_steps

            packet = m_features.index_select(0, next_frames.to(torch.int64))
            nj = ir.motion_ref.num_joints
            nb = ir.motion_ref.num_bodies
            j_end = nj
            v_end = nj * 2
            bp_end = v_end + nb * 3
            bq_end = bp_end + nb * 4
            bl_end = bq_end + nb * 3
            ba_end = bl_end + nb * 3

            m_joint_pos.copy_(packet[:, :j_end])
            m_joint_vel.copy_(packet[:, j_end:v_end])
            bp_local = packet[:, v_end:bp_end].view(ir.num_envs, nb, 3)
            m_body_pos_local.copy_(bp_local)
            m_body_quat_w.copy_(packet[:, bp_end:bq_end].view(ir.num_envs, nb, 4))
            m_body_lin_vel_w.copy_(packet[:, bq_end:bl_end].view(ir.num_envs, nb, 3))
            m_body_ang_vel_w.copy_(packet[:, bl_end:ba_end].view(ir.num_envs, nb, 3))
            torch.add(bp_local, env_origins[:, None, :], out=m_body_pos_w)
            m_command.copy_(packet[:, :v_end])

            self._compute_motion_relative_inplace(
                ir.motion_ref.anchor_body_idx,
                m_body_pos_local,
                m_body_pos_w,
                m_body_quat_w,
                body_pos_w,
                body_quat_w,
                m_body_pos_rel_w,
                m_body_quat_rel_w,
                m_anchor_pos_b,
                m_anchor_ori_b,
                m_robot_body_pos_b,
                m_robot_body_ori_b,
                mask=None,
            )

        post_reset_step_ctr = step_counter.to(torch.int32) ^ POST_RESET_PRNG_DOMAIN_TAG
        obs_map = self._compute_obs_groups_torch(
            qpos,
            qvel,
            body_pos_w,
            body_quat_w,
            body_lin_vel_w,
            body_ang_vel_w,
            sensors,
            cur_action,
            default_joint_pos,
            default_joint_vel,
            encoder_bias,
            gravity_vec_w,
            post_reset_step_ctr,
            m_command,
            m_anchor_pos_b,
            m_anchor_ori_b,
            m_robot_body_pos_b,
            m_robot_body_ori_b,
            m_joint_default_bias,
            vel_command,
            gait_phase,
        )
        actor_out = obs_map["obs"]
        next_obs_actor.copy_(actor_out)
        ok = torch.isfinite(actor_out).all()
        if ir.single_pass_masked_reset:
            obs_actor.copy_(actor_out)
        if ir.has_separate_critic:
            critic_out = obs_map["critic"]
            next_obs_critic.copy_(critic_out)
            ok = ok & torch.isfinite(critic_out).all()
            if ir.single_pass_masked_reset:
                obs_critic.copy_(critic_out)
        finite_ok[0] = finite_ok[0] & ok
        step_counter.add_(1)

    def run_post_step_cmd_obs(self, buffers: RolloutTensorBuffers) -> None:
        """Execute Stage 1b: command advance + single-pass pre-reset observations."""
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None
        mc = b.motion_cmd
        if mc is not None:
            # Update adaptive failure stats on-device (sync-free)
            mc.tensor_sampler.update_failure_stats(buffers.terminated)
            if ir.motion_ref is not None and not ir.motion_ref.truncate_on_clip_end:
                wrap_mask = mc._step_tensor_sampler()
                with env._reset_state.scoped_device_event_tensor(wrap_mask):
                    frames = mc.tensor_sampler.sample_frames(wrap_mask, env.rng.generator)
                    self.run_masked_reset_prep(buffers, wrap_mask, frames=frames)
                    mc.robot.write_motion_state_tensor_to_sim(
                        root_state=mc._reset_root_state_scratch,
                        position=mc._reset_joint_values_scratch,
                        velocity=mc._reset_packet_velocity,
                        reset_mask=wrap_mask,
                    )
                if callable(getattr(env._backend, "publish_tensor_views", None)):
                    env._backend.publish_tensor_views()
                if read_plan is not None and (
                    not ir.sim_state.use_direct_kinematics or bool(ir.opaque_nodes)
                ):
                    read_plan.refresh()
        elif b.velocity_cmd is not None:
            advance_velocity_command(b.velocity_cmd, b, ir)

        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        pos_w, quat_w, lin_w, ang_w = self._collect_body_state()
        sensors = self._collect_sensors()
        vc = b.velocity_cmd
        gc = b.gait_context
        assert (
            b.default_joint_pos is not None
            and b.default_joint_vel is not None
            and b.encoder_bias is not None
            and b.gravity_vec_w is not None
            and b.env_origins is not None
            and b.prng_step_counter is not None
        )
        self._compiled_cmd_obs(
            qpos,
            qvel,
            pos_w,
            quat_w,
            lin_w,
            ang_w,
            sensors,
            buffers.done,
            env.action_manager._action,
            b.default_joint_pos,
            b.default_joint_vel,
            b.encoder_bias,
            b.gravity_vec_w,
            b.env_origins,
            b.prng_step_counter,
            buffers.next_obs_actor,
            buffers.next_obs_critic,
            buffers.obs_actor,
            buffers.obs_critic,
            buffers.finite_ok,
            mc._motion_features if mc is not None else None,
            mc.tensor_sampler._frame_clip_ends if mc is not None else None,
            mc.time_steps if mc is not None else None,
            mc.current_clip_end_frames if mc is not None else None,
            mc._motion_data.joint_pos if mc is not None else None,
            mc._motion_data.joint_vel if mc is not None else None,
            mc._motion_data.body_pos_w if mc is not None else None,
            mc._motion_data.body_quat_w if mc is not None else None,
            mc._motion_data.body_lin_vel_w if mc is not None else None,
            mc._motion_data.body_ang_vel_w if mc is not None else None,
            mc._body_pos_w if mc is not None else None,
            mc._command if mc is not None else None,
            mc.body_pos_relative_w if mc is not None else None,
            mc.body_quat_relative_w if mc is not None else None,
            mc.motion_anchor_pos_b if mc is not None else None,
            mc.motion_anchor_ori_b if mc is not None else None,
            mc.robot_body_pos_b if mc is not None else None,
            mc.robot_body_ori_b if mc is not None else None,
            mc.joint_default_bias if mc is not None else None,
            vc.command if vc is not None else None,
            gc.phase if gc is not None else None,
        )
        has_opaque_obs = any(t.kind == "opaque" for g in ir.obs_groups for t in g.terms)
        if has_opaque_obs:
            self._apply_opaque_obs_terms(
                buffers.next_obs_actor,
                buffers.next_obs_critic,
                reset_mask=None,
                finite_ok=buffers.finite_ok,
            )
        if (ir.single_pass_masked_reset and has_opaque_obs) or not env._autoreset:
            buffers.obs_actor.copy_(buffers.next_obs_actor)
            if ir.has_separate_critic:
                buffers.obs_critic.copy_(buffers.next_obs_critic)

    # ------------------------------------------------------------------
    # Optional fused MotionCommand reset prep
    # ------------------------------------------------------------------

    def _motion_reset_prep_impl(
        self,
        reset_mask: torch.Tensor,
        frames: torch.Tensor,
        m_features: torch.Tensor,
        env_origins: torch.Tensor,
        soft_limits: torch.Tensor,
        step_counter: torch.Tensor,
        pose_low: torch.Tensor,
        pose_high: torch.Tensor,
        vel_low: torch.Tensor,
        vel_high: torch.Tensor,
        joint_pos_out: torch.Tensor,
        joint_vel_out: torch.Tensor,
        root_state_out: torch.Tensor,
        m_joint_pos: torch.Tensor,
        m_joint_vel: torch.Tensor,
        m_body_pos_local: torch.Tensor,
        m_body_quat_w: torch.Tensor,
        m_body_lin_vel_w: torch.Tensor,
        m_body_ang_vel_w: torch.Tensor,
        m_body_pos_w: torch.Tensor,
        m_command: torch.Tensor,
        m_joint_default_bias: torch.Tensor,
    ) -> None:
        ir = self._ir
        assert ir.motion_ref is not None
        packet = m_features.index_select(0, frames.to(torch.int64))
        nj = ir.motion_ref.num_joints
        nb = ir.motion_ref.num_bodies
        j_end = nj
        v_end = nj * 2
        bp_end = v_end + nb * 3
        bq_end = bp_end + nb * 4
        bl_end = bq_end + nb * 3
        ba_end = bl_end + nb * 3

        p_jpos = packet[:, :j_end]
        p_jvel = packet[:, j_end:v_end]
        p_bpos = packet[:, v_end:bp_end].view(ir.num_envs, nb, 3)
        p_bquat = packet[:, bp_end:bq_end].view(ir.num_envs, nb, 4)
        p_blin = packet[:, bq_end:bl_end].view(ir.num_envs, nb, 3)
        p_bang = packet[:, bl_end:ba_end].view(ir.num_envs, nb, 3)

        dev = p_jpos.device
        pose = counter_uniform_torch(
            self._seed_tensor, step_counter, ir.num_envs, 6, 0, pose_low, pose_high, device=dev
        )
        vel = counter_uniform_torch(
            self._seed_tensor, step_counter, ir.num_envs, 6, 16, vel_low, vel_high, device=dev
        )
        j_lo, j_hi = ir.motion_ref.joint_pos_range
        jnoise = counter_uniform_torch(
            self._seed_tensor, step_counter, ir.num_envs, nj, 32, j_lo, j_hi, device=dev
        )
        joint_pos_out.copy_((p_jpos + jnoise).clamp(soft_limits[:, 0], soft_limits[:, 1]))
        joint_vel_out.copy_(p_jvel)

        pose_quat = quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
        root_quat = quat_mul(pose_quat, p_bquat[:, 0])
        root_state_out[:, :3] = p_bpos[:, 0] + env_origins + pose[:, :3]
        root_state_out[:, 3:7] = root_quat
        root_state_out[:, 7:10] = p_blin[:, 0] + vel[:, :3]
        root_state_out[:, 10:13] = p_bang[:, 0] + vel[:, 3:]

        m2 = reset_mask[:, None]
        m3 = reset_mask[:, None, None]
        torch.where(m2, p_jpos, m_joint_pos, out=m_joint_pos)
        torch.where(m2, p_jvel, m_joint_vel, out=m_joint_vel)
        torch.where(m3, p_bpos, m_body_pos_local, out=m_body_pos_local)
        torch.where(m3, p_bquat, m_body_quat_w, out=m_body_quat_w)
        torch.where(m3, p_blin, m_body_lin_vel_w, out=m_body_lin_vel_w)
        torch.where(m3, p_bang, m_body_ang_vel_w, out=m_body_ang_vel_w)
        torch.where(m3, p_bpos + env_origins[:, None, :], m_body_pos_w, out=m_body_pos_w)
        torch.where(m2, packet[:, :v_end], m_command, out=m_command)
        if ir.motion_ref.has_joint_default_bias:
            jdb_lo, jdb_hi = ir.motion_ref.joint_default_position_range
            jdb_noise = counter_uniform_torch(
                self._seed_tensor, step_counter, ir.num_envs, nj, 64, jdb_lo, jdb_hi, device=dev
            )
            torch.where(m2, jdb_noise, m_joint_default_bias, out=m_joint_default_bias)

    def run_masked_reset_prep(
        self,
        buffers: RolloutTensorBuffers,
        reset_mask: torch.Tensor,
        *,
        frames: torch.Tensor | None = None,
    ) -> bool:
        """Execute fused MotionCommand reset preparation on Inductor."""
        del buffers
        mc = self._bindings.motion_cmd
        if self._compiled_reset_prep is None or mc is None or frames is None:
            return False
        b = self._bindings
        assert (
            b.env_origins is not None
            and b.soft_joint_limits is not None
            and b.prng_step_counter is not None
        )
        self._compiled_reset_prep(
            reset_mask,
            frames,
            mc._motion_features,
            b.env_origins,
            b.soft_joint_limits,
            b.prng_step_counter,
            mc._pose_range_torch[:, 0],
            mc._pose_range_torch[:, 1],
            mc._velocity_range_torch[:, 0],
            mc._velocity_range_torch[:, 1],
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
        )
        return True

    # ------------------------------------------------------------------
    # Stage 2: POST_RESET_REFRESH (masked)
    # ------------------------------------------------------------------

    def _post_reset_stage_impl(
        self,
        reset_mask: torch.Tensor,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        body_pos_w: torch.Tensor,
        body_quat_w: torch.Tensor,
        body_lin_vel_w: torch.Tensor,
        body_ang_vel_w: torch.Tensor,
        sensors: tuple[torch.Tensor, ...],
        cur_action: torch.Tensor,
        default_joint_pos: torch.Tensor,
        default_joint_vel: torch.Tensor,
        encoder_bias: torch.Tensor,
        gravity_vec_w: torch.Tensor,
        step_counter: torch.Tensor,
        next_obs_actor: torch.Tensor,
        next_obs_critic: torch.Tensor,
        obs_actor: torch.Tensor,
        obs_critic: torch.Tensor,
        finite_ok: torch.Tensor,
        m_body_pos_local: torch.Tensor | None,
        m_body_pos_w: torch.Tensor | None,
        m_body_quat_w: torch.Tensor | None,
        m_command: torch.Tensor | None,
        m_robot_body_pos: torch.Tensor | None,
        m_robot_body_quat: torch.Tensor | None,
        m_robot_body_lin: torch.Tensor | None,
        m_robot_body_ang: torch.Tensor | None,
        m_body_pos_rel_w: torch.Tensor | None,
        m_body_quat_rel_w: torch.Tensor | None,
        m_anchor_pos_b: torch.Tensor | None,
        m_anchor_ori_b: torch.Tensor | None,
        m_robot_body_pos_b: torch.Tensor | None,
        m_robot_body_ori_b: torch.Tensor | None,
        m_joint_default_bias: torch.Tensor | None,
        vel_command: torch.Tensor | None,
        gait_phase: torch.Tensor | None,
    ) -> None:
        ir = self._ir
        m2 = reset_mask[:, None]
        m3 = reset_mask[:, None, None]
        if ir.motion_ref is not None:
            assert (
                m_body_pos_local is not None
                and m_body_pos_w is not None
                and m_body_quat_w is not None
                and m_robot_body_pos is not None
                and m_robot_body_quat is not None
                and m_robot_body_lin is not None
                and m_robot_body_ang is not None
                and m_body_pos_rel_w is not None
                and m_body_quat_rel_w is not None
                and m_anchor_pos_b is not None
                and m_anchor_ori_b is not None
                and m_robot_body_pos_b is not None
                and m_robot_body_ori_b is not None
            )
            torch.where(m3, body_pos_w, m_robot_body_pos, out=m_robot_body_pos)
            torch.where(m3, body_quat_w, m_robot_body_quat, out=m_robot_body_quat)
            torch.where(m3, body_lin_vel_w, m_robot_body_lin, out=m_robot_body_lin)
            torch.where(m3, body_ang_vel_w, m_robot_body_ang, out=m_robot_body_ang)
            self._compute_motion_relative_inplace(
                ir.motion_ref.anchor_body_idx,
                m_body_pos_local,
                m_body_pos_w,
                m_body_quat_w,
                m_robot_body_pos,
                m_robot_body_quat,
                m_body_pos_rel_w,
                m_body_quat_rel_w,
                m_anchor_pos_b,
                m_anchor_ori_b,
                m_robot_body_pos_b,
                m_robot_body_ori_b,
                mask=reset_mask,
            )

        post_reset_step_ctr = step_counter.to(torch.int32) ^ POST_RESET_PRNG_DOMAIN_TAG
        obs_map = self._compute_obs_groups_torch(
            qpos,
            qvel,
            body_pos_w,
            body_quat_w,
            body_lin_vel_w,
            body_ang_vel_w,
            sensors,
            cur_action,
            default_joint_pos,
            default_joint_vel,
            encoder_bias,
            gravity_vec_w,
            post_reset_step_ctr,
            m_command,
            m_anchor_pos_b,
            m_anchor_ori_b,
            m_robot_body_pos_b,
            m_robot_body_ori_b,
            m_joint_default_bias,
            vel_command,
            gait_phase,
        )
        actor_out = obs_map["obs"]
        base_actor = obs_actor if ir.single_pass_masked_reset else next_obs_actor
        torch.where(m2, actor_out, base_actor, out=obs_actor)
        ok = torch.isfinite(obs_actor).all()
        if ir.has_separate_critic:
            critic_out = obs_map["critic"]
            base_critic = obs_critic if ir.single_pass_masked_reset else next_obs_critic
            torch.where(m2, critic_out, base_critic, out=obs_critic)
            ok = ok & torch.isfinite(obs_critic).all()
        finite_ok[0] = finite_ok[0] & ok

    def run_post_reset_refresh(
        self, buffers: RolloutTensorBuffers, reset_mask: torch.Tensor
    ) -> None:
        """Execute Stage 2 masked post-reset refresh."""
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None
        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        pos_w, quat_w, lin_w, ang_w = self._collect_body_state()
        sensors = self._collect_sensors()
        mc = b.motion_cmd
        vc = b.velocity_cmd
        gc = b.gait_context
        assert (
            b.default_joint_pos is not None
            and b.default_joint_vel is not None
            and b.encoder_bias is not None
            and b.gravity_vec_w is not None
            and b.prng_step_counter is not None
        )
        self._compiled_post_reset(
            reset_mask,
            qpos,
            qvel,
            pos_w,
            quat_w,
            lin_w,
            ang_w,
            sensors,
            env.action_manager._action,
            b.default_joint_pos,
            b.default_joint_vel,
            b.encoder_bias,
            b.gravity_vec_w,
            b.prng_step_counter,
            buffers.next_obs_actor,
            buffers.next_obs_critic,
            buffers.obs_actor,
            buffers.obs_critic,
            buffers.finite_ok,
            mc._motion_data.body_pos_w if mc is not None else None,
            mc._body_pos_w if mc is not None else None,
            mc._motion_data.body_quat_w if mc is not None else None,
            mc._command if mc is not None else None,
            mc._robot_body_pos_w if mc is not None else None,
            mc._robot_body_quat_w if mc is not None else None,
            mc._robot_body_lin_vel_w if mc is not None else None,
            mc._robot_body_ang_vel_w if mc is not None else None,
            mc.body_pos_relative_w if mc is not None else None,
            mc.body_quat_relative_w if mc is not None else None,
            mc.motion_anchor_pos_b if mc is not None else None,
            mc.motion_anchor_ori_b if mc is not None else None,
            mc.robot_body_pos_b if mc is not None else None,
            mc.robot_body_ori_b if mc is not None else None,
            mc.joint_default_bias if mc is not None else None,
            vc.command if vc is not None else None,
            gc.phase if gc is not None else None,
        )
        self._apply_opaque_obs_terms(
            buffers.obs_actor,
            buffers.obs_critic,
            reset_mask=reset_mask,
            finite_ok=buffers.finite_ok,
            next_actor=buffers.next_obs_actor,
            next_critic=buffers.next_obs_critic,
        )

    def _apply_opaque_obs_terms(
        self,
        actor_out: torch.Tensor,
        critic_out: torch.Tensor,
        reset_mask: torch.Tensor | None,
        *,
        finite_ok: torch.Tensor | None = None,
        next_actor: torch.Tensor | None = None,
        next_critic: torch.Tensor | None = None,
    ) -> None:
        env = self._bindings.env
        om = env.observation_manager
        selection = (
            ResetSelection(mask=reset_mask, row_ids=env._all_env_rows)
            if reset_mask is not None
            else None
        )
        for group in self._ir.obs_groups:
            target = actor_out if group.output_key == "obs" else critic_out
            next_target = next_actor if group.output_key == "obs" else next_critic
            for term in group.terms:
                if term.kind != "opaque" or term.opaque_term_name is None:
                    continue
                tname = term.opaque_term_name
                tcfg = om.get_term_cfg(group.group_name, tname)
                val = cast(torch.Tensor, tcfg.func(env, **tcfg.params))
                if group.enable_corruption and self._cfg.enable_noise and tcfg.noise is not None:
                    if isinstance(tcfg.noise, NoiseCfg):
                        val = tcfg.noise.apply(val.clone(), torch_rng=om._generator)
                    elif isinstance(tcfg.noise, NoiseModelCfg):
                        val = om._group_obs_class_instances[group.group_name][tname](val)
                if tcfg.clip is not None:
                    val = torch.clamp(val, min=tcfg.clip[0], max=tcfg.clip[1])
                if tcfg.scale is not None:
                    scale_tensor = om._scale_tensors[id(tcfg)]
                    val = val * scale_tensor
                if tcfg.delay_max_lag > 0:
                    delay_buf = om._group_obs_term_delay_buffer[group.group_name][tname]
                    if selection is None or not delay_buf.is_initialized:
                        delay_buf.append(val)
                        val = delay_buf.compute()
                    else:
                        delay_buf.backfill(val, selection)
                        val = delay_buf.peek()
                if tcfg.history_length > 0:
                    hist_buf = om._group_obs_term_history_buffer[group.group_name][tname]
                    if selection is None or not hist_buf.is_initialized:
                        hist_buf.append(val)
                    else:
                        hist_buf.backfill(val, selection)
                    val = (
                        hist_buf.buffer.reshape(env.num_envs, -1)
                        if tcfg.flatten_history_dim
                        else hist_buf.buffer
                    )
                dst = target[:, term.offset : term.offset + term.width]
                if reset_mask is None:
                    dst.copy_(val)
                else:
                    base = (
                        next_target[:, term.offset : term.offset + term.width]
                        if (not self._ir.single_pass_masked_reset and next_target is not None)
                        else dst
                    )
                    torch.where(reset_mask[:, None], val, base, out=dst)
                if finite_ok is not None:
                    finite_ok[0] = finite_ok[0] & torch.isfinite(dst).all()


__all__ = [
    "InductorStageBackend",
    "advance_velocity_command",
    "refresh_velocity_command_frame",
]
