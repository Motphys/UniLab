"""Fail-closed eligibility analysis and reset-event lowering for Route C ``agent_cuda``.

Every active action, termination, reward, observation, and reset-DR term in a
``TaskIR`` / ``CompiledBindings`` pair is checked explicitly before generating
CUDA C++ megakernels. Any unrecognized op, unsupported subset width, or
unsupported reset event fails closed cleanly so ``AgentCudaStageBackend`` can
fall back to Triton / Inductor with a clear diagnostic warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from unisim.backend.base import TensorExecution

from unilab.compiler.ir import TaskIR
from unilab.envs.mdp.events import (
    GeomFriction,
    RandomizeEncoderBias,
    RandomizeRigidBodyCom,
)
from unilab.envs.mdp.observations import builtin_sensor, projected_gravity_from_sensor

if TYPE_CHECKING:
    from unilab.compiler.tracer import CompiledBindings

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
        "motion_joint_pos_exp",
        "motion_joint_vel_exp",
        "action_rate_l2",
        "action_acc_l2",
        "motion_joint_pos_limits",
        "joint_pos_limits",
        "joint_vel_l2",
        "undesired_body_contacts",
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


@dataclass(frozen=True)
class BaseComResetSpec:
    """Static descriptor for a fused ``RandomizeRigidBodyCom`` reset DR term."""

    term_name: str
    backend_body_ids: tuple[int, ...]
    default_ipos: tuple[tuple[float, float, float], ...]
    com_range_min: tuple[float, float, float]
    com_range_max: tuple[float, float, float]


@dataclass(frozen=True)
class EncoderBiasResetSpec:
    """Static descriptor for a fused ``RandomizeEncoderBias`` reset DR term."""

    term_name: str
    joint_ids: tuple[int, ...]
    full_width_natural: bool
    bias_min: float
    bias_max: float


@dataclass(frozen=True)
class GeomFrictionResetSpec:
    """Static descriptor for a fused ``GeomFriction`` reset DR term."""

    term_name: str
    backend_geom_ids: tuple[int, ...]
    axes: tuple[int, ...]
    operation: str  # "abs", "add", "scale"
    shared_random: bool
    # Per-geom, per-axis (lo, hi) bounds: shape (len(backend_geom_ids), len(axes), 2)
    bounds_lo: tuple[tuple[float, ...], ...]
    bounds_hi: tuple[tuple[float, ...], ...]
    # Shared groups per axis: tuple over axes of tuple of (lo, hi, geom_local_indices)
    shared_groups: tuple[tuple[tuple[float, float, tuple[int, ...]], ...], ...]


@dataclass(frozen=True)
class ResetPlan:
    """Eligibility and static lowering plan for ``cuda_fused_autoreset_mega_kernel``."""

    eligible: bool
    reason: str = ""
    nq: int = 0
    nv: int = 0
    root_qpos_start: int = 0
    root_qvel_start: int = 0
    sampling_mode: str = "start"
    num_frames: int = 0
    bin_count: int = 1
    adaptive_kernel_size: int = 1
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    start_ratio: float = 0.0
    has_joint_default_bias: bool = False
    joint_default_bias_range: tuple[float, float] = (0.0, 0.0)
    nbody_total: int = 0
    ngeom_total: int = 0
    base_com: tuple[BaseComResetSpec, ...] = ()
    encoder_bias: tuple[EncoderBiasResetSpec, ...] = ()
    geom_friction: tuple[GeomFrictionResetSpec, ...] = ()

    @property
    def needs_body_ipos_dr(self) -> bool:
        """Whether the fused reset payload must supply ``body_ipos``."""
        return len(self.base_com) > 0

    @property
    def needs_geom_friction_dr(self) -> bool:
        """Whether the fused reset payload must supply ``geom_friction``."""
        return len(self.geom_friction) > 0

    def signature_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable structural payload for cache hashing."""
        if not self.eligible:
            return {"eligible": False}
        return {
            "eligible": True,
            "nq": self.nq,
            "nv": self.nv,
            "root_qpos_start": self.root_qpos_start,
            "root_qvel_start": self.root_qvel_start,
            "sampling_mode": self.sampling_mode,
            "num_frames": self.num_frames,
            "bin_count": self.bin_count,
            "adaptive_kernel_size": self.adaptive_kernel_size,
            "adaptive_uniform_ratio": self.adaptive_uniform_ratio,
            "adaptive_alpha": self.adaptive_alpha,
            "start_ratio": self.start_ratio,
            "has_joint_default_bias": self.has_joint_default_bias,
            "joint_default_bias_range": self.joint_default_bias_range,
            "nbody_total": self.nbody_total,
            "ngeom_total": self.ngeom_total,
            "base_com": [
                (b.backend_body_ids, b.default_ipos, b.com_range_min, b.com_range_max)
                for b in self.base_com
            ],
            "encoder_bias": [
                (e.joint_ids, e.full_width_natural, e.bias_min, e.bias_max)
                for e in self.encoder_bias
            ],
            "geom_friction": [
                (
                    g.backend_geom_ids,
                    g.axes,
                    g.operation,
                    g.shared_random,
                    g.bounds_lo,
                    g.bounds_hi,
                    g.shared_groups,
                )
                for g in self.geom_friction
            ],
        }


@dataclass(frozen=True)
class EligibilityResult:
    """Complete fail-closed eligibility decision for Route C ``agent_cuda``."""

    eligible: bool
    reason: str = ""
    reset_plan: ResetPlan = field(default_factory=lambda: ResetPlan(eligible=False))


def _is_contiguous_range(indices: tuple[int, ...], expected_len: int) -> int | None:
    if len(indices) != expected_len:
        return None
    start = indices[0]
    if all(indices[i] == start + i for i in range(expected_len)):
        return start
    return None


def _analyze_reset_plan(ir: TaskIR, bindings: CompiledBindings) -> ResetPlan:
    """Inspect reset events & motion sampler to decide fused-autoreset eligibility."""
    env = bindings.env
    mc = bindings.motion_cmd
    if ir.motion_ref is None or mc is None:
        return ResetPlan(eligible=False, reason="fused autoreset requires MotionCommand")

    caps = env._backend.get_tensor_capabilities()
    if caps.execution is not TensorExecution.DEVICE_RESIDENT:
        return ResetPlan(eligible=False, reason="fused autoreset requires DEVICE_RESIDENT backend")

    if bool(env.curriculum_manager.active_terms):
        return ResetPlan(
            eligible=False,
            reason="fused autoreset disabled when curriculum terms may mutate reset params",
        )
    if bool(env.event_manager.active_terms.get("startup", ())):
        return ResetPlan(
            eligible=False,
            reason="fused autoreset disabled when startup events mutate model baselines",
        )
    if ir.gait_phase is not None:
        return ResetPlan(
            eligible=False,
            reason="fused autoreset disabled when gait_phase observation reset is required",
        )
    om = env.observation_manager
    has_stateful_obs_term = any(
        not isinstance(tcfg.func, (builtin_sensor, projected_gravity_from_sensor))
        for group_cfgs in om._group_obs_class_term_cfgs.values()
        for tcfg in group_cfgs
    )
    has_stateful_noise_model = any(bool(mods) for mods in om._group_obs_class_instances.values())
    if has_stateful_obs_term or has_stateful_noise_model:
        return ResetPlan(
            eligible=False,
            reason="fused autoreset disabled when stateful observation/noise reset is required",
        )
    for rcfg in env.reward_manager._term_cfgs:
        if getattr(rcfg.func, "_air_time", None) is not None:
            return ResetPlan(
                eligible=False,
                reason="fused autoreset disabled when stateful reward reset (_air_time) is active",
            )

    robot = env.scene["robot"]
    if robot.root_body_name is None:
        return ResetPlan(eligible=False, reason="robot has no floating root_body_name")
    try:
        layout = env._backend.get_root_state_layout(robot.root_body_name)
    except Exception as exc:
        return ResetPlan(eligible=False, reason=f"root state layout unavailable: {exc}")

    root_qpos_start = _is_contiguous_range(tuple(int(i) for i in layout.qpos_indices), 7)
    root_qvel_start = _is_contiguous_range(tuple(int(i) for i in layout.qvel_indices), 6)
    if root_qpos_start is None or root_qvel_start is None:
        return ResetPlan(
            eligible=False,
            reason="fused autoreset requires contiguous 7-col root qpos and 6-col root qvel",
        )

    nq = int(bindings.qpos_view.shape[1])
    nv = int(bindings.qvel_view.shape[1])

    ts = getattr(mc, "tensor_sampler", None)
    if ts is None:
        return ResetPlan(eligible=False, reason="MotionCommand has no tensor_sampler")
    if ts.mode not in ("start", "uniform", "adaptive", "mixed"):
        return ResetPlan(eligible=False, reason=f"unsupported MotionSampler mode {ts.mode!r}")

    base_coms: list[BaseComResetSpec] = []
    enc_biases: list[EncoderBiasResetSpec] = []
    geom_frics: list[GeomFrictionResetSpec] = []
    nbody_total = 0
    ngeom_total = 0

    for ename in env.event_manager.active_terms.get("reset", ()):
        ecfg = env.event_manager.get_term_cfg(ename)
        fn = ecfg.func
        if isinstance(fn, RandomizeRigidBodyCom):
            if fn._entity is not robot:
                return ResetPlan(
                    eligible=False,
                    reason=f"reset event {ename!r} targets non-robot entity",
                )
            if getattr(fn, "_startup", False):
                return ResetPlan(eligible=False, reason=f"reset event {ename!r} is startup-mode")
            local_body_ids = tuple(int(bi) for bi in fn._body_ids)
            if robot._body_ids is None:
                return ResetPlan(eligible=False, reason="robot has no _body_ids mapping")
            backend_body_ids = tuple(int(robot._body_ids[bi]) for bi in local_body_ids)
            default_ipos_raw = env._backend.get_reset_term_default("body_ipos")
            default_ipos_rows = default_ipos_raw.tolist()
            if (
                getattr(default_ipos_raw, "ndim", 0) != 2
                or not default_ipos_rows
                or len(default_ipos_rows[0]) != 3
            ):
                return ResetPlan(
                    eligible=False,
                    reason=(
                        f"unsupported canonical body_ipos default shape "
                        f"{getattr(default_ipos_raw, 'shape', None)}"
                    ),
                )
            nbody_total = len(default_ipos_rows)
            default_sel = tuple(
                (
                    float(default_ipos_rows[bid][0]),
                    float(default_ipos_rows[bid][1]),
                    float(default_ipos_rows[bid][2]),
                )
                for bid in backend_body_ids
            )
            com_range = ecfg.params["com_range"]
            cmin = (
                float(com_range.get("x", (0.0, 0.0))[0]),
                float(com_range.get("y", (0.0, 0.0))[0]),
                float(com_range.get("z", (0.0, 0.0))[0]),
            )
            cmax = (
                float(com_range.get("x", (0.0, 0.0))[1]),
                float(com_range.get("y", (0.0, 0.0))[1]),
                float(com_range.get("z", (0.0, 0.0))[1]),
            )
            base_coms.append(
                BaseComResetSpec(
                    term_name=ename,
                    backend_body_ids=backend_body_ids,
                    default_ipos=default_sel,
                    com_range_min=cmin,
                    com_range_max=cmax,
                )
            )
        elif isinstance(fn, RandomizeEncoderBias):
            if fn._entity is not robot:
                return ResetPlan(
                    eligible=False,
                    reason=f"reset event {ename!r} targets non-robot entity",
                )
            jids = tuple(int(j) for j in fn._joint_ids)
            full_nat = jids == tuple(range(ir.sim_state.num_joints))
            enc_biases.append(
                EncoderBiasResetSpec(
                    term_name=ename,
                    joint_ids=jids,
                    full_width_natural=full_nat,
                    bias_min=float(fn._range[0]),
                    bias_max=float(fn._range[1]),
                )
            )
        elif isinstance(fn, GeomFriction):
            if fn._entity is not robot:
                return ResetPlan(
                    eligible=False,
                    reason=f"reset event {ename!r} targets non-robot entity",
                )
            if fn._distribution != "uniform":
                return ResetPlan(
                    eligible=False,
                    reason=f"reset event {ename!r} uses unsupported distribution {fn._distribution!r}",
                )
            if fn._operation not in ("abs", "add", "scale"):
                return ResetPlan(
                    eligible=False,
                    reason=f"reset event {ename!r} uses unsupported operation {fn._operation!r}",
                )
            if robot._geom_ids is None:
                return ResetPlan(eligible=False, reason="robot has no _geom_ids mapping")
            local_gids = fn._local_ids.detach().cpu().tolist()
            backend_gids = tuple(int(robot._geom_ids[int(gi)]) for gi in local_gids)
            default_fric_raw = env._backend.get_reset_term_default("geom_friction")
            default_fric_rows = default_fric_raw.tolist()
            if (
                getattr(default_fric_raw, "ndim", 0) != 2
                or not default_fric_rows
                or len(default_fric_rows[0]) != 3
            ):
                return ResetPlan(
                    eligible=False,
                    reason=(
                        f"unsupported canonical geom_friction default shape "
                        f"{getattr(default_fric_raw, 'shape', None)}"
                    ),
                )
            ngeom_total = len(default_fric_rows)
            axes = tuple(int(a) for a in fn._axes)
            ranges_list = fn._ranges.detach().cpu().tolist()  # (num_geoms, 3, 2)
            bounds_lo: list[tuple[float, ...]] = []
            bounds_hi: list[tuple[float, ...]] = []
            for gi in range(len(backend_gids)):
                lo_row = tuple(float(ranges_list[gi][ax][0]) for ax in axes)
                hi_row = tuple(float(ranges_list[gi][ax][1]) for ax in axes)
                if any(lo < 0.0 and fn._operation == "abs" for lo in lo_row):
                    return ResetPlan(
                        eligible=False,
                        reason=f"reset event {ename!r} has negative abs friction bound",
                    )
                bounds_lo.append(lo_row)
                bounds_hi.append(hi_row)

            shared_groups_all: list[tuple[tuple[float, float, tuple[int, ...]], ...]] = []
            for ax_i, ax in enumerate(axes):
                grp_map: dict[tuple[float, float], list[int]] = {}
                for gi in range(len(backend_gids)):
                    pair = (bounds_lo[gi][ax_i], bounds_hi[gi][ax_i])
                    grp_map.setdefault(pair, []).append(gi)
                shared_groups_all.append(
                    tuple((lo, hi, tuple(idxs)) for (lo, hi), idxs in grp_map.items())
                )

            geom_frics.append(
                GeomFrictionResetSpec(
                    term_name=ename,
                    backend_geom_ids=backend_gids,
                    axes=axes,
                    operation=str(fn._operation),
                    shared_random=bool(fn._shared_random),
                    bounds_lo=tuple(bounds_lo),
                    bounds_hi=tuple(bounds_hi),
                    shared_groups=tuple(shared_groups_all),
                )
            )
        else:
            return ResetPlan(
                eligible=False,
                reason=f"unsupported reset event {ename!r} ({type(fn).__name__})",
            )

    jdb_range = (
        float(mc._joint_default_position_range[0]),
        float(mc._joint_default_position_range[1]),
    )
    return ResetPlan(
        eligible=True,
        nq=nq,
        nv=nv,
        root_qpos_start=root_qpos_start,
        root_qvel_start=root_qvel_start,
        sampling_mode=str(ts.mode),
        num_frames=int(ts.num_frames),
        bin_count=int(ts.bin_count),
        adaptive_kernel_size=int(ts.adaptive_kernel_size),
        adaptive_uniform_ratio=float(ts.adaptive_uniform_ratio),
        adaptive_alpha=float(ts.adaptive_alpha),
        start_ratio=float(ts.start_ratio),
        has_joint_default_bias=bool(ir.motion_ref.has_joint_default_bias),
        joint_default_bias_range=jdb_range,
        nbody_total=nbody_total,
        ngeom_total=ngeom_total,
        base_com=tuple(base_coms),
        encoder_bias=tuple(enc_biases),
        geom_friction=tuple(geom_frics),
    )


def _validate_bound_tensors_contiguous(ir: TaskIR, bindings: CompiledBindings) -> str | None:
    """Verify every bound tensor passed via ``data_ptr`` to CUDA kernels is contiguous.

    Constant tensors (``default_joint_pos``, ``default_joint_vel``, ``soft_joint_limits``,
    ``reward_aux_tensors``, and action ``offset``/``scale``/``clip``) are materialized
    into contiguous copies once in ``AgentCudaStageBackend.__init__``.
    """
    candidates: list[tuple[str, Any]] = [
        ("bindings.qpos_view", bindings.qpos_view),
        ("bindings.qvel_view", bindings.qvel_view),
        ("bindings.encoder_bias", bindings.encoder_bias),
        ("bindings.env_origins", bindings.env_origins),
        ("bindings.reward_weights_tensor", bindings.reward_weights_tensor),
        ("bindings.prng_step_counter", bindings.prng_step_counter),
    ]
    if ir.sim_state.use_direct_kinematics:
        candidates.extend(
            [
                ("bindings.xpos_view", bindings.xpos_view),
                ("bindings.xquat_view", bindings.xquat_view),
                ("bindings.cvel_view", bindings.cvel_view),
                ("bindings.subtree_com_view", bindings.subtree_com_view),
                ("bindings.tracked_body_ids_tensor", bindings.tracked_body_ids_tensor),
                ("bindings.tracked_body_root_ids_tensor", bindings.tracked_body_root_ids_tensor),
            ]
        )

    env = bindings.env
    if env is not None:
        candidates.extend(
            [
                ("env._control", getattr(env, "_control", None)),
                ("env.episode_length_buf", getattr(env, "episode_length_buf", None)),
            ]
        )
        state = getattr(env, "_state", None)
        if state is not None and isinstance(getattr(state, "info", None), dict):
            candidates.append(("env._state.info['steps']", state.info.get("steps")))
        am = getattr(env, "action_manager", None)
        if am is not None:
            candidates.extend(
                [
                    ("action_manager._action", getattr(am, "_action", None)),
                    ("action_manager._prev_action", getattr(am, "_prev_action", None)),
                    ("action_manager._prev_prev_action", getattr(am, "_prev_prev_action", None)),
                ]
            )
            if ir.actions:
                try:
                    act_term = am.get_term(ir.actions[0].name)
                except Exception:
                    act_term = None
                if act_term is not None:
                    candidates.extend(
                        [
                            ("action_term._raw_actions", getattr(act_term, "_raw_actions", None)),
                            (
                                "action_term._previous_raw_actions",
                                getattr(act_term, "_previous_raw_actions", None),
                            ),
                            (
                                "action_term._processed_actions",
                                getattr(act_term, "_processed_actions", None),
                            ),
                        ]
                    )
        rm = getattr(env, "reward_manager", None)
        if rm is not None and ir.rewards:
            candidates.append(("reward_manager._step_reward", getattr(rm, "_step_reward", None)))

    mc = bindings.motion_cmd
    if mc is not None:
        candidates.extend(
            [
                ("motion_cmd._motion_features", getattr(mc, "_motion_features", None)),
                ("motion_cmd.time_steps", getattr(mc, "time_steps", None)),
                (
                    "motion_cmd.current_clip_end_frames",
                    getattr(mc, "current_clip_end_frames", None),
                ),
                ("motion_cmd.joint_default_bias", getattr(mc, "joint_default_bias", None)),
                ("motion_cmd._body_pos_w", getattr(mc, "_body_pos_w", None)),
                ("motion_cmd._command", getattr(mc, "_command", None)),
                ("motion_cmd._robot_body_pos_w", getattr(mc, "_robot_body_pos_w", None)),
                ("motion_cmd._robot_body_quat_w", getattr(mc, "_robot_body_quat_w", None)),
                ("motion_cmd._robot_body_lin_vel_w", getattr(mc, "_robot_body_lin_vel_w", None)),
                ("motion_cmd._robot_body_ang_vel_w", getattr(mc, "_robot_body_ang_vel_w", None)),
                ("motion_cmd.body_pos_relative_w", getattr(mc, "body_pos_relative_w", None)),
                ("motion_cmd.body_quat_relative_w", getattr(mc, "body_quat_relative_w", None)),
                ("motion_cmd.motion_anchor_pos_b", getattr(mc, "motion_anchor_pos_b", None)),
                ("motion_cmd.motion_anchor_ori_b", getattr(mc, "motion_anchor_ori_b", None)),
                ("motion_cmd.robot_body_pos_b", getattr(mc, "robot_body_pos_b", None)),
                ("motion_cmd.robot_body_ori_b", getattr(mc, "robot_body_ori_b", None)),
                (
                    "motion_cmd._reset_joint_values_scratch",
                    getattr(mc, "_reset_joint_values_scratch", None),
                ),
                ("motion_cmd._reset_packet_velocity", getattr(mc, "_reset_packet_velocity", None)),
                (
                    "motion_cmd._reset_root_state_scratch",
                    getattr(mc, "_reset_root_state_scratch", None),
                ),
            ]
        )
        mdata = getattr(mc, "_motion_data", None)
        if mdata is not None:
            candidates.extend(
                [
                    ("motion_data.joint_pos", getattr(mdata, "joint_pos", None)),
                    ("motion_data.joint_vel", getattr(mdata, "joint_vel", None)),
                    ("motion_data.body_pos_w", getattr(mdata, "body_pos_w", None)),
                    ("motion_data.body_quat_w", getattr(mdata, "body_quat_w", None)),
                    ("motion_data.body_lin_vel_w", getattr(mdata, "body_lin_vel_w", None)),
                    ("motion_data.body_ang_vel_w", getattr(mdata, "body_ang_vel_w", None)),
                ]
            )
        ts = getattr(mc, "tensor_sampler", None)
        if ts is not None:
            candidates.extend(
                [
                    ("tensor_sampler._frame_clip_ends", getattr(ts, "_frame_clip_ends", None)),
                    ("tensor_sampler._bin_failed", getattr(ts, "_bin_failed", None)),
                    ("tensor_sampler._adaptive_kernel", getattr(ts, "_adaptive_kernel", None)),
                ]
            )

    vc = bindings.velocity_cmd
    if vc is not None:
        candidates.append(("velocity_cmd.command", getattr(vc, "command", None)))
    gc = bindings.gait_context
    if gc is not None:
        candidates.append(("gait_context.phase", getattr(gc, "phase", None)))

    for name, tensor in candidates:
        if isinstance(tensor, torch.Tensor) and not tensor.is_contiguous():
            return name
    return None


def check_eligibility(ir: TaskIR, bindings: CompiledBindings) -> EligibilityResult:
    """Strictly verify whether ``ir`` can be lowered to Route C CUDA C++ megakernels."""
    if getattr(torch.version, "hip", None) is not None:
        return EligibilityResult(
            eligible=False,
            reason="agent_cuda requires NVIDIA CUDA (ROCm/HIP unsupported)",
        )
    if bindings.device.type != "cuda":
        return EligibilityResult(eligible=False, reason="agent_cuda requires CUDA device")
    if ir.sim_state.qpos_start is None or ir.sim_state.qvel_start is None:
        return EligibilityResult(
            eligible=False,
            reason="agent_cuda requires contiguous joint qpos/qvel slices",
        )
    if not ir.single_pass_masked_reset:
        return EligibilityResult(
            eligible=False,
            reason="agent_cuda requires single_pass_masked_reset (no temporal obs)",
        )
    if ir.opaque_nodes:
        names = ", ".join(n.term_name for n in ir.opaque_nodes)
        return EligibilityResult(eligible=False, reason=f"opaque nodes present: {names}")
    if ir.has_runtime_events:
        return EligibilityResult(
            eligible=False,
            reason="runtime step/interval events prevent fusing term_rew + cmd_obs",
        )
    if ir.velocity_cmd is not None:
        return EligibilityResult(
            eligible=False,
            reason=(
                "velocity_cmd resampling/frame-refresh runs between term_rew and cmd_obs; "
                "deferring to Triton/Inductor stage backend"
            ),
        )
    if ir.motion_ref is not None and not ir.motion_ref.truncate_on_clip_end:
        return EligibilityResult(
            eligible=False,
            reason="agent_cuda requires motion_ref.truncate_on_clip_end=True (clip-wrap unsupported)",
        )
    if ir.sim_state.use_direct_kinematics and ir.sim_state.direct_kinematics_has_direct_vel:
        return EligibilityResult(
            eligible=False,
            reason=(
                "agent_cuda direct kinematics requires MJWarp cvel/subtree_com layout "
                "(direct_kinematics_has_direct_vel unsupported)"
            ),
        )

    nb = (
        ir.motion_ref.num_bodies
        if ir.motion_ref is not None
        else max(1, len(ir.sim_state.tracked_body_names))
    )
    nj = ir.sim_state.num_joints
    if nb > 64 or nj > 64:
        return EligibilityResult(
            eligible=False,
            reason=f"agent_cuda bitmask subsets require nb<=64 and nj<=64 (got nb={nb}, nj={nj})",
        )

    # Actions
    if len(ir.actions) != 1:
        return EligibilityResult(
            eligible=False,
            reason=f"agent_cuda currently requires 1 action term, got {len(ir.actions)}",
        )
    act = ir.actions[0]
    if act.kind not in ("joint_position", "motion_joint_position"):
        return EligibilityResult(eligible=False, reason=f"unsupported action kind {act.kind!r}")
    if not act.full_width_natural or act.has_delay:
        return EligibilityResult(
            eligible=False,
            reason="agent_cuda requires full_width_natural action without delay buffer",
        )
    if act.action_dim != ir.total_action_dim or act.action_dim != nj:
        return EligibilityResult(
            eligible=False,
            reason=f"action_dim ({act.action_dim}) must match num_joints ({nj})",
        )

    # Terminations
    for t in ir.terminations:
        if t.kind not in _SUPPORTED_TERMINATION_KINDS:
            return EligibilityResult(
                eligible=False, reason=f"unsupported termination kind {t.kind!r}"
            )
        if t.body_subset:
            if any(bi < 0 or bi >= nb for bi in t.body_subset):
                return EligibilityResult(
                    eligible=False,
                    reason=f"termination {t.name!r} body_subset out of range [0, {nb})",
                )
        if t.kind == "g1_tilt_exceeded" and t.sensor_index < 0:
            return EligibilityResult(
                eligible=False, reason=f"termination {t.name!r} missing sensor_index"
            )

    # Active rewards (P0-5: strictly check every kind, body_subset, joint_subset)
    for r in ir.active_rewards():
        if r.kind not in _SUPPORTED_REWARD_KINDS:
            return EligibilityResult(eligible=False, reason=f"unsupported reward kind {r.kind!r}")
        if r.body_subset:
            if len(set(r.body_subset)) != len(r.body_subset) or any(
                bi < 0 or bi >= nb for bi in r.body_subset
            ):
                return EligibilityResult(
                    eligible=False,
                    reason=f"reward {r.name!r} has invalid body_subset {r.body_subset}",
                )
        if r.joint_subset is not None:
            if len(set(r.joint_subset)) != len(r.joint_subset) or any(
                ji < 0 or ji >= nj for ji in r.joint_subset
            ):
                return EligibilityResult(
                    eligible=False,
                    reason=f"reward {r.name!r} has invalid joint_subset {r.joint_subset}",
                )
            if r.kind == "weighted_pose" and len(r.joint_subset) != nj:
                return EligibilityResult(
                    eligible=False,
                    reason=f"reward {r.name!r} partial joint_subset on weighted_pose unsupported",
                )

    # Observations
    mref = ir.motion_ref
    vcmd = ir.velocity_cmd
    for g in ir.obs_groups:
        if g.output_key not in ("obs", "critic"):
            return EligibilityResult(
                eligible=False, reason=f"unsupported obs output_key {g.output_key!r}"
            )
        for ot in g.terms:
            if ot.kind not in _SUPPORTED_OBS_KINDS:
                return EligibilityResult(eligible=False, reason=f"unsupported obs kind {ot.kind!r}")
            if ot.has_scale_tensor or ot.has_temporal:
                return EligibilityResult(
                    eligible=False,
                    reason=f"obs term {ot.term_name!r} uses scale tensor or temporal history",
                )
            if ot.kind == "generated_commands":
                is_motion_cmd = mref is not None and ot.command_name == mref.command_name
                is_vel_cmd = vcmd is not None and ot.command_name == vcmd.command_name
                if is_motion_cmd and ot.width != 2 * nj:
                    return EligibilityResult(
                        eligible=False,
                        reason=f"motion command obs width {ot.width} != 2*NJ ({2 * nj})",
                    )
                if not is_motion_cmd and not is_vel_cmd:
                    return EligibilityResult(
                        eligible=False,
                        reason=f"obs {ot.term_name!r} references unknown command {ot.command_name!r}",
                    )
            elif ot.kind == "robot_body_pos_b" and ot.width != nb * 3:
                return EligibilityResult(
                    eligible=False, reason=f"robot_body_pos_b width {ot.width} != {nb * 3}"
                )
            elif ot.kind == "robot_body_ori_b" and ot.width != nb * 6:
                return EligibilityResult(
                    eligible=False, reason=f"robot_body_ori_b width {ot.width} != {nb * 6}"
                )
            elif (
                ot.kind
                in (
                    "motion_joint_pos_rel",
                    "motion_joint_pos_rel_biased",
                    "joint_pos_rel",
                    "joint_vel_rel",
                )
                and ot.width != nj
            ):
                return EligibilityResult(
                    eligible=False, reason=f"obs {ot.term_name!r} width {ot.width} != NJ ({nj})"
                )
            elif ot.kind == "last_action" and ot.width != ir.total_action_dim:
                return EligibilityResult(
                    eligible=False,
                    reason=f"last_action width {ot.width} != act_dim ({ir.total_action_dim})",
                )

    non_contig = _validate_bound_tensors_contiguous(ir, bindings)
    if non_contig is not None:
        return EligibilityResult(
            eligible=False,
            reason=f"agent_cuda requires contiguous bound tensors (non-contiguous: {non_contig})",
        )

    reset_plan = _analyze_reset_plan(ir, bindings)
    return EligibilityResult(eligible=True, reset_plan=reset_plan)


__all__ = [
    "BaseComResetSpec",
    "EligibilityResult",
    "EncoderBiasResetSpec",
    "GeomFrictionResetSpec",
    "ResetPlan",
    "check_eligibility",
]
