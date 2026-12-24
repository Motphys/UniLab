"""Automatic tracing and static metadata extraction from ``ManagerBasedRlEnv``.

Users write standard Python/Torch Manager terms in Hydra YAML only — never
dual compiled term implementations. This tracer inspects the live environment's
managers, entity layouts, sensor bindings, and read plan, lowering recognized
terms directly into typed ``TaskIR`` ops, symbolically probing pure-Torch
custom callables with ``make_fx`` when needed, and falling back cleanly to
``OpaqueFallbackNode`` for any non-traceable term.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, cast

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from unilab.compiler.ir import (
    ActionTermIR,
    CounterRngSpec,
    GaitPhaseRead,
    MotionRefRead,
    ObsGroupIR,
    ObsTermIR,
    OpaqueFallbackNode,
    RewardTermIR,
    SimStateRead,
    StageKind,
    TaskIR,
    TerminationTermIR,
    VelocityCommandRead,
)
from unilab.managers._noise.noise_cfg import GaussianNoiseCfg, UniformNoiseCfg

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _contiguous_start(indices: Sequence[int]) -> int | None:
    if not indices:
        return None
    start = int(indices[0])
    if all(int(val) == start + idx for idx, val in enumerate(indices)):
        return start
    return None


def _subset_tuple(raw: Any, total: int) -> tuple[int, ...]:
    if isinstance(raw, slice):
        return tuple(range(*raw.indices(total)))
    if isinstance(raw, torch.Tensor):
        return tuple(int(x) for x in raw.detach().cpu().tolist())
    return tuple(int(x) for x in raw)


def _extract_noise_spec(
    term_cfg: Any,
    *,
    enable_corruption: bool,
    enable_noise: bool,
    width: int,
    next_channel: int,
) -> tuple[CounterRngSpec, int, bool]:
    """Extract a scalar counter-PRNG spec, or flag ``unsupported=True`` for opaque fallback."""
    if not enable_corruption or not enable_noise or term_cfg.noise is None:
        return CounterRngSpec(channel_offset=next_channel, dist="none"), next_channel, False
    noise = term_cfg.noise
    op = str(getattr(noise, "operation", "add"))
    if op not in ("add", "scale", "abs"):
        return CounterRngSpec(channel_offset=next_channel, dist="none"), next_channel, True
    if type(noise) is UniformNoiseCfg:
        if isinstance(noise.n_min, (int, float)) and isinstance(noise.n_max, (int, float)):
            return (
                CounterRngSpec(
                    channel_offset=next_channel,
                    dist="uniform",
                    param0=float(noise.n_min),
                    param1=float(noise.n_max),
                    operation=cast(Any, op),
                ),
                next_channel + width,
                False,
            )
    if type(noise) is GaussianNoiseCfg:
        if isinstance(noise.mean, (int, float)) and isinstance(noise.std, (int, float)):
            return (
                CounterRngSpec(
                    channel_offset=next_channel,
                    dist="gaussian",
                    param0=float(noise.mean),
                    param1=float(noise.std),
                    operation=cast(Any, op),
                ),
                next_channel + width,
                False,
            )
    # Non-scalar (list/tuple/tensor) or custom NoiseCfg/NoiseModelCfg must NOT
    # be silently dropped — signal caller to mark the observation term opaque.
    return CounterRngSpec(channel_offset=next_channel, dist="none"), next_channel, True


def _obs_uses_default_robot_entity(otcfg: Any) -> bool:
    """Return True iff ``asset_cfg`` is absent or targets the default ``'robot'`` entity."""
    asset_cfg = otcfg.params.get("asset_cfg")
    if asset_cfg is None:
        return True
    return getattr(asset_cfg, "name", "robot") == "robot"


def _obs_uses_all_robot_joints(otcfg: Any, num_joints: int) -> bool:
    """Return True iff ``asset_cfg`` selects every robot joint in canonical order."""
    if not _obs_uses_default_robot_entity(otcfg):
        return False
    asset_cfg = otcfg.params.get("asset_cfg")
    if asset_cfg is None:
        return True
    joint_ids = getattr(asset_cfg, "joint_ids", slice(None))
    if isinstance(joint_ids, slice):
        if joint_ids == slice(None):
            return getattr(asset_cfg, "joint_names", None) is None
        return _subset_tuple(joint_ids, num_joints) == tuple(range(num_joints))
    return _subset_tuple(joint_ids, num_joints) == tuple(range(num_joints))


@dataclass
class CompiledBindings:
    """Fixed-address device tensors and references bound once at compile time."""

    env: ManagerBasedRlEnv
    device: torch.device
    # Direct or packed state views (refreshed via backend.publish_tensor_views / read_plan)
    qpos_view: torch.Tensor
    qvel_view: torch.Tensor
    qpos_index_tensor: torch.Tensor
    qvel_index_tensor: torch.Tensor
    # Direct kinematics (when caps.direct_kinematics_views is True)
    xpos_view: torch.Tensor | None = None
    xquat_view: torch.Tensor | None = None
    cvel_view: torch.Tensor | None = None
    subtree_com_view: torch.Tensor | None = None
    lin_vel_w_view: torch.Tensor | None = None
    ang_vel_w_view: torch.Tensor | None = None
    tracked_body_ids_tensor: torch.Tensor | None = None
    tracked_body_root_ids_tensor: torch.Tensor | None = None
    # Entity constants & mutable state
    default_joint_pos: torch.Tensor | None = None
    default_joint_vel: torch.Tensor | None = None
    soft_joint_limits: torch.Tensor | None = None
    encoder_bias: torch.Tensor | None = None
    gravity_vec_w: torch.Tensor | None = None
    env_origins: torch.Tensor | None = None
    # Action term tensors
    action_scale_tensors: dict[str, torch.Tensor | None] = field(default_factory=dict)
    action_offset_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    action_clip_tensors: dict[str, torch.Tensor | None] = field(default_factory=dict)
    action_target_indices: dict[str, torch.Tensor] = field(default_factory=dict)
    # Named sensors (ordered by TaskIR.sim_state.sensor_names)
    sensor_names: tuple[str, ...] = ()
    # Dynamic reward weights tensor (len == len(ir.rewards))
    reward_weights_tensor: torch.Tensor | None = None
    # Per-reward auxiliary tensors (e.g. weighted_pose weights)
    reward_aux_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    # Observation scale tensors
    obs_scale_tensors: dict[tuple[str, str], torch.Tensor] = field(default_factory=dict)
    # Command references
    motion_cmd: Any | None = None
    velocity_cmd: Any | None = None
    gait_context: Any | None = None
    # Step counter tensor for stateless counter PRNG (fixed address, incremented in-place)
    prng_step_counter: torch.Tensor | None = None


def trace_custom_torch_term(
    func: Callable[..., torch.Tensor],
    example_args: tuple[torch.Tensor, ...],
) -> torch.fx.GraphModule | None:
    """Attempt functional ``make_fx`` tracing on a pure-Torch callable.

    Returns a traced ``torch.fx.GraphModule`` when the callable is purely
    functional and traceable, or ``None`` so the compiler can degrade cleanly
    to an ``OpaqueFallbackNode``.
    """
    try:
        return make_fx(func)(*example_args)
    except Exception:
        return None


def trace_task_ir(
    env: ManagerBasedRlEnv,
    *,
    enable_noise: bool = True,
    lazy_metrics: bool = True,
) -> tuple[TaskIR, CompiledBindings]:
    """Trace a live ``ManagerBasedRlEnv`` into a ``TaskIR`` and ``CompiledBindings``."""
    from unilab.envs import mdp
    from unilab.envs.mdp.actions.actions import JointPositionAction
    from unilab.envs.mdp.commands.velocity_command import UniformVelocityCommand
    from unilab.envs.mdp.observations import builtin_sensor, projected_gravity_from_sensor
    from unilab.tasks.locomotion.common import manager_terms as loco_common
    from unilab.tasks.locomotion.common import sensor_reward_terms as loco_sensor
    from unilab.tasks.locomotion.g1 import manager_terms as g1_terms
    from unilab.tasks.motion_tracking.common import manager_terms as mt_terms

    device = env.device
    num_envs = env.num_envs
    entity_names = tuple(env.scene.entities.keys())
    if "robot" not in env.scene.entities or len(entity_names) != 1:
        raise NotImplementedError(
            "MDP compiler requires a single-entity 'robot' scene; "
            f"refusing to compile multi-entity scene entities={entity_names}"
        )
    robot = env.scene["robot"]
    read_plan = env.scene.read_plan
    if read_plan is None:
        raise RuntimeError("trace_task_ir requires a compiled SceneTensorReadPlan")
    if not read_plan.ready:
        read_plan.refresh()

    # --- 1. SimStateRead & Direct Kinematics ---
    backend = env.backend
    joint_names = tuple(robot.joint_names or ())
    num_joints = len(joint_names)
    qpos_ids = tuple(int(x) for x in backend.get_joint_state_qpos_indices(joint_names))
    qvel_ids = tuple(int(x) for x in backend.get_joint_state_qvel_indices(joint_names))
    qpos_start = _contiguous_start(qpos_ids)
    qvel_start = _contiguous_start(qvel_ids)

    direct_kin = read_plan.direct_kinematics_views()
    state_views = (
        {"qpos": direct_kin.qpos, "qvel": direct_kin.qvel}
        if direct_kin is not None
        else read_plan._packet  # read_plan was refreshed right above
    )
    qpos_view = state_views["qpos"]
    qvel_view = state_views["qvel"]

    # Collect motion command / velocity command / gait phase
    motion_cmd: Any | None = None
    motion_ref: MotionRefRead | None = None
    velocity_cmd_obj: Any | None = None
    velocity_cmd_ir: VelocityCommandRead | None = None
    for cname in env.command_manager.active_terms:
        cterm = env.command_manager.get_term(cname)
        if isinstance(cterm, mt_terms.MotionCommand):
            motion_cmd = cterm
            motion_ref = MotionRefRead(
                command_name=cname,
                entity_name=cterm.cfg.entity_name,
                num_bodies=len(cterm.cfg.body_names),
                num_joints=cterm.motion.num_joints,
                anchor_body_idx=cterm.anchor_body_idx,
                body_names=tuple(cterm.cfg.body_names),
                sampling_mode=cterm.cfg.params.sampling_mode,
                truncate_on_clip_end=bool(cterm.cfg.params.truncate_on_clip_end),
                has_joint_default_bias=bool(cterm.has_joint_default_bias),
                pose_range_min=tuple(float(x) for x in cterm._pose_range[:, 0].tolist()),
                pose_range_max=tuple(float(x) for x in cterm._pose_range[:, 1].tolist()),
                velocity_range_min=tuple(float(x) for x in cterm._velocity_range[:, 0].tolist()),
                velocity_range_max=tuple(float(x) for x in cterm._velocity_range[:, 1].tolist()),
                joint_pos_range=(
                    float(cterm._joint_position_range[0]),
                    float(cterm._joint_position_range[1]),
                ),
                joint_default_position_range=(
                    float(cterm._joint_default_position_range[0]),
                    float(cterm._joint_default_position_range[1]),
                ),
            )
        elif isinstance(cterm, UniformVelocityCommand):
            velocity_cmd_obj = cterm
            velocity_cmd_ir = VelocityCommandRead(
                command_name=cname,
                entity_name=cterm.cfg.entity_name,
                planar_dead_zone=float(getattr(cterm, "_planar_dead_zone", 0.0)),
            )

    # Tracked bodies in canonical order (motion command body order if present, else robot bodies)
    if motion_ref is not None:
        tracked_body_names = motion_ref.body_names
    else:
        tracked_body_names = tuple(read_plan.body_names.get("robot", ()))
        if not tracked_body_names and robot.root_body_name:
            tracked_body_names = (robot.root_body_name,)

    tracked_body_ids_tuple: tuple[int, ...] = ()
    tracked_body_ids_tensor: torch.Tensor | None = None
    tracked_body_root_ids_tensor: torch.Tensor | None = None
    use_direct_kinematics = False
    direct_kinematics_has_direct_vel = False
    if direct_kin is not None and tracked_body_names:
        try:
            # get_body_ids returns world-inclusive body ids on MJWarp/Motrix-GPU
            raw_bids = tuple(int(x) for x in backend.get_body_ids(tracked_body_names))
            if (
                len(raw_bids) == len(tracked_body_names)
                and max(raw_bids) < direct_kin.xpos.shape[1]
            ):
                if (
                    direct_kin.cvel is not None
                    and direct_kin.subtree_com is not None
                    and direct_kin.body_root_ids is not None
                ):
                    tracked_body_ids_tuple = raw_bids
                    tracked_body_ids_tensor = torch.tensor(
                        raw_bids, dtype=torch.int64, device=device
                    )
                    tracked_body_root_ids_tensor = direct_kin.body_root_ids[tracked_body_ids_tensor]
                    use_direct_kinematics = True
                elif direct_kin.lin_vel_w is not None and direct_kin.ang_vel_w is not None:
                    tracked_body_ids_tuple = raw_bids
                    tracked_body_ids_tensor = torch.tensor(
                        raw_bids, dtype=torch.int64, device=device
                    )
                    use_direct_kinematics = True
                    direct_kinematics_has_direct_vel = True
        except Exception:
            use_direct_kinematics = False
            direct_kinematics_has_direct_vel = False

    # Collect named sensors compiled into the read plan for robot (deduplicated)
    sensor_names = tuple(dict.fromkeys(read_plan.sensor_names.get("robot", ())))
    sensor_index_map = {name: i for i, name in enumerate(sensor_names)}
    sensor_widths: list[int] = []
    if sensor_names:
        sviews = read_plan.sensor_tensor_views(robot, sensor_names).values
        for sname in sensor_names:
            sensor_widths.append(int(sviews[sname].shape[1]))

    sim_state = SimStateRead(
        entity_name="robot",
        num_joints=num_joints,
        qpos_start=qpos_start,
        qpos_indices=qpos_ids,
        qvel_start=qvel_start,
        qvel_indices=qvel_ids,
        tracked_body_names=tracked_body_names,
        tracked_body_ids=tracked_body_ids_tuple,
        sensor_names=sensor_names,
        sensor_widths=tuple(sensor_widths),
        use_direct_kinematics=use_direct_kinematics,
        direct_kinematics_has_direct_vel=direct_kinematics_has_direct_vel,
    )

    bindings = CompiledBindings(
        env=env,
        device=device,
        qpos_view=qpos_view,
        qvel_view=qvel_view,
        qpos_index_tensor=torch.tensor(qpos_ids, dtype=torch.int64, device=device),
        qvel_index_tensor=torch.tensor(qvel_ids, dtype=torch.int64, device=device),
        xpos_view=direct_kin.xpos if use_direct_kinematics and direct_kin is not None else None,
        xquat_view=direct_kin.xquat if use_direct_kinematics and direct_kin is not None else None,
        cvel_view=direct_kin.cvel if use_direct_kinematics and direct_kin is not None else None,
        subtree_com_view=(
            direct_kin.subtree_com if use_direct_kinematics and direct_kin is not None else None
        ),
        lin_vel_w_view=(
            direct_kin.lin_vel_w if use_direct_kinematics and direct_kin is not None else None
        ),
        ang_vel_w_view=(
            direct_kin.ang_vel_w if use_direct_kinematics and direct_kin is not None else None
        ),
        tracked_body_ids_tensor=tracked_body_ids_tensor,
        tracked_body_root_ids_tensor=tracked_body_root_ids_tensor,
        default_joint_pos=robot.data.default_joint_pos(device),
        default_joint_vel=robot.data.default_joint_vel(device),
        soft_joint_limits=robot.data.soft_joint_pos_limits(device),
        encoder_bias=robot.data.encoder_bias_tensor,
        gravity_vec_w=robot.data.gravity_vec_w(device)[0],
        env_origins=env.scene.env_origins(device),
        sensor_names=sensor_names,
        motion_cmd=motion_cmd,
        velocity_cmd=velocity_cmd_obj,
        prng_step_counter=torch.zeros((1,), dtype=torch.int64, device=device),
    )

    opaque_nodes: list[OpaqueFallbackNode] = []

    # --- 2. Actions ---
    action_irs: list[ActionTermIR] = []
    act_offset = 0
    for aname in env.action_manager.active_terms:
        term = env.action_manager.get_term(aname)
        adim = int(term.action_dim)
        if isinstance(term, mt_terms.MotionJointPositionAction) and term._delay_buffer is None:
            is_scalar_scale = isinstance(term._scale, (int, float))
            action_irs.append(
                ActionTermIR(
                    name=aname,
                    kind="motion_joint_position",
                    entity_name=term.cfg.entity_name,
                    action_offset=act_offset,
                    action_dim=adim,
                    full_width_natural=bool(term._full_width_natural_target),
                    target_ids=tuple(int(i) for i in term._target_ids),
                    scale_is_scalar=is_scalar_scale,
                    scale_scalar=float(term._scale) if is_scalar_scale else 1.0,
                    use_default_offset=bool(term.cfg.use_default_offset),
                    has_clip=term._clip is not None,
                    simulate_action_latency=bool(term.cfg.simulate_action_latency),
                    command_name=term.cfg.command_name,
                    has_joint_default_bias=bool(term._motion_command.has_joint_default_bias),
                    has_delay=False,
                )
            )
            bindings.action_scale_tensors[aname] = (
                None if is_scalar_scale else cast(torch.Tensor, term._scale)
            )
            bindings.action_offset_tensors[aname] = (
                term._offset
                if isinstance(term._offset, torch.Tensor)
                else torch.full((1, adim), float(term._offset), dtype=torch.float32, device=device)
            )
            bindings.action_clip_tensors[aname] = term._clip
            bindings.action_target_indices[aname] = term._target_index
        elif isinstance(term, JointPositionAction) and term._delay_buffer is None:
            is_scalar_scale = isinstance(term._scale, (int, float))
            action_irs.append(
                ActionTermIR(
                    name=aname,
                    kind="joint_position",
                    entity_name=term.cfg.entity_name,
                    action_offset=act_offset,
                    action_dim=adim,
                    full_width_natural=bool(term._full_width_natural_target),
                    target_ids=tuple(int(i) for i in term._target_ids),
                    scale_is_scalar=is_scalar_scale,
                    scale_scalar=float(term._scale) if is_scalar_scale else 1.0,
                    use_default_offset=bool(term.cfg.use_default_offset),
                    has_clip=term._clip is not None,
                    has_delay=False,
                )
            )
            bindings.action_scale_tensors[aname] = (
                None if is_scalar_scale else cast(torch.Tensor, term._scale)
            )
            bindings.action_offset_tensors[aname] = (
                term._offset
                if isinstance(term._offset, torch.Tensor)
                else torch.full((1, adim), float(term._offset), dtype=torch.float32, device=device)
            )
            bindings.action_clip_tensors[aname] = term._clip
            bindings.action_target_indices[aname] = term._target_index
        else:
            action_irs.append(
                ActionTermIR(
                    name=aname,
                    kind="opaque",
                    entity_name=term.cfg.entity_name,
                    action_offset=act_offset,
                    action_dim=adim,
                    full_width_natural=False,
                    target_ids=(),
                    scale_is_scalar=True,
                    scale_scalar=1.0,
                    use_default_offset=False,
                    has_clip=False,
                    has_delay=getattr(term, "_delay_buffer", None) is not None,
                )
            )
            opaque_nodes.append(
                OpaqueFallbackNode(
                    stage=StageKind.PRE_STEP_ACTION,
                    manager="action_manager",
                    term_name=aname,
                    reason=f"unsupported action term {type(term).__name__}",
                )
            )
        act_offset += adim

    # --- 3. Terminations ---
    term_irs: list[TerminationTermIR] = []
    for tname in env.termination_manager.active_terms:
        tcfg = env.termination_manager.get_term_cfg(tname)
        fn = tcfg.func
        is_to = bool(tcfg.time_out)
        if fn is mdp.time_out:
            term_irs.append(TerminationTermIR(name=tname, kind="time_out", is_timeout=is_to))
        elif fn is mt_terms.motion_clip_end:
            term_irs.append(
                TerminationTermIR(
                    name=tname,
                    kind="motion_clip_end",
                    is_timeout=is_to,
                    params={"command_name": tcfg.params["command_name"]},
                )
            )
        elif isinstance(fn, mt_terms.BadAnchorPosZOnly):
            term_irs.append(
                TerminationTermIR(
                    name=tname,
                    kind="bad_anchor_pos_z",
                    is_timeout=is_to,
                    params={"threshold": float(tcfg.params["threshold"])},
                )
            )
        elif fn is mt_terms.bad_anchor_ori:
            term_irs.append(
                TerminationTermIR(
                    name=tname,
                    kind="bad_anchor_ori",
                    is_timeout=is_to,
                    params={"threshold": float(tcfg.params["threshold"])},
                )
            )
        elif isinstance(fn, mt_terms.BadMotionBodyPosZOnly):
            subset = _subset_tuple(fn._body_ids, len(tracked_body_names))
            term_irs.append(
                TerminationTermIR(
                    name=tname,
                    kind="bad_motion_body_pos_z",
                    is_timeout=is_to,
                    params={"threshold": float(tcfg.params["threshold"])},
                    body_subset=subset,
                )
            )
        elif isinstance(fn, g1_terms.g1_tilt_exceeded):
            sidx = sensor_index_map.get("torso_upvector", -1)
            term_irs.append(
                TerminationTermIR(
                    name=tname,
                    kind="g1_tilt_exceeded",
                    is_timeout=is_to,
                    params={"max_tilt_rad": float(fn._max_tilt_rad)},
                    sensor_index=sidx,
                )
            )
        elif isinstance(fn, g1_terms.g1_base_height_below_minimum):
            root_name = robot.root_body_name
            root_idx = (
                tracked_body_names.index(root_name)
                if root_name and root_name in tracked_body_names
                else None
            )
            if root_idx == 0 and motion_ref is None:
                term_irs.append(
                    TerminationTermIR(
                        name=tname,
                        kind="g1_base_height_below_min",
                        is_timeout=is_to,
                        params={"minimum_height": float(fn._minimum_height)},
                        body_subset=(0,),
                    )
                )
            else:
                term_irs.append(
                    TerminationTermIR(
                        name=tname,
                        kind="opaque",
                        is_timeout=is_to,
                        opaque_term_name=tname,
                    )
                )
                opaque_nodes.append(
                    OpaqueFallbackNode(
                        stage=StageKind.POST_STEP_EVAL,
                        manager="termination_manager",
                        term_name=tname,
                        reason=(
                            "g1_base_height_below_minimum requires tracked body 0 to be root "
                            f"body {root_name!r} with motion_ref=None "
                            f"(root_idx={root_idx}, has_motion_ref={motion_ref is not None})"
                        ),
                    )
                )
        else:
            term_irs.append(
                TerminationTermIR(
                    name=tname,
                    kind="opaque",
                    is_timeout=is_to,
                    opaque_term_name=tname,
                )
            )
            opaque_nodes.append(
                OpaqueFallbackNode(
                    stage=StageKind.POST_STEP_EVAL,
                    manager="termination_manager",
                    term_name=tname,
                    reason=f"unsupported termination term {fn!r}",
                )
            )

    # --- 4. Rewards ---
    gait_phase_ir: GaitPhaseRead | None = None
    reward_irs: list[RewardTermIR] = []
    reward_weights_list: list[float] = []
    for ridx, rname in enumerate(env.reward_manager.active_terms):
        rcfg = env.reward_manager.get_term_cfg(rname)
        fn = rcfg.func
        weight = float(rcfg.weight)
        reward_weights_list.append(weight)
        if fn is mt_terms.motion_global_anchor_position_error_exp:
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_global_anchor_pos_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                )
            )
        elif fn is mt_terms.motion_global_anchor_orientation_error_exp:
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_global_anchor_ori_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                )
            )
        elif isinstance(fn, mt_terms.MotionRelativeBodyPositionErrorExp):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_rel_body_pos_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                    body_subset=_subset_tuple(fn._body_ids, len(tracked_body_names)),
                )
            )
        elif isinstance(fn, mt_terms.MotionRelativeBodyOrientationErrorExp):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_rel_body_ori_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                    body_subset=_subset_tuple(fn._body_ids, len(tracked_body_names)),
                )
            )
        elif isinstance(fn, mt_terms.MotionGlobalBodyLinearVelocityErrorExp):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_global_body_lin_vel_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                    body_subset=_subset_tuple(fn._body_ids, len(tracked_body_names)),
                )
            )
        elif isinstance(fn, mt_terms.MotionGlobalBodyAngularVelocityErrorExp):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_global_body_ang_vel_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                    body_subset=_subset_tuple(fn._body_ids, len(tracked_body_names)),
                )
            )
        elif fn is mt_terms.motion_joint_position_error_exp:
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_joint_pos_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                )
            )
        elif fn is mt_terms.motion_joint_velocity_error_exp:
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_joint_vel_exp",
                    weight=weight,
                    params={"std": float(rcfg.params["std"])},
                )
            )
        elif fn is mdp.action_rate_l2:
            reward_irs.append(
                RewardTermIR(name=rname, term_index=ridx, kind="action_rate_l2", weight=weight)
            )
        elif fn is mdp.action_acc_l2:
            reward_irs.append(
                RewardTermIR(name=rname, term_index=ridx, kind="action_acc_l2", weight=weight)
            )
        elif fn is mt_terms.joint_pos_limits:
            acfg = rcfg.params.get("asset_cfg")
            jsub = (
                None
                if acfg is None or isinstance(acfg.joint_ids, slice)
                else _subset_tuple(acfg.joint_ids, num_joints)
            )
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="motion_joint_pos_limits",
                    weight=weight,
                    joint_subset=jsub,
                )
            )
        elif fn is mdp.joint_pos_limits:
            acfg = rcfg.params.get("asset_cfg")
            jsub = (
                None
                if acfg is None or isinstance(acfg.joint_ids, slice)
                else _subset_tuple(acfg.joint_ids, num_joints)
            )
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="joint_pos_limits",
                    weight=weight,
                    joint_subset=jsub,
                )
            )
        elif fn is mdp.joint_vel_l2:
            acfg = rcfg.params.get("asset_cfg")
            jsub = (
                None
                if acfg is None or isinstance(acfg.joint_ids, slice)
                else _subset_tuple(acfg.joint_ids, num_joints)
            )
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="joint_vel_l2",
                    weight=weight,
                    joint_subset=jsub,
                )
            )
        elif isinstance(fn, mt_terms.UndesiredBodyContacts):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="undesired_body_contacts",
                    weight=weight,
                    params={"threshold": float(rcfg.params["threshold"])},
                    body_subset=_subset_tuple(fn._body_ids, len(tracked_body_names)),
                )
            )
        elif isinstance(fn, loco_sensor.track_lin_vel):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="track_lin_vel_sensor",
                    weight=weight,
                    params={"sigma": float(fn._sigma), "command_name": fn._command_name},
                    sensor_indices=(sensor_index_map[fn._sensor_name],),
                )
            )
        elif isinstance(fn, loco_sensor.track_ang_vel):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="track_ang_vel_sensor",
                    weight=weight,
                    params={"sigma": float(fn._sigma), "command_name": fn._command_name},
                    sensor_indices=(sensor_index_map[fn._sensor_name],),
                )
            )
        elif isinstance(fn, loco_sensor.ang_vel_xy):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="ang_vel_xy_sensor",
                    weight=weight,
                    sensor_indices=(sensor_index_map[fn._sensor_name],),
                )
            )
        elif isinstance(fn, loco_sensor.lin_vel_z):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="lin_vel_z_sensor",
                    weight=weight,
                    sensor_indices=(sensor_index_map[fn._sensor_name],),
                )
            )
        elif isinstance(fn, loco_sensor.orientation):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="orientation_sensor",
                    weight=weight,
                    sensor_indices=(sensor_index_map[fn._sensor_name],),
                )
            )
        elif isinstance(fn, loco_common.base_height_l2):
            root_name = robot.root_body_name
            root_idx = (
                tracked_body_names.index(root_name)
                if root_name and root_name in tracked_body_names
                else None
            )
            if root_idx == 0 and motion_ref is None:
                reward_irs.append(
                    RewardTermIR(
                        name=rname,
                        term_index=ridx,
                        kind="base_height_l2",
                        weight=weight,
                        params={"target_height": float(fn._target_height)},
                    )
                )
            else:
                reward_irs.append(
                    RewardTermIR(
                        name=rname,
                        term_index=ridx,
                        kind="opaque",
                        weight=weight,
                        opaque_term_name=rname,
                    )
                )
                opaque_nodes.append(
                    OpaqueFallbackNode(
                        stage=StageKind.POST_STEP_EVAL,
                        manager="reward_manager",
                        term_name=rname,
                        reason=(
                            "base_height_l2 requires tracked body 0 to be root body "
                            f"{root_name!r} with motion_ref=None "
                            f"(root_idx={root_idx}, has_motion_ref={motion_ref is not None})"
                        ),
                    )
                )
        elif isinstance(fn, g1_terms.weighted_pose):
            bindings.reward_aux_tensors[rname] = fn._weights.to(device=device, dtype=torch.float32)
            jsub = (
                None
                if isinstance(fn._joint_ids, slice)
                else _subset_tuple(fn._joint_ids, num_joints)
            )
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="weighted_pose",
                    weight=weight,
                    joint_subset=jsub,
                )
            )
        elif isinstance(fn, g1_terms.penalty_feet_ori):
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="penalty_feet_ori",
                    weight=weight,
                    sensor_indices=(
                        sensor_index_map["left_foot_quat"],
                        sensor_index_map["right_foot_quat"],
                    ),
                )
            )
        elif isinstance(fn, g1_terms.feet_phase):
            ctx = fn._context
            bindings.gait_context = ctx
            gait_phase_ir = GaitPhaseRead(
                frequency=float(ctx.frequency),
                delta=float(ctx.delta),
                init_mode=str(ctx.init_mode),
            )
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="feet_phase",
                    weight=weight,
                    params={
                        "swing_height": float(fn._swing_height),
                        "sigma": float(fn._tracking_sigma),
                        "min_forward_speed": float(fn._min_forward_speed),
                    },
                    sensor_indices=(
                        sensor_index_map["left_foot_pos"],
                        sensor_index_map["right_foot_pos"],
                        sensor_index_map["pelvis_local_linvel"],
                    ),
                )
            )
        elif fn is loco_common.alive:
            reward_irs.append(
                RewardTermIR(name=rname, term_index=ridx, kind="alive", weight=weight)
            )
        elif fn is mdp.is_alive:
            reward_irs.append(
                RewardTermIR(name=rname, term_index=ridx, kind="is_alive", weight=weight)
            )
        elif fn is mdp.is_terminated:
            reward_irs.append(
                RewardTermIR(name=rname, term_index=ridx, kind="is_terminated", weight=weight)
            )
        else:
            reward_irs.append(
                RewardTermIR(
                    name=rname,
                    term_index=ridx,
                    kind="opaque",
                    weight=weight,
                    opaque_term_name=rname,
                )
            )
            opaque_nodes.append(
                OpaqueFallbackNode(
                    stage=StageKind.POST_STEP_EVAL,
                    manager="reward_manager",
                    term_name=rname,
                    reason=f"unsupported reward term {fn!r}",
                )
            )

    if hasattr(env.reward_manager, "weight_tensor"):
        bindings.reward_weights_tensor = env.reward_manager.weight_tensor
    else:
        bindings.reward_weights_tensor = torch.tensor(
            reward_weights_list, dtype=torch.float32, device=device
        )

    # --- 5. Observations ---
    published_groups = env._published_observation_groups()
    obs_group_irs: list[ObsGroupIR] = []
    next_prng_channel = 1024  # Reserve [0, 1024) for reset noise channels

    for output_key, group_name in published_groups.items():
        gcfg = env.observation_manager.cfg[group_name]
        assert gcfg is not None
        term_names = env.observation_manager.active_terms[group_name]
        term_dims = env.observation_manager.group_obs_term_dim[group_name]
        obs_term_irs: list[ObsTermIR] = []
        col_offset = 0

        for tname, tdim in zip(term_names, term_dims, strict=True):
            otcfg = env.observation_manager.get_term_cfg(group_name, tname)
            width = int(math.prod(tdim))
            has_temporal = otcfg.delay_max_lag > 0 or otcfg.history_length > 0
            fn = otcfg.func

            scale_scalar: float | None = None
            has_scale_tensor = False
            if otcfg.scale is not None:
                if isinstance(otcfg.scale, (int, float)):
                    scale_scalar = float(otcfg.scale)
                else:
                    has_scale_tensor = True
                    bindings.obs_scale_tensors[(group_name, tname)] = (
                        env.observation_manager._scale_tensors[id(otcfg)][0]
                    )

            noise_spec, next_prng_channel, noise_unsupported = _extract_noise_spec(
                otcfg,
                enable_corruption=bool(gcfg.enable_corruption),
                enable_noise=enable_noise,
                width=width,
                next_channel=next_prng_channel,
            )
            clip_bounds = (
                None if otcfg.clip is None else (float(otcfg.clip[0]), float(otcfg.clip[1]))
            )

            kind: Any = "opaque"
            cse_key = f"opaque:{group_name}/{tname}"
            sidx = -1
            cname_param: str | None = None
            opaque_reason = f"unsupported or temporal observation term {fn!r}"

            root_is_body0 = bool(
                robot.root_body_name
                and tracked_body_names
                and tracked_body_names[0] == robot.root_body_name
            )

            if noise_unsupported:
                opaque_reason = f"unsupported vector or custom noise config {otcfg.noise!r}"
            elif not has_temporal:
                if fn is mdp.generated_commands:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "generated_commands"
                    cse_key = f"cmd:{cname_param}"
                elif fn is mt_terms.motion_anchor_pos_b:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "motion_anchor_pos_b"
                    cse_key = f"motion_anchor_pos_b:{cname_param}"
                elif fn is mt_terms.motion_anchor_ori_b:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "motion_anchor_ori_b"
                    cse_key = f"motion_anchor_ori_b:{cname_param}"
                elif fn is mt_terms.robot_body_pos_b:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "robot_body_pos_b"
                    cse_key = f"robot_body_pos_b:{cname_param}"
                elif fn is mt_terms.robot_body_ori_b:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "robot_body_ori_b"
                    cse_key = f"robot_body_ori_b:{cname_param}"
                elif isinstance(fn, builtin_sensor):
                    sname = fn._sensor_name
                    sidx = sensor_index_map[sname]
                    kind = "builtin_sensor"
                    cse_key = f"sensor:{sname}"
                elif isinstance(fn, projected_gravity_from_sensor):
                    sname = fn._sensor_name
                    sidx = sensor_index_map[sname]
                    kind = "projected_gravity_from_sensor"
                    cse_key = f"neg_sensor:{sname}"
                elif fn is mt_terms.motion_joint_pos_rel:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "motion_joint_pos_rel"
                    cse_key = f"motion_joint_pos_rel:{cname_param}"
                elif fn is mt_terms.motion_joint_pos_rel_biased:
                    cname_param = str(otcfg.params["command_name"])
                    kind = "motion_joint_pos_rel_biased"
                    cse_key = f"motion_joint_pos_rel_biased:{cname_param}"
                elif fn is mdp.joint_pos_rel:
                    if _obs_uses_all_robot_joints(otcfg, num_joints):
                        kind = "joint_pos_rel"
                        cse_key = "joint_pos_rel"
                    else:
                        opaque_reason = f"joint_pos_rel uses non-default asset_cfg {otcfg.params!r}"
                elif fn is mdp.joint_vel_rel:
                    if _obs_uses_all_robot_joints(otcfg, num_joints):
                        kind = "joint_vel_rel"
                        cse_key = "joint_vel_rel"
                    else:
                        opaque_reason = f"joint_vel_rel uses non-default asset_cfg {otcfg.params!r}"
                elif fn is mdp.last_action:
                    act_name = otcfg.params.get("action_name")
                    if act_name is None or (
                        len(env.action_manager.active_terms) == 1
                        and env.action_manager.active_terms[0] == act_name
                    ):
                        kind = "last_action"
                        cse_key = "last_action"
                    else:
                        opaque_reason = (
                            f"last_action specifies non-full-width action_name={act_name!r}"
                        )
                elif isinstance(fn, g1_terms.G1GaitPhase):
                    ctx = fn._context
                    bindings.gait_context = ctx
                    gait_phase_ir = GaitPhaseRead(
                        frequency=float(ctx.frequency),
                        delta=float(ctx.delta),
                        init_mode=str(ctx.init_mode),
                    )
                    kind = "g1_gait_phase"
                    cse_key = "g1_gait_phase"
                elif fn is mdp.base_lin_vel:
                    if _obs_uses_default_robot_entity(otcfg) and root_is_body0:
                        kind = "base_lin_vel"
                        cse_key = "base_lin_vel"
                    else:
                        opaque_reason = "base_lin_vel requires default robot root at body 0"
                elif fn is mdp.base_ang_vel:
                    if _obs_uses_default_robot_entity(otcfg) and root_is_body0:
                        kind = "base_ang_vel"
                        cse_key = "base_ang_vel"
                    else:
                        opaque_reason = "base_ang_vel requires default robot root at body 0"
                elif fn is mdp.projected_gravity:
                    if _obs_uses_default_robot_entity(otcfg) and root_is_body0:
                        kind = "projected_gravity"
                        cse_key = "projected_gravity"
                    else:
                        opaque_reason = "projected_gravity requires default robot root at body 0"

            if kind == "opaque":
                opaque_nodes.append(
                    OpaqueFallbackNode(
                        stage=StageKind.POST_STEP_EVAL,
                        manager=f"observation_manager.{group_name}",
                        term_name=tname,
                        reason=opaque_reason,
                    )
                )

            obs_term_irs.append(
                ObsTermIR(
                    group_name=group_name,
                    term_name=tname,
                    kind=kind,
                    offset=col_offset,
                    width=width,
                    cse_key=cse_key,
                    sensor_index=sidx,
                    command_name=cname_param,
                    noise=noise_spec,
                    clip=clip_bounds,
                    scale_scalar=scale_scalar,
                    has_scale_tensor=has_scale_tensor,
                    has_temporal=has_temporal,
                    opaque_term_name=tname if kind == "opaque" else None,
                )
            )
            col_offset += width

        obs_group_irs.append(
            ObsGroupIR(
                output_key=output_key,
                group_name=group_name,
                total_dim=col_offset,
                enable_corruption=bool(gcfg.enable_corruption),
                terms=tuple(obs_term_irs),
            )
        )

    actor_dim = int(env.obs_groups_spec["obs"])
    has_separate_critic = "critic" in env.obs_groups_spec
    critic_dim = int(env.obs_groups_spec["critic"]) if has_separate_critic else actor_dim
    has_dynamic_weights = bool(env.curriculum_manager.active_terms)
    has_runtime_events = bool(
        "step" in env.event_manager.available_modes
        or "interval" in env.event_manager.available_modes
    )

    task_sig = f"{type(env).__name__}:{env.backend.backend_type}:a{actor_dim}:c{critic_dim}"
    ir = TaskIR(
        task_signature=task_sig,
        num_envs=num_envs,
        sim_dt=float(env.physics_dt),
        step_dt=float(env.step_dt),
        sim_substeps=int(env.cfg.sim_substeps),
        max_episode_length=int(env.max_episode_length),
        is_finite_horizon=bool(getattr(env.cfg, "is_finite_horizon", False)),
        scale_rewards_by_dt=bool(getattr(env.cfg, "scale_rewards_by_dt", True)),
        total_action_dim=int(env.action_manager.total_action_dim),
        num_actuators=int(env.backend.num_actuators),
        actor_obs_dim=actor_dim,
        critic_obs_dim=critic_dim,
        has_separate_critic=has_separate_critic,
        has_dynamic_reward_weights=has_dynamic_weights,
        has_runtime_events=has_runtime_events,
        sim_state=sim_state,
        motion_ref=motion_ref,
        velocity_cmd=velocity_cmd_ir,
        gait_phase=gait_phase_ir,
        actions=tuple(action_irs),
        terminations=tuple(term_irs),
        rewards=tuple(reward_irs),
        obs_groups=tuple(obs_group_irs),
        opaque_nodes=tuple(opaque_nodes),
        lazy_metrics=lazy_metrics,
        prng_channels_used=next_prng_channel,
    )
    return ir, bindings


__all__ = ["CompiledBindings", "trace_custom_torch_term", "trace_task_ir"]
