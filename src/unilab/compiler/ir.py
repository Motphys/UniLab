"""Typed Intermediate Representation (``TaskIR``) for UniLab's MDP compiler.

``TaskIR`` captures the complete Manager-Based RL step as an explicit,
multi-stage SSA DAG with typed tensor specs, simulation state reads, motion
reference bindings, counter-based PRNG specs, optimization metadata (CSE/GVN,
DCE, scratch arena), and graceful ``OpaqueFallbackNode`` escape hatches for
any non-traceable term.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal


class StageKind(str, Enum):
    """Execution stage within one compiled environment step."""

    PRE_STEP_ACTION = "PRE_STEP_ACTION"
    POST_STEP_EVAL = "POST_STEP_EVAL"
    POST_RESET_REFRESH = "POST_RESET_REFRESH"


@dataclass(frozen=True)
class TensorSpec:
    """Typed descriptor for a persistent or intermediate tensor buffer."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"
    role: Literal["input", "output", "state", "const", "scratch"] = "state"


@dataclass(frozen=True)
class SimStateRead:
    """Static layout of simulation state reads consumed across stages."""

    entity_name: str
    num_joints: int
    qpos_start: int | None  # Non-None when joint qpos columns are contiguous
    qpos_indices: tuple[int, ...]
    qvel_start: int | None  # Non-None when joint qvel columns are contiguous
    qvel_indices: tuple[int, ...]
    tracked_body_names: tuple[str, ...]
    tracked_body_ids: tuple[int, ...]  # Model body IDs in MuJoCo/MJWarp world-inclusive order
    sensor_names: tuple[str, ...]
    sensor_widths: tuple[int, ...]
    use_direct_kinematics: bool = False
    direct_kinematics_has_direct_vel: bool = False


@dataclass(frozen=True)
class MotionRefRead:
    """Static metadata for a ``MotionCommand`` binding."""

    command_name: str
    entity_name: str
    num_bodies: int
    num_joints: int
    anchor_body_idx: int
    body_names: tuple[str, ...]
    sampling_mode: str
    truncate_on_clip_end: bool
    has_joint_default_bias: bool
    pose_range_min: tuple[float, ...]
    pose_range_max: tuple[float, ...]
    velocity_range_min: tuple[float, ...]
    velocity_range_max: tuple[float, ...]
    joint_pos_range: tuple[float, float]
    joint_default_position_range: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class VelocityCommandRead:
    """Static metadata for a ``UniformVelocityCommand`` / ``G1VelocityCommand`` binding."""

    command_name: str
    entity_name: str
    planar_dead_zone: float


@dataclass(frozen=True)
class GaitPhaseRead:
    """Static metadata for a shared ``G1GaitPhase`` binding."""

    frequency: float
    delta: float
    init_mode: str


@dataclass(frozen=True)
class CounterRngSpec:
    """Stateless counter-PRNG specification for one noise or randomization site."""

    channel_offset: int
    dist: Literal["uniform", "gaussian", "none"] = "none"
    param0: float = 0.0  # n_min or mean
    param1: float = 0.0  # n_max or std
    operation: Literal["add", "scale", "abs"] = "add"


@dataclass(frozen=True)
class ActionTermIR:
    """Compiled descriptor for one action term."""

    name: str
    kind: Literal["joint_position", "motion_joint_position", "opaque"]
    entity_name: str
    action_offset: int
    action_dim: int
    full_width_natural: bool
    target_ids: tuple[int, ...]
    scale_is_scalar: bool
    scale_scalar: float
    use_default_offset: bool
    has_clip: bool
    simulate_action_latency: bool = False
    command_name: str | None = None
    has_joint_default_bias: bool = False
    has_delay: bool = False
    opaque_callable: Callable[[], None] | None = None


@dataclass(frozen=True)
class TerminationTermIR:
    """Compiled descriptor for one termination or timeout term."""

    name: str
    kind: Literal[
        "time_out",
        "motion_clip_end",
        "bad_anchor_pos_z",
        "bad_anchor_ori",
        "bad_motion_body_pos_z",
        "g1_tilt_exceeded",
        "g1_base_height_below_min",
        "bad_orientation",
        "root_height_below_min",
        "opaque",
    ]
    is_timeout: bool
    params: dict[str, Any] = field(default_factory=dict)
    body_subset: tuple[int, ...] = ()
    sensor_index: int = -1
    opaque_term_name: str | None = None


@dataclass(frozen=True)
class RewardTermIR:
    """Compiled descriptor for one reward term."""

    name: str
    term_index: int
    kind: Literal[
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
        "opaque",
    ]
    weight: float
    pruned: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    body_subset: tuple[int, ...] = ()
    joint_subset: tuple[int, ...] | None = None
    sensor_indices: tuple[int, ...] = ()
    opaque_term_name: str | None = None


@dataclass(frozen=True)
class ObsTermIR:
    """Compiled descriptor for one observation term inside a group."""

    group_name: str
    term_name: str
    kind: Literal[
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
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "opaque",
    ]
    offset: int
    width: int
    cse_key: str
    sensor_index: int = -1
    command_name: str | None = None
    noise: CounterRngSpec = field(default_factory=lambda: CounterRngSpec(channel_offset=0))
    clip: tuple[float, float] | None = None
    scale_scalar: float | None = None
    has_scale_tensor: bool = False
    has_temporal: bool = False
    opaque_term_name: str | None = None


@dataclass(frozen=True)
class ObsGroupIR:
    """Compiled descriptor for one published observation group (actor or critic)."""

    output_key: str  # "obs" or "critic"
    group_name: str
    total_dim: int
    enable_corruption: bool
    terms: tuple[ObsTermIR, ...]


@dataclass(frozen=True)
class OpaqueFallbackNode:
    """Escape hatch executing an untraceable term on the eager Torch path."""

    stage: StageKind
    manager: str
    term_name: str
    reason: str


@dataclass(frozen=True)
class CSEPlan:
    """Cross-manager Global Value Numbering / Common Subexpression plan."""

    shared_obs_keys: tuple[str, ...]
    needs_joint_pos: bool
    needs_joint_vel: bool
    needs_body_kinematics: bool
    needs_motion_relative: bool
    needs_gait_phase: bool
    sensor_consumers: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ScratchArenaSpec:
    """Static fixed-address intermediate scratch allocations."""

    tensors: tuple[TensorSpec, ...]


@dataclass
class TaskIR:
    """Complete multi-stage Intermediate Representation of one compiled RL task."""

    task_signature: str
    num_envs: int
    sim_dt: float
    step_dt: float
    sim_substeps: int
    max_episode_length: int
    is_finite_horizon: bool
    scale_rewards_by_dt: bool
    total_action_dim: int
    num_actuators: int
    actor_obs_dim: int
    critic_obs_dim: int
    has_separate_critic: bool
    has_dynamic_reward_weights: bool
    has_runtime_events: bool
    sim_state: SimStateRead
    motion_ref: MotionRefRead | None = None
    velocity_cmd: VelocityCommandRead | None = None
    gait_phase: GaitPhaseRead | None = None
    actions: tuple[ActionTermIR, ...] = ()
    terminations: tuple[TerminationTermIR, ...] = ()
    rewards: tuple[RewardTermIR, ...] = ()
    obs_groups: tuple[ObsGroupIR, ...] = ()
    opaque_nodes: tuple[OpaqueFallbackNode, ...] = ()
    cse_plan: CSEPlan | None = None
    scratch_arena: ScratchArenaSpec | None = None
    pruned_rewards: tuple[str, ...] = ()
    pruned_events: tuple[str, ...] = ()
    lazy_metrics: bool = True
    single_pass_masked_reset: bool = True
    prng_channels_used: int = 0

    def active_rewards(self) -> tuple[RewardTermIR, ...]:
        """Return reward terms surviving dead-code elimination."""
        return tuple(r for r in self.rewards if not r.pruned)

    def has_opaque_in_stage(self, stage: StageKind) -> bool:
        """Return whether any opaque fallback node lives in ``stage``."""
        return any(node.stage is stage for node in self.opaque_nodes)

    def content_hash(self) -> str:
        """Return a deterministic SHA-256 hex digest for disk kernel caching.

        Intentionally excludes ``num_envs`` because all emitted Triton, Warp,
        and CUDA kernels take ``N`` dynamically at launch, allowing runs with
        different batch sizes to share the same compiled disk cache safely.
        """
        payload = {
            "task_signature": self.task_signature,
            "step_dt": self.step_dt,
            "max_episode_length": self.max_episode_length,
            "is_finite_horizon": self.is_finite_horizon,
            "scale_rewards_by_dt": self.scale_rewards_by_dt,
            "total_action_dim": self.total_action_dim,
            "num_actuators": self.num_actuators,
            "actor_obs_dim": self.actor_obs_dim,
            "critic_obs_dim": self.critic_obs_dim,
            "has_separate_critic": self.has_separate_critic,
            "has_dynamic_reward_weights": self.has_dynamic_reward_weights,
            "has_runtime_events": self.has_runtime_events,
            "single_pass_masked_reset": self.single_pass_masked_reset,
            "sim_state": {
                "num_joints": self.sim_state.num_joints,
                "qpos_start": self.sim_state.qpos_start,
                "qpos_indices": self.sim_state.qpos_indices,
                "qvel_start": self.sim_state.qvel_start,
                "qvel_indices": self.sim_state.qvel_indices,
                "tracked_body_names": self.sim_state.tracked_body_names,
                "tracked_body_ids": self.sim_state.tracked_body_ids,
                "sensor_names": self.sim_state.sensor_names,
                "sensor_widths": self.sim_state.sensor_widths,
                "use_direct_kinematics": self.sim_state.use_direct_kinematics,
                "direct_kinematics_has_direct_vel": (
                    self.sim_state.direct_kinematics_has_direct_vel
                ),
            },
            "motion_ref": (
                None
                if self.motion_ref is None
                else {
                    "num_bodies": self.motion_ref.num_bodies,
                    "num_joints": self.motion_ref.num_joints,
                    "anchor_body_idx": self.motion_ref.anchor_body_idx,
                    "sampling_mode": self.motion_ref.sampling_mode,
                    "has_joint_default_bias": self.motion_ref.has_joint_default_bias,
                    "truncate_on_clip_end": self.motion_ref.truncate_on_clip_end,
                    "pose_range_min": self.motion_ref.pose_range_min,
                    "pose_range_max": self.motion_ref.pose_range_max,
                    "velocity_range_min": self.motion_ref.velocity_range_min,
                    "velocity_range_max": self.motion_ref.velocity_range_max,
                    "joint_pos_range": self.motion_ref.joint_pos_range,
                    "joint_default_position_range": self.motion_ref.joint_default_position_range,
                }
            ),
            "velocity_cmd": (
                None
                if self.velocity_cmd is None
                else {
                    "command_name": self.velocity_cmd.command_name,
                    "entity_name": self.velocity_cmd.entity_name,
                    "planar_dead_zone": self.velocity_cmd.planar_dead_zone,
                }
            ),
            "gait_phase": (
                None
                if self.gait_phase is None
                else {
                    "frequency": self.gait_phase.frequency,
                    "delta": self.gait_phase.delta,
                    "init_mode": self.gait_phase.init_mode,
                }
            ),
            "actions": [
                (
                    a.kind,
                    a.action_offset,
                    a.action_dim,
                    a.full_width_natural,
                    a.target_ids,
                    a.scale_is_scalar,
                    a.scale_scalar,
                    a.use_default_offset,
                    a.has_clip,
                    a.simulate_action_latency,
                    a.has_joint_default_bias,
                )
                for a in self.actions
            ],
            "terminations": [
                (t.kind, t.is_timeout, t.body_subset, t.sensor_index, sorted(t.params.items()))
                for t in self.terminations
            ],
            "rewards": [
                (
                    r.kind,
                    r.weight,
                    r.pruned,
                    r.body_subset,
                    r.joint_subset,
                    r.sensor_indices,
                    sorted(r.params.items()),
                )
                for r in self.rewards
            ],
            "obs_groups": [
                (
                    g.output_key,
                    g.total_dim,
                    g.enable_corruption,
                    [
                        (
                            t.kind,
                            t.offset,
                            t.width,
                            t.sensor_index,
                            t.command_name,
                            t.has_temporal,
                            t.opaque_term_name,
                            t.noise.channel_offset,
                            t.noise.dist,
                            t.noise.param0,
                            t.noise.param1,
                            t.noise.operation,
                            t.clip,
                            t.scale_scalar,
                            t.has_scale_tensor,
                        )
                        for t in g.terms
                    ],
                )
                for g in self.obs_groups
            ],
        }
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]


__all__ = [
    "ActionTermIR",
    "CSEPlan",
    "CounterRngSpec",
    "GaitPhaseRead",
    "MotionRefRead",
    "ObsGroupIR",
    "ObsTermIR",
    "OpaqueFallbackNode",
    "RewardTermIR",
    "ScratchArenaSpec",
    "SimStateRead",
    "StageKind",
    "TaskIR",
    "TensorSpec",
    "TerminationTermIR",
    "VelocityCommandRead",
]
