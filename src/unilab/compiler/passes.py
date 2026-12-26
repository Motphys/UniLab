"""Optimization passes over ``TaskIR``.

Passes run strictly on the cold path at compile time:
1. ``dead_code_elimination``: Prunes statically zero-weight reward terms,
   zero-range randomization events (e.g. ``joint_default_bias``), and redundant
   diagnostic metric computations.
2. ``common_subexpression_elimination``: Builds a cross-manager GVN/CSE plan
   sharing kinematics, joint slices, sensor reads, motion transforms, and
   identical actor/critic observation terms.
3. ``plan_masked_post_reset``: Enables single-pass pre-reset ``next_obs``
   emission coupled with early-exit masked ``POST_RESET_REFRESH``.
4. ``allocate_scratch_arena``: Declares static, fixed-address intermediate
   buffers shared across stages with zero per-step allocation.
"""

from __future__ import annotations

from dataclasses import replace

from unilab.compiler.ir import (
    CSEPlan,
    ScratchArenaSpec,
    TaskIR,
    TensorSpec,
)


def dead_code_elimination(ir: TaskIR) -> TaskIR:
    """Eliminate zero-weight rewards and zero-range reset events."""
    pruned_rewards: list[str] = []
    updated_rewards = []
    for reward in ir.rewards:
        # Only prune zero-weight rewards when no curriculum mutates weights dynamically.
        if reward.weight == 0.0 and not ir.has_dynamic_reward_weights:
            pruned_rewards.append(reward.name)
            updated_rewards.append(replace(reward, pruned=True))
        else:
            updated_rewards.append(reward)

    pruned_events: list[str] = []
    if ir.motion_ref is not None and not ir.motion_ref.has_joint_default_bias:
        pruned_events.append("motion.joint_default_bias")

    # Strip identity observation transforms (scale == 1.0)
    updated_groups = []
    for group in ir.obs_groups:
        new_terms = []
        for term in group.terms:
            if term.scale_scalar is not None and term.scale_scalar == 1.0:
                new_terms.append(replace(term, scale_scalar=None))
            else:
                new_terms.append(term)
        updated_groups.append(replace(group, terms=tuple(new_terms)))

    return replace(
        ir,
        rewards=tuple(updated_rewards),
        obs_groups=tuple(updated_groups),
        pruned_rewards=tuple(pruned_rewards),
        pruned_events=tuple(pruned_events),
    )


def common_subexpression_elimination(ir: TaskIR) -> TaskIR:
    """Analyze cross-manager GVN/CSE opportunities across all stages."""
    key_counts: dict[str, int] = {}
    for group in ir.obs_groups:
        for term in group.terms:
            if term.kind != "opaque":
                key_counts[term.cse_key] = key_counts.get(term.cse_key, 0) + 1
    shared_obs_keys = tuple(sorted(k for k, count in key_counts.items() if count > 1))

    active_rewards = ir.active_rewards()
    obs_kinds = {t.kind for g in ir.obs_groups for t in g.terms}
    rew_kinds = {r.kind for r in active_rewards}
    term_kinds = {t.kind for t in ir.terminations}

    needs_joint_pos = bool(
        obs_kinds & {"motion_joint_pos_rel", "motion_joint_pos_rel_biased", "joint_pos_rel"}
        or rew_kinds
        & {"motion_joint_pos_exp", "motion_joint_pos_limits", "joint_pos_limits", "weighted_pose"}
    )
    needs_joint_vel = bool(
        obs_kinds & {"joint_vel_rel"} or rew_kinds & {"motion_joint_vel_exp", "joint_vel_l2"}
    )
    needs_body_kinematics = bool(
        ir.motion_ref is not None
        or obs_kinds & {"base_lin_vel", "base_ang_vel", "projected_gravity"}
        or term_kinds & {"g1_base_height_below_min", "bad_orientation", "root_height_below_min"}
    )
    needs_motion_relative = ir.motion_ref is not None
    needs_gait_phase = ir.gait_phase is not None

    sensor_consumers: dict[str, list[str]] = {name: [] for name in ir.sim_state.sensor_names}
    for group in ir.obs_groups:
        for term in group.terms:
            if term.sensor_index >= 0:
                sname = ir.sim_state.sensor_names[term.sensor_index]
                sensor_consumers[sname].append(f"obs:{group.output_key}/{term.term_name}")
    for reward in active_rewards:
        for sidx in reward.sensor_indices:
            sname = ir.sim_state.sensor_names[sidx]
            sensor_consumers[sname].append(f"reward:{reward.name}")
    for term_t in ir.terminations:
        if term_t.sensor_index >= 0:
            sname = ir.sim_state.sensor_names[term_t.sensor_index]
            sensor_consumers[sname].append(f"term:{term_t.name}")

    plan = CSEPlan(
        shared_obs_keys=shared_obs_keys,
        needs_joint_pos=needs_joint_pos,
        needs_joint_vel=needs_joint_vel,
        needs_body_kinematics=needs_body_kinematics,
        needs_motion_relative=needs_motion_relative,
        needs_gait_phase=needs_gait_phase,
        sensor_consumers={k: tuple(v) for k, v in sensor_consumers.items() if v},
    )
    return replace(ir, cse_plan=plan)


def plan_masked_post_reset(ir: TaskIR) -> TaskIR:
    """Enable single-pass observation writing + early-exit masked post-reset."""
    has_temporal_obs = any(t.has_temporal for g in ir.obs_groups for t in g.terms)
    return replace(ir, single_pass_masked_reset=not has_temporal_obs)


def allocate_scratch_arena(ir: TaskIR) -> TaskIR:
    """Declare the static fixed-address scratch arena for all stages."""
    n = ir.num_envs
    specs: list[TensorSpec] = [
        TensorSpec("step_finite_ok", (1,), dtype="bool", role="scratch"),
    ]
    if ir.motion_ref is not None:
        b = ir.motion_ref.num_bodies
        specs.extend(
            [
                TensorSpec("body_pos_w", (n, b, 3), dtype="float32", role="scratch"),
                TensorSpec("body_quat_w", (n, b, 4), dtype="float32", role="scratch"),
                TensorSpec("body_lin_vel_w", (n, b, 3), dtype="float32", role="scratch"),
                TensorSpec("body_ang_vel_w", (n, b, 3), dtype="float32", role="scratch"),
            ]
        )
    return replace(ir, scratch_arena=ScratchArenaSpec(tensors=tuple(specs)))


def optimize_task_ir(ir: TaskIR) -> TaskIR:
    """Run all cold-path compiler optimization passes in canonical order."""
    ir = dead_code_elimination(ir)
    ir = common_subexpression_elimination(ir)
    ir = plan_masked_post_reset(ir)
    ir = allocate_scratch_arena(ir)
    return ir


__all__ = [
    "allocate_scratch_arena",
    "common_subexpression_elimination",
    "dead_code_elimination",
    "optimize_task_ir",
    "plan_masked_post_reset",
]
