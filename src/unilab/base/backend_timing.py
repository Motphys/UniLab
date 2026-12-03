"""Stable backend-facing reset and update-state timing schemas.

These keys are consumed by environment runtimes and benchmark tooling. They are
owned here rather than by a particular NumPy or Torch environment base so the
runtime migration cannot change the metric schema accidentally.

Selected-row resets publish one invocation. Fixed-shape masked resets drain
interval sums at the finite-validation poll: ``reset_done_count`` sums reset
rows, other ``*_count`` keys sum their per-invocation counts, and ``*_ms`` keys
sum phase elapsed time. Non-poll steps carry zero placeholders. At a poll, zero
means no accumulated work or no producer on that path; it is not a fabricated
measurement for an unsupported phase.
"""

from __future__ import annotations

RESET_DONE_DETAIL_TIMING_KEYS = (
    "reset_done_count",
    "reset_done_event_term_count",
    "reset_done_command_term_count",
    "reset_done_manager_reset_count",
    "reset_done_observation_term_count",
    "reset_done_sampler_dispatch_count",
    "reset_done_sampler_host_transfer_count",
    "reset_done_terminal_obs_ms",
    "reset_done_reset_call_ms",
    "reset_done_command_event_ms",
    "reset_done_manager_state_ms",
    "reset_done_state_publish_ms",
    "reset_done_selected_read_ms",
    "reset_done_read_drain_ms",
    "reset_done_command_metrics_ms",
    "reset_done_command_resample_ms",
    "reset_done_motion_sampler_ms",
    "reset_done_motion_sampler_dispatch_ms",
    "reset_done_motion_sampler_sync_ms",
    "reset_done_motion_packet_ms",
    "reset_done_motion_reset_rng_ms",
    "reset_done_motion_reset_values_ms",
    "reset_done_motion_reset_construction_ms",
    "reset_done_motion_reset_write_ms",
    "reset_done_motion_reset_publish_ms",
    "reset_done_reset_commit_ms",
    "reset_done_reset_validation_ms",
    "reset_done_command_refresh_ms",
    "reset_done_command_post_compute_ms",
    "reset_done_motion_robot_refresh_ms",
    "reset_done_motion_relative_refresh_ms",
    "reset_done_motion_post_compute_view_ms",
    "reset_done_motion_post_compute_kernel_ms",
    "reset_done_motion_post_compute_rebind_ms",
    "reset_done_observation_ms",
    "reset_done_observation_scatter_ms",
    "reset_done_obs_scatter_ms",
    "reset_done_info_scatter_ms",
    "reset_done_internal_gap_ms",
    "dr_reset_total_ms",
    "dr_reset_plan_ms",
    "dr_reset_payload_filter_ms",
    "dr_reset_set_state_ms",
    "dr_reset_build_observation_ms",
    "dr_reset_internal_gap_ms",
    "dr_reset_observation_getters_ms",
    "dr_reset_obs_get_motion_ms",
    "dr_reset_obs_get_local_linvel_ms",
    "dr_reset_obs_get_gyro_ms",
    "dr_reset_obs_get_gravity_ms",
    "dr_reset_obs_get_dof_pos_ms",
    "dr_reset_obs_get_dof_vel_ms",
    "dr_reset_obs_get_body_pose_ms",
    "dr_reset_observation_compute_obs_ms",
    "dr_reset_observation_internal_gap_ms",
    "set_state_mask_ms",
    "set_state_data_slice_ms",
    "set_state_data_reset_ms",
    "set_state_clear_forces_ms",
    "set_state_geom_overrides_ms",
    "set_state_reset_rand_ms",
    "set_state_set_dof_vel_ms",
    "set_state_set_dof_pos_ms",
    "set_state_actuator_ctrl_ms",
    "set_state_forward_kinematic_ms",
    "set_state_refresh_pose_cache_ms",
    "set_state_invalidate_velocity_ms",
    "set_state_qpos_convert_ms",
    "set_state_pool_reset_ms",
    "set_state_state_scatter_ms",
    "set_state_reset_upload_ms",
    "set_state_reset_forward_ms",
    "set_state_host_cache_refresh_ms",
    "set_state_internal_gap_ms",
    # mjwarp set_state_tensor (device-resident tensor reset) sub-timings. These
    # live only in this env-facing whitelist, not in
    # BACKEND_SET_STATE_DETAIL_TIMING_KEYS: that tuple is the host set_state
    # contract every backend must emit (0.0 when N/A), while these keys are
    # reported only by the mjwarp tensor path.
    "set_state_tensor_model_update_ms",
    "set_state_tensor_mask_ms",
    "set_state_tensor_commit_forward_ms",
    "set_state_tensor_host_cache_refresh_ms",
    "tensor_reset_packed_d2h_ms",
    "tensor_reset_packed_d2h_bytes",
    "tensor_reset_packed_d2h_count",
)

UPDATE_STATE_DETAIL_TIMING_KEYS = (
    "update_state_termination_term_dispatch_ms",
    "update_state_termination_aggregation_ms",
    "update_state_reward_term_dispatch_ms",
    "update_state_reward_aggregation_ms",
    "update_state_reward_finite_validation_ms",
    "update_state_reward_manager_residual_ms",
    "update_state_reward_motion_pack_call_ms",
    "update_state_reward_penalty_pack_call_ms",
    "update_state_observation_term_dispatch_ms",
    "update_state_observation_validation_ms",
    "update_state_observation_noise_ms",
    "update_state_observation_transform_ms",
    "update_state_observation_temporal_ms",
    "update_state_observation_concatenation_ms",
    "update_state_observation_boundary_ms",
    "update_state_observation_manager_residual_ms",
    "update_state_command_dt_validation_ms",
    "update_state_command_term_dispatch_ms",
    "update_state_command_validation_ms",
    "update_state_command_metrics_update_ms",
    "update_state_command_timer_ms",
    "update_state_command_update_dispatch_ms",
    "update_state_motion_failure_stats_ms",
    "update_state_motion_step_sampler_ms",
    "update_state_motion_refresh_current_ms",
)

BACKEND_SET_STATE_DETAIL_TIMING_KEYS = (
    "set_state_mask_ms",
    "set_state_data_slice_ms",
    "set_state_data_reset_ms",
    "set_state_clear_forces_ms",
    "set_state_geom_overrides_ms",
    "set_state_reset_rand_ms",
    "set_state_set_dof_vel_ms",
    "set_state_set_dof_pos_ms",
    "set_state_actuator_ctrl_ms",
    "set_state_forward_kinematic_ms",
    "set_state_refresh_pose_cache_ms",
    "set_state_invalidate_velocity_ms",
    "set_state_qpos_convert_ms",
    "set_state_pool_reset_ms",
    "set_state_state_scatter_ms",
    "set_state_reset_upload_ms",
    "set_state_reset_forward_ms",
    "set_state_host_cache_refresh_ms",
    "set_state_internal_gap_ms",
)

__all__ = [
    "BACKEND_SET_STATE_DETAIL_TIMING_KEYS",
    "RESET_DONE_DETAIL_TIMING_KEYS",
    "UPDATE_STATE_DETAIL_TIMING_KEYS",
]
