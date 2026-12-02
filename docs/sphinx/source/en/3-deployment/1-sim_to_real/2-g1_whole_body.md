# G1 Whole-Body Motion Tracking on Hardware

::::{admonition} Hardware target
:class: note
Unitree G1 humanoid (29-DoF variant). Joint order comes from the task owner's
scene (`src/unilab/assets/robots/g1/scene_flat.xml`, actuator order); verify
that order against your SDK motor indices before hardware bring-up.
::::

This guide covers the **observation and action contract** a G1 motion-tracking
policy expects on hardware. The repository does not ship a G1 deploy runtime —
you supply the hardware-side loop, and this page tells you what it must
reproduce.

## 0. Verify your sim-side checkpoint

```bash
# Replay the policy headlessly and produce a video.
uv run eval --algo ppo --task g1_motion_tracking --sim mujoco --load-run -1 \
  --render-mode record
```

What to look for in the video:

- The tracked bodies follow the reference motion without large discontinuities.
- Joint velocities and actions remain finite and within the expected range.
- Contact timing looks consistent with the reference motion.

If any of those is off, fix the sim-side checkpoint before hardware bring-up.

## 1. Export, then read the contract off the owner YAML

Export `policy.onnx` through the training playback path, using the same task
owner that produced the checkpoint:

```bash
uv run eval --algo ppo --task g1_motion_tracking --sim mujoco --load-run -1
```

The current 29-DoF G1 motion-tracking owners have a 160-dimensional actor
input. Read the width from the composed config and ONNX graph rather than
treating this number as a permanent constant. For a flat group, each term
contributes its current dimension, multiplied by `history_length` only when
flattened history is configured; a term set to `null` is dropped. The current
G1 motion owners declare no observation history.

## 2. Observation contract

For the retained owners, `env.policy_observation_group` is `actor`, and
`env.observations.actor.terms` declares this order:

```{list-table}
:header-rows: 1
:widths: 30 15 55

* - Term
  - Dim
  - Source on hardware
* - `command`
  - 58
  - current reference joint positions (29, rad), then velocities (29, rad/s)
* - `motion_anchor_pos_b`
  - 3
  - motion-anchor relative position term, m
* - `motion_anchor_ori_b`
  - 6
  - six-component relative orientation of the motion anchor
* - `base_lin_vel`
  - 3
  - pelvis-frame linear velocity estimate, m/s
* - `base_ang_vel`
  - 3
  - IMU gyro (`params.sensor_name: torso_gyro`), rad/s
* - `joint_pos`
  - 29
  - measured position relative to the scene default and `joint_default_bias`, rad; SAC/FlashSAC also add encoder bias
* - `joint_vel`
  - 29
  - measured joint velocity, rad/s
* - `actions`
  - 29
  - previous raw actor output
```

These are single-frame terms in the current owners. If a custom owner adds
per-term history, `ObservationManager` flattens each term **oldest-first** and
concatenates terms in declaration order
(`tests/managers/test_observation_buffers_noise.py`). Reproduce any scaling and
history exactly; the critic-only body terms are not actor inputs.

## 3. Actuator interface

The base mapping is `action * scale + default_joint_pos`. For
`MotionJointPositionAction`, the applied target also adds the motion command's
`joint_default_bias` and subtracts encoder bias. Clamp the resulting target to
validated joint limits in the deploy controller before it reaches the motor
driver; UniLab does not perform that hardware-side clamp.

- `scale` is `env.actions.joint_pos.scale`. Current PPO/APPO motion owners use
  `0.25`; current SAC/FlashSAC motion owners use `2.0`. Other action terms may
  use a regex → value map resolved per actuator, so always reproduce the
  selected owner's resolved vector.
- `default_joint_pos` comes from `use_default_offset: true` and the `stand`
  keyframe. Do not drop the motion/encoder bias terms when the selected owner
  uses them.
- Joint limits and nominal position-actuator `kp` / `kv` come from the composed
  scene, including its robot XML includes. An enabled `env.events.pd_gains`
  term can change gains at reset.

Unless an action-delay setting is enabled, training applies the target directly
with no smoothing. Adding deploy-only smoothing or filtering changes the
closed-loop contract; reproduce it in simulation and revalidate before hardware
use.

## 4. Reference motion sync

`MotionCommand` reads the NPZ selected by
`env.commands.motion.params.motion_file` (currently
`motions/g1/dance1_subject2_part.npz` for the retained owners).
`unilab.tasks.motion_tracking.common.motion_loader` requires `fps`,
`joint_pos`, `joint_vel`, and body trajectory arrays. The command advances a
reference **frame index**, and its 58 values are that frame's joint positions
and velocities; there is no `(sin φ, cos φ)` motion-command input in this task.

The current owners use `env.ctrl_dt: 0.02` (20 ms, 50 Hz). A hardware runtime
must reproduce the selected reference-frame sequence and anchor observations
at the trained control timing. UniLab does not provide a deploy-side wall-clock
synchronizer, communications-recovery policy, or half-rate motion mapping;
those require a deploy-specific implementation and simulation revalidation.

## 5. Safety layer

Hardware-side: see {doc}`7-safety_layers` for the recommended checklist. The G1
specifics:

- Reject non-finite actions and shape mismatches before applying the action
  scale.
- Clamp generated targets to validated limits derived from the composed scene
  and the robot's hardware constraints.
- Keep watchdog, pose monitor, and operator-stop thresholds in the deploy
  controller and test them independently of the policy.

## 6. Closed-loop bring-up sequence

The following is a suggested deploy-side sequence, not a hardware-validated
UniLab safety procedure:

1. **Observation-only, supported robot**. Policy runs but actuators are
   torque-disabled. Confirm the observation pipeline.
2. **Torque-enable with physical support**. Apply commands only within the
   robot/controller operating limits and confirm action mapping.
3. **Supported closed-loop motion**. Keep the reference-frame timing consistent
   with training.
4. **Reduce support only after independent safety checks pass**. Stay within
   the validated operating envelope.

Do not skip the observation-only stage: it is where axis-order, joint-order,
and `actions` wiring mistakes are easiest to catch.

## 7. What to log

Log the **full observation vector**, **full action vector**, and **wall
clock** for every step. Compare the first hardware observation window against a
sim episode built from the same owner YAML — that diff localizes unit, frame,
and ordering mistakes faster than any reward inspection.

## See also

- {doc}`5-onnx_runtime`
- {doc}`6-domain_randomization`
- {doc}`8-latency_budget`
- {doc}`7-safety_layers`
- {doc}`../../2-user_guide/4-tasks/2-motion_tracking`
