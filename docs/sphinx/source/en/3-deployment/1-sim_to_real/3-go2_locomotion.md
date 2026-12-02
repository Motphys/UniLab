# Go2 Locomotion Deployment

This page describes the retained `go2_joystick_flat` reference owner. UniLab
does not ship a Go2 hardware runtime or hardware validation results for this
page.

## Observation contract

The current PPO/APPO/SAC/FlashSAC owners declare these terms, in this order,
under `env.observations.policy.terms`. The flat actor input is 49-dimensional
for the 12-DoF robot; confirm it against the selected composed owner and ONNX
input rather than treating that total as a permanent constant.

```{list-table}
:header-rows: 1
:widths: 30 15 55

* - Term
  - Dim
  - Source on hardware
* - `base_ang_vel`
  - 3
  - IMU gyro, rad/s
* - `projected_gravity`
  - 3
  - gravity projected into the base frame from IMU orientation
* - `joint_pos`
  - 12
  - encoder position relative to the `home` keyframe, rad
* - `joint_vel`
  - 12
  - encoder velocity, rad/s
* - `actions`
  - 12
  - previous raw policy output
* - `command`
  - 3
  - operator command `(vx, vy, ωz)`, in m/s, m/s, rad/s
* - `gait_phase`
  - 4
  - four foot-phase values generated at the configured frequency
```

::::{admonition} Actor and critic inputs differ
:class: warning
`base_lin_vel` is critic-only in these owners, and foot contact is used by reward
terms rather than the actor observation. Do not append either to the deploy actor
input. If a task variant changes the terms, reproduce that variant's selected
policy group instead.
::::

## See also

- {doc}`5-onnx_runtime`
- {doc}`6-domain_randomization`
- {doc}`../../2-user_guide/4-tasks/1-locomotion`
