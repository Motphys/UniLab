# Hardware Safety Layers

The policy produces actions under the training contract. A deploy-side safety
layer should live **between the policy output and the motor driver** and reject
contract violations before they become actuator commands. The following is a
design checklist, not a set of safety guarantees implemented or hardware-tested
by UniLab.

## Recommended deploy-side components

```{list-table}
:header-rows: 1
:widths: 30 70

* - Layer
  - Responsibility
* - Schema check
  - Check action dtype, shape, and finite values; reject NaN / Inf.
* - Range clamp
  - Clamp each joint target to validated deploy-side joint limits.
* - Δ clamp
  - Reject or clamp per-step action deltas using a threshold owned by the
    deploy controller.
* - Rate limit
  - Apply a validated slew-rate limit after clamping.
* - Watchdog
  - On stale actions, enter a controller-defined state that has been verified
    safe for the robot; do not assume that holding the last target is safe.
* - Pose monitor
  - Trigger a fault when roll / pitch leaves the validated operating envelope.
* - Operator stop
  - Provide an independent stop path and verify its torque-removal behavior
    according to the robot/controller safety design.
```

## Where the safety layer lives

```{mermaid}
flowchart LR
    P[Policy ONNX] --> S[Deploy-side safety layer]
    S -->|checked target| D[Motor driver]
    D -->|encoder + IMU| Pre[Observation builder]
    Pre --> P
    S -.->|fault| OP[Operator UI]
    OP -.->|stop path| D
```

Keep hard real-time safety checks in the deploy controller, not in the training
script. The repository does not implement a production motor-driver safety
loop, watchdog, pose monitor, or emergency stop. Software clamps and policy
checks are not substitutes for an independently designed safety function.

Training-side `BaseAction` does check action tensor shape, dtype, and device and
records finite-value verdicts. Its affine output clamp runs only when `clip` is
configured; the retained G1/Go2 owners do not configure that key. These checks
do not provide a hardware safety guarantee.

## Action mapping inputs

Derive the deploy-side mapping from the selected owner and composed scene:

| Quantity | Authority |
| --- | --- |
| action scale | `env.actions.joint_pos.scale`, as a scalar or a regex → value map resolved per actuator |
| default angles | `use_default_offset: true` and the scene's `default_keyframe_name` (`stand` for current G1 owners, `home` for Go2) |
| joint limits | joint ranges in the composed scene; these are not automatically a deploy-side action clamp |
| nominal `kp` / `kd` | position-actuator `kp` / `kv` in the composed robot XML, plus any enabled `env.events.pd_gains` reset randomization |

Reproduce the owner's resolved per-actuator scale exactly — scalar and regex-map
owners are not interchangeable. For G1 motion tracking, also account for motion
and encoder bias terms. Avoid hand-copying values into a second place that can
silently drift from the selected assets and run configuration.

## Hand-off testing

Before integrating policy → safety → motor, test the safety layer in isolation.
These are recommended deploy-side tests, not tests UniLab has run on hardware:

1. Inject a NaN action and verify the command is rejected.
2. Inject an out-of-range joint target and verify clamping uses the validated
   joint limits.
3. Cut the policy feed mid-run and verify the controller enters its configured
   safe state.

## See also

- {doc}`5-onnx_runtime`
- {doc}`9-troubleshooting`
- {doc}`2-g1_whole_body`
