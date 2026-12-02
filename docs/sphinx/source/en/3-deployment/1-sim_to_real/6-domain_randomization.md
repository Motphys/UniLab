# Domain Randomization for Real-World Transfer

This page is the deployment checklist for domain randomization. For the
**contract** layer (what Manager-Based event terms and backends must implement), see
{doc}`../../4-developer_guide/2-contracts/4-dr_contract`.

## What to randomize, in priority order

```{list-table}
:header-rows: 1
:widths: 25 30 45

* - Category
  - Examples
  - Why it matters
* - Actuator dynamics
  - PD gains, action scale, one-step action delay when the task owner enables it
  - First-order driver of policy oscillation on hardware.
* - Mass / inertia
  - Trunk mass, link COM offsets, payload
  - Affects balance and tracking margins.
* - Friction
  - Foot ↔ ground μ, hand ↔ object μ
  - Changes contact, locomotion, and grasp behavior.
* - Observation noise
  - IMU noise, joint encoder bias, deploy-side observation history
  - Keeps actor inputs close to deploy-side sensor behavior.
* - External forces
  - Pushes, gusts, tug on payload
  - Robustness to unmodeled disturbances.
* - Reset state
  - Initial pose, initial velocity
  - Reduces brittleness at episode boundary.
```

::::{admonition} Heuristic
:class: tip
If a parameter materially affects the closed-loop response and you do not have
a deploy-side measurement, keep the claim out of docs and encode a conservative
range in the task owner only after recording why that range is plausible.
::::

## How UniLab structures DR

Manager-Based tasks declare reset and interval randomization through
`env.events` in their owner YAML, executed by the manager lifecycle.

The legacy task-level provider protocol has been removed. The capability
boundary is described in
{doc}`../../4-developer_guide/2-contracts/4-dr_contract`.

## Example from a retained owner

Use the selected owner YAML as the source of truth. This is the absolute PD-gain
reset term in `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml`, not a
recommended hardware range or a hardware-validated safe envelope:

```yaml
env:
  events:
    pd_gains:
      func: unilab.envs.mdp.pd_gains
      mode: reset
      params:
        kp_range: [31.5, 38.5]
        kd_range: [0.45, 0.55]
        operation: abs
```

Here `operation: abs` samples absolute gains rather than multipliers of the
nominal gains. Other owners may use `operation: scale` or disable the term on a
backend that does not support it.

## Curriculum: ramp DR with skill

DR that's too aggressive at step 0 stalls learning. UniLab curriculum
helpers are task-owned; keep their fields in the selected owner YAML and do not
add Python-side interpretation in training scripts.

## Validating DR coverage

After training, replay the checkpoint against the same backend owner YAML while
you sweep DR ranges in config:

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
```

Log reward components and task success metrics for each sweep point. A sharp
drop or a reward-component discontinuity is evidence that the DR range changed
the task contract rather than only widening deployment coverage.

## See also

- {doc}`../../2-user_guide/5-domain_randomization/0-index`
- {doc}`../../4-developer_guide/2-contracts/4-dr_contract`
- {doc}`../2-sim_to_sim/3-contact_and_friction_alignment`
