# Adding a Backend YAML to an Existing Task

Use this recipe when a task already has a canonical owner contract and you want
to add another backend. The shared contract lives in `base.yaml`; each backend
leaf owns only backend identity, tuning, rendering/placement, and explicit
capability adaptations.

## What not to do

- Do not branch on backend names in environment or training code. Required
  behavior must be exposed through `SimBackend` and negotiated through its
  capabilities. See
  {doc}`../../4-developer_guide/2-contracts/2-backend_contract`.
- Do not use `training.sim_backend` as a standalone CLI override. Inside a
  backend leaf it is an identity declaration; the public selector is `--sim`.
- Do not inherit one backend leaf from another. Cross-backend inheritance hides
  changes to the composed task contract.

## Owner layout

For `src/unilab/conf/<algo>/task/<task>/`:

1. Keep the complete shared scene, observations, actions, commands, rewards,
   terminations, canonical events, and shared training budget in `base.yaml`.
   The base file is not a trainable owner and has no `training.sim_backend`.
2. Add `<backend>.yaml` with exactly the same-directory base and `_self_` in
   `defaults:`. Declare `training.task_name` and `training.sim_backend` in the
   leaf itself.
3. Put only real backend differences in the leaf: timestep/solver/capacity
   fields, render settings, algorithm tuning, and event terms that are narrowed
   or explicitly disabled with `null`.

A minimal leaf has this shape:

```yaml
# @package _global_
defaults:
  - /task/go2_joystick_flat/base
  - _self_

training:
  task_name: Go2JoystickFlat
  sim_backend: motrix

# Add only backend-owned tuning or explicit event adaptations here.
```

Do not copy another backend's command ranges, reward weights, or observation
normalization merely to make replay pass. Those values define task behavior,
not renderer settings. The composition rule and its tests are recorded in
{doc}`/adr/ADR-0023-task-sim-owner-inherits-same-directory-base-only`.

## Physics and capability review

- Keep `env.sim_dt` and `env.ctrl_dt` explicit and verify that their ratio gives
  the intended control decimation. Use owner fields such as
  `env.motrix_max_iterations`, `env.genesis_integrator`,
  `env.genesis_solver_iterations`, `env.mjwarp_nconmax`, or
  `env.mjwarp_njmax` only for the backend that owns them.
- Review friction, contact solver settings, sensors, actuator models, and reset
  defaults in the task/robot XML. A shared MJCF does not imply identical
  physics after import.
- Check every requested DR term against `get_dr_capabilities()`. If the target
  cannot implement it, either extend the public backend contract or explicitly
  disable/narrow that event in the target leaf and record the training
  difference. Unsupported capabilities must not become silent no-ops.
- Register the task's generic Manager-Based factory for the new backend. If a
  required capability is missing, fail during cold-path binding rather than
  probing backend-private objects.

## Validation gate

Compose the new owner and run a real registered-backend reset followed by
several tensor steps. Then compare nominal contacts and reward components using
{doc}`3-contact_and_friction_alignment` and {doc}`4-reward_parity`.

Audit all applicable owner trees, not just the new file:

```bash
uv run scripts/audit_sim2sim_contracts.py --trees ppo appo sac flashsac
```

The audit has a fixed set of compared backend pairs. `N/A` means that no pair
was audited, not that transfer is supported. A `TRANSFERABLE` result is only a
policy-contract result; support claims still need runtime and task evidence.
When support status changes, refresh the generated support data:

```bash
uv run scripts/generate_support_matrix.py --write
```
