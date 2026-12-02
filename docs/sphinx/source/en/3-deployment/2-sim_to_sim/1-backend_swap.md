# Backend Swap

UniLab's registry and CLI currently recognize `mujoco`, `mjwarp`, `genesis`,
`newton`, `motrix`, `mtxwarp`, `superdex`, `drake`, `isaacsim`, and `isaacgym`.
Support is the combination of an algorithm/task/backend owner YAML, a registered
environment factory, and the capabilities required by that task.

Backend-specific behavior belongs behind `unisim.backend.base.SimBackend` and
in owner configuration. Do not add backend branches to environment hot paths.

For example, the two CPU host-bridge backends expose these capabilities through
their current UniSim adapters:

| Axis | MuJoCo | Motrix |
|---|---|---|
| Adapter module | `unisim.backend.mujoco.backend` | `unisim.backend.motrix.backend` |
| Physics-state playback | Yes | Yes |
| Native interactive renderer / video capture | No | Yes, except in whole-model-variant mode |
| Height-field scanner | `bind_height_scanner(...)` | `bind_height_scanner(...)` |
| DR support | Runtime `get_dr_capabilities()` | Runtime `get_dr_capabilities()` |

These capability values are not interchangeable with task support or physical
parity. Other backends have different playback profiles; see
{doc}`5-playback_and_snapshot_differences` and {doc}`6-capability_gaps`.

## How to switch

Select the algorithm, task, and backend with CLI flags:

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco
uv run train --algo ppo --task go2_joystick_flat --sim motrix
```

`--task` and `--sim` select the owner identity. The CLI rejects passthrough
`task` and `training.sim_backend` overrides as backend-selection mechanisms.
For these commands, the corresponding owners are
`src/unilab/conf/ppo/task/go2_joystick_flat/mujoco.yaml` and
`src/unilab/conf/ppo/task/go2_joystick_flat/motrix.yaml`.

Training requires the selected owner YAML to exist. Evaluation has a narrow
fallback for a missing target owner: it can reuse a sibling owner and then run
the same contract preflight. That fallback is not evidence that the target
backend supports the task, and it is not a general backend switch; see
{doc}`7-config_guard`.

Before reusing a checkpoint, audit the composed policy-I/O contract and then
run task-specific physics and reward checks:

```bash
uv run scripts/audit_sim2sim_contracts.py --trees ppo
```

A `TRANSFERABLE` audit verdict covers only the fields compared by that script.
It does not prove contact, reward, convergence, or renderer parity.

## See also

- {doc}`2-owner_yaml_swap`
- {doc}`4-reward_parity`
- {doc}`6-capability_gaps`
- {doc}`7-config_guard`
