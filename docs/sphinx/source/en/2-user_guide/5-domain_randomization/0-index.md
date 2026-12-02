# Domain Randomization


This page only describes the current domain randomization status of registered tasks in the repo. All conclusions come from the code; nothing is inferred from design intent.

Manager-Based event terms are the only DR declaration path:

- **Manager-Based (Compatible) tasks**: reset / interval randomization is declared through Hydra `events:` manager terms in the owner YAML; reset-lifecycle events sample at reset, interval-lifecycle events perturb between steps. See the `events:` block of `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml` for an example.

The Manager-Based lifecycle is:

- construction path: fixed model/tool identity is attached to `SceneCfg` before backend construction
- reset path: event terms compose writes in `ResetStateTransaction`; the transaction commits once through the backend-owned packed reset transaction (`SimBackend.bind_packed_reset()`)
- interval path: event terms submit backend-owned interval plans through the public contract

These three paths correspond to three lifecycle classes:

- **construction-lifecycle identity**: fixed model/tool variants and their immutable env assignment take effect only during backend construction/materialization.
- **reset-lifecycle DR**: items that do not change model identity, only change parameters or reset state within the same model, e.g. `base_mass_delta`, `base_com_offset`, `gravity`, `kp`, `kd`, and backend-declared geometry/model fields.
- **interval-lifecycle DR**: external perturbations between steps, e.g. push.

## Status Conclusions

1. Reset/interval randomization consists of `events:` manager terms in the owner YAML, executed uniformly by the manager lifecycle.
2. Manager-Based owners declare reset behavior through Hydra command/event terms. G1 motion reset perturbations belong to the device-resident `MotionCommandCfg`, while task owners add `EventTermCfg` reset and interval terms.
3. `TensorResetRandomizationPayload` (the torch-first reset payload) expresses curated reset terms; a backend must advertise every requested term in its unified capability set and own its derived-quantity and device-execution obligations.
4. Backend capabilities are conditional on the realized model and runtime APIs. Current Motrix tests cover `base_mass_delta`, `base_com_offset`, `gravity`, `kp`, `kd`, and interval push; kp/kd gain overrides additionally require an all-position-actuator model. This is not a requirement for every Motrix capability.
5. Fixed mesh/tool identity is declared by `env.fixed_model_variants`; reset-time geometry fields remain behind backend capability declarations and never change that identity.

## Owner Inventory

A task name does not uniquely determine DR: shared base owners and algo/backend leaves differ. These rows describe the named owners rather than claiming one matrix for every algorithm.

| Owner | Reset/startup randomization | Interval randomization | Evidence |
| --- | --- | --- | --- |
| Go2 shared base | Root-state reset, command sampling, and kp/kd through `pd_gains` | None | `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml` |
| Go2 FlashSAC MuJoCo leaf | Inherited base terms plus base mass, COM, and a zero-width gravity term | Linear root-velocity push every 15 s | `src/unilab/conf/flashsac/task/go2_joystick_flat/mujoco.yaml` |
| G1 walk shared base | Root-state reset, command and gait-phase sampling, and kp/kd through `pd_gains`; the PPO MJWarp leaf disables `pd_gains` | None | `src/unilab/conf/ppo/task/g1_walk_flat/base.yaml`, `src/unilab/conf/ppo/task/g1_walk_flat/mjwarp.yaml` |
| G1 motion SAC/FlashSAC shared base | Motion-command pose/velocity sampling plus COM, encoder-bias, and foot-friction event terms | Six-axis velocity push; Motrix leaves disable it | `src/unilab/conf/sac/task/g1_motion_tracking/base.yaml`, `src/unilab/conf/flashsac/task/g1_motion_tracking/base.yaml` |

## Current DR Capabilities and Boundaries

The owner YAML declares event terms; `ResetStateTransaction` composes selected
rows and validates shapes; UniSim backends advertise and apply the curated
payload. Task-specific reset sampling remains owned by command/event terms:

- `G1MotionTracking` pose / velocity / joint noise is owned by its manager command.
- Fixed model/tool identity is construction-time and never reset-time DR.

A requested backend capability that is not advertised fails closed; there is no
filtering or silent fallback.

## Reset gravity Usage

`gravity` is a reset-lifecycle DR: on each reset, a full 3D gravity vector
`(gx, gy, gz)` is sampled per selected environment and dispatched through
`TensorResetRandomizationPayload.gravity`. Configure it with a reset `EventTermCfg`
that calls `randomize_physics_scene_gravity`; unsupported backends fail closed.
A small tilt range is recommended because large horizontal gravity can make an
early task unlearnable.

## Interval push Usage

Manager-Based tasks configure interval push through an interval event term that
calls `push_by_setting_velocity` with per-axis velocity ranges. The G1 motion
owners name it `env.events.push_robot`; the Go2 FlashSAC MuJoCo owner names the
same operation `env.events.push_by_setting_velocity`.

## Fixed Model/Tool Variant Boundary

Manager-Based owners declare fixed variants on the environment config. The task
owns names, source descriptors, and the final assignment; it does not compile a
model:

```yaml
env:
  fixed_model_variants:
    variants:
      - name: tool_a
        source_model_file: tools/tool_a.xml
      - name: tool_b
        source_model_file: tools/tool_b.xml
    # Omit explicit_variant_names for deterministic round-robin assignment.
    # Otherwise provide exactly num_envs entries (this example assumes two).
    explicit_variant_names: [tool_a, tool_b]
```

The Manager factory turns the declaration into a read-only `int32` assignment
with shape `(num_envs,)`; an empty explicit list selects round-robin. A
non-empty list whose length differs from `num_envs` is rejected.
The assignment is task identity: it is fixed after backend construction and is
not resampled by reset events.

UniLab does not open, parse, or compile `source_model_file`, and does not hold
`MjSpec`, `MjModel`, mjbatch, or Warp objects. UniSim adapters own source
realization and must advertise both `supports_fixed_variants` and the plan's
`same_layout` layout. An unsupported backend or layout fails closed before the
Manager-Based environment is constructed; `tests/base/test_fixed_model_variants.py`
covers plan construction, layout negotiation, and cleanup on this failure path.
Heterogeneous variants that cannot expose one public state/action/sensor layout
also fail closed.

Reset-time model-field DR stays inside the selected identity. Its canonical or
per-env baselines come from the backend's declared
`get_reset_term_default(term)` contract; Manager terms do not recompile the
scene or apply a canonical baseline to every tool. When only part of a model
table is randomized, unwritten columns retain the selected environment's
variant baseline.

The ownership boundary and MJWarp/CPU executor split are recorded in
{doc}`ADR-0010 </adr/ADR-0010-fixed-model-variant-ownership-boundary>`.

```{toctree}
:hidden:

1-configuration
2-field_reference
```
## Related Tasks

- {doc}`G1 Motion Tracking <../4-tasks/2-motion_tracking>`: confirm motion assets and replay first before enabling DR.

For the backend capability boundary, see
{doc}`Domain Randomization Contract </en/4-developer_guide/2-contracts/4-dr_contract>`.
