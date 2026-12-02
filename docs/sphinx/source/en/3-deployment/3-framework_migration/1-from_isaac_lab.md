# Migrating from Isaac Lab

Port an Isaac Lab Manager-Based task by preserving its manager and term
structure, then adapting configuration, tensor access, and scene capabilities
at their owner boundaries. Do not rewrite it as a monolithic environment
subclass or convert its terms to NumPy.

This is source-level migration. The current target path is:

```text
Hydra owner YAML
  -> plain ManagerBasedRlEnvCfg
  -> Registry + make_manager_based_rl_env
  -> ManagerBasedRlEnv on the Torch/SimBackend runtime
  -> TorchEnvState for the existing training and IPC path
```

## Compatibility boundary

```{list-table}
:header-rows: 1
:widths: 28 24 48

* - Isaac Lab surface
  - UniLab status
  - Migration rule
* - Manager categories, term names and dictionary order
  - Compatible
  - Keep observation, action, event, reward, termination, command, and
    curriculum terms in the same order.
* - Function/class terms and `func + params`
  - Compatible
  - Change imports to `unilab.managers`; keep term boundaries and partial
    `reset(env_ids)` semantics.
* - `ManagerBasedRLEnv` / `ManagerBasedRLEnvCfg`
  - Available aliases
  - The canonical UniLab names are `ManagerBasedRlEnv` and
    `ManagerBasedRlEnvCfg`; the aliases refer to the same implementation.
* - Tensor values and operations
  - Adapted
  - Keep `torch.Tensor` and Torch operations. Adapt reads/writes to UniLab's
    packed entity views, manager contracts, dtypes, and `env.device`.
* - Nested `@configclass` task configuration
  - Adapted
  - Move the complete task declaration to one Hydra owner YAML. `_target_`
    selects concrete config dataclasses and dotted `func` values select terms.
* - `InteractiveSceneCfg`, USD, and PhysX views
  - Adapted or unsupported
  - Declare a task-owned `SceneCfg` and `EntityCfg`; access state and control
    only through `SceneEntityCfg` and the public entity/backend contracts.
* - Omniverse, Isaac renderer, and direct PhysX mutation
  - Not a portable Manager-term API
  - Do not emulate these calls in terms. Use them only behind a declared backend
    capability; unsupported requests fail during cold-path binding.
```

The current tensor-runtime boundary is
{doc}`ADR-0012 </adr/ADR-0012-sole-tensor-manager-and-scoped-backends>`.
ADR-0006's NumPy design is superseded historical context, not the migration
target.

UniLab also has explicit `isaacsim` and `isaacgym` backend selections using
external workers (Python 3.11 and Python 3.8 respectively). That integration is
separate from porting an Isaac Lab task: it still requires the corresponding
owner YAML and registered task support, and does not make USD/PhysX-specific
terms portable. The CLI points to `scripts/tools/setup_isaacsim_env.sh` and
`scripts/tools/setup_isaacgym_env.sh` for those external runtimes.

## Migration procedure

### 1. Inventory the source task

Pin the Isaac Lab revision and list the source manager groups, term names, term
order, parameters, observation dimensions, action dimensions, reset behavior,
and episode timing. Classify each dependency before writing code:

- reuse an existing `unilab.managers` config or `unilab.envs.mdp` term;
- adapt a task-specific Torch term to the public entity/manager views;
- stop if the term requires a capability absent from the public entity or
  `SimBackend` contract.

Do not probe backend objects with `getattr`/`hasattr`, return zeros, or route
the task back to a legacy environment.

### 2. Port scene and assets on the cold path

Replace the source task's USD/`InteractiveSceneCfg` declaration with a
task-owned `SceneCfg`. Declare every entity and selector needed by terms.
`SceneEntityCfg` resolves names and regular expressions once during
materialization; reset and step reuse cached IDs and Torch views.

The Cartpole fixture uses a minimal task-owned MJCF asset. More complex assets
must follow
{doc}`scene composition <../../4-developer_guide/1-architecture/4-scene_composition>`
and the selected backend's formal capabilities. Choosing the external IsaacSim
backend is not a substitute for this declaration.

### 3. Port term code, not the manager structure

Keep each function/class term and its parameters. Preserve Torch batch shapes
and return one value per environment where the source term does. Check the
manager's required dtype and device; for example, rewards are float32 tensors
of shape `(num_envs,)` on `env.device`.

Stateful terms resolve selectors and allocate Torch buffers in their
constructor, then reuse those buffers on the hot path. Python owns term
implementations and reusable config dataclasses. It must not hold a second
task-specific list of enabled terms or default weights.

### 4. Make Hydra the only task configuration owner

Declare scene, timing, groups, terms, concrete config types, callables,
parameters, weights, and observation mapping in the owner YAML. For example:

```yaml
env:
  observations:
    policy:
      terms:
        joint_pos_rel:
          func: unilab.envs.mdp.joint_pos_rel
  terminations:
    time_out:
      func: unilab.envs.mdp.time_out
      time_out: true
  policy_observation_group: policy
  critic_observation_group: null

reward:
  alive:
    func: unilab.envs.mdp.is_alive
    weight: 1.0
```

Manager mappings whose value type is a single concrete config dataclass
(observations / events / rewards / terminations / curriculum / metrics /
recorders) may omit `_target_`; materialization infers it from the field type
annotation. `actions` / `commands` have abstract base configs, so they must
still declare a concrete `_target_` (for example
`unilab.envs.mdp.JointPositionActionCfg`). Config classes under
`unilab.managers.` (such as `SceneEntityCfg`) may be referenced by their bare
class name.

Hydra composition materializes this declaration into plain typed config on the
cold path. Unknown fields, unresolved `_target_`/`func` references, and wrong
config types fail before reset or step. Direct Python config construction is
reserved for focused lower-level tests.

#### Actuator model and command delay

Keep actuator dynamics in the robot or task MJCF rather than restoring an
`EntityCfg` actuator layer. For rotor inertia `J` and gear ratio `N`, write the
reflected inertia `I = J * N**2` to the joint's `armature`. For natural
frequency `omega` and damping ratio `zeta`, derive `kp = I * omega**2` and
`kv = 2 * zeta * I * omega`, then declare them on the position actuator:

```xml
<joint name="knee" armature="0.02"/>
<actuator>
  <position name="knee_drive" joint="knee" kp="40" kv="1.2"/>
</actuator>
```

`JointPositionActionCfg` and `MotionJointPositionActionCfg` also accept
`delay_min_lag` and `delay_max_lag`. Lags are inclusive physical-substep counts,
so the corresponding time range is `lag * env.sim_dt`, not a multiple of
`ctrl_dt`:

```yaml
env:
  actions:
    joint_pos:
      _target_: unilab.envs.mdp.JointPositionActionCfg
      entity_name: robot
      actuator_names: [".*"]
      delay_min_lag: 0
      delay_max_lag: 2
```

Selected resets clear only the selected delay histories, and the first target
after initialization or reset backfills the history. These fields cover command
delay, not a DC motor's torque-speed saturation curve.

### 5. Register one generic runtime path

The task module registers `ManagerBasedRlEnvCfg` and
`make_manager_based_rl_env` for each backend that the repository actually
supports. Backend owner YAMLs carry backend identity and tuning. Users select
the composed owner through the normal CLI, for example:

```bash
uv run train --algo ppo --task <task> --sim mujoco
```

Do not add a task-specific training-script branch, environment factory, runner,
or IPC path.

One maintainer-approved factory wrapper is the current registered exception to
the generic-factory rule: `make_g1_walk_env`
(`src/unilab/tasks/locomotion/g1/manager_terms.py`) constructs the
`G1WalkManagerBasedEnv` subclass for the G1 walk runtime. Other Compatible
production tasks register `make_manager_based_rl_env` directly.

### 6. Validate near each adaptation

Test Hydra composition and typed materialization, term order and math, selector
failure, observation/action shapes, partial reset, and at least one real
registered backend transition. Compare behavior with the pinned source task;
benchmark only after semantic migration is complete.

## Final task status

The fail-closed migration source is `src/unilab/tasks/migration_matrix.py`:
`migration_record()` raises `KeyError` for a production task with no entry.
The current matrix contains three production tasks, all marked **Compatible**
with `target=complete`: `Go2JoystickFlat`, `G1WalkFlat`, and
`G1MotionTracking`. This count describes the matrix, not the number of Isaac
Lab tasks that can be ported without adaptation.

## Repository evidence

`tests/fixtures/isaac_lab_cartpole/` ports the Manager-Based Cartpole task from
Isaac Lab commit `b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8`. It preserves all
12 source term names and their order while adapting nested config objects to
Hydra YAML and scene/action/reset access to the fixture-local MJCF/entity
boundary. Its current terms return Torch tensors. This is test-only evidence.

## See also

- {doc}`Manager-Based API <../../4-developer_guide/1-architecture/6-manager_based_api>`
- {doc}`Environment contract <../../4-developer_guide/2-contracts/1-env_contract>`
- {doc}`ADR-0012 </adr/ADR-0012-sole-tensor-manager-and-scoped-backends>`
