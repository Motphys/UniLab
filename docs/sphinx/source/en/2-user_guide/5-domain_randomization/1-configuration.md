# Configuration

Domain randomization is configured inside the selected Manager-Based task owner
YAML. Use `--task` and `--sim` to select backend-specific behavior first, then
override fields inside that selected owner.

The lifecycle boundaries are:

- Fixed model/tool identity is declared once on `env.fixed_model_variants` and
  realized during backend construction; it is not reset randomization.
- Reset-lifecycle event terms perturb state or curated model parameters through
  one `ResetStateTransaction` and one backend payload.
- Interval-lifecycle event terms apply perturbations between steps.

Backend support is declared through `unisim.backend.base`. A requested term that
the selected backend does not advertise fails closed.

## Reset Gravity

Configure gravity through a reset event term that calls
`randomize_physics_scene_gravity`, and enable it only when the selected backend
advertises `gravity`. Current tests cover gravity reset on MuJoCo, MJWarp, and
Motrix; Genesis rejects this term. Support is therefore not MuJoCo-only, but it
is not universal either.

## Interval Push

Manager-Based tasks configure interval push through an interval event term that
calls `push_by_setting_velocity` with per-axis velocity ranges. The G1 motion
owners name it `env.events.push_robot`; the Go2 FlashSAC MuJoCo owner names the
same operation `env.events.push_by_setting_velocity`.

## Owner-Local Defaults

Keep ranges in the task owner YAML when they are part of the task contract. For
example, a rough-task family can declare base mass, center-of-mass, kp/kd, and
push randomization as event terms in its shared owner base.

For the full current inventory, see {doc}`0-index`.
