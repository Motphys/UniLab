# Aligning Contact and Friction Between Backends

Contact import, solver behavior, and sensor semantics are common sources of
cross-backend drift. Align them before interpreting reward or policy-return
curves.

## Diagnostic protocol

Compose each backend's own owner; do not reuse the source backend's leaf as a
Hydra override. Fix the owner seed and, where exact initial-state comparison is
required, set the same explicit reset state. Replay the same deterministic
action tensor sequence.

At each step, record the contact sensors used by the task and
`state.info["reward_components"]` when available. The latter is the full-width
weighted reward tensor before environment-`dt` scaling. `env.publish_reward_log()`
returns the corresponding per-term means as `reward/<term>`. Do not assume that
`info["log"]` contains per-term rewards on every training path: native RSL-RL
PPO logging does not emit those TensorBoard keys.

Inspect the first divergent transition rather than only the final episode
return. Once trajectories diverge, later differences no longer isolate a
contact parameter.

## Alignment checklist

| Area | What to verify | Current owner boundary |
|---|---|---|
| Geom friction | All three friction coefficients, selected geoms, collision masks, and contact-pair behavior | Task/robot XML plus the backend's imported values |
| Solver and integration | Timestep, integrator, iterations, contact capacity, and constraint behavior | `env.sim_dt`, `env.ctrl_dt`, and backend-owned fields such as `env.motrix_max_iterations`, `env.genesis_solver_iterations`, `env.mjwarp_nconmax`, and `env.mjwarp_njmax` |
| Compliance and restitution | Solver reference/impedance and restitution behavior, not just nominal friction | Asset declarations and backend import/materialization evidence |
| Contact observations and rewards | Sensor type, force/contact threshold, coordinate frame, and update timing | Named public sensor bindings and the terms in `env.observations` / `reward` |

There is no universal translation for every engine's contact parameters. Keep
any approximation explicit in the target owner; for example, the SuperDex Go2
owner sets `env.superdex_allow_contact_approximation: true` rather than
claiming MuJoCo-equivalent contact.

## Aligning DR ranges

Current Manager-Based friction DR uses an `env.events.<name>` term with
`func: unilab.envs.mdp.geom_friction`. Its `params` include `ranges`,
`operation`, optional `axes`, and `shared_random`; it does not use fields named
`friction_static_mu` or `friction_dynamic_mu`.

Check the actual randomization stream, selected geom IDs, default values, and
backend capabilities. Unsupported terms fail closed during capability binding;
they are not warning-only no-ops. A backend leaf may explicitly disable an
unsupported event, but that changes the training distribution and must be
reviewed as such. For example, current SAC/FlashSAC G1 motion owners disable
`foot_friction` on Genesis, while the Motrix owner disables `push_robot`.

After nominal contact and DR are aligned, run the reward-parity protocol in
{doc}`4-reward_parity`. A passing config guard does not perform any of these
physical checks.

## See also

- {doc}`2-owner_yaml_swap`
- {doc}`4-reward_parity`
- {doc}`6-capability_gaps`
