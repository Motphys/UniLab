# Migrating from Legged Gym

Legged Gym's joystick commands, terrain curricula, and RSL-RL PPO concepts map
well to UniLab, but the environment implementation is not a drop-in subclass.
Move the task into the Manager-Based owner/term structure and validate the
result against the pinned source revision.

## Direct equivalences

| Legged Gym | UniLab |
|---|---|
| `LeggedRobot` env class | `unilab.envs.manager_based_rl_env.ManagerBasedRlEnv` |
| `compute_observations()` | owner `env.observations` terms + `unilab.managers.observation_manager` |
| `_reward_*` methods | top-level owner `reward` terms + `unilab.managers.reward_manager` |
| `command_ranges` | task owner YAML's `env.commands` block |
| Terrain curriculum | `env.scene.terrain` plus `env.curriculum` terms; see {doc}`../../2-user_guide/6-terrain/1-procedural` |
| RSL-RL PPO | upstream `rsl_rl.algorithms:PPO` through `unilab.rl.adapters.rsl_rl` |

## Architectural differences

- **Backend selection is per owner.** UniLab supports multiple in-process and
  external-worker backends, not only MuJoCo and Motrix. Select one with
  `--sim` and verify the corresponding owner and capabilities; see
  {doc}`../2-sim_to_sim/1-backend_swap`.
- **The public lifecycle is Torch-based.** Port observations, actions, rewards,
  resets, and termination values to the Manager's tensor contracts rather than
  keeping Legged Gym's class-local buffers and implicit device assumptions.
- **APPO is a separate algorithm.** `unilab.rl.algos.appo` decouples collectors
  from the learner and applies V-trace off-policy correction. It is not a
  wrapper that makes an existing PPO run asynchronous with identical update
  semantics.
- **Deployment uses explicit contracts.** Use the
  {doc}`../1-sim_to_real/1-overview` pipeline after policy-I/O and sim-to-sim
  validation rather than carrying over lab-specific deployment glue.

## Migration checklist

1. Pin the source Legged Gym revision and inventory assets, term order,
   observation/action dimensions, commands, resets, timing, and DR.
2. Register robot assets through the asset hub and create a task module under
   `src/unilab/tasks/locomotion/<robot>/`.
3. Declare the shared contract in
   `src/unilab/conf/ppo/task/<task>/base.yaml`, then add backend leaves under
   the same directory. Do not inherit one backend leaf from another.
4. Port reward terms with the same names and explicit float32 Torch outputs.
   Configure `UniformVelocityCommandCfg` under `env.commands`; the
   `go2_joystick_flat` base owner is a current example.
5. Translate terrain to `env.scene.terrain` and curriculum terms under
   `env.curriculum`. Heightfield factories live in
   `unilab.terrains.heightfield_terrains`.
6. Register the generic Manager-Based factory and run the standard command:

   ```bash
   uv run train --algo ppo --task <task> --sim <backend>
   ```

## Validation gate

Before comparing learning curves, replay a fixed reset and deterministic action
sequence in both implementations. Compare observations, total reward, reward
components, termination/truncation masks, and final observations. Early
divergence indicates a reward, command, reset, timing, or DR mismatch; see
{doc}`../2-sim_to_sim/4-reward_parity`.

Only after that fixed-transition check should you train the Go2-equivalent task
on flat ground and compare reward curves with the source baseline.

## See also

- {doc}`1-from_isaac_lab`
- {doc}`3-from_rsl_rl`
- {doc}`5-task_config_translation`
