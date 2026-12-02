# Task Config Translation Cheatsheet

A side-by-side map of common Isaac Lab / Legged Gym concepts and their current
UniLab owner declarations. The UniLab column shows canonical paths, not legacy
compatibility aliases.

## Env-level

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - Concept
  - Isaac Lab
  - Legged Gym
  - UniLab
* - Action scale
  - `action_scale` on env/action cfg
  - `action_scale` in env class
  - `env.actions.<term>.scale`
* - Control decimation
  - `decimation` and simulation dt
  - `cfg.control.decimation` and sim dt
  - `env.ctrl_dt / env.sim_dt` (the runtime requires an integer ratio)
* - Episode length (s)
  - `episode_length_s`
  - `cfg.env.episode_length_s`
  - `env.max_episode_seconds`
* - Default joint state
  - `init_state.joint_pos`
  - `default_joint_angles`
  - Task/robot keyframe selected by `env.scene.default_keyframe_name`, or asset-side defaults
* - Observation noise
  - Observation term noise cfg
  - `cfg.noise.add_noise`
  - `env.observations.<group>.terms.<term>.noise`
```

## Reward and termination

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - Concept
  - Isaac Lab
  - Legged Gym
  - UniLab
* - Reward term registration
  - `RewardManager` cfg
  - `_reward_*` methods
  - Top-level `reward.<name>` mapping injected into the Manager reward config
* - Reward weight
  - `RewTerm(weight=…)`
  - `reward_scales.<name>`
  - `reward.<name>.weight`
* - Termination penalty
  - Reward and termination cfgs
  - `_reward_termination`
  - `reward.<name>` using `unilab.envs.mdp.is_terminated`, with termination signals under `env.terminations`
```

Manager-Based rewards return float32 Torch tensors of shape `(num_envs,)`.
The top-level `reward` mapping is distinct from the typed `env.rewards` config
created during materialization; owner YAML authors should use `reward` as in the
current task owners.

## DR

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - Concept
  - Isaac Lab
  - Legged Gym
  - UniLab
* - Randomize friction
  - Friction `EventTerm`
  - `cfg.domain_rand.friction_range`
  - `env.events.<name>` with `func: unilab.envs.mdp.geom_friction`
* - Push robot
  - Push `EventTerm`
  - `cfg.domain_rand.push_robots`
  - `env.events.<name>` with `func: unilab.envs.mdp.push_by_setting_velocity`
* - PD gain DR
  - Gain randomization `EventTerm`
  - `cfg.domain_rand.randomize_motor_strength`
  - `env.events.<name>` with `func: unilab.envs.mdp.pd_gains`
```

Every requested event must be supported by the selected backend's
`get_dr_capabilities()`. Disable or narrow it explicitly in that backend leaf
when necessary; do not assume a shared event declaration works unchanged.

## Curriculum

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - Concept
  - Isaac Lab
  - Legged Gym
  - UniLab
* - Terrain curriculum
  - Terrain curriculum cfg
  - `cfg.terrain.curriculum`
  - `env.scene.terrain.generator.curriculum` plus an `env.curriculum` term such as `unilab.envs.mdp.terrain_levels_by_progress`
* - Command range curriculum
  - Command curriculum cfg or bespoke term
  - `update_command_curriculum`
  - `env.curriculum` with `unilab.envs.mdp.command_curriculum`
```

## See also

- {doc}`6-reward_porting`
- {doc}`../2-sim_to_sim/2-owner_yaml_swap`
- {doc}`../../4-developer_guide/2-contracts/3-task_owner`
