# 任务配置翻译速查表

并排列出常见 Isaac Lab / Legged Gym 概念及其当前 UniLab owner 声明。UniLab 列展示
canonical 路径，不展示历史兼容 alias。

## Env 级别

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - 概念
  - Isaac Lab
  - Legged Gym
  - UniLab
* - Action scale
  - env/action cfg 上的 `action_scale`
  - env 类中的 `action_scale`
  - `env.actions.<term>.scale`
* - 控制 decimation
  - `decimation` 和仿真 dt
  - `cfg.control.decimation` 和仿真 dt
  - `env.ctrl_dt / env.sim_dt`（运行时要求整数比）
* - Episode 长度（秒）
  - `episode_length_s`
  - `cfg.env.episode_length_s`
  - `env.max_episode_seconds`
* - 默认关节状态
  - `init_state.joint_pos`
  - `default_joint_angles`
  - 由 `env.scene.default_keyframe_name` 选择的任务/机器人 keyframe，或资产侧默认值
* - 观测噪声
  - Observation term noise cfg
  - `cfg.noise.add_noise`
  - `env.observations.<group>.terms.<term>.noise`
```

## Reward 与 termination

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - 概念
  - Isaac Lab
  - Legged Gym
  - UniLab
* - Reward 项注册
  - `RewardManager` cfg
  - `_reward_*` 方法
  - 注入 Manager reward 配置的顶层 `reward.<name>` mapping
* - Reward 权重
  - `RewTerm(weight=…)`
  - `reward_scales.<name>`
  - `reward.<name>.weight`
* - 终止惩罚
  - Reward 与 termination cfg
  - `_reward_termination`
  - 使用 `unilab.envs.mdp.is_terminated` 的 `reward.<name>`，终止信号位于 `env.terminations`
```

Manager-Based reward 返回形状为 `(num_envs,)` 的 float32 Torch 张量。顶层 `reward`
mapping 与物化时创建的 typed `env.rewards` 配置不同；owner YAML 作者应按照当前任务 owner
使用 `reward`。

## DR

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - 概念
  - Isaac Lab
  - Legged Gym
  - UniLab
* - 随机化摩擦
  - 摩擦 `EventTerm`
  - `cfg.domain_rand.friction_range`
  - `env.events.<name>`，设置 `func: unilab.envs.mdp.geom_friction`
* - 推搡机器人
  - Push `EventTerm`
  - `cfg.domain_rand.push_robots`
  - `env.events.<name>`，设置 `func: unilab.envs.mdp.push_by_setting_velocity`
* - PD 增益 DR
  - 增益随机化 `EventTerm`
  - `cfg.domain_rand.randomize_motor_strength`
  - `env.events.<name>`，设置 `func: unilab.envs.mdp.pd_gains`
```

每个请求的 event 都必须受所选后端的 `get_dr_capabilities()` 支持。必要时在该后端 leaf
中显式禁用或收窄，不能假设共享 event 声明可以原样工作。

## Curriculum

```{list-table}
:header-rows: 1
:widths: 20 25 25 30

* - 概念
  - Isaac Lab
  - Legged Gym
  - UniLab
* - 地形课程
  - Terrain curriculum cfg
  - `cfg.terrain.curriculum`
  - `env.scene.terrain.generator.curriculum` 加 `env.curriculum` term，例如 `unilab.envs.mdp.terrain_levels_by_progress`
* - 命令范围课程
  - Command curriculum cfg 或定制 term
  - `update_command_curriculum`
  - `env.curriculum` 加 `unilab.envs.mdp.command_curriculum`
```

## 另请参阅

- {doc}`6-reward_porting`
- {doc}`../2-sim_to_sim/2-owner_yaml_swap`
- {doc}`../../4-developer_guide/2-contracts/3-task_owner`
