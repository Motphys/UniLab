# 从 Legged Gym 迁移

Legged Gym 的 joystick command、地形课程和 RSL-RL PPO 概念可以很好地映射到 UniLab，但
环境实现不是即插即用的子类。应把任务迁入 Manager-Based owner/term 结构，并对照固定的
源 revision 验证。

## 直接对应关系

| Legged Gym | UniLab |
|---|---|
| `LeggedRobot` env 类 | `unilab.envs.manager_based_rl_env.ManagerBasedRlEnv` |
| `compute_observations()` | owner 的 `env.observations` term + `unilab.managers.observation_manager` |
| `_reward_*` 方法 | owner 顶层 `reward` term + `unilab.managers.reward_manager` |
| `command_ranges` | 任务 owner YAML 的 `env.commands` 块 |
| 地形课程 | `env.scene.terrain` 加 `env.curriculum` term；参见 {doc}`../../2-user_guide/6-terrain/1-procedural` |
| RSL-RL PPO | 上游 `rsl_rl.algorithms:PPO`，经由 `unilab.rl.adapters.rsl_rl` |

## 架构差异

- **后端选择按 owner 决定。** UniLab 支持多个进程内和外部 worker 后端，不只有 MuJoCo
  和 Motrix。使用 `--sim` 选择，并核对对应 owner 与 capability；参见
  {doc}`../2-sim_to_sim/1-backend_swap`。
- **公共生命周期基于 Torch。** observation、action、reward、reset 和 termination 值必须
  迁移到 Manager 的张量契约，不能保留 Legged Gym 类内的私有 buffer 和隐式 device 假设。
- **APPO 是独立算法。** `unilab.rl.algos.appo` 将 collector 与 learner 解耦，并使用
  V-trace off-policy 修正。它不是把现有 PPO 运行异步化且保持更新语义完全相同的包装器。
- **部署使用显式契约。** 完成策略 I/O 和 sim-to-sim 验证后，使用
  {doc}`../1-sim_to_real/1-overview` 流水线，不要直接搬移各实验室定制的部署胶水。

## 迁移清单

1. 固定源 Legged Gym revision，盘点 asset、term 顺序、observation/action 维度、command、
   reset、timing 和 DR。
2. 通过 asset hub 注册机器人资产，并在 `src/unilab/tasks/locomotion/<robot>/` 下创建任务
   模块。
3. 在 `src/unilab/conf/ppo/task/<task>/base.yaml` 中声明共享契约，再在同目录添加后端
   leaf。不要让一个后端 leaf 继承另一个。
4. 使用相同名称移植 reward term，并显式返回 float32 Torch 输出。在 `env.commands` 下配置
   `UniformVelocityCommandCfg`；`go2_joystick_flat` base owner 是当前示例。
5. 把地形迁移到 `env.scene.terrain`，把课程迁移到 `env.curriculum` 下的 term。高度场工厂
   位于 `unilab.terrains.heightfield_terrains`。
6. 注册通用 Manager-Based 工厂，并运行标准命令：

   ```bash
   uv run train --algo ppo --task <task> --sim <backend>
   ```

## 验证闸门

比较学习曲线之前，先在两种实现中回放固定 reset 和确定性动作序列。比较 observation、
总 reward、reward 分量、termination/truncation mask 和最终观测。早期分叉表示 reward、
command、reset、timing 或 DR 不匹配；参见 {doc}`../2-sim_to_sim/4-reward_parity`。

完成固定 transition 检查后，再在平地上训练 Go2 等价任务，并与源基线比较 reward 曲线。

## 另请参阅

- {doc}`1-from_isaac_lab`
- {doc}`3-from_rsl_rl`
- {doc}`5-task_config_translation`
