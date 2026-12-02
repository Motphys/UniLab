# 延迟预算

本页记录仓库中可见的延迟控制项，以及硬件上机前需要做的部署侧测量。数值预算应视为
机器人专属的测量结果，而不是 UniLab 默认值或硬件验证结果。

## 仓库中的延迟面

| 延迟面 | 配置与单位 | 行为 |
| --- | --- | --- |
| 关节位置目标延迟 | `env.actions.joint_pos.delay_min_lag` / `delay_max_lag`，整数个**物理子步** | `JointPositionAction` 延迟处理后的位置目标。 |
| G1 运动单 tick 动作延迟 | `MotionJointPositionActionCfg` 的 `simulate_action_latency`，一个**控制 tick** | 使用上一步原始动作，而非当前原始动作。 |
| 观测延迟 | 逐项 `delay_min_lag` / `delay_max_lag`，整数个**控制步** | `ObservationManager` 在闭区间内采样延迟；min=max 时为固定延迟。 |
| 观测历史 | 逐项 `history_length`，包含当前帧在内的帧数 | 存储并可选展平历史；历史本身不等于额外延迟。 |

保留的 G1 运动和 Go2 owner 将这些延迟保持为零，且未声明观测历史。它们的
`env.ctrl_dt` 为 `0.02` s（20 ms，50 Hz），但动作 `delay_*_lag` 使用 `env.sim_dt`
而非 `ctrl_dt`：Go2 的物理子步为 10 ms，G1 运动 owner 为 6.666… ms。观测或单 tick
动作延迟用 `lag * ctrl_dt` 换算，关节目标延迟用 `lag * sim_dt` 换算。

## 动作延迟

固定延迟 2 个物理子步的关节位置目标配置为：

```yaml
env:
  actions:
    joint_pos:
      delay_min_lag: 2
      delay_max_lag: 2
```

对于 G1 运动跟踪，`simulate_action_latency: true` 则每个控制 tick 选择上一步原始
动作。这是不同的机制和单位，不能把两者的 lag 计数都当作毫秒相加。把所选设置保留在
任务 owner 中并重新训练，不要事后添加仅部署侧延迟。

## 观测滞后与历史

在所选 policy group 的具体观测项上设置 `delay_min_lag` 和 `delay_max_lag`。除非训练
owner 这样配置，否则不要让指令/参考项滞后。

对于 `flatten_history_dim=true` 的拼接展平 group，无历史的项贡献其基础维度，有历史的
项贡献 `base_dim * history_length`。每项的历史帧按最旧优先展平，各项仍按声明顺序排列
（`tests/managers/test_observation_buffers_noise.py`）。

## 部署侧测量

在硬件运行时，对每个策略 tick 记录如下内容：

1. `policy_input_timestamp`
2. 每个传感器或估计器通道的源时间戳
3. `policy_output_timestamp`
4. 执行器指令的发送时间戳
5. 钳制 / 平滑前后的动作向量

将观测向量与用同一份任务 owner YAML 构建的仿真回合作对比。如果实测管线需要滤波或
缓冲，请把相匹配的行为编码到任务 owner 中并重新训练，而不是只在部署侧添加。
`scripts/benchmark/compute/` 下的合成 MLP benchmark 并不测量这条端到端
传感器到执行器通路。

## 不匹配的症状

- 使能力矩后出现接触振荡。
- 在最初几个策略 tick 期间出现动作饱和。
- 即便 ONNX 输入宽度与观测布局匹配，仍出现速度跟踪漂移。

## 另请参阅

- {doc}`6-domain_randomization`
- {doc}`7-safety_layers`
- `src/unilab/envs/mdp/actions/actions.py`
- `src/unilab/managers/observation_manager.py`
