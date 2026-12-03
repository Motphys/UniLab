# 仿真到真机故障排查

一本 症状 → 可能原因 → 检查 的手册。

## 高频关节振荡 / "嗡鸣"

| 可能原因 | 检查 | 下一步 |
|---|---|---|
| 状态估计器速度偏置 | 如果 actor 使用 `base_lin_vel`，将其与独立测量比较 | 调整估计器，或按部署估计器可提供的观测重新训练 |
| PD 增益与训练不同 | 将驱动器 Kp/Kd 与场景标称增益及 owner 的 `env.events.pd_gains` 范围比较 | 匹配训练值，或按实测增益变化重新训练 |
| 动作延迟与训练不同 | 将实测目标延迟与 `delay_min_lag` / `delay_max_lag`（物理子步）或 G1 运动的 `simulate_action_latency`（一个控制 tick）比较 | 用正确单位匹配实测延迟并重新训练 |
| 速度噪声与训练不同 | 将编码器噪声与 `env.observations.<group>.terms.joint_vel.noise` 比较 | 调整所选 owner 的噪声模型；`UniformNoiseCfg` 使用 `n_min` / `n_max`，不存在 `joint_vel_noise_std` 配置键 |

## 站立 / 行走时漂移

| 可能原因 | 检查 | 下一步 |
|---|---|---|
| IMU 偏置未标定 | 在机器人静止时记录陀螺仪输出 | 按机器人/SDK 的标定流程操作；UniLab 不定义通用的 30 秒标定 |
| 足端接触分类错误 | 在所选任务使用接触时检查接触事件时间戳 | 验证部署侧接触来源及任何阈值滞回 |

## 策略在仿真中成功，在硬件上立即跌倒

首先检查以下契约错误：

1. **关节顺序被调换。** 检查 `policy.onnx` 的输入/输出宽度，并将电机驱动器顺序与
   `env.scene.entities.robot.joint_names`、`actuator_names` 及所选的
   `env.scene.model_file` 对照。
2. **动作缩放或单位不匹配。** 原始 actor 输出不一定归一化到 [-1, 1]。向驱动器发送
   以弧度为单位的关节位置目标之前，应用所选 owner 的 `env.actions.joint_pos.scale`、
   默认偏移以及任何运动/编码器偏置约定。
3. **观测布局不匹配。** 将硬件向量与 `env.policy_observation_group` 指定的 group
   比较——依次检查分项顺序、缩放和任何逐项历史顺序。

## 策略在 MuJoCo 中成功但在 Motrix 中失败（或反之）

那是一个**仿真到仿真**问题，而不是仿真到真机。见
{doc}`../2-sim_to_sim/3-contact_and_friction_alignment` 与
{doc}`../2-sim_to_sim/4-reward_parity`。

## 提交 bug 报告前应捕获什么

- 完整的硬件轨迹（整段运行的 `obs / action / wall_clock`）。
- 所选运行的 `run_config.json`；默认运行目录位于
  `logs/<algo_log_name>/<task_name>/<run>/`。
- `policy.onnx`，以及训练它所用的确切任务 owner YAML 路径。
- 从该检查点生成、显式记录种子的仿真回合视频：

  ```bash
  uv run eval --algo <algo> --task <task> --sim <backend> \
    --load-run -1 --render-mode record algo.seed=<seed>
  ```

- 如果有的话，该运行所在 commit 与 `main` 之间的 `git diff`。

## 另请参阅

- {doc}`1-overview`
- {doc}`7-safety_layers`
- {doc}`8-latency_budget`
