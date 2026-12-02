# Go2 运动部署

本页描述保留的 `go2_joystick_flat` reference owner。UniLab 不为本页提供 Go2
硬件运行时或硬件验证结果。

## 观测契约

当前 PPO/APPO/SAC/FlashSAC owner 在 `env.observations.policy.terms` 中按以下顺序
声明观测项。对于 12 自由度机器人，展平后的 actor 输入为 49 维；仍应对照所选
composed owner 和 ONNX 输入确认，而不要把这个总数当作永久常量。

```{list-table}
:header-rows: 1
:widths: 30 15 55

* - 观测项
  - 维度
  - 硬件来源
* - `base_ang_vel`
  - 3
  - IMU 陀螺仪，rad/s
* - `projected_gravity`
  - 3
  - 根据 IMU 姿态投影到基座坐标系的重力向量
* - `joint_pos`
  - 12
  - 相对 `home` keyframe 的编码器位置，rad
* - `joint_vel`
  - 12
  - 编码器速度，rad/s
* - `actions`
  - 12
  - 上一步原始策略输出
* - `command`
  - 3
  - 操作者指令 `(vx, vy, ωz)`，单位依次为 m/s、m/s、rad/s
* - `gait_phase`
  - 4
  - 按配置频率生成的四个足端相位值
```

::::{admonition} actor 与 critic 输入不同
:class: warning
这些 owner 中的 `base_lin_vel` 仅供 critic 使用，足端接触则用于奖励项，而非 actor
观测。不要把它们追加到部署侧 actor 输入。如果任务变体修改了观测项，应改为复现该变体
所选的 policy group。
::::

## 另请参阅

- {doc}`5-onnx_runtime`
- {doc}`6-domain_randomization`
- {doc}`../../2-user_guide/4-tasks/1-locomotion`
