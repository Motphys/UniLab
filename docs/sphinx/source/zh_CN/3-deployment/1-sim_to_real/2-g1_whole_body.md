# 硬件上的 G1 全身运动跟踪

::::{admonition} 硬件目标
:class: note
Unitree G1 人形机器人（29 自由度变体）。关节顺序来自任务 owner 的场景
（`src/unilab/assets/robots/g1/scene_flat.xml`，按 actuator 顺序）；在硬件上机前请
先核对该顺序与你的 SDK 电机索引是否一致。
::::

本指南说明 G1 运动跟踪策略在硬件上所期望的**观测与动作契约**。仓库不提供 G1 部署侧
运行时——硬件侧回路由你实现，本页告诉你它必须复现哪些内容。

## 0. 验证你的仿真侧检查点

```bash
# Replay the policy headlessly and produce a video.
uv run eval --algo ppo --task g1_motion_tracking --sim mujoco --load-run -1 \
  --render-mode record
```

在视频中要关注：

- 被跟踪的各 body 跟随参考运动，没有大的不连续。
- 关节速度与动作保持有限且在预期范围内。
- 接触时序看起来与参考运动一致。

如果其中任何一项不对，请在硬件上机前修复仿真侧检查点。

## 1. 先导出，再从 owner YAML 读取契约

通过训练回放路径导出 `policy.onnx`，使用产出该检查点的同一任务 owner：

```bash
uv run eval --algo ppo --task g1_motion_tracking --sim mujoco --load-run -1
```

当前 29 自由度 G1 运动跟踪 owner 的 actor 输入为 160 维。应从 composed config 和
ONNX 计算图读取宽度，而不要把这个数字当作永久常量。对于展平的 group，每个观测项
贡献其当前维度；只有配置了展平历史时才乘以 `history_length`，置为 `null` 的项会被
丢弃。当前 G1 运动 owner 未声明观测历史。

## 2. 观测契约

保留的 owner 中，`env.policy_observation_group` 为 `actor`，
`env.observations.actor.terms` 按以下顺序声明观测项：

```{list-table}
:header-rows: 1
:widths: 30 15 55

* - 观测项
  - 维度
  - 硬件上的来源
* - `command`
  - 58
  - 当前参考帧的关节位置（29，rad），随后是关节速度（29，rad/s）
* - `motion_anchor_pos_b`
  - 3
  - 运动锚点相对位置项，m
* - `motion_anchor_ori_b`
  - 6
  - 运动锚点的六分量相对朝向
* - `base_lin_vel`
  - 3
  - 骨盆坐标系线速度估计，m/s
* - `base_ang_vel`
  - 3
  - IMU 陀螺仪（`params.sensor_name: torso_gyro`），rad/s
* - `joint_pos`
  - 29
  - 相对场景默认值与 `joint_default_bias` 的测量位置，rad；SAC/FlashSAC 还会加上编码器偏置
* - `joint_vel`
  - 29
  - 测量的关节速度，rad/s
* - `actions`
  - 29
  - 上一步原始 actor 输出
```

当前 owner 中这些项都只有单帧。如果自定义 owner 添加逐项历史，`ObservationManager`
会在每项内按**最旧优先**展平，再按声明顺序拼接各项
（`tests/managers/test_observation_buffers_noise.py`）。必须原样复现缩放和历史；
仅供 critic 的 body 项不属于 actor 输入。

## 3. 执行器接口

基础映射为 `action * scale + default_joint_pos`。对于
`MotionJointPositionAction`，实际施加的目标还会加上 motion command 的
`joint_default_bias` 并减去编码器偏置。部署控制器应在目标到达电机驱动器之前，将其
钳制到经过验证的关节限位；UniLab 不执行这种硬件侧钳制。

- `scale` 即 `env.actions.joint_pos.scale`。当前 PPO/APPO 运动 owner 使用 `0.25`，
  当前 SAC/FlashSAC 运动 owner 使用 `2.0`。其他动作项可能使用按 actuator 解析的
  正则 → 数值映射，因此必须复现所选 owner 解析后的向量。
- `default_joint_pos` 来自 `use_default_offset: true` 和 `stand` keyframe。所选 owner
  使用运动/编码器偏置项时，不得省略这些项。
- 关节限位和 position actuator 的标称 `kp` / `kv` 来自 composed 场景及其包含的
  机器人 XML。启用 `env.events.pd_gains` 时，增益可在 reset 时改变。

除非启用动作延迟设置，训练侧直接施加目标，不做平滑。仅在部署侧增加平滑或滤波会改变
闭环契约；必须在仿真中复现并重新验证，然后再用于硬件。

## 4. 参考运动同步

`MotionCommand` 读取 `env.commands.motion.params.motion_file` 选择的 NPZ（保留的
owner 当前为 `motions/g1/dance1_subject2_part.npz`）。
`unilab.tasks.motion_tracking.common.motion_loader` 要求提供 `fps`、`joint_pos`、
`joint_vel` 和 body 轨迹数组。command 推进的是参考**帧索引**，其 58 个数值是该帧的
关节位置与速度；该任务没有 `(sin φ, cos φ)` 形式的 motion command 输入。

当前 owner 使用 `env.ctrl_dt: 0.02`（20 ms，50 Hz）。硬件运行时必须按训练时的控制
时序复现所选参考帧序列和锚点观测。UniLab 不提供部署侧墙钟同步器、通信恢复策略或半速
运动映射；这些都需要部署侧自行实现，并在仿真中重新验证。

## 5. 安全层

硬件侧：建议检查清单见 {doc}`7-safety_layers`。G1 的具体事项：

- 在应用动作缩放之前拒绝非有限动作与形状不匹配。
- 根据 composed 场景和机器人硬件约束得到经过验证的限位，并据此钳制生成的目标。
- 把看门狗、姿态监控以及操作员停止阈值保留在部署控制器中，并独立于策略对它们进行
  测试。

## 6. 闭环上机序列

以下是部署侧建议流程，不是 UniLab 已在硬件上验证的安全规程：

1. **仅观测，机器人有支撑**。策略运行，但执行器关闭力矩。确认观测管线。
2. **在物理支撑下使能力矩**。仅在机器人/控制器运行限值内施加指令，确认动作映射。
3. **有支撑的闭环运动**。保持参考帧时序与训练一致。
4. **仅在独立安全检查通过后减少支撑**。始终处于经过验证的运行包络内。

不要跳过仅观测阶段：轴顺序、关节顺序以及 `actions` 接线错误在这一阶段最容易被
抓出来。

## 7. 应记录什么

为每一步记录**完整的观测向量**、**完整的动作向量**与**墙钟**。把第一段硬件观测窗口
与用同一份 owner YAML 构建的仿真回合作对比——这个 diff 比任何奖励检查都更快定位
单位、坐标系与顺序错误。

## 另请参阅

- {doc}`5-onnx_runtime`
- {doc}`6-domain_randomization`
- {doc}`8-latency_budget`
- {doc}`7-safety_layers`
- {doc}`../../2-user_guide/4-tasks/2-motion_tracking`
