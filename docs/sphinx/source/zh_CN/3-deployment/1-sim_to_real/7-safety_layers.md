# 硬件安全层

策略在训练契约下产生动作。部署侧安全层应位于**策略输出与电机驱动器之间**，在契约
违例成为执行器指令之前将其拒绝。以下是设计检查清单，不是 UniLab 已实现或已在硬件上
验证的安全保证。

## 建议的部署侧组件

```{list-table}
:header-rows: 1
:widths: 30 70

* - 层
  - 职责
* - 模式检查
  - 检查动作的 dtype、形状和有限值，拒绝 NaN / Inf。
* - 范围钳制
  - 将每个关节目标钳制到经过验证的部署侧关节限位。
* - Δ 钳制
  - 使用部署控制器拥有的阈值，拒绝或钳制逐步的动作增量。
* - 速率限制
  - 在钳制后施加经过验证的变化率限制。
* - 看门狗
  - 动作过期时进入控制器定义且已验证对机器人安全的状态；不要假定保持最后目标必然安全。
* - 姿态监控
  - 横滚 / 俯仰超出经过验证的运行包络时触发故障。
* - 操作员停止
  - 提供独立的停止通路，并依据机器人/控制器安全设计验证其切断力矩的行为。
```

## 安全层位于何处

```{mermaid}
flowchart LR
    P[Policy ONNX] --> S[Deploy-side safety layer]
    S -->|checked target| D[Motor driver]
    D -->|encoder + IMU| Pre[Observation builder]
    Pre --> P
    S -.->|fault| OP[Operator UI]
    OP -.->|stop path| D
```

把硬实时的安全检查放在部署控制器中，而不是训练脚本里。仓库不实现生产级电机驱动器
安全回路、看门狗、姿态监控或急停。软件钳制和策略检查不能替代独立设计的安全功能。

训练侧 `BaseAction` 会检查动作张量的形状、dtype 和设备，并记录有限值判定。只有配置
`clip` 时才对仿射输出钳制；保留的 G1/Go2 owner 未配置该键。这些检查不构成硬件安全
保证。

## 动作映射的输入

从所选 owner 和 composed 场景派生部署侧映射：

| 量 | 权威来源 |
| --- | --- |
| 动作缩放 | `env.actions.joint_pos.scale`，可以是标量或按 actuator 解析的正则 → 数值映射 |
| 默认关节角 | `use_default_offset: true` 和场景的 `default_keyframe_name`（当前 G1 owner 为 `stand`，Go2 为 `home`） |
| 关节限位 | composed 场景中的关节范围；它们不会自动成为部署侧动作钳制 |
| 标称 `kp` / `kd` | composed 机器人 XML 中 position actuator 的 `kp` / `kv`，以及任何已启用的 `env.events.pd_gains` reset 随机化 |

必须原样复现 owner 解析后的逐 actuator 缩放，标量与正则映射型 owner 不可互换。对于
G1 运动跟踪，还要处理运动和编码器偏置项。避免把数值手工复制到另一处，使其与所选资产
和运行配置静默漂移。

## 交接测试

在把 策略 → 安全层 → 电机 集成起来之前，先隔离测试安全层。以下是建议的部署侧测试，
不是 UniLab 已在硬件上运行的测试：

1. 注入一个 NaN 动作，验证该指令被拒绝。
2. 注入一个超范围的关节目标，验证钳制使用经过验证的关节限位。
3. 在运行途中切断策略输入，验证控制器进入其配置的安全状态。

## 另请参阅

- {doc}`5-onnx_runtime`
- {doc}`9-troubleshooting`
- {doc}`2-g1_whole_body`
