# 部署

一本实操手册，帮助你将 UniLab 策略跨硬件、仿真后端与源框架迁移。每篇教程都遵循
相同的结构：

1. **你从什么开始** —— 训练好的产物与配置。
2. **要改什么** —— 代码、YAML 与资产中最小的一组改动。
3. **如何验证** —— 具体的命令与检查点。

## 选择你的路线

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 🤖 仿真 → 真机
:link: 1-sim_to_real/0-index
:link-type: doc
:class-card: sd-shadow-md

为 G1 / Go2 上机准备训练好的策略，包含 ONNX 导出与部署侧契约检查。
:::

:::{grid-item-card} 🔀 仿真 → 仿真
:link: 2-sim_to_sim/0-index
:link-type: doc
:class-card: sd-shadow-md

通过 owner YAML 在受支持的后端之间迁移，并分别验证策略 I/O、物理、reward 和回放。
:::

:::{grid-item-card} 🔁 框架迁移
:link: 3-framework_migration/0-index
:link-type: doc
:class-card: sd-shadow-md

从 Isaac Lab / Legged Gym / rsl_rl / skrl / unilab-rl 迁移任务。
:::

::::

---

## 🤖 仿真 → 真机

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} 🗺 总览与上机前检查
:link: 1-sim_to_real/1-overview
:link-type: doc
端到端流程 + go/no-go 清单。
:::

:::{grid-item-card} 🦿 G1 全身
:link: 1-sim_to_real/2-g1_whole_body
:link-type: doc
29 自由度人形；运动跟踪部署。
:::

:::{grid-item-card} 🐕 Go2 运动
:link: 1-sim_to_real/3-go2_locomotion
:link-type: doc
Go2 joystick-flat 部署。
:::

:::{grid-item-card} 📦 ONNX 导出与运行时
:link: 1-sim_to_real/5-onnx_runtime
:link-type: doc
训练回放导出、ONNX Runtime 检查以及部署原型输入。
:::

:::{grid-item-card} 🎲 仿真到真机的 DR
:link: 1-sim_to_real/6-domain_randomization
:link-type: doc
按优先级排序的 DR 配方。
:::

:::{grid-item-card} 🛡 安全层
:link: 1-sim_to_real/7-safety_layers
:link-type: doc
软限位、EMA、急停、看门狗。
:::

:::{grid-item-card} ⏱ 延迟与观测滞后
:link: 1-sim_to_real/8-latency_budget
:link-type: doc
训练侧的延迟旋钮与部署侧的测量检查。
:::

:::{grid-item-card} 🔧 故障排查
:link: 1-sim_to_real/9-troubleshooting
:link-type: doc
症状 → 原因 → 修复速查手册。
:::

::::

---

## 🔀 仿真 → 仿真

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} 🤔 后端切换
:link: 2-sim_to_sim/1-backend_swap
:link-type: doc
用 `--algo`、`--task` 和 `--sim` 选择 owner。
:::

:::{grid-item-card} 📝 Owner YAML 切换
:link: 2-sim_to_sim/2-owner_yaml_swap
:link-type: doc
新增后端 leaf，避免跨后端继承。
:::

:::{grid-item-card} 🔬 接触与摩擦对齐
:link: 2-sim_to_sim/3-contact_and_friction_alignment
:link-type: doc
:::

:::{grid-item-card} ⚖ 奖励一致性检查
:link: 2-sim_to_sim/4-reward_parity
:link-type: doc
:::

:::{grid-item-card} 🎞 回放与快照
:link: 2-sim_to_sim/5-playback_and_snapshot_differences
:link-type: doc
:::

:::{grid-item-card} 🚫 已知能力缺口
:link: 2-sim_to_sim/6-capability_gaps
:link-type: doc
:::

:::{grid-item-card} 🛡 跨后端配置守卫
:link: 2-sim_to_sim/7-config_guard
:link-type: doc
在 checkpoint 回放前验证训练时的策略契约。
:::

::::

---

## 🔁 框架迁移

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} 来自 **Isaac Lab**
:link: 3-framework_migration/1-from_isaac_lab
:link-type: doc
Manager-Based term → Torch runtime 与 Hydra owner。
:::

:::{grid-item-card} 来自 **Legged Gym**
:link: 3-framework_migration/2-from_legged_gym
:link-type: doc
基于类的环境 → Manager-Based TorchEnv。
:::

:::{grid-item-card} 来自 **rsl_rl**
:link: 3-framework_migration/3-from_rsl_rl
:link-type: doc
直接集成上游 `OnPolicyRunner`；APPO 是独立算法。
:::

:::{grid-item-card} 来自 **skrl**
:link: 3-framework_migration/4-from_skrl
:link-type: doc
算法覆盖范围与取舍。
:::

:::{grid-item-card} 📋 配置翻译速查表
:link: 3-framework_migration/5-task_config_translation
:link-type: doc
逐字段对照表。
:::

:::{grid-item-card} 📒 奖励移植手册
:link: 3-framework_migration/6-reward_porting
:link-type: doc
以 UniLab 风格表达常见奖励项。
:::

:::{grid-item-card} 来自 **unilab-rl**
:link: 3-framework_migration/7-from_unilab_rl
:link-type: doc
将 `uni_rl` import 和安装方式迁移到 `unilab.rl` 与 `unirl` extra。
:::

::::

```{toctree}
:hidden:
:caption: Deployment

1-sim_to_real/0-index
2-sim_to_sim/0-index
3-framework_migration/0-index
```
