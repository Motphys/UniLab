# 任务

任务页面按用户目标分组。确切的可运行组合由 `src/unilab/conf/` 下的 owner YAML 支撑，
并在 {doc}`../../5-reference/5-support_matrix` 中汇总。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 运动控制
:link: 1-locomotion
:link-type: doc
Go2 与 G1 核心参考 owner；Unitree production 变体在下游。
:::

:::{grid-item-card} 动作追踪
:link: 2-motion_tracking
:link-type: doc
G1 motion-tracking 参考配置。
:::

:::{grid-item-card} 操作
:link: 3-manipulation
:link-type: doc
从像素和从状态学习的 Franka Panda 抓取方块任务，移植自 MuJoCo Playground。
:::

::::

```{toctree}
:hidden:

1-locomotion
2-motion_tracking
3-manipulation
```
