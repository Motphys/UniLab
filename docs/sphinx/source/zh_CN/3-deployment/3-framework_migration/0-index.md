# 框架迁移

把已有的任务或训练流程，从相邻的 RL 框架迁移进 UniLab 的 contract 驱动布局。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 从 Isaac Lab 迁移
:link: 1-from_isaac_lab
:link-type: doc
保留 Manager-Based term 结构，适配 Hydra 配置、Torch 执行和场景访问。
:::

:::{grid-item-card} 从 Legged Gym 迁移
:link: 2-from_legged_gym
:link-type: doc
把基于类的环境迁移到 Manager-Based `TorchEnv` contract。
:::

:::{grid-item-card} 从 RSL-RL 迁移
:link: 3-from_rsl_rl
:link-type: doc
通过 UniLab 适配器使用上游 `OnPolicyRunner`，并单独理解 APPO。
:::

:::{grid-item-card} 从 skrl 迁移
:link: 4-from_skrl
:link-type: doc
映射算法入口与配置归属。
:::

:::{grid-item-card} 配置翻译
:link: 5-task_config_translation
:link-type: doc
对照各配置中常见字段的归属关系。
:::

:::{grid-item-card} Reward 移植
:link: 6-reward_porting
:link-type: doc
在不破坏 env/backend contract 的前提下移植 reward 项。
:::

:::{grid-item-card} 从 unilab-rl（`uni_rl`）迁移
:link: 7-from_unilab_rl
:link-type: doc
RL 栈并入 `unilab.rl` 后的 import 路径与安装映射。
:::

::::

```{toctree}
:hidden:

1-from_isaac_lab
2-from_legged_gym
3-from_rsl_rl
4-from_skrl
5-task_config_translation
6-reward_porting
7-from_unilab_rl
```
