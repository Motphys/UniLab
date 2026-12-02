# 地形

地形支持由共享生成器、scene 配置和 backend 物化契约提供。当前
`src/unilab/conf` 下没有已注册 owner 声明 `env.scene.terrain`；以下示例是有
生成器、物化和 Manager 运行时测试支撑的集成方式，不是现成任务 owner 的用法。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 程序化地形
:link: 1-procedural
:link-type: doc
为崎岖地形任务配置并实例化生成的高度场。
:::

:::{grid-item-card} 高度场导入
:link: 2-heightfield_import
:link-type: doc
查找高度场支撑的场景实例化所需的文件与冒烟命令。
:::

::::

```{toctree}
:hidden:

1-procedural
2-heightfield_import
```
