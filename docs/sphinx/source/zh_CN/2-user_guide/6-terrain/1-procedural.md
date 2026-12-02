# 程序化地形

程序化地形是 scene composition 能力，不是独立的 backend 模式。task owner
在 Hydra 中声明 `env.scene.terrain`；UniLab 校验配置，UniSim 的公开 backend
adapter 只在环境构建阶段物化地形。

## Owner 声明

核心可复用部分包括：

- `unilab.base.scene.SceneCfg`：`terrain` 与 scene 文件。
- `unilab.terrains` sub-terrain factory：generator 组合。

例如，owner 可以声明生成式 terrain，而不让 backend 感知任务语义。
`TerrainGeneratorCfg` 要求提供 `size`，且 `sub_terrains` 至少有一项：

```yaml
env:
  scene:
    terrain:
      hfield_name: terrain_hfield
      geom_name: floor
      generator:
        _target_: unilab.terrains.TerrainGeneratorCfg
        size: [2.0, 2.0]
        num_rows: 2
        curriculum: true
        seed: 42
        sub_terrains:
          flat:
            _target_: unilab.terrains.HfFlatTerrainCfg
            proportion: 1.0
```

UniLab 在 `src/unilab/base/terrain.py` 中持有运行时地形 spawn 状态；UniSim
持有 generator 组合与 backend materialization。该声明是集成示例，不是
`src/unilab/conf` 中现成的注册 owner；`tests/base/test_terrain.py` 直接构造了
等价的类型化配置。

## 物化边界

`registry.make(...)` 期间：

1. Hydra 将选中的 owner 物化为 `ManagerBasedRlEnvCfg`。
2. `create_backend` 解析所需机器人资产，并将 `SceneCfg` 传给选中的 UniSim
   backend。
3. 实现公开 scene materializer 的 backend 生成 terrain matrix、origins、hfield
   与合并后的 scene model。当前测试覆盖 MuJoCo 和 Motrix 的物化。
4. task owner 自行持有 scanner binding 与缓存 ID。

step 和 reset 不解析机器人 XML，也不检查 asset metadata；它们只消费缓存
ID 和公开 backend capability。如果 backend 声明了生成式 terrain，却未返回
`SimBackend.get_terrain_spawn_data()` 元数据，`src/unilab/base/terrain.py` 会
fail closed。

## Owner 集成

选择声明了 `env.scene.terrain` 的 task owner，然后通过 Hydra 调整 terrain
网格与 seed：

```text
env.scene.terrain.generator.num_rows=4
env.scene.terrain.generator.seed=42
```

## 运行时课程

启用 `env.scene.terrain.generator.curriculum=true` 后，`env.scene.terrain`
暴露形状为 `(num_rows, num_cols, 3)` 的 `terrain_origins`、逐环境的
`terrain_levels` 与 `terrain_types`，以及选中的 `env_origins`。原点 tensor
原地更新，因此 root reset 和缓存的 command 引用无需重建地形几何即可看到新 tile。

在 owner YAML 中添加进度项，按训练进度开放地形行：

```yaml
curriculum:
  terrain_levels:
    func: unilab.envs.mdp.terrain_levels_by_progress
    params:
      steps: 10000
```

每次 reset 时，该项仅为正在 reset 的环境从已开放的行中采样等级，保持其地形
类型不变，并在 root-state reset 事件之前更新原点。`steps` 必须是正整数。配置
`unilab.envs.mdp.reset_root_state_uniform` 等 root reset 项，将机器人放置到选中的
原点。

## 核心验证

```bash
uv run pytest tests/terrains tests/base/test_terrain.py tests/utils/test_xml_utils.py -q
```

这些测试覆盖 terrain generator、运行时课程和 backend materialization 边界；缺少可选
仿真依赖时，对应的物化用例可能跳过。
