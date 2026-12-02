# 高度场导入

高度场地形通过 `SceneCfg` 和地形生成器进行配置，然后在 init 路径上由后端实例化。
当前覆盖的路径从程序化子地形生成合并的 heightfield PNG，并不是用户自备高度图的
通用导入器。当前物化测试覆盖 MuJoCo 和 Motrix。

## 需要阅读的文件

- `src/unilab/terrains/heightfield_terrains.py`
- `unisim.terrain.generator`
- `tests/utils/test_xml_utils.py`
- `unisim.backend.mujoco.xml`
- `unisim.backend.motrix.scene`

## 冒烟命令

```bash
uv run pytest tests/utils/test_xml_utils.py \
  -k materialize_hfield_attached_scene
```

该命令同时选择 MuJoCo 和 Motrix 物化测试；缺少 Motrix 可选仿真依赖时，对应用例会跳过。

高度扫描的 ID 和偏移在 env 初始化期间缓存；热路径调用后端高度 scanner contract，而不是解析 XML 或 asset 元数据。
