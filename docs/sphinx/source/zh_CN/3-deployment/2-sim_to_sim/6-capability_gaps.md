# 能力缺口

本页记录当前回放、地形和 DR 契约中一组有测试证据的缺口。任务支持仍需要
owner YAML、注册信息和运行时证据。

## 回放与高度扫描

```{list-table}
:header-rows: 1
:widths: 30 14 14 18 24

* - 能力
  - MuJoCo
  - MJWarp
  - Motrix
  - Genesis
* - `supports_physics_state_playback`
  - 是
  - 是
  - 是
  - 是
* - `supports_native_interactive_renderer`
  - 否
  - 否
  - 有条件
  - 是
* - `supports_native_video_capture`
  - 否
  - 否
  - 有条件
  - 是
* - `bind_height_scanner(...)`
  - 是
  - 否
  - 是
  - 否
```

Motrix 在 whole-model-variant 模式下关闭两个原生渲染标志。虽然 Genesis 适配器声明支持
物理状态回放，顶层 CLI 当前仍拒绝 Genesis 的 `eval --render-mode viser`，并指引用户使用
原生渲染器。这些差异由 UniSim 适配器、`src/unilab/cli.py` 以及
`tests/base/test_mjwarp_playback.py`、`tests/base/test_mjwarp_capabilities.py`、
`tests/base/test_genesis_backend.py`、`tests/base/test_motrix_backend_options.py`
等测试共同定义。

## DR 是运行时能力集合

基础接口存在 `apply_interval_randomization(...)`，不表示每个 DR 字段都已实现。必须检查
具体后端的 `get_dr_capabilities()`，并在冷路径绑定每个请求的 term。缺少 capability 时
会 fail closed，不会成为只发警告的 no-op。

当前 owner 示例显式记录了这些缺口：

- SAC/FlashSAC G1 motion owner 在 Genesis 上禁用 `foot_friction`，因为缺少所需的逐环境
  geom 摩擦操作。
- Motrix G1 motion owner 禁用 `push_robot`；MJWarp owner 把角速度 push 分量收窄为零，
  因为缺少该能力。
- Motrix 的位置执行器增益和 geom 摩擦支持取决于运行时 capability 检测，并非所有模式下
  都普遍可用。

禁用或收窄 event 可以形成有效的训练配置，但会改变训练分布，不等同于物理或 reward
一致性。应在 owner 中记录该差异，并重新执行名义和随机化条件下的一致性检查。

## 契约与配置审计的边界

配置守卫只覆盖选定的策略 I/O 字段，不覆盖所有后端特性。
`scripts/audit_sim2sim_contracts.py` 同样只比较其配置的后端对，没有适用后端对时报告
`N/A`。这些结果都不能证明任务的传感器、地形、DR、接触、渲染器或收敛得到支持。

接口以 `unisim.backend.base` 为准，实现证据以具体 UniSim 适配器和 `tests/base/` 为准，
支持声明以生成的支持矩阵为准。capability 变化时，应更新适配器、测试和相关支持证据，
不能把本页当作唯一事实来源。

## 另请参阅

- {doc}`1-backend_swap`
- {doc}`5-playback_and_snapshot_differences`
- {doc}`7-config_guard`
- {doc}`../../4-developer_guide/2-contracts/2-backend_contract`
