# 域随机化


本页仅描述仓库中已注册任务的域随机化现状。所有结论都来自代码；不从设计意图推断任何内容。

Manager-Based event term 是唯一 DR 声明路径：

- **Manager-Based（Compatible）任务**：reset / interval 随机化通过 owner YAML 中的 Hydra `events:` manager term 声明；reset 生命周期的 event 在 reset 时采样，interval 生命周期的 event 在 step 之间施加扰动。例如 `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml` 的 `events:` 段。

Manager-Based 生命周期如下：

- construction 路径：固定 model/tool identity 在 backend 构造前附加到 `SceneCfg`。
- reset 路径：event term 在 `ResetStateTransaction` 中组合写入，经 backend 持有的 packed reset transaction（`SimBackend.bind_packed_reset()`）一次提交。
- interval 路径：event term 通过公开契约提交 backend 持有的 interval plan。

这三条路径对应三个生命周期类别：

- **construction 生命周期 identity**：固定 model/tool variant 及其 immutable env assignment，只在 backend construction/materialization 期间生效。
- **reset 生命周期 DR**：不改变模型 identity，只在同一模型内改变参数或 reset 状态的项，例如 `base_mass_delta`、`base_com_offset`、`gravity`、`kp`、`kd`，以及 backend 显式声明支持的 geometry/model 字段。
- **interval 生命周期 DR**：step 之间的外部扰动，例如 push。

## 状态结论

1. reset/interval 随机化由 owner YAML 中的 `events:` manager term 声明，并由 manager 生命周期统一执行。
2. Manager-Based owner 通过 Hydra command/event term 声明 reset 行为。G1 motion reset 扰动归 device-resident `MotionCommandCfg` 所有，task owner 另加 `EventTermCfg` reset 与 interval term。
3. `TensorResetRandomizationPayload`（torch-first 的 reset payload）表达 curated reset terms；backend 必须在统一能力集中声明每个请求 term，并拥有派生量与设备执行义务。
4. backend 能力取决于实际模型和运行时 API。当前 Motrix 测试覆盖 `base_mass_delta`、`base_com_offset`、`gravity`、`kp`、`kd` 和 interval push；kp/kd 增益覆盖还要求模型全部使用 position actuator。这不是所有 Motrix 能力的共同前提。
5. 固定 mesh/tool identity 由 `env.fixed_model_variants` 声明；reset-time geometry 字段仍位于 backend capability 声明之后，且不会改变该 identity。

## Owner 清单

任务名本身不能唯一确定 DR：共享 base owner 与 algo/backend 叶子配置可能不同。下表只描述指定 owner，不把它当作所有算法通用的矩阵。

| Owner | Reset/startup 随机化 | Interval 随机化 | 证据 |
| --- | --- | --- | --- |
| Go2 共享 base | root-state reset、command 采样，以及经 `pd_gains` 的 kp/kd | 无 | `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml` |
| Go2 FlashSAC MuJoCo 叶子 | 继承 base 项，并增加 base 质量、质心和零宽度 gravity 项 | 每 15 s 一次线速度 push | `src/unilab/conf/flashsac/task/go2_joystick_flat/mujoco.yaml` |
| G1 walk 共享 base | root-state reset、command 与 gait-phase 采样，以及经 `pd_gains` 的 kp/kd；PPO MJWarp 叶子禁用 `pd_gains` | 无 | `src/unilab/conf/ppo/task/g1_walk_flat/base.yaml`、`src/unilab/conf/ppo/task/g1_walk_flat/mjwarp.yaml` |
| G1 motion SAC/FlashSAC 共享 base | motion-command 位姿/速度采样，以及质心、encoder bias、足部摩擦 event term | 六轴速度 push；Motrix 叶子禁用 | `src/unilab/conf/sac/task/g1_motion_tracking/base.yaml`、`src/unilab/conf/flashsac/task/g1_motion_tracking/base.yaml` |

## 当前 DR 的能力与边界

owner YAML 声明 event term；`ResetStateTransaction` 组合 selected rows 并校验
shape；UniSim backend 声明并应用 curated payload。task-specific reset 采样仍由
command/event term 拥有：

- `G1MotionTracking` 的 pose / velocity / joint noise 归 manager command 所有。
- 固定 model/tool identity 是 construction-time，不是 reset-time DR。

未显式声明支持的后端能力会 fail closed；不存在过滤或静默回退。

## Reset gravity 用法

`gravity` 是 reset 生命周期 DR：每次 reset 按选中环境采样完整的三维 gravity
向量 `(gx, gy, gz)`，并通过 `TensorResetRandomizationPayload.gravity` 提交。请通过调用
`randomize_physics_scene_gravity` 的 reset `EventTermCfg` 配置；不支持的后端
fail closed。建议从较小倾斜范围开始，避免早期训练任务不可学习。

## Interval push 用法

Manager-Based 任务通过调用 `push_by_setting_velocity` 的 interval event term
配置周期推扰，并按轴声明速度范围。G1 motion owner 将其命名为
`env.events.push_robot`；Go2 FlashSAC MuJoCo owner 对同一操作使用
`env.events.push_by_setting_velocity`。

## 固定 Model/Tool Variant 边界

Manager-Based owner 在 environment config 中声明 fixed variants。Task 拥有
名称、source descriptor 和最终 assignment，但不编译模型：

```yaml
env:
  fixed_model_variants:
    variants:
      - name: tool_a
        source_model_file: tools/tool_a.xml
      - name: tool_b
        source_model_file: tools/tool_b.xml
    # 省略 explicit_variant_names 时使用确定性 round-robin assignment。
    # 否则必须恰好提供 num_envs 项（本例假设有两个环境）。
    explicit_variant_names: [tool_a, tool_b]
```

Manager factory 会把它物化为形状 `(num_envs,)`、只读的 `int32` assignment；
空 explicit list 选择 round-robin。非空列表长度与 `num_envs` 不一致时会被拒绝。Assignment 是
task identity：backend construction 后固定，reset event 不会重新采样。

UniLab 不打开、解析或编译 `source_model_file`，也不持有 `MjSpec`、`MjModel`、
mjbatch 或 Warp object。UniSim adapter 负责 source realization，并必须同时声明
`supports_fixed_variants` 和该 plan 的 `same_layout` layout。不支持的 backend 或
layout 会在 Manager-Based 环境构造前 fail closed；
`tests/base/test_fixed_model_variants.py` 覆盖 plan 构造、layout 协商以及失败路径的
资源清理。无法投影到统一 public state/action/sensor layout 的 heterogeneous
variants 同样 fail closed。

Reset-time model-field DR 保持在已选 identity 内。其 canonical 或 per-env
基线来自 backend 声明的 `get_reset_term_default(term)` contract；Manager term
不会重新编译场景，也不会把 canonical 基线套到每个工具上。只随机化模型表的一
部分时，未写入的列保留所选环境的 variant 基线。

所有权边界以及 MJWarp/CPU executor 分工记录在
{doc}`ADR-0010 </adr/ADR-0010-fixed-model-variant-ownership-boundary>`。

```{toctree}
:hidden:

1-configuration
2-field_reference
```
## 相关任务

- {doc}`G1 Motion Tracking <../4-tasks/2-motion_tracking>`：开启 DR 前先确认 motion 资产和 replay。

有关后端能力边界，请参阅
{doc}`Domain Randomization Contract </zh_CN/4-developer_guide/2-contracts/4-dr_contract>`。
