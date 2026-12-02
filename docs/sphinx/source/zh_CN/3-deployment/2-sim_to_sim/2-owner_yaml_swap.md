# 为已有任务添加后端 YAML

当任务已经有 canonical owner 契约、需要新增另一个后端时，使用本流程。共享契约放在
`base.yaml`；每个后端 leaf 只拥有后端身份、调参、渲染/设备放置以及显式能力适配。

## 不应该做的事

- 不要在环境或训练代码中按后端名称分支。所需行为必须通过 `SimBackend` 暴露，并通过其
  capability 协商。参见
  {doc}`../../4-developer_guide/2-contracts/2-backend_contract`。
- 不要把 `training.sim_backend` 当作独立的 CLI override。它在后端 leaf 内是身份声明，
  公共选择器是 `--sim`。
- 不要让一个后端 leaf 继承另一个后端 leaf。跨后端继承会隐藏组合任务契约的变化。

## Owner 布局

对于 `src/unilab/conf/<algo>/task/<task>/`：

1. 在 `base.yaml` 中保存完整的共享 scene、observation、action、command、reward、
   termination、canonical event 和共享训练预算。base 文件不是可训练 owner，不包含
   `training.sim_backend`。
2. 新增 `<backend>.yaml`，其 `defaults:` 只包含同目录 base 和 `_self_`。在 leaf 自身
   声明 `training.task_name` 与 `training.sim_backend`。
3. leaf 只写真正的后端差异：timestep/solver/容量字段、渲染设置、算法调参，以及需要收窄
   或用 `null` 显式禁用的 event term。

最小 leaf 的结构如下：

```yaml
# @package _global_
defaults:
  - /task/go2_joystick_flat/base
  - _self_

training:
  task_name: Go2JoystickFlat
  sim_backend: motrix

# 此处只添加后端拥有的调参或显式 event 适配。
```

不要为了让回放通过而复制另一个后端的 command range、reward weight 或 observation
normalization。这些值定义任务行为，而不是渲染设置。组合规则及其测试见
{doc}`/adr/ADR-0023-task-sim-owner-inherits-same-directory-base-only`。

## 物理与能力审查

- 显式检查 `env.sim_dt` 和 `env.ctrl_dt`，确认两者比值给出预期的控制 decimation。
  `env.motrix_max_iterations`、`env.genesis_integrator`、
  `env.genesis_solver_iterations`、`env.mjwarp_nconmax`、`env.mjwarp_njmax`
  等字段只用于拥有它们的后端。
- 审查任务/机器人 XML 中的摩擦、接触 solver、传感器、执行器模型和 reset 默认值。共享
  MJCF 不表示导入后的物理行为一致。
- 用 `get_dr_capabilities()` 检查每个请求的 DR term。如果目标后端无法实现，要么扩展公共
  backend contract，要么在目标 leaf 中显式禁用/收窄该 event 并记录训练差异。不支持的
  capability 不得静默变成 no-op。
- 为新后端注册任务的通用 Manager-Based 工厂。缺少所需 capability 时，应在冷路径绑定阶段
  失败，不能探测 backend 私有对象。

## 验证闸门

组合新 owner，在真实已注册后端上执行 reset，再进行多次张量 step。随后按
{doc}`3-contact_and_friction_alignment` 和 {doc}`4-reward_parity` 比较名义接触和 reward
分量。

审计所有相关 owner 树，而不只是新文件：

```bash
uv run scripts/audit_sim2sim_contracts.py --trees ppo appo sac flashsac
```

审计只比较固定的后端对。`N/A` 表示没有可审计的后端对，不表示支持迁移；
`TRANSFERABLE` 也只是策略契约结论。支持声明仍需要运行时和任务证据。支持状态变化时，
刷新生成的支持数据：

```bash
uv run scripts/generate_support_matrix.py --write
```
