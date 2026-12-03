# 跨后端的 Reward 一致性

共享 reward 声明并不保证数值完全一致。物理、传感器时序和接触行为都可能分叉。有效的
检查是先做固定 transition 对比，再按任务显式定义的容差做轨迹级评估。

## 协议

1. 分别组合两个目标 owner。固定 seed、初始/reset state、动作序列、观测输入和 command
   输入。使用已记录的 rollout 或其他确定性动作张量序列。
2. 在两个后端回放，并检查首个分叉的 transition。记录总 reward 和每个 reward 分量，
   再比较长 episode return。
3. 在该 transition 核对单位、坐标系、接触时序、termination/truncation mask 和最终观测。
   随后比较完整轨迹，并为任务定义可接受的容差。

Manager-Based 环境在 `state.info["reward_components"]` 中暴露全宽度加权分量。
`env.publish_reward_log()` 以 `reward/<term>` 暴露逐项均值，这些值位于环境 `dt` 缩放
之前。默认 `env.scale_rewards_by_dt: true` 时，总 `state.reward` 还包含额外的
`env.ctrl_dt` 乘数。比较时必须考虑这一差异，不能把 `dt` 前分量直接与总 reward 对比。

SAC/FlashSAC off-policy 日志会发布这些逐项指标。RSL-RL PPO 与当前 Manager-Based
APPO 不输出逐项 reward 键，因此这两条路径的一致性检查应直接探测环境，而不是在
训练日志中查找这些键。

## 结果解释

| 观察到的现象 | 优先检查 |
|---|---|
| 平滑惩罚立即不同 | 单位、动作缩放、command 值、观测坐标系和 `ctrl_dt` |
| 接触条件项不同 | 传感器可用性、阈值、接触时序和更新顺序 |
| 终止惩罚不同 | 非 timeout 的 termination 与 timeout mask、最终观测处理 |
| 起初一致、随后分叉 | 首个物理/接触分叉；后续 return 不是独立的 reward 检查 |
| 某项为零或缺失 | owner 是否禁用，以及所需后端 capability 是否存在 |

不能仅凭轨迹后段分叉就断定 reward 实现有误，也不能不检查 owner 和传感器绑定就把零值
解释为 capability 缺失。

## 自动化与守卫边界

仓库没有独立的 reward 一致性脚本。应在 `tests/` 中把确定性比较放在 task/backend
边界附近，并对显式选择的分量和容差做断言。

`uv run scripts/audit_sim2sim_contracts.py` 是配置审计，不执行上述 reward 检查。其
`WARNING_LIST` 只包含 `reward.scales`、`reward.base_height_target`、
`reward.max_tilt_deg`、`reward.min_base_height` 和历史动作延迟字段。当前完整的
Manager-Based `reward` mapping（包括 `reward.<term>.weight`）不会整体写入 sim2sim
快照。因此，即使配置守卫通过，reward 一致性检查仍然必要。

## 另请参阅

- {doc}`3-contact_and_friction_alignment`
- {doc}`7-config_guard`
- {doc}`../../4-developer_guide/2-contracts/2-backend_contract`
