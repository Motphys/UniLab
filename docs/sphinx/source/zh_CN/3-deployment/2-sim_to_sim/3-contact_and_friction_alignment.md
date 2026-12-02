# 在后端之间对齐接触与摩擦

接触导入、solver 行为和传感器语义是跨后端漂移的常见来源。应先对齐这些内容，再解释
reward 或策略回报曲线。

## 诊断协议

分别组合各后端自己的 owner，不要把源后端 leaf 当作 Hydra override 复用。固定 owner
seed；需要精确比较初始状态时，还要设置相同的显式 reset state。随后回放相同的确定性
动作张量序列。

逐步记录任务使用的接触传感器，以及可用时的 `state.info["reward_components"]`。后者是
环境 `dt` 缩放前的全宽度加权 reward 张量。`env.publish_reward_log()` 返回对应的逐项均值，
键名为 `reward/<term>`。不能假设每条训练路径的 `info["log"]` 都包含逐项 reward：原生
RSL-RL PPO 日志不会输出这些 TensorBoard 键。

应检查首个发生分歧的 transition，而不是只比较最终 episode return。轨迹一旦分叉，后续
差异就无法再单独定位某个接触参数。

## 对齐清单

| 方面 | 核对内容 | 当前 owner 边界 |
|---|---|---|
| Geom 摩擦 | 三个摩擦系数、所选 geom、碰撞掩码和接触对行为 | 任务/机器人 XML 及后端导入值 |
| Solver 与积分 | Timestep、积分器、迭代次数、接触容量和约束行为 | `env.sim_dt`、`env.ctrl_dt`，以及 `env.motrix_max_iterations`、`env.genesis_solver_iterations`、`env.mjwarp_nconmax`、`env.mjwarp_njmax` 等后端字段 |
| 柔性与恢复 | Solver reference/impedance 和 restitution 行为，而不只是名义摩擦 | 资产声明和后端导入/物化证据 |
| 接触观测与 reward | 传感器类型、力/接触阈值、坐标系和更新时序 | 公共具名传感器绑定及 `env.observations` / `reward` 中的 term |

不存在适用于所有引擎接触参数的通用换算。任何近似都必须显式写入目标 owner；例如，
SuperDex Go2 owner 设置 `env.superdex_allow_contact_approximation: true`，而不是声称与
MuJoCo 接触等价。

## 对齐 DR 范围

当前 Manager-Based 摩擦 DR 使用 `env.events.<name>` term，并设置
`func: unilab.envs.mdp.geom_friction`。其 `params` 包括 `ranges`、`operation`、可选的
`axes` 和 `shared_random`；不使用 `friction_static_mu` 或 `friction_dynamic_mu` 字段。

检查实际随机流、所选 geom ID、默认值和后端 capability。不支持的 term 会在 capability
绑定时 fail closed，不会成为只发警告的 no-op。后端 leaf 可以显式禁用不支持的 event，但
这会改变训练分布，必须据此审查。例如，当前 SAC/FlashSAC G1 motion owner 在 Genesis 上
禁用 `foot_friction`，Motrix owner 则禁用 `push_robot`。

名义接触和 DR 对齐后，执行 {doc}`4-reward_parity` 中的协议。配置守卫通过并不执行上述
任何物理检查。

## 另请参阅

- {doc}`2-owner_yaml_swap`
- {doc}`4-reward_parity`
- {doc}`6-capability_gaps`
