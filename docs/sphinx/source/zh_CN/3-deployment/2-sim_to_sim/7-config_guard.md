# 跨后端配置守卫

使用另一个 owner 回放 checkpoint 时，UniLab 会把目标配置与训练时捕获的策略契约进行比较。
检查在创建环境前执行；checkpoint 加载时还有第二层维度检查。两项检查都不能证明物理或
reward 一致性。

## 仓库测试覆盖的示例

`g1_walk_flat` 的 MuJoCo 和 Genesis owner 在受守卫字段上保持一致。该组合由
`tests/training/test_sim2sim_resolver.py` 和只读 owner 审计共同覆盖：

```bash
# 先用 MuJoCo 训练，再用 Genesis 回放生成的 run。
uv run train --algo ppo --task g1_walk_flat --sim mujoco
uv run eval --algo ppo --task g1_walk_flat --sim genesis --load-run -1

# 不创建环境，审计组合后的 PPO owner。
uv run scripts/audit_sim2sim_contracts.py --trees ppo
```

审计当前会对 MuJoCo/Genesis 组合输出 `TRANSFERABLE`。这只表示脚本比较的字段一致。如果
最新 run 不是预期的源 run，应使用显式 run ID，而不是 `-1`。

## 守卫链路

1. **训练：** `ExperimentTracker.start()` 在 run 的 checkpoint 旁写入
   `run_config.json`，其中包含由 `extract_contract_snapshot` 提取的
   `contract_snapshot`。checkpoint 张量不会被改写。PPO 的默认位置是
   `logs/rsl_rl_ppo/<TaskName>/<run>/run_config.json`。
2. **Owner 选择：** `eval` 组合 `--algo`、`--task` 和 `--sim` 选定的目标，并注入
   `training.play_only=true`。在普通训练脚本的 eval 路由上，目标 owner 缺失时可以回退到
   兄弟 owner，并在内部重新应用请求的后端；训练没有这种回退。契约预检仍会执行，该回退
   不构成任务支持声明，也不保证适用于每个专用 viewer 路由。
3. **创建环境前：** PPO/APPO/SAC/FlashSAC 回放调用 `resolve_sim2sim_config`，传入源 run
   目录和目标配置。
4. **加载权重：** `policy_load_dim_guard` 把 checkpoint 张量大小不匹配转换为 sim2sim
   诊断；无关的加载错误保持原样抛出。

## 受守卫字段

权威列表位于 `src/unilab/utils/sim2sim.py`。

| 档位 | 行为 | 当前字段 |
|---|---|---|
| **DENYLIST** | 严格模式下，值不匹配会抛出 `CrossBackendIncompatibleError` | `algo.obs_groups`；`env.observations`；`env.actions`；`env.policy_observation_group`；`env.critic_observation_group`；`env.control_config.action_scale`；`env.ctrl_dt`；`env.commands.vel_limit`；`env.commands.motion.params.sampling_mode`；`algo.actor.hidden_dims`；`algo.critic.hidden_dims`；`algo.actor.class_name`；`algo.critic.class_name`；`algo.actor.activation`；`algo.critic.activation`；`algo.actor.obs_normalization`；`algo.critic.obs_normalization`；`algo.obs_normalization` |
| **WARNING_LIST** | 打印 warning 后继续 | `reward.scales`、`reward.base_height_target`、`reward.max_tilt_deg`、`reward.min_base_height`、`env.control_config.simulate_action_latency` |
| **ALLOWLIST** | 不写入快照 | `training.sim_backend`、`env.scene`、`training.play_steps`、`env.noise_config` |

`env.control_config.action_scale` 为历史快照保留；当前 Manager-Based owner 通常在
`env.actions` 内表达动作缩放。`env.*` DENYLIST 字段只在一侧存在时也会 fail closed，因为
守卫无法证明省略一侧的运行时默认值等价。

有两项窄范围的规范化用于避免误拒绝：`log_goal` 和 `show_rays` 只影响回放调试可视化，
比较 `env.actions` 时会移除；ray-caster 身份 `uni_ray` 会规范化为 `uniray`。其他
observation/action 变化仍受守卫约束。

当前完整的 Manager-Based `reward` mapping **不会**写入快照。特别是，
`reward.<term>.weight` 不在 `reward.scales` 的覆盖范围内。必须另行执行
{doc}`4-reward_parity`。

## 不匹配与快照完整性

出现 DENYLIST 不匹配时，应让目标 owner 的策略 I/O 契约与训练契约对齐。显式执行
`uv run eval ... training.sim2sim_strict=false` 会把契约不匹配（包括字段只在一侧存在）
降级为 warning，但不会绕过快照完整性验证或 checkpoint 维度守卫。

当源 `run_config.json` 缺失、不是合法 JSON、顶层不是 JSON object、缺少 mapping 形式的
`contract_snapshot`，或包含当前 schema 之外的键时，无论 `sim2sim_strict` 如何设置都会
fail closed。`env.sampling_mode`、`algo.policy.actor_hidden_dims`、
`algo.policy.critic_hidden_dims` 和 `algo.empirical_normalization` 等退役键不会再做
别名解析。仓库没有离线迁移工具：需要创建带有受支持快照的新训练 run，或显式使用无源 run
的外部 checkpoint 路径。历史权重文件不会被修改，但仅有权重不能满足预检。

直接 PPO 交互 viewer 为没有 UniLab run 快照的外部 checkpoint 提供显式
`interactive.sim2sim=false` 开关。只有接受策略 I/O 来源未经验证时才应使用；它不能让正常
eval 中损坏的快照变为有效，也不是 APPO/SAC/FlashSAC 共用的绕过开关。

## 审计范围

`uv run scripts/audit_sim2sim_contracts.py --trees ppo appo sac flashsac` 组合 owner 并比较
DENYLIST/WARNING_LIST 值，不创建环境。当前会审计存在的 MuJoCo/MJWarp/Genesis 组合和
MuJoCo/Isaac 组合。Motrix、Newton、SuperDex、Drake 和 `mtxwarp` 不会自动包含在这些
后端对中。`N/A` 表示没有受审计的组合，不表示支持或不兼容；组合错误需要单独检查。

## 另请参阅

- {doc}`1-backend_swap`
- {doc}`4-reward_parity`
- {doc}`5-playback_and_snapshot_differences`
- {doc}`../../4-developer_guide/9-sim2sim_contract_status`
