# Sim2Sim 跨后端任务契约状态

`src/unilab/utils/sim2sim.py` 是策略 I/O 与网络形状契约的运行时事实源。本页记录当前
owner YAML 的静态审计结果；“可迁移”只表示受检配置字段一致，不构成动力学等价、
训练收敛或部署性能保证。

## 运行时 snapshot 与 play 校验

- 训练由 `ExperimentTracker` 在 `run_config.json` 写入 `contract_snapshot`。snapshot
  包含实际存在的 DENYLIST 与 WARNING_LIST 字段，不包含 ALLOWLIST 字段。
- 启用 preflight 的 play 路由在环境构造前用源 run 的 snapshot 校验目标 composed
  Hydra config。显式无源 run，以及直接 PPO 交互 viewer 设置
  `interactive.sim2sim=false` 时，会跳过 preflight。preflight 执行时，缺失或损坏的
  snapshot、未知或已退役键即使 `strict=False` 也 fail closed。
- DENYLIST value diff 默认抛出 `CrossBackendIncompatibleError`；`strict=False` 仅把
  这类不匹配降级为 warning。WARNING_LIST 差异被报告，ALLOWLIST 字段可以不同。
- `env.` 结构字段仅在一侧出现时也计入上述 DENYLIST mismatch；算法专属字段在目标
  算法中不存在时按跨算法规则跳过。`env.actions` 比较排除仅影响可视化的 `log_goal`/`show_rays`，
  ray-caster 的 `uni_ray`/`uniray` 改名会归一化，其它差异不被豁免。
- checkpoint 加载时的 dimension guard 只转换 `size mismatch` 为 Sim2Sim 诊断；其它
  加载错误原样传播。它是对配置校验的补充，而不是替代品。

权威实现与测试：`src/unilab/utils/sim2sim.py`、
`src/unilab/training/experiment.py`、`src/unilab/visualization/interactive_playback.py`、
`tests/training/test_sim2sim_resolver.py`。

## 复跑当前审计

```bash
uv run scripts/audit_sim2sim_contracts.py --trees ppo appo sac flashsac
```

脚本只读：Hydra compose 每个 backend leaf（展开同目录 `base.yaml` 与 `_self_`），
按运行时归一化规则比较 DENYLIST/WARNING_LIST，不构造环境或 backend。当前审计对为：

- `mujoco<->genesis`
- `mujoco<->mjwarp`
- `mjwarp<->genesis`
- `mujoco<->isaacgym`
- `mujoco<->isaacsim`

判定分为 `TRANSFERABLE`（所有已审计对无 DENYLIST 分歧）、`BLOCKED`（至少一个已
审计对有分歧）和 `N/A`（没有已审计对）。**N/A 不表示兼容，也不表示不兼容**；
Motrix、Newton、SuperDex、Drake 与 Motrix Warp 当前不在 `CONTRACT_PAIRS` 中。

## 当前工作区结果

本次复跑汇总为 `TRANSFERABLE: 5`、`BLOCKED: 0`，没有 guard-blind-spot 报告。

| 配置树 | Task | 判定 | 已审计对或 N/A 原因 |
| --- | --- | --- | --- |
| PPO | `g1_motion_tracking` | N/A | 仅有 MuJoCo/Motrix，无已审计对 |
| PPO | `g1_walk_flat` | TRANSFERABLE | MuJoCo↔Genesis、MuJoCo↔MJWarp、MJWarp↔Genesis |
| PPO | `go2_joystick_flat` | N/A | 现有 backend 未组成已审计对 |
| APPO | `g1_motion_tracking` | N/A | 仅有 MuJoCo/Motrix，无已审计对 |
| APPO | `g1_walk_flat` | N/A | 仅 MuJoCo |
| APPO | `go2_joystick_flat` | N/A | 仅有 MuJoCo/Motrix，无已审计对 |
| SAC | `g1_motion_tracking` | TRANSFERABLE | MuJoCo↔Genesis、MuJoCo↔MJWarp、MJWarp↔Genesis |
| SAC | `g1_walk_flat` | TRANSFERABLE | MuJoCo↔Genesis、MuJoCo↔MJWarp、MJWarp↔Genesis、MuJoCo↔IsaacGym、MuJoCo↔IsaacSim |
| FlashSAC | `g1_motion_tracking` | TRANSFERABLE | MuJoCo↔Genesis、MuJoCo↔MJWarp、MJWarp↔Genesis |
| FlashSAC | `g1_walk_flat` | TRANSFERABLE | MuJoCo↔MJWarp |
| FlashSAC | `go2_joystick_flat` | N/A | 仅 MuJoCo |

## 字段与修正原则

- DENYLIST 覆盖 observation/action 结构、observation-group 映射、actor/critic
  hidden dims 与 normalization、`env.ctrl_dt`、command limits 和 motion sampling 等
  策略定义字段。网络形状或动作语义变化需要 owner 决策与重训，不能只改 play 配置。
- WARNING_LIST 当前覆盖 reward 参数和 `simulate_action_latency`；差异会报告，但不
  单独阻断。ALLOWLIST 当前包括 backend/scene identity、play steps 与 noise config。
- 两侧 env 结构字段不对称时，应在目标 owner 中显式声明实际契约，而不是依赖
  dataclass 默认值让 guard 猜测。
- 当前没有 `BLOCKED` 行。后续出现分歧时，以 `scripts/audit_sim2sim_contracts.py`
  输出的 pair/field/kind 定位；不要用本页的 `TRANSFERABLE` 结果覆盖新 run 的运行时
  校验。

审计器与回归证据：`scripts/audit_sim2sim_contracts.py`、
`tests/scripts/test_audit_sim2sim_contracts.py`。
