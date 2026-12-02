# 切换后端

UniLab 的 registry 和 CLI 当前识别 `mujoco`、`mjwarp`、`genesis`、`newton`、
`motrix`、`mtxwarp`、`superdex`、`drake`、`isaacsim` 和 `isaacgym`。实际支持由
算法/任务/后端 owner YAML、已注册的环境工厂以及任务所需能力共同决定。

后端特有行为必须放在 `unisim.backend.base.SimBackend` 和 owner 配置之后，不能在环境热
路径中新增后端分支。

例如，两个 CPU host-bridge 后端在当前 UniSim 适配器中暴露以下能力：

| 维度 | MuJoCo | Motrix |
|---|---|---|
| 适配器模块 | `unisim.backend.mujoco.backend` | `unisim.backend.motrix.backend` |
| 物理状态回放 | 支持 | 支持 |
| 原生交互渲染器 / 视频采集 | 不支持 | 支持，whole-model-variant 模式除外 |
| 高度场扫描 | `bind_height_scanner(...)` | `bind_height_scanner(...)` |
| DR 支持 | 运行时 `get_dr_capabilities()` | 运行时 `get_dr_capabilities()` |

这些能力值不等同于任务支持或物理一致性。其他后端具有不同的回放配置；参见
{doc}`5-playback_and_snapshot_differences` 和 {doc}`6-capability_gaps`。

## 如何切换

使用 CLI 标志选择算法、任务和后端：

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco
uv run train --algo ppo --task go2_joystick_flat --sim motrix
```

`--task` 与 `--sim` 共同选择 owner 身份。CLI 会拒绝把透传的 `task` 和
`training.sim_backend` override 用作后端选择机制。上述命令对应的 owner 分别是
`src/unilab/conf/ppo/task/go2_joystick_flat/mujoco.yaml` 和
`src/unilab/conf/ppo/task/go2_joystick_flat/motrix.yaml`。

训练要求所选 owner YAML 必须存在。评估在目标 owner 缺失时有一条有限的回退路径：可以
复用同任务的兄弟 owner，随后仍执行相同的契约预检。该回退不能证明目标后端支持此任务，
也不是通用的后端开关；参见 {doc}`7-config_guard`。

复用 checkpoint 前，先审计组合后的策略 I/O 契约，再执行任务特定的物理和 reward 检查：

```bash
uv run scripts/audit_sim2sim_contracts.py --trees ppo
```

审计的 `TRANSFERABLE` 结论只覆盖脚本实际比较的字段，不能证明接触、reward、收敛或渲染器
一致性。

## 另请参阅

- {doc}`2-owner_yaml_swap`
- {doc}`4-reward_parity`
- {doc}`6-capability_gaps`
- {doc}`7-config_guard`
