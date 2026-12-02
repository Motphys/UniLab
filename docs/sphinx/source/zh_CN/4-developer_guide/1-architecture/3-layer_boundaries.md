# 分层边界

本页是
{doc}`/adr/ADR-0001-runtime-model-and-layer-boundaries` 中所记录架构规则的
检查清单。项目的权威标准见
{doc}`/zh_CN/4-developer_guide/0-index`。

## Owner 层

| 层 | Owner 路径 | 拥有 |
| --- | --- | --- |
| L0 Backend | `unisim.backend` | 物理 backend 抽象、由 backend 拥有的场景 materialization、backend 能力。 |
| L1 Env | `src/unilab/envs/`、`src/unilab/base/torch_env.py` | MDP 语义、观测、奖励、reset 逻辑、backend 到任务的适配。 |
| L2 Config 与 Registry | `src/unilab/conf/`、`src/unilab/structured_configs.py`、`src/unilab/base/registry.py` | Hydra compose、owner YAML 身份、env/reward 注册。 |
| L3 算法与 IPC | `src/unilab/rl/algos/`、`src/unilab/rl/runtime/ipc/` | Learner、runner、collector、replay 与 rollout buffer、权重同步。 |
| L4 Scripts | `scripts/` | 仅做入口装配。 |

## RL 内部依赖

`src/unilab/base/contracts/` 是 RL 核心唯一允许依赖的 `unilab.base` 叶子，只包含
类型/tensor 契约，不 import registry、Manager、backend 或算法。`rl.runtime` 不得依赖
`rl.algos`、`training` 或 env 构造层；`rl.algos` 与 `rl.adapters` 不得构造具体环境。
`unilab.rl`、`rl.runtime` 和 `rl.runtime.distributed` 的 package initializer 保持轻量，
不 eager import Torch 或算法栈。`tests/test_library_import_boundary.py` 同时以 AST 和隔离
进程 import probe 守护这些规则，详见
{doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`。

## 规则

- 在 owner 层修复行为。训练脚本不应承载长期的 env、backend、reward 或算法业务
  规则。
- env 代码可以依赖 `unisim.backend.base` 中声明的 `SimBackend`
  契约；如果共享的 env 逻辑需要某个新的 backend 能力，先将其加入 `SimBackend`，
  再使用。
- Config 选择应保留在 `src/unilab/conf/` 下的 Hydra owner YAML 中，而不是放在 Python 层的
  backend 分支里。
- 资源、XML 与模型元数据相关的工作属于 init、materialization 或 cache 路径。
  不要把资源解析挪进 `step()`、`reset()` 或运行时 domain randomization 循环。

## 仓库中的证据

- 架构契约：{doc}`/adr/ADR-0001-runtime-model-and-layer-boundaries`
- RL 栈分层：{doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`
- Backend 边界：`unisim.backend.base`
- Env 状态契约：`src/unilab/base/torch_env.py`
- Registry 构造路径：`src/unilab/base/registry.py`
- 训练入口：`src/unilab/scripts/train_rsl_rl.py`、
  `src/unilab/scripts/train_appo.py`、`src/unilab/scripts/train_sac.py`、
  `src/unilab/scripts/train_flashsac.py`
