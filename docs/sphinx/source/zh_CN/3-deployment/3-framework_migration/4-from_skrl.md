# 从 skrl 迁移

skrl 提供广泛的算法目录。UniLab 当前通过内置 CLI 暴露 PPO、APPO、SAC 和 FlashSAC，并
提供任务 owner、后端 capability 检查和部署工具。算法名称相同不表示更新语义或 checkpoint
兼容。

## 把 skrl 概念映射到 UniLab

| skrl | UniLab |
|---|---|
| `Agent`（PPO、SAC……） | 上游 RSL-RL PPO 或 `unilab.rl.algos.{appo,sac,flash_sac}` |
| `RolloutMemory` | APPO 的 `unilab.rl.runtime.ipc.tensor_rollout_ring_buffer` |
| `ReplayMemory` | Off-policy 的 `unilab.rl.runtime.ipc.replay_buffer` |
| `Trainer` | 由 `src/unilab/scripts/train_*.py` 组装的算法专属 runner；PPO 使用上游 `OnPolicyRunner` |
| 环境 `Wrapper` | `TorchEnv` 任务加算法适配器，例如 PPO 的 `RslRlVecEnvAdapter` |
| 超参数配置 | `src/unilab/conf/<algo>/task/<task>/<backend>.yaml` 及同目录 `base.yaml` |

## 应当预期什么

- **没有统一的算法对等。** CQL、IQL 等不是 UniLab 内置算法。APPO 还通过异步采集和
  V-trace 修正区别于普通同步 PPO。
- **Runner 生命周期因算法而异。** PPO 仍使用上游 on-policy runner。APPO 和 off-policy
  训练使用 collector/learner 执行、IPC 和共享内存数据结构，不能把该模型套用到所有算法。
- **环境接口是张量原生的。** 任务代码必须迁移到 `TorchEnv` 和 Manager-Based term 契约。
  observation 是张量字典，不是 skrl 支持的任意环境格式。
- **配置和 checkpoint 不是即插即用。** 必须显式映射网络形状、observation group、动作
  缩放、normalization 和算法参数，再验证加载与推理。

## 迁移清单

1. 根据目标和数据生命周期选择算法，不要只按名称选择。
2. 把环境移植到通用 Manager-Based `TorchEnv` 结构。
3. 把共享任务声明放在 `src/unilab/conf/<algo>/task/<task>/base.yaml`，把后端身份和调参
   放在 `<backend>.yaml`。不要使用 `src/unilab/conf/<algo>/<task>/`，那不是当前 owner
   布局。
4. 运行标准命令，先验证固定 transition 的 reward 一致性，再比较训练曲线：

   ```bash
   uv run train --algo <algo> --task <task> --sim <backend>
   ```

PPO 参见 {doc}`3-from_rsl_rl`，term 迁移参见 {doc}`6-reward_porting`。
