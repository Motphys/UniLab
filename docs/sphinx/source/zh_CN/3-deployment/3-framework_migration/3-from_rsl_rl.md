# 从 RSL-RL 迁移

UniLab 的 PPO 路径直接驱动上游 `rsl_rl.runners.OnPolicyRunner`。
`unilab.rl.adapters.rsl_rl.RslRlVecEnvAdapter` 把 UniLab `TorchEnv` 契约转换为 RSL-RL 当前
基于 TensorDict 的 `VecEnv` 接口；PPO 本身没有在 `unilab.rl.algos` 中重新实现。

## 会发生什么变化

1. **环境契约。** `TorchEnv.reset()` 返回 `(obs_dict, info_dict)`；`step()` 返回的状态中，
   observation、reward 和 done 标志都是张量。适配器为 RSL-RL 映射 actor/critic group 和
   timeout 信息。
2. **配置归属。** 任务、后端和算法选择来自 Hydra owner YAML 与顶层 CLI，不再为每个机器人
   编写定制训练脚本。
3. **Checkpoint/run 布局。** UniLab PPO run 通常位于
   `logs/rsl_rl_ppo/<TaskName>/<run>/`，`model_*.pt` 与 `run_config.json` 位于同一 run
   目录。resume 使用 `algo.load_run` 和 `algo.checkpoint`。
4. **其他算法不是透明包装器。** APPO 使用异步采集和 V-trace 修正；SAC 与 FlashSAC 是
   off-policy。由 PPO 转向 APPO 会改变更新语义和配置。

## 迁移步骤

1. 把环境移植到 `src/unilab/tasks/` 下的通用 Manager-Based 任务结构，显式保持
   observation/action 维度和 termination 语义。
2. 把训练值翻译到 `src/unilab/conf/ppo/config.yaml` 和
   `src/unilab/conf/ppo/task/<task>/` 下的任务 owner。后端 leaf 只继承同目录的
   `base.yaml` 与 `_self_`。
3. 安装后端依赖和当前 RL extra。使用发布包时需要
   `pip install "unilab[unirl]"`；旧 `uni_rl` extra 已移除。
4. 运行标准命令：

   ```bash
   uv run train --algo ppo --task <task> --sim <backend>
   ```

5. 先比较固定 transition 的 observation/reward，再与独立 RSL-RL 基线比较学习曲线。

组合后的 `cfg.algo` 子树会传给上游 runner，但迁移仍需检查 RSL-RL 版本相关的 class
name、observation group、normalization 和超参数语义。不能假设同名字段就会产生相同训练
行为。

## Checkpoint 兼容边界

UniLab 通过 `OnPolicyRunner` 保存上游 actor/critic state，并附加 UniLab resume 元数据。
任何外部复用都必须匹配网络结构和 observation/action 布局，但这不保证原生独立 RSL-RL
环境可以原样 resume UniLab run。

回放还会在创建环境前验证源 run 的 `contract_snapshot`。没有 `run_config.json` 的外部
checkpoint 需要显式使用无源 viewer 例外，其策略 I/O 来源未经验证。参见
{doc}`../2-sim_to_sim/7-config_guard`。

## 何时不必迁移

如果现有独立流水线只需要 RSL-RL 算法，不需要 UniLab 的任务 owner、后端 capability
检查、部署工具或其他算法，继续保留该流水线是合理选择。
