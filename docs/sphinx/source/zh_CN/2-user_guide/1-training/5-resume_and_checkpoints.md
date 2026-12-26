# 续训与检查点

检查点选择由算法层面的字段控制。请使用 `algo.load_run`，而不是
`training.load_run`。

## 续训

PPO 与 APPO 只有在 `algo.load_run` 显式选择非 `-1` 的值（通常是 run id）时才续训。
默认的 `algo.load_run=-1` 表示不续训，而不是“从最新 run 续训”。例如：

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.load_run=2026-10-05_14-28-04_mujoco \
  training.no_play=true
```

PPO 恢复 RSL-RL runner 状态，包括 logger 进度以及下文所述、受支持的环境
training state。APPO 从自己的 checkpoint 格式恢复 actor、critic 与 optimizer，
随后用恢复后的 actor 重新同步 target actor，而不是恢复此前的 target actor
状态。它会从迭代 1 开始一个带全新日志进度的 run，不恢复 rollout ring、环境状态
或 RNG 状态。

off-policy 算法（SAC/FlashSAC）的续训是显式开启的，以避免
`algo.load_run=-1` 的默认值把全新启动意外变成续训。设置 `algo.resume=true`，并用
`algo.load_run`（run id 或 `-1` 表示最新 run）与可选的 `algo.checkpoint`
（迭代号或文件名；`-1` 表示最新 checkpoint）选择检查点：

```bash
uv run train --algo flashsac --task g1_motion_tracking --sim mjwarp \
  algo.resume=true \
  algo.load_run=2026-10-05_14-28-04_mjwarp \
  training.no_play=true
```

off-policy checkpoint 恢复完整的 learner 状态（网络、优化器、调度器、normalizer
与 update count），训练以绝对迭代编号继续（`model_32000.pt` 从第 32001 次迭代继续，
因此 `algo.max_iterations` 仍是总预算而不是增量）。replay buffer 不落盘：续训的 run
会从空 buffer 重新经过 train-start 阈值热身，且 RNG 状态不恢复。

## 程序化 Checkpoint 钩子

直接在 Python 中构造 `DoubleBufferOffPolicyRunner` 的调用方，可以向 `learn()`
传入两个仅限关键字参数来做逐 checkpoint 验证，而不必维护本地 runner patch（分层
契约见 {doc}`ADR-0001 </adr/ADR-0001-runtime-model-and-layer-boundaries>`，RL
runtime 归属见 {doc}`ADR-0016 </adr/ADR-0016-rl-reintegration-into-unilab-rl>`）：

```python
runner.learn(
    max_iterations=10000,
    save_interval=500,
    log_dir=log_dir,
    checkpoint_iterations={750, 1750, 10000},
    on_checkpoint=validate_checkpoint,  # 调用方定义：(int, str) -> bool
)
```

- `checkpoint_iterations` 在 `save_interval` 之外增加额外保存轮次，不替代周期
  保存；同一轮次与周期保存重合时只保存一次。
- 每次周期或计划额外保存写入磁盘后，runner 同步调用
  `on_checkpoint(iteration, saved_path)`。此时文件已存在且对应传入的 iteration。
  若训练结束时额外补写的 final checkpoint 本身不属于周期或计划额外保存点，则不会
  为它调用回调。
- 返回 `False` 继续训练；返回 `True` 走正常 shutdown、cleanup 和 summary 流程
  提前停训。summary 的 `status == "completed"`，`completed_iterations` 为实际
  停止轮次，`last_checkpoint` 指向该轮次的 `model_<iteration>.pt`。非预算末轮
  提前停训时不会生成 `model_<max_iterations>.pt`。续训同样使用绝对迭代编号，
  从恢复后的下一轮开始检查额外保存和回调。
- 两个参数默认分别为空集合与 `None`，默认行为不变。它们是单 learner 生命周期
  钩子：配置了 `dp_sync` 时传入非空 `checkpoint_iterations` 或非 `None` 的
  `on_checkpoint` 会在训练开始前显式抛出 `ValueError`。

这些参数属于 runner API；Hydra CLI 不提供 `checkpoint_iterations` 或回调配置项。

## 外部停止轮询与 Collector 提前启动

另外两个仅限关键字的 `learn()` 参数用于支持外部异步验证与冷启动重叠（分层
契约见 {doc}`ADR-0001 </adr/ADR-0001-runtime-model-and-layer-boundaries>`，RL
runtime 归属见 {doc}`ADR-0016 </adr/ADR-0016-rl-reintegration-into-unilab-rl>`）：

- `should_stop`：可选的 `(iteration) -> bool` 回调，在每次迭代的 checkpoint 保存和
  `on_checkpoint` 之后轮询一次。返回 `True` 时走与 `on_checkpoint` 相同的正常停训
  流程（`status == "completed"`，`completed_iterations` 与 `last_checkpoint` 反映
  实际停止轮次）。若本轮 `on_checkpoint` 已请求停止，则该轮不再调用 `should_stop`。
  调用方因此可以在独立进程里给已保存的 checkpoint 评分、训练照常继续，并在结论到达
  时停训，而不必让 `on_checkpoint` 阻塞等待评分。
- `start_collector_before_prepare`：默认 `False`（先执行 learner `_prepare_learner`
  与 graph capture，再启动 collector）。设为 `True` 时，runner 先把 learner 协调状态
  标为 `BUSY` 并启动 collector，再执行 `_prepare_learner`，完成后标为
  `WAITING_FOR_COLLECTOR` 再进入训练循环。collector 建环境可与 learner 编译并行；
  在 learner 报告 `BUSY` 期间，collector 发布首个推理请求和等待响应都不受墙钟超时
  限制。而在 `BUSY` 或 `WAITING_FOR_COLLECTOR` 下，learner 进程死亡或非主动 `STOPPED`
  仍会在 collector 侧立即报错。若 collector 启动后 `_prepare_learner` 抛异常，既有
  失败清理路径会停止 collector，run summary 的 `status` 为 `"failed"`。

两个参数默认关闭且仅用于单 learner：`should_stop` 非 `None` 或
`start_collector_before_prepare=True` 时若配置了 `dp_sync`，会在训练开始前抛出
`ValueError`。Hydra CLI 不暴露这两个参数。

## 检查点格式支持边界

PPO 续训加载的是 UniLab patch 过的 RSL-RL checkpoint。受支持的 PPO checkpoint 必须
携带 `unilab_logger_state`（logger 的 `tot_time` / `tot_timesteps` 计数器，必需），
并且当任务环境发布版本化 training state 时，还需携带对应的
`unilab_env_training_state`。自 resume-state patch（issue #441，v1.0.0 起发布）以来
UniLab 一直写入这两个键，新保存的 checkpoint 保持不变。这些键及下面的 fail-closed
规则仅适用于 PPO，不适用于 APPO 的原生 checkpoint 格式。

从包含 issue #2416 的 1.3.5 之后的第一个 UniLab 版本起，加载改为 fail closed：

- 缺少有效 `unilab_logger_state` 的 checkpoint（pre-patch 或原生 rsl-rl checkpoint）
  会被拒绝加载，错误信息说明最低支持格式，不再静默地把训练进度从 0 恢复；
- 当环境发布 training state 时，缺少有效版本化 `unilab_env_training_state` 的
  checkpoint 同样会被拒绝；
- 没有可导出 training state 的环境不写入占位键，也不要求该键。

不提供兼容窗口、离线迁移工具或 dual-write 路径，该 fail-closed 行为也不会回 port 到
1.3.5 patch release。对于不受支持的 pre-patch checkpoint，请用受支持的 UniLab 版本
重训，或从该版本保存的 checkpoint 续训。

checkpoint 文件是只读加载输入：加载器不会修复、重写或迁移它们。

## 回放检查点

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
uv run eval --algo sac --task g1_walk_flat --sim mujoco --load-run -1
```

`uv run eval` 会将 `--load-run` 映射到底层的检查点选择器，并设置回放模式：

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
```

某些脚本路径接受通过 `algo.load_run` 传入的检查点路径；统一 CLI 会将 `--load-run`
校验为一个 run id，且不接受路径分隔符。

## 随机种子

训练种子的解析在 `src/unilab/training/seed.py` 中实现。仅认可算法级
`algo.seed`；旧 `training.seed` fallback 已删除，配置了 `training.seed`
但缺少 `algo.seed` 时会 fail closed。在实验跟踪启用时，该辅助逻辑会记录
种子元数据。
