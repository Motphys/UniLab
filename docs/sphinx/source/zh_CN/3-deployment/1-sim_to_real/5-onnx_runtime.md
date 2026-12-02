# ONNX 运行时

UniLab 从既有的训练回放路径导出 ONNX 策略。使用产出该检查点的同一算法家族与任务
owner。不同算法路径的导出和校验行为并不相同。

## 导出路径

| 算法路径 | 入口脚本 | 仓库中的导出行为 |
| --- | --- | --- |
| PPO（torch） | `src/unilab/scripts/train_rsl_rl.py` | 作为脚本运行时，入口设置 `EXPORT_POLICY=True`；回放调用 `runner.export_policy_to_onnx(...)` 与 `runner.export_policy_to_jit(...)`。该路径不调用 UniLab 的 ONNX Runtime 校验辅助函数。 |
| APPO | `src/unilab/scripts/train_appo.py` | 回放写出 `policy.onnx`，随后在一个随机输入上比对 ONNX Runtime 与 PyTorch 输出。 |
| SAC / FlashSAC | `src/unilab/scripts/train_sac.py` / `src/unilab/scripts/train_flashsac.py` | `src/unilab/scripts/train_offpolicy.py` 中的共享回放在 `training.export_onnx=true`（默认值）时写出 `policy.onnx`，使用 `actor.as_export_module()`，并执行同样的比对。 |

## 命令

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1

uv run eval --algo appo --task g1_motion_tracking --sim mujoco --load-run -1

uv run eval --algo sac --task g1_walk_flat --sim mujoco --load-run -1
```

`uv run eval` 设置回放模式，并把 `--load-run` 映射到所路由训练脚本使用的检查点
选择器。导出的文件会写入所选的运行目录。用于部署时，请把 `policy.onnx` 与该运行的
`run_config.json` 及任务 owner YAML 路径放在一起。composed 运行配置记录了运行时必须
复现的观测、动作和算法设置。

## 校验导出的计算图

不要仅凭 `policy.onnx` 文件存在就推断数值一致。导出与校验都位于非致命回放保护块中。
对于 APPO/SAC/FlashSAC，辅助函数使用 ONNX Runtime 的 `CPUExecutionProvider` 在一个
随机输入上比对；最大绝对误差不超过 `1e-4` 时打印 `ONNX export verified OK.`，超出时
也只打印警告。PPO 回放不执行这项 UniLab 校验。

这种单样本比对**不能**证明所有输入都一致，也不能证明硬件回路装配了相同的输入向量。
SAC/FlashSAC 回放存在观测归一化器时，会在调用导出的 actor 和校验之前应用它，因此
原始观测的预处理仍属于部署契约。硬件上机前：

- 从 composed config 读取 actor 观测宽度（而不是照抄文档表格），确认它与 ONNX
  输入宽度一致。
- 对照 `env.policy_observation_group` 指定的 group，确认分项顺序、缩放、归一化和任何
  逐项历史。G1 全身跟踪见 {doc}`2-g1_whole_body`。

## 另请参阅

- {doc}`8-latency_budget`
- {doc}`7-safety_layers`
