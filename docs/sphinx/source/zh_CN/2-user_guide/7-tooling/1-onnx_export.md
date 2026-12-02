# ONNX 导出

ONNX 导出与训练脚本中的回放绑定。PPO 脚本在作为脚本运行时会设置 `EXPORT_POLICY=True`，然后在 `training.play_only=true` 回放期间导出。APPO、off-policy 回放路径也会在它们的脚本代码中导出 `policy.onnx`，并用 ONNX Runtime 验证它。

## 示例

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1

uv run eval --algo sac --task g1_walk_flat --sim mujoco --load-run -1
```

使用与生成 checkpoint 时相同的 `--algo`、`--task` 和 `--sim` 值。产物是所选
checkpoint 运行目录中的 `policy.onnx`。SAC 和 FlashSAC 默认导出，可通过
`training.export_onnx=false` 跳过。APPO 在回放解析到 checkpoint 运行目录时会尝试
导出，且没有 `training.export_onnx` 开关。APPO、SAC 和 FlashSAC 导出后会比较
ONNX Runtime 与 PyTorch 输出，PPO 路径则委托 RSL-RL runner 导出。

关于部署上下文，参见 {doc}`../../3-deployment/1-sim_to_real/5-onnx_runtime`。
