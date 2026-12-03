# ONNX Export

ONNX export is tied to playback in the training scripts. The PPO script sets `EXPORT_POLICY=True` when run directly, then exports during
`training.play_only=true` playback. APPO and off-policy playback paths
also export `policy.onnx` and verify it with ONNX Runtime in their script code.

## Examples

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1

uv run eval --algo sac --task g1_walk_flat --sim mujoco --load-run -1
```

Use the same `--algo`, `--task`, and `--sim` values that produced the
checkpoint. The artifact is `policy.onnx` in the selected checkpoint run
directory. SAC and FlashSAC export by default and accept
`training.export_onnx=false` to skip it. APPO attempts export whenever playback
resolves a checkpoint run directory and has no `training.export_onnx` switch.
APPO, SAC, and FlashSAC compare ONNX Runtime output with PyTorch after export,
while the PPO path delegates export to the RSL-RL runner.

For deployment context, see
{doc}`../../3-deployment/1-sim_to_real/5-onnx_runtime`.
