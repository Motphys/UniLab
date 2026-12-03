# NaN 可视化工具

PPO 在 `src/unilab/conf/ppo/config.yaml` 的 `training.nan_guard` 下设有一个 NaN guard，默认已启用，与 APPO/off-policy 一致。启用后，`src/unilab/scripts/train_rsl_rl.py` 会安装 `NanGuard`，检查 Torch 观测组和奖励，并在检测到 NaN/Inf 值时写入一个 `.npz` dump 以及模型元数据。

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  training.nan_guard.enabled=true \
  training.nan_guard.output_dir=/tmp/unilab/nan_dumps
```

viewer 的实现是 `src/unilab/utils/nan_viz.py`，注册为 `unilab-viz-nan` 控制台入口：

```bash
uv run unilab-viz-nan /tmp/unilab/nan_dumps/dump.npz --env-index 0
```

它回放 dump 中的 MuJoCo 物理状态，需要 dump 元数据记录的模型文件，或同目录下的
`*_model.*` 产物。如果 backend 未提供状态回放，dump 不包含物理状态，命令会打印
元数据而不会打开 viewer。dump 格式和往返加载由
`tests/training/test_tensor_diagnostics.py` 覆盖。
