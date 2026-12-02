# NaN Visualizer

PPO has a NaN guard under `training.nan_guard` in `src/unilab/conf/ppo/config.yaml`,
enabled by default to match APPO and off-policy. When active,
`src/unilab/scripts/train_rsl_rl.py` installs `NanGuard`, checks tensor observation groups and
rewards, and writes a `.npz` dump plus model metadata when it detects NaN/Inf
values.

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  training.nan_guard.enabled=true \
  training.nan_guard.output_dir=/tmp/unilab/nan_dumps
```

The viewer implementation is `src/unilab/utils/nan_viz.py`, registered as the
`unilab-viz-nan` console entry:

```bash
uv run unilab-viz-nan /tmp/unilab/nan_dumps/dump.npz --env-index 0
```

It replays recorded MuJoCo physics states and needs the model file recorded in
the dump metadata or a sibling `*_model.*` artifact. If the backend did not
provide state playback, the dump contains no physics states and the command
prints the metadata instead of opening a viewer. Dump format and round-trip
loading are covered by `tests/training/test_tensor_diagnostics.py`.
