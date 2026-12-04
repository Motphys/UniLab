---
name: unilab-smoke-train-eval
description: Preview, run, and verify a minimal UniLab SAC G1 MuJoCo train-to-eval smoke workflow. Use only for sac/g1_walk_flat/mujoco on Codex when the user authorizes local training and video recording.
---

# UniLab smoke train to eval

Run only `sac/g1_walk_flat/mujoco`. Do not generalize this workflow to another algorithm,
task, backend, client, convergence claim, or support claim.

## Prepare

1. Require a new absolute output path from the user or create a uniquely named path in the
   workspace. Fail if it already exists; never delete or reuse an existing run root.
2. Use one consistent `uv run` prefix. If dependencies were explicitly synced already, use
   `uv run --no-sync` for every later command.
3. Use headless execution and one selected GPU. Set `CUDA_VISIBLE_DEVICES` explicitly when
   CUDA is used. Assets and runtime dependencies must already be available before training.
4. Set shell variables similar to:

   ```bash
   export CUDA_VISIBLE_DEVICES=0
   ITERATIONS=3
   SMOKE_ROOT=/absolute/new/path/unilab-smoke
   test ! -e "$SMOKE_ROOT"
   mkdir -p "$SMOKE_ROOT"
   ```

Dry-run JSON proves only static routing. `runtime_checks_executed=false` means dependencies,
devices, assets, and checkpoints have not been verified.

## Preview and train

Preview before execution:

```bash
uv run train --algo sac --task g1_walk_flat --sim mujoco \
  algo.max_iterations=3 algo.save_interval=3 \
  algo.learning_starts=1 algo.batch_size=1024 algo.updates_per_step=1 \
  algo.seed=1 training.no_play=true training.export_onnx=false \
  training.logger=tensorboard training.wandb_mode=disabled \
  "training.log_root=$SMOKE_ROOT" --dry-run --json
```

Check `status=ok`, `owner=mujoco`, `task=g1_walk_flat/mujoco`, argv, overrides, and warnings.
Stop on an error envelope. After the user authorizes compute, run the same command without
`--dry-run --json`. Do not start a viewer or a background process.

Require exit code 0 and exactly one `$SMOKE_ROOT/G1WalkFlat/*_mujoco` directory. Set
`RUN_DIR` to that directory and `RUN_ID` to its basename. Require:

- non-empty `run_config.json`, `run_summary.json`, and `model_3.pt`;
- summary `status=completed` and `completed_iterations=3`;
- checkpoint `update_count=3`, proving learner updates happened;
- finite available loss/reward/performance metrics and a non-empty TensorBoard event file.

## Preview and evaluate

Use the exact fresh run id, never an ambiguous latest run from a shared log directory:

```bash
uv run eval --algo sac --task g1_walk_flat --sim mujoco \
  --load-run "$RUN_ID" --render-mode record \
  "training.log_root=$SMOKE_ROOT" training.play_steps=8 training.play_env_num=2 \
  training.export_onnx=false algo.seed=1 --dry-run --json
```

After checking the Plan, run the same command without `--dry-run --json`. `record` performs
real headless playback; `none` skips playback and is not valid eval evidence.

Require exit code 0 and a non-empty `$RUN_DIR/play_video.mp4`. Verify with `ffprobe` that the
video has positive width, height, and decoded frame count. Do not report success from process
exit alone because rendering/export guards can be nonfatal. Report missing checkpoints,
zero-action fallback, rendering warnings, absent artifacts, and invalid metrics as failures.

Return the exact commands, run directory, checkpoint, summary status, update count, eval video,
and any warnings. Three iterations are a lifecycle smoke test, never convergence evidence.
