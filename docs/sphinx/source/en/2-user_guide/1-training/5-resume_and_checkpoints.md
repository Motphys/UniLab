# Resume And Checkpoints

Checkpoint selection is controlled by algorithm-level fields. Use
`algo.load_run`, not `training.load_run`.

## Resume Training

PPO and APPO resume only when `algo.load_run` makes an explicit selection other
than `-1` (normally a run id). Their default `algo.load_run=-1` means no
training resume; it does not mean "resume the latest run." For example:

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.load_run=2026-10-05_14-28-04_mujoco \
  training.no_play=true
```

PPO restores its RSL-RL runner state, including logger progress and any
supported environment training state described below. APPO restores the actor,
critic, and optimizer from its own checkpoint format, then synchronizes the
target actor from the restored actor instead of restoring the previous target
actor state. It starts a new run at iteration 1 with new logging progress and
does not restore the rollout ring, environment state, or RNG state.

Off-policy algorithms (SAC/FlashSAC) keep resume opt-in so that the
`algo.load_run=-1` default can never turn a fresh launch into an accidental
resume. Set `algo.resume=true` and select the checkpoint with `algo.load_run`
(run id or `-1` for the latest run) plus optional `algo.checkpoint`
(iteration or filename; `-1` selects the latest checkpoint):

```bash
uv run train --algo flashsac --task g1_motion_tracking --sim mjwarp \
  algo.resume=true \
  algo.load_run=2026-10-05_14-28-04_mjwarp \
  training.no_play=true
```

The off-policy checkpoint restores the full learner state (networks,
optimizers, schedulers, normalizers, and update count), and training
continues with absolute iteration numbering (`model_32000.pt` resumes at
iteration 32001, so `algo.max_iterations` stays the total budget, not an
increment). The replay buffer is not checkpointed: a resumed run re-warms
from an empty buffer through the usual train-start threshold, and RNG state
is not restored.

## Programmatic Checkpoint Hooks

Python callers that construct `DoubleBufferOffPolicyRunner` directly can pass two
keyword-only arguments to `learn()` for per-checkpoint validation without patching
the runner (see the
{doc}`runtime layering contract </adr/ADR-0001-runtime-model-and-layer-boundaries>`
and {doc}`RL runtime ownership </adr/ADR-0016-rl-reintegration-into-unilab-rl>`):

```python
runner.learn(
    max_iterations=10000,
    save_interval=500,
    log_dir=log_dir,
    checkpoint_iterations={750, 1750, 10000},
    on_checkpoint=validate_checkpoint,  # caller-defined: (int, str) -> bool
)
```

- `checkpoint_iterations` adds extra save iterations to `save_interval`; it does
  not replace periodic saves, and an iteration matching both is saved only once.
- After each periodic or scheduled extra checkpoint is written to disk, the
  runner synchronously calls `on_checkpoint(iteration, saved_path)`. The file
  already exists and stores that iteration's learner state. The callback is not
  called for an extra final checkpoint that was not itself a periodic or
  scheduled save.
- Returning `False` continues training; returning `True` stops through the normal
  shutdown, cleanup, and summary path. The summary has `status == "completed"`,
  reports the actual stop iteration in `completed_iterations`, and points
  `last_checkpoint` at `model_<iteration>.pt` for that iteration. No
  `model_<max_iterations>.pt` is written when stopping early (unless the stop
  iteration itself is `max_iterations`). Resumed runs use the same absolute
  iteration numbers, starting checks at the restored next iteration.
- By default both arguments are empty/`None` and existing behavior is unchanged.
  They are single-learner lifecycle hooks: passing non-empty
  `checkpoint_iterations` or a non-`None` `on_checkpoint` while `dp_sync` is
  configured raises `ValueError` before training starts.

These arguments belong to the runner API; the Hydra CLI does not expose
`checkpoint_iterations` or a callback configuration key.

## External Stop Polling and Early Collector Startup

Two additional keyword-only `learn()` arguments support external asynchronous
validation and overlapping cold-path startup (see the
{doc}`runtime layering contract </adr/ADR-0001-runtime-model-and-layer-boundaries>`
and {doc}`RL runtime ownership </adr/ADR-0016-rl-reintegration-into-unilab-rl>`):

- `should_stop`: an optional `(iteration) -> bool` callback polled once per
  iteration after checkpoint saves and `on_checkpoint`. Returning `True` stops
  through the same normal completion path as `on_checkpoint` (`status` is
  `"completed"`, and `completed_iterations` and `last_checkpoint` reflect the
  actual stop iteration). If `on_checkpoint` already requests a stop in an
  iteration, `should_stop` is not called for that iteration. This lets a caller
  score saved checkpoints in a separate process while training continues, then
  stop when the verdict arrives, rather than blocking `on_checkpoint`.
- `start_collector_before_prepare`: defaults to `False` (learner `_prepare_learner`
  and graph capture finish before the collector starts). When `True`, the runner
  marks learner coordination `BUSY`, starts the collector, and then runs
  `_prepare_learner` before marking coordination `WAITING_FOR_COLLECTOR` and
  entering the training loop. The collector builds its environment while the
  learner compiles; its first inference request publish and response wait do not
  time out on a wall-clock deadline while the learner reports `BUSY`. While the
  learner is `BUSY` or `WAITING_FOR_COLLECTOR`, a dead learner process or
  unexpected `STOPPED` phase still raises an error on the collector. If
  `_prepare_learner` raises after the collector has started, the normal failure
  cleanup stops the collector and the run summary has `status == "failed"`.

Both default to off and are single-learner options: `should_stop` not `None` or
`start_collector_before_prepare=True` with `dp_sync` configured raises
`ValueError` before training starts. The Hydra CLI does not expose these options.

## Checkpoint Format Support Boundary

PPO resume loads UniLab-patched RSL-RL checkpoints. A supported PPO checkpoint
carries `unilab_logger_state` (the logger `tot_time` / `tot_timesteps`
counters, required) and, when the task environment publishes versioned
training state, a matching `unilab_env_training_state`. UniLab has written
both keys since the resume-state patch (issue #441, shipped since v1.0.0),
and new checkpoints keep writing them unchanged. These keys and the
fail-closed rules below are specific to PPO, not APPO's native checkpoint
format.

Starting with the first UniLab release after 1.3.5 that includes issue #2416,
loading fails closed:

- a checkpoint without a valid `unilab_logger_state` (a pre-patch or vanilla
  rsl-rl checkpoint) is rejected with an error naming the minimum supported
  format, instead of silently restarting training progress from 0;
- when the environment publishes training state, a checkpoint without a valid
  versioned `unilab_env_training_state` is rejected as well;
- an environment without exportable training state writes no placeholder key
  and requires none.

There is no compatibility window, offline migration tool, or dual-write path,
and the fail-closed behavior is not backported to a 1.3.5 patch release. To
recover an unsupported pre-patch checkpoint, retrain with a supported UniLab
version or resume from a checkpoint saved by one.

Checkpoint files are immutable load inputs: the loader never repairs,
rewrites, or migrates them.

## Replay A Checkpoint

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
uv run eval --algo sac --task g1_walk_flat --sim mujoco --load-run -1
```

`uv run eval` maps `--load-run` to the underlying checkpoint selector and sets
playback mode:

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
```

Some script paths accept a checkpoint path through `algo.load_run`; the unified
CLI validates `--load-run` as a run id and does not accept path separators.

## Seeds

Training seed resolution is implemented in `src/unilab/training/seed.py`.
Only the algorithm-level `algo.seed` is honored; the former `training.seed`
fallback was removed, and a config that sets `training.seed` without
`algo.seed` fails closed. The helper records seed metadata when experiment
tracking is active.
