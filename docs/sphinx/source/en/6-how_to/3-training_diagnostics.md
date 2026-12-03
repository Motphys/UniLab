# Training Diagnostics

This page collects the diagnosis paths for NaN/Inf failures, reward problems,
stalled learning, backend mismatches, and performance questions. Every key and
command below is wired in the repository; steps that need a simulator install,
a GPU, or a display are marked. For quick Q&A on install, configuration, and
migration issues, see {doc}`../1-getting_started/5-faq`.

## NaN Diagnostic Chain

The NaN guard watches observations, rewards, and controls for non-finite rows
on-device and writes one state dump at an explicit host boundary. The chain:

1. Configure it under `training.nan_guard` — shown with the PPO defaults from
   `src/unilab/conf/ppo/config.yaml` (SAC/FlashSAC owners carry the same
   block):

   ```yaml
   training:
     nan_guard:
       enabled: true
       buffer_size: 100
       max_envs_to_dump: 5
       output_dir: null        # null -> /tmp/unilab/nan_dumps
       check_interval: 32
       capture_interval: 32
   ```

   Fields are defined by `NanGuardCfg` in
   `src/unilab/training/tensor_diagnostics.py`. `capture_interval` controls how
   often a physics-state snapshot is retained (0 disables snapshots);
   `check_interval` is the poll period in deferred mode. The defer mode itself
   is not a guard field: it follows the env's single validation strictness
   (`env.finite_validation_mode`, issue #2618) when the guard is attached.

   Verify the composed guard and validation settings:

   ```bash
   uv run train --algo ppo --task go2_joystick_flat --sim mujoco --cfg job \
     | grep -E 'nan_guard|check_interval|capture_interval|finite_validation_interval'
   # Expected: nan_guard plus both intervals, and finite_validation_interval: 32.
   ```

2. The PPO entrypoint attaches the guard with `apply_env_nan_guard`
   (`src/unilab/training/run.py`); the off-policy collector attaches the same
   guard from `training.nan_guard`. `TorchEnv.step` calls
   `NanGuard.check(...)` each step. On detection,
   `NanGuard.dump(...)` writes `nan_dump_<timestamp>_step<N>.npz` (state ring
   buffer plus `meta_*` fields such as `detection_step` and `nan_env_ids`),
   copies the model file next to it, and updates the `nan_dump_latest.npz`
   symlink.
3. Replay the dump in a MuJoCo viewer (needs the `mujoco` extra and a
   display):

   ```bash
   uv run unilab-viz-nan /tmp/unilab/nan_dumps/nan_dump_latest.npz --env-index 0
   ```

   `unilab-viz-nan` is the console entry for `src/unilab/utils/nan_viz.py`
   (`pyproject.toml`); it prints the detection step and NaN env ids, then
   replays the buffered states. Backends without physics-state playback ship
   no states in the dump — the viewer prints the metadata only.
   `--env-index` selects a row within `meta_dumped_env_ids`, not necessarily
   the original environment id.

   Without a display, verify the dump metadata on the host:

   ```bash
   uv run python -c 'import numpy as np; d = np.load("/tmp/unilab/nan_dumps/nan_dump_latest.npz"); print(d["meta_detection_step"], d["meta_nan_env_ids"], d["states"].shape)'
   # Expected: detection step, bad environment ids, and the saved state shape.
   ```

Details and the viewer walkthrough: {doc}`../2-user_guide/7-tooling/3-nan_visualizer`.
Round-trip coverage: `tests/training/test_tensor_diagnostics.py`.

## Reading Training Metrics

Manager-Based environments place structured episode metrics in `info["log"]`;
training loggers forward slash-prefixed entries to TensorBoard / W&B. Per-term
rewards use the separate `info["reward_components"]` tensor channel, and only
the SAC/FlashSAC runtimes currently turn it into persisted `reward/<term>`
metrics. The full semantics table is in
{doc}`../2-user_guide/1-training/3-logging`; the key families and their producers are:

| Key | Producer | Meaning |
| --- | --- | --- |
| `reward/<term>` | `CollectorMetrics` and `OffPolicyLogger` (`src/unilab/rl/runtime/offpolicy/metrics.py`, `src/unilab/rl/logging/offpolicy.py`) | SAC/FlashSAC per-term mean of `raw_value * weight` across envs, before `dt` scaling; not emitted by PPO or current Manager-Based APPO |
| `Episode_Termination/<term>` | `TerminationManager.reset()` (`src/unilab/managers/termination_manager.py`) | Count of reset env rows for which that termination term fired |
| `Episode_Metrics/<key>` | `MetricsManager` (`src/unilab/managers/metrics_manager.py`) | Completed-episode metric aggregates |

Use `Train/mean_reward` and `Train/mean_episode_length` for overall progress.
On SAC/FlashSAC, use `reward/<term>` to attribute it; PPO and APPO require the
aggregate and episode-level metrics instead. Verify the available keys in the
run directory printed by training:

```bash
uv run tensorboard --logdir <run_log_dir>
# Expected: Train/* and episode metrics; reward/<term> only on SAC/FlashSAC.
```

## Common Failure Modes

### Reward explosion or non-finite values

- Symptom: training aborts with `RewardManager term '<name>' returned NaN/Inf
  for environments ...` (`src/unilab/managers/reward_manager.py`), or the NaN
  guard writes a dump.
- Check: on SAC/FlashSAC, inspect the per-term `reward/<term>` curves — the
  diverging term usually separates first. On PPO/APPO those curves are absent;
  use the exception's term name and compare the term's raw magnitude against
  its `weight` in the owner YAML's `reward:` block.
- Fix: retune the weight from the CLI, e.g.
  `uv run train --algo ppo --task <task> --sim mujoco
  reward.<term>.weight=-0.01` (override mechanics: the "Reward term weights"
  section of {doc}`../2-user_guide/2-algorithms/1-ppo`). Verify the new value
  before a longer run by appending `--cfg job | grep -A2 '<term>'` to that
  command. Keep the smoothness/regularization terms (`action_rate`-style
  penalties) enabled; dropping them commonly destabilizes the action stream.

### PPO policy does not learn

- Symptom: `Train/mean_reward` stays flat while iterations advance.
- Check the hyperparameters against the per-algorithm reference tables
  ({doc}`../2-user_guide/2-algorithms/1-ppo` for PPO): `algo.algorithm.learning_rate`,
  `algo.algorithm.entropy_coef`, `algo.algorithm.lam`. Check
  `algo.num_envs` — it is a per-rank count, and very small counts starve the
  gradient estimate. Check observation conditioning:
  `algo.actor.obs_normalization` (the Go2 owner enables it) and whether any
  observation term emits values with unexpected scale.
- Check the reward mix: on SAC/FlashSAC, compare `reward/tracking_*` with the
  penalty curves; on PPO, compare the tracking and penalty weights in the owner
  YAML against the aggregate return. A tracking term staying near zero while
  penalties dominate indicates a reward-weight problem rather than an
  optimizer problem.

  Verify the PPO values actually composed:

  ```bash
  uv run train --algo ppo --task <task> --sim mujoco --cfg job \
    | grep -E 'num_envs|learning_rate|entropy_coef|lam:|obs_normalization'
  # Expected: the intended environment count, optimizer values, and normalization flags.
  ```

### Two backends behave differently

- Symptom: a checkpoint trained on backend A plays poorly or refuses to load
  on backend B.
- Check: the sim2sim contract. Training snapshots the policy-defining fields
  into `run_config.json`; play entrypoints validate the target config against
  that snapshot before env construction (`resolve_sim2sim_config` in
  `src/unilab/utils/sim2sim.py`). DENYLIST fields (observations, actions,
  network shapes, `ctrl_dt`, ...) must match — under the default
  `training.sim2sim_strict: true` a mismatch raises
  `CrossBackendIncompatibleError`; WARNING_LIST fields only print a warning.
  Audit the shipped pairs with `uv run scripts/audit_sim2sim_contracts.py`.
  For your own checkpoint, run the real preflight with the source run directory
  name (not a path):

  ```bash
  uv run eval --algo ppo --task <task> --sim <backend> --load-run <source_run>
  # Expected: a DENYLIST mismatch raises before env construction; otherwise playback starts.
  ```

- Check capability differences per backend:
  {doc}`../3-deployment/2-sim_to_sim/6-capability_gaps`; exact support
  grades: {doc}`../5-reference/5-support_matrix`.

### NaN appears mid-run

- Follow the NaN chain above: the dump's `meta_detection_step` and
  `meta_nan_env_ids` narrow the window, and the replayed states show whether
  the pose diverged (asset/keyframe problem) or the controls blew up
  (reward/action scaling problem).
- On SAC/FlashSAC, cross-check the `reward/<term>` curves just before the
  detection step to find the first diverging term; on PPO/APPO, use the
  exception's term name and the dump metadata instead.

### Performance and trace analysis

- Off-policy configs (SAC/FlashSAC) expose `training.trace_enabled`,
  `training.trace_output_dir`, `training.trace_thread_time`, and
  `training.trace_cuda_events` (`src/unilab/conf/sac/config.yaml`), plus
  `training.nvtx_profile_ranges` for NVTX annotations on CUDA. Traces are
  Perfetto JSON; scalar timing keys are documented in {doc}`../2-user_guide/1-training/3-logging`.
- Capture a short SAC trace, then analyze it host-side (capture needs the
  backend and RL stack; analysis needs no GPU):

  ```bash
  uv run train --algo sac --task <task> --sim mujoco \
    algo.num_envs=64 algo.max_iterations=5 training.no_play=true \
    training.trace_enabled=true training.trace_output_dir=<trace_dir>
  uv run scripts/analyze_offpolicy_trace.py \
    <trace_dir>/perfetto_offpolicy_timeline.json --training-e2e \
    --event collector/env_step --gap-event learner/training_e2e
  ```

  The script reports mean/median/p90/p95/p99 durations per event name;
  `--steps-per-cycle` and `--drop-first` adjust the throughput summary. Check
  that `training_e2e` and `collector/env_step` have non-zero sample counts.
- For the production long-soak setup and its failure classification fields,
  see {doc}`../2-user_guide/1-training/7-tensor_runtime_production`.
