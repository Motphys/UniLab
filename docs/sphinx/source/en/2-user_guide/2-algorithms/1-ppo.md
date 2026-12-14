# PPO

PPO is the default synchronous on-policy training path. It uses
`src/unilab/scripts/train_rsl_rl.py`, composes from `src/unilab/conf/ppo/config.yaml`, and drives
upstream RSL-RL (rsl-rl-lib) directly: `unilab.rl.RslRlVecEnvAdapter`
adapts the env to RSL-RL's `VecEnv` contract, and RSL-RL's own `OnPolicyRunner`
trains `rsl_rl.algorithms:PPO`. The config follows the native RSL-RL v5 schema —
`algo.actor:` / `algo.critic:` model blocks (e.g. `class_name: rsl_rl.models.MLPModel`,
`hidden_dims`, `obs_normalization`) plus an `algo.algorithm:` block with
`class_name: rsl_rl.algorithms:PPO`.

## Quick Start

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco
uv run train --algo ppo --task go2_joystick_flat --sim mujoco training.no_play=true
```

## Common Overrides

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.num_envs=2048 \
  algo.max_iterations=300 \
  training.no_play=true
```

Use `uv run eval` for checkpoint playback:

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
```

Logs are grouped by `algo.algo_log_name`; the default in `src/unilab/conf/ppo/config.yaml`
is `rsl_rl_ppo`.

### Episode report, evaluation without rendering, and recording limits

A playback collects the episode counts per termination term
(`Episode_Termination/<term>`) and the episode metrics (`Episode_Metrics/<name>`)
that a Manager-Based env publishes. After the playback, `train` and `eval` print
them as an episode report and store it beside the checkpoint as
`play_episode_report.json`. Only completed episodes are counted.

- `--render-mode none` under `eval` evaluates without a renderer. The policy
  runs with deterministic actions over `training.play_env_num` environments for
  `training.play_steps` steps, and only the report is written. Use it for
  success-rate statistics over many episodes. To get one episode per
  environment, set `training.play_steps` just above the episode step limit.
- `--render-mode record` writes a video of `training.play_env_num`
  environments into the run directory. A recording shows at most 64
  environments; a larger grid fails before any rendering, with an error that
  names `training.play_env_num` and `training.play_render_mode`.

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1 \
  --render-mode none training.play_env_num=1024 training.play_steps=200
```

### Stop at the success criterion

A fixed step budget keeps a run going after its policy has reached the task's
success criterion. `training.stop_on_success` ends the run at the criterion;
`algo.max_iterations` and `training.num_timesteps` remain the cap. The
`franka_pick_cube_vision` owner sets it like this:

```yaml
training:
  stop_on_success:
    success_metric: floor_start_success  # required: an episode metric with reduce: last
    cohort_metric: bootstrapped          # optional: 1.0 on the rows the criterion leaves out
    threshold: 0.99                      # cohort success rate that ends the run
    warmup_iterations: 50                # iteration of the first probe
    interval: 25                         # iterations between probes
    steps: 40                            # control steps of the screen
    confirm_steps: 210                   # optional, with confirm_rate: the horizon of a close screen
    confirm_rate: 0.90                   # screen rate from which the probe is confirmed
```

From `warmup_iterations` on, every `interval` iterations, the runner pauses at
the first action of an iteration. It resets the environments and rolls the
deterministic policy out; every environment starts one episode, and a row
succeeds when its first probe episode ends with `success_metric` set. Rows where
`cohort_metric` reads `1.0` on the first step are left out of both counts;
without a `cohort_metric` every row counts. A row whose episode is still running
when the probe ends does not count as a success.

The screen lasts `steps` control steps. Without `confirm_steps` it is the whole
probe. With `confirm_steps` and `confirm_rate` a screen below `threshold` that
reads at least `confirm_rate` goes on to `confirm_steps`, where episodes that
succeed late count too, as they do in a full evaluation. Set the horizon to the
evaluation's: the `franka_pick_cube_vision` evaluation rolls out for 210 steps.
The probe ends as soon as the verdict is decided, when the successes reach the
threshold or when the still-running episodes can no longer make up for the
failures, so a passing probe is short.

When the success rate reaches `threshold`, the runner saves the checkpoint of the
last completed iteration, `model_<iteration>.pt`, and ends the run:
`run_summary.json` then holds `completion_reason: success_criterion_met` and the
last probe under `success_probe` (its control steps, and the screen rate when it
was confirmed beyond the screen), and no playback follows. Every probe is a
TensorBoard scalar, `Train/success_probe_rate`, and a line in the log. After a
failed probe the run continues from the state the probe left behind; the probe
is not training data and its rewards stay out of the episode statistics.

`null`, the default, keeps the step budget. An unknown metric, or one whose
`reduce` is not `last`, fails before the first iteration, and so does a
`confirm_steps` without `confirm_rate`, a horizon no longer than the screen, or
a rate outside `(0, 1]`. The rule needs one process: together with more than one
rank it fails before training starts.

## Single-node multi-GPU training

`CUDA_VISIBLE_DEVICES` (one entry per rank) enables RSL-RL's synchronous data-parallel PPO path:

```bash
export CUDA_VISIBLE_DEVICES=<gpu-a>,<gpu-b>
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  training.no_play=true

uv run train --algo ppo --task g1_motion_tracking --sim mujoco \
  training.no_play=true
```

`CUDA_VISIBLE_DEVICES` is the sole GPU topology source. Parent entries may be
physical ordinals, UUIDs, or MIG tokens; torchrun remaps each worker to one
visible GPU, so every rank uses its local `cuda:0`. `training.device` remains
only an explicit single-device override and cannot replace rank-local
visibility.

For the IsaacGym, IsaacSim, and Genesis owners, the same topology is also
applied to the simulator environment. Genesis selects its process-wide session
before `gs.init`.

`algo.num_envs` is a **per-rank** count, not a global budget. For `W` ranks,
`N` configured envs, and rollout length `T`:

```text
local samples / iteration  = N * T
global samples / iteration = W * N * T
```

Each rank owns an independent env, policy copy, and rollout storage. Rollouts,
GAE, advantage normalization, and mini-batch shuffling stay rank-local.
RSL-RL broadcasts rank 0's model state at startup and averages gradients after
every PPO mini-batch backward pass. Rank `i` uses `algo.seed + i`.
`training.num_timesteps` is interpreted as a global sample budget and therefore
uses `W * N * T` when deriving the iteration count.

Only rank 0 writes TensorBoard/W&B data, checkpoints, `run_config.json`, and
`run_summary.json`, then optionally enters playback after all ranks have closed
their process group. `run_summary.json` records `world_size`, per-rank/global
env counts, samples per iteration, and aggregate training throughput. RSL-RL's
`Perf/total_fps` is also an aggregate global samples/s metric; reward and episode
statistics remain rank-0-local.

RSL-RL does not synchronize observation-normalizer buffers or environment
curriculum state after startup. Consequently, tasks with observation
normalization (`algo.actor.obs_normalization`, including the current Go2 flat
owner) keep rank-local statistics, and the checkpoint contains rank 0's copy.
This is the upstream RSL-RL distributed semantic, not global-rollout PPO.

The integrated launcher is single-node only. The repository has two-GPU MuJoCo
smoke coverage for `go2_joystick_flat` and `g1_motion_tracking`; this does not
claim multi-node or Motrix multi-GPU support. The launcher sets the NCCL
compatibility defaults `NCCL_P2P_DISABLE=1` and `NCCL_SHM_DISABLE=1`; explicit
environment values win.

## Camera observations

A task adds a camera image to an observation group with `mdp.CameraImage`
(parameters and renderer choices: {doc}`observation terms </en/5-reference/6-manager_terms/2-observations>`):

```yaml
env:
  observations:
    policy:
      terms:
        rgb:
          func: unilab.envs.mdp.CameraImage
          params:
            camera: wrist
            width: 64
            height: 64
            renderer: uniraster
```

The image stays flattened inside the `(num_envs, dim)` observation group. To
consume it as an image, set the actor (or critic) class to
`rsl_rl.models.CNNModel` and list the image entries in `algo.obs_groups`:

```yaml
algo:
  obs_groups:
    actor: [policy, policy/rgb]
    critic: [policy, policy/rgb]
  actor:
    class_name: rsl_rl.models.CNNModel
    cnn_cfg: {output_channels: [32], kernel_size: [3], stride: [2], padding: zeros}
  critic:
    class_name: rsl_rl.models.CNNModel
    cnn_cfg: {output_channels: [32], kernel_size: [3], stride: [2], padding: zeros}
```

`unilab.rl.RslRlVecEnvAdapter` publishes every image term as its own
`(batch, channels, height, width)` entry named `<entry>/<term>`, where
`<entry>` is `actor`, `policy` or `critic`; the group vector drops those
columns. With `history_length > 1` the entry is
`(batch, history_length * channels, height, width)`, oldest frame first. An
`MLPModel` actor or critic keeps reading the flattened pixels, so existing
tasks are unchanged. Training and `uv run eval` derive this from the configured
model class; nothing else needs to be set.

The renderer follows the env device: `fake` on CPU, `uniraster` on CUDA (the
default; install it with the `render` extra).

## Configuration reference

Defaults come from the owner YAML `src/unilab/conf/ppo/config.yaml`. Every field can be
overridden on the command line:

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.algorithm.lam=0.92 \
  algo.algorithm.entropy_coef=0.005
```

### Training efficiency

| Override key | Type | Default | Practical effect |
| --- | --- | --- | --- |
| `algo.num_envs` | int | 4096 | Parallel environments per rank (the go2_joystick_flat/mujoco owner sets 1024) |
| `algo.num_steps_per_env` | int | 24 | Rollout length per env; samples per iteration = num_envs × this |
| `algo.max_iterations` | int | 101 | Number of training iterations (the go2 owner sets 151) |
| `algo.save_interval` | int | 100 | Checkpoint save interval in iterations |
| `algo.algorithm.num_learning_epochs` | int | 5 | SGD epochs over each collected batch |
| `algo.algorithm.num_mini_batches` | int | 4 | Mini-batches per epoch |
| `algo.seed` | int | 1 | Base seed; rank `i` uses `seed + i` |
| `training.device` | str / null | null | Explicit single-device override; null = automatic placement |
| `training.log_interval` | int | 1 | TensorBoard/W&B scalar reporting interval in iterations |

### Policy performance

| Override key | Type | Default | Practical effect |
| --- | --- | --- | --- |
| `algo.algorithm.gamma` | float | 0.99 | Discount factor |
| `algo.algorithm.lam` | float | 0.95 | GAE lambda; lower trades bias for variance |
| `algo.algorithm.entropy_coef` | float | 0.01 | Entropy bonus coefficient (the go2 owner lowers it to 1e-3) |
| `algo.algorithm.learning_rate` | float | 1e-3 | Adam learning rate; initial value under the adaptive schedule (the go2 owner sets 3e-4) |
| `algo.algorithm.schedule` | str | adaptive | LR schedule; `adaptive` steers KL toward `desired_kl` |
| `algo.algorithm.desired_kl` | float | 0.01 | KL target of the adaptive LR schedule |
| `algo.algorithm.clip_param` | float | 0.2 | PPO surrogate clip range |
| `algo.algorithm.value_loss_coef` | float | 1.0 | Weight of the value loss term |
| `algo.algorithm.use_clipped_value_loss` | bool | true | Clip the value targets like the policy objective |
| `algo.algorithm.max_grad_norm` | float | 1.0 | Gradient norm clip |
| `algo.actor.hidden_dims` | list[int] | [512, 256, 128] | Policy MLP layer widths |
| `algo.actor.activation` | str | elu | Policy MLP activation |
| `algo.actor.obs_normalization` | bool | false | Normalize policy observations (the go2 owner enables it) |
| `algo.actor.distribution_cfg.init_std` | float | 1.0 | Initial Gaussian action std (the go2 owner sets 0.5) |
| `algo.critic.hidden_dims` | list[int] | [512, 256, 128] | Critic MLP layer widths |
| `algo.critic.obs_normalization` | bool | false | Normalize critic observations (the go2 owner enables it) |

### Training runtime (`training:` section)

| Override key | Type | Default | Practical effect |
| --- | --- | --- | --- |
| `training.no_play` | bool | false | Skip policy playback after training |
| `training.play_only` | bool | false | Skip training and only play a checkpoint |
| `training.tf32_matmul` | str | ieee | Learner FP32 matmul backend; `tf32` opts into tensor cores with automatic IEEE fallback |
| `training.nan_guard.enabled` | bool | true | Detect non-finite tensors and dump diagnostics |
| `training.nan_guard.check_interval` | int | 32 | Env steps between NaN checks |
| `env.finite_validation_interval` | int | 32 | Steps per batched finite-check poll cycle (env-owned validation strictness) |
| `training.collector_tensor_device` | str | auto | Device of collector-side tensors; `auto` follows the learner |
| `training.logger` | str | tensorboard | Scalar logging backend (`tensorboard` or `wandb`) |
| `training.num_timesteps` | int / null | null | Global sample budget; overrides the derived iteration count when set |
| `training.stop_on_success` | mapping / null | null | End the run when a deterministic probe passes a success metric; `success_metric` is required, the other keys have defaults (see "Stop at the success criterion") |

### Reward term weights

Reward terms live in the task owner YAML under `reward:` — one block per term with
`func`, `weight`, and `params` (example:
`src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml`). Retune a term by editing that
owner YAML or by overriding its weight on the command line:

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  reward.tracking_lin_vel.weight=1.5 \
  reward.action_rate.weight=-0.01
```

Term names and default weights are task-specific; check the `reward:` block of the owner
YAML for the task you train (`src/unilab/conf/ppo/task/<task>/base.yaml`).
