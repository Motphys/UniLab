# SAC

SAC runs through `src/unilab/scripts/train_sac.py`; FlashSAC has its own
entrypoint and per-algorithm config tree. The main config is
`src/unilab/conf/sac/config.yaml`, with the SAC algorithm defaults inlined there. The
current log name is `sac`.

## Runtime Model

The off-policy runner decouples simulation collection from accelerator learning through
bounded shared memory. A collector subprocess publishes packed transitions
through two ingress slots, while the complete replay ring is authoritative on
one CUDA or Apple MPS learner device. Host replay allocation therefore does not
grow with replay capacity; `ptr` and `size` advance only after a slot's device
copy completes. CUDA commits on a side stream, while MPS device work is
submitted only by the learner thread to avoid background Metal submission.
CPU and XPU training are unsupported; there is no alternate replay pipeline.

## Quick Start

```bash
uv run train --algo sac --task g1_walk_flat --sim mujoco
```

## Key Fields

For the off-policy playback path (`src/unilab/scripts/train_sac.py` / CLI `--algo sac`),
set `training.export_onnx=false` to skip `policy.onnx` export while still recording
playback video. See {doc}`/en/1-getting_started/3-evaluation_and_playback`.

- `algo.algo_log_name=sac`
- `algo.num_envs=4096`
- `algo.batch_size=8192` is the learner batch per update.
- `algo.max_iterations=500`
- `training.use_amp=true` in `src/unilab/conf/sac/config.yaml`

The off-policy device replay path uses synchronized, learner-owned inference:
collectors exchange observations and actions through shared memory and do not own an actor.

```bash
uv run train --algo sac --task g1_walk_flat --sim mujoco \
  algo.num_envs=2048 \
  algo.max_iterations=1000 \
  training.no_play=true
```

## Single-node multi-GPU data parallelism

`CUDA_VISIBLE_DEVICES` is the sole GPU topology source. Each parent entry maps to
one rank; rank 0 spawns the other ranks, and every rank uses its local `cuda:0`:

```bash
export CUDA_VISIBLE_DEVICES=<gpu-a>,<gpu-b>
uv run train --algo sac --task g1_walk_flat --sim mujoco \
  training.no_play=true
```

Each rank owns one learner and one collector. Rank 0 broadcasts the actor,
critics, target critics, and temperature once at startup. Before each actual
optimizer step, the corresponding flat gradients are synchronously averaged
with `all_reduce(SUM) / world_size`; replay data is not exchanged. `algo.num_envs`,
`algo.batch_size`, and `algo.updates_per_step` are per-rank values.

The learner, collector, probe environment, replay, inference ring, and backend
payload in one rank share the same physical GPU. Rank 0 alone owns the terminal,
TensorBoard/W&B output, checkpoints, and run metadata. Automatically named
multi-rank run directories append `_gpuxN`. Collector CPU affinity is partitioned
per rank by default; `training.dp_collector_cpu_ids` supplies explicit per-rank
CPU ids.

Current limits and implementation details:

- The integrated launcher is single-node and uses a run-directory FileStore.
  For NCCL compatibility it defaults `NCCL_P2P_DISABLE=1` and
  `NCCL_SHM_DISABLE=1`; explicit environment values win. These flags do not
  select a particular network interface.
- Attaching DP gradient synchronization makes SAC leave its learner-owned
  whole-cycle CUDA graph path. DP gradient averaging remains in the per-update
  path; `algo.algo_params.use_compile=true` does not imply SAC DP whole-cycle
  capture.
- IsaacGym, IsaacSim, and Genesis receive the rank-local simulator ordinal.
  Genesis binds its process-wide session before `gs.init`.
- MuJoCo has a committed multi-GPU scaling benchmark. MJWarp per-rank placement
  is covered by `tests/base/backend/test_process_device.py` and off-policy
  runner/worker unit tests, but the repository has no MJWarp multi-GPU
  throughput or convergence benchmark.

## Configuration reference

Defaults come from the typed configs in `src/unilab/structured_configs.py`
(`SACConfig`); `src/unilab/conf/sac/config.yaml` carries the same values unless noted.
Every field can be overridden on the command line:

```bash
uv run train --algo sac --task g1_walk_flat --sim mujoco \
  algo.gamma=0.99 \
  algo.algo_params.alpha_init=0.1
```

### Training efficiency

| Override key | Type | Default | Practical effect |
| --- | --- | --- | --- |
| `algo.num_envs` | int | 4096 | Parallel collector environments per rank |
| `algo.batch_size` | int | 8192 | Learner batch per update per rank |
| `algo.replay_buffer_n` | int | 512 | Replay capacity in env-vector sweeps (rows = n × num_envs) |
| `algo.updates_per_step` | int | 4 | Learner updates per env step per rank |
| `algo.learning_starts` | int | 1 | Env-vector sweeps to collect before learner updates start |
| `algo.policy_frequency` | int | 4 | One actor/temperature update every N learner updates; the target critic updates every learner update by default |
| `algo.max_iterations` | int | 500 | Number of training iterations |
| `algo.save_interval` | int | 500 | Checkpoint save interval in iterations |
| `algo.algo_params.use_compile` | bool | true | torch.compile on the learner update; NVIDIA CUDA always uses the validated compiled path, while `false` is an opt-out only on compatibility tiers |
| `algo.seed` | int | 1 | Random seed |
| `training.use_amp` | bool | true | Enable device-supported AMP; the dtype and device gates are controlled by `algo.algo_params.amp_dtype` |
| `training.log_interval` | int | 1 | TensorBoard/W&B scalar reporting interval in iterations |

### Policy performance

| Override key | Type | Default | Practical effect |
| --- | --- | --- | --- |
| `algo.gamma` | float | 0.97 | Discount factor |
| `algo.tau` | float | 0.125 | Target-critic EMA coefficient |
| `algo.actor_lr` | float | 3e-4 | Actor Adam learning rate |
| `algo.critic_lr` | float | 3e-4 | Critic Adam learning rate |
| `algo.actor_hidden_dim` | int | 512 | Actor network width |
| `algo.critic_hidden_dim` | int | 768 | Critic network width |
| `algo.num_atoms` | int | 101 | Atoms of the distributional (C51) critic |
| `algo.obs_normalization` | bool | false | Normalize observations |
| `algo.use_layer_norm` | bool | true | LayerNorm in the networks |
| `algo.algo_params.alpha_lr` | float | 3e-4 | Entropy temperature (alpha) learning rate |
| `algo.algo_params.alpha_init` | float | 0.01 | Initial entropy temperature |
| `algo.algo_params.target_entropy_ratio` | float | 0.0 | Target entropy = −action_dim × ratio (0.0 → target 0) |
| `algo.algo_params.max_grad_norm` | float | 0.0 | Gradient norm clip; 0 disables clipping |
| `algo.algo_params.amp_dtype` | str | auto | AMP dtype: `auto` selects bf16 on CUDA; Apple MPS requires explicit `bf16` plus a runtime capability probe (auto disables AMP there). CUDA `fp16` uses GradScaler and is incompatible with the whole-cycle graph |

### Training runtime (`training:` section)

| Override key | Type | Default | Practical effect |
| --- | --- | --- | --- |
| `training.no_play` | bool | false | Skip policy playback after training |
| `training.play_only` | bool | false | Skip training and only play a checkpoint |
| `training.export_onnx` | bool | true | Export `policy.onnx` during playback |
| `training.cuda_process_sharing` | str / null | null | null = independent CUDA contexts; `mps` requests CUDA MPS (user-managed daemon via `uni-cumps`) |
| `training.dp_gradient_wire_dtype` | str | float32 | Multi-GPU gradient wire dtype; `bfloat16` compresses only FP32 groups with at least 1024 elements, restores FP32 before averaging, and changes precision independently of AMP |
| `training.replay_storage_dtype` | str | float16 | Device replay storage: `float16` quantizes obs/action/critic columns while keeping rewards/dones/truncated in FP32 and up-casting sampled batches to FP32; `float32` keeps the full-FP32 ring |
| `training.nan_guard.enabled` | bool | true | Detect non-finite tensors and dump diagnostics |
| `training.nan_guard.check_interval` | int | 32 | Env steps between NaN checks |
| `env.finite_validation_interval` | int | 32 | Steps per batched finite-check poll cycle (env-owned validation strictness) |
| `training.collector_tensor_device` | str | auto | Device of collector-side tensors; `auto` follows the learner |
| `training.env_steps_per_sync` | int | 1 | Env steps per collection sync |
| `training.inference_slot_capacity` | int | 1 | In-flight learner-inference requests; 1 keeps inference serialized |
| `training.collector_metrics_interval` | int | 32 | Collector steps between metric flushes |
| `training.replay_ingress_depth` | int | 2 | Replay-ingress chunks allowed in flight |
| `training.replay_ingress_slot_rows` | int / null | null | Rows per ingress chunk; null = one chunk per collector vector |
| `training.replay_prefetch_mode` | str | one_tick | Replay prefetch strategy |
| `training.trace_enabled` | bool | false | Chrome-trace profiling of the off-policy runtime |
| `training.trace_output_dir` | str / null | null | Trace output directory |
| `training.trace_thread_time` | bool | false | Include thread time in traces |
| `training.trace_cuda_events` | bool | true | Record CUDA events in traces |
| `training.nvtx_profile_ranges` | bool | false | Emit NVTX ranges for external profilers |
| `training.torch_threads.enabled` | bool | true | Pin torch CPU thread counts per process role |
| `training.torch_threads.learner_num_threads` | int / str | auto | Learner intra-op threads; `auto` resolves from the host CPU count |
| `training.torch_threads.collector_num_threads` | int / str | auto | Collector intra-op threads |
| `training.dp_collector_cpu_ids` | list / null | null | Explicit CPU ids per rank; null auto-partitions `cpu_count // world_size` |
| `training.logger` | str | tensorboard | Scalar logging backend (`tensorboard` or `wandb`) |

### Reward term weights

Reward terms live in the task owner YAML under `reward:` — one block per term with
`func`, `weight`, and `params` (example:
`src/unilab/conf/sac/task/g1_walk_flat/base.yaml`). Retune a term by editing that
owner YAML or by overriding its weight on the command line:

```bash
uv run train --algo sac --task g1_walk_flat --sim mujoco \
  reward.tracking_lin_vel.weight=2.5
```

Term names and default weights are task-specific; check the `reward:` block of the owner
YAML for the task you train (`src/unilab/conf/sac/task/<task>/base.yaml`).
