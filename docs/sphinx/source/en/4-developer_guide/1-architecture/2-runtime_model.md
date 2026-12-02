# Runtime Model

The detailed runtime contract is in
{doc}`/adr/ADR-0001-runtime-model-and-layer-boundaries` and
{doc}`/zh_CN/4-developer_guide/0-index`. This page keeps the English
summary close to the code paths.

## Runtime Shapes

### Synchronous PPO Paths

`src/unilab/scripts/train_rsl_rl.py` composes Hydra config, calls registry
bootstrap, constructs the strict `TorchEnv` through `registry.make(...)`, and
runs the learner in the same process. The default is single-process. When
`CUDA_VISIBLE_DEVICES` selects multiple GPUs, the parent starts local workers
through the PyTorch elastic launcher and each worker enters the same script.
The RSL-RL path adapts the tensor boundary through `src/unilab/rl/`.

Every rank creates the configured `algo.num_envs`, a policy copy, and rollout
storage; data and GAE are not exchanged across ranks. RSL-RL owns startup model
broadcast, adaptive-KL scalar synchronization, and gradient averaging for each
PPO mini-batch. UniLab's launcher owns only device/rank setup, the shared log
directory, seed offsets, and process-failure propagation. Only rank 0 writes
logs and checkpoints; normalizer buffers, curriculum, and episode statistics
remain rank-local.

### Async APPO And Off-Policy Paths

APPO and off-policy runners use an environment-to-learner split:

```text
Environment tensor loop -> shared IPC carrier -> learner
        ^                                      |
        +------------- SharedWeightSync -------+
```

- APPO uses `APPORunner`, `TensorRolloutRingBuffer`, and `SharedWeightSync`.
- SAC and FlashSAC use one off-policy execution path: `ReplayBuffer`
  provides bounded host ingress, the complete ring lives on one CUDA/MPS
  learner device, and `SharedWeightSync` publishes actor weights.
- `AsyncRunner` in `unilab.rl.runtime.async_runner` owns collector process
  startup, stop signaling, and shared-resource cleanup.

## Boundary Rules

- The Manager-Based runtime returns `TorchEnvState`; CPU-authoritative physics
  backends cross their declared host-bridge H2D/D2H boundaries, while
  CUDA-native backends remain device-resident.
- Trainer-only tensors such as optimizer state and rollout storage belong to
  learner code, not env code.
- Collector/learner protocols must reuse the existing IPC primitives instead of
  creating ad-hoc parallel protocols in scripts.
- Multi-GPU PPO follows RSL-RL's distributed contract. `algo.num_envs` is a
  per-rank value and is never silently divided by world size in scripts.

## Evidence In Repo

- PPO entrypoint: `src/unilab/scripts/train_rsl_rl.py`
- APPO runner: `unilab.rl.algos.appo.runner`
- Off-policy runner: `unilab.rl.runtime.offpolicy.double_buffer_runner`
- IPC primitives: `unilab.rl.runtime.async_runner`,
  `unilab.rl.runtime.ipc.tensor_rollout_ring_buffer`, `unilab.rl.runtime.ipc.replay_buffer`,
  `unilab.rl.runtime.ipc.weight_sync`
