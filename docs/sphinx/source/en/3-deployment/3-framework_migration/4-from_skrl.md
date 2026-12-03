# Migrating from skrl

skrl offers a broad algorithm catalog. UniLab currently exposes PPO, APPO,
SAC, and FlashSAC through its built-in CLI, with task ownership, backend
capability checks, and deployment tooling around them. Algorithm names alone do
not imply matching update semantics or checkpoint compatibility.

## Mapping skrl concepts to UniLab

| skrl | UniLab |
|---|---|
| `Agent` (PPO, SAC, …) | Upstream RSL-RL PPO or `unilab.rl.algos.{appo,sac,flash_sac}` |
| `RolloutMemory` | APPO's `unilab.rl.runtime.ipc.tensor_rollout_ring_buffer` |
| `ReplayMemory` | Off-policy `unilab.rl.runtime.ipc.replay_buffer` |
| `Trainer` | Algorithm-specific runner assembled by `src/unilab/scripts/train_*.py`; PPO uses upstream `OnPolicyRunner` |
| Environment `Wrapper` | A `TorchEnv` task plus the algorithm adapter, such as `RslRlVecEnvAdapter` for PPO |
| Hyperparameter config | `src/unilab/conf/<algo>/task/<task>/<backend>.yaml` and its same-directory `base.yaml` |

## What to expect

- **No blanket algorithm parity.** Algorithms such as CQL and IQL are not
  built-in UniLab algorithms. APPO also differs from ordinary synchronous PPO
  through asynchronous collection and V-trace correction.
- **The runner lifecycle is algorithm-specific.** PPO remains the upstream
  on-policy runner. APPO and off-policy training use collector/learner
  execution with IPC and shared-memory data structures; do not apply that model
  to every algorithm.
- **The env interface is tensor-native.** Port task code to `TorchEnv` and the
  Manager-Based term contracts. Observations are a dict of tensors, not an
  arbitrary skrl-supported environment format.
- **Config and checkpoints are not drop-in.** Map network shape, observation
  groups, action scaling, normalization, and algorithm parameters explicitly,
  then validate loading and inference.

## Migration checklist

1. Choose the algorithm whose objective and data lifecycle match the source
   agent, rather than selecting only by name.
2. Port the env into the generic Manager-Based `TorchEnv` structure.
3. Put shared task declarations in
   `src/unilab/conf/<algo>/task/<task>/base.yaml` and backend identity/tuning
   in `<backend>.yaml`. Do not use `src/unilab/conf/<algo>/<task>/`, which is
   not the current owner layout.
4. Run the standard command and validate fixed-transition reward parity before
   comparing training curves:

   ```bash
   uv run train --algo <algo> --task <task> --sim <backend>
   ```

See {doc}`3-from_rsl_rl` for PPO and {doc}`6-reward_porting` for term migration.
