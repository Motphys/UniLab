# Migrating from RSL-RL

UniLab's PPO path drives the upstream `rsl_rl.runners.OnPolicyRunner` directly.
`unilab.rl.adapters.rsl_rl.RslRlVecEnvAdapter` converts the UniLab `TorchEnv`
contract to RSL-RL's current TensorDict-based `VecEnv` interface; PPO itself is
not reimplemented in `unilab.rl.algos`.

## What changes

1. **Environment contract.** `TorchEnv.reset()` returns `(obs_dict, info_dict)`;
   `step()` returns a state whose observations, rewards, and done flags are
   tensors. The adapter maps actor/critic groups and timeout information for
   RSL-RL.
2. **Configuration ownership.** Task, backend, and algorithm selection comes
   from Hydra owner YAML and the top-level CLI rather than a bespoke training
   script per robot.
3. **Checkpoint/run layout.** UniLab PPO runs normally live under
   `logs/rsl_rl_ppo/<TaskName>/<run>/`, with `model_*.pt` and
   `run_config.json` in the same run directory. Resume uses `algo.load_run`
   and `algo.checkpoint`.
4. **Other algorithms are not transparent wrappers.** APPO uses asynchronous
   collection and V-trace correction; SAC and FlashSAC are off-policy. Moving
   from PPO to APPO changes update semantics and configuration.

## Migration steps

1. Port the environment into the generic Manager-Based task structure under
   `src/unilab/tasks/`, keeping observation/action dimensions and termination
   semantics explicit.
2. Translate training values into `src/unilab/conf/ppo/config.yaml` and the
   task owners under `src/unilab/conf/ppo/task/<task>/`. Backend leaves inherit
   only that directory's `base.yaml` and `_self_`.
3. Install the backend requirements plus the current RL extra. Published
   package users need `pip install "unilab[unirl]"`; the legacy `uni_rl` extra
   is removed.
4. Run the canonical command:

   ```bash
   uv run train --algo ppo --task <task> --sim <backend>
   ```

5. Compare fixed-transition observations/rewards first, then compare learning
   curves against the standalone RSL-RL baseline.

The composed `cfg.algo` subtree is passed to the upstream runner, but migration
still requires checking RSL-RL version-specific class names, observation
groups, normalization, and hyperparameter semantics. Do not assume that
similarly named YAML fields produce identical training.

## Checkpoint compatibility boundary

UniLab saves upstream actor/critic state through `OnPolicyRunner`, with
additional UniLab resume metadata. Matching architecture and observation/action
layouts are necessary for any external reuse; they are not a guarantee that a
stock standalone RSL-RL setup can resume a UniLab run unchanged.

Playback also validates the source run's `contract_snapshot` before creating
the environment. An external checkpoint without `run_config.json` needs an
explicit source-less viewer exception and has unverified policy-I/O provenance.
See {doc}`../2-sim_to_sim/7-config_guard`.

## When not to migrate

If an existing standalone pipeline only needs the RSL-RL algorithm and none of
UniLab's task ownership, backend capability checks, deployment tooling, or
other algorithms, keeping that pipeline is reasonable.
