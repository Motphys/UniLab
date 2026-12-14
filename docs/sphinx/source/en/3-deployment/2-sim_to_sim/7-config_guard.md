# Cross-Backend Config Guard

When replaying a checkpoint with another owner, UniLab compares the target
config with the policy contract captured at training time. The check runs
before environment construction; checkpoint loading has a second dimension
check. Neither check proves physics or reward parity.

## A repository-tested example

The `g1_walk_flat` MuJoCo and Genesis owners agree on the guarded fields. This
pair is covered by `tests/training/test_sim2sim_resolver.py` and by the read-only
owner audit:

```bash
# Train with MuJoCo, then replay the resulting run with Genesis.
uv run train --algo ppo --task g1_walk_flat --sim mujoco
uv run eval --algo ppo --task g1_walk_flat --sim genesis --load-run -1

# Audit composed PPO owners without creating an environment.
uv run scripts/audit_sim2sim_contracts.py --trees ppo
```

The audit currently prints `TRANSFERABLE` for the MuJoCo/Genesis pair. This is
a statement about its compared config fields only. Use an explicit run ID
instead of `-1` when the latest run is not the intended source run.

## Guard chain

1. **Training:** `ExperimentTracker.start()` writes `run_config.json` beside the
   run's checkpoints, including a `contract_snapshot` extracted by
   `extract_contract_snapshot`. The checkpoint tensors are not rewritten. For
   PPO, the default location is
   `logs/rsl_rl_ppo/<TaskName>/<run>/run_config.json`.
2. **Owner selection:** `eval` composes the target selected by `--algo`,
   `--task`, and `--sim`, then injects `training.play_only=true`. On the normal
   training-script eval route, a missing target owner can fall back to a
   sibling owner with the requested backend reapplied internally; training has
   no such fallback. The preflight still runs, and this fallback is not a
   task-support claim or a guarantee for every dedicated viewer route.
3. **Before environment creation:** PPO/APPO/SAC/FlashSAC playback calls
   `resolve_sim2sim_config` with the source run directory and target config.
4. **Weight loading:** `policy_load_dim_guard` translates checkpoint tensor
   size-mismatch errors into a sim2sim diagnostic. Unrelated load errors pass
   through unchanged.

## Guarded fields

The authoritative lists are in `src/unilab/utils/sim2sim.py`.

| Tier | Behavior | Current fields |
|---|---|---|
| **DENYLIST** | A value mismatch raises `CrossBackendIncompatibleError` in strict mode | `algo.obs_groups`; `env.observations`; `env.actions`; `env.policy_observation_group`; `env.critic_observation_group`; `env.control_config.action_scale`; `env.ctrl_dt`; `env.commands.vel_limit`; `env.commands.motion.params.sampling_mode`; `algo.actor.hidden_dims`; `algo.critic.hidden_dims`; `algo.actor.class_name`; `algo.critic.class_name`; `algo.actor.activation`; `algo.critic.activation`; `algo.actor.obs_normalization`; `algo.critic.obs_normalization`; `algo.obs_normalization` |
| **WARNING_LIST** | Prints a warning and continues | `reward.scales`, `reward.base_height_target`, `reward.max_tilt_deg`, `reward.min_base_height`, `env.control_config.simulate_action_latency` |
| **ALLOWLIST** | Excluded from the snapshot | `training.sim_backend`, `env.scene`, `training.play_steps`, `env.noise_config` |

`env.control_config.action_scale` is retained for historical snapshots; current
Manager-Based owners normally express action scaling inside `env.actions`.
Asymmetric presence of an `env.*` DENYLIST field also fails closed because the
guard cannot prove that an omitted side's runtime default is equivalent.

Two narrow normalizations avoid false denials: `log_goal` and `show_rays` are
removed from `env.actions` comparisons because they only affect playback debug
visualization, and the ray-caster identity `uni_ray` is normalized to `uniray`.
Other observation/action changes remain guarded.

The whole current Manager-Based `reward` mapping is **not** snapshotted. In
particular, `reward.<term>.weight` is not covered by `reward.scales`. Run
{doc}`4-reward_parity` separately.

## Mismatches and snapshot integrity

To resolve a DENYLIST mismatch, align the target owner's policy-I/O contract
with the training contract. An explicit
`uv run eval ... training.sim2sim_strict=false` downgrades contract mismatches
to warnings, including structural-presence mismatches. It does not bypass
snapshot-integrity validation or the checkpoint dimension guard.

Replay fails closed, regardless of `sim2sim_strict`, when the source
`run_config.json` is missing, invalid JSON, not a JSON object, lacks a mapping
`contract_snapshot`, or contains keys outside the current schema. Retired keys
such as `env.sampling_mode`, `algo.policy.actor_hidden_dims`,
`algo.policy.critic_hidden_dims`, and `algo.empirical_normalization` are not
aliased. There is no offline migration tool: create a new training run with a
supported snapshot, or explicitly use a source-less external-checkpoint path.
Historical weight files are not modified, but weights alone do not satisfy the
preflight.

The direct PPO interactive viewers have an explicit
`interactive.sim2sim=false` escape for external checkpoints that have no
UniLab run snapshot. Use it only when accepting that the policy-I/O provenance
is unverified; it does not make a malformed normal eval snapshot valid, and it
is not a shared APPO/SAC/FlashSAC bypass.

## Audit scope

`uv run scripts/audit_sim2sim_contracts.py --trees ppo appo sac flashsac`
composes owners and compares DENYLIST/WARNING_LIST values without constructing
an environment. It currently audits MuJoCo/MJWarp/Genesis pairs and
MuJoCo/Isaac pairs where present. Motrix, Newton, SuperDex, Drake, and
`mtxwarp` are not automatically covered by those pairs. `N/A` means no audited pair, not
support or incompatibility; inspect compose errors separately.

## See also

- {doc}`1-backend_swap`
- {doc}`4-reward_parity`
- {doc}`5-playback_and_snapshot_differences`
- {doc}`../../4-developer_guide/9-sim2sim_contract_status`
