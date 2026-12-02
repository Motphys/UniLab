# Sim2Sim Contract Status

`src/unilab/utils/sim2sim.py` is the runtime source of truth for policy-I/O and
network-shape compatibility. The full current owner table and field guidance are
maintained in the {doc}`Chinese contract status page
</zh_CN/4-developer_guide/9-sim2sim_contract_status>`. A transferable verdict is
a config-contract result, not a claim of dynamics equivalence, convergence, or
deployment performance.

## Runtime Contract

- Training writes present DENYLIST and WARNING_LIST fields to
  `run_config.json.contract_snapshot`; ALLOWLIST fields are excluded.
- On playback routes with preflight enabled, the source snapshot is validated
  against the target composed Hydra config before environment construction.
  Preflight is skipped for an explicit source-less run and for the direct PPO
  interactive viewer with `interactive.sim2sim=false`. When preflight runs,
  missing, malformed, unknown, or retired snapshot keys fail closed even with
  `strict=False`.
- DENYLIST mismatches raise by default and become warnings only in non-strict
  mode. WARNING_LIST differences are reported; ALLOWLIST fields may vary.
  Asymmetric presence of `env.` structural fields is included in these mismatches.
- Checkpoint dimension guards translate only tensor `size mismatch` errors into
  Sim2Sim diagnostics. Other load errors propagate unchanged.

Implementation evidence: `src/unilab/utils/sim2sim.py`,
`src/unilab/training/experiment.py`,
`src/unilab/visualization/interactive_playback.py`, and
`tests/training/test_sim2sim_resolver.py`.

## Current Audit

Reproduce the read-only audit with:

```bash
uv run scripts/audit_sim2sim_contracts.py --trees ppo appo sac flashsac
```

The audited pairs are MuJoCo↔Genesis, MuJoCo↔MJWarp, MJWarp↔Genesis,
MuJoCo↔IsaacGym, and MuJoCo↔IsaacSim. The current workspace run reports five
`TRANSFERABLE` task rows and no `BLOCKED` rows:

| Config tree | Task | Audited result |
| --- | --- | --- |
| PPO | `g1_walk_flat` | All three MuJoCo/MJWarp/Genesis pairs pass |
| SAC | `g1_motion_tracking` | All three MuJoCo/MJWarp/Genesis pairs pass |
| SAC | `g1_walk_flat` | All five audited pairs pass |
| FlashSAC | `g1_motion_tracking` | All three MuJoCo/MJWarp/Genesis pairs pass |
| FlashSAC | `g1_walk_flat` | MuJoCo↔MJWarp passes |

Every other discovered task row is `N/A` because it has no audited pair. N/A is
not evidence of either compatibility or incompatibility. In particular, Motrix,
Newton, SuperDex, Drake, and Motrix Warp are not currently in `CONTRACT_PAIRS`.
See the Chinese page for the complete table and update it after rerunning the
audit; never substitute this static summary for play-time validation.

Audit evidence: `scripts/audit_sim2sim_contracts.py` and
`tests/scripts/test_audit_sim2sim_contracts.py`.
