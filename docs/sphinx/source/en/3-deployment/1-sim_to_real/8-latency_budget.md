# Latency Budget

This page documents the latency controls visible in the repository and the
deploy-side measurements needed before hardware bring-up. Treat numeric budgets
as robot-specific measurements, not UniLab defaults or hardware results.

## Latency Surfaces In Repo

| Surface | Configuration and units | Behavior |
| --- | --- | --- |
| Joint-position target delay | `env.actions.joint_pos.delay_min_lag` / `delay_max_lag`, integer **physics substeps** | `JointPositionAction` delays the processed position target. |
| G1 motion one-tick action delay | `simulate_action_latency` on `MotionJointPositionActionCfg`, one **control tick** | Uses the previous raw action instead of the current raw action. |
| Observation delay | Per-term `delay_min_lag` / `delay_max_lag`, integer **control steps** | `ObservationManager` samples lag in the inclusive range; set min=max for fixed delay. |
| Observation history | Per-term `history_length`, a number of frames including the current frame | Stores and optionally flattens history; history alone is not an added delay. |

The retained G1 motion and Go2 owners leave these delays at zero and declare no
observation history. Their `env.ctrl_dt` is `0.02` s (20 ms, 50 Hz), but action
`delay_*_lag` uses `env.sim_dt`, not `ctrl_dt`: Go2 uses 10 ms physics substeps
and the G1 motion owners use 6.666… ms substeps. Convert observation or
one-tick action latency with `lag * ctrl_dt`, and joint-target delay with
`lag * sim_dt`.

## Action Latency

For a fixed 2-substep joint-position target delay:

```yaml
env:
  actions:
    joint_pos:
      delay_min_lag: 2
      delay_max_lag: 2
```

For G1 motion tracking, `simulate_action_latency: true` instead selects the
previous raw action once per control tick. These are different mechanisms and
units; do not combine their lag counts as if both were milliseconds. Keep the
chosen settings in the selected task owner and retrain rather than adding
deploy-only delay later.

## Observation Lag And History

Set observation `delay_min_lag` and `delay_max_lag` on the specific term in the
selected policy group. Do not lag command/reference terms unless the training
owner did so.

For a concatenated flat group with `flatten_history_dim=true`, a term without
history contributes its base dimension; a term with history contributes
`base_dim * history_length`. History frames are flattened oldest-first within
each term, while terms remain in declaration order
(`tests/managers/test_observation_buffers_noise.py`).

## Deploy-Side Measurements

Record these per policy tick in the hardware runtime:

1. `policy_input_timestamp`
2. source timestamps for each sensor or estimator channel
3. `policy_output_timestamp`
4. actuator command send timestamp
5. the action vector before and after clamp / smoothing

Compare the observation vector against a sim rollout built from the same task
owner YAML. If the measured pipeline needs filtering or buffering, encode the
matching behavior in the task owner and retrain, rather than adding it only on
the deploy side. Synthetic MLP benchmarks under `scripts/benchmark/compute/`
do not measure this end-to-end sensor-to-actuator path.

## Symptoms Of Mismatch

- Contact oscillation after enabling torque.
- Action saturation during the first few policy ticks.
- Velocity tracking drift even when the ONNX input width and observation layout
  match.

## See also

- {doc}`6-domain_randomization`
- {doc}`7-safety_layers`
- `src/unilab/envs/mdp/actions/actions.py`
- `src/unilab/managers/observation_manager.py`
