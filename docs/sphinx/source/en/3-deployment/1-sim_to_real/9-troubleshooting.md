# Sim-to-Real Troubleshooting

A cookbook of symptoms → possible causes → checks.

## High-frequency joint oscillation / "buzz"

| Possible cause | Check | Next step |
|---|---|---|
| State estimator velocity bias | If the actor uses `base_lin_vel`, compare it with an independent measurement | Tune the estimator or train against the observation the deploy estimator can provide |
| PD gains differ from training | Compare driver Kp/Kd with nominal scene gains and the owner's `env.events.pd_gains` range | Match the trained values or retrain with measured gain variation |
| Action latency differs from training | Compare measured target delay with `delay_min_lag` / `delay_max_lag` (physics substeps) or G1 motion `simulate_action_latency` (one control tick) | Match the measured delay with the correct units and retrain |
| Velocity noise differs from training | Compare encoder noise with `env.observations.<group>.terms.joint_vel.noise` | Adjust the selected owner's noise model; `UniformNoiseCfg` uses `n_min` / `n_max`, not `joint_vel_noise_std` |

## Drift while standing / walking

| Possible cause | Check | Next step |
|---|---|---|
| IMU bias not calibrated | Record gyro output while the robot is stationary | Follow the robot/SDK calibration procedure; UniLab does not define a universal 30-second calibration |
| Foot contact misclassified | Check contact event timestamps where the selected task uses contact | Validate the deploy contact source and any threshold hysteresis |

## Policy succeeds in sim, falls on hardware immediately

First check these contract errors:

1. **Joint order swapped.** Inspect the `policy.onnx` input/output widths and
   compare motor-driver order with `env.scene.entities.robot.joint_names`,
   `actuator_names`, and the selected `env.scene.model_file`.
2. **Action scale or unit mismatch.** Raw actor output is not necessarily
   normalized to [-1, 1]. Apply the selected owner's
   `env.actions.joint_pos.scale`, default-offset, and any motion/encoder-bias
   convention before sending joint-position targets in radians to the driver.
3. **Observation layout mismatch.** Compare the hardware vector with the group
   named by `env.policy_observation_group` — term order, scaling, and then any
   per-term history ordering.

## Policy succeeds in MuJoCo but fails in Motrix (or vice versa)

That's a **sim-to-sim** problem, not sim-to-real. See
{doc}`../2-sim_to_sim/3-contact_and_friction_alignment` and
{doc}`../2-sim_to_sim/4-reward_parity`.

## What to capture before opening a bug report

- Full hardware trace (`obs / action / wall_clock` for the entire run).
- The selected run's `run_config.json`; by default runs live under
  `logs/<algo_log_name>/<task_name>/<run>/`.
- `policy.onnx` and the exact task owner YAML path it was trained from.
- A sim rollout video from that checkpoint with an explicitly recorded seed:

  ```bash
  uv run eval --algo <algo> --task <task> --sim <backend> \
    --load-run -1 --render-mode record algo.seed=<seed>
  ```

- A `git diff` between the run's commit and `main` if any.

## See also

- {doc}`1-overview`
- {doc}`7-safety_layers`
- {doc}`8-latency_budget`
