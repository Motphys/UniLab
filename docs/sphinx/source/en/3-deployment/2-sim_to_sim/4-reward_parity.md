# Reward Parity Across Backends

A shared reward declaration does not guarantee numerically identical rewards.
Physics, sensor timing, and contact behavior can diverge. The useful check is a
fixed-transition comparison followed by a trajectory-level evaluation with
explicit, task-defined tolerances.

## The protocol

1. Compose both target owners. Fix the seed, initial/reset state, action
   sequence, observation inputs, and command inputs. Use a recorded rollout or
   another deterministic action tensor sequence.
2. Replay the sequence in both backends and inspect the first divergent
   transition. Record total reward and every reward component before comparing
   long-episode returns.
3. Check units, coordinate frames, contact timing, termination/truncation
   masks, and final observations at that transition. Then compare complete
   trajectories and define acceptable tolerances for the task.

Manager-Based environments expose full-width weighted components in
`state.info["reward_components"]`. `env.publish_reward_log()` exposes their
per-term means as `reward/<term>`, before environment-`dt` scaling. With the
default `env.scale_rewards_by_dt: true`, total `state.reward` includes the
additional `env.ctrl_dt` multiplier. Account for that difference instead of
comparing a pre-`dt` component directly with total reward.

SAC/FlashSAC off-policy logging publishes these per-term metrics. RSL-RL PPO
and current Manager-Based APPO do not emit per-term reward keys, so use a
direct environment probe for their parity checks rather than searching their
training logs.

## Interpretation

| Observation | What to inspect first |
|---|---|
| A smooth penalty differs immediately | Units, action scaling, command values, observation frame, and `ctrl_dt` |
| A contact-conditional term differs | Sensor availability, thresholds, contact timing, and update order |
| A termination penalty differs | Non-timeout termination versus timeout masks and final-observation handling |
| Terms agree initially but diverge later | The first physics/contact divergence; later returns are not an isolated reward test |
| A term is zero or missing | Whether the owner disabled it and whether the required backend capability exists |

Do not treat late trajectory divergence alone as proof of a reward bug, and do
not infer backend capability from a zero value without checking the owner and
sensor bindings.

## Automation and guard boundaries

There is no standalone reward-parity script. Put deterministic comparisons near
the task/backend boundary in `tests/`, and assert on explicitly chosen
components and tolerances.

`uv run scripts/audit_sim2sim_contracts.py` is a config audit, not this reward
check. Its `WARNING_LIST` contains only `reward.scales`,
`reward.base_height_target`, `reward.max_tilt_deg`,
`reward.min_base_height`, and the legacy action-latency field. The complete
current Manager-Based `reward` mapping, including `reward.<term>.weight`, is
not captured wholesale by the sim2sim snapshot. Reward parity therefore remains
necessary even when the config guard passes.

## See also

- {doc}`3-contact_and_friction_alignment`
- {doc}`7-config_guard`
- {doc}`../../4-developer_guide/2-contracts/2-backend_contract`
