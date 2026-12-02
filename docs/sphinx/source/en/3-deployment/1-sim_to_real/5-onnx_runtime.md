# ONNX Runtime

UniLab exports ONNX policies from the existing training playback paths. Use the
same algorithm family and task owner that produced the checkpoint. Export and
verification behavior differs by algorithm path.

## Export Paths

| Algorithm path | Entry script | Export behavior in repo |
| --- | --- | --- |
| PPO (torch) | `src/unilab/scripts/train_rsl_rl.py` | When run as a script, the entrypoint sets `EXPORT_POLICY=True`; playback calls `runner.export_policy_to_onnx(...)` and `runner.export_policy_to_jit(...)`. This path does not call UniLab's ONNX Runtime verification helper. |
| APPO | `src/unilab/scripts/train_appo.py` | Playback writes `policy.onnx`, then compares ONNX Runtime output with PyTorch on one random input. |
| SAC / FlashSAC | `src/unilab/scripts/train_sac.py` / `src/unilab/scripts/train_flashsac.py` | Shared playback in `src/unilab/scripts/train_offpolicy.py` writes `policy.onnx` when `training.export_onnx=true` (the default), uses `actor.as_export_module()`, and runs the same comparison. |

## Commands

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1

uv run eval --algo appo --task g1_motion_tracking --sim mujoco --load-run -1

uv run eval --algo sac --task g1_walk_flat --sim mujoco --load-run -1
```

`uv run eval` sets playback mode and maps `--load-run` to the checkpoint
selector used by the routed training script. The exported file is written into
the selected run directory. For deployment, keep `policy.onnx` together with
that run's `run_config.json` and the task owner YAML path. The composed run
configuration records the observation, action, and algorithm settings that the
runtime must reproduce.

## Verifying the Exported Graph

Do not infer numerical parity from the existence of `policy.onnx`. Export and
verification run inside a non-fatal playback guard. For APPO/SAC/FlashSAC, the
helper uses ONNX Runtime's `CPUExecutionProvider` on one random input and prints
`ONNX export verified OK.` when maximum absolute difference is at most `1e-4`;
a larger difference only prints a warning. PPO playback does not perform this
UniLab check.

This sample comparison does **not** establish parity for every input or prove
that your hardware loop assembles the same input vector. When SAC/FlashSAC
playback has an observation normalizer, it applies that normalizer before
calling the exported actor and before verification, so raw-observation
preprocessing remains part of the deployment contract. Before hardware bring-up:

- Read the actor obs width off the composed config (not off a doc table) and
  confirm it matches the ONNX input width.
- Confirm term order, scaling, normalization, and any per-term history against
  the group named by `env.policy_observation_group`. For G1 whole-body tracking,
  see {doc}`2-g1_whole_body`.

## See Also

- {doc}`8-latency_budget`
- {doc}`7-safety_layers`
