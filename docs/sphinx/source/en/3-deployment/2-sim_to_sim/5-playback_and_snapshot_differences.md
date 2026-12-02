# Playback and Snapshot Differences

Playback has two independent choices: which backend advances physics, and
which renderer presents the resulting state. Do not infer one from the other.
`--sim` selects the physics owner; `--render-mode` selects the play route.

## Current playback profiles

| Backend | Physics-state playback | Native interactive renderer / video | UniLab playback route |
|---|---|---|---|
| MuJoCo | Yes | No / No | Shared MuJoCo interactive and offline rendering |
| MJWarp | Yes | No / No | MJWarp physics with the shared MuJoCo renderer; owners normally use explicit `record` |
| Motrix | Yes | Yes / Yes, except in whole-model-variant mode | Native `interactive` / `record`, or a physics-state frontend when supported |
| Genesis | Yes in the UniSim adapter | Yes / Yes | Native `interactive` / `record`; top-level `eval --render-mode viser` currently rejects Genesis explicitly |

For native backend playback, `training.play_render_mode` is resolved through
`SimBackend.resolve_play_render_plan(...)`. Unsupported modes fail at that
boundary. Viser is a UniLab-level exception: it uses the physics-state playback
contract and per-environment MuJoCo playback models, bypasses the backend's
native render-plan resolver, and does not record a video.

Use the top-level CLI so owner composition, play-only injection, and contract
preflight all run:

```bash
# Record a G1 rollout with MJWarp physics through the shared MuJoCo renderer.
uv run eval --algo ppo --task g1_walk_flat --sim mjwarp --load-run -1 --render-mode record

# Browser playback with MuJoCo physics; this requires a supporting checkpoint/run.
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1 --render-mode viser
```

`scripts/play_viser.py` is the source-checkout wrapper around the packaged
viewer. The packaged implementation is `src/unilab/scripts/play_viser.py`, and
its session setup shares `src/unilab/visualization/interactive_playback.py`.
These are implementation references, not replacements for the canonical
`uv run eval` commands above.

## Two meanings of “snapshot”

A **physics-state snapshot** is the backend's detached
`[time, qpos, qvel, ...]` representation used by interactive/Viser rendering.
It is a render/diagnostic host boundary. Availability is reported by
`get_play_capabilities().supports_physics_state_playback`; the viewer also
checks the state layout and playback model before applying it.

A **training config snapshot** is `run_config.json` beside a run's checkpoints.
`ExperimentTracker` writes its `contract_snapshot` mapping at training start.
It is used for policy-I/O validation, not for restoring or rendering physics
state. See {doc}`7-config_guard`.

Neither env nor algorithm code should call backend-private snapshot or renderer
methods. New requirements belong in the public backend capability contract;
unsupported combinations fail instead of silently changing renderer or physics
backend.

## See also

- {doc}`6-capability_gaps`
- {doc}`7-config_guard`
- {doc}`/adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot`
