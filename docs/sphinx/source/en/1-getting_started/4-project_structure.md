# Project Structure

UniLab keeps runtime contracts, configuration, training scripts, and docs in
separate owner areas. Use this map when you need to find the right layer before
changing behavior.

| Path | Owner Role |
| --- | --- |
| `scripts/` | Repository-level developer, benchmark, and support-matrix tooling. |
| `src/unilab/scripts/` | Packaged training and playback entrypoints routed by the top-level CLI. |
| `src/unilab/conf/` | Hydra roots and task owner YAMLs. The top-level CLI exposes backend selection as `--task` plus `--sim`, then composes the matching owner YAML. |
| `src/unilab/base/` | Registry, env state, scene, and backend contracts. |
| `src/unilab/envs/` | Task env implementations and task-specific reset, reward, observation, and DR logic. |
| `src/unilab/rl/algos/` | APPO and off-policy algorithm code. |
| `src/unilab/rl/runtime/` | Async runner, distributed launch, IPC, and off-policy runtime primitives. |
| `src/unilab/rl/adapters/` | The direct RSL-RL PPO integration (VecEnv adapter and distributed helpers). |
| `src/unilab/training/` | Shared training helpers for logging, playback, seed handling, and config guards. |
| `src/unilab/visualization/` | Playback, rendering, NaN inspection, and scene/export utilities. |
| `tests/` | Contract, config, env, algorithm, script, and integration tests. |
| `docs/sphinx/source/en/` | English user, deployment, developer, and reference docs. |
| `docs/sphinx/source/zh_CN/` | Chinese docs with compatibility paths handled by the language switcher. |

## Config Layout

The main config roots are:

- `src/unilab/conf/ppo/config.yaml` for torch PPO.
- `src/unilab/conf/appo/config.yaml` for APPO.
- `src/unilab/conf/sac/config.yaml` and
  `src/unilab/conf/flashsac/config.yaml` for SAC and FlashSAC, each with its
  algorithm hyperparameters inlined.

Task owner YAMLs are the backend identity. Examples:

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco
uv run train --algo appo --task go2_joystick_flat --sim mujoco
uv run train --algo sac --task g1_walk_flat --sim mujoco
```

Do not switch backends by overriding `training.sim_backend` alone.

## Where To Go Next

- User training commands: {doc}`../2-user_guide/1-training/1-cli_reference`
- Hydra owner YAMLs: {doc}`../2-user_guide/1-training/2-hydra_config`
- Contracts for contributors: {doc}`../4-developer_guide/0-index`
