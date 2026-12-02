# Layer Boundaries

This page is the English checklist for the architecture rule recorded in
{doc}`/adr/ADR-0001-runtime-model-and-layer-boundaries`. The canonical project
standard is {doc}`/zh_CN/4-developer_guide/0-index`.

## Owner Layers

| Layer | Owner paths | Owns |
| --- | --- | --- |
| L0 Backend | `unisim.backend` | Physics backend abstraction, backend-owned scene materialization, backend capabilities. |
| L1 Env | `src/unilab/envs/`, `src/unilab/base/torch_env.py` | MDP semantics, observations, rewards, reset logic, backend-to-task adaptation. |
| L2 Config and Registry | `src/unilab/conf/`, `src/unilab/structured_configs.py`, `src/unilab/base/registry.py` | Hydra composition, owner YAML identity, env/reward registration. |
| L3 Algo and IPC | `src/unilab/rl/algos/`, `src/unilab/rl/runtime/ipc/` | Learners, runners, collectors, replay and rollout buffers, weight sync. |
| L4 Scripts | `scripts/` | Entrypoint assembly only. |

## RL Internal Dependencies

`src/unilab/base/contracts/` is the only `unilab.base` leaf that the RL core may
depend on. It contains type/tensor contracts and imports no registry, Manager,
backend, or algorithm. `rl.runtime` must not depend on `rl.algos`, `training`,
or env-construction layers; `rl.algos` and `rl.adapters` must not construct
concrete environments. The `unilab.rl`, `rl.runtime`, and
`rl.runtime.distributed` package initializers stay lightweight and do not
eagerly import Torch or algorithm stacks. `tests/test_library_import_boundary.py`
guards these rules with AST checks and isolated-process import probes; see
{doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`.

## Rules

- Fix behavior at the owner layer. A training script should not carry long-term
  env, backend, reward, or algorithm business rules.
- Env code may depend on the declared `SimBackend` contract in
  `unisim.backend.base`; if shared env logic needs a new backend
  capability, add it to `SimBackend` before using it.
- Config choices should stay in Hydra owner YAMLs under `src/unilab/conf/`, not in
  Python-side backend switches.
- Asset, XML, and model metadata work belongs on init, materialization, or cache
  paths. Do not move asset parsing into `step()`, `reset()`, or runtime domain
  randomization loops.

## Evidence In Repo

- Architecture contract: {doc}`/adr/ADR-0001-runtime-model-and-layer-boundaries`
- RL stack layering: {doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`
- Backend boundary: `unisim.backend.base`
- Env state contract: `src/unilab/base/torch_env.py`
- Registry construction path: `src/unilab/base/registry.py`
- Training entrypoints: `src/unilab/scripts/train_rsl_rl.py`,
  `src/unilab/scripts/train_appo.py`, `src/unilab/scripts/train_sac.py`,
  `src/unilab/scripts/train_flashsac.py`
