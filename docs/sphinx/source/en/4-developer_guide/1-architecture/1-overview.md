# Architecture Overview

UniLab is a contract-driven robot learning infrastructure repository. The core
rule is to fix behavior at the owner layer that owns the contract.

## Runtime Model

The async paths use a simulation-to-learner pipeline; transport follows the
backend's declared data plane:

```text
Physics backend                  -> collector / IPC          -> learner
HOST_BRIDGE or DEVICE_RESIDENT      declared tensor transport    torch
```

PPO is synchronous: it defaults to one process and can run RSL-RL data parallel
with one process per GPU on a single host. Each rank owns its env and rollout;
RSL-RL averages gradients after each mini-batch. APPO and off-policy algorithms
use the async runner, shared buffers, and weight synchronization primitives
under `unilab.rl.runtime` (merged from the former `unilab-rl` package; see
{doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`).

## Layer Boundaries

| Layer | Paths | Owns |
| --- | --- | --- |
| Backend | `unisim.backend` | `SimBackend`, physics state, optional capabilities |
| Env | `src/unilab/envs/`, `src/unilab/base/torch_env.py` | MDP semantics, observation, reward, reset |
| Config and registry | `src/unilab/conf/`, `src/unilab/base/registry.py`, `src/unilab/structured_configs.py` | Schema, owner YAMLs, env/backend registration |
| RL algorithms, adapters, and runtime | `src/unilab/rl/` | RSL-RL adaptation, learners, runners, buffers, IPC, and distributed primitives |
| Training assembly | `src/unilab/training/` | Experiment metadata, `run_config.json` snapshots, and log/checkpoint/playback helpers |
| Scripts and CLI | `src/unilab/scripts/`, `scripts/`, `src/unilab/cli.py` | Thin assembly and CLI routing |

## Design Rules

- Keep backend differences in backend implementations, env adapters, and owner
  YAMLs.
- Use `uv run train --algo <algo> --task <task> --sim <backend>` or
  `uv run eval ...` to select the public algorithm/task/backend route. These
  flags compose the matching owner YAML; `training.sim_backend` is an identity
  field.
- Prefer config over branching. The escalation order for any extension is config
  schema -> registry -> env/backend adapter layer -> and only as a last resort a
  script branch.
- Do not parse XML or assets in hot paths such as `step`, `reset`, or interval
  domain randomization.
- If shared env code needs a backend operation, add it to `SimBackend` before
  using it.
- Make evidence-graded claims. Use grades such as `Registered`, `Configured`,
  `Tested`, `Benchmarked`, or `Recommended`; do not claim stable support without
  evidence in the repo.
- Lift reusable primitives to their owning package, or to `src/unilab/base/`
  for shared infrastructure; do not copy them across workflows. New owner logic
  does not belong in the transitional `src/unilab/utils/` package.
- Validate at the closest boundary to the risk: config tests for Hydra changes,
  env tests for observation/reset changes, IPC tests for runner changes.

## Validation

Validate near the risk. A top-level smoke run supplements, but does not replace,
validation at the boundary a change actually touched.

| Change type | Minimum validation |
| --- | --- |
| Docs only | `uv run pytest tests/scripts/test_check_docs.py -q`, plus manually verify every support claim against the repo |
| Hydra / task / reward config | `make test` (`tests/config/`, `tests/scripts/`) |
| Env contract / observation | `make test` (`tests/base/test_torch_env.py` and env tests) plus a 1-iteration smoke run |
| Runner / IPC | `make test`; add `make test-slow` when needed |
| Backend path | the matching backend smoke run, plus a slow test when needed |
| Training entrypoint | the relevant tests plus a 1-iteration smoke run |

Use `make test` for the fast path and `make test-all` (`make check`,
`make test-cov`, and `make test-benchmark-smoke`) before opening a PR.

## Review Checklist

1. Which contract did this change touch?
2. Should this problem be solved at a lower layer?
3. Is backend or task behavior expressed through config, or hidden by a script
   special-case?
4. Is the support claim backed by registry, config, test, or benchmark evidence?
5. Is validation done at the closest boundary to the risk?

## High-Signal Files

- `src/unilab/scripts/train_rsl_rl.py`
- `src/unilab/scripts/train_appo.py`
- `src/unilab/scripts/train_sac.py`
- `src/unilab/scripts/train_flashsac.py`
- `src/unilab/base/torch_env.py`
- `unisim.backend.base`
- `src/unilab/base/registry.py`
- `unilab.rl.runtime.async_runner`
- `src/unilab/training/run.py`

## Related ADRs

- {doc}`ADR index </adr/ADR-0000-index>`
- {doc}`Runtime model and layer boundaries </adr/ADR-0001-runtime-model-and-layer-boundaries>`
- {doc}`Backend capability boundary </adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot>`
- {doc}`Task owner and config compose contract </adr/ADR-0003-task-owner-and-config-compose-contract>`
- {doc}`Registry bootstrap contract </adr/ADR-0004-registry-bootstrap-contract>`
- {doc}`Unified obs critic env and IPC contract </adr/ADR-0005-unified-obs-critic-env-and-ipc-contract>`
- {doc}`RL reintegration into unilab.rl and single distribution </adr/ADR-0016-rl-reintegration-into-unilab-rl>`
