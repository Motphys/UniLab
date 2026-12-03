# Extending UniLab: New Algorithm

Algorithm work must preserve the env, config, and runner contracts. Start with
{doc}`../2-contracts/1-env_contract`, {doc}`../2-contracts/3-task_owner`, and
{doc}`../2-contracts/5-runner_lifecycle`.

## Three Extension Tiers

Ordered from shallowest to deepest; prefer the shallowest tier that meets your
needs.

### 1. Pure Config: Reuse An Existing Algorithm

Change no code — only adjust the Hydra config under `src/unilab/conf/<algo>/`:

- Algorithm hyperparameters are inlined in `src/unilab/conf/<algo>/config.yaml`;
- Each task×backend combination maps to one owner YAML:
  `src/unilab/conf/<algo>/task/<task>/<backend>.yaml`;
- Swapping policy / algorithm implementation classes works through the
  `class_name` dotted paths in the owner YAML (in-repo example:
  `algorithm.class_name: rsl_rl.algorithms:PPO` in
  `src/unilab/conf/ppo/config.yaml` — any `rsl_rl.algorithms:PPO`-compatible
  class works; the `algo.actor:` / `algo.critic:` model classes follow the same
  mechanism and are resolved by rsl-rl's `resolve_callable`), with no new code
  path required.

### 2. `runtime_resolver`: Algorithm Code In Your Own Repository

A researcher imports `unilab.rl` as a library in their own repository and
implements family-specific runtime customizations there — **no fork of UniLab
needed**. The owner YAML declares a dotted path (`module:attr`) via
`algo.runtime_resolver`:

```yaml
algo:
  runtime_resolver: my_pkg.my_module:resolve_my_runtime
```

The resolver receives the resolved algorithm dictionary as
`(rl_cfg: dict)`. Its return contract depends on the algorithm family:

- APPO uses `unilab.rl.algos.appo.resolution`. The returned object must carry
  `runner_cls`; `play_fn` is optional and falls back to the generic APPO play
  entrypoint.
- SAC-family off-policy customization uses
  `unilab.rl.runtime.offpolicy.resolution` and must return an
  `OffPolicyRuntime`. Its optional fields override the learner class, algorithm
  type, actor kwargs/adapter modules, and learner preparation hook while the
  shared off-policy runner and IPC lifecycle remain in place.
- Omitting `runtime_resolver` selects the default runtime. If a configured
  resolver returns `None`, both APPO and off-policy resolution fail closed;
  `None` is not a fallback signal.
- PPO does not use `runtime_resolver`: it drives upstream RSL-RL through
  `unilab.rl.adapters.rsl_rl`, so PPO customization goes through the
  `class_name` config keys (tier 1).

### 3. Modify `unilab.rl` Owner Layers In UniLab

Add algorithm-specific learners and runners under `src/unilab/rl/algos/`.
Change shared collector, IPC, off-policy, or distributed behavior only in
`src/unilab/rl/runtime/`, and keep upstream RSL-RL integration in
`src/unilab/rl/adapters/rsl_rl/`. Async algorithms should reuse `AsyncRunner`,
`ReplayBuffer` / `TensorRolloutRingBuffer`, and `SharedWeightSync` instead of
creating a new IPC lifecycle. Algorithms receive a pickleable `EnvFactory`;
they must not construct concrete envs themselves.

## Footprint Of A CLI-Routable Algorithm

`uv run train --algo <algo>` / `uv run eval --algo <algo>` use
convention-based routing (`available_algos` and `build_route` in
`src/unilab/cli.py`). A non-built-in algo name `<algo>` is routable if and only
if both of the following exist — **no cli.py change required**:

1. `src/unilab/conf/<algo>/config.yaml` — the Hydra config root with the
   algorithm hyperparameters inlined;
2. `src/unilab/scripts/train_<algo>.py` — the entrypoint script, kept as a
   thin assembly shell: compose Hydra, call `ensure_registries()`, construct
   the env through the registry path, then hand control to the runner or
   trainer. Thin-shell precedent: `train_sac.py` /
   `train_flashsac.py` reuse the shared implementation in `train_offpolicy.py`.

On top of that, each task×backend combination needs an owner YAML at
`src/unilab/conf/<algo>/task/<task>/<backend>.yaml`. Unknown algos fail
closed, and the error message lists every available algo (built-in plus
convention-discovered).

Notes:

- Config trees that have a conf directory but no entrypoint script are not
  routable — they are not standalone CLI algos.
- The special script-name mappings for built-in algorithms are preserved:
  `ppo` → `train_rsl_rl.py`, `appo` → `train_appo.py`.
- The dataclasses in `src/unilab/structured_configs.py` are an **optional**
  conventional mirror; there is no ConfigStore enforcement, so a new algorithm
  is not required to add one.

## Implementation Checklist

1. Pick the integration path from the three tiers above: prefer pure config
   over code, and `runtime_resolver` over a fork.
2. Keep third-party adapter naming at adapter boundaries. Do not change the
   internal `obs` plus optional `critic` env contract to match a library.
3. Keep new entrypoint scripts as assembly; no long-term business rules in
   `scripts/`.

## Validation Near Risk

- CLI routing and convention discovery: `tests/test_cli.py`
- Script/config tests: `tests/scripts/test_train_script_configs.py`,
  `tests/scripts/test_train_scripts.py`
- Runtime resolution and lifecycle: `tests/rl/runtime/offpolicy/test_resolution.py`,
  `tests/rl/runtime/test_async_runner.py`
- RL import ownership boundaries: `tests/test_library_import_boundary.py`

## Evidence In Repo

- Structured config dataclasses: `src/unilab/structured_configs.py`
- Training helpers: `src/unilab/training/common.py`,
  `src/unilab/training/run.py`
- Runtime resolvers: `src/unilab/rl/algos/appo/resolution.py`,
  `src/unilab/rl/runtime/offpolicy/resolution.py`
- Pickleable env injection: `src/unilab/base/env_factory.py`
- Existing algorithm packages: `unilab.rl.algos` in this repository (merged
  from the former
  [unilabsim/unilab_rl](https://github.com/unilabsim/unilab_rl); see
  {doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl`)
