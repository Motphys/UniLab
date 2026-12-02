# Manager-Based API

UniLab uses a community-compatible manager API on its Torch runtime. Manager modules,
term configs, function/class terms, lifecycle ordering, and reset semantics follow the
pinned mjlab 1.6.0 source. Numeric execution uses Torch tensors while preserving UniLab's
`TorchEnvState`, Hydra owner YAML, `SimBackend`, registry, and IPC contracts.

The current tensor-runtime structural baseline is
{doc}`ADR-0012 </adr/ADR-0012-sole-tensor-manager-and-scoped-backends>`, which
supersedes {doc}`ADR-0011 </adr/ADR-0011-torch-only-manager-based-runtime>`.
The older compatibility matrix and mechanical migration example remain in
{doc}`ADR-0006 </adr/ADR-0006-community-manager-api-on-numpy-runtime>` as
historical context.

## Invariants

- Community manager semantics and a general structure take priority over local
  optimizations that would create a UniLab-only term API.
- Manager-Based is the sole production task runtime.
  `make_manager_based_rl_env()` provides the shared construction path;
  task-owned factories and subclasses, such as `G1WalkManagerBasedEnv`, must
  retain `ManagerBasedRlEnv` and its Manager lifecycle. A second direct runtime
  that bypasses the Manager must not be registered.
- Production tasks are configured only from Hydra owner YAML. YAML fully
  declares managers, groups, terms, concrete cfg `_target_` values, dotted
  callables, params, weights, and observation mappings. The Registry
  materializes plain typed configs on the cold path; Python does not mirror
  task-specific config declarations.
- Manager carriers, term returns, environment IDs, and entity views use Torch
  tensors. Production `managers` and `envs` source rejects NumPy imports and
  Torch↔NumPy conversions. The cold NPZ MotionLoader is the only task-runtime
  NumPy leaf, while base owners consume legacy NumPy formats only inside explicit
  adapter/reset-host boundaries.
- `SceneEntityCfg` resolves through a base-owned scene/entity facade on the cold path.
  The facade uses only the public `SimBackend` contract, and hot paths reuse cached IDs
  and views.
- Named-sensor observation terms bind a backend-owned view through
  `EntityScene.bind_sensor_data(...)` during construction; their hot path only reads
  that view and never re-resolves sensor names or XML/model metadata.
- `ManagerBasedRlEnv` owns backend materialization exactly once: manager construction
  completes, then `SimBackend.materialize()` and startup events run before any
  reset or step.
- Explicitly empty configuration may use a Null manager. A requested capability that
  is unavailable fails at the nearest boundary; it is never skipped, zero-filled, or
  routed back to a legacy environment.
- Hot paths avoid obvious repeated parsing, per-environment Python loops, copies, and
  temporary allocations. Further optimization requires benchmark evidence and must
  not add disproportionate structural complexity.

Only surfaces backed by registration, configuration, and tests may be called
Compatible. NumPy/env/config adapters are Adapted; capabilities without a formal
backend contract are Unsupported and fail closed.
