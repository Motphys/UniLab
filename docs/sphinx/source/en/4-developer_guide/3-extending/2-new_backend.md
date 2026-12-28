# Extending UniLab: New Backend

Read {doc}`../2-contracts/2-backend_contract` and
{doc}`/adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot` before
adding backend code.

## Current Backend Shape

Concrete adapters and their public contracts live in `unisim-core`. UniLab's
`create_backend(...)` resolves hosted assets and translates owner options, then
delegates construction to `unisim.create_backend(...)`. The backend names
accepted by the registry, factory, support matrix and CLI come from
`SUPPORTED_SIMS` in `src/unilab/base/backend_names.py`. Only adapters listed
in `DEFAULT_BACKEND_ORDER` participate in automatic backend selection.

Adding a backend therefore crosses the upstream adapter contract and UniLab's
registry, config, dependency, and device-routing owners; it is not just a new
task package.

## Implementation Checklist

1. Implement a `SimBackend` subclass under `unisim.backend.<backend>/` in
   UniSim, and add its adapter declaration and lazy factory dispatch there.
2. Add the UniLab backend name to the registry and CLI allowlists. If the
   UniLab and UniSim names differ, translate them in
   `src/unilab/base/process_device.py`; add only the required runtime
   dependency checks, owner options, and device routing in their existing
   owner modules.
3. Expose optional behavior through the declared `SimBackend` capability
   surface, including `get_tensor_capabilities()`, `get_dr_capabilities()`,
   `get_play_capabilities()`, and `get_capabilities()` as applicable. Extend
   the public interface before an env consumes a new capability; never probe
   backend-private methods from env or training code.
4. Register `make_manager_based_rl_env` for each supported task/backend pair
   and add the corresponding owner YAML leaves. Route user-facing examples
   through `--task <task> --sim <backend>` and do not rely on
   `training.sim_backend=<backend>` as a standalone override.
5. Keep XML, asset, and model inspection in backend init or materialization
   code. Hot env paths should receive cached IDs, arrays, or declared backend
   methods.
6. After changing registered or configured support, regenerate the support
   matrix with `uv run scripts/generate_support_matrix.py --write`; do not
   hand-edit its generated block.

## Validation Near Risk

- Backend import and interface tests: `tests/base/test_backend_imports.py`,
  `tests/base/test_backend_conformance.py`,
  `tests/base/test_sim_backend_smoke.py`
- Backend-specific behavior tests near the feature boundary, such as
  `tests/base/test_motrix_backend_options.py` and
  `tests/base/backend/test_process_device.py`
- CLI runtime requirements and naming: `tests/test_cli_runtime_requirements.py`
- Task/backend config composition and generated support data:
  `tests/config/test_config_system.py`, `tests/scripts/test_support_matrix.py`

## Evidence In Repo

- Backend interface and adapter factory: `unisim.backend.base`,
  `unisim.create_backend`
- UniLab asset/option adapter: `src/unilab/base/backend_factory.py`
- Backend name and device mapping: `src/unilab/base/process_device.py`
- Registry and CLI allowlists: `src/unilab/base/registry.py`,
  `src/unilab/cli.py`
