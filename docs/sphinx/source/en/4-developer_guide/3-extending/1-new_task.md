# Extending UniLab: New Task

Start from the contracts: {doc}`../2-contracts/1-env_contract`,
{doc}`../2-contracts/3-task_owner`, and
{doc}`/adr/ADR-0005-unified-obs-critic-env-and-ipc-contract`.

## Implementation Checklist

1. Pick the closest task owner package under `src/unilab/tasks/`. Keep the
   shared Manager-Based runtime under `src/unilab/envs/`; do not add a per-task
   env class or a legacy class-config factory.
2. Register `ManagerBasedRlEnvCfg` (or another existing Manager-Based config
   owner) with `registry.register_env_config("EnvName", ...)`.
3. Register the generic `make_manager_based_rl_env` factory for each supported
   backend with `registry.register_env("EnvName", ..., sim_backend=...)`.
   Backend selection does not require separate task-specific env implementations.
4. If the task lives in a new module, add that module to the package
   `__unilab_registry_modules__` tuple so `ensure_registries()` imports it.
   Third-party packages outside this repo additionally declare
   `[project.entry-points."unilab.tasks"]` in their `pyproject.toml` (see
   {doc}`../1-architecture/5-registry`).
5. Declare observations, actions, rewards, events, and other task terms in the
   owner YAML. Set `policy_observation_group` and, when needed,
   `critic_observation_group`; the Manager maps these to the required `obs` and
   optional `critic` entries in `obs_groups_spec`, whose dimensions wrappers and
   learners trust.
6. Keep reset and step semantics at the env owner layer:
   `reset(env_ids)` returns `(obs_dict, info_dict)`, and `step(actions)`
   returns `TorchEnvState`.
7. Put shared task behavior in `src/unilab/conf/<algo>/task/<task>/base.yaml`
   and backend/algo-specific selections in `<backend>.yaml` leaves that inherit
   it. Each runnable leaf selects `training.task_name` and
   `training.sim_backend`; user-facing commands use
   `--task <task> --sim <backend>` rather than a standalone
   `training.sim_backend` override.
8. Implement domain randomization only as Manager-Based event terms negotiated
   through declared `SimBackend` capabilities. Unsupported capabilities fail
   closed; do not add a DR manager/provider protocol.
9. Put task or scene keyframes in task/scene XML fragments referenced through
   `SceneCfg.fragment_files`; do not put task-level keyframes in `robot.xml`.
   Asset and XML inspection belongs to initialization, materialization, or
   caching, never `step()`, `reset()`, or randomization hot paths.

## Validation Near Risk

- Registry and config shape: `tests/base/test_registry.py`,
  `tests/config/test_config_system.py`
- Env observation/reset behavior: `tests/base/test_torch_env.py` and the nearest
  task-specific tests under `tests/envs/` and `tests/tasks/`
- Script composition: `tests/scripts/test_train_script_configs.py`

## Evidence In Repo

- Registry API and backend allowlist: `src/unilab/base/registry.py`
- Env state contract: `src/unilab/base/torch_env.py`
- Scene config: `src/unilab/base/scene.py`
- Task declaration is owner YAML plus registry bootstrap — no per-task Python
  env class: `src/unilab/tasks/locomotion/go2/__init__.py` registers
  `Go2JoystickFlat` with `ManagerBasedRlEnvCfg` and
  `make_manager_based_rl_env` per backend. Shared task terms live in
  `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml`, with backend leaves
  beside it. Task-owned term library example:
  `src/unilab/tasks/motion_tracking/g1/manager_terms.py`. End-to-end
  walkthrough: {doc}`../../6-how_to/1-onboard_new_robot`.
