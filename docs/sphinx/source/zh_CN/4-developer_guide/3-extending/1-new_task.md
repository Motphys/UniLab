# 扩展 UniLab：新任务

从契约出发：{doc}`../2-contracts/1-env_contract`、
{doc}`../2-contracts/3-task_owner` 与
{doc}`/adr/ADR-0005-unified-obs-critic-env-and-ipc-contract`。

## 实现清单

1. 在 `src/unilab/tasks/` 下选取最接近的任务 owner 包。共享 Manager-Based
   runtime 留在 `src/unilab/envs/`；不要新增按任务划分的 env 类或 legacy
   class-config factory。
2. 用 `registry.register_env_config("EnvName", ...)` 注册
   `ManagerBasedRlEnvCfg`（或其他现有 Manager-Based config owner）。
3. 对每个受支持的后端，用 `registry.register_env("EnvName", ...,
   sim_backend=...)` 注册通用 `make_manager_based_rl_env` factory。选择后端
   不需要不同的任务专用 env 实现。
4. 如果任务位于一个新模块中，请把该模块加入包的
   `__unilab_registry_modules__` 元组，以便 `ensure_registries()` 导入它。
   仓库外的第三方任务包还需在 `pyproject.toml` 声明
   `[project.entry-points."unilab.tasks"]`（见
   {doc}`../1-architecture/5-registry`）。
5. 在 owner YAML 中声明 observation、action、reward、event 及其他任务 term。
   设置 `policy_observation_group`，并按需设置
   `critic_observation_group`；Manager 把它们映射为 `obs_groups_spec` 中必需的
   `obs` 和可选的 `critic`，wrapper 与 learner 信任这些维度。
6. 把 reset 与 step 语义保留在 env owner 层：
   `reset(env_ids)` 返回 `(obs_dict, info_dict)`，而 `step(actions)`
   返回 `TorchEnvState`。
7. 把共享任务行为放进 `src/unilab/conf/<algo>/task/<task>/base.yaml`，把
   后端/算法特定选择放进继承它的 `<backend>.yaml` 叶子。每个可运行叶子选择
   `training.task_name` 与 `training.sim_backend`；面向用户的命令使用
   `--task <task> --sim <backend>`，不要把 `training.sim_backend` 当作独立的后端
   override。
8. 域随机化只能通过 Manager-Based event term 与已声明的 `SimBackend`
   capability 协商实现。不支持的 capability 必须 fail closed；不要新增 DR
   manager/provider 协议。
9. 把任务或场景的 keyframe 放进通过 `SceneCfg.fragment_files` 引用的
   任务/场景 XML fragment；不要把 task-level keyframe 放进 `robot.xml`。
   Asset 与 XML 检查只能位于初始化、materialization 或缓存冷路径，不得进入
   `step()`、`reset()` 或随机化热路径。

## 在风险点附近验证

- Registry 与 config 形状：`tests/base/test_registry.py`、
  `tests/config/test_config_system.py`
- Env observation/reset 行为：`tests/base/test_torch_env.py` 以及
  `tests/envs/`、`tests/tasks/` 下最接近的特定任务测试
- 脚本组合：`tests/scripts/test_train_script_configs.py`

## 仓库内证据

- Registry API 与后端 allowlist：`src/unilab/base/registry.py`
- Env 状态契约：`src/unilab/base/torch_env.py`
- 场景配置：`src/unilab/base/scene.py`
- 任务声明是 owner YAML 加 registry 引导，没有按任务划分的 Python env 类：
  `src/unilab/tasks/locomotion/go2/__init__.py` 用 `ManagerBasedRlEnvCfg` 与
  `make_manager_based_rl_env` 按后端注册 `Go2JoystickFlat`。共享任务 term 位于
  `src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml`，后端叶子与其同目录。
  任务自有 term 库示例：`src/unilab/tasks/motion_tracking/g1/manager_terms.py`。
  端到端演练见 {doc}`../../6-how_to/1-onboard_new_robot`。
