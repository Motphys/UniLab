# 任务 owner config 契约

任务 owner YAML 是一条已 compose 的任务/backend/算法路径的身份。该契约记录在
{doc}`/adr/ADR-0003-task-owner-and-config-compose-contract`；同目录 `base.yaml` 与
backend leaf 的组合规则见
{doc}`/adr/ADR-0023-task-sim-owner-inherits-same-directory-base-only`。

## Owner 路径

- PPO 与 APPO 的 owner YAML 使用
  `src/unilab/conf/{ppo,appo}/task/<task>/<backend>.yaml`。
- Off-policy 算法（SAC / FlashSAC）各自有独立的配置树：
  `src/unilab/conf/<algo>/task/<task>/<backend>.yaml`。

## 必需语义

- 使用对外的 CLI flag 切换 backend，例如
  `uv run train --algo ppo --task go2_joystick_flat --sim mujoco` 或
  `uv run train --algo sac --task g1_walk_flat --sim mjwarp`。
- 对于 off-policy 入口，`--algo <algo>` 选择按算法划分的配置树；owner YAML
  路径为 `src/unilab/conf/<algo>/task/<task>/<backend>.yaml`。
- 每个任务目录必须有 `base.yaml`，持有共享任务契约；每个 backend leaf 的
  `defaults` 只包含 `/task/<task>/base` 与 `_self_`，不得继承另一个 backend leaf。
  `base.yaml` 不是可训练入口，backend leaf 直接持有 `training.task_name` 与
  `training.sim_backend`，并显式声明后端差异。
- `training.sim_backend` 是所选 owner YAML 内部的身份字段，而不是一个独立的
  backend 切换开关。
- 与 backend 相关的 reward、env、scene 与算法差异属于 owner YAML，而不是训练
  脚本。
- 当任务使用奖励时，reward config 必须由 owner YAML 显式注入。

## 仓库中的证据

- PPO owner 示例：`src/unilab/conf/ppo/task/go2_joystick_flat/mujoco.yaml`
- APPO config 根目录：`src/unilab/conf/appo/config.yaml`
- Off-policy config 根目录：`src/unilab/conf/{sac,flashsac}/config.yaml`
- Config 测试：`tests/config/test_config_system.py`、
  `tests/scripts/test_train_script_configs.py`、
  `tests/envs/locomotion/g1/test_g1_owner_contract.py`
