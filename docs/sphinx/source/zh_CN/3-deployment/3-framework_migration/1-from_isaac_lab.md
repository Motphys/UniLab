# 从 Isaac Lab 迁移

迁移 Isaac Lab Manager-Based 任务时，应保留 manager 与 term 结构，只在各自的 owner
边界适配配置、张量访问和场景 capability；不要把任务重写成单体 environment 子类，也不要
把 term 转换为 NumPy。

这是源码级迁移。当前目标路径是：

```text
Hydra owner YAML
  -> plain ManagerBasedRlEnvCfg
  -> Registry + make_manager_based_rl_env
  -> Torch/SimBackend runtime 上的 ManagerBasedRlEnv
  -> 交给现有 training 和 IPC 路径的 TorchEnvState
```

## 兼容边界

```{list-table}
:header-rows: 1
:widths: 28 24 48

* - Isaac Lab 表面
  - UniLab 状态
  - 迁移规则
* - Manager 类别、term 名称和字典顺序
  - Compatible
  - 保持 observation、action、event、reward、termination、command 与
    curriculum term 的顺序。
* - Function/class term 与 `func + params`
  - Compatible
  - 把 import 改为 `unilab.managers`；保留 term 边界和局部
    `reset(env_ids)` 语义。
* - `ManagerBasedRLEnv` / `ManagerBasedRLEnvCfg`
  - 可用 alias
  - UniLab canonical 名称是 `ManagerBasedRlEnv` 与 `ManagerBasedRlEnvCfg`；
    alias 指向同一份实现。
* - 张量数值与运算
  - Adapted
  - 保留 `torch.Tensor` 和 Torch 运算，把读写适配到 UniLab 的 packed entity
    view、manager 契约、dtype 和 `env.device`。
* - 嵌套 `@configclass` task 配置
  - Adapted
  - 把完整 task 声明迁入唯一 Hydra owner YAML；用 `_target_` 选择具体 config
    dataclass，用 dotted `func` 选择 term。
* - `InteractiveSceneCfg`、USD 与 PhysX view
  - Adapted 或 Unsupported
  - 声明 task-owned `SceneCfg` 与 `EntityCfg`；状态和控制只通过
    `SceneEntityCfg` 及公共 entity/backend contract 访问。
* - Omniverse、Isaac renderer 与直接 PhysX mutation
  - 不是可移植的 Manager-term API
  - 不要在 term 中模拟这些调用；只能通过已声明的后端 capability 使用，不支持
    的请求在冷路径绑定时失败。
```

当前张量运行时边界见
{doc}`ADR-0012 </adr/ADR-0012-sole-tensor-manager-and-scoped-backends>`。
ADR-0006 的 NumPy 设计已被取代，只能作为历史背景，不是迁移目标。

UniLab 还提供使用外部 worker 的显式 `isaacsim` 和 `isaacgym` 后端选择（分别为
Python 3.11 和 Python 3.8）。该集成与 Isaac Lab 任务源码迁移是两件事：仍需要对应的
owner YAML 和已注册任务支持，也不会让 USD/PhysX 专用 term 变得可移植。外部运行时的安装
入口由 CLI 指向 `scripts/tools/setup_isaacsim_env.sh` 和
`scripts/tools/setup_isaacgym_env.sh`。

## 迁移步骤

### 1. 盘点来源 task

固定 Isaac Lab revision，并列出来源 manager group、term 名称与顺序、参数、observation
维度、action 维度、reset 行为和 episode timing。写代码前逐项分类：

- 复用已有 `unilab.managers` config 或 `unilab.envs.mdp` term；
- 把 task-specific Torch term 适配到公共 entity/manager view；
- 如果 term 依赖公共 entity 或 `SimBackend` contract 尚未提供的能力，立即停止。

不能用 `getattr`/`hasattr` 探测 backend 对象、返回零，或把任务路由回 legacy env。

### 2. 在冷路径迁移 scene 与 asset

用 task-owned `SceneCfg` 代替源任务的 USD/`InteractiveSceneCfg` 声明，显式声明 term
需要的每个 entity 与 selector。`SceneEntityCfg` 在 materialization 时只解析一次名称和
正则表达式；reset/step 复用缓存 ID 与 Torch view。

Cartpole fixture 使用最小 task-owned MJCF。更复杂的 asset 必须遵守
{doc}`场景组合 <../../4-developer_guide/1-architecture/4-scene_composition>`，并只使用所选
backend 的正式能力。选择外部 IsaacSim 后端不能替代这份声明。

### 3. 迁移 term 代码，不改 manager 结构

保留每个 function/class term 及其参数，保持 Torch batch shape，并在来源 term 返回每环境
数值时继续返回每环境数值。核对 manager 要求的 dtype 和 device；例如，reward 是
`env.device` 上形状为 `(num_envs,)` 的 float32 张量。

Stateful term 在构造时解析 selector、分配 Torch buffer，热路径复用这些 buffer。Python
只拥有 term 实现和可复用 config dataclass，不能再保存一份 task-specific term 启停清单或
默认 weight。

### 4. 让 Hydra 成为唯一 task 配置 owner

在 owner YAML 中声明 scene、timing、group、term、具体 config 类型、callable、参数、
weight 和 observation mapping。例如：

```yaml
env:
  observations:
    policy:
      terms:
        joint_pos_rel:
          func: unilab.envs.mdp.joint_pos_rel
  terminations:
    time_out:
      func: unilab.envs.mdp.time_out
      time_out: true
  policy_observation_group: policy
  critic_observation_group: null

reward:
  alive:
    func: unilab.envs.mdp.is_alive
    weight: 1.0
```

值类型唯一且具体的 manager mapping（observations / events / rewards /
terminations / curriculum / metrics / recorders）可以省略 `_target_`，物化时按字段
类型注解推断；`actions` / `commands` 的基类是抽象的，必须显式声明具体 `_target_`
（如 `unilab.envs.mdp.JointPositionActionCfg`）。`unilab.managers.` 下的 config 类
（如 `SceneEntityCfg`）可以直接写裸类名。

Hydra compose 在冷路径把这份声明物化为 plain typed config。未知字段、无法解析的
`_target_`/`func` 和错误 config 类型都会在 reset/step 之前报错。直接用 Python 构造
config 只用于 focused 底层测试。

#### 执行器模型与指令延迟

执行器动力学保留在机器人或任务的 MJCF 中，不要恢复 `EntityCfg` 执行器层。
对于转子惯量 `J` 和减速比 `N`，将反射惯量 `I = J * N**2` 写入关节的
`armature`。对于固有频率 `omega` 和阻尼比 `zeta`，推导
`kp = I * omega**2`、`kv = 2 * zeta * I * omega`，并在 position 执行器上声明：

```xml
<joint name="knee" armature="0.02"/>
<actuator>
  <position name="knee_drive" joint="knee" kp="40" kv="1.2"/>
</actuator>
```

`JointPositionActionCfg` 与 `MotionJointPositionActionCfg` 还支持
`delay_min_lag` 和 `delay_max_lag`。lag 是包含端点的物理子步数，对应时间范围为
`lag * env.sim_dt`，而不是 `ctrl_dt` 的倍数：

```yaml
env:
  actions:
    joint_pos:
      _target_: unilab.envs.mdp.JointPositionActionCfg
      entity_name: robot
      actuator_names: [".*"]
      delay_min_lag: 0
      delay_max_lag: 2
```

局部 reset 只清除所选环境的延迟历史，初始化或 reset 后的首个目标会回填历史。这些字段
覆盖指令延迟，不覆盖 DC 电机的转矩—转速饱和曲线。

### 5. 只注册一条通用 runtime 路径

Task module 为仓库已经实际支持的每个 backend 注册 `ManagerBasedRlEnvCfg` 与
`make_manager_based_rl_env`。Backend owner YAML 承载 backend 身份与 tuning。用户通过
标准 CLI 选择 compose owner，例如：

```bash
uv run train --algo ppo --task <task> --sim mujoco
```

不要增加 task-specific 训练脚本分支、env factory、runner 或 IPC 路径。

当前 generic factory 规则有一个 maintainer 批准的已注册例外：
`make_g1_walk_env`（`src/unilab/tasks/locomotion/g1/manager_terms.py`）构造
`G1WalkManagerBasedEnv` 子类，承载 G1 walk runtime。其余 Compatible 生产任务直接注册
`make_manager_based_rl_env`。

### 6. 在适配风险附近验证

测试 Hydra compose 与 typed materialization、term 顺序与数学、selector 失败、
observation/action shape、局部 reset，以及至少一个真实已注册 backend 的 transition。
行为应与固定来源 task 对比；完成语义迁移后再做性能 benchmark。

## 任务迁移最终状态

fail-closed 的迁移事实来源是 `src/unilab/tasks/migration_matrix.py`：
`migration_record()` 对没有 entry 的 production task 抛出 `KeyError`。当前矩阵包含三个
生产任务，均标记为 **Compatible** 且 `target=complete`：`Go2JoystickFlat`、`G1WalkFlat`
和 `G1MotionTracking`。该数量只描述矩阵，不表示有多少 Isaac Lab 任务可以免适配迁移。

## 仓库证据

`tests/fixtures/isaac_lab_cartpole/` 迁移了 Isaac Lab commit
`b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8` 的 Manager-Based Cartpole task。它保留
全部 12 个来源 term 的名称和顺序，同时把嵌套 config object 适配为 Hydra YAML，并用
fixture-local MJCF/entity 边界实现 scene/action/reset 访问。其当前 term 返回 Torch 张量。
这是 test-only 证据。

## 另请参阅

- {doc}`Manager-Based API <../../4-developer_guide/1-architecture/6-manager_based_api>`
- {doc}`Env contract <../../4-developer_guide/2-contracts/1-env_contract>`
- {doc}`ADR-0012 </adr/ADR-0012-sole-tensor-manager-and-scoped-backends>`
