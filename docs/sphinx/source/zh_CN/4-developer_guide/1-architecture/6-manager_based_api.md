# Manager-Based API

UniLab 采用“社区兼容 API + UniLab Torch runtime”：manager-facing 模块、term cfg、
function/class term、生命周期和顺序语义以固定的 mjlab 1.6.0 source 为基线；数值实现使用
Torch，并保留现有 `TorchEnvState`、Hydra owner YAML、`SimBackend`、registry 与 IPC contract。

当前 tensor-runtime 结构基线见
{doc}`/adr/ADR-0012-sole-tensor-manager-and-scoped-backends`；
{doc}`/adr/ADR-0011-torch-only-manager-based-runtime` 已被其取代。更早的兼容矩阵和
机械迁移示例仅作为历史背景保留在
{doc}`/adr/ADR-0006-community-manager-api-on-numpy-runtime`。

## 不变量

- 公共 manager 结构优先保持社区语义；不为局部性能制造 UniLab-only term API。
- Manager-Based 是唯一生产 task runtime。`make_manager_based_rl_env()` 提供共享构造
  路径；task-owned factory/subclass（例如 `G1WalkManagerBasedEnv`）必须继续复用
  `ManagerBasedRlEnv` 及其 Manager 生命周期，不得注册绕过 Manager 的第二套 direct
  runtime。
- Production task 只从 Hydra owner YAML 配置：YAML 完整声明 manager/group/term、具体 cfg
  `_target_`、dotted callable、params、weight 与 observation mapping；Registry 冷路径将其
  物化为 plain typed cfg，Python 不保留 task config mirror。
- 未知字段、无法解析的 target/callable、抽象或错误 cfg 类型直接报错；DictConfig 和解析
  不进入 reset/step，scripts 不解释 task 业务规则。
- manager carrier、term return、env ID 和 entity view 使用 Torch tensor；`managers` 与
  `envs` production source 禁止 NumPy import 与 Torch↔NumPy conversion。cold NPZ
  MotionLoader 是 task runtime 的唯一 NumPy leaf，base owner 层只在显式
  adapter/reset-host boundary 内消化 legacy NumPy format。
- `SceneEntityCfg` 在冷路径通过 base scene/entity facade 解析；facade 只调用正式
  `SimBackend` contract，热路径复用缓存 ID/view。
- named-sensor observation term 在构造时通过 `EntityScene.bind_sensor_data(...)` 绑定
  backend-owned view；热路径只读该 view，不重复解析 sensor 名称或 XML/model metadata。
- `ManagerBasedRlEnv` 恰好拥有一次 backend 物化：先完成 manager 构造，再依次执行
  `SimBackend.materialize()` 和 startup event；任何 reset/step 都不能在物化前执行。
- 用户显式空配置可以使用 Null manager；配置请求但 runtime/backend 不支持的能力必须在
  最近边界报错，不能 warning、skip、返回零或回退旧 env。
- 热路径避免明显的重复解析、逐环境 Python 循环、复制和临时分配；进一步优化需要
  benchmark 证明收益，且不能增加不成比例的结构复杂度。

只有被注册、配置和测试覆盖的表面才能声明 Compatible。NumPy/env/config adapter 标为
Adapted；缺少正式 backend contract 的能力标为 Unsupported 并 fail-closed。
