# 扩展 UniLab：新后端

在添加后端代码之前，请先阅读 {doc}`../2-contracts/2-backend_contract` 与
{doc}`/adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot`。

## 当前后端形态

具体 adapter 及其公共契约位于 `unisim-core`。UniLab 的
`create_backend(...)` 解析托管资产并转换 owner 选项，然后把构造委派给
`unisim.create_backend(...)`。任务注册和顶层 CLI 接受的后端名称分别在
`_SUPPORTED_SIM_BACKENDS`（`src/unilab/base/registry.py`）与
`SUPPORTED_SIMS`（`src/unilab/cli.py`）中声明。

因此，新增后端会跨越上游 adapter 契约以及 UniLab 的 registry、config、依赖和
设备路由 owner，而不只是新增一个任务包。

## 实现清单

1. 在 UniSim 的 `unisim.backend.<backend>/` 下实现 `SimBackend` 子类，并在
   上游添加 adapter 声明与惰性 factory 分派。
2. 把 UniLab 后端名称加入 registry 与 CLI allowlist。如果 UniLab 与 UniSim
   名称不同，在 `src/unilab/base/process_device.py` 中转换；只在现有 owner
   模块中添加必需的运行时依赖检查、owner 选项与设备路由。
3. 通过已声明的 `SimBackend` capability 表面暴露可选行为，按适用情况包括
   `get_tensor_capabilities()`、`get_dr_capabilities()`、
   `get_play_capabilities()` 与 `get_capabilities()`。env 消费新能力前先扩展
   公共接口；不得从 env 或训练代码探测后端私有方法。
4. 为每个受支持的 task/backend 组合注册 `make_manager_based_rl_env`，并添加
   对应的 owner YAML 叶子。面向用户的示例走
   `--task <task> --sim <backend>`，不要把
   `training.sim_backend=<backend>` 作为独立 override。
5. 把 XML、asset 与 model 检查保留在后端 init 或 materialization 代码中。
   热路径的 env 应当接收缓存好的 ID、数组或已声明的后端方法。
6. 改动已注册或已配置的支持范围后，运行
   `uv run scripts/generate_support_matrix.py --write` 重新生成支持矩阵；
   不要手改生成块。

## 在风险点附近验证

- 后端导入与接口测试：`tests/base/test_backend_imports.py`、
  `tests/base/test_backend_conformance.py`、
  `tests/base/test_sim_backend_smoke.py`
- 特性边界附近的后端特定行为测试，例如
  `tests/base/test_motrix_backend_options.py` 与
  `tests/base/backend/test_process_device.py`
- CLI 运行时要求与命名：`tests/test_cli_runtime_requirements.py`
- Task/backend config 组合与生成的支持数据：
  `tests/config/test_config_system.py`、`tests/scripts/test_support_matrix.py`

## 仓库内证据

- 后端接口与 adapter factory：`unisim.backend.base`、`unisim.create_backend`
- UniLab 资产/选项 adapter：`src/unilab/base/backend_factory.py`
- 后端名称与设备映射：`src/unilab/base/process_device.py`
- Registry 与 CLI allowlist：`src/unilab/base/registry.py`、`src/unilab/cli.py`
