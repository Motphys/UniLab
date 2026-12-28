---
orphan: true
---

# ADR-0025 Custom Compiled Rollout Runtime Boundary Under `cfg.compile` / `CompiledRolloutEnv`

语言: 简体中文

- Status: Proposed
- Date: 2026-12-25
- Owners: Env / Compiler / RL Runtime maintainers
- Supersedes: None
- Superseded by: None
- Driving issue: [UniLab #2771](https://github.com/Motphys/UniLab/issues/2771)（关联修复 [#2769](https://github.com/Motphys/UniLab/issues/2769)、[#2770](https://github.com/Motphys/UniLab/issues/2770)）

## Context

UniLab 1.8.0（PR #2767）引入了 `ManagerBasedRlEnvCfg.compile`（`CompileCfg`）、单实体
MDP 编译器 `CompiledTaskRuntime` 以及跨边界协议 `CompiledRolloutEnv` /
`RolloutTensorBuffers`（`src/unilab/base/contracts/rollout.py`），供单进程双流
`ColocatedOffPolicyRunner` 在 GPU 上捕获统一 rollout CUDA Graph。

但在下游多实体任务（如灵巧手 + 被操作物体 + 静态支撑体）接入时暴露了三个边界耦合：

1. `ManagerBasedRlEnv.__init__` 在 `cfg.compile.mode != "eager"` 时硬编码构造具体类
   `CompiledTaskRuntime`，且 `ManagerBasedRlEnv.compiled_runtime` 仅标注为
   `CompiledTaskRuntime | None`。而 `trace_task_ir()` 明确对多实体场景 fail closed，
   导致多实体子类无法通过 `cfg.compile` 注入任务自有的编译运行时，只能绕开
   `cfg.compile` 并覆写大量内部属性。
2. `CompileCfg.mode` 仅允许 `eager` / `inductor` / `triton` / `warp` / `agent_cuda`，
   缺少表达"由子类 `_build_compiled_runtime()` 提供自定义运行时"的模式边界。
3. `ColocatedOffPolicyRunner` 使用只检查 5 个属性的鸭子类型判断 `has_rollout_contract`
   放行环境，并用 `getattr(..., None)` 软读取 `graph_generators` 与 `on_graph_replay`，
   与 `CompiledRolloutEnv` 声明的完整 7 成员契约不一致；遗漏 `on_graph_replay` 或
   `graph_generators` 会导致外部图重放后静默跳过 host transitions、步数计数推进或
   CUDA RNG 生成器注册。

## Decision

建立通用的、任务无关的编译运行时注入边界，保持内置单实体任务的默认行为不变，并将多实体
`trace_task_ir` IR 降低保持在独立范围之外：

1. **纯叶子协议 `CompiledStepRuntime`**（`src/unilab/base/contracts/rollout.py`）：
   - 继承 `CompiledRolloutEnv`（7 成员：`rollout_buffers`、`supports_device_graph_capture`、
     `bind_step_capture`、`reset_in_place`、`step_in_place`、`graph_generators`、
     `on_graph_replay`），并增加 `ManagerBasedRlEnv.step()` / `close()` 委托的两个生命周期
     方法：`step_with_standalone_graph()` 与 `release_graphs()`。
   - 保持 `unilab.base.contracts` 为纯 stdlib/Torch 叶子，不引入 env、compiler 或 unisim 依赖。
   - 显式在 `CompiledRolloutEnv` 文档契约中固定图捕获不变量：`supports_device_graph_capture`
     为真时 `step_in_place()` 必须零 host sync、张量地址固定（eager 回退不可捕获）；eager 预热
     不调用 `on_graph_replay()`，仅在非捕获 `step_in_place()` 中推进计数，外部图重放后由
     `on_graph_replay()` 零同步重放 host transitions 并推进计数。
2. **受保护构造钩子与捕获辅助协议**（`src/unilab/envs/manager_based_rl_env.py`）：
   - 新增受保护工厂方法 `ManagerBasedRlEnv._build_compiled_runtime(compile_cfg, rollout_buffers) -> CompiledStepRuntime | None`，
     在 `cfg.compile.mode != "eager"` 且 `self._rollout_buffers` 分配完成后调用；默认构造内置
     `CompiledTaskRuntime(self, compile_cfg, rollout_buffers)`。
   - 构造期 fail closed 校验：返回值非 `None` 时必须满足 `isinstance(runtime, CompiledStepRuntime)`
     且 `runtime.rollout_buffers is self._rollout_buffers`，否则立即抛出 `TypeError` / `ValueError`。
   - `ManagerBasedRlEnv.compiled_runtime` 返回类型放宽为 `CompiledStepRuntime | None`；
     `unilab.compiler.verifier` 仅在 `isinstance(rt, CompiledTaskRuntime)` 时访问单实体 IR 内部字段。
   - 保留并提供受保护捕获生命周期辅助（`_supports_external_step_capture`、
     `_bind_external_rollout_capture`、`_replay_external_rollout_capture`、
     `_release_external_rollout_captures`），使子类及自定义 `CompiledStepRuntime` 可复用统一
     `thread_local` 捕获、GC 挂起、多图句柄保活、`close()` 释放顺序及 host transition 重放逻辑。
3. **`CompileCfg.mode` 边界**（`src/unilab/compiler/config.py`、`src/unilab/compiler/runtime.py`）：
   - 新增 `mode="custom"` 专用于子类覆写 `_build_compiled_runtime()` 的自定义编译运行时；
   - `CompiledTaskRuntime.__init__` 在 `trace_task_ir()` 前 fail closed 校验仅接受四种内置模式
     （`inductor`、`triton`、`warp`、`agent_cuda`），未覆写钩子而传入 `"custom"` 时立即报清晰
     `ValueError`。子类覆写 `_build_compiled_runtime()` 也会收到任意非 `"eager"` 模式，可自行处理或
     委托 `super()`。
4. **`ColocatedOffPolicyRunner` 严格契约准入**（`src/unilab/rl/runtime/offpolicy/colocated_runner.py`）：
   - 移除 5 属性部分鸭子类型放行，统一要求完整 7 成员 `isinstance(env, CompiledRolloutEnv)`；
   - 若环境声明 `supports_device_graph_capture=True` 但未完整实现 `CompiledRolloutEnv`，构造期立即
     fail closed 抛出 `TypeError` 并列出缺失成员，杜绝静默跳过 `on_graph_replay` 或 `graph_generators`；
   - 双流捕获路径直接调用 `env.graph_generators()` 与 `env.on_graph_replay()`，不再使用 `getattr` 软跳过。

## Stable Contracts

- `CompiledStepRuntime` 定义在 `unilab.base.contracts.rollout` 并从 `unilab.base.contracts` 导出；
  `CompiledTaskRuntime` 与自定义运行时均满足该协议。
- `ManagerBasedRlEnv._build_compiled_runtime(compile_cfg, rollout_buffers)` 为受保护子类注入点；
  `cfg.compile.mode == "eager"` 不调用该钩子；`mode == "custom"` 在默认实现上 fail closed。
- `ColocatedOffPolicyRunner` 仅将满足完整 7 成员 `CompiledRolloutEnv` 的环境纳入编译/双流路径，
  声明 `supports_device_graph_capture=True` 的不完整实现 fail closed 报错。
- 任务专属观测/奖励/控制数学留在下游包，UniLab 不引入任何下游任务依赖；多实体 `trace_task_ir`
  自动降低不在本 ADR 范围内。

## Alternatives Considered

- **直接在第一阶段重写 `trace_task_ir()` 支持任意多实体与自定义纯 Torch 项**：改动面大、需设计多实体
  `SimStateRead` 与自定义图追踪策略，且仍无法覆盖自带专用编译管线的下游任务；故拆分为独立后续议题，
  先确立通用的 `CompiledStepRuntime` 边界。
- **在 `CompileCfg` 中加入可序列化 `runtime_builder` dotted-path 字符串**：当前自定义编译运行时与具体
  `ManagerBasedRlEnv` 子类内部状态强相关，受保护方法 `_build_compiled_runtime` 与既有的
  `TorchEnv._step_direct` / `_direct_step_lifecycle` 子类协议一致、侵入最小，且不扩大 Hydra 公开配置面。
- **在 `ColocatedOffPolicyRunner` 中保留 5 属性回退并仅打印警告**：仍会导致下游遗漏 `on_graph_replay`
  时静默丢失 host transitions（如 mjwarp cache 失效标记），违背 fail-closed 原则，故拒绝。

## Evidence In Repo

- `src/unilab/base/contracts/rollout.py`、`src/unilab/base/contracts/__init__.py`
- `src/unilab/compiler/config.py`、`src/unilab/compiler/runtime.py`、`src/unilab/compiler/verifier.py`
- `src/unilab/envs/manager_based_rl_env.py`
- `src/unilab/rl/runtime/offpolicy/colocated_runner.py`
- `tests/base/contracts/test_rollout_contract.py`
- `tests/envs/test_custom_compiled_runtime.py`
- `tests/envs/test_rollout_capture_lifecycle.py`
- `tests/rl/runtime/offpolicy/test_colocated_runner.py`
- `tests/test_library_import_boundary.py`

## Related Documents

- [ADR Index](ADR-0000-index.md)
- [ADR-0012 Sole Tensor Manager And Scoped Backends](ADR-0012-sole-tensor-manager-and-scoped-backends.md)
- [ADR-0017 FlashSAC Learner-Side Custom Actor Contract](ADR-0017-flashsac-learner-side-custom-actor-contract.md)
- Driving issue: https://github.com/Motphys/UniLab/issues/2771
