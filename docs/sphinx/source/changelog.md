---
orphan: true
---

# Changelog / 变更日志

UniLab follows [Semantic Versioning](https://semver.org/). This shared page
records notable PyPI releases and unreleased changes in English and Chinese;
release dates are PyPI upload dates. For the complete commit history, see the
[UniLab repository](https://github.com/unilabsim/UniLab).

UniLab 遵循[语义化版本](https://semver.org/)。本共享页面以中英文记录重要的
PyPI 版本变更与未发布变更；发布日期采用 PyPI 上传日期。完整提交历史请参阅
[UniLab 仓库](https://github.com/unilabsim/UniLab)。

## Unreleased / 未发布

### Added / 新增

- Franka and Wuji share each grasp score with the success metric. A recovered
  simulation failure reports zero terminal success and excludes the restored
  state from episode reductions. Both tasks and CUDA diagnostics use the
  configured MJCF and FEM assets directly.
  Franka 和 Wuji 复用抓取评分计算成功指标。仿真出错并恢复时，终帧成功值记零，
  恢复后的状态不参与回合统计。任务和 CUDA 诊断直接使用配置中的 MJCF 和 FEM 资产。

- The FEM task scenes now follow the existing Franka MJCF interaction pattern. `FrankaGraspCloth` uses `franka_fem.xml`, programmatic `cloth_grid` `DeformableMesh` construction, framepos fingertip sites and the same base YAML on EnJade, Newton, libuipc and Isaac Sim owners. `WujiGraspBall` vendors the MIT Wuji Hand MJCF with a home keyframe and fingertip sensors, mounts it through UniSim's new `root_mode="prismatic"` rail contract, and generates the 158-node/517-tet ball as a `DeformableMesh`.
  FEM 任务场景现在遵循已有的 Franka MJCF 交互模式。`FrankaGraspCloth` 使用
  `franka_fem.xml`、程序化 `cloth_grid` `DeformableMesh`、framepos 指尖 site，
  并在 EnJade、Newton、libuipc 和 Isaac Sim owner 中复用同一 base YAML。
  `WujiGraspBall` 为 MIT Wuji Hand MJCF 添加初始关键帧和指尖传感器，通过 UniSim 新增的
  `root_mode="prismatic"` 滑轨契约挂载，并将 158 节点 / 517 四面体球生成为 `DeformableMesh`。

- Added headless EnJade PPO for G1 walking and Franka cloth grasping with the matching UniSim development build.
  配套使用 UniSim 开发版时，可通过 EnJade 进行 G1 行走和 Franka 抓布的无渲染 PPO 训练。
- Added the `SoftGripperLift` PPO task for tetrahedral FEM meshes on Newton,
  Isaac Sim and libuipc. The released UniSim 2.13.0 package lacks this contract.
  新增基于四面体有限元网格的 `SoftGripperLift` PPO 任务，支持 Newton、Isaac Sim 和
  libuipc。已发布的 UniSim 2.13.0 尚未提供该契约。

### Changed / 变更

- `FrankaGraspCloth` and `WujiGraspBall` now read the cloth and ball through
  the backend-neutral `deformable:<mesh>` and `vertex:<mesh>:<i>` derived named
  sensors served by every coupled UniSim adapter, so the deformable observation
  path no longer depends on EnJade-private sensor kinds. Only the fingertip
  offsets still use EnJade link sensors.
  `FrankaGraspCloth` 和 `WujiGraspBall` 改为通过所有 UniSim 刚柔耦合适配器提供的
  `deformable:<mesh>` / `vertex:<mesh>:<i>` 派生命名传感器读取布料和球，
  软体观测路径不再依赖 EnJade 私有传感器类型；仅指尖偏移仍使用 EnJade 连杆传感器。

- EnJade training now terminates only the affected rows on recoverable simulation
  errors. These rows receive zero reward and report `simulation_error` and
  `failed_frame` in step info. Fatal errors still stop the run.
  EnJade 训练遇到可恢复的仿真错误时，仅终止出错环境并将该步奖励置零。
  步进信息保留错误码和失败帧。不可恢复的错误仍会中断训练。

- PPO can launch one worker per visible CUDA device and bind each worker before
  backend initialization.
  PPO 可为每个可见 CUDA 设备启动一个进程，并在后端初始化前绑定设备。

## 1.8.1 (2026-12-26)

### Added / 新增

- Added the `CompiledStepRuntime` protocol (`unilab.base.contracts.rollout`),
  `CompileCfg.mode="custom"`, and the protected
  `ManagerBasedRlEnv._build_compiled_runtime(compile_cfg, rollout_buffers)` hook
  (along with protected external-capture helpers) so multi-entity and custom
  `ManagerBasedRlEnv` subclasses can supply a task-owned compiled runtime under
  `cfg.compile` without patching `CompiledTaskRuntime` or private attributes
  (ADR-0025). 新增 `CompiledStepRuntime` 协议（`unilab.base.contracts.rollout`）、
  `CompileCfg.mode="custom"` 与受保护钩子
  `ManagerBasedRlEnv._build_compiled_runtime(compile_cfg, rollout_buffers)`
  （及受保护外部图捕获辅助方法），使多实体与自定义 `ManagerBasedRlEnv` 子类可
  通过 `cfg.compile` 注入任务自有编译运行时，无需修改 `CompiledTaskRuntime` 或
  猴子补丁私有属性（ADR-0025）。 ([#2771](https://github.com/Motphys/UniLab/issues/2771))

### Changed / 变更

- Aligned `ColocatedOffPolicyRunner` admission with the full 7-member
  `CompiledRolloutEnv` protocol (removing the partial 5-attribute duck-type
  fallback); environments setting `supports_device_graph_capture=True` without
  implementing `graph_generators` and `on_graph_replay` now fail closed with
  `TypeError` instead of silently skipping RNG generator registration or
  post-replay host-transition replay. 将 `ColocatedOffPolicyRunner` 的环境准入与
  完整的 7 成员 `CompiledRolloutEnv` 协议对齐（移除仅检查 5 个属性的部分鸭子类型
  回退）；声明 `supports_device_graph_capture=True` 但未实现 `graph_generators`
  与 `on_graph_replay` 的环境现会 fail-closed 抛出 `TypeError`，不再静默跳过 RNG
  生成器注册或重放后 host transition 重放。 ([#2771](https://github.com/Motphys/UniLab/issues/2771))

### Fixed / 修复

- Decouple `RolloutTensorBuffers.{terminated, truncated, done}` from
  `ManagerBasedRlEnv.{reset_terminated, reset_time_outs, reset_buf}` (and stop
  rebinding `TerminationManager._*_buf` in `_allocate_rollout_buffers()` /
  `allocate_rollout_buffers()`): autoreset now clears pending-reset flags on
  `env.reset_*` (preserving curriculum semantics on subsequent explicit resets)
  without wiping `rollout_buffers.{terminated, truncated, done}` for custom
  `CompiledStepRuntime` implementations calling `_masked_autoreset_body()`,
  while explicit resets clear both `env.reset_*` and `rollout_buffers` on reset
  rows. 将 `RolloutTensorBuffers.{terminated, truncated, done}` 与
  `ManagerBasedRlEnv.{reset_terminated, reset_time_outs, reset_buf}` 解耦（并不再在
  `_allocate_rollout_buffers()` / `allocate_rollout_buffers()` 中重绑
  `TerminationManager._*_buf`）：autoreset 在清空 `env.reset_*` 待重置标志（保持后续显式
  `reset()` 的课程学习语义）时不再静默清空自定义 `CompiledStepRuntime` 调用
  `_masked_autoreset_body()` 后的 `rollout_buffers.{terminated, truncated, done}`，
  而显式 `reset()` 仍会同步清空对应行的 `env.reset_*` 与 `rollout_buffers`。
  ([#2776](https://github.com/Motphys/UniLab/issues/2776))
- Fix non-`CompiledTaskRuntime` `CompiledRolloutEnv` external graph capture on
  `ManagerBasedRlEnv`: pass `capture_error_mode="thread_local"` to the backend
  scope, bind `_active_graph_capture` so `record_host_transition()` records
  callbacks, and replay them while syncing `step_counter_tensor` in
  `on_graph_replay()`. Add the protected `_step_in_place_graph_capture` opt-in
  for subclasses supplying their own fixed-shape `step_in_place()`. 修复
  `ManagerBasedRlEnv` 非 `CompiledTaskRuntime` 分支的外部图捕获生命周期：向
  backend scope 传入 `capture_error_mode="thread_local"`，绑定
  `_active_graph_capture` 使 `record_host_transition()` 记录回调，并在
  `on_graph_replay()` 中重放这些回调、同步 `step_counter_tensor`；同时新增受保护
  的 `_step_in_place_graph_capture` 子类开关。 ([#2769](https://github.com/Motphys/UniLab/issues/2769))
- Rebind FlashSAC whole-cycle device LR buffers, `RowRenormalizer`,
  `TableLerp` Polyak tables, and `FusedAdamRenormPolyak` fused-step caches
  independently per optimizer after optimizer replacement (pruning stale keys,
  invalidating stale captured graphs, and materializing empty capturable
  optimizer state before capture) instead of raising `KeyError` on
  `id(optimizer)` or executing stale parameter/optimizer kernel tables; skip
  cache refresh during CUDA graph capture. 优化器被替换后按优化器独立重新绑定
  FlashSAC 整周期设备端 LR 缓冲、`RowRenormalizer`、`TableLerp` Polyak 表与
  `FusedAdamRenormPolyak` 融合步缓存（清理过期键、失效旧图并在捕获前物化空优化器
  状态），避免按 `id(optimizer)` 查询抛出 `KeyError` 或错误执行旧优化器/旧参数地址的
  kernel 表；在 CUDA 图捕获期间跳过缓存刷新。 ([#2770](https://github.com/Motphys/UniLab/issues/2770))

## 1.8.0 (2026-12-25)

### Breaking Changes / 破坏性变更

- Removed the six non-priority physics backends (`genesis`, `newton`, `drake`,
  `superdex`, `isaacsim`, `isaacgym`) and legacy `native_h2d` staging from
  UniLab configs, CLI, optional extras, and backend factory; UniLab now focuses
  on `mujoco`, `mjwarp`, `motrix`, and `mtxwarp`. 移除六个非优先物理后端
  （`genesis`、`newton`、`drake`、`superdex`、`isaacsim`、`isaacgym`）及旧版
  `native_h2d` 中转路径；UniLab 聚焦 `mujoco`、`mjwarp`、`motrix` 与
  `mtxwarp`。
- Removed the duplicate `critic.terms.sac_base_lin_vel` observation term from
  `g1_motion_tracking` (`flashsac` and `sac` base configs). Because
  `env.observations` is in the strict Sim2Sim `DENYLIST`, pre-v1.8
  `g1_motion_tracking` checkpoints expect the old critic observation layout and
  require retraining or explicitly restoring `sac_base_lin_vel` in the critic
  config when evaluating legacy checkpoints. 从 `g1_motion_tracking`
  （`flashsac` 与 `sac` 基础配置）中移除了重复的
  `critic.terms.sac_base_lin_vel` 观测项。由于 `env.observations` 属于严格的
  Sim2Sim `DENYLIST`，v1.8 之前的 `g1_motion_tracking` checkpoint 依赖旧的
  critic 观测维度，需重新训练或在评估旧 checkpoint 时显式恢复该 critic 观测项。

### Added / 新增

- Added the multi-backend MDP compiler (`unilab.compiler`) with `TaskIR`,
  automatic symbolic/functional manager tracing, DCE/CSE/scratch-arena passes,
  counter-based GPU PRNG, differential parity and CUDA-graph capture
  verification (`verifier.py`), and four interchangeable backends: Route A
  (`inductor` whole-stage `torch.compile`), Route B1 (`triton` megakernels),
  Route B2 (`warp` megakernels), and Route C (`agent_cuda` NVCC-cached CUDA
  megakernels, default on `g1_motion_tracking/mjwarp` with fail-closed
  fallback). 新增多后端 MDP 编译器（`unilab.compiler`），包含 `TaskIR`、
  Manager 自动符号/函数式追踪、DCE/CSE/静态工作区优化、基于计数器的 GPU PRNG、
  数值差分与 CUDA Graph 捕获验证（`verifier.py`），以及四种可互换编译后端：
  Route A（`inductor` 整阶段 `torch.compile`）、Route B1（`triton` 融合核）、
  Route B2（`warp` 融合核）与 Route C（`agent_cuda` 基于 NVCC 磁盘缓存的 CUDA
  融合核，在 `g1_motion_tracking/mjwarp` 默认启用并在不支持的项上 fail-closed
  回退）。
- Added the `CompiledRolloutEnv` / `RolloutTensorBuffers` contract
  (`unilab.base.contracts.rollout`), the single-process dual-stream
  `ColocatedOffPolicyRunner` capturing actor exploration + environment
  `step_in_place()` + `DirectDeviceReplay` Triton scatter/sample kernels into a
  unified rollout CUDA Graph overlapped with the fused FlashSAC learner graph.
  新增 `CompiledRolloutEnv` / `RolloutTensorBuffers` 契约
  （`unilab.base.contracts.rollout`）与单进程双流 `ColocatedOffPolicyRunner`，
  将 actor 探索、环境 `step_in_place()` 与 `DirectDeviceReplay` Triton
  写入/采样核捕获进统一 rollout CUDA Graph，并与融合后的 FlashSAC learner graph
  重叠执行。

### Changed / 变更

- Pruned retired non-priority backends (`genesis`, `newton`, `drake`,
  `superdex`, `isaacsim`, `isaacgym`) and legacy `native_h2d` staging, focusing
  the runtime on `mujoco`, `mjwarp`, `motrix`, and `mtxwarp`; raised the
  `unisim-core` floor to `~=2.13.0` across both the CUDA and ROCm tracks
  (pinning `unisim-core 2.13.0` in `uv.lock` and `uv.rocm.lock` for
  [unilabsim/unisim#643](https://github.com/unilabsim/unisim/pull/643));
  de-bloated entity/manager hot paths with direct kinematics views, active XML
  sensor pruning, opt-in diagnostics (`enable_diagnostics=false`), and
  device-safe `G1PenaltyCurriculum` (`ResetSelection`). 移除已退役的非优先后端
  （`genesis`、`newton`、`drake`、`superdex`、`isaacsim`、`isaacgym`）与旧版
  `native_h2d` 中转路径，聚焦 `mujoco`、`mjwarp`、`motrix` 与 `mtxwarp`；将
  CUDA 与 ROCm 双轨的 `unisim-core` 依赖下限提升至 `~=2.13.0`（在 `uv.lock`
  与 `uv.rocm.lock` 中锁定 `unisim-core 2.13.0`，对应
  [unilabsim/unisim#643](https://github.com/unilabsim/unisim/pull/643)）；通过
  直读运动学视图、XML 活跃传感器裁剪、默认关闭诊断开销
  （`enable_diagnostics=false`）及设备端 `G1PenaltyCurriculum`
  （`ResetSelection`）精简实体与 Manager 热路径。

## 1.7.3 (2026-12-23)

### Added / 新增

- Added `should_stop` and `start_collector_before_prepare` keyword arguments to
  `DoubleBufferOffPolicyRunner.learn()` for single-learner external stop polling
  after each iteration and overlapping collector environment startup with
  learner compilation; coordination queue publishing now treats learner `BUSY`
  as deadline-free and fails fast when the learner stops or dies, and `dp_sync`
  rejects the new options with `ValueError`
  ([#2764](https://github.com/Motphys/UniLab/issues/2764)). 为
  `DoubleBufferOffPolicyRunner.learn()` 新增 `should_stop` 与
  `start_collector_before_prepare` 关键字参数，支持单 learner 每次迭代后的外部
  停止轮询，以及 collector 环境构建与 learner 编译重叠；协调队列发布在 learner
  `BUSY` 期间不设墙钟超时，并在 learner 停止或退出时快速报错，`dp_sync` 下传入新
  参数会显式抛出 `ValueError`（[#2764](https://github.com/Motphys/UniLab/issues/2764)）。

### Fixed / 修复

- Fixed fixed-shape CUDA reset timing failing masked autoreset when
  `torch.cuda._compile_kernel` fails (for example an older driver rejecting
  PyTorch's NVRTC PTX): the fallback warns once per device and leaves measured
  device timing keys at `0` while reset counters continue to work
  ([#2764](https://github.com/Motphys/UniLab/issues/2764)). 修复固定形状 CUDA
  reset 计时在 `torch.cuda._compile_kernel` 失败时导致 masked autoreset 报错的问题
  （例如老驱动拒绝 PyTorch NVRTC 生成的 PTX）：回退路径每个设备告警一次，被测设备
  计时键保持为 `0`，reset 计数键不受影响
  （[#2764](https://github.com/Motphys/UniLab/issues/2764)）。

## 1.7.2 (2026-12-23)

### Added / 新增

- Added `checkpoint_iterations` and `on_checkpoint` keyword arguments to
  `DoubleBufferOffPolicyRunner.learn()` for extra non-periodic checkpoint saves
  and synchronous post-save callbacks that can request normal early completion
  with summary and final-checkpoint metadata reflecting the actual stop
  iteration; unsupported `dp_sync` runs fail with `ValueError`
  ([#2756](https://github.com/Motphys/UniLab/issues/2756)). 为
  `DoubleBufferOffPolicyRunner.learn()` 新增 `checkpoint_iterations` 与
  `on_checkpoint` 关键字参数，支持非周期额外保存 checkpoint 以及在保存后同步
  调用可请求正常提前停训的回调，summary 与最终 checkpoint 元数据均反映实际停止
  轮次；不支持的 `dp_sync` 场景会显式抛出 `ValueError`
  （[#2756](https://github.com/Motphys/UniLab/issues/2756)）。

### Changed / 变更

- Updated the tested `unisim-core` lock pin to 2.12.1 in both the default and
  ROCm tracks (keeping the `~=2.12.0` compatible-release floor), and aligned
  the `mujoco` and `mjwarp` extras with its MuJoCo 4.2 line: `mujoco~=4.2.0`,
  `mjbatch-uni==0.4.0`, `mujoco-warp~=4.2.0`, and `warp-lang>=1.20`. Because
  `motrixsim-gpu 1.0.0` pins `warp-lang==1.17.0`, `mjwarp` and `mtxwarp` are
  now declared mutually exclusive and must be installed in separate
  environments. 默认与 ROCm 双轨的 `unisim-core` 锁文件测试版本升级至 2.12.1
  （保留 `~=2.12.0` 兼容版本下限），并将 `mujoco` 与 `mjwarp` extras 对齐到其
  MuJoCo 4.2 版本线：`mujoco~=4.2.0`、`mjbatch-uni==0.4.0`、
  `mujoco-warp~=4.2.0` 与 `warp-lang>=1.20`。由于 `motrixsim-gpu 1.0.0` 钉定
  `warp-lang==1.17.0`，`mjwarp` 与 `mtxwarp` 现声明为互斥，需分开环境安装。
- Relicensed UniLab from Apache-2.0 to MITNC-1.0 (MIT + NO CLAUDE; SPDX `LicenseRef-MITNC-1.0`); `LICENSE` names Copyright (c) 2026 UniLab Team, and third-party notices are unchanged (upstream file headers, the new `NOTICE`, and the Apache-2.0 copy in `licenses/Apache-2.0.txt`). UniLab 的许可证由 Apache-2.0 更换为 MITNC-1.0（MIT + NO CLAUDE；SPDX `LicenseRef-MITNC-1.0`）；`LICENSE` 署名 Copyright (c) 2026 UniLab Team，第三方声明保持不变（上游文件头、新增的 `NOTICE` 以及 `licenses/Apache-2.0.txt` 中的 Apache-2.0 副本）。
- Moved the `render` and `optix` extras to `uniraster~=0.3.4`; `uv.lock` moves
  uniraster from 0.3.3 to 0.3.4. 0.3.3 adds native AMD GPU support to `splitspace`
  and reuses its Metal buffers across renders; 0.3.4 makes the `splitspace` CUDA
  rasterizer faster and, in a tile that holds more triangles than its list takes,
  rasterizes all of them, where the versions before it dropped some
  (unilabsim/uniraster `v0.3.3`, `v0.3.4`). 0.3.3 ships the CUDA library of 0.3.2,
  and 0.3.4 differs from 0.3.3 only in that library and the version string. The
  camera image of the Franka pick-cube task does not change: on an RTX 4090, the
  1024 environments of the privileged critic owner at 64x64, rendered by 0.3.4 at
  the poses of a run in training, are bit for bit the frames of 0.3.3, RGB and
  depth alike, and one tight-loop measurement of that render took 1.93 ms under
  0.3.3 and 1.82 ms under 0.3.4. The `optix` backend was not run again. `render`
  和 `optix` extra 升级到 `uniraster~=0.3.4`，`uv.lock` 把 uniraster 从 0.3.3 移到
  0.3.4。0.3.3 为 `splitspace` 增加原生 AMD GPU 支持，并在多次渲染间复用其 Metal
  缓冲区；0.3.4 加快了 `splitspace` 的 CUDA 光栅化器，并且在某个 tile 内的三角形数
  超过其列表容量时把它们全部光栅化，此前的版本会丢掉一部分（unilabsim/uniraster
  `v0.3.3`、`v0.3.4`）。0.3.3 沿用 0.3.2 的 CUDA 库，0.3.4 与 0.3.3 的差别只在
  这个库和版本号。Franka 取方块任务的相机图像不变：在 RTX 4090 上，0.3.4 在训练中
  一次 run 的位姿下渲染的特权 critic owner 的 1024 个 env 的 64x64 图像，与 0.3.3
  的帧逐位相同，RGB 和深度都一样；该渲染的一次紧循环测量在 0.3.3 下为 1.93 ms，
  在 0.3.4 下为 1.82 ms。`optix` 后端没有重新运行。
- Raised the `unisim-core` floor to `~=2.12.0` across the base dependency and
  the engine extras (CUDA and ROCm tracks), unlocking the public tactile-sensor
  contract (`unisim.perception.tactile`, ordered body-pair contact batches on
  MuJoCo/Motrix/MJWarp) for downstream tactile plugins such as `unitac`; the
  compatible-release pins on `uniray` and `uniraster` accept their floor-relaxed
  patch releases. 将 `unisim-core` 依赖下限提升至 `~=2.12.0`（基础依赖与引擎
  extras 同步，CUDA 与 ROCm 双轨一致），解锁公开触觉传感器契约
  （`unisim.perception.tactile`、MuJoCo/Motrix/MJWarp 的有序 body-pair 接触
  批量）以供 `unitac` 等下游触觉插件使用；`uniray` 与 `uniraster` 的兼容版本
  约束可接受其放低下限后的补丁版本。
- Expose per-site tactile `model_types` in `TactileSensorCfg`, forward it to
  UniTac providers, and update the Sharpa TacMap examples and integration tests
  to use the `sharpa-tacmap` provider name and current `unitac.sharpa_tacmap`
  module path.
- 在 `TactileSensorCfg` 中公开每个 site 的触觉 `model_types` 并传递给 UniTac
  provider；同时将 Sharpa TacMap 示例和集成测试更新为 `sharpa-tacmap` provider
  名称及当前的 `unitac.sharpa_tacmap` 模块路径。

### Fixed / 修复

- Allow repeated per-site tactile `model_types` values, such as multiple `W01`
  sensors, while retaining duplicate-name validation for sites and other named
  fields.
- 允许每个 site 的触觉 `model_types` 使用重复值（例如多个 `W01` 传感器），同时继续
  对 site 和其他命名字段执行重复名称校验。
- Accepted Torch tensors as well as NumPy arrays in the public mocap pose-write
  contract, allowing device-resident poses to reach the packed reset composer
  without a host round trip. NumPy behavior is unchanged.
- 公共 mocap 位姿写入接口同时接受 Torch 张量和 NumPy 数组，使设备端位姿无需
  经过主机往返即可进入 packed reset composer；NumPy 行为保持不变。
- Fixed source-distribution installation failing under uv 0.14 with
  `build-system.requires` capping `uv_build<0.13`: dropping the upper bound
  (`uv_build>=0.12.1`) lets the running uv provide its build backend without a
  package index, fixing the release workflow's `--no-index --no-cache` check.
  The `v1.7.1` tag failed this check before publishing to PyPI and is
  superseded by `1.7.2`.
- 修复源码分发包在 uv 0.14 下安装失败的问题：`build-system.requires` 原先将
  `uv_build` 上限钉在 `<0.13`，现去掉上限改为 `uv_build>=0.12.1`，使当前运行的
  uv 无需访问包索引即可提供构建后端，修复发布工作流的 `--no-index --no-cache`
  安装检查。`v1.7.1` tag 在发布到 PyPI 前未通过该检查，由 `1.7.2` 取代。

### Added / 新增

- Added an opt-in protected subclass protocol on `TorchEnv`
  (`_direct_step_lifecycle: bool = False` and `_step_direct(actions)`) so
  direct `TorchEnv` implementations owning an end-to-end CUDA graph step can
  bypass `_step()`'s per-step `PhaseTimer`, `done.any()`/`nonzero()`, and
  `poll_finite_validation()` synchronization while leaving the default
  `step()` path unchanged
  ([#2755](https://github.com/Motphys/UniLab/pull/2755)).
- 为 `TorchEnv` 新增默认关闭的受保护子类协议钩子（`_direct_step_lifecycle: bool = False`
  与 `_step_direct(actions)`），使自行捕获整步 CUDA graph 的直接 `TorchEnv`
  子类可跳过 `_step()` 的逐帧 `PhaseTimer`、`done.any()`/`nonzero()` 及
  `poll_finite_validation()` 同步，同时保持默认 `step()` 路径零变化
  ([#2755](https://github.com/Motphys/UniLab/pull/2755))。
- The ROCm profile declares the `render` extra (`uniraster~=0.3.4`, the same
  compatible release as the default profile), and `uv.rocm.lock` locks it against
  the ROCm torch build. uniraster 0.3.3 and later render through HIP on a ROCm
  PyTorch build; since its wheel carries no compiled HIP binary, the first camera
  image compiles the kernels with the host's `hipcc` (on `PATH` or under
  `ROCM_PATH/bin`), so a ROCm toolkit has to be installed beside the PyTorch
  wheels. On ROCm, `mdp.CameraImage` pairs with the `mujoco` host bridge, because
  `mjwarp` is CUDA-only. The HIP path was not run on AMD hardware for this change.
  ROCm 配置档声明 `render` extra（`uniraster~=0.3.4`，与默认配置档是同一兼容版本范围），
  `uv.rocm.lock` 把它锁定在 ROCm 的 torch 构建上。uniraster 0.3.3 及之后在 ROCm PyTorch
  构建上通过 HIP 渲染；它的 wheel 不带预编译的 HIP 二进制，第一张相机图像会用主机上的
  `hipcc`（在 `PATH` 上或 `ROCM_PATH/bin` 下）编译内核，因此要在 PyTorch wheel 之外另装
  ROCm 工具链。ROCm 上 `mdp.CameraImage` 与 `mujoco` host bridge 搭配，因为 `mjwarp`
  仅支持 CUDA。本次变更没有在 AMD 硬件上运行 HIP 路径。
- Added opt-in, low-overhead live Viser visualization during training via
  `--live-render-mode viser` (or `training.live_render_mode=viser` with
  `viser.fps`, `viser.max_envs`, `viser.port`, `viser.host`, and
  `viser.display_mode`) across `ppo`, `appo`, `sac`, and `flashsac`.
  `unilab.visualization.live_viser.LiveViserViewer` skips all state snapshots
  and forwarding when zero browser clients are connected or rendering is
  paused in the UI, throttles updates by wall-clock FPS, slices only visible
  environments, and executes `mj_kinematics` and Viser updates on a non-blocking
  single-slot background thread with drop-frame backpressure
  ([#2749](https://github.com/Motphys/UniLab/issues/2749)).
- 新增训练期低开销实时 Viser 可视化支持：在 `ppo`、`appo`、`sac` 与
  `flashsac` 训练中可通过 `--live-render-mode viser`（或
  `training.live_render_mode=viser` 配合 `viser.fps`、`viser.max_envs`、
  `viser.port`、`viser.host`、`viser.display_mode`）边训练边在浏览器中观看。
  `unilab.visualization.live_viser.LiveViserViewer` 在无浏览器连接或 UI 暂停渲染
  时直接零开销跳过，按墙钟帧率限频、仅切片可视环境，并将 `mj_kinematics` 与
  Viser 场景更新放到单槽异步后台线程（忙时自动丢帧），避免阻塞训练循环
  ([#2749](https://github.com/Motphys/UniLab/issues/2749))。
- Added explicit off-center pinhole intrinsics `fx`, `fy`, `cx`, and `cy` to
  `RayCameraPatternCfg`. The existing `fovy` pattern is unchanged; specifying
  both parameterizations or only part of the intrinsics fails closed
  ([#2743](https://github.com/Motphys/UniLab/issues/2743)).
- 为 `RayCameraPatternCfg` 新增显式离轴针孔内参 `fx`、`fy`、`cx` 和 `cy`。
  原有 `fovy` 模式保持不变；同时指定两种参数化或仅指定部分内参时 fail closed
  （[#2743](https://github.com/Motphys/UniLab/issues/2743)）。

## 1.7.0 (2026-12-16)

### Added / 新增

- Added the Manager observation term `TactileScan` and `TactileSensorCfg` for
  UniTac providers. The term binds declared sites and authored body-pair
  contacts through the existing scene read plan, shares one sensor runtime
  across observation groups and exposes selected output fields with their
  declared tensor shapes. Added scene-pose reads for collision-based tactile
  observations; RayScan uses the full-scene pose aggregation path.
- Bind tactile collision scenes after backend materialization and startup
  events. Add opt-in reset-boundary geometry synchronization; preserve Sharpa
  history during in-place updates and fail closed on partial HydroShear rebuilds.
- 新增 Manager 观测项 `TactileScan` 与 `TactileSensorCfg`，用于接入 UniTac
  provider。该观测项通过现有场景读取计划绑定声明的 site 和已配置 body-pair
  接触传感器，在多个观测组间共享同一传感器运行时，并按声明张量形状发布所选输出字段。
  RayScan 采用全场景位姿聚合，碰撞式触觉观测通过场景位姿读取器读取。
- 触觉碰撞场景在后端物化和 startup events 后绑定。新增可选的 reset 边界几何同步；
  Sharpa 原位同步时保留历史，HydroShear 部分 reset 需要重建时明确报错。

- Added the Manager-Based camera image observation `mdp.CameraImage`. It
  renders one fixed camera for every environment through the UniSim
  batch camera-render contract and publishes a flattened
  `(num_envs, height * width * channels)` image with RGB in `[0, 1]` and an
  optional z-depth channel. `renderer` selects the UniSim batch renderer
  (`uniraster` by default; the CPU reference renderer `fake` for tests), and a
  backend without the render projection, an unknown camera or a missing
  renderer package fails closed. Envs publish the channel-first image layouts
  through `obs_image_spec` (`unilab.base.contracts.ImageTermLayout`,
  `image_from_flat`), and `unilab.rl.RslRlVecEnvAdapter` feeds each image term
  to `rsl_rl.models.CNNModel` as a `(batch, channels, height, width)` entry
  named `<entry>/<term>` while `MLPModel` policies keep the flattened pixels
  ([#2727](https://github.com/Motphys/UniLab/issues/2727),
  [unilabsim/unisim#614](https://github.com/unilabsim/unisim/issues/614)).
- 新增 Manager-Based 相机图像观测 `mdp.CameraImage`。它通过 UniSim 批量相机
  渲染契约为每个环境渲染一个固定相机，并发布展平的
  `(num_envs, height * width * channels)` 图像：RGB 取值 `[0, 1]`，可选附加
  z 深度通道。`renderer` 选择 UniSim 批量渲染器（默认 `uniraster`；测试可
  使用 CPU 参考渲染器 `fake`）；后端缺少渲染投影、相机名不存在或渲染器包
  未安装时 fail closed。env 通过 `obs_image_spec` 发布 channel-first 的图像
  布局（`unilab.base.contracts.ImageTermLayout`、`image_from_flat`）；
  `unilab.rl.RslRlVecEnvAdapter` 把每个图像 term 以
  `(batch, channels, height, width)` 条目 `<entry>/<term>` 提供给
  `rsl_rl.models.CNNModel`，`MLPModel` 策略仍读取展平后的像素
  （[#2727](https://github.com/Motphys/UniLab/issues/2727)、
  [unilabsim/unisim#614](https://github.com/unilabsim/unisim/issues/614)）。
- Added the Franka pick-cube owners for the PPO entry point, a port of MuJoCo
  Playground's `PandaPickCubeCartesian` on `mjwarp`: in `franka_pick_cube_state`
  the policy reads the joint state and the value function the box state as
  well, `franka_pick_cube_vision` reads one 64x64 RGB frame of the `front`
  camera and nothing else, and
  `franka_pick_cube_vision_privileged_critic` keeps the pixels-only policy
  with a value function over privileged state. The vision policy and value
  functions use the upstream network through
  `unilab.tasks.manipulation.franka.pixel_models.PixelModel`: two
  convolution blocks (16 filters at 5x5, then 32 at 3x3; stride 2, SAME
  padding, ELU, a 2x2 max pool) and a 128x128x128 swish MLP. The three owners
  train `algo.max_iterations: 147` by default, 1,505,280 env steps (1.5M);
  upstream's budget of 10M env steps is
  `training.stop_on_success=null algo.max_iterations=977`
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 新增 PPO 入口的 Franka 抓取方块 owner，即 MuJoCo Playground
  `PandaPickCubeCartesian` 在 `mjwarp` 上的移植：`franka_pick_cube_state`
  的策略读取关节状态，价值函数另读方块状态；`franka_pick_cube_vision` 只读取
  `front` 相机的一帧 64x64 RGB 图像；`franka_pick_cube_vision_privileged_critic`
  保留纯像素策略，并让价值函数读取特权状态。视觉策略与价值函数通过
  `unilab.tasks.manipulation.franka.pixel_models.PixelModel` 使用上游网络：
  两个卷积块（先 16 个 5x5 卷积核，再 32 个 3x3 卷积核；stride 2、SAME
  padding、ELU、2x2 max pool）和一个 128x128x128 的 swish MLP。三个 owner 默认训练
  `algo.max_iterations: 147`，即 1,505,280 env steps（1.5M）；上游的 10M env steps 预算对应
  `training.stop_on_success=null algo.max_iterations=977`
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Added the completed-episode report of a PPO playback. The playback session
  accumulates the per-term episode counts and the episode metrics that a
  Manager-Based env publishes, and counts one episode per environment that
  reset, so an episode ended by two terms counts once; `train` and `eval`
  print the report after a recorded playback and store it beside the
  checkpoint as `play_episode_report.json`. `eval --render-mode none` records
  no video and opens no viewer (a pixel policy keeps rendering its camera
  observations): it rolls the policy out with deterministic actions over
  `training.play_env_num` environments for `training.play_steps` steps. The
  Franka owners report the success rate of floor-start and of bootstrapped
  episodes this way ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 新增 PPO playback 的完结回合报告。playback session 累积 Manager-Based env
  发布的各 termination term 回合计数与回合指标，并按复位的环境计数，同一回合被
  两个 term 结束时只计一次；`train` 和 `eval` 在录制 playback 之后打印该报告，
  并在 checkpoint 旁保存为 `play_episode_report.json`。`eval --render-mode none`
  不录制视频、不打开查看器（像素策略仍渲染其相机观测）即可评估：它以确定性
  动作让策略在 `training.play_env_num` 个环境上运行 `training.play_steps` 步。
  Franka owner 以此报告 floor-start 回合与 bootstrapped 回合的成功率
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Added a render-only visual twin for the `franka_pick_cube_vision` `mjwarp`
  owner. The camera image and the offline video render decimated copies of the
  Panda visual meshes (`scene_pick_cube_visual.xml`, about 20k triangles per arm
  instead of 135k) through `env.scene.visual_model_file`; physics keeps stepping
  `scene.model_file` with the original collision meshes.
  `scripts/tools/franka_visual_twin.py` regenerates the twin from the scene and
  the robot file, and `--decimate` the meshes from the hub copies after the
  plan `decimation_plan.json`, which records the triangle count, bounding box
  and SHA256 of every mesh; `--check` compares the files on disk with that
  list and needs no decimator
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 新增 `franka_pick_cube_vision` 的 `mjwarp` owner 的仅渲染视觉孪生场景。
  相机图像与离线视频通过 `env.scene.visual_model_file` 渲染 Panda 视觉网格的
  精简副本（`scene_pick_cube_visual.xml`，每条机械臂约 2 万个三角形，原为
  13.5 万个）；物理仍步进 `scene.model_file`，碰撞网格保持原样。
  `scripts/tools/franka_visual_twin.py` 从场景文件与机器人文件重新生成该
  孪生场景；`--decimate` 按计划文件 `decimation_plan.json` 从 hub 上的原始
  网格重新生成精简网格，该文件记录每个网格的三角形数、包围盒与 SHA256；
  `--check` 把磁盘上的文件与该清单比对，不需要 decimator
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Added `tip_action_limit` to the Franka pick-cube action term
  (`CartesianIncrementActionCfg`). When it is a number, the two tip actions
  are clamped to the range from minus the limit to plus the limit before
  `action_scale` is applied; the gripper action is not clamped. `None`, the
  default, keeps the actions unbounded, so no owner changes. The key is not in
  the owner YAML and takes Hydra's append form,
  `+env.actions.arm.tip_action_limit=1.0`. `1.0` is the range of upstream's
  tanh-normal policy, but a clamp on this owner's Gaussian is not that
  distribution: with it, two of three seeds reach at least 99.66 % floor-start
  success at the final checkpoint and the third does not learn
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 新增 Franka 抓取方块动作 term（`CartesianIncrementActionCfg`）的
  `tip_action_limit`。它为数时，两个手部动作在应用 `action_scale` 之前被限制在
  负该值到正该值的范围内；夹爪动作不受限制。默认值 `None` 保持动作无界，因此
  owner 不变。owner YAML 中没有这个键，因此使用 Hydra 的追加形式
  `+env.actions.arm.tip_action_limit=1.0`。`1.0` 是上游 tanh-normal 策略的范围，
  但加在本 owner 高斯分布上的限制不是那种分布：使用它时三个 seed 中有两个在最终
  checkpoint 上达到至少 99.66 % 的地面起点成功率，第三个没有学会
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Added the `optix` extra for the OptiX backend of `mdp.CameraImage`.
  `uv sync --extra optix` installs `uniraster[optix]~=0.3.2` for Linux on
  Python 3.12 or newer; `uv.lock` pins `warp-optix` 0.4.0 and `pyoptix`
  9.1.5, and the ROCm profile does not declare the extra.
  `renderer_options: {backend: optix}` on the camera term selects that
  backend, where uniraster defaults to its `splitspace` CUDA rasterizer. The
  backend is built against OptiX 9.1 and needs an NVIDIA R590 driver or later.
  No owner changes: `env.observations` belongs to the sim2sim contract, so the
  switch takes Hydra's append form,
  `+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}`,
  and a run trained with it plays with the same override. On uniraster 0.3.1,
  whose image 0.3.2 keeps except for repaired edge pixels, the two backends
  render nearly the same image: of seventeen Franka pick-cube runs that reached
  99 % on their own backend, the largest loss on the other backend's image is
  0.50 points. There `optix` renders 1024 64x64 images in
  0.45 ms against 1.8 ms in a tight loop; the task page has the comparison.
- 新增 `optix` extra，用于 `mdp.CameraImage` 的 OptiX 后端。`uv sync --extra optix`
  在 Linux、Python 3.12 及以上安装 `uniraster[optix]~=0.3.2`；`uv.lock` 钉定
  `warp-optix` 0.4.0 与 `pyoptix` 9.1.5，ROCm profile 不声明该 extra。在相机 term 上
  设置 `renderer_options: {backend: optix}` 即选择该后端，uniraster 的默认值是其
  `splitspace` CUDA 光栅化器。该后端基于 OptiX 9.1 构建，需要 NVIDIA R590 及以上的
  驱动。owner 不变：`env.observations` 属于 sim2sim 契约，因此切换使用 Hydra 的追加
  形式 `+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}`，
  这样训练的 run 回放时带同一条 override。在 uniraster 0.3.1 下两个后端渲染的图像
  几乎相同（0.3.2 的图像除修复的边缘像素外与 0.3.1 相同）：Franka 取方块任务上在
  自己的后端上达到 99 % 的十七次训练，换到另一个后端的图像最多损失 0.50 个百分点。
  紧循环里 `optix` 渲染 1024 张 64x64 图像用时
  0.45 ms，`splitspace` 为 1.8 ms；对比见任务页。

### Removed / 移除

- Raised the minimum supported Python version from 3.10 to 3.11
  (`requires-python = ">=3.11,<3.14"`, Motphys/UniLab#2722). Python 3.10
  reached end of life in October 2026; the 3.10 classifier, the
  `onnxruntime<1.20` fallback and 3.11 dependency markers on the MuJoCo 4.1
  extras are removed, and Ruff/mypy/pyright target Python 3.11 in both the
  default and ROCm profiles.
- 最低支持的 Python 版本从 3.10 提升至 3.11（`requires-python = ">=3.11,<3.14"`，
  Motphys/UniLab#2722）。Python 3.10 已于 2026 年 10 月停止维护；移除了 3.10
  classifier、`onnxruntime<1.20` 回退分支以及 MuJoCo 4.1 extras 上的 3.11 依赖
  marker，默认与 ROCm 配置中的 Ruff/mypy/pyright 均切换至 Python 3.11 目标。
- Removed the entity-level `Entity.body_tensor_view` and
  `Entity.sensor_tensor_views`. They duplicated the scene read plan's methods of
  the same name and had no caller inside UniLab; Manager terms read body state
  and named sensors through `scene.read_plan.body_tensor_view` and
  `scene.read_plan.sensor_tensor_views`, which are unchanged.
  `Entity.joint_tensor_view` is unchanged. Also removed the unused
  `unilab.training.setup_logger` re-export and the unused
  `unilab.training.tensor_runtime.resolve_inference_slot_capacity` /
  `resolve_collector_metrics_interval`; `training.inference_slot_capacity` and
  `training.collector_metrics_interval` are still resolved by
  `resolve_runtime_settings`
  ([#2710](https://github.com/unilabsim/UniLab/issues/2710)).
- 移除 Entity 级的 `Entity.body_tensor_view` 与 `Entity.sensor_tensor_views`。
  它们与 scene read plan 上的同名方法重复，UniLab 内没有调用方；Manager term
  通过 `scene.read_plan.body_tensor_view` 和
  `scene.read_plan.sensor_tensor_views` 读取 body 状态与命名传感器，这两个方法
  不变。`Entity.joint_tensor_view` 不变。同时移除无人使用的
  `unilab.training.setup_logger` 再导出，以及无人使用的
  `unilab.training.tensor_runtime.resolve_inference_slot_capacity` /
  `resolve_collector_metrics_interval`；`training.inference_slot_capacity` 与
  `training.collector_metrics_interval` 仍由 `resolve_runtime_settings` 解析
  （[#2710](https://github.com/unilabsim/UniLab/issues/2710)）。
- Removed the module `unilab.structured_configs` with `BaseConfig`, `SACConfig`,
  `FlashSACConfig`, `APPOConfig`, `PPOConfig` and their nested dataclasses. No
  runtime path read it; the owner YAML under `src/unilab/conf/<algo>/config.yaml`
  remains the only source of algorithm defaults, and code that fed these
  dataclasses to a runner can take the same mapping from the composed config with
  `unilab.training.run.algo_config_dict`. Also removed
  `unilab.tasks.migration_matrix`, the audit boundary of the finished #1042 task
  migration (`TaskMigrationRecord`, `MigrationStatus`, `MigrationTarget`,
  `migration_record`, `migration_records`); `PRODUCTION_TASK_NAMES` moved to
  `unilab.tasks`
  ([#2712](https://github.com/unilabsim/UniLab/issues/2712)).
- 移除模块 `unilab.structured_configs`，包括 `BaseConfig`、`SACConfig`、
  `FlashSACConfig`、`APPOConfig`、`PPOConfig` 及其嵌套 dataclass。没有任何运行时路径
  读取它；`src/unilab/conf/<algo>/config.yaml` 下的 owner YAML 仍是算法默认值的唯一来源，
  原先把这些 dataclass 交给 runner 的代码可以用 `unilab.training.run.algo_config_dict`
  从组合后的 config 取得同样的映射。同时移除 `unilab.tasks.migration_matrix`，即已结束的
  #1042 任务迁移的审计边界（`TaskMigrationRecord`、`MigrationStatus`、
  `MigrationTarget`、`migration_record`、`migration_records`）；`PRODUCTION_TASK_NAMES`
  迁到 `unilab.tasks`（[#2712](https://github.com/unilabsim/UniLab/issues/2712)）。

### Fixed / 修复

- Fixed the README quick-start backend workflow: the `mjwarp` extra now pins
  `mujoco~=4.1.0` so switching from `newton` (MuJoCo 3.11) no longer crashes
  `mujoco-warp 4.1` on missing enums or corrupts `mujoco._specs`; off-policy
  multi-GPU launches reject more `CUDA_VISIBLE_DEVICES` entries than visible
  GPUs with a clear error; and the Motrix, Newton, and Genesis `eval` examples
  document or avoid headless rendering pitfalls
  ([#2739](https://github.com/Motphys/UniLab/pull/2739),
  [unilabsim/unisim#635](https://github.com/unilabsim/unisim/issues/635)).
- 修复 README 快速开始的后端工作流：`mjwarp` extra 现在固定
  `mujoco~=4.1.0`，从 `newton`（MuJoCo 3.11）切换后不再因枚举缺失崩溃或损坏
  `mujoco._specs`；off-policy 多卡启动在 `CUDA_VISIBLE_DEVICES` 条目数超过可见
  GPU 数时直接给出清晰报错；Motrix、Newton 和 Genesis 的 `eval` 示例也修正或
  说明了无头渲染下的注意事项
  （[#2739](https://github.com/Motphys/UniLab/pull/2739)）。

- Fixed `Entity.bind_geom_friction_write()` warning on read-only NumPy geom IDs
  ([#2565](https://github.com/Motphys/UniLab/issues/2565)).
- 修复 `Entity.bind_geom_friction_write()` 接收只读 NumPy 几何体索引时的警告
  （[#2565](https://github.com/Motphys/UniLab/issues/2565)）。

- PPO training no longer crashes in `env.close()` with "Inplace update to
  inference tensor outside InferenceMode is not allowed". The deferred command
  reset-metric accumulators were first allocated inside rsl_rl's
  `torch.inference_mode()` rollout and were therefore inference tensors, which
  the host cannot zero when it drains them at close. They are now allocated as
  regular tensors, so a finished run exits with code 0
  ([#2700](https://github.com/Motphys/UniLab/issues/2700),
  [#2723](https://github.com/Motphys/UniLab/issues/2723)).
- PPO 训练不再在 `env.close()` 处以 "Inplace update to inference tensor outside
  InferenceMode is not allowed" 崩溃。延迟发布的 command reset 指标累加器此前首次
  分配发生在 rsl_rl 的 `torch.inference_mode()` rollout 内，因此是 inference
  tensor，host 在 close 时对其清零会失败。现在分配为普通 tensor，训练结束后以
  退出码 0 正常结束
  （[#2700](https://github.com/Motphys/UniLab/issues/2700)、
  [#2723](https://github.com/Motphys/UniLab/issues/2723)）。
### Changed / 变更

- Moved the `render` extra to `uniraster~=0.3.2`. Its `splitspace` rasterizer
  ("CUDA v4") renders 1024 64x64 images of the Franka pick-cube scene in 1.8 ms
  against 7.2 ms in a tight loop on an RTX 6000D (1.9 ms against 7.2 ms on an
  RTX 4090), holds 2.4 GB instead of 6.3 GB at 256x256, and brings the
  collection of one training iteration of the Franka pick-cube privileged
  critic from 169 ms to 187 ms down to 136 ms to 142 ms on the RTX 4090
  (measured on 0.3.1, which 0.3.2 matches in render time). The
  camera image changes: 0.3.1 aligns the `splitspace` shading with the OptiX
  backend, which makes the image darker, and the ten Franka pick-cube
  checkpoints trained on 0.3.0 lose success on it (pixels-only 55.16 % to
  91.78 % floor-start success, from 97.41 % to 99.99 %; privileged critic
  7.58 % to 98.39 %, from 100 %). The configuration is the same, so the sim2sim
  contract does not see the difference: evaluate a vision checkpoint trained
  before this change before relying on it, or train it again. 0.3.2 keeps that
  image except for the single pixels of a dynamic mesh where 0.3.1 showed its
  far side or the background behind it (unilabsim/uniraster#13): about 70 of
  the 4.2 million pixels of one Franka pick-cube render change, with a fixed
  and with a mounted camera alike, and the real-renderer test judges its sphere
  by the centre pixel again. The Linux x86-64 wheel of 0.3.1 and later needs
  glibc 2.24 or later instead of 2.17.
- `render` extra 升级到 `uniraster~=0.3.2`。其 `splitspace` 光栅化器（"CUDA v4"）在
  紧循环里渲染 1024 张 64x64 的 Franka 取方块图像：RTX 6000D 上 1.8 ms，此前为
  7.2 ms（RTX 4090 上 1.9 ms 对 7.2 ms）；256x256 下占用 2.4 GB，此前为 6.3 GB；
  RTX 4090 上 Franka 取方块特权 critic 每次迭代的采样从 169 ms 到 187 ms 降到
  136 ms 到 142 ms（在 0.3.1 上测得，0.3.2 的渲染时间与之相同）。相机图像变了：
  0.3.1 把 `splitspace` 的着色对齐到 OptiX 后端，图像因此变暗，用 0.3.0 训练的
  十个 Franka 取方块 checkpoint 在新图像上丢失成功率（纯像素 55.16 % 到
  91.78 %，此前 97.41 % 到 99.99 %；特权 critic 7.58 % 到 98.39 %，此前 100 %）。
  配置没有变，所以 sim2sim 契约看不到这一差别：本次变更之前训练的视觉 checkpoint
  要先重新评估再依赖它，或者重新训练。0.3.1 曾在动态网格上留下个别像素，显示其
  背面或背后的背景（unilabsim/uniraster#13）；0.3.2 修复了它，其余图像不变：Franka
  取方块场景的一次渲染中，420 万个像素里约 70 个改变，固定相机和挂载相机都一样，
  真实渲染测试重新用中心像素判断球体。0.3.1 及之后的 Linux x86-64 wheel 需要
  glibc 2.24 及以上，此前为 2.17。
- The offline recording and the viewer of the Franka pick-cube tasks render a
  showcase scene after the look of the Isaac Lab lift task: a floor grid, an
  amber outline of every pick bay, a stand under the `front` camera, a riser
  with spare blocks, and a key light with shadows and a fill light. The
  decoration is a visual-only body in geom group 1 outside the view of the
  `front` camera, so the policy image does not change: on an RTX 4090 the
  difference between the images uniraster renders before and after lies within
  its own run-to-run jitter, and one batch render of 1024 rows takes 3.67 ms
  either way. The owners pin `training.render_spacing` to the 2 m tile of the
  decoration and set the recording camera to a front-right view from above
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- Franka pick-cube 任务的离线录制与查看器渲染带展示装饰的第三视角，参照 Isaac Lab lift
  任务的外观：地面网格线、每条抓取通道的琥珀色标线、`front` 相机下的支架、放有备用方块的
  低台，以及带阴影的主光和补光。装饰是 geom group 1 中位于 `front` 相机视野之外的纯视觉
  body，因此 policy 图像不变：在 RTX 4090 上，uniraster 渲染的改动前后图像的差异处于它自身
  连渲两次的抖动之内，1024 行的一批渲染前后都是 3.67 ms。各 owner 把
  `training.render_spacing` 固定为装饰的 2 m 瓦片，并把录制相机设为右前方俯视
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Added `training.stop_on_success` to the PPO entry point: a run ends when the
  deterministic policy passes a task's success metric on a probe. From
  `warmup_iterations` on, every `interval` iterations, the policy rolls out on
  the training environments for a `steps`-step screen; a screen below
  `threshold` but at least `confirm_rate` goes on to `confirm_steps`, the
  horizon of the evaluation, so late successes count. A success rate of
  `threshold` over the rows an optional `cohort_metric` does not leave out
  saves `model_<iteration>.pt` and completes the run with
  `completion_reason: success_criterion_met`. `algo.max_iterations` stays the
  cap, `null` keeps the step budget, and the rule needs one process.
  `MetricsManager.step_values` exposes the per-environment value of one metric
  for the probe. The `franka_pick_cube_vision` owner stops at a floor-start
  success rate of 99 %: on an RTX 4090 four of five seeds met the criterion in
  54 s to 85 s instead of about 618 s for the 10M budget, and the fifth
  reached the default budget of 1.5M env steps without passing. Its vision
  encoder skips the empty padding of its first max-pool and applies ELU in
  place, which takes an iteration from 0.77 s to 0.71 s with an unchanged
  forward ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- `franka_pick_cube_vision_privileged_critic` now renders the visual twin of the
  pixels-only owner instead of the Menagerie meshes, which make an iteration
  about three times slower, and trains on four epochs per batch instead of
  eight. With the stop rule it reaches the success criterion in 20 s to 44 s on
  an RTX 4090 (eight runs, median 32 s), against the roughly seven minutes that
  MuJoCo Playground's vision notebook reports for its training
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- `mdp.CameraImage` renders only the rows that a reset selects when
  `reset_render_max_envs` is set. The selected-row autoreset reads the camera
  term once more at the reset boundary of almost every control step, and that
  read rendered the whole batch again. On the Franka pick-cube vision task a
  control step of the training loop takes 20.4 ms instead of 26.2 ms with the
  pixels-only critic and 19.6 ms instead of 23.4 ms with the privileged one
  (same seed, renderer on and off). A larger reset, a full reset and a
  `ResetSelection` still render every row, and the reset-boundary image equals
  a full render bit for bit. A value of `num_envs` or more is cut to
  `num_envs - 1`, so the 128 of the Franka vision owners also serves a
  playback of 16 envs ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 为 PPO 入口新增 `training.stop_on_success`：确定性策略在探测中通过任务的成功指标时，
  训练结束。从 `warmup_iterations` 起，每隔 `interval` 次迭代，策略在训练 env 上做一次
  `steps` 步的初筛；低于 `threshold` 但不低于 `confirm_rate` 的初筛继续到 `confirm_steps`
  （评估的步数），此时较晚成功的回合也计入。在可选的 `cohort_metric` 未排除的行上成功率达到
  `threshold` 时，保存 `model_<iteration>.pt`，并以 `completion_reason: success_criterion_met`
  结束训练。`algo.max_iterations` 仍是上限，`null` 保持步数预算，该规则只支持单进程。
  `MetricsManager.step_values` 为探测提供单个指标的逐 env 数值。
  `franka_pick_cube_vision` owner 在地面起点成功率达到 99 % 时停止：在 RTX 4090 上，
  五个 seed 中有四个在 54 s 到 85 s 达标，而 10M 预算约需 618 s；第五个跑完 1.5M
  env steps 的默认预算仍未达标。其视觉编码器不再补第一个 max-pool 的空 padding，
  并原地应用 ELU，一次迭代从 0.77 s 降到 0.71 s，前向不变
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- `franka_pick_cube_vision_privileged_critic` 现在与纯像素 owner 一样渲染视觉孪生，而不是
  使一次迭代慢约三倍的 Menagerie 网格，并且每批数据训练 4 个 epoch 而不是 8 个。配合停止
  规则，它在 RTX 4090 上用 20 s 到 44 s 到达成功标准（八次训练，中位数 32 s）；
  MuJoCo Playground 的视觉 notebook 报告其训练约需七分钟
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- `mdp.CameraImage` 在设置 `reset_render_max_envs` 时只渲染重置选中的行。选定行自动重置
  几乎在每个控制步都会在重置边界再读取一次相机 term，而这次读取此前会把整个批次再渲染
  一遍。在 Franka 抓取方块视觉任务上，训练回路的一个控制步在纯像素 critic 下为
  20.4 ms（不设时 26.2 ms），在特权 critic 下为 19.6 ms（不设时 23.4 ms；同一
  seed，渲染器开与关）。行数更多的重置、整批重置与 `ResetSelection` 仍渲染所有行，
  重置边界的图像与整批渲染逐位一致。不小于 `num_envs` 的取值会被截到
  `num_envs - 1`，因此 Franka 视觉 owner 的 128 同样适用于 16 个 env 的 playback
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Updated the `unisim-core` pin from 2.9.3 to 2.10.0 in both dependency
  tracks (base, `motrix`, `mtxwarp`, and `superdex` extras in the default
  profile; base and `motrix` in the ROCm profile) and regenerated
  `uv.lock` and `uv.rocm.lock`. 2.10.0 is the first release with the
  regrouped `unisim` package layout (unilabsim/unisim#616), so UniLab
  imports the moved modules under their new paths, and the ray-query
  descriptors carry the neutral names `SiteFrameDescription` and
  `PoseTensorView` (unilabsim/unisim#615). The release also makes the
  ray-query contract tensor-only (unilabsim/unisim#620): `RayScan`
  negotiates geometry sync on `supports_tensor_geometry_sync` alone,
  because the host `supports_geometry_sync` flag no longer exists.
  将默认 profile（base、`motrix`、`mtxwarp`、`superdex` extras）与 ROCm
  profile（base、`motrix`）两条依赖轨道中的 `unisim-core` 从 2.9.3 更新至
  2.10.0，并重新生成 `uv.lock` 与 `uv.rocm.lock`。2.10.0 是首个采用重组后
  `unisim` 包布局的版本（unilabsim/unisim#616），UniLab 改为从新路径 import
  迁移后的模块；ray-query 描述符采用中性命名 `SiteFrameDescription` 与
  `PoseTensorView`（unilabsim/unisim#615）。该版本同时将 ray-query 契约改为
  tensor-only（unilabsim/unisim#620）：`RayScan` 仅依据
  `supports_tensor_geometry_sync` 协商几何同步，因为 host 侧的
  `supports_geometry_sync` 标志已不存在。
- Pinned the `ray` extra to `uniray[warp]==0.2.0`, the tensor-only ray caster
  that unisim-core 2.10.0 requires (unilabsim/uniray#12). uniray 0.1.1
  imported `unisim.optional` and `unisim.ray_query`, which 2.10.0 no longer
  provides, so `unilab[ray]` could not be imported. Added the `render` extra
  pinned to `uniraster==0.1.1`, the batch camera renderer that targets
  unisim-core 2.10.0 (unilabsim/uniraster#3). It stays optional and is not a
  default dependency. unisim-core lists the `uniraster` plugin identity as
  planned, so `unisim.create_batch_renderer` refuses it and UniLab code has
  to reach it through its own factory. The first consumer is the camera image
  observation ([#2727](https://github.com/Motphys/UniLab/issues/2727)); this
  change only adds the declarations
  ([#2730](https://github.com/Motphys/UniLab/issues/2730)).
  将 `ray` extra 固定到 `uniray[warp]==0.2.0`，即 unisim-core 2.10.0 所要求的
  tensor-only ray caster（unilabsim/uniray#12）。uniray 0.1.1 会 import
  `unisim.optional` 与 `unisim.ray_query`，而 2.10.0 已不再提供这两个模块，
  因此 `unilab[ray]` 无法 import。新增 `render` extra，固定到面向
  unisim-core 2.10.0 的批量相机渲染器 `uniraster==0.1.1`
  （unilabsim/uniraster#3）。它保持可选，不进入默认依赖。unisim-core 把
  `uniraster` 插件标识声明为 planned，`unisim.create_batch_renderer` 会拒绝
  该插件，UniLab 代码需要通过自己的 factory 使用它。首个使用方是批量相机
  图像观测（[#2727](https://github.com/Motphys/UniLab/issues/2727)）；本次
  变更只添加依赖声明
  （[#2730](https://github.com/Motphys/UniLab/issues/2730)）。
- The sim2sim contract DENYLIST covers `algo.actor.class_name`,
  `algo.critic.class_name`, `algo.actor.activation` and
  `algo.critic.activation`. The model class and its activation define the
  network behind the checkpoint weights; a play config that changed either
  passed the check before. Runs trained before this change keep playing: the
  fields are compared when the training snapshot holds them
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- sim2sim 契约的 DENYLIST 现覆盖 `algo.actor.class_name`、
  `algo.critic.class_name`、`algo.actor.activation` 与 `algo.critic.activation`。
  模型类及其激活函数定义了 checkpoint 权重所属的网络，此前修改二者的 play
  配置能通过检查。在此之前训练的运行仍可播放：仅当训练快照含这些字段时才比较
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Moved the `unisim-core` requirement from the exact pin `==2.10.0` to the
  compatible release `~=2.10.1` (`>=2.10.1, ==2.10.*`) in both dependency
  tracks (base, `motrix`, `mtxwarp`, and `superdex` extras in the default
  profile; base and `motrix` in the ROCm profile) and regenerated `uv.lock`
  and `uv.rocm.lock`, which now pin 2.10.1. A published `unilab` accepts
  later 2.10.x patch releases; 2.11 and newer still do not satisfy it. The
  lockfiles keep installing the pinned version through `uv sync` and CI
  (`UV_FROZEN`), and only a re-lock moves inside the range. unisim-core
  2.10.1 fixes three MJWarp fixed-variant regressions: pooled non-convex
  mesh hulls (unilabsim/unisim#610), absent optional mesh slots overflowing
  broadphase at `num_envs=1` (unilabsim/unisim#611), and authored lights or
  `trackcom` cameras rejected when variants change the world subtree COM
  (unilabsim/unisim#612) ([#2735](https://github.com/Motphys/UniLab/pull/2735)).
  将两条依赖轨道（默认 profile 的 base、`motrix`、`mtxwarp`、`superdex`
  extras；ROCm profile 的 base 与 `motrix`）中的 `unisim-core` 从精确钉定
  `==2.10.0` 改为兼容版本 `~=2.10.1`（`>=2.10.1, ==2.10.*`），并重新生成
  `uv.lock` 与 `uv.rocm.lock`，两者现在钉定 2.10.1。发布到 PyPI 的 `unilab`
  可以安装后续的 2.10.x patch 版本；2.11 及以上仍不满足要求。`uv sync` 与
  CI（`UV_FROZEN`）通过 lockfile 继续安装钉定的版本，只有重新 resolve lock
  才会在该范围内移动。unisim-core 2.10.1 修复了三个 MJWarp fixed-variant
  回归：池化非凸 mesh 的 hull（unilabsim/unisim#610）、缺失的可选 mesh slot
  在 `num_envs=1` 时 broadphase 溢出（unilabsim/unisim#611），以及 variant
  改变 world 子树 COM 时 authored light 与 `trackcom` 相机被拒绝
  （unilabsim/unisim#612）（[#2735](https://github.com/Motphys/UniLab/pull/2735)）。
- Relaxed the two perception-plugin extras from exact pins to compatible
  releases: `ray` now requires `uniray[warp]~=0.2.1` (was `==0.2.0`) and
  `render` requires `uniraster~=0.2.0` (was `==0.1.1`). `uv.lock` moves
  uniray to 0.2.1 and uniraster to 0.2.0, both released on 2026-12-14.
  uniray 0.2.1 adds a native Apple Metal backend with a `metal` extra and
  prebuilt Apple-silicon wheels, and optimizes the Warp batch ray tracing
  (unilabsim/uniray `v0.2.1`); uniraster 0.2.0 fuses dynamic-mesh projection,
  shading, culling, and tile binning on CUDA and Metal for triangle-soup
  meshes with unchanged rendering output (unilabsim/uniraster `v0.2.0`). Both
  extras keep installing the locked version through `uv sync`, and only a
  re-lock moves inside the ranges. The ROCm profile declares neither extra,
  so `uv.rocm.lock` is unchanged ([#2736](https://github.com/Motphys/UniLab/pull/2736)).
  将两个感知插件 extra 从精确钉定放宽为兼容版本：`ray` 现在要求
  `uniray[warp]~=0.2.1`（原为 `==0.2.0`），`render` 要求 `uniraster~=0.2.0`
  （原为 `==0.1.1`）。`uv.lock` 将 uniray 移到 0.2.1、uniraster 移到 0.2.0，
  两者均于 2026-12-14 发布。uniray 0.2.1 新增原生 Apple Metal 后端（含
  `metal` extra 与预编译的 Apple 芯片 wheel），并优化了 Warp 批量光线追踪
  （unilabsim/uniray `v0.2.1`）；uniraster 0.2.0 在 CUDA 与 Metal 上为
  triangle-soup mesh 融合了动态 mesh 的投影、着色、剔除与 tile 分箱路径，
  渲染输出不变（unilabsim/uniraster `v0.2.0`）。两个 extra 通过 `uv sync`
  继续安装 lock 钉定的版本，只有重新 resolve lock 才会在范围内移动。ROCm
  profile 不声明这两个 extra，因此 `uv.rocm.lock` 不变
  （[#2736](https://github.com/Motphys/UniLab/pull/2736)）。
- Moved the published perception stack to the UniSim perception co-design
  release. `unisim-core~=2.11.0` (was `~=2.10.1`) in both dependency tracks
  (base, `motrix`, `mtxwarp`, and `superdex` extras in the default profile;
  base and `motrix` in the ROCm profile), `ray` requires
  `uniray[warp]~=0.3.0` (was `~=0.2.1`), and `render` requires
  `uniraster~=0.3.0` (was `~=0.2.0`). `uv.lock` pins 2.11.0 and the two
  0.3.0 releases; `uv.rocm.lock` pins 2.11.0. unisim-core 2.11.0 declares
  the `uniraster` plugin identity `available` (unilabsim/unisim#632), so
  `mdp.CameraImage` now reaches the renderer through
  `unisim.create_batch_renderer`, which refuses a plugin built against
  another perception contract version; the status-based renderer seam and
  every other line of UniLab runtime code are unchanged, and `RayScan` and
  `CameraImage` keep assembling body poses from the Manager packed read plan
  instead of the new UniSim body-pose plane. One unit test that builds a
  `MotrixBackend` by hand follows the 2.11.0 `get_body_ids()`, which
  resolves a name through the public link-name map before the model lookup.
  uniray 0.3.0 adds an opt-in NVIDIA OptiX ray-casting backend with a
  prebuilt manylinux wheel and delegates its MuJoCo, MJWarp, and Motrix scene
  builders to the public UniSim projections (unilabsim/uniray `v0.3.0`);
  uniraster 0.3.0 adds an opt-in `backend="optix"` batch renderer through
  its `optix` extra (Python 3.12+) and moves a fixed camera with its
  `env_origins`, so an environment that renders at a non-zero origin now sees
  the scene its origin places it in; renders at the zero origin are unchanged
  (unilabsim/uniraster `v0.3.0`).
  将已发布的感知栈升级到 UniSim perception co-design 版本。两条依赖轨道
  （默认 profile 的 base、`motrix`、`mtxwarp`、`superdex` extras；ROCm
  profile 的 base 与 `motrix`）中的 `unisim-core~=2.11.0`（原为
  `~=2.10.1`），`ray` extra 要求 `uniray[warp]~=0.3.0`（原为 `~=0.2.1`），
  `render` extra 要求 `uniraster~=0.3.0`（原为 `~=0.2.0`）。`uv.lock`
  钉定 2.11.0 与两个 0.3.0 版本，`uv.rocm.lock` 钉定 2.11.0。unisim-core
  2.11.0 把 `uniraster` 插件标识声明为 `available`（unilabsim/unisim#632），
  因此 `mdp.CameraImage` 现在通过 `unisim.create_batch_renderer` 获取渲染器，
  由它拒绝基于其他 perception 契约版本构建的插件；按状态分派的渲染器接缝
  与 UniLab 运行时代码的其余部分不变，`RayScan` 与 `CameraImage` 仍从
  Manager 打包 read plan 汇总 body 位姿，没有改用 UniSim 新的 body-pose
  plane。一个手工构造 `MotrixBackend` 的单元测试跟随 2.11.0 的
  `get_body_ids()`：它先查公开 link 名映射，再回退到模型查找。uniray
  0.3.0 新增可选的 NVIDIA OptiX 光线投射后端与预编译的 manylinux wheel，
  并把 MuJoCo、MJWarp、Motrix 的场景构建委托给 UniSim 公开投影
  （unilabsim/uniray `v0.3.0`）；uniraster 0.3.0 通过 `optix` extra
  （Python 3.12+）新增可选的 `backend="optix"` 批量渲染器，并让固定相机
  随 `env_origins` 移动，因此在非零 origin 渲染的 env 现在看到的是其
  origin 处的场景，零 origin 的渲染结果不变
  （unilabsim/uniraster `v0.3.0`）。

### Fixed / 修复

- Interval-mode `push_robot` on the `mjwarp` backend is applied at its
  first trigger instead of raising
  `mjwarp device interval randomization requires the previous tensor step
  receipt to be awaited`, which crashed `sac/task/g1_motion_tracking` on
  `mjwarp`. On `unisim-core` 2.9.3 the backend gated device-resident
  interval plans on a host-cache flag that only a host read clears, so a
  tensor step loop never passed the gate; `unisim-core` 2.10.0 keys the
  gate on the awaited step receipt (unilabsim/unisim#621)
  ([#2723](https://github.com/Motphys/UniLab/issues/2723)).
  `mjwarp` 后端上的 interval 模式 `push_robot` 现在在首次触发时正常施加，
  不再抛出
  `mjwarp device interval randomization requires the previous tensor step
  receipt to be awaited` 而使 `sac/task/g1_motion_tracking` 在 `mjwarp` 上
  崩溃。在 `unisim-core` 2.9.3 上，后端以只有 host 读取才会清除的 host-cache
  标志来放行 device-resident interval plan，tensor step 循环因此永远无法通过
  该门控；`unisim-core` 2.10.0 改为依据已 await 的 step receipt 放行
  （unilabsim/unisim#621）
  （[#2723](https://github.com/Motphys/UniLab/issues/2723)）。
- A recorded playback through the offline recorder now fails the command when
  it would show more than 64 environments (`unilab.base.base.MAX_RECORD_ENVS`).
  The offline recorder, which the backends without a native video capture such
  as `mjwarp` use, draws every environment into one 1280x720 MuJoCo scene and
  accepted any `training.play_env_num`; a recording of 1024 environments made
  its host unresponsive. `RecordGridError` names `training.play_env_num` and
  `training.play_render_mode` instead of ending as a warning; `SnapshotPlaybackSession`
  has the same limit, and a backend with a native video capture is not bounded
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 录制 playback 经离线录制器时，若环境数超过 64 个，现在使命令失败
  （`unilab.base.base.MAX_RECORD_ENVS`）。离线录制器（`mjwarp` 等没有原生视频
  采集的后端使用它）把所有环境画进同一个 1280x720 MuJoCo 场景，此前接受任意
  `training.play_env_num`；一次 1024 个环境的录制使其主机失去响应。
  `RecordGridError` 会指出 `training.play_env_num` 与 `training.play_render_mode`，
  而不再只以 warning 结束；`SnapshotPlaybackSession` 使用同一上限，有原生视频
  采集的后端不受此限制
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- The Franka mesh directory stays out of the built package:
  `src/unilab/assets/robots/franka/assets/**` is excluded from the sdist and
  the wheel, including the decimated meshes of the visual twin
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- Franka 网格目录不再进入构建产物：`src/unilab/assets/robots/franka/assets/**`
  被 sdist 与 wheel 排除，视觉孪生场景的精简网格也在其中
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- An evaluation that finished no longer fails when its report cannot be
  stored. `play_episode_report.json` is written beside the checkpoint; a log
  directory that cannot be written, or a session that cannot finish its
  report, prints a warning and leaves the printed report as the result
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 已完成的评估不再因报告无法保存而失败。`play_episode_report.json` 写入
  checkpoint 旁；日志目录不可写或 session 无法完成报告时，打印 warning，
  已打印的报告即为结果
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- Site tensors of an entity that only declares pose packets, such as a robot
  observed by `mdp.CameraImage`, were read on the axis of the velocity
  packets. With a site on a moving body that indexed past the end of the
  narrower packet on `mjwarp` (a device-side assert on the `gripper` site).
  Each packet field now resolves its owning bodies on its own axis
  ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- 仅声明位姿 packet 的实体（例如被 `mdp.CameraImage` 观测的机器人）的 site
  tensor 此前按速度 packet 的轴读取。当 site 位于运动刚体上时，在 `mjwarp`
  上会越过较窄 packet 的末尾（`gripper` site 触发 device-side assert）。现在
  每个 packet 字段都在自己的轴上解析所属刚体
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。
- `unilab-pull-assets` and the asset resolvers now fail closed when a
  registered directory is not on the hub. `_resolve_snapshot_dir` returned
  after a download that wrote nothing, because a pattern that matches nothing
  on the hub raises nothing, so a robot that was registered but never uploaded
  pulled with exit code 0. The marker is now checked again after the download,
  and one `FileNotFoundError` names the directory, the repository and the
  robot or scene ([#2728](https://github.com/Motphys/UniLab/issues/2728)).
- `unilab-pull-assets` 与 asset resolver 现在在已注册的目录不在 hub 上时 fail
  closed。`_resolve_snapshot_dir` 此前在什么也没写入的下载之后直接返回，因为在
  hub 上匹配不到任何文件的模式不会抛出异常，于是已注册但从未上传的机器人会以
  退出码 0 完成拉取。现在下载之后会再次检查标记文件，并抛出一个指明目录、仓库与
  机器人或场景的 `FileNotFoundError`
  （[#2728](https://github.com/Motphys/UniLab/issues/2728)）。

## 1.6.7 (2026-12-11)

### Removed / 移除

- Removed `algo.algo_params.loss_rows_only` and the code path it selected; the
  switch is no longer supported. The FlashSAC training objectives again always
  run the target critic, the online critic and the training-mode actor on the
  joined `obs` / `next_obs` rows, so both ends of a Bellman update use BatchNorm
  batch statistics computed over the same rows, as in
  [rsl_rl_flashsac](https://github.com/Holiday-Robot/rsl_rl_flashsac). In the
  downstream hand-object tracking runs reported in the issue, the success rate
  collapsed after its peak with the switch enabled in 4 of 4 runs, while none
  of the 3 runs without it collapsed before they were stopped. The default path
  is numerically unchanged, and overriding the removed key now fails when the
  config is composed
  ([#2704](https://github.com/Motphys/UniLab/issues/2704)).
- 移除 `algo.algo_params.loss_rows_only` 及其选择的代码路径；该开关不再受支持。
  FlashSAC 训练目标重新始终在拼接后的 `obs` / `next_obs` 行上运行 target critic、
  online critic 与训练态 actor，使 Bellman 更新的两端使用同一批行算出的
  BatchNorm batch 统计量，与
  [rsl_rl_flashsac](https://github.com/Holiday-Robot/rsl_rl_flashsac) 一致。
  在 issue 报告的下游手物跟踪训练中，开启该开关的 4 个 run 成功率都在峰值后
  崩溃，关闭的 3 个 run 在停止前均未崩溃。默认路径数值不变；覆盖已移除的键
  现在会在配置组合阶段失败
  （[#2704](https://github.com/Motphys/UniLab/issues/2704)）。

## 1.6.6 (2026-12-03)

### Added / 新增

- Added `env.mjwarp_overflow_check_interval` (default `0`) using the public
  `unisim-core` 2.9.3 capacity diagnostics. When enabled, Manager control steps
  flush tensor validation after physics and outside autoreset graph capture, so
  contact/constraint capacity errors include the affected environment and
  occupancy instead of silently truncating contacts; zero preserves the previous
  hot path. Updated both dependency tracks to `unisim-core` 2.9.3 and aligned
  MuJoCo/MJWarp 4.1.0 with `mjbatch-uni` 0.3.5; this release also keeps solver
  iteration-limit flags distinct from capacity failures
  ([#2682](https://github.com/Motphys/UniLab/issues/2682)).
  新增 `env.mjwarp_overflow_check_interval`（默认 `0`），使用 `unisim-core`
  2.9.3 的公共容量诊断接口。启用后，Manager 在物理控制步结束、autoreset graph
  捕获段之外 flush tensor validation，使接触/约束容量错误报告受影响的环境和占用量，
  不再静默丢弃接触；`0` 保持原有热路径。双依赖轨道同步升级至 `unisim-core`
  2.9.3，并对齐 MuJoCo/MJWarp 4.1.0 与 `mjbatch-uni` 0.3.5；该版本还将求解器
  迭代上限标志与容量错误区分开
  （[#2682](https://github.com/Motphys/UniLab/issues/2682)）。

- FlashSAC learners on the NVIDIA CUDA whole-cycle path can fuse the non-GEMM
  steps of an update into a few kernels with
  `algo.algo_params.fuse_learner_steps=true` (off by default): the Adam steps
  run over one flat buffer per parameter group, parameter normalization and the
  Polyak update become one kernel each, autograd hands its fresh gradients to
  `.grad`, and the actor update no longer computes critic weight gradients.
  Parameters, checkpoints and the in-graph NaN gate are unchanged; the flag is
  rejected on the data-parallel path
  ([#2689](https://github.com/Motphys/UniLab/issues/2689)).
- `algo.algo_params.loss_rows_only=true` (off by default) runs each network of
  the FlashSAC training objectives only on the rows its loss reads instead of
  the joined `obs` / `next_obs` rows. GEMM and BatchNorm work per update
  halves; the training-mode BatchNorm statistics then come from half the rows,
  so this is not an exact rewrite
  ([#2691](https://github.com/Motphys/UniLab/issues/2691)).
- NVIDIA CUDA whole-cycle 路径上的 FlashSAC learner 可用
  `algo.algo_params.fuse_learner_steps=true`（默认关闭）把一次更新里的非 GEMM
  步骤合成少量 kernel：Adam 按参数组在单个 flat buffer 上运行，参数归一化与
  Polyak 更新各合成一个 kernel，autograd 的新梯度直接接管 `.grad`，actor 更新
  不再为 critic 权重求导。参数、checkpoint 与图内 NaN 门控不变；数据并行路径
  下拒绝该开关（[#2689](https://github.com/Motphys/UniLab/issues/2689)）。
- `algo.algo_params.loss_rows_only=true`（默认关闭）让 FlashSAC 训练目标里的
  每个网络只算其 loss 读到的行，而非拼接后的 `obs` / `next_obs` 行。每次更新
  的 GEMM 与 BatchNorm 工作量减半；训练态 BatchNorm 的统计量只来自一半的行，
  因此不是精确等价改写
  （[#2691](https://github.com/Motphys/UniLab/issues/2691)）。

### Changed / 变更

- The residual blocks of the FlashSAC ensemble critic produce their weight
  gradients contiguous in `[ensemble, out, in]`, removing one clone per block
  weight gradient per critic update; forward outputs and gradients are
  unchanged ([#2690](https://github.com/Motphys/UniLab/issues/2690)).
- FlashSAC 集成 critic 的残差块直接以连续的 `[ensemble, out, in]` 输出权重梯度，
  每次 critic 更新为每个块权重梯度省掉一次 clone；前向输出与梯度不变
  （[#2690](https://github.com/Motphys/UniLab/issues/2690)）。

### Fixed / 修复

- Reset-state tensor writes now cache root and joint column indices per layout
  instead of retaining only the most recent layout. Alternating any number of
  layouts no longer repeatedly uploads index tensors, and an uncached layout
  encountered during CUDA graph capture raises a `RuntimeError` identifying its
  qpos/qvel indices instead of attempting an invalid host-to-device copy
  ([#2681](https://github.com/Motphys/UniLab/issues/2681)).
  reset-state tensor 写入现在按 layout 分别缓存 root 与 joint 列索引，不再只保留
  最近使用的 layout。任意多个 layout 交替写入时无需重复上传索引 tensor；CUDA graph
  捕获期间遇到未缓存 layout 时，会抛出包含其 qpos/qvel 索引的 `RuntimeError`，不再
  尝试非法的 host-to-device 拷贝
  （[#2681](https://github.com/Motphys/UniLab/issues/2681)）。

- Autoreset CUDA graphs now fail closed when a tensor read by the captured
  segment changes storage address. The scene read plan records actual body,
  sensor, site and custom packet reads through the existing replay-guard
  lifecycle, checks them during early replays and on the first replay after
  every refresh, and probes device-resident sensor and tracked-body source
  addresses twice at graph-enabled environment construction and again right
  before the first capture, which also covers a plan the owner installed on
  `scene.read_plan` after construction. A probed plan reads the tracked-body
  block in the backend's declared order and selects its rows itself, so a
  backend that gathers a new tensor for any other order (`mjwarp`) stays
  capturable when the plan's body order differs
  ([#2686](https://github.com/Motphys/UniLab/issues/2686)).
  autoreset CUDA 图捕获段读取的张量存储地址发生变化时现在会 fail closed。场景
  read plan 通过现有 replay guard 生命周期记录实际发生的 body、sensor、site
  与自定义 packet 读取，在早期 replay 及每次 refresh 后的首次 replay 前检查地址，
  并在启用图的环境构造期与首次捕获前各对 device-resident sensor 与 tracked-body
  源地址做两次探测（后者覆盖 owner 在构造后自行装到 `scene.read_plan` 的 plan）。
  探测过的 plan 按 backend 声明顺序读取 tracked-body 块并自行选行，因此 plan 的
  body 顺序与声明顺序不同时，对其他顺序都重新 gather 的 backend（`mjwarp`）也能捕获
  （[#2686](https://github.com/Motphys/UniLab/issues/2686)）。

- Fixed-shape masked autoreset now accumulates reset row counts and reset-done
  phase timings in persistent device buffers and drains them with episode logs
  at each finite-validation poll. Non-poll steps use explicit zero placeholders;
  CUDA graph replays contribute device-clock phase timings without adding a
  hot-path host/device synchronization, while the selected-row path keeps its
  per-reset semantics
  ([#2688](https://github.com/Motphys/UniLab/issues/2688)).
  fixed-shape masked autoreset 现在通过 device 侧持久缓冲累加 reset 行数和各阶段
  耗时，并在 finite-validation poll 边界与 episode 日志一起发布。非 poll 步使用
  明确的零占位；CUDA graph 重放会累计 device-clock 分段耗时，热路径无需新增
  host/device 同步；selected-row 路径仍保持逐次 reset 的发布语义
  （[#2688](https://github.com/Motphys/UniLab/issues/2688)）。

- The masked autoreset body executed by Python (the warm-up steps before
  capture and any eager fallback) no longer rebinds the public step state to
  UniLab's working object when an owner's `update_state` returns its own state
  object. `step()` now publishes that object's terminated / obs / reward on
  those steps, as a replayed body always did
  ([#2685](https://github.com/Motphys/UniLab/issues/2685)).
- masked autoreset body 由 Python 执行时（捕获前的预热步与任何 eager 回退），
  不再把公开的 step state 重绑到 UniLab 的工作对象——当 owner 的 `update_state`
  返回自己的 state 对象时，`step()` 在这些步骤上发布的 terminated / obs / reward
  现在与图 replay 时一致
  （[#2685](https://github.com/Motphys/UniLab/issues/2685)）。

## 1.6.5 (2026-12-03)

### Fixed / 修复

- CUDA graph capture of the autoreset segment (`env.autoreset_cuda_graph`) no
  longer fails with `CUDA error: operation failed due to a previous error
  during capture` in a process that has already closed another environment. A
  cyclic garbage collection landing inside the capture could finalize that
  earlier environment, and destroying its captured `torch.cuda.CUDAGraph` or
  the mjwarp backend's pinned host caches is rejected during capture and
  invalidates it. `AutoresetGraph` now collects pending cyclic garbage before
  the capture and suspends the cyclic collector for its duration
  ([#2668](https://github.com/Motphys/UniLab/issues/2668)).
  autoreset 段（`env.autoreset_cuda_graph`）的 CUDA graph 捕获不再在同一进程已关闭
  另一个环境时以 `CUDA error: operation failed due to a previous error during
  capture` 失败：落在捕获期间的循环垃圾回收可能终结更早的环境，而销毁其已捕获的
  `torch.cuda.CUDAGraph` 或 mjwarp 后端的 pinned host 缓存在捕获期间会被拒绝，
  并使该捕获失效。`AutoresetGraph` 现在会在捕获前回收待处理的循环垃圾，并在
  捕获期间挂起循环垃圾回收器
  （[#2668](https://github.com/Motphys/UniLab/issues/2668)）。

- Pull-request workflows now check out the immutable PR head commit instead of
  the ephemeral `refs/pull/<number>/merge` ref, so merging a PR cannot make its
  in-flight jobs fail during checkout
  ([#2669](https://github.com/Motphys/UniLab/pull/2669)).
  PR 工作流现在 checkout 不可变的 PR head 提交，不再使用临时的
  `refs/pull/<number>/merge` ref，避免 PR 合并导致运行中的任务在 checkout 时失败
  （[#2669](https://github.com/Motphys/UniLab/pull/2669)）。

### Changed / 变更

- Updated the `unisim-core` pin from 2.9.0 to 2.9.2 in the default and ROCm
  dependency tracks, including all applicable optional extras, bumped the
  `mujoco` extra's `mjbatch-uni` pin from 0.3.3 to 0.3.4 to match, and
  regenerated both lockfiles
  ([#2676](https://github.com/Motphys/UniLab/issues/2676),
  [#2683](https://github.com/Motphys/UniLab/issues/2683)). unisim-core 2.9.2
  moves the MuJoCo CPU declarative floating-root servo into the mjbatch
  workers (`mjbatch-uni==0.3.4`) and adds opt-in MJWarp solver capacity
  diagnostics and per-body contact wrench views; all additions are
  backwards-compatible optional APIs, and UniLab integration of the capacity
  diagnostics is tracked in
  [#2682](https://github.com/Motphys/UniLab/issues/2682).
  默认与 ROCm 依赖轨道中的 `unisim-core` 从 2.9.0 更新至 2.9.2，涵盖所有适用的
  optional extras，同时将 `mujoco` extra 中的 `mjbatch-uni` 从 0.3.3 同步升级至
  0.3.4，并重新生成两个锁文件
  （[#2676](https://github.com/Motphys/UniLab/issues/2676)、
  [#2683](https://github.com/Motphys/UniLab/issues/2683)）。unisim-core 2.9.2
  将 MuJoCo CPU 声明式浮动根 servo 移入 mjbatch worker 执行
  （`mjbatch-uni==0.3.4`），并新增可选的 MJWarp 求解器容量诊断与逐 body 接触
  力 wrench 视图；所有新增均为向后兼容的可选 API，UniLab 对容量诊断的接入在
  [#2682](https://github.com/Motphys/UniLab/issues/2682) 跟踪。

### Added / 新增

- `EntityData` now publishes mjlab-aligned site state for entities that declare
  `site_names`: `site_pos_w`, `site_quat_w` (wxyz), `site_lin_vel_w`, and
  `site_ang_vel_w`, each `(num_envs, num_sites, 3|4)` in the declared site
  order, with the linear velocity taken at the site origin. The scene tensor
  read plan derives every site from its owning body's tracked link state and
  the public `SimBackend.get_ray_site_frames` local frame on both the MuJoCo
  CPU and MJWarp backends (within 1e-5 of CPU MuJoCo `mj_kinematics` +
  `mj_objectVelocity`). `SceneTensorReadSpec.site_names` requests the publish,
  `SceneTensorReadPlan.site_tensor_view` returns the phase view, and Manager
  environments publish every declared site automatically. Entities without
  sites return empty tensors, and sites owned by the static world body keep a
  constant pose with zero velocity. Declaring `site_names` tracks the resolved
  dynamic owning bodies on MuJoCo and MJWarp when the authored model is
  available; an explicit `SceneCfg.tracked_body_names` that omits a site's
  owning body fails closed
  at read-plan compilation
  ([#2673](https://github.com/Motphys/UniLab/issues/2673)).
  `EntityData` 现在为声明了 `site_names` 的实体发布与 mjlab 对齐的 site 状态：
  `site_pos_w`、`site_quat_w`（wxyz）、`site_lin_vel_w`、`site_ang_vel_w`，形状均为
  `(num_envs, num_sites, 3|4)`，按声明的 site 顺序排列，线速度取 site 原点。
  scene tensor read plan 在 MuJoCo CPU 与 MJWarp 两个后端上，用所属 body 已跟踪的
  link 状态和公开的 `SimBackend.get_ray_site_frames` 本地帧合成每个 site（与 CPU
  MuJoCo 的 `mj_kinematics` + `mj_objectVelocity` 相比误差在 1e-5 以内）。
  `SceneTensorReadSpec.site_names` 发起该发布，`SceneTensorReadPlan.site_tensor_view`
  返回 phase 视图，Manager 环境会自动发布所有已声明的 site。未声明 site 的实体
  返回空张量；挂在静态 world body 上的 site 保持常量位姿和零速度。声明
  `site_names` 时，MuJoCo 与 MJWarp 在 authored 模型可用的情况下只跟踪解析出的
  动态所属 body；显式的 `SceneCfg.tracked_body_names` 若漏掉某个 site 的所属
  body，则在 read plan
  编译期 fail closed
  （[#2673](https://github.com/Motphys/UniLab/issues/2673)）。

### Fixed / 修复

- Non-composed entities now resolve declared joint position limits by joint name
  on backends with named range queries, preventing qpos offsets introduced by
  non-root free joints from selecting the wrong row or raising an out-of-bounds
  error ([#2679](https://github.com/Motphys/UniLab/issues/2679)).
  非 composed 实体现在在支持按名称查询限位的后端上按关节名称解析声明的关节位置限位，
  避免非 root freejoint 引入的 qpos 偏移导致选取错误行或下标越界
  （[#2679](https://github.com/Motphys/UniLab/issues/2679)）。

- Manager-based MuJoCo and MJWarp scenes now resolve declared sites from authored
  models before backend construction, tracking only their dynamic parent bodies
  instead of every named body when resolution is available. Scene and physical-entity
  fixed variants whose site frames differ are rejected with the variant, site, and
  changed fields identified instead of publishing one canonical pose to every
  environment ([#2675](https://github.com/Motphys/UniLab/issues/2675)).
  Manager-Based 的 MuJoCo 与 MJWarp 场景现在会在后端构造前从 authored 模型解析
  声明的 site；解析可用时只跟踪其动态所属 body，不再跟踪全部命名 body。若 scene 或
  physical entity 的 fixed variants 中任意 site 本地帧不同，则报错并指明 variant、
  site 与变化字段，不再向所有环境发布同一个 canonical 位姿
  （[#2675](https://github.com/Motphys/UniLab/issues/2675)）。

- Refreshed the bilingual documentation against the current CLI, owner configs,
  backend support evidence, training/runtime behavior, Sim2Sim and Sim2Real
  contracts, and extension workflows. Corrected stale commands, dependency
  constraints, and support claims; repaired Sphinx navigation and API
  references; and added verified motion preprocessing and playback guidance.
  按当前 CLI、owner 配置、后端支持证据、训练与运行时行为、Sim2Sim/Sim2Real
  契约及扩展流程更新双语文档。修正过时命令、依赖约束与支持声明，修复 Sphinx
  导航和 API 引用，并补充经过验证的运动数据预处理与回放指南
  （[#2671](https://github.com/Motphys/UniLab/issues/2671)）。

## 1.6.4 (2026-11-28)

### Added / 新增

- Added the CUDA-resident MotrixSim training backend under the UniLab name
  `mtxwarp`, absorbing and reworking PR #2664: the backend registers in the
  env registry and train/eval CLI, consumes the rank-local CUDA device and the
  per-world contact/constraint capacities through the UniSim factory, and
  ships one owner — FlashSAC `g1_motion_tracking`
  (`uv sync --extra mtxwarp`,
  `uv run train --algo flashsac --task g1_motion_tracking --sim mtxwarp`),
  which reserves 256 contacts / 400 constraint rows per world, raises the
  solver iteration budget, enables CUDA-graph autoreset, and disables the
  `base_com` and `push_robot` DR terms with recorded backend reasons. The
  upstream
  adapter keeps its pre-alignment name until unilabsim/unisim#578 renames it;
  UniLab translates the name at the factory and support-matrix boundaries and
  uses `mtxwarp` for every UniLab-facing name, config filename, and doc. PR
  #2664's Go2 APPO owner is not included; its device-resident
  reset/curriculum bring-up can follow separately. The
  `mjwarp` and `newton` warp-lang pins relax to `>=1.15` and `>=1.16.0`
  instead of forcing an exact Warp alignment, so `mtxwarp` installs jointly
  with `mjwarp` and `newton`; the intermediate `mtxwarp`-vs-`newton` resolver
  conflict is dropped. `training.cuda_process_sharing=mps` (the user-managed
  `uni-cumps` daemon) now admits `mtxwarp` next to `mjwarp`, with the
  rank-local collector device resolved for the learner/collector pair. The
  SAC `g1_walk_flat` owners also align with the MuJoCo owner where the
  backend admits it: the motrix-family owners inherit the scalar
  `tilt`/`base_height` terminations instead of the fused termination pack,
  and they enable kp/kd reset randomization (`env.events.pd_gains`) like
  the MuJoCo owners — the MotrixSim 1.0.0 adapter (CPU and CUDA) declares
  the `RESET_TERM_KP/KD` reset terms, so the historical `pd_gains: null`
  overrides were outdated and are removed from the SAC/PPO/APPO/FlashSAC
  motrix owners; the `mjwarp`/`newton`/Isaac owners keep their own
  rationales unchanged. FlashSAC `g1_motion_tracking` is recorded in the
  support matrix as `Tested`: a maintainer validation on an RTX 4090 ran 300
  iterations at 2048 envs (seed 7) on both `mtxwarp` and the CPU `motrix`
  owner, and the reward curves align (mean reward 0.11 -> 0.56 vs
  0.12 -> 0.67 over the identical budget).
  新增 CUDA-resident MotrixSim 训练后端，UniLab 侧统一命名 `mtxwarp`（吸收
  并改造 PR #2664）：该后端注册进 env registry 与 train/eval CLI，通过
  UniSim factory 消费 rank-local CUDA 设备与逐环境接触/约束容量，并只携带
  一个 owner——FlashSAC `g1_motion_tracking`（`uv sync --extra
  mtxwarp`，`uv run train --algo flashsac --task g1_motion_tracking --sim
  mtxwarp`），保留 256 个 contact 与 400 行 constraint、提高 solver 迭代
  预算、启用 CUDA-graph 自动重置，并按记录的后端原因禁用 `base_com` 与
  `push_robot` DR 项。上游
  adapter 在 unilabsim/unisim#578 完成改名前保留原名称；UniLab 在 factory
  与支持矩阵边界做名称翻译，所有 UniLab 侧名称、配置文件名与文档统一使用
  `mtxwarp`。PR #2664 的 Go2 APPO owner 不在本次范围，其 device-resident
  reset/curriculum 启用可后续单独跟进。
  `mjwarp` 与 `newton` 的 warp-lang 约束分别放宽为 `>=1.15` 与
  `>=1.16.0`，不再强制精确对齐 Warp 版本，因此 `mtxwarp` 可与 `mjwarp`、
  `newton` 同环境安装，中间的 `mtxwarp`-vs-`newton` resolver 冲突声明已
  移除。`training.cuda_process_sharing=mps`（用户以 `uni-cumps` 管理的
  daemon）现与 `mjwarp` 一并支持 `mtxwarp`，并为 learner/collector 进程对
  解析 rank-local collector 设备。SAC `g1_walk_flat` 的各 owner 也在后端
  能力允许范围内向 MuJoCo owner 看齐：CPU `motrix` 与 `mtxwarp` owner 均
  继承标量 `tilt`/`base_height` termination（不再用 fused termination
  pack），并像 MuJoCo owner 一样启用 kp/kd reset 随机化
  （`env.events.pd_gains`）——MotrixSim 1.0.0 adapter（CPU 与 CUDA）声明了
  `RESET_TERM_KP/KD` reset 项，历史上各 motrix owner 的 `pd_gains: null`
  override（"tensor mask reset 不支持随机化"、"对齐调参基线"）已过时，从
  SAC/PPO/APPO/FlashSAC motrix owner 中移除；`mjwarp`/`newton`/Isaac owner
  各自的禁用理由不变。支持矩阵中 FlashSAC `g1_motion_tracking` 记为
  `Tested`：maintainer 在 RTX 4090 上对 `mtxwarp` 与 CPU `motrix` owner
  各跑了 300 iteration、2048 环境（seed 7），奖励曲线对齐（mean reward
  0.11 -> 0.56 对比 0.12 -> 0.67，预算完全相同）。

### Changed / 变更

- Pinned `unisim-core` to 2.9.0 in both dependency tracks (base, motrix, and
  superdex extras) and moved the MuJoCo extra's `mjbatch-uni` pin to 0.3.3 to
  stay aligned. This release resets MuJoCo rows without the executor's
  throwaway forward, scopes the derived-constant recompute to commits that
  wrote model fields, reports `set_state_reset_rand_ms` from the model-field
  upload plus recompute, restores one batched native sensor call per packed
  Motrix read, reworks the Motrix single-MJCF profile around native MJCF-order
  public state (root-state layouts now follow the native floating-base
  coordinates, and authored solver options apply to generated terrain),
  exposes the Motrix named-sensor inventory and import report, and adds the
  optional `motrix_gpu` adapter. Because 2.9.0 preserves the authored
  ``<option iterations>`` instead of forcing the historical adapter default,
  the `EnvCfg.motrix_max_iterations` default moves from `None` to `3` so every
  existing Motrix task owner keeps its previous solver budget; owners can set
  the field explicitly (or to null) to adopt the authored XML value
  (unilabsim/unisim#569, unilabsim/unisim#571, unilabsim/unisim#573,
  unilabsim/unisim#575, unilabsim/unisim#576, unilabsim/unisim#577).
  两条依赖轨道（base、motrix、superdex extras）均将 `unisim-core` 固定到
  2.9.0，并将 MuJoCo extra 的 `mjbatch-uni` 同步提升到 0.3.3。该版本的
  MuJoCo reset 不再执行 executor 内会被覆盖的 forward，派生常量重算仅在
  commit 写入模型字段时触发，`set_state_reset_rand_ms` 改由模型字段上传与
  重算时间上报，Motrix packed 传感器读恢复单次批量原生调用，Motrix
  single-MJCF profile 改为原生 MJCF 顺序的公共状态（root-state layout
  改由原生 floating-base 坐标决定，authored solver 选项同步应用到生成
  地形），公开 Motrix 具名传感器清单与 import report，并新增可选的
  `motrix_gpu` adapter。由于 2.9.0 改为保留 authored ``<option
  iterations>`` 而不再强制历史上的 adapter 默认值，`EnvCfg.motrix_max_iterations``
  的默认值从 `None` 调整为 `3`，使现有 Motrix task owner 维持原有 solver
  预算；owner 亦可显式设置该字段（或置空）以采用 XML 中的 authored 值
  （unilabsim/unisim#569、unilabsim/unisim#571、unilabsim/unisim#573、
  unilabsim/unisim#575、unilabsim/unisim#576、unilabsim/unisim#577）。

## 1.6.3 (2026-11-27)

### Changed / 变更

- The shared offline Viser playback primitives are no longer part of UniLab:
  `PlaybackClock`, `PlaybackTimelineGui`, `set_handle_property`,
  `nominal_fps`, `cylinder_transform`, and `scaled_vector_endpoint` were moved
  to `unisim.visualization` (`playback_clock`, `viser_playback_controls`,
  `viser_utils`) before their first UniLab release, with their public names and
  semantics unchanged. `unilab.visualization.playback_clock`,
  `viser_playback_controls`, and `viser_utils` are removed with no re-export,
  shim, or alias; import them from `unisim.visualization` instead, installing
  Viser through the optional `unisim-core[viz]` extra when a viewer hosts a
  real server. UniLab keeps its own `viser` dependency for its existing
  viewers, and no existing UniLab behavior changes
  ([#2660](https://github.com/Motphys/UniLab/issues/2660)).
  共享的离线 Viser 回放原语不再属于 UniLab：`PlaybackClock`、
  `PlaybackTimelineGui`、`set_handle_property`、`nominal_fps`、
  `cylinder_transform` 与 `scaled_vector_endpoint` 在首次随 UniLab 发版之前
  已迁至 `unisim.visualization`（`playback_clock`、`viser_playback_controls`、
  `viser_utils`），公共名称与语义保持不变。
  `unilab.visualization.playback_clock`、`viser_playback_controls` 与
  `viser_utils` 已移除，不保留 re-export、shim 或 alias；请改为从
  `unisim.visualization` 导入，viewer 需要托管真实 server 时通过可选的
  `unisim-core[viz]` extra 安装 Viser。UniLab 现有 viewer 继续使用自身的
  `viser` 依赖，现有 UniLab 行为不变
  （[#2660](https://github.com/Motphys/UniLab/issues/2660)）。

- `viser_scene` consumes the unified MuJoCo geom-to-mesh primitive
  `unisim.visualization.mujoco_geom.geom_mesh` instead of its private
  `_geom_mesh`/`_extract_mesh` helpers (batched-viewer output is unchanged),
  and `unilab.visualization.debug_primitives` is removed in favor of
  `unisim.visualization.debug_primitives` (ADR-0008): `play_interactive.py`
  builds `DebugPrimitive` lists and injects them with
  `append_debug_primitives(viewer.user_scn, [primitives])`, with no re-export,
  shim, or alias. The duck-typed `line` kind used by task-owned ray overlays
  is drawn by the shared unisim conversion. It requires `unisim-core` 2.8.6, which
  this release pins ([#2660](https://github.com/Motphys/UniLab/issues/2660)).
  `viser_scene` 改用统一的 MuJoCo geom 到 mesh 原语
  `unisim.visualization.mujoco_geom.geom_mesh`，不再保留私有的
  `_geom_mesh`/`_extract_mesh`（批量 viewer 的输出不变）；同时移除
  `unilab.visualization.debug_primitives`，改为使用
  `unisim.visualization.debug_primitives`（ADR-0008）：`play_interactive.py`
  只构造 `DebugPrimitive` 列表，并通过
  `append_debug_primitives(viewer.user_scn, [primitives])` 注入，不保留
  re-export、shim 或 alias。task 侧 ray overlay 使用的 duck-typed `line`
  种类由 unisim 的共享转换绘制。该变更依赖 `unisim-core` 2.8.6，本版本
  已固定到该版本（[#2660](https://github.com/Motphys/UniLab/issues/2660)）。

### Fixed / 修复

- Pinned `unisim-core` to 2.8.6 in both dependency tracks (base, motrix, and
  superdex extras). This release keeps MJWarp contact-record sensors isolated
  from a reset, replays the MJWarp final-state and derived-constant refreshes
  through backend-owned CUDA graphs, and adds the simulator-neutral playback
  primitives, the unified camera fit, the MuJoCo geom-to-mesh extraction, and
  the debug-primitive conversion under `unisim.visualization`
  (unilabsim/unisim#559, unilabsim/unisim#561, unilabsim/unisim#562,
  unilabsim/unisim#564, unilabsim/unisim#565, unilabsim/unisim#566).
  两条依赖轨道（base、motrix、superdex extras）均将 `unisim-core` 固定到
  2.8.6。该版本让 MJWarp contact-record 传感器不受复位影响，把 MJWarp
  最终状态与派生常量的刷新改为回放后端持有的 CUDA graph，并在
  `unisim.visualization` 下新增仿真器中立的回放原语、统一的相机拟合、
  MuJoCo geom 到 mesh 提取以及 debug 原语转换（unilabsim/unisim#559、
  unilabsim/unisim#561、unilabsim/unisim#562、unilabsim/unisim#564、
  unilabsim/unisim#565、unilabsim/unisim#566）。

## 1.6.2 (2026-11-24)

### Fixed / 修复

- Pinned `unisim-core` to 2.8.5 in both dependency tracks (base, motrix, and
  superdex extras). This release refreshes MuJoCo tracked named sensors from
  final state, aligns public sensor metadata, adds an explicit selected-row
  complete sensor refresh, fixes MJWarp sensor refreshes after model
  randomization, and preserves native body-pair contact layouts
  (unilabsim/unisim#547, unilabsim/unisim#549, unilabsim/unisim#550,
  unilabsim/unisim#551, unilabsim/unisim#552).
  两条依赖轨道（base、motrix、superdex extras）均将 `unisim-core` 固定到
  2.8.5。该版本按最终状态刷新 MuJoCo tracked 具名传感器，对齐公共传感器
  元数据，新增显式选中行完整传感器刷新，修复 MJWarp 模型随机化后的传感器
  刷新，并保留原生 body-pair contact 布局（unilabsim/unisim#547、
  unilabsim/unisim#549、unilabsim/unisim#550、unilabsim/unisim#551、
  unilabsim/unisim#552）。

## 1.6.1 (2026-11-23)

### Fixed / 修复

- Pinned `unisim-core` to 2.8.4 in both dependency tracks (base, motrix, and
  superdex extras). unisim-core 2.8.4 fixes the Motrix non-portable
  `apply_body_force` path staging external wrenches as deltas: MotrixSim
  consumes a staged external force/torque on the next step instead of
  persisting it, so a constant force from `unilab.envs.mdp.apply_body_impulse`
  previously acted for only the first simulation step and its removal kicked
  the body backwards for one step (issues #2646, unilabsim/unisim#545).
  两条依赖轨道（base、motrix、superdex extras）均将 `unisim-core` 固定到
  2.8.4。unisim-core 2.8.4 修复了 Motrix 非 portable 路径
  `apply_body_force` 以增量方式 stage 外力的问题：MotrixSim 在下一步即
  消耗所提交的外力/外力矩而非持续生效，此前来自
  `unilab.envs.mdp.apply_body_impulse` 的恒定外力只在首个仿真步生效，
  撤销时还会反向踢动刚体一步（issues #2646、unilabsim/unisim#545）。

### Changed / 变更

- The packed replay layout now declares its fp16-safe column slices and the
  fp32-authoritative scalar column slice explicitly
  (`ReplayBuffer.fp16_safe_slices` / `ReplayBuffer.scalar_column_slice`), and
  the device replay pipeline fails closed at construction when fp16 storage
  is requested for a layout with undeclared or overlapping columns, instead
  of silently quantizing them (issue #2651). `DeviceReplayPipeline` now
  consumes only public `ReplayBuffer` accessors.
  packed replay 布局现在显式声明 fp16-safe 列切片与 fp32 权威标量列切片
  （`ReplayBuffer.fp16_safe_slices` / `ReplayBuffer.scalar_column_slice`）；
  fp16 存储遇到未声明或重叠列时，设备 replay 管线在构造期 fail-closed，
  不再静默量化（issue #2651）。`DeviceReplayPipeline` 只依赖
  `ReplayBuffer` 的公开访问器。

### Added / 新增

- CUDA learners with fp16 replay storage now assemble each learner batch
  with a fused single-pass Triton gather (fp16 ring row read, fp32 scalar
  column replacement, one fp32 row store) instead of the eager three-pass
  index-select/up-cast/overwrite assembly, roughly halving gather traffic;
  the pipeline falls back to the eager path when Triton is unavailable, the
  row is too wide, or the smoke verification fails, and reports the active
  implementation through the replay transfer manifest (`gather_impl`,
  issue #2652).
  启用 fp16 replay 存储的 CUDA learner 现在使用单 pass Triton 融合 gather
  （读取 fp16 ring 行、替换 fp32 标量列、单次写出 fp32 行）替代原先
  三段式 index-select/上采/覆写组装，gather 流量近似减半；Triton 不可用、
  行宽超限或冒烟校验失败时自动回退 eager 路径，生效实现通过 replay
  transfer manifest 的 `gather_impl` 上报（issue #2652）。

- Off-policy device replay rings (SAC and FlashSAC) support a configurable
  storage precision, `training.replay_storage_dtype: float16|float32`, enabled
  by default: the bounded columns (obs/next_obs/action and critic columns)
  are stored quantized as fp16 while rewards/dones/truncated stay
  authoritative in fp32, and the batch gather up-casts back to fp32 so learner
  static buffers and whole-cycle CUDA graph capture are unchanged. This
  roughly halves device replay memory (issue #2649).
  off-policy 设备 replay 存储（SAC 与 FlashSAC）支持可配置的存储精度
  `training.replay_storage_dtype: float16|float32`，默认开启：有界列
  （obs/next_obs/action 及 critic 列）以 fp16 量化存储，
  rewards/dones/truncated 仍以 fp32 保持权威，采样 gather 时上采回 fp32，
  learner 静态批缓冲与 whole-cycle CUDA graph 捕获不变。设备 replay 显存
  近似减半（issue #2649）。

### Fixed / 修复

- Motion-tracking training no longer stops at startup with "CommandManager
  returned a non-finite command": `MotionCommand` now zero-initializes its
  command buffer, which the deferred finite check could read before the first
  motion packet filled it ([#2645](https://github.com/Motphys/UniLab/issues/2645)).
  运动跟踪训练不再在启动时因 "CommandManager returned a non-finite command"
  而中止：`MotionCommand` 现以零初始化其命令缓冲区，此前延迟有限性检查可能在首个
  运动数据包写入之前读取该缓冲区（[#2645](https://github.com/Motphys/UniLab/issues/2645)）。

## 1.6.0 (2026-11-20)

### Changed / 变更

- Pinned `unisim-core==2.8.3` (base, `motrix`, and `superdex` extras). The
  Motrix backend gains MuJoCo-parity reset randomization for `geom_size`,
  `dof_armature`, `dof_frictionloss`, `body_inertia`, and `body_iquat`, the
  native profile gains the `body_torque` and free-root linear/angular velocity
  interval kicks, the portable entity profile gains `geom_friction`, `gravity`,
  and actuator `kp`/`kd` randomization, and composed scenes keep the
  `<position>` actuator shorthand so MotrixSim position actuators stay
  gain-overridable.
  固定 `unisim-core==2.8.3`（基础依赖与 `motrix`、`superdex` extra）。Motrix
  后端补齐与 MuJoCo 对齐的 `geom_size`、`dof_armature`、`dof_frictionloss`、
  `body_inertia` 与 `body_iquat` reset randomization，原生 profile 新增
  `body_torque` 与 free-root 线/角速度 interval kick，portable entity profile
  新增 `geom_friction`、`gravity` 与执行器 `kp`/`kd` randomization，组合场景
  保留 `<position>` 执行器简写使 MotrixSim 位置执行器可覆盖增益。

### Fixed / 修复

- The SAC `g1_motion_tracking/motrix` owner resolves `training.task_name` to
  `G1MotionTracking` again instead of the leaf-specific `G1MotionTrackingSAC`
  spelling, which broke env-registry resolution and gave Motrix runs their own
  checkpoint directory namespace.
  SAC `g1_motion_tracking/motrix` owner 的 `training.task_name` 恢复为
  `G1MotionTracking`，不再是该 leaf 特有的 `G1MotionTrackingSAC` 拼写——后者
  会导致 env 注册表解析失败，并让 Motrix 运行使用独立的 checkpoint 目录名。
- The FlashSAC `g1_walk_flat/motrix` and `g1_walk_flat/mjwarp` owners now
  carry the shared `G1WalkResetOwner` tensor reset owner like every other G1
  walk backend, instead of silently falling back to the generic reset path.
  FlashSAC `g1_walk_flat/motrix` 与 `g1_walk_flat/mjwarp` owner 现在与其他 G1
  walk 后端一样携带共享的 `G1WalkResetOwner` 张量 reset owner，不再静默回退到
  通用 reset 路径。

## 1.6.0rc1 (2026-11-20)

### Fixed / 修复

- Device-resident scene body-state packets now retain fixed tensor storage across
  full and selected-reset refreshes. CUDA graphs that capture body-state reads
  therefore replay against current packet values instead of reclaimed tensor
  addresses, fixing intermittent observation corruption during autoreset training
  ([#2642](https://github.com/Motphys/UniLab/issues/2642)).
  Device-resident 场景 body-state packet 在完整刷新和 selected-reset 刷新之间
  现保持固定张量存储。捕获 body-state 读取的 CUDA 图重放时因此读取当前 packet
  值，而非已回收的张量地址，修复 autoreset 训练中的间歇性观测污染
  （[#2642](https://github.com/Motphys/UniLab/issues/2642)）。

### Changed / 变更

- Source checkouts now install the RL training runtime (`tensordict`,
  `rsl-rl-lib`, `tensorboard`, `wandb`) through the default uv dependency
  group `rl` (`unilab[unirl]`), so switching backend extras with
  `uv sync --extra <backend>` no longer uninstalls the training stack —
  adding `--extra unirl` is no longer needed (it stays for pip installs).
  源码 checkout 现在通过默认 uv 依赖组 `rl`（`unilab[unirl]`）安装 RL 训练
  运行时（`tensordict`、`rsl-rl-lib`、`tensorboard`、`wandb`），用
  `uv sync --extra <backend>` 切换后端 extra 不会再卸载训练栈——无需再加
  `--extra unirl`（pip 安装路径仍保留该 extra）。

### Added / 新增

- Built-in reset-mode model-field DR terms now accept a ``ResetSelection``,
  so tasks using them (for example G1 motion tracking with `foot_friction`)
  can enable fixed-shape autoreset (`env.autoreset_cuda_graph`): the masked
  path samples at full width and merges through the packed reset
  transaction instead of the row-index staging. Covered terms: geom
  friction, joint armature, PD gains, rigid-body CoM and encoder bias; the
  value-validity check that the row-index path runs eagerly on the host is
  published as a deferred device verdict on the masked path. New public
  entity tensor-mask write gateways back the model-field terms:
  `Entity.write_geom_friction_tensor_mask`,
  `Entity.write_joint_armature_tensor_mask` and
  `Entity.write_body_ipos_tensor_mask`
  ([#2623](https://github.com/Motphys/UniLab/issues/2623)).
  内置 reset 模式 model-field DR term 现接受 ``ResetSelection``，使用这些
  term 的任务（例如带 `foot_friction` 的 G1 motion tracking）可以开启
  fixed-shape autoreset（`env.autoreset_cuda_graph`）：掩码路径以全宽度采样，
  并通过 packed reset 事务合并，取代行索引暂存。覆盖项：geom friction、
  joint armature、PD gains、刚体质心与 encoder bias；行索引路径在 host 上
  即时执行的值合法性检查在掩码路径上发布为推迟 device verdict。新增公共
  entity 张量掩码写入口支撑这些 model-field term：
  `Entity.write_geom_friction_tensor_mask`、
  `Entity.write_joint_armature_tensor_mask` 与
  `Entity.write_body_ipos_tensor_mask`
  （[#2623](https://github.com/Motphys/UniLab/issues/2623)）。

- The documentation site is now versioned with sphinx-multiversion: the `main`
  track plus the `x.y.0` release of every minor line (v1.0.0, v1.1.0, v1.2.0,
  v1.3.0, v1.4.0, v1.5.0 at time of writing) are published with a
  version switcher in the navigation bar
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  文档站现通过 sphinx-multiversion 版本化：发布 `main` 轨道及每条 minor
  发布线的 `x.y.0` 版本（撰写时为 v1.0.0、v1.1.0、v1.2.0、v1.3.0、
  v1.4.0、v1.5.0），导航栏提供版本切换器
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- New manager terms reference pages tabulate the built-in reward, observation,
  and termination terms
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  新增 manager terms 参考页，以表格列出内置 reward、observation 与
  termination 项（[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- New domain randomization (DR) field configuration reference page documents
  the supported reset randomization fields
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  新增域随机化（DR）字段配置参考页，记录支持的 reset 随机化字段
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- The four algorithm pages (PPO, APPO, SAC, FlashSAC) each gained a
  configuration reference section
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  四个算法页（PPO、APPO、SAC、FlashSAC）各新增配置参考小节
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- New walkthroughs cover onboarding a new robot and writing a custom reward
  term ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  新增"接入新机器人"与"自定义 reward"两篇 walkthrough
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- New training diagnostics page
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  新增训练诊断页（[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- New top-level How-to Guides section groups the walkthroughs and the training
  diagnostics page, and the landing pages gain task-oriented entry cards
  linking to the reference tables
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  新增顶级"How-to 指南"分区，集中收纳各 walkthrough 与训练诊断页；首页新增
  任务导向入口卡片，直达各参考表
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- The FAQ is expanded into a grouped troubleshooting page (install/platform,
  config & CLI, training, backend compatibility, version migration)
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  FAQ 扩写为分组故障查询页（安装与平台 / 配置与 CLI / 训练与调试 /
  后端兼容 / 版本迁移）（[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。

- Restore `BaseActionCfg.preserve_order` (removed in the #2629 YAGNI batch)
  with the upstream mjlab semantics on UniLab's joint action path:
  `Entity.find_joints_by_actuator_names` accepts `preserve_order`, and
  `BaseAction` resolves controlled joints in `actuator_names` order when
  `preserve_order=true` (default `false` keeps the natural entity joint
  order); dict-form `scale`/`offset`/`clip` still resolve by name
  ([#2634](https://github.com/Motphys/UniLab/issues/2634)).
  恢复 `BaseActionCfg.preserve_order`（在 #2629 YAGNI 批次中删除），并在
  UniLab 的 joint action 路径上实现 mjlab 上游语义：
  `Entity.find_joints_by_actuator_names` 接受 `preserve_order` 透传，
  `preserve_order=true` 时 `BaseAction` 按 `actuator_names` 顺序解析受控关节
  （默认 `false` 保持实体自然关节序）；dict 形式的 `scale`/`offset`/`clip`
  仍按名解析
  （[#2634](https://github.com/Motphys/UniLab/issues/2634))。
- Deferred finite validation now names the failing check at the env-level poll
  boundary: termination terms record their entity-state verdicts as named
  fail-closed checks (`termination.<term_name>`), tensor-sensor observation
  terms do the same (`observation.<term_name>`), and the env-level
  `TorchEnv deferred finite validation detected NaN or Inf` error lists the
  latched failure sources (env-internal checks and the failed manager verdicts)
  ([#2634](https://github.com/Motphys/UniLab/issues/2634)).
  延迟有限值校验现在在 env 级 poll 边界点名失败检查：termination term 以
  命名 fail-closed 检查（`termination.<term_name>`）记录 entity state 裁决，
  tensor-sensor observation term 同样处理（`observation.<term_name>`）；
  env 级 `TorchEnv deferred finite validation detected NaN or Inf` 错误信息
  会列出 latched 失败来源（env 内部检查与失败的 manager 裁决）
  （[#2634](https://github.com/Motphys/UniLab/issues/2634))。

### Changed / 变更

- `env.autoreset_cuda_graph` now defaults to `false`, so unconfigured tasks
  keep the selected-row eager lifecycle. Set it explicitly to `true` to opt
  into masked autoreset, fixed-address internal working/reset buffers, and
  reset-segment CUDA graph capture on a supported CUDA backend
  ([#2640](https://github.com/Motphys/UniLab/issues/2640)).
  `env.autoreset_cuda_graph` 默认值改为 `false`，未显式配置的任务保持
  selected-row eager 生命周期。显式设置为 `true` 才会启用 masked autoreset、
  固定地址内部 working/reset buffer，以及受支持 CUDA 后端的 reset 段图捕获
  （[#2640](https://github.com/Motphys/UniLab/issues/2640)）。

- The default and ROCm profiles now pin `unisim-core==2.8.2`; the default
  SuperDex extra uses the same release. The accompanying runtime transition
  moves MuJoCo and MJWarp to the 4.0.1 line, mjbatch to 0.3.1, and MotrixSim
  to 1.0.0; Newton and SuperDex remain on MuJoCo 3.11
  ([#2638](https://github.com/Motphys/UniLab/issues/2638)).
  默认与 ROCm profile 现在均钉定 `unisim-core==2.8.2`，默认 profile 的
  SuperDex extra 也使用同一版本。配套运行时同步升级至 MuJoCo/MJWarp 4.0.1、
  mjbatch 0.3.1 与 MotrixSim 1.0.0；Newton 和 SuperDex 保持 MuJoCo 3.11
  （[#2638](https://github.com/Motphys/UniLab/issues/2638)）。

- `ResetStateTransaction` materializes the full-width device default table
  for each reset randomization field only once and caches it per field
  (invalidated when the packed reset device is redeclared), instead of
  rebuilding it on every `write_randomization_tensor_mask` call
  ([#2623](https://github.com/Motphys/UniLab/issues/2623)).
  `ResetStateTransaction` 现在对每个 reset 随机化字段只物化一次全宽度
  device 默认表并按字段缓存（重声明 packed reset device 时失效），不再在
  每次 `write_randomization_tensor_mask` 调用时重建
  （[#2623](https://github.com/Motphys/UniLab/issues/2623)）。

- Collapse the fixed-shape autoreset switch chain into the single public
  switch `env.autoreset_cuda_graph`: enabling it now implies masked autoreset,
  persistent step buffers and deferred finite validation. The intermediate
  switches (`env.masked_autoreset`, `env.persistent_step_buffers`,
  `env.defer_finite_validation` / `training.defer_finite_validation`),
  `env.published_buffer_depth` and `env.autoreset_graph_warmup` are removed
  from the public config surface (they are derived or internal constants);
  supplying a deleted key fails closed with a clear config error. Behavior of
  the graph capture protocol, `ResetSelection` negotiation and the eager
  fallback path is unchanged
  ([#2617](https://github.com/Motphys/UniLab/issues/2617))。
  收敛 fixed-shape autoreset 开关链为单一公共开关 `env.autoreset_cuda_graph`：
  启用它即隐含 masked autoreset、持久 step buffer 与推迟有限值校验。中间层
  开关（`env.masked_autoreset`、`env.persistent_step_buffers`、
  `env.defer_finite_validation` / `training.defer_finite_validation`）、
  `env.published_buffer_depth` 与 `env.autoreset_graph_warmup` 从公共配置面
  删除（改为内部派生值或常量）；传入已删除的键会以明确的配置错误 fail
  closed。graph 捕获协议、`ResetSelection` 协商与 eager fallback 路径行为
  不变（[#2617](https://github.com/Motphys/UniLab/issues/2617)）。

- Collapse the three deferred finite-validation switches into the single
  env-owned validation strictness concept: `env.finite_validation_mode`
  (`"strict"` or `"deferred"`, default `"deferred"`) together with
  `env.finite_validation_interval`. The env's deferred finite validation, the
  NaN guard defer mode (an attached guard follows the env), and the MJWarp
  backend options are all derived from it (strict keeps the backend's
  immediate per-call operand check; deferred latches its fail-closed checks
  into device verdicts published at the env poll). The removed
  `training.finite_validation_interval` pass-through,
  `training.nan_guard.defer_validation` and the backend switches
  `env.mjwarp_validate_tensor_finite` / `env.mjwarp_defer_tensor_validation`
  fail closed with a clear config error naming the replacement. Judgment
  semantics and the verdict carriers are unchanged
  ([#2618](https://github.com/Motphys/UniLab/issues/2618))。
  收敛三处"推迟有限性校验"开关为 env 持有的单一校验严格度概念：
  `env.finite_validation_mode`（`"strict"` 或 `"deferred"`，默认
  `"deferred"`）与 `env.finite_validation_interval`。env 的推迟有限性校验、
  NaN guard 的 defer 模式（挂载的 guard 跟随 env）与 MJWarp 后端选项均由其
  派生（strict 保持后端逐调用算子检查立即生效；deferred 将 fail-closed 检查
  锁存为设备 verdict，由 env 在轮询边界发布）。删除的
  `training.finite_validation_interval` 透传、`training.nan_guard.defer_validation`
  与后端开关 `env.mjwarp_validate_tensor_finite` /
  `env.mjwarp_defer_tensor_validation` 会以指明替代键的明确配置错误 fail
  closed。判定语义与 verdict 载体不变
  （[#2618](https://github.com/Motphys/UniLab/issues/2618)）。
- High-traffic public interfaces — the Manager protocols in
  `unilab.managers.types`, `TorchEnv`, the reset-state transaction, the MDP
  observation/action/curriculum/ray terms, and the PPO/APPO/SAC/FlashSAC
  config dataclasses — now carry docstrings, and CI enforces an interrogate
  docstring-coverage floor (`fail-under = 40` in `pyproject.toml`)
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  高频公开接口——`unilab.managers.types` 中的 Manager protocol、
  `TorchEnv`、reset-state transaction、MDP
  observation/action/curriculum/ray 项，以及 PPO/APPO/SAC/FlashSAC 配置
  dataclass——现已补齐 docstring；CI 通过 interrogate 强制执行 docstring
  覆盖率门槛（`pyproject.toml` 中 `fail-under = 40`）
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- The default and ROCm profiles now pin `unisim-core==2.7.3`, which removes
  the per-reset host-blocking stream synchronize from MJWarp's device reset
  randomization scatter (unilabsim/unisim#537): under the default deferred
  finite-validation mode the reset hot path no longer drains the Torch stream
  on every reset when backend-owned graphs are off. Paired with the masked DR
  writers in #2630, fixed-shape autoreset is sync-free end to end
  ([#2623](https://github.com/Motphys/UniLab/issues/2623))。
  默认与 ROCm profile 现在均钉定 `unisim-core==2.7.3`：该版本移除了 MJWarp
  设备 reset 随机化 scatter 处每次 reset 阻塞 host 的 stream 同步
  （unilabsim/unisim#537）——在默认的 deferred 有限值校验模式下，关闭
  backend 自有 graph 时 reset 热路径不再每步排空 Torch stream。与 #2630 的
  掩码 DR 写入门配合，fixed-shape autoreset 端到端免同步
  （[#2623](https://github.com/Motphys/UniLab/issues/2623)）。
- `ManagerRng.choice` drops the `replacement` parameter: sampling was always
  with replacement (`replacement=False` raised `NotImplementedError` from the
  API's introduction), and a parameter that can only ever take its default
  misleads callers into discovering the limitation at runtime. The narrower
  signature makes "with replacement only" explicit at the contract level; no
  in-repo or known downstream caller passed the argument
  ([#2624](https://github.com/Motphys/UniLab/issues/2624))。
  `ManagerRng.choice` 删除 `replacement` 参数：采样本就只有有放回一种
  （自该 API 引入起 `replacement=False` 即抛 `NotImplementedError`），一个
  只能取默认值的参数会让调用方直到运行时才撞见这一限制。收窄后的签名在
  契约层面显式表达"仅有放回"；仓库内及已知下游均无调用方传入该参数
  （[#2624](https://github.com/Motphys/UniLab/issues/2624)）。

### Fixed / 修复

- The docs deploy build now builds historical tags prose-only: autodoc can
  only document the installed (current) package, so generating the API
  reference for tags failed on modules removed since those releases.
  文档部署构建对历史 tag 版本改用 prose-only:autodoc 只能反映当前安装的
  代码,为 tag 版本生成 API 参考会因已移除模块而失败。
- Documentation corrections verified by smoke-running the documented commands
  on 1.5.9: training requires the `unirl` extra (install/quick-start/CLI pages
  previously omitted it); run log directories use the registry task name; the
  PPO (rsl-rl) path no longer emits `reward/<term>` keys — per-term rewards are
  published by the off-policy stacks via `info["reward_components"]`
  ([#2584](https://github.com/Motphys/UniLab/pull/2584),
  [#706](https://github.com/Motphys/UniLab/issues/706)).
  文档勘误（在 1.5.9 上烟测文档命令核实）：训练需 `unirl` extra（安装/快速
  上手/CLI 页此前漏写）；run 日志目录使用 registry 任务名；PPO（rsl-rl）
  路径不再发出 `reward/<term>` key——分项 reward 由 off-policy 栈经
  `info["reward_components"]` 发布
  （[#2584](https://github.com/Motphys/UniLab/pull/2584)，
  [#706](https://github.com/Motphys/UniLab/issues/706)）。
- `uni-cumps stop` accepts `--gpus <index-or-uuid>` to stop the unique
  recorded daemon covering one GPU, stop-selection errors name the next
  discovery step (`uni-cumps status`), and the README and training guide
  document the full status → start → train → stop lifecycle including
  orphan-daemon recovery.
  `uni-cumps stop` 新增 `--gpus <index-or-uuid>` 选择器，可停止覆盖指定 GPU
  的唯一已记录 daemon；stop 选择失败的错误信息会指出下一步
  （`uni-cumps status`）；README 与训练指南现在给出
  status → start → train → stop 完整生命周期，包括 orphan daemon 的手动恢复
  路径。
  ([#2610](https://github.com/Motphys/UniLab/issues/2610)).
- `ManagerRng.choice` no longer validates the probability table with eager
  host reads on every call: the per-call `torch.isfinite` / `p < 0` check
  forced a device-to-host synchronization that broke sync-free hot paths
  (fixed-shape autoreset with sync-debug mode, CUDA graph capture). The check
  was redundant — `torch.multinomial` itself raises a clean `RuntimeError` on
  CPU and a device-side assert on CUDA for invalid probabilities — and
  contradicted the repository's deferred finite-validation boundary pattern.
  The method is now sync-free; callers are responsible for passing finite,
  non-negative probabilities with a positive sum, as documented on the method
  ([#2624](https://github.com/Motphys/UniLab/issues/2624)).
  `ManagerRng.choice` 不再在每次调用时用 eager host 读校验概率表：逐调用的
  `torch.isfinite` / `p < 0` 检查强制 device→host 同步，破坏了免同步热路径
  （sync-debug 模式下的 fixed-shape autoreset、CUDA graph 捕获）。该检查本就
  冗余——非法概率下 `torch.multinomial` 自身会在 CPU 抛出清晰的
  `RuntimeError`、在 CUDA 触发 device-side assert——且与仓库"延迟有限值校验边界"
  的模式相矛盾。该方法现在免同步；调用方需自行保证概率有限、非负且和为正，
  方法 docstring 已注明
  （[#2624](https://github.com/Motphys/UniLab/issues/2624)）。
- The tensor sampler now supports the upstream mjlab sampling modes `start`
  (deterministic restart from the clip beginning, no RNG consumed) and
  `uniform` (independent uniform frame sampling per reset row), restoring the
  full upstream `SamplingMode` surface as
  `Literal["start", "uniform", "adaptive", "mixed"]`; `mixed` remains a UniLab
  extension tuned by `sampling_start_ratio`. The crawl-slope WBT example in the
  motion-tracking task guide now writes the deterministic form directly as
  `sampling_mode=start` in both the English and Chinese pages
  ([#2634](https://github.com/Motphys/UniLab/issues/2634),
  [#2629](https://github.com/Motphys/UniLab/issues/2629)).
  tensor sampler 现支持 mjlab 上游的 `start`（确定性从 clip 起点重启，
  不消耗 RNG）与 `uniform`（每个 reset 行独立均匀帧采样）两种模式，
  `SamplingMode` 恢复为上游完整的
  `Literal["start", "uniform", "adaptive", "mixed"]`；`mixed` 仍为由
  `sampling_start_ratio` 调节的 UniLab 自有扩展。motion-tracking 任务指南的
  crawl-slope WBT 示例在中英文页面改用直写的 `sampling_mode=start` 表达确定
  性起点形式
  （[#2634](https://github.com/Motphys/UniLab/issues/2634)，
  [#2629](https://github.com/Motphys/UniLab/issues/2629))。

### Removed / 移除

- Remove the `TorchEnv` two-slot publication ring and the custom-carrier
  protocol (`TorchEnv.register_step_carrier` and `TorchEnvState.carriers`)
  without compatibility aliases. Public `obs`, `reward`, `terminated`, and
  `truncated` outputs are fresh and caller-owned on eager and fixed-shape
  paths, remain unchanged across later steps, and no longer alias internal
  working/reset carriers. `autoreset_cuda_graph` still retains fixed-address
  internal buffers, masked autoreset, and reset-segment graph capture/replay;
  fresh publication happens outside the captured segment
  ([#2640](https://github.com/Motphys/UniLab/issues/2640)).
  删除 `TorchEnv` 两槽 publication ring 与 custom-carrier 协议
  （`TorchEnv.register_step_carrier` 和 `TorchEnvState.carriers`），不留兼容别名。
  eager 与 fixed-shape 路径的公共 `obs`、`reward`、`terminated`、`truncated`
  输出均逐步 fresh 且归调用方所有，后续 step 不再改写，也不与内部
  working/reset carrier 别名。`autoreset_cuda_graph` 仍保留固定地址内部
  buffer、masked autoreset 与 reset 段图捕获/replay；fresh publication 在图外
  执行（[#2640](https://github.com/Motphys/UniLab/issues/2640)）。
- The public reset selector no longer accepts a Python `slice`: the slice
  branch is removed from `resolve_reset_env_ids` / `resolve_reset_mask` /
  `ResetMaskBuffer.resolve` and from the `fill_rows_` / `assign_rows_`
  signatures. Passing a slice now raises `TypeError`; pass explicit row
  indices instead (e.g. `torch.arange(num_envs)[slice]`) or `None` for all
  rows. The remaining forms are `None`, a 1-D integer row-index tensor, and
  the internal `ResetSelection` protocol; no deprecation alias is kept
  ([#2619](https://github.com/Motphys/UniLab/issues/2619)).
  公共 reset 选择器不再接受 Python `slice`：`resolve_reset_env_ids` /
  `resolve_reset_mask` / `ResetMaskBuffer.resolve` 的 slice 分支与
  `fill_rows_` / `assign_rows_` 签名中的 slice 形式均已删除。传入 slice
  现在抛 `TypeError`；请改用显式行索引（如 `torch.arange(num_envs)[slice]`）
  或用 `None` 表示全部行。保留形式为 `None`、一维整数行索引张量与内部
  `ResetSelection` 协议；不留 deprecation 别名
  （[#2619](https://github.com/Motphys/UniLab/issues/2619)）。
- Remove zero-consumer public surface identified by the repo-wide YAGNI scan
  ([#2629](https://github.com/Motphys/UniLab/issues/2629)): the
  `clear_finite_verdict` alias on the observation/action/reward managers,
  `TerminationManager.dones` / `TerminationManager.get_term`,
  `RecorderManager.__contains__` (and the Null variant), `DelayBuffer.set_lags`,
  `apply_cuda_process_sharing_manifest`, `get_hydra_runtime_choice` (and its
  `unilab.training` re-export), `registry.find_available_sim_backend`,
  `MotionLoader.get_clip_indices`, the `VizCfg`/`viz` field on
  `UniformVelocityCommandCfg`, the
  `Sequence[str]` branch of `resolve_checkpoint_file`, the
  `resolve_torch_device_alias` group in `rl.runtime.device`, the ignored
  `num_envs` parameter of `build_actor`, and the silently ignored `algo_name`
  parameter of `EnvConfigAdapter` (its forwarding parameter on
  `build_play_backend_adapter` is removed as well). Owner YAML cleanup: drop
  the never-consumed PPO `algo.experiment_name` / `algo.run_name` and the SAC
  `algo.actor: {}` fake-compat key, plus motion-tracking owner YAML lines that
  only restate dataclass defaults (`sampling_start_ratio`, `joint_position_range`,
  `joint_default_position_range`).
  删除全仓 YAGNI 扫描确认的零消费公共面
  （[#2629](https://github.com/Motphys/UniLab/issues/2629)）：observation /
  action / reward manager 上的 `clear_finite_verdict` 别名、
  `TerminationManager.dones` / `TerminationManager.get_term`、
  `RecorderManager.__contains__`（含 Null 版）、`DelayBuffer.set_lags`、
  `apply_cuda_process_sharing_manifest`、`get_hydra_runtime_choice`（及其
  `unilab.training` re-export）、`registry.find_available_sim_backend`、
  `MotionLoader.get_clip_indices`、`UniformVelocityCommandCfg` 上的
  `VizCfg`/`viz` 字段、
  `resolve_checkpoint_file` 的 `Sequence[str]` 分支、`rl.runtime.device` 中的
  `resolve_torch_device_alias` 整组、`build_actor` 被静默忽略的 `num_envs`
  参数，以及 `EnvConfigAdapter` 被静默忽略的 `algo_name` 参数（其转发参数
  `build_play_backend_adapter.algo_name` 一并移除）。owner YAML 清理：删除
  从未被消费的 PPO `algo.experiment_name` / `algo.run_name` 与 SAC
  `algo.actor: {}` 假兼容键，以及仅重复 dataclass 默认值的 motion-tracking
  owner YAML 行（`sampling_start_ratio`、`joint_position_range`、
  `joint_default_position_range`）。
- Second YAGNI batch from the downstream-ecosystem audit in issue #2629 (all
  previously "maintainer decision" items, now confirmed deletable): the
  `init_velocity_prob` fake knob on `UniformVelocityCommandCfg` (all eight
  owner YAML lines removed; the five downstream repos that still write
  `init_velocity_prob: 0.0` must drop those lines on upgrade, tracked in the
  issue), the never-consumed `action_low` / `action_high` / `joint_names`
  reserved fields on `EnvAlgoCapabilities`, the tensor-migration leftovers
  `motion_tracking/common/tensor_runtime.py`,
  `motion_tracking/common/tensor_state_store.py` (`DeviceStateStore`), and
  `locomotion/go2/tensor_parity.py` (ADR-0011/0012 evidence pointers updated),
  the PPO-owner `algo.resume` / `algo.resume_path` dead keys (the PPO
  entrypoint now fails closed via `reject_removed_ppo_resume_keys`; PPO
  resume stays on `algo.load_run` + `algo.checkpoint`; the off-policy owners
  still own the live keys), the silently dropped `label` argument of
  `TorchEnv.record_finite_validation`, the tests-only debug surface
  (`ManagerBase.get_active_iterable_terms` and its manager implementations,
  `extract_reset_obs`, the `render_play_mode` and
  `run_native_viewer_play_loop` thin wrappers — callers use
  `env.run_playback` directly — and `OnPolicyLogger` with its api_reference
  entry), and the zero-consumer noise cfg `SegmentwiseUniformNoiseCfg`
  (`ConstantNoiseCfg` and `GaussianNoiseCfg` are kept after an mjlab-alignment
  audit: both are live DR primitives in upstream mjlab, unlike the deleted
  segmentwise variant which has no upstream counterpart;
  `UniformNoiseCfg` and the `NoiseModel` extension base also stay).
  issue #2629 下游生态审计复核后的第二批 YAGNI 删除（原"维护者决策"项全部
  转删除）：`UniformVelocityCommandCfg` 的假旋钮 `init_velocity_prob`（8 个
  owner YAML 行同步删除；5 个下游仓库仍需在升级时删掉各自 YAML 中的
  `init_velocity_prob: 0.0`，见 issue 跟踪）；`EnvAlgoCapabilities` 上从未被
  消费的预留字段 `action_low` / `action_high` / `joint_names`；tensor 迁移
  遗留三模块（`motion_tracking/common/tensor_runtime.py`、
  `motion_tracking/common/tensor_state_store.py` 的 `DeviceStateStore`、
  `locomotion/go2/tensor_parity.py`，ADR-0011/0012 证据引用已同步）；PPO
  owner 的死键 `algo.resume` / `algo.resume_path`（PPO 入口经
  `reject_removed_ppo_resume_keys` fail-closed；PPO resume 仍走
  `algo.load_run` + `algo.checkpoint`；off-policy owner 继续拥有活键）；
  `TorchEnv.record_finite_validation` 被静默丢弃的 `label` 参数；仅 tests
  消费的调试面（`ManagerBase.get_active_iterable_terms` 及其各 manager 实现、
  `extract_reset_obs`、`render_play_mode` 与
  `run_native_viewer_play_loop` 薄封装——调用方改为直接使用
  `env.run_playback`——以及 `OnPolicyLogger` 及其 api_reference 条目）；
  零消费的 noise cfg（`SegmentwiseUniformNoiseCfg`；`ConstantNoiseCfg` 与
  `GaussianNoiseCfg` 经 mjlab 对齐审计后保留——两者是 mjlab 上游真实消费的
  DR 原语，而被删的 segmentwise 变体在上游无对应；`UniformNoiseCfg` 与
  `NoiseModel` 扩展基座同样保留）。

## 1.5.11 (2026-11-16)

### Added / 新增

- Opt-in sync-free masked autoreset (`masked_autoreset`), persistent step
  buffers (`persistent_step_buffers`) and CUDA graph capture of the reset segment
  (`autoreset_cuda_graph`) for `TorchEnv` / `ManagerBasedRlEnv`, with the
  fixed-shape `ResetSelection` reset selector. All flags default to `False`. The
  default and ROCm profiles now pin `unisim-core==2.7.2`, which provides the
  MJWarp external graph capture scope.
  `TorchEnv` / `ManagerBasedRlEnv` 新增可选的无同步 masked autoreset
  （`masked_autoreset`）、持久 step buffer（`persistent_step_buffers`）与 reset
  段 CUDA graph 捕获（`autoreset_cuda_graph`），以及固定形状的 `ResetSelection`
  reset 选择器。所有开关默认 `False`。默认与 ROCm profile 现在均钉定
  `unisim-core==2.7.2`，该版本提供 MJWarp 外部 graph 捕获 scope。
  ([#2605](https://github.com/Motphys/UniLab/pull/2605)).

### Fixed / 修复

- `make_manager_based_rl_env` now accepts a task-owned
  `ManagerBasedRlEnv` subclass through the keyword-only `env_cls` argument while
  retaining backend allocation and cleanup semantics. `MotionSampler.step_full`
  resolves the current clip boundary before advancing, so a terminal frame can
  no longer enter the next clip, while preserving stable full-width outputs and
  scratch buffers
  ([#2606](https://github.com/Motphys/UniLab/pull/2606)).
  `make_manager_based_rl_env` 现在可通过 keyword-only 的 `env_cls` 参数注入
  task 自有的 `ManagerBasedRlEnv` 子类，并保留 backend 分配与清理语义。
  `MotionSampler.step_full` 会在推进前解析当前 clip 边界，因此终止帧不会再
  进入下一个 clip，同时保持稳定的全宽输出和 scratch buffer
  （[#2606](https://github.com/Motphys/UniLab/pull/2606)）。
- The RSL-RL VecEnv adapter casts floating tensors during policy-device
  transfer. CPU `float64` observations and rewards now work on Apple MPS, which
  cannot first receive a `float64` tensor, while integer and Boolean tensors
  retain their original dtypes
  ([#2608](https://github.com/Motphys/UniLab/pull/2608)).
  RSL-RL VecEnv adapter 现在在传输到 policy device 的同时转换浮点 tensor。
  CPU `float64` 观测与 reward 现在可用于无法直接接收 `float64` tensor 的
  Apple MPS；integer 与 Boolean tensor 保持原 dtype
  （[#2608](https://github.com/Motphys/UniLab/pull/2608)）。

## 1.5.10 (2026-11-11)

### Changed / 变更

- The default and ROCm profiles now pin `unisim-core==2.7.1`, including the
  Motrix extra in both profiles and the SuperDex extra in the default profile.
  `EnvCfg.mjwarp_validate_tensor_finite` controls MJWarp's backend-side control
  finite check: the default `None` disables the duplicate blocking check under
  deferred environment validation, retains it under eager validation, and an
  explicit boolean overrides either behavior
  ([#2598](https://github.com/Motphys/UniLab/pull/2598)).
  默认与 ROCm profile 现在均钉定 `unisim-core==2.7.1`；两个 profile 均覆盖
  Motrix extra，默认 profile 另覆盖 SuperDex extra。
  `EnvCfg.mjwarp_validate_tensor_finite` 控制 MJWarp backend 侧的 control
  有限值检查：默认 `None` 在 deferred 环境校验下关闭重复的阻塞检查，在 eager
  校验下保留该检查；显式布尔值可覆盖这两种行为
  （[#2598](https://github.com/Motphys/UniLab/pull/2598)）。

### Fixed / 修复

- Deferred finite-validation device latches now reset under
  `torch.inference_mode()`. PPO rollouts that allocate the latches in inference
  mode no longer fail with an in-place inference-tensor update error at polling
  boundaries or during teardown
  ([#2600](https://github.com/Motphys/UniLab/pull/2600)).
  Deferred 有限值校验的 device latch 现在在 `torch.inference_mode()` 下重置。
  PPO rollout 在 inference mode 中分配 latch 后，不再于轮询边界或 teardown
  期间因原地更新 inference tensor 而报错
  （[#2600](https://github.com/Motphys/UniLab/pull/2600)）。
- Ray observations now use the `uniray` caster identity by default. Sim2sim
  contract comparison canonicalizes the previous `uni_ray` spelling to `uniray`,
  so pre-rename checkpoints remain compatible without changing policy I/O;
  substitutions with any other caster still fail closed
  ([#2601](https://github.com/Motphys/UniLab/pull/2601)).
  Ray observation 现在默认使用 `uniray` caster identity。Sim2sim 合同比较会将
  旧的 `uni_ray` 拼写规范化为 `uniray`，使改名前的 checkpoint 在 policy I/O
  不变的情况下保持兼容；替换为任何其他 caster 仍会 fail closed
  （[#2601](https://github.com/Motphys/UniLab/pull/2601)）。

## 1.5.9 (2026-11-06)

### Added / 新增

- `SceneCfg.tracked_body_names` is now an explicit, ordered selective
  body-state request that reaches UniSim's public `tracked_body_names` API
  through the backend owner. MuJoCo and MJWarp consume it, Newton and SuperDex
  retain their native body-state construction, and direct selective requests to
  other backends fail closed. Manager event, reward, termination, and
  observation terms can also declare `tensor_body_pair_contact_names`;
  `EntityScene.compile_tensor_reads` cold-binds the ordered UniSim
  `BodyPairContactBatch` and exposes it through
  `SceneTensorReadPlan.body_pair_contact_view`, refreshing only at reset,
  update, mutation-repack, and state-feedback-substep boundaries. The contact
  path is validated on Newton and MJWarp with UniSim 2.7.0 and performs no
  hot-path host transfer; other backends without the capability fail closed
  ([#2593](https://github.com/Motphys/UniLab/pull/2593),
  [#2594](https://github.com/Motphys/UniLab/pull/2594)).
  `SceneCfg.tracked_body_names` 现在是显式、有序的选择性 body-state 请求，会经
  backend owner 传入 UniSim 公开 `tracked_body_names` API。MuJoCo 与 MJWarp
  消费该请求；Newton 和 SuperDex 保持各自的 native body-state 构造；对其他
  backend 的直接选择性请求 fail closed。Manager 的 event、reward、termination
  与 observation term 也可声明 `tensor_body_pair_contact_names`；
  `EntityScene.compile_tensor_reads` 会在冷路径绑定有序的 UniSim
  `BodyPairContactBatch`，并通过 `SceneTensorReadPlan.body_pair_contact_view`
  暴露，仅在 reset、update、mutation-repack 与 state-feedback-substep 边界刷新。
  该 contact 路径已在 UniSim 2.7.0 上完成 Newton 与 MJWarp 验证，热路径没有
  host transfer；未声明能力的其他 backend fail closed
  （[#2593](https://github.com/Motphys/UniLab/pull/2593)、
  [#2594](https://github.com/Motphys/UniLab/pull/2594)）。
- Task owners can now override `TorchEnv.advance_physics(ctrl)` to drive one
  already-validated control interval through public backend APIs, while the
  outer step lifecycle continues to own rewards, episode counters, and resets.
  PPO interactive playback adds `interactive.sim2sim` (default `true`), so an
  external rsl-rl checkpoint without a UniLab `run_config.json` can explicitly
  set it to `false` to skip sim2sim preflight. Task-owned `play_key_hook`
  receives teleop keys before global bindings, and line debug primitives support
  ray overlays ([#2592](https://github.com/Motphys/UniLab/pull/2592)).
  Task owner 现在可以 override `TorchEnv.advance_physics(ctrl)`，用公开 backend
  API 推进一个已校验的 control interval；外层 step 生命周期继续负责 reward、
  episode counter 与 reset。PPO interactive playback 新增
  `interactive.sim2sim`（默认 `true`），没有 UniLab `run_config.json` 的外部
  rsl-rl checkpoint 可以显式设为 `false` 来跳过 sim2sim preflight。Task 自有的
  `play_key_hook` 会在全局按键绑定之前处理 teleop key，line debug primitive
  则可用于 ray overlay（[#2592](https://github.com/Motphys/UniLab/pull/2592)）。

### Changed / 变更

- The default and ROCm profiles now pin `unisim-core==2.7.0`; this covers the
  Motrix extra in both profiles and the SuperDex extra in the default profile.
  The UniSim release supplies the shared math and MJWarp contact APIs consumed
  by this version ([#2586](https://github.com/Motphys/UniLab/pull/2586),
  [#2593](https://github.com/Motphys/UniLab/pull/2593)).
  默认与 ROCm profile 现在均钉定 `unisim-core==2.7.0`；两个 profile 均覆盖
  Motrix extra，默认 profile 另覆盖 SuperDex extra。该 UniSim 版本提供本版本
  消费的共享数学原语与 MJWarp contact API
  （[#2586](https://github.com/Motphys/UniLab/pull/2586)、
  [#2593](https://github.com/Motphys/UniLab/pull/2593)）。
- UniSim is now the sole owner of rotation and quaternion primitives. UniLab
  consumes them through the thin `unilab.utils.math` re-export: unprefixed names
  are Torch operators, NumPy counterparts use the `np_` prefix, quaternions use
  `wxyz`, Euler angles use XYZ, and batched operands broadcast on their trailing
  dimensions. The local base and motion-tracking rotation implementations are
  removed without aliases ([#2586](https://github.com/Motphys/UniLab/pull/2586)).
  UniSim 现在是 rotation/quaternion 数学原语的唯一 owner。UniLab 通过薄
  `unilab.utils.math` re-export 消费这些原语：无前缀名称是 Torch operator，
  NumPy 对应实现使用 `np_` 前缀；quaternion 使用 `wxyz`，Euler 角使用 XYZ，
  批量操作数按尾部维度广播。本地 base 与 motion-tracking rotation 实现已删除，
  且不保留 alias（[#2586](https://github.com/Motphys/UniLab/pull/2586)）。
- `ManagerBasedRlEnv.defer_finite_validation` now defaults to `true`.
  Environment-side finite and packed-reset checks accumulate on device and
  publish at the configured validation boundary, removing additional per-step
  GPU/CPU synchronization from training hot paths. The base validation interval
  remains 1, while the PPO, APPO, SAC, and FlashSAC owner YAMLs continue using
  32; nonfinite values may therefore surface at the next boundary. Setting
  `defer_finite_validation=false` restores eager fail-closed validation
  ([#2586](https://github.com/Motphys/UniLab/pull/2586)).
  `ManagerBasedRlEnv.defer_finite_validation` 现在默认为 `true`。环境侧有限值
  与 packed-reset 检查在设备端累积，并在配置的 validation 边界发布，从训练热
  路径移除了额外的逐步 GPU/CPU 同步。基础 validation interval 仍为 1，
  PPO、APPO、SAC 与 FlashSAC owner YAML 继续使用 32；因此非有限值可能到下一
  个边界才会暴露。设置 `defer_finite_validation=false` 可恢复 eager fail-closed
  校验（[#2586](https://github.com/Motphys/UniLab/pull/2586)）。
- Contract-less CPU/default and protocol-attribute fallbacks were removed from
  manager, runtime, playback, and visualization call sites. Custom environments
  must provide the declared protocol attributes, so malformed implementations
  fail directly rather than being silently repaired; exception handling is also
  narrowed to expected errors ([#2590](https://github.com/Motphys/UniLab/pull/2590)).
  Manager、runtime、playback 与 visualization 调用点删除了没有合同依据的
  CPU/default 与协议属性 fallback。自定义环境必须提供声明的协议属性；错误实现
  会直接失败，而不是被静默修复。异常处理也收窄到预期错误
  （[#2590](https://github.com/Motphys/UniLab/pull/2590)）。
- The sim2sim `env.actions` comparison now ignores the playback-visualization-only
  fields `log_goal` and `show_rays`. Toggling these overlays is not treated as a
  policy-defining action change, while all other action fields remain strict
  ([#2592](https://github.com/Motphys/UniLab/pull/2592)).
  sim2sim 的 `env.actions` 比较现在会忽略仅用于 playback 可视化的
  `log_goal` 与 `show_rays` 字段。切换这些 overlay 不再被视为改变 policy 定义的
  action 变更，其余 action 字段仍保持严格比较
  （[#2592](https://github.com/Motphys/UniLab/pull/2592)）。

### Fixed / 修复

- State-feedback physics substeps now order the active Torch consumer stream on
  each backend `CompletionToken` before the next action, state read, or control
  write, and gate the final receipt before Manager state update. Missing,
  malformed, or inconsistent receipts fail closed; synchronous backends without
  receipts retain the existing path
  ([#2593](https://github.com/Motphys/UniLab/pull/2593)).
  State-feedback physics substep 现在会在每次 backend `CompletionToken` 上对
  活跃 Torch consumer stream 排序，然后再执行下一个 action、state read 或
  control write，并在 Manager state update 前等待最终 receipt。缺失、格式错误
  或不一致的 receipt 会 fail closed；没有 receipt 的同步 backend 保持既有路径
  （[#2593](https://github.com/Motphys/UniLab/pull/2593)）。
- `mdp.upright` now uses `quat_apply_inverse` and computes projected gravity on
  the environment device. The result is unchanged for the usual `(0, 0, -1)`
  gravity vector, while non-axis-aligned gravity follows the correct quaternion
  inverse ([#2589](https://github.com/Motphys/UniLab/pull/2589),
  [#2585](https://github.com/Motphys/UniLab/issues/2585)).
  `mdp.upright` 现在使用 `quat_apply_inverse`，并在环境设备上计算投影后的
  gravity。对于常见的 `(0, 0, -1)` gravity 向量，结果不变；非坐标轴对齐的
  gravity 则按正确的 quaternion inverse 计算
  （[#2589](https://github.com/Motphys/UniLab/pull/2589)、
  [#2585](https://github.com/Motphys/UniLab/issues/2585)）。

## 1.5.8 (2026-11-05)

### Changed / 变更

- The default and ROCm profiles now pin `unisim-core==2.6.1`; this covers the
  Motrix extra in both profiles and the SuperDex extra in the default profile.
  The UniSim patch release speeds up MJWarp ordered body-pair contact
  publication for sensor sets with at least eight views by aggregating unique
  body pairs on device and reusing cached stable Torch references
  ([UniSim #522](https://github.com/unilabsim/unisim/pull/522)).
  默认与 ROCm profile 现在均钉定 `unisim-core==2.6.1`；两个 profile 均覆盖
  Motrix extra，默认 profile 另覆盖 SuperDex extra。UniSim patch 版本通过
  在 device 上聚合唯一 body pair 并复用缓存的稳定 Torch reference，提升了
  至少八个 view 的 sensor 集合下 MJWarp 有序 body-pair contact 的发布性能
  （[UniSim #522](https://github.com/unilabsim/unisim/pull/522)）。

## 1.5.7 (2026-11-04)

### Changed / 变更

- The default and ROCm profiles now pin `unisim-core==2.6.0`, including the
  Motrix and SuperDex extras, and the Drake extra now pins
  `drake-uni==0.2.0`. The new DrakeUni release adds the typed batch physics
  configuration (`DrakePhysicsConfig`) and the native effective-settings
  readback consumed through `create_backend(..., drake_physics=...)`
  (unilabsim/drake_uni#5).
  默认与 ROCm profile 现在均钉定 `unisim-core==2.6.0`（包括 Motrix 与
  SuperDex extra）,Drake extra 现在钉定 `drake-uni==0.2.0`。新版
  DrakeUni 增加了类型化的批量物理配置（`DrakePhysicsConfig`）与原生生效
  设置回读，可经 `create_backend(..., drake_physics=...)` 使用
  (unilabsim/drake_uni#5)。

## 1.5.6 (2026-11-02)

### Changed / 变更

- The default and ROCm profiles now pin `unisim-core==2.5.0`, including the
  Motrix and SuperDex extras.
  默认与 ROCm profile 现在均钉定 `unisim-core==2.5.0`，包括 Motrix 与
  SuperDex extra。

## 1.5.5 (2026-11-02)

### Changed / 变更

- The default and ROCm profiles now pin `unisim-core==2.4.0`, including the
  Motrix and SuperDex extras.
  默认与 ROCm profile 现在均钉定 `unisim-core==2.4.0`，包括 Motrix 与
  SuperDex extra。

## 1.5.4 (2026-10-31)

### Changed / 变更

- APPO, PPO, SAC, and FlashSAC now accumulate action, control, reward,
  observation, command, and metrics finite-validation verdicts on device and
  poll them every 32 steps by default, avoiding per-step GPU/CPU
  synchronization. NanGuard physics snapshots also default to every 32 steps;
  nonfinite values may therefore be reported at the next validation boundary.
  The documented debug overrides restore immediate per-step validation
  ([#2554](https://github.com/Motphys/UniLab/pull/2554)).
  APPO、PPO、SAC 与 FlashSAC 现在在设备端累积 action、control、reward、
  observation、command 与 metrics 的有限值校验结果，并默认每 32 步轮询一次，
  避免逐步 GPU/CPU 同步。NanGuard 物理状态快照也默认每 32 步采集一次；因此
  非有限值可能到下一个校验边界才会报告。文档中的调试覆盖项可恢复逐步即时
  校验（[#2554](https://github.com/Motphys/UniLab/pull/2554)）。
- The default and ROCm profiles now pin `unisim-core==2.2.5`, including the
  Motrix and SuperDex extras
  ([UniSim #492](https://github.com/unilabsim/unisim/pull/492)).
  默认与 ROCm profile 现在均钉定 `unisim-core==2.2.5`，包括 Motrix 与
  SuperDex extra（[UniSim #492](https://github.com/unilabsim/unisim/pull/492)）。

### Fixed / 修复

- Motrix whole-MJCF rotated-root resets now preserve body-frame generalized
  angular velocity on full, tensor, and selected-row `qvel` reads through
  UniSim 2.2.5; world-frame angular sensors remain unchanged
  ([UniSim #492](https://github.com/unilabsim/unisim/pull/492)).
  通过 UniSim 2.2.5，Motrix whole-MJCF 旋转根节点 reset 现在在完整、tensor 与
  选中行 `qvel` 读回中保持 body-frame 广义角速度；world-frame 角速度传感器
  保持不变（[UniSim #492](https://github.com/unilabsim/unisim/pull/492)）。
- Standalone absolute-path demo checkpoints without `run_config.json` now use
  the explicit no-source-run playback path, and rsl-rl checkpoints load onto
  the selected playback device. This restores `uv run demo dance` on CPU and
  MPS ([#2557](https://github.com/Motphys/UniLab/issues/2557)).
  没有 `run_config.json` 的独立绝对路径 demo checkpoint 现在使用显式的
  no-source-run 回放路径，rsl-rl checkpoint 也会加载到所选回放设备。这恢复了
  CPU 与 MPS 上的 `uv run demo dance`
  （[#2557](https://github.com/Motphys/UniLab/issues/2557)）。
- The macOS teaser now exposes the UniLab package parent to external
  `mxpython` and resolves scene assets in the active uv environment before
  launching the renderer, restoring `uv run demo teaser`
  ([#2555](https://github.com/Motphys/UniLab/issues/2555)).
  macOS teaser 现在会向外部 `mxpython` 暴露 UniLab 包父目录，并在启动渲染器前
  从当前 uv 环境解析场景资产，从而恢复 `uv run demo teaser`
  （[#2555](https://github.com/Motphys/UniLab/issues/2555)）。

## 1.5.3 (2026-10-29)

### Added / 新增

- Manager action terms that require state feedback can now recompute control on
  every physics substep. The Manager refreshes public packed state, reapplies
  the action, and steps the backend once per substep while preserving the
  existing one-control-per-step behavior for feed-forward terms
  ([#2535](https://github.com/Motphys/UniLab/issues/2535)).
  需要 state feedback 的 Manager action term 现在可以在每个 physics substep
  重新计算控制。Manager 会刷新公开 packed state、重新应用 action，并按
  substep 单独推进 backend；feed-forward term 仍保持每步一次控制的既有行为
  （[#2535](https://github.com/Motphys/UniLab/issues/2535)）。

### Changed / 变更

- The public environment contracts moved from `unilab.rl.contracts` to
  `unilab.base.contracts`, and the old namespace is removed. Environment
  construction no longer imports the RL algorithm stack, `unilab.base` can load
  the contracts lazily without UniSim, and training dependencies such as
  TensorBoard, TensorDict, rsl-rl, and W&B are available through the single
  `unirl` extra instead of the base environment install
  ([#2542](https://github.com/Motphys/UniLab/issues/2542)).
  公共 environment contract 从 `unilab.rl.contracts` 移到
  `unilab.base.contracts`，旧命名空间已删除。环境构造不再导入 RL algorithm
  stack；`unilab.base` 可以在不加载 UniSim 的情况下 lazy 加载 contract；
  TensorBoard、TensorDict、rsl-rl 与 W&B 等训练依赖改由单一的 `unirl`
  extra 提供，不再进入基础 environment 安装
  （[#2542](https://github.com/Motphys/UniLab/issues/2542)）。
- Manager reset and interval randomization now consume UniSim's unified
  capability sets instead of negotiating separate host and device planes. The
  default and ROCm profiles pin `unisim-core==2.2.3`, and backend payload and
  device-execution obligations remain fail-closed
  ([#2550](https://github.com/Motphys/UniLab/issues/2550)).
  Manager reset 与 interval randomization 现在消费 UniSim 的统一 capability
  set，不再分别协商 host/device plane。默认与 ROCm profile 均钉定
  `unisim-core==2.2.3`；backend payload 和设备执行义务仍然 fail closed
  （[#2550](https://github.com/Motphys/UniLab/issues/2550)）。
- The unused `options` parameter is removed from
  `ManagerBasedRlEnv.reset()`; passing it now raises the normal Python
  unexpected-keyword `TypeError` without a compatibility layer
  ([#2538](https://github.com/Motphys/UniLab/issues/2538)).
  `ManagerBasedRlEnv.reset()` 删除了未使用的 `options` 参数；传入该参数会按
  Python 常规行为抛出 unexpected-keyword `TypeError`，没有兼容层
  （[#2538](https://github.com/Motphys/UniLab/issues/2538)）。

### Fixed / 修复

- Mapped Entity body selections are now bound to backend body-state rows by
  public body name. Scene-layout body IDs remain model addresses, so packed
  backends may omit the world row without confusing the two address spaces
  ([#2535](https://github.com/Motphys/UniLab/issues/2535)).
  Mapped Entity 的 body 选择现在按公开 body name 绑定到 backend body-state
  row。Scene-layout body ID 继续表示 model 地址，因此 packed backend 可以省略
  world row，而不会混淆两种地址空间
  （[#2535](https://github.com/Motphys/UniLab/issues/2535)）。
- An explicit seed passed to `reset()` is applied before cold-path state
  initialization, so initialization and reset randomization consume the
  requested seed ([#2538](https://github.com/Motphys/UniLab/issues/2538)).
  显式传入 `reset()` 的 seed 现在会在冷路径 state initialization 之前应用，
  initialization 与 reset randomization 都会消费该 seed
  （[#2538](https://github.com/Motphys/UniLab/issues/2538)）。
- Interactive playback now resolves checkpoints and runs sim2sim contract
  preflight before constructing playback environments for rsl-rl, APPO, SAC,
  and FlashSAC sessions
  ([#2539](https://github.com/Motphys/UniLab/issues/2539)).
  Interactive playback 现在会先解析 checkpoint 并执行 sim2sim contract
  preflight，然后再为 rsl-rl、APPO、SAC 与 FlashSAC session 构造 playback
  环境（[#2539](https://github.com/Motphys/UniLab/issues/2539)）。

## 1.5.2 (2026-10-27)

### Added / 新增

- The Manager tensor ray observation now consumes UniSim's full-scene public
  `RayCollisionDescription`, so mesh/hfield materialization no longer requires
  a backend-specific `uni_ray` builder, and entity-local packed pose reads are
  aggregated onto the public full-scene body axis. `RayPatternCfg` supports
  ring, parallel-grid, and pinhole-camera ray patterns; body, yaw-only, and
  world alignment; body or public-site attachment with a local sensor offset;
  `min_distance`; public geom/tag/body/ancestor filters; optional normal and
  hit-point outputs in addition to distance; and reset-boundary per-row geometry
  synchronization. The optional `ray` extra now resolves the published
  `uniray[warp]==0.1.0` distribution in both CUDA and ROCm lockfiles
  ([UniSim #472](https://github.com/unilabsim/unisim/issues/472)).
  Manager tensor ray observation 现在消费 UniSim 公开 full-scene
  `RayCollisionDescription`，mesh/hfield materialization 不再要求 backend-specific
  `uni_ray` builder，并将 entity-local packed pose read 聚合到公开 full-scene body
  轴。`RayPatternCfg` 支持 ring、平行 grid 与 pinhole-camera ray pattern，
  body/yaw-only/world alignment、body/public-site attachment 与本地 sensor
  offset、`min_distance`、公开 geom/tag/body/ancestor filter、可选 normal 与
  hit-point 输出，以及 reset 边界的逐行 geometry 同步。可选 `ray` extra
  在 CUDA 与 ROCm lockfile 中均解析已发布的 `uniray[warp]==0.1.0` 发行版
  （[UniSim #472](https://github.com/unilabsim/unisim/issues/472)）。
  The first facade is a minimal grouped ray sensor, not a camera: intrinsics,
  image projection, noise, history, and scheduling remain application logic.
  Full-scene pose aggregation covers entity-owned bodies plus the identity
  world root; uncovered non-root bodies fail closed. MuJoCo and MJWarp
  fixed-variant collision descriptors now publish per-row geometry through the
  capability added by [UniSim #479](https://github.com/unilabsim/unisim/issues/479);
  Motrix source mesh/hfield scenes follow the UniSim fail-closed boundary.
  The real end-to-end fixture covers
  primitive geometry, static filtering, minimum distance, attachment
  transformation, site attachment, and normals; focused fake-caster tests cover
  grid and pinhole ray geometry, yaw/world alignment, hit-point packing, and
  geometry synchronization; mesh/hfield
  numerical parity is owned by the UniSim and `uni_ray` contract suites.
  首个 facade 是最小 grouped ray sensor，不是 camera：intrinsics、图像投影、
  noise、history 与 scheduling 仍属于应用逻辑。full-scene pose 聚合覆盖
  entity-owned body 与 identity world root；未覆盖的非 root body fail closed。
  MuJoCo 与 MJWarp fixed-variant collision scene 以及 Motrix source
  mesh/hfield scene 遵循 UniSim fail-closed 边界；fixed-variant collision
  descriptor 通过 [UniSim #479](https://github.com/unilabsim/unisim/issues/479)
  新增的能力发布逐行 geometry。真实端到端 fixture 覆盖
  primitive geometry、static filtering、minimum distance、attachment
  transformation、site attachment 与 normal；grid/pinhole ray 几何、yaw/world alignment、hit-point packing 与 geometry synchronization 由 focused fake-caster test 覆盖；mesh/hfield 数值 parity 由 UniSim 与 `uni_ray` contract suite 负责。
- A direct-engine G1 physics-throughput benchmark now covers Genesis
  Metal/AMDGPU/CUDA, optional MJWarp and Newton CUDA, mjbatch CPU, and MotrixSim
  CPU. It shares the stand keyframe and control setup, maps backend-specific
  quaternion and actuator semantics, synchronizes the selected device, and emits
  throughput statistics, JSON, and plots. The tool measures pure physics
  stepping only and does not add a training-runtime or backend-support claim
  ([#2518](https://github.com/Motphys/UniLab/pull/2518)).
  direct-engine G1 physics-throughput benchmark 现在覆盖 Genesis
  Metal/AMDGPU/CUDA、可选 MJWarp 与 Newton CUDA、mjbatch CPU 以及 MotrixSim
  CPU。它共享 stand keyframe 与控制设置，映射 backend 特有的 quaternion 和
  actuator 语义，同步所选设备，并输出吞吐统计、JSON 与图表。该工具只测量纯
  physics stepping，不新增 training-runtime 或 backend 支持承诺
  （[#2518](https://github.com/Motphys/UniLab/pull/2518)）。

### Changed / 变更

- Genesis runtime domain randomization now follows the unified device-resident
  `unisim-core` lifecycle. Manager interval negotiation selects the
  backend-bound device plane, wrench payloads and body IDs enter the interval
  plan on that device, and the packed reset device is declared before cold
  event-term binds. The Genesis G1 walk SAC owner re-enables `pd_gains` with
  the PPO owner because Genesis declares device-plane packed reset `kp`/`kd`;
  host-plane runtime DR, push, velocity-delta, and other undeclared terms
  still fail closed
  ([#2520](https://github.com/Motphys/UniLab/issues/2520)).
  Genesis 运行时域随机化现在遵循 `unisim-core` 统一的 device-resident 生命
  周期。Manager interval 协商选择 backend 绑定的 device plane；wrench payload
  与 body ID 在该设备上进入 interval plan；packed reset 设备会在冷路径
  event-term bind 之前声明。Genesis G1 walk SAC owner 与 PPO owner 一致重新
  启用 `pd_gains`，因为 Genesis 声明了 device-plane packed reset 的
  `kp`/`kd`；host-plane 运行时 DR、push、velocity-delta 以及其他未声明 term
  仍会 fail closed（[#2520](https://github.com/Motphys/UniLab/issues/2520)）。
- The ROCm lock profile now publishes the exact `genesis-world==1.3.3` optional
  extra and resolves its opt-in installation from registry packages. The default
  `make sync-rocm` target still installs only the `mujoco` extra
  ([#2531](https://github.com/Motphys/UniLab/issues/2531)).
  ROCm lock profile 现在发布精确的 `genesis-world==1.3.3` optional extra，并让
  opt-in 安装从 registry package 解析。默认 `make sync-rocm` target 仍然只安装
  `mujoco` extra（[#2531](https://github.com/Motphys/UniLab/issues/2531)）。

### Fixed / 修复

- The CUDA inference IPC ring now uses event synchronization instead of IPC-event
  stream waits on HIP/ROCm. This avoids the ROCm CLR 7.2 emulated-event modulo
  defect that produced `hipErrorInvalidValue` when the 33rd signal-slot event
  was reused, allowing production-shape ROCm Genesis SAC runs to complete. The
  compatibility path is performance-impacting; NVIDIA CUDA continues to use
  stream waits
  ([#2530](https://github.com/Motphys/UniLab/issues/2530)).
  CUDA inference IPC ring 在 HIP/ROCm 上现在使用 event synchronize，而不是
  IPC-event stream wait。这避开了 ROCm CLR 7.2 emulated-event 的 modulo 缺陷；
  该缺陷在第 33 个 signal-slot event 复用时触发 `hipErrorInvalidValue`，修复后
  production-shape ROCm Genesis SAC run 可以正常完成。兼容路径会影响性能；
  NVIDIA CUDA 继续使用 stream wait
  （[#2530](https://github.com/Motphys/UniLab/issues/2530)）。

## 1.5.1 (2026-10-23)

### Added / 新增

- FlashSAC data-parallel learners now capture and replay the whole update
  cycle, including NCCL reductions, by default on supported compiled CUDA
  execution. Runner synchronizer hooks coordinate capture and replay, a
  packed loss-validity sentinel keeps optimizer and target updates rank
  consistent, and DP capture failure fails closed instead of allowing one rank
  to fall back to eager collectives. Set
  `algo.algo_params.dp_whole_cycle_cuda_graph=false` to disable DP capture, or
  `algo.algo_params.use_whole_cycle_cuda_graph=false` to disable capture on all
  ranks. `training.dp_gradient_wire_dtype=bfloat16` additionally opts into
  lossy BF16 communication for sufficiently large FP32 gradient groups; FP32
  remains the default and long-run convergence equivalence has not been
  established
  ([#2499](https://github.com/Motphys/UniLab/pull/2499)).
  FlashSAC 数据并行 learner 在受支持的编译 CUDA 执行路径上，现在默认捕获并回放
  包含 NCCL reduction 的完整 update cycle。Runner synchronizer hook 协调捕获与
  回放；打包的 loss-validity sentinel 保证 optimizer 与 target update 在各 rank
  一致；DP 捕获失败会 fail closed，而不是允许单个 rank 回退到 eager collectives。
  设置 `algo.algo_params.dp_whole_cycle_cuda_graph=false` 可关闭 DP 捕获；
  `algo.algo_params.use_whole_cycle_cuda_graph=false` 可在所有 rank 关闭捕获。
  `training.dp_gradient_wire_dtype=bfloat16` 可额外为足够大的 FP32 gradient
  group 选择有损 BF16 通信；FP32 仍为默认，且尚未证明长时间训练收敛等价
  （[#2499](https://github.com/Motphys/UniLab/pull/2499)）。

### Changed / 变更

- Multi-GPU topology remains explicit and simple: omit
  `CUDA_VISIBLE_DEVICES` for one rank, or provide one entry per selected GPU.
  README now shows minimal two-GPU FlashSAC training and the manually managed
  CUDA MPS flow. An explicit `training.cuda_process_sharing=mps` request
  normalizes numeric GPU entries to host UUIDs before rank derivation and CUDA
  initialization, so the documented per-GPU MPS launch no longer fails on the
  second rank; `uni-cumps env` is reserved for external launchers
  ([#2499](https://github.com/Motphys/UniLab/pull/2499),
  [#2505](https://github.com/Motphys/UniLab/pull/2505)).
  多 GPU 拓扑保持显式且简单：省略 `CUDA_VISIBLE_DEVICES` 使用一个 rank；为每张
  选择的 GPU 提供一个条目则启用对应 rank。README 现在展示最小双卡 FlashSAC
  训练和手动管理的 CUDA MPS 流程。显式 `training.cuda_process_sharing=mps`
  请求会在 rank 派生和 CUDA 初始化前把数字 GPU 条目规范化为主机 UUID，因此
  文档中的 per-GPU MPS 启动不再在第二个 rank 失败；`uni-cumps env` 仅保留给
  外部启动器使用（[#2499](https://github.com/Motphys/UniLab/pull/2499)、
  [#2505](https://github.com/Motphys/UniLab/pull/2505)）。

### Fixed / 修复

- PPO, APPO, SAC, and FlashSAC entrypoints now handle `Ctrl+C` cooperatively:
  runner and collector cleanup finishes, the first interrupt returns shell
  status `130` without a traceback, and a second interrupt forces termination.
  Actual worker and rank failures remain loud
  ([#2503](https://github.com/Motphys/UniLab/pull/2503)).
  PPO、APPO、SAC 与 FlashSAC 入口现在协作处理 `Ctrl+C`：runner 与 collector
  清理完成后，第一次中断以 shell status `130` 退出且不输出 traceback；第二次
  中断强制终止。真实的 worker/rank 失败仍会完整暴露
  （[#2503](https://github.com/Motphys/UniLab/pull/2503)）。
- The off-policy live terminal display now starts at the collector-ready
  handshake, preventing learner compilation, CUDA graph capture, and collector
  startup messages from interleaving with live redraws
  ([#2507](https://github.com/Motphys/UniLab/pull/2507)).
  off-policy live 终端显示现在延迟到 collector-ready handshake，避免 learner
  编译、CUDA graph 捕获和 collector 启动消息与 live 刷新交错
  （[#2507](https://github.com/Motphys/UniLab/pull/2507)）。
- Off-policy runners initialize the learner inference timer on every supported
  device and record the effective `cuda_events` or synchronized wall-clock
  implementation in the runtime manifest. This fixes macOS MPS SAC/FlashSAC
  training failing at the first inference request
  ([#2509](https://github.com/Motphys/UniLab/pull/2509)).
  off-policy runner 会在每个受支持的 learner 设备上初始化推理计时器，并把实际
  使用的 `cuda_events` 或同步 wall-clock 实现记录到 runtime manifest。该修复解决
  macOS MPS SAC/FlashSAC 训练在第一次推理请求时失败的问题
  （[#2509](https://github.com/Motphys/UniLab/pull/2509)）。
- Fused community 13-D root-state and motion-state resets now rotate world-frame
  angular velocity into the generalized free-root/body frame before tensor
  submission, while linear velocity remains world-frame. Rotated roots with
  nonzero angular velocity therefore initialize the intended physical state
  without reintroducing host-boundary work
  ([#2513](https://github.com/Motphys/UniLab/pull/2513)).
  融合 community 13-D root-state 与 motion-state reset 现在会在 tensor 提交前把
  world-frame 角速度旋转到 generalized free-root/body frame，线速度仍保持
  world-frame。带非零角速度的旋转 root 因此能初始化为预期物理状态，且没有重新
  引入 host-boundary 开销（[#2513](https://github.com/Motphys/UniLab/pull/2513)）。

## 1.5.0 (2026-10-22)

### Breaking changes / 破坏性变更

- An explicit `training.collector_tensor_device=cpu` paired with a CUDA
  learner now fails closed on non-ROCm Torch builds: the CPU carrier is no
  longer a CUDA-learner performance path (issue #2479 retest showed throughput
  parity with CUDA carriers plus CUDA MPS). CPU carriers remain legal for CPU
  and torch.mps learners and for ROCm/HIP builds; attribution baselines and
  debug runs opt in via `UNILAB_ALLOW_CUDA_LEARNER_CPU_CARRIER=1`
  ([#2483](https://github.com/Motphys/UniLab/issues/2483), ADR-0019).
  显式 `training.collector_tensor_device=cpu` 与 CUDA learner 的组合在非 ROCm
  Torch 构建上现在 fail closed：CPU 载体不再是 CUDA learner 的性能路径
  （#2479 重测确认其与 CUDA 载体 + CUDA MPS 吞吐持平）。CPU 载体对 CPU /
  torch.mps learner 与 ROCm/HIP 构建仍然合法；归因基线与调试 run 通过
  `UNILAB_ALLOW_CUDA_LEARNER_CPU_CARRIER=1` 显式 opt-in（#2483，ADR-0019）。

- `training.sim_carrier_device` and `training.inference_transport` are removed
  without a compatibility layer; both merge into the single one-dimensional
  collector-tensor residency knob `training.collector_tensor_device`
  (`auto`/`cpu`/`cuda`, default `auto`, following the learner device). The
  off-policy inference transport is now a pure derived fact (`cpu` → host
  ring, `cuda` → CUDA ring). The env owner field is likewise renamed
  `env.sim_carrier_device` → `env.collector_tensor_device`. All removed keys
  fail closed with a migration hint; `run_config.json` records the mapping
  under `device_resolution.collector_tensor`
  ([#2481](https://github.com/Motphys/UniLab/issues/2481)).
  `training.sim_carrier_device` 与 `training.inference_transport` 已删除，
  无兼容层；两者合并为单一一维 collector tensor 驻留旋钮
  `training.collector_tensor_device`（`auto`/`cpu`/`cuda`，默认 `auto`，
  跟随 learner 设备）。off-policy inference transport 变为纯派生事实
  （`cpu` → host ring，`cuda` → CUDA ring）。env owner 字段同步改名
  `env.sim_carrier_device` → `env.collector_tensor_device`。全部已移除键
  带迁移提示 fail closed；`run_config.json` 在
  `device_resolution.collector_tensor` 记录映射（#2481）。

- The public reset contract speaks IsaacLab/mjlab-style `env_ids` row indices
  again: `TorchEnv.reset`, `ManagerBase.reset` and all manager/term reset
  boundaries, `EventManager.apply(mode="reset", env_ids=...)`, reset owners,
  and the recorder pre/post-reset hooks take a one-dimensional integer tensor
  (or `None` for every row). The v1.4 fixed-width bool mask form is removed
  without a compatibility layer: a bool tensor passed positionally now raises
  `TypeError`, mask-form reset event terms (`reset(env, reset_mask, **params)`)
  are no longer detected or dispatched, and the `EventManager.dispatch_reset`
  wrapper is gone — use `apply(mode="reset", env_ids=...)`. The keyword form
  likewise raises `TypeError`; rename the argument to `env_ids` and pass row
  indices
  ([#2460](https://github.com/Motphys/UniLab/issues/2460),
  [#2474](https://github.com/Motphys/UniLab/issues/2474)).
  公共 reset 契约恢复 IsaacLab/mjlab 风格的 `env_ids` 行索引形态：
  `TorchEnv.reset`、`ManagerBase.reset` 及所有 manager/term reset 边界、
  `EventManager.apply(mode="reset", env_ids=...)`、reset owner 与 recorder
  的 pre/post-reset 钩子均接收一维整数张量（`None` 表示全部行）。v1.4 的
  定宽 bool mask 形态已直接移除、无兼容层：位置传参的 bool 张量现在抛
  `TypeError`；mask 形态的 reset 事件项（`reset(env, reset_mask, **params)`）
  不再被检测或派发；`EventManager.dispatch_reset` 包装已删除——请使用
  `apply(mode="reset", env_ids=...)`。关键字形式同样抛 `TypeError`；请将
  参数名改为 `env_ids` 并传行索引（#2460，#2474）。
  迁移步骤与逐类 term 的 before/after 示例见迁移指南
  {doc}`/en/1-getting_started/6-migration_1_4_to_1_5` /
  {doc}`/zh_CN/1-getting_started/6-migration_1_4_to_1_5`。

### Added / 新增

- `training.tf32_matmul` is a new PPO/APPO float32 matmul backend knob:
  `ieee` (default) preserves full-precision FP32, and `tf32` opts into TF32
  tensor-core kernels with an automatic IEEE fallback on MPS/macOS, ROCm/HIP,
  pre-Ampere GPUs (compute capability below 7.0), and CPU. Training
  entrypoints apply the policy before CUDA and learner construction, play
  paths honor it, and the resolved value plus fallback reason are recorded in
  `run_config.json`/`run_summary.json`. The knob is intentionally not exposed
  for SAC-family learners: their bf16-AMP updates already cast the main
  matmuls, and the closed #2477 benchmark measured TF32 as neutral there.
  The main benefit is the FP32 PPO/RSL-RL update path
  ([#2475](https://github.com/Motphys/UniLab/issues/2475)).
  新增 PPO/APPO 的 float32 matmul 后端开关 `training.tf32_matmul`：`ieee`
  （默认）保持全精度 FP32；`tf32` 启用 TF32 tensor-core kernel，并在
  MPS/macOS、ROCm/HIP、pre-Ampere GPU（compute capability < 7.0）与 CPU 上自动
  回退为 IEEE。训练入口会在 CUDA 与 learner 构造前应用该策略，play 路径同样
  生效，解析结果与回退原因写入 `run_config.json`/`run_summary.json`。该键有意
  不暴露给 SAC 家族：其 bf16-AMP 更新已接管主要 matmul，已关闭的 #2477 实测
  TF32 在该路径为噪声级。主要收益在 FP32 的 PPO/RSL-RL 更新路径（#2475）。

- Manager-owned observation history and delay are restored:
  `ObservationTermCfg.history_length > 0` and `delay_*` construct and reset
  again, with the v1.3.4 semantics (oldest-to-newest flattening, first-frame
  and post-reset backfill, noise/clip/scale before history). Partial resets
  backfill the reset rows and peek without advancing other rows' history,
  delay schedule, or lag RNG. `CircularBuffer` and `DelayBuffer` are now
  exported publicly from `unilab.managers` so downstream temporal owners no
  longer import the private `unilab.managers._buffers` package
  ([#2462](https://github.com/Motphys/UniLab/issues/2462)).
  恢复 Manager 持有的观测 history/delay：`ObservationTermCfg.history_length > 0`
  与 `delay_*` 重新可构造、可 reset，语义与 v1.3.4 一致（oldest→newest 展开、
  首帧与 reset 后 backfill、noise/clip/scale 先于 history）。部分 reset 只对
  reset 行做 backfill 并 peek，不推进其他行的 history、delay 日程或 lag RNG。
  `CircularBuffer` 与 `DelayBuffer` 现从 `unilab.managers` 公开导出，下游
  temporal owner 不再需要 import 私有包 `unilab.managers._buffers`（#2462）。

### Changed / 变更

- The internal `env_ids` → bool mask adaptation layer now scatters into
  owner-held reusable buffers (`unilab.base.reset_selectors.ResetMaskBuffer`)
  instead of allocating a fresh `num_envs` bool tensor on every reset/event
  term call: the RL env reset entry, the event/observation/command managers,
  and per-term reset owners each hold their own scratch buffer, so the hot
  reset path no longer pays a per-call allocation. Public contracts are
  unchanged; `reset_env_ids_mask` keeps its allocating form for fixtures and
  external callers
  ([#2461](https://github.com/Motphys/UniLab/issues/2461)).
  内部 `env_ids` → bool mask 适配层改为 scatter 进 owner 持有的可复用
  buffer（`unilab.base.reset_selectors.ResetMaskBuffer`），不再在每次
  reset/event term 调用时新分配 `num_envs` 大小的 bool 张量：RL env reset
  入口、event/observation/command manager 及各 term 的 reset owner 分别持有
  各自的 scratch buffer，热路径上消除了逐次分配。公开契约不变；
  `reset_env_ids_mask` 保留逐次分配形态供 fixture 与外部调用方使用（#2461）。

### Fixed / 修复

- Fixed the mjwarp off-policy collector `Env Step` breakdown hiding
  `Backend Step`: an event-backed asynchronous step's physics wait surfaces at
  the first host read of the step outputs — the update-state termination drain,
  or the autoreset done-mask gate when update_state performs no host read — and
  was misattributed to `Update State` / `Reset Done`. Both windows now roll up
  into `Backend Step` through `TorchEnv._collect_step_core_drain_ms`; total
  `Env Step` accounting is unchanged and synchronous backends keep their
  existing attribution. The off-policy terminal System column also gained a
  `CUDA MPS` indicator (`on` / `ambient` / `off`) driven by the run's
  `cuda_process_sharing` manifest evidence
  ([#2495](https://github.com/Motphys/UniLab/issues/2495)).
  修复 mjwarp off-policy collector `Env Step` 分解缺 `Backend Step` 的问题：
  事件型异步 step 的物理等待发生在 step 输出后的第一个 host 读取处
  （update_state 内 termination drain；若 update_state 无 host 读取则为
  autoreset done-mask 门控），此前被误归入 `Update State` / `Reset Done`。
  两个窗口现在经 `TorchEnv._collect_step_core_drain_ms` 归入 `Backend Step`；
  `Env Step` 总额不变，同步后端归因不变。off-policy 终端 System 列新增
  `CUDA MPS` 指示（`on` / `ambient` / `off`），取值自 run 的
  `cuda_process_sharing` manifest 证据（#2495）。

## 1.4.0 (2026-10-20)

### Breaking changes / 破坏性变更

- Resuming PPO/APPO training now fails closed on pre-patch rsl-rl checkpoints:
  a checkpoint without a valid `unilab_logger_state` — and, for environments
  that publish training state, without a valid versioned
  `unilab_env_training_state` — is rejected with an error naming the minimum
  supported format instead of silently restarting progress from 0. There is no
  compatibility window, offline migration tool, or dual-write path; retrain or
  resume from a checkpoint saved by a supported UniLab version
  ([#2416](https://github.com/Motphys/UniLab/issues/2416)).
  PPO/APPO 续训对 pre-patch rsl-rl checkpoint fail closed：缺少有效
  `unilab_logger_state` 的 checkpoint——对于发布 training state 的环境，还需有效的
  版本化 `unilab_env_training_state`——会被拒绝加载，错误信息说明最低支持格式，
  不再静默地从 0 恢复进度。无兼容窗口、离线迁移工具或 dual-write 路径；请用受支持
  的 UniLab 版本重训，或从该版本保存的 checkpoint 续训（#2416）。

- The sim2sim contract guard no longer warning-skips historical runs: a source
  run whose `run_config.json` is missing, malformed, lacks a mapping
  `contract_snapshot`, or contains keys outside the current contract schema
  fails closed with `CrossBackendIncompatibleError`. The legacy snapshot/config
  key aliases (`env.sampling_mode`, `algo.policy.actor_hidden_dims`,
  `algo.policy.critic_hidden_dims`, `algo.empirical_normalization`) are removed;
  only canonical `contract_snapshot` mappings written by training runs on the
  1.3.5 baseline schema are supported, and this change is not backported to
  1.3.5 patch releases. To reuse an older run, retrain with the current version
  (checkpoint weights are unchanged); `training.sim2sim_strict=false` does not
  bypass the integrity failures
  ([#2416](https://github.com/Motphys/UniLab/issues/2416)).
  Sim2Sim 契约守卫不再对历史 run warning-skip：源 run 的 `run_config.json`
  缺失、损坏、缺少 mapping 形态的 `contract_snapshot`、或含有当前契约 schema
  之外的键时一律 fail closed（抛 `CrossBackendIncompatibleError`）。legacy
  快照/配置键别名（`env.sampling_mode`、`algo.policy.actor_hidden_dims`、
  `algo.policy.critic_hidden_dims`、`algo.empirical_normalization`）已移除；
  仅支持 1.3.5 基线 schema 训练 run 写出的 canonical `contract_snapshot`，
  且本变更不回 port 到 1.3.5 patch release。要复用旧 run 需用当前版本重训
  （checkpoint 权重本身不变）；`training.sim2sim_strict=false` 不能绕过完整性
  失败（#2416）。
- FlashSAC pre-contract checkpoints (a missing or null `actor_semantics`
  entry) are no longer supported: training resume and play loading fail
  closed for every actor, including the built-in actor, with an error that
  states the minimum supported checkpoint format. The only migration path is
  to retrain the policy with a current release; the change is not backported
  to any 1.3.5 patch release
  ([#2416](https://github.com/Motphys/UniLab/issues/2416)).
  FlashSAC pre-contract checkpoint（缺失或为 null 的 `actor_semantics` 条目）
  不再受支持：训练续训与 play 加载对所有 actor（包括内置 actor）一律 fail
  closed，错误信息说明最低支持的 checkpoint 格式。唯一迁移路径是使用当前
  版本重新训练策略；该变更不回 port 到任何 1.3.5 patch release（#2416）。
- The training seed contract no longer falls back to `training.seed`; only the
  algorithm-level `algo.seed` is honored. A config that sets `training.seed`
  without `algo.seed` fails closed with an error pointing to `algo.seed`
  ([#2415](https://github.com/Motphys/UniLab/issues/2415)).
  训练 seed 契约不再 fallback 到 `training.seed`，仅认可算法级
  `algo.seed`。配置了 `training.seed` 但缺少 `algo.seed` 的配置会 fail
  closed，错误信息指向 `algo.seed`（#2415）。
- `render_play_mode()` no longer accepts the ignored `sim_backend` keyword;
  backend routing belongs to `env.run_playback()`. Callers that still pass the
  argument now get a `TypeError`; deleting the argument migrates the call with
  unchanged behavior
  ([#2415](https://github.com/Motphys/UniLab/issues/2415)).
  `render_play_mode()` 不再接受无效的 `sim_backend` 关键字参数；backend 路由
  归属 `env.run_playback()`。仍传该参数的调用方会得到 `TypeError`；删除该
  实参即可完成迁移，行为不变（#2415）。
- Interactive playback no longer supports the non-Hydra `cfg=None` path:
  `create_playback_session()` requires a composed Hydra `DictConfig`, and the
  sim2sim preflight fails closed instead of being silently skipped when the
  config is missing or is not a `DictConfig`
  ([#2415](https://github.com/Motphys/UniLab/issues/2415)).
  交互式回放不再支持非 Hydra 的 `cfg=None` 路径：`create_playback_session()`
  要求组合后的 Hydra `DictConfig`；config 缺失或不是 `DictConfig` 时
  sim2sim preflight fail closed，不再静默跳过（#2415）。
- The Isaac setup scripts accept only `UNISIM_ISAACGYM_HOME` /
  `UNISIM_ISAACSIM_HOME`; the retired `UNILAB_ISAACGYM_HOME` /
  `UNILAB_ISAACSIM_HOME` spellings fail closed with an error naming the current
  variables ([#2415](https://github.com/Motphys/UniLab/issues/2415)).
  Isaac 安装脚本仅接受 `UNISIM_ISAACGYM_HOME` / `UNISIM_ISAACSIM_HOME`；已
  退役的 `UNILAB_ISAACGYM_HOME` / `UNILAB_ISAACSIM_HOME` 拼写会 fail
  closed，错误信息指向当前变量名（#2415）。
- `unilab-pull-assets` no longer accepts the no-op `--verbose` option; passing
  it now fails argument parsing. Output stays compact by default
  ([#2415](https://github.com/Motphys/UniLab/issues/2415)).
  `unilab-pull-assets` 删除 no-op 的 `--verbose` 选项；传入该选项会导致参数
  解析失败。输出默认保持紧凑（#2415）。
- Benchmark tooling drops its legacy compatibility surface: physics benchmarks
  accept only the canonical owner task ids (`go2_joystick_flat`,
  `g1_walk_flat`; env-class names, route forms, and short names are rejected),
  replay placement accepts only `--tasks` (the singular `--task` alias is
  removed), the SAC replay-sampling benchmark's legacy defaults and positional
  sim argument are removed, the IsaacGym/IsaacSim benchmark scripts drop the
  `UNILAB_ISAACGYM_DEPS_ROOT` / `UNILAB_ISAACGYM_MODELS_ROOT` environment
  aliases and machine-local path defaults (unset paths fail closed), and the
  Torch benchmark workloads publish a single `final_observation` carrier
  instead of the dual-written `compat_final_obs` buffer
  ([#2413](https://github.com/Motphys/UniLab/issues/2413)).
  benchmark 工具链删除 legacy 兼容面：physics benchmark 仅接受 canonical
  owner task id（`go2_joystick_flat`、`g1_walk_flat`；env-class 名、路由形式
  与短名一律拒绝）；replay placement 仅接受 `--tasks`（删除单数 `--task`
  别名）；SAC replay sampling benchmark 删除旧默认值与位置参数 sim 解释；
  IsaacGym/IsaacSim benchmark 脚本删除 `UNILAB_ISAACGYM_DEPS_ROOT` /
  `UNILAB_ISAACGYM_MODELS_ROOT` 环境变量别名与机器本地路径默认值（未设置时
  fail closed）；Torch benchmark 工作负载只发布单一 `final_observation`
  载体，不再双写 `compat_final_obs` 缓冲（#2413）。
- `training.collector_tensor_device`, `manager_torch_device`, `env.tensor_runtime`,
  and `env.tensor_runtime_device` are removed. Use `training.sim_carrier_device`
  (routed to `env.sim_carrier_device`) and the resolved learner device for
  tensor-native inference. Removed keys fail closed with migration hints, `cuda`
  no longer maps silently to MPS, and `run_config.json` records configured-to-resolved
  devices. The required `unisim-core` 1.7.25 enum support inventory and runtime
  parity guard are pinned ([#2382](https://github.com/Motphys/UniLab/issues/2382)).
  `training.collector_tensor_device`、`manager_torch_device`、`env.tensor_runtime`
  与 `env.tensor_runtime_device` 已移除。请使用
  `training.sim_carrier_device`（路由到 `env.sim_carrier_device`），并让 tensor-native
  推理跟随已解析 learner 设备。移除键会带迁移提示 fail closed，`cuda` 不再静默映射
  MPS，`run_config.json` 会记录“配置值 → 解析值”设备映射。所需
  `unisim-core` 1.7.25 枚举支持清单与 runtime parity 守卫已固定。
- The former `unilab-rl` distribution (import namespace `uni_rl`) is merged
  into the `unilab` package under `unilab.rl` (contracts / adapters / algos /
  runtime / logging layers), and the release surface converges to the single
  `unilab` distribution. The transitional `uni_rl` extra has been removed:
  legacy `--extra uni_rl` / `pip install unilab[uni_rl]` commands are no longer
  valid, and permanent `import uni_rl` support is not guaranteed. See
  {doc}`/adr/ADR-0016-rl-reintegration-into-unilab-rl` and the
  `uni_rl.*` → `unilab.rl.*` import-path mapping in
  {doc}`/en/3-deployment/3-framework_migration/7-from_unilab_rl`
  ([#2372](https://github.com/Motphys/UniLab/issues/2372)).
  原 `unilab-rl` distribution（import namespace `uni_rl`）并入 `unilab` 包的
  `unilab.rl`（contracts / adapters / algos / runtime / logging 分层），
  发行面收敛为单一 `unilab` distribution。过渡期 `uni_rl` extra 已移除，
  旧 `--extra uni_rl` / `pip install unilab[uni_rl]` 命令不再有效，且不承诺
  永久支持 `import uni_rl`。决策见 ADR-0016，`uni_rl.*` → `unilab.rl.*` 的 import
  路径映射见迁移页
  {doc}`/zh_CN/3-deployment/3-framework_migration/7-from_unilab_rl`（#2372）。
- Removed the collector CUDA-graph public lifecycle and graph-named completion
  contract without aliases or compatibility paths. Runtime code now consumes the
  neutral completion-v2 receipt (`state.info["completion"]`) while eager ordered
  visibility, producer validation, actual-operation waits, backend-owned physics
  graphs, and learner CUDA graphs remain in their owner layers. Each successful
  step publishes its current receipt, and an autoreset step publishes the reset
  boundary receipt that gates its post-reset observation carrier
  ([#2359](https://github.com/Motphys/UniLab/issues/2359),
  [#2358](https://github.com/Motphys/UniLab/issues/2358)).
  移除 collector CUDA graph 的公共 lifecycle 与 graph 命名 completion 契约，
  不保留 alias 或兼容路径。运行时改用中性 completion-v2 receipt
  （`state.info["completion"]`），同时保留 eager 有序可见性、producer 校验、
  按实际操作等待、backend 私有 physics graph 与 learner CUDA graph
  （#2359、#2358）。

### Changed / 变更

- Raised the required `unisim-core` pin to 1.8.2 for the base, Motrix, and
  SuperDex dependency profiles, and removed the issue-local editable UniSim
  source override. The published release supplies the restored packed-reset,
  Isaac semantic-boundary, and Motrix `wxyz` FrameQuat contracts.
  基础、Motrix 与 SuperDex 依赖配置将 `unisim-core` 提升到 1.8.2，并移除
  issue 本地的 editable UniSim source override。已发布版本提供恢复后的
  packed-reset、Isaac 语义边界与 Motrix `wxyz` FrameQuat 契约。
- `training.collector_tensor_device` now defaults to `auto`: MuJoCo
  HOST_BRIDGE training follows the learner device, so a CUDA learner receives
  CUDA Manager/TorchEnv carriers and CUDA inference transport without explicit
  overrides, while CPU and torch.mps (Metal Performance Shaders) learners keep
  the CPU carrier. Explicit `cpu`/`cuda` values are unchanged and win over
  `auto`. Existing MuJoCo configurations that relied on the previous `cpu`
  default with a CUDA learner now allocate one CUDA context per collector
  process on the learner GPU; pin `training.collector_tensor_device=cpu` to
  keep the previous topology
  ([#2365](https://github.com/Motphys/UniLab/issues/2365)).
  `training.collector_tensor_device` 默认值改为 `auto`：MuJoCo HOST_BRIDGE
  训练跟随 learner 设备——CUDA learner 无需显式配置即可获得 CUDA
  Manager/TorchEnv carrier 与 CUDA inference transport，CPU 与 torch.mps
  （Metal Performance Shaders）learner 保持 CPU carrier。显式 `cpu`/`cuda`
  语义不变且优先于 `auto`。原先在 CUDA learner 下依赖 `cpu` 默认值的
  MuJoCo 配置，现在每个 collector 进程会在 learner GPU 上额外占用一个
  CUDA context；如需保持原拓扑，请显式固定
  `training.collector_tensor_device=cpu`（#2365）。

### Fixed / 修复

- Fixed capability-scoped Manager carrier routing for every in-process packed
  `HOST_BRIDGE` backend, not only MuJoCo. Explicit
  `training.sim_carrier_device=cuda` and the default `auto` routing now honor
  the public backend `torch_devices` declaration for Motrix, Drake, and
  SuperDex, while unsupported or unknown device declarations fail closed.
  Physics remains CPU-authoritative; this changes only public Manager carrier
  placement ([#2401](https://github.com/Motphys/UniLab/issues/2401)).
  修复 Manager carrier 路由仅限 MuJoCo 的问题：显式
  `training.sim_carrier_device=cuda` 与默认 `auto` 现在按公开的后端
  `torch_devices` 声明作用于 Motrix、Drake 与 SuperDex 等全部 in-process
  packed `HOST_BRIDGE` 后端；未声明或不受支持的设备会 fail closed。物理仍
  以 CPU 为权威，本修复只改变公共 Manager carrier 放置位置。
- Fixed device-resident Manager sensor staleness and restored SAC
  `g1_walk_flat` policy quality across the newly adapted backends. Every
  compiled derived sensor now crosses its backend boundary on full and
  selected-reset reads; IsaacSim uses a task-wide finite floor with audited
  50 m clone spacing; and IsaacGym clamps position targets to source MJCF joint
  bounds. Full 5000-iteration SAC runs recover Genesis/Newton/IsaacSim/IsaacGym
  rewards and episode lengths comparable with the MuJoCo-family baselines
  ([#2387](https://github.com/Motphys/UniLab/issues/2387)).
  修复 device-resident Manager sensor 停滞问题，并恢复新适配后端在 SAC
  `g1_walk_flat` 上的策略质量。每个 compiled derived sensor 在 full 与
  selected-reset 读取时都会重新跨越 backend 边界；IsaacSim 使用覆盖任务的
  finite floor 并审计 50 m clone 间距；IsaacGym 将 position target clamp 到
  source MJCF joint bound。四条 5000-iteration SAC 完整运行的 reward 与
  episode length 已回到 MuJoCo-family baseline 区间（#2387）。
- Off-policy replay timeout bootstrapping: a transition that returns
  `terminated=True` and `truncated=True` together is a true terminal and no
  longer bootstraps. The collector now writes the timeout-bootstrap
  eligibility mask (`truncated & ~terminated`) into the replay `truncated`
  column while `dones` keeps the `terminated | truncated` lifecycle semantics
  and done rows keep the real terminal observations; SAC/FlashSAC targets are
  unchanged in form and now correct for the overlap case
  ([unilab_rl#29](https://github.com/unilabsim/unilab_rl/issues/29)).
  修复 off-policy replay 的 timeout bootstrap：同一 transition 同时返回
  `terminated=True` 与 `truncated=True` 时是真正的终止，不再 bootstrap。
  collector 现在把 timeout bootstrap 资格掩码（`truncated & ~terminated`）
  写入 replay 的 `truncated` 列；`dones` 保持 `terminated | truncated`
  的生命周期语义，done 行仍携带真实 terminal observation；SAC/FlashSAC 的
  target 公式形式不变，overlap 情形结果修正（unilab_rl#29）。
- Multi-term concatenated observations are again caller-owned: the Manager no
  longer publishes rotating internal output carriers through the default eager
  boundary, so observations retained by a transition consumer remain immutable
  across later steps ([#2362](https://github.com/Motphys/UniLab/issues/2362)).
  多 term 拼接 observation 重新归 caller 所有：Manager 不再通过默认 eager
  boundary 发布轮换的内部 output carrier，因此 transition consumer 保留的
  observation 不会在后续 step 中被改写（#2362）。
- Restored the v1.3.5 `MotionCommand` empty-reset-mask semantics: an empty mask
  consumes no sampler RNG and performs no backend state write or packet ingestion
  ([#2359](https://github.com/Motphys/UniLab/issues/2359)).
  恢复 v1.3.5 的 `MotionCommand` 空 reset mask 语义：空 mask 不消耗 sampler
  RNG，也不写 backend state 或摄取 packet（#2359）。
- Fixed IsaacGym/IsaacSim interactive eval, which failed before the native
  viewer opened: unisim-core 2.0.0 fails closed when an Isaac native
  interactive viewer receives a non-default `camera_kwargs` profile, while
  the eval play path forwards `training.cam_*` to every backend.
  `run_playback_mode` now mirrors the interactive debug-overlay degradation —
  it warns, drops the camera profile, and retries interactive playback;
  record mode still forwards the profile and fails closed on rejection
  ([#2454](https://github.com/Motphys/UniLab/issues/2454)).
  修复 IsaacGym/IsaacSim 交互 eval 在原生 viewer 打开前失败的问题：
  unisim-core 2.0.0 对收到非默认 `camera_kwargs` 的 Isaac 原生交互 viewer
  fail closed，而 eval 播放路径会把 `training.cam_*` 传给所有后端。
  `run_playback_mode` 现在与 interactive debug-overlay 的降级模式一致——
  告警、去掉相机配置并重试交互播放；record 模式仍照常下发相机配置，
  被拒绝时 fail closed（#2454）。

## 1.3.5 (2026-10-13)

### Breaking changes / 破坏性变更

- Completed the production Torch-runtime closeout: UniLab no longer imports,
  compiles, tunes, or requires Numba. The CPU motion command and kernels were
  removed, `cpu_ids` owns only Linux process affinity, and every G1 motion
  owner uses the device-resident `MotionCommandCfg`. Manager, env, and task
  runtime code uses Torch-authoritative carriers and rejects hidden
  Torch↔NumPy conversions; the cold NPZ `MotionLoader` is the only task-runtime
  NumPy leaf, while base owners confine legacy NumPy exchange to explicit
  adapter/reset-host boundaries
  ([#2124](https://github.com/Motphys/UniLab/issues/2124),
  [ADR-0015](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0015-no-numba-and-explicit-numpy-leaf-boundaries.md)).
  Production Numba 实现与依赖已完整移除：UniLab 不再 import、编译、调优或
  依赖 Numba。CPU motion command 与 kernels 已删除，`cpu_ids` 仅保留 Linux
  process affinity 语义，所有 G1 motion owner 均使用 device-resident
  `MotionCommandCfg`。Manager、env 与 task runtime 使用 Torch-authoritative
  carrier，并拒绝隐藏的 Torch↔NumPy 转换；cold NPZ `MotionLoader` 是
  task runtime 唯一 NumPy leaf，base owner 只在显式 adapter/reset-host
  boundary 内消化 legacy NumPy 交换（#2124、ADR-0015）。

- The Manager-Based reset lifecycle now fails closed unless the backend declares
  `packed_reset`. UniLab's NumPy-authoritative reset composer and non-packed
  fallback were removed: reset-mode state, model-field, and mocap writes are
  composed through UniSim's public packed transaction and committed once per
  lifecycle. UniLab no longer calls `SimBackend.set_state_tensor_mask()`;
  mapped-entity tensor commits remain an explicit migration boundary
  ([#2275](https://github.com/Motphys/UniLab/issues/2275),
  [#2280](https://github.com/Motphys/UniLab/issues/2280),
  [#2289](https://github.com/Motphys/UniLab/pull/2289)).
  Manager-Based reset lifecycle 现在要求 backend 声明 `packed_reset`，否则
  fail closed。UniLab 侧 NumPy-authoritative reset composer 与 non-packed
  fallback 已删除：reset-mode 状态、模型字段与 mocap 写入通过 UniSim 公共
  packed transaction 组合，并在每个生命周期恰好提交一次。UniLab 不再调用
  `SimBackend.set_state_tensor_mask()`；mapped-entity tensor 提交仍是显式
  迁移边界（#2275、#2280、#2289）。

- The training seed contract moved from the `unilab.utils.seed` transition shim
  to its owner at `unilab.training.seed`, without a compatibility alias.
  `unilab.training` continues to re-export the owner-facing helpers.
  `algo.seed` now seeds only global Python and Torch RNGs, and random
  interactive playback samples actions with Torch
  ([#2124](https://github.com/Motphys/UniLab/issues/2124),
  [#2283](https://github.com/Motphys/UniLab/issues/2283)).
  训练 seed 契约已从 `unilab.utils.seed` 过渡 shim 迁移到 owner
  `unilab.training.seed`，且不保留兼容 alias。`unilab.training` 继续导出
  owner-facing helper。`algo.seed` 现在只 seed 全局 Python 与 Torch RNG，
  随机 interactive playback 改用 Torch 采样 action（#2124、#2283）。

- Removed the `unilab.utils.rotation` transition shim without a compatibility
  alias. Base-owner host math moved to `unilab.base.rotation`, while motion NPZ
  continuity and angular-velocity conversion now live inside the cold
  `MotionLoader` owner.
  过渡 shim `unilab.utils.rotation` 已移除且不保留兼容 alias。base-owner
  host 数学迁移到 `unilab.base.rotation`；motion NPZ 连续性与角速度转换则
  收进 cold `MotionLoader` owner 内部。

### Added / 新增

- Added backend tensor-runtime diagnostics. `TorchEnv` serializes the
  public backend diagnostics, training records them in
  `runtime_manifest.backend_diagnostics`, and direct PPO runs publish the same
  payload as top-level `backend_diagnostics` in `run_summary.json`; unavailable
  backends and probe failures are recorded explicitly
  ([#2278](https://github.com/Motphys/UniLab/issues/2278),
  [#2298](https://github.com/Motphys/UniLab/pull/2298)).
  新增 backend tensor-runtime diagnostics。`TorchEnv` 会序列化公共
  backend diagnostics，训练将其记录到
  `runtime_manifest.backend_diagnostics`，direct PPO run 会在
  `run_summary.json` 顶层发布同一 payload；backend 不支持或探测失败都会显式
  记录（#2278、#2298）。

### Changed / 变更

- Manager terms and tasks consume semantic, packed tensor state views for
  joint, body, root, contact, height, and sensor data. Legacy NumPy backend
  methods are no longer UniLab runtime APIs, and Entity host exchange is
  confined to the backend adapter boundary
  ([#2276](https://github.com/Motphys/UniLab/issues/2276),
  [#2277](https://github.com/Motphys/UniLab/issues/2277)).
  Manager term 与 task 改为消费 joint、body、root、contact、height 与
  sensor 数据的 semantic packed tensor view。legacy NumPy backend 方法不再是
  UniLab runtime API，Entity host 交换收进 backend adapter 边界
  （#2276、#2277）。

- Selected reset execution replaced dynamically materialized row carriers with
  fixed-width packed masks. Commands, events, metrics, observations,
  terminations, curricula, and task state implement explicit mask-reset
  boundaries, commit only touched rows, and preserve active state elsewhere
  ([#2285](https://github.com/Motphys/UniLab/issues/2285),
  [#2288](https://github.com/Motphys/UniLab/issues/2288)).
  selected reset 执行以 fixed-width packed mask 取代动态物化 row carrier。
  command、event、metric、observation、termination、curriculum 与 task state
  均实现显式 mask-reset 边界，只提交被写入的行，并保留其他行的 active 状态
  （#2285、#2288）。

- UniSim now owns packed reset composition: selected-row device qpos/qvel
  staging, selected-column merges, committed model-field baselines, startup
  baseline promotion, selected mocap staging, and the single public commit
  boundary. The composer is cached per declared device and its baseline
  persists across resets ([#2275](https://github.com/Motphys/UniLab/issues/2275)).
  UniSim 现在拥有 packed reset composition：selected-row device qpos/qvel
  staging、选中列合并、已提交模型字段 baseline、startup baseline 提升、
  selected mocap staging，以及唯一公共提交边界。composer 按声明 device
  缓存，baseline 跨 reset 持久（#2275）。

- Required runtime dependencies moved to `unisim-core>=1.7.17` and
  `unilab-rl==1.4.12`; the default and ROCm dependency profiles are aligned
  ([#2281](https://github.com/Motphys/UniLab/issues/2281),
  [#2299](https://github.com/Motphys/UniLab/pull/2299),
  [#2301](https://github.com/Motphys/UniLab/pull/2301)).
  必需运行时依赖升级为 `unisim-core>=1.7.17` 与 `unilab-rl==1.4.12`；
  default 与 ROCm dependency profile 已对齐（#2281、#2299、#2301）。

### Fixed / 修复

- Fixed MuJoCo reset model-field DR commits through the host bridge, including
  startup randomization baselines
  ([#2122](https://github.com/Motphys/UniLab/issues/2122),
  [#2123](https://github.com/Motphys/UniLab/pull/2123)).
  修复 MuJoCo reset 模型字段 DR 经 host bridge 的提交，包括 startup
  randomization baseline（#2122、#2123）。

- Fixed canonical off-policy packed-reset paths: root and motion payloads are
  normalized to contiguous float32 tensors, owner-subset commands track their
  actual fixed-width write mask while preserving unwritten active rows, and SAC
  MuJoCo PD gains compose as final kp/kd model fields instead of silently
  skipping randomization
  ([#2296](https://github.com/Motphys/UniLab/issues/2296),
  [#2300](https://github.com/Motphys/UniLab/pull/2300)).
  修复典型 off-policy packed-reset 路径：root 与 motion payload 归一化为
  contiguous float32 tensor，owner-subset command 记录实际 fixed-width 写入
  mask 并保留未写入的 active rows，SAC MuJoCo PD gain 以最终 kp/kd 模型字段
  组合，而不是静默跳过随机化（#2296、#2300）。

- Fixed motion NPZ body-column selection by local IDs, CUDA Manager carrier
  placement, and G1 reset-row observation boundaries
  ([#2124](https://github.com/Motphys/UniLab/issues/2124),
  [#2279](https://github.com/Motphys/UniLab/issues/2279),
  [#2303](https://github.com/Motphys/UniLab/issues/2303)).
  修复按 local ID 选择 motion NPZ body column、CUDA Manager carrier placement，
  以及 G1 reset-row observation 边界（#2124、#2279、#2303）。

## 1.3.4 (2026-10-10)

### Breaking changes / 破坏性变更

- The Manager-Based runtime is now tensor-only: `NpEnv` and `NpEnvState` were
  removed, `TorchEnv` is the sole environment lifecycle base, and Manager state,
  observations, rewards, terminations, commands, events, metrics, and recorder
  carriers use Torch tensors. Hot-path step/reset inputs no longer accept
  NumPy arrays or perform hidden host conversion
  ([ADR-0011](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0011-torch-only-manager-based-runtime.md),
  [ADR-0012](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0012-sole-tensor-manager-and-scoped-backends.md)).
  Manager-Based 运行时改为 tensor-only：删除 `NpEnv` / `NpEnvState`，
  `TorchEnv` 成为唯一环境生命周期基类；Manager 的状态、观测、奖励、终止、
  command、event、metric 与 recorder carrier 均使用 Torch tensor。热路径
  step/reset 不再接受 NumPy 输入，也不再做隐藏 host 转换（ADR-0011、
  ADR-0012）。

- Removed the production Numba implementation and dependency: the CPU motion
  command and its kernels were removed, `cpu_ids` now owns only Linux process
  affinity, and all G1 motion owners use the device-resident
  `MotionCommandCfg`. Manager/env runtime packages reject NumPy imports and
  hidden Torch↔NumPy conversions; the cold NPZ MotionLoader remains the only
  task-runtime NumPy leaf, while base owners consume legacy NumPy formats only
  in explicit adapter/reset-host boundaries
  ([#2124](https://github.com/Motphys/UniLab/issues/2124),
  [ADR-0015](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0015-no-numba-and-explicit-numpy-leaf-boundaries.md)).
  移除 production Numba 实现与依赖：删除 CPU motion command 和 kernels，
  `cpu_ids` 仅保留 Linux process affinity 语义，所有 G1 motion owner 均使用
  device-resident `MotionCommandCfg`。Manager/env runtime package 禁止 NumPy
  import 与隐藏 Torch↔NumPy 转换；cold NPZ MotionLoader 仍是 task runtime
  唯一 NumPy leaf，base owner 只在显式 adapter/reset-host boundary 内消化
  legacy NumPy format（#2124、ADR-0015）。

- The training-entry seed contract no longer mutates the legacy global NumPy RNG;
  `algo.seed` seeds global Python and Torch RNGs only. Random interactive
  playback also samples its actions with Torch instead of `np.random.uniform`.
  This removes the last environment-owned global NumPy RNG semantics from
  training (#2124).
  训练入口 seed 契约不再修改 legacy 全局 NumPy RNG；`algo.seed` 只 seed
  全局 Python 与 Torch RNG。随机 interactive playback 也改用 Torch 采样
  action，不再调用 `np.random.uniform`。该变更移除训练中最后一个
  environment-owned 全局 NumPy RNG 语义（#2124）。

- The transition-shim module `unilab.utils.rotation` was removed without a
  compatibility alias. Its base-owner host math moved to
  `unilab.base.rotation`, while motion NPZ continuity and angular-velocity
  conversion now live inside the cold `MotionLoader` owner.
  过渡 shim `unilab.utils.rotation` 已移除且不保留兼容 alias。base-owner
  host 数学迁移到 `unilab.base.rotation`；motion NPZ 连续性与角速度转换则
  收进 cold `MotionLoader` owner 内部。

- Production training now enters through the sole Manager-Based factory and the
  scoped tensor backend set. Retired task owners, the WarpSAC config tree, and
  task-owned direct training environment classes were removed; fused task
  components remain Manager-owned terms rather than alternate environments
  ([#2071](https://github.com/Motphys/UniLab/pull/2071),
  [#2072](https://github.com/Motphys/UniLab/pull/2072),
  [ADR-0012](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0012-sole-tensor-manager-and-scoped-backends.md)).
  生产训练统一进入唯一的 Manager-Based factory 与 scoped tensor backend 集。
  退役 task owner、WarpSAC 配置树和 task-owned direct environment class 均已
  移除；融合任务组件保持为 Manager-owned term，而不是另一套环境类。

- Required runtime dependencies moved to `unisim-core>=1.7.15`,
  `unilab-rl==1.4.11`, and `mjbatch-uni~=0.2.5`; SAC uses the upstream SAC
  learner naming (`algo_log_name=sac`)
  ([#2071](https://github.com/Motphys/UniLab/pull/2071),
  [#2074](https://github.com/Motphys/UniLab/pull/2074),
  [#2112](https://github.com/Motphys/UniLab/pull/2112),
  [#2115](https://github.com/Motphys/UniLab/pull/2115)).
  必需运行时依赖升级为 `unisim-core>=1.7.15`、`unilab-rl==1.4.11`、
  `mjbatch-uni~=0.2.5`；SAC 使用上游 SAC learner 命名
  （`algo_log_name=sac`）。

### Added / 新增

- Added a Manager-owned selected-reset lifecycle: tensor reset rows, an owner
  reset transaction, reset-row observation publication, device-resident reset
  randomization negotiated through `device_reset_randomization`, and
  startup-mode body mass/COM randomization with committed baseline promotion.
  新增 Manager-owned selected-reset 生命周期：tensor reset row、owner reset
  transaction、reset-row observation publication、通过
  `device_reset_randomization` 协商的 device-resident reset DR，以及带已提交
  baseline promotion 的 startup-mode body mass/COM DR。

- Added scene-owned packed tensor reads for entity joint, body, and named
  sensor state; Manager terms consume validated device views, stable aggregate
  views, and backend-declared DEVICE_RESIDENT sensor inventories instead of
  hardcoded backend tables. Missing required device sensors fail closed.
  新增 scene-owned packed tensor read：覆盖 entity joint/body/named sensor
  状态；Manager term 消费经过校验的 device view、稳定 aggregate view 与后端
  声明的 DEVICE_RESIDENT sensor inventory，而不是硬编码后端表。缺失的必需
  device sensor 会 fail closed。

- Added Manager-owned Torch RNG and deterministic seed/reset behavior for
  observation noise, commands, events, impulses, and selected reset. Device
  noise, temporal/delay state, and scalar sensor observation carriers are
  tensor-native.
  新增 Manager-owned Torch RNG，覆盖观测噪声、command、event、impulse 与
  selected reset 的 seed/reset 行为。噪声、temporal/delay 状态和标量 sensor
  observation carrier 均为 tensor-native。

- Added the CUDA MPS single-rank execution-sharing mode and the user-owned
  `uni-cumps` CLI (`status`, `doctor`, `start`, `stop`, `env`). Training
  requests sharing explicitly with `training.cuda_process_sharing=mps` and
  validates a recorded daemon before construction; it never silently starts or
  stops a host service
  ([ADR-0013](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0013-cuda-mps-single-rank-execution-sharing.md),
  [ADR-0014](https://github.com/Motphys/UniLab/blob/main/docs/sphinx/source/adr/ADR-0014-cuda-mps-cli-lifecycle-owner.md),
  [#2065](https://github.com/Motphys/UniLab/pull/2065),
  [#2069](https://github.com/Motphys/UniLab/pull/2069),
  [#2085](https://github.com/Motphys/UniLab/pull/2085)).
  新增 CUDA MPS single-rank execution-sharing 模式与用户拥有的 `uni-cumps`
  CLI（`status` / `doctor` / `start` / `stop` / `env`）。训练必须通过
  `training.cuda_process_sharing=mps` 显式请求，并在构造前校验已记录 daemon；
  训练进程不会隐式启动或停止 host 服务（ADR-0013、ADR-0014）。

- Added tensor-runtime production soak tooling, replay-ingress diagnostics,
  abnormal-shutdown evidence, schema/bounds consumption, tensor NaN guards, and
  the production guide for the scoped G1 Motion Tracking / FlashSAC / MJWarp
  path.
  新增 tensor-runtime 生产 soak 工具、replay-ingress 诊断、异常退出证据、
  schema/bounds 消费、tensor NaN guard，以及 scoped G1 Motion Tracking /
  FlashSAC / MJWarp 路径的生产指南。

- Added opt-in off-policy training resume (`algo.resume=true`), explicit
  playback checkpoint selection, FlashSAC `policy_before_critic`, learner
  whole-cycle CUDA Graph controls, and grouped terminal metrics with bounded
  width tiers.
  新增 opt-in off-policy 训练续训（`algo.resume=true`）、显式 playback
  checkpoint 选择、FlashSAC `policy_before_critic`、learner whole-cycle CUDA
  Graph 控制，以及带宽度分层的分组终端指标。

- Added generic motion-tracking capabilities retained for downstream task
  packages: universal combo rewards, optional motion NPZ torque fields, tensor
  motion sampler/carriers, initialized physical action targets with public
  `tensor_target`, Gaussian-noise clamp, recursive hashable keys for shared
  cross-group observation terms, and MJWarp `set_state_tensor` benchmark
  timings/profile syntax.
  新增供下游任务包复用的 generic motion-tracking 能力：universal combo
  reward、可选 motion NPZ torque 字段、tensor motion sampler/carrier、确定性
  初始化且公开 `tensor_target` 的物理 action target、Gaussian noise clamp、
  跨组共享 observation term 的递归 hashable key，以及 MJWarp
  `set_state_tensor` benchmark timing/profile 语法。

### Changed / 变更

- Reduced Manager host boundaries through packed reads, stable device views,
  fused action/reward/termination/observation/reset kernels, device-side
  samplers and RNG, cached tensor bounds, delayed reward host publication, and
  phase-level update-state/reset timing attribution.
  通过 packed read、稳定 device view、融合 action/reward/termination/
  observation/reset kernel、device-side sampler 与 RNG、缓存 tensor bounds、
  延迟 reward host publication，以及 update-state/reset 的阶段级 timing
  attribution，减少 Manager host boundary。

- MuJoCo remains the canonical HOST_BRIDGE backend. Its default Manager carrier
  stays on CPU even when a learner resolves to CUDA; an indexed CUDA collector
  carrier remains an explicit `training.collector_tensor_device=cuda` request.
  MuJoCo 仍是 canonical HOST_BRIDGE backend。即使 learner 解析到 CUDA，其默认
  Manager carrier 也保持 CPU；indexed CUDA collector carrier 必须显式设置
  `training.collector_tensor_device=cuda`。

- Removed the repository-wide uv version pin and kept lockfile reproducibility;
  CI and Docker use the standard uv installation path.
  移除仓库级 uv 版本限制；依赖可复现性仍由 lockfile 提供，CI 与 Docker 使用
  标准 uv 安装路径。

### Fixed / 修复

- Moved MimicLite/FlashMimic task ownership downstream: UniLab no longer ships
  the three `mjwarp_mimiclite*` owners, task torque-sensor scene, future-window
  observation module, or MimicLite applied-torque term. Generic tensor runtime
  capabilities remain upstream
  ([#2119](https://github.com/Motphys/UniLab/issues/2119),
  [#2120](https://github.com/Motphys/UniLab/pull/2120)).
  MimicLite/FlashMimic 任务所有权迁至下游：UniLab 不再内置三个
  `mjwarp_mimiclite*` owner、任务 torque-sensor 场景、future-window observation
  module 或 MimicLite applied-torque term；generic tensor runtime 能力保留在上游。

- Fixed frozen full-refresh motion references, partial tensor-command probing,
  stale device-resident joint reward state, selected-reset readiness boundaries,
  initial episode counter staggering, reset-row observation scale slicing, and
  device sensor fallback behavior.
  修复 full refresh 中 motion reference 冻结、partial tensor-command probing、
  joint reward 使用 stale device-resident state、selected-reset readiness
  boundary、初始 episode counter 交错、reset-row observation scale 切片，以及
  device sensor fallback 行为。

- Fixed host-bridge Manager Torch device handling, explicit device validation,
  APPO/MJWarp test stability, ONNX export device examples, IsaacSim mapped
  owner cold/dtype/readiness contracts, and Motrix owner restoration.
  修复 host-bridge Manager Torch device 处理、显式设备校验、APPO/MJWarp 测试
  稳定性、ONNX export device 示例、IsaacSim mapped owner 的 cold/dtype/
  readiness 契约，以及 Motrix owner 恢复。

## 1.3.3 (2026-09-27)

### Changed / 变更

- Removed the repository-wide uv version pin: projects no longer require
  `uv==0.12.5`, CI and Docker use the standard uv installation path, and
  dependency reproducibility remains provided by `uv.lock`
  ([#1809](https://github.com/Motphys/UniLab/issues/1809)).
  移除仓库级 uv 版本限制：项目不再要求 `uv==0.12.5`，CI 与 Docker 使用
  标准 uv 安装路径；依赖可复现性仍由 `uv.lock` 提供（#1809）。

### Added / 新增

- Added the WarpSAC off-policy algorithm shipped by unilab-rl 1.4.0: the
  `conf/warpsac` owner config tree with G1 owners for `g1_walk_flat` and
  `g1_motion_tracking` on the MuJoCo and mjwarp backends, the
  `train_warpsac.py` entrypoint, CLI and documentation wiring, and a
  stabilized G1 walk replay profile; explicit WarpSAC playback run selection
  is now honored
  ([#1645](https://github.com/Motphys/UniLab/pull/1645)).
  新增 unilab-rl 1.4.0 提供的 WarpSAC off-policy 算法：`conf/warpsac` owner
  配置树，覆盖 MuJoCo 与 mjwarp 后端的 `g1_walk_flat` 与
  `g1_motion_tracking` G1 owner、`train_warpsac.py` 入口、CLI 与文档接线，
  以及稳定化的 G1 walk 回放 profile；显式指定的 WarpSAC 回放 run 现在会被
  正确遵循（#1645）。

- The viser browser-based viewer is now a required dependency and works on
  every playback-capable backend: `eval --render-mode viser` and
  `training.play_render_mode=viser` route through the shared playback loop
  for mujoco/mjwarp/newton/drake/superdex
  ([#1631](https://github.com/Motphys/UniLab/issues/1631),
  [#1632](https://github.com/Motphys/UniLab/pull/1632),
  [#1638](https://github.com/Motphys/UniLab/pull/1638)), and the Motrix
  backend gained viser rendering through the unisim-core 1.7.6 physics-state
  playback contract (portable entity scenes and audited whole-MJCF scenes)
  plus the 1.7.8 `<worldbody>` merge fix
  ([#1639](https://github.com/Motphys/UniLab/pull/1639)). The `viser.*`
  config group (port, max_envs, display_mode, env_idx) is now available on
  the appo/sac/flashsac configs to match ppo.
  viser 浏览器查看器成为必需依赖，并支持所有具备回放能力的后端：
  `eval --render-mode viser` 与 `training.play_render_mode=viser` 通过共享
  回放循环支持 mujoco/mjwarp/newton/drake/superdex（#1631、#1632、#1638）；
  Motrix 后端借助 unisim-core 1.7.6 的 physics-state 回放契约（portable
  实体场景与经审计的 whole-MJCF 场景）及 1.7.8 的 `<worldbody>` 合并修复
  获得 viser 渲染能力（#1639）。`viser.*` 配置组（port、max_envs、
  display_mode、env_idx）在 appo/sac/flashsac 配置上对齐 ppo 提供。

- Added the IsaacSim PhysX GPU contact buffer knobs
  `isaacsim_gpu_max_rigid_contact_count` and
  `isaacsim_gpu_max_rigid_patch_count` to `EnvCfg`, forwarded with fail-fast
  validation to the UniSim factory and omitted when unset so older
  unisim-core releases fail closed instead of seeing unknown kwargs
  ([#1636](https://github.com/Motphys/UniLab/pull/1636)).
  `EnvCfg` 新增 IsaacSim PhysX GPU 接触缓冲旋钮
  `isaacsim_gpu_max_rigid_contact_count` 与
  `isaacsim_gpu_max_rigid_patch_count`，以 fail-fast 校验转发给 UniSim
  factory；未设置时省略该键，旧版 unisim-core 不会收到未知 kwargs，而是
  fail closed（#1636）。

- Added the `training.log_interval` key (default 1, no behavior change) and
  batched TensorBoard scalar logging for rsl_rl PPO: each iteration's
  `add_scalar` calls become a single event record gated by the interval,
  removing the writer-queue stall on network filesystems
  ([#1646](https://github.com/Motphys/UniLab/issues/1646),
  [#1648](https://github.com/Motphys/UniLab/pull/1648)).
  新增 `training.log_interval` 配置键（默认 1，不改变行为）与 rsl_rl PPO 的
  TensorBoard 标量批量写入：每次迭代的 `add_scalar` 调用合并为单条 event
  record 并按间隔落盘，消除网络文件系统上的写入队列阻塞（#1646、#1648）。

- Documented and tested the Motrix `cpu_ids` worker-affinity wiring, and
  added a durable A/B microbenchmark for the fused body-state read (fused
  packed read 5.7x, caller-owned-out copy 11.7x over the legacy cache-based
  copy at 8192 envs x 14 tracked bodies; end-to-end Motrix runs show no
  regression, so the single fused path is kept)
  ([#962](https://github.com/Motphys/UniLab/issues/962),
  [#1308](https://github.com/Motphys/UniLab/issues/1308),
  [#1634](https://github.com/Motphys/UniLab/pull/1634),
  [#1635](https://github.com/Motphys/UniLab/pull/1635)).
  记录并测试 Motrix `cpu_ids` worker 亲和性接线，并为 fused body-state
  读取新增持久化 A/B 微基准（8192 envs x 14 tracked bodies 下 fused
  packed read 快 5.7 倍、caller-owned-out copy 快 11.7 倍；端到端 Motrix
  运行无回归，保留单一 fused 路径）（#962、#1308、#1634、#1635）。

### Changed / 变更

- Raised the base UniSim requirement to `unisim-core>=1.7.8` and mjbatch-uni
  to `~=0.2.4`. Interactive rendering now consumes the unisim 1.7.5
  physics-state playback contract through
  `unilab.visualization.playback_state`: snapshots split through the
  physics-state layout contract instead of hardcoded
  `mjSTATE_FULLPHYSICS` sizes, mocap geometry replays through
  `get_playback_mocap_state`, and playback entrypoints precheck
  `supports_physics_state_playback` and fail closed with a targeted message
  ([#1637](https://github.com/Motphys/UniLab/pull/1637),
  [#1639](https://github.com/Motphys/UniLab/pull/1639)).
  基础 UniSim 依赖提升到 `unisim-core>=1.7.8`，mjbatch-uni 提升到
  `~=0.2.4`。交互式渲染通过 `unilab.visualization.playback_state` 消费
  unisim 1.7.5 的 physics-state 回放契约：快照按 physics-state 布局契约
  拆分，不再硬编码 `mjSTATE_FULLPHYSICS` 尺寸；mocap 几何通过
  `get_playback_mocap_state` 回放；回放入口预检
  `supports_physics_state_playback` 并以明确信息 fail closed
  （#1637、#1639）。

- Bumped the optional `uni_rl` extra and dev environment from unilab-rl
  1.3.2 to 1.4.3: 1.4.0 delivers WarpSAC, off-policy metric consumers
  migrated to the 1.4.1 canonical metric schema, the off-policy
  inference request timeout config was removed, and 1.4.3 stops the
  spurious "Learner stopped before inference tick" collector crash after
  normal off-policy training completion
  ([#1640](https://github.com/Motphys/UniLab/pull/1640),
  [#1643](https://github.com/Motphys/UniLab/pull/1643),
  [#1645](https://github.com/Motphys/UniLab/pull/1645),
  [#1655](https://github.com/Motphys/UniLab/pull/1655),
  [#1658](https://github.com/Motphys/UniLab/pull/1658),
  [#1659](https://github.com/Motphys/UniLab/pull/1659),
  [#1662](https://github.com/Motphys/UniLab/pull/1662)).
  可选 `uni_rl` extra 与 dev 环境的 unilab-rl 从 1.3.2 升级到 1.4.3：1.4.0
  提供 WarpSAC；off-policy 指标消费方迁移到 1.4.1 的规范指标 schema；移除
  off-policy 推理请求超时配置；1.4.3 修复了 off-policy 训练正常结束后
  collector 误报 "Learner stopped before inference tick" 崩溃的问题
  （#1640、#1643、#1645、#1655、#1658、#1659、#1662）。

- Bumped torch to 2.14 and unified the CUDA wheels on cu130 on Linux and
  Windows; measured on Apple Silicon, FlashSAC end-to-end throughput
  improves by 35%
  ([#1647](https://github.com/Motphys/UniLab/pull/1647)). ONNX policy
  export now defaults to opset 18, matching the onnxscript function
  library torch 2.14's dynamo exporter emits
  ([#1654](https://github.com/Motphys/UniLab/issues/1654),
  [#1656](https://github.com/Motphys/UniLab/pull/1656)).
  torch 升级到 2.14，Linux 与 Windows 的 CUDA wheel 统一到 cu130；Apple
  Silicon 上实测 FlashSAC 端到端吞吐提升 35%（#1647）。ONNX 策略导出默认
  opset 调整为 18，与 torch 2.14 dynamo 导出器生成的 onnxscript 函数库
  匹配（#1654、#1656）。

- Enabled full-objective compile for FlashSAC
  ([#1641](https://github.com/Motphys/UniLab/pull/1641)), and pinned uv to
  0.12.5 across the project, CI, and Docker
  ([#1657](https://github.com/Motphys/UniLab/pull/1657)).
  FlashSAC 启用 full-objective compile（#1641）；uv 在工程、CI 与 Docker
  中统一固定到 0.12.5（#1657）。

### Fixed / 修复

- The motion CSV loader preserves headerless frames
  ([#1653](https://github.com/Motphys/UniLab/pull/1653)).
  动作 CSV 加载器保留无表头的帧（#1653）。

- macOS MuJoCo interactive eval now runs through mjpython (Cocoa main
  thread), and playback exits directly afterward to avoid the
  free-threaded CPython 3.13 interpreter-finalization deadlock
  ([#1629](https://github.com/Motphys/UniLab/issues/1629),
  [#1630](https://github.com/Motphys/UniLab/pull/1630)).
  macOS 上 MuJoCo 交互式 eval 改经 mjpython 运行（Cocoa 主线程），回放
  结束后直接退出，避免 free-threaded CPython 3.13 解释器收尾死锁
  （#1629、#1630）。

- The viser viewer batches scene updates and shuts down cleanly on Ctrl-C
  ([#1633](https://github.com/Motphys/UniLab/pull/1633)).
  viser 查看器批量提交场景更新，并在 Ctrl-C 时干净退出（#1633）。

- Play artifact failures are decoupled: ONNX export and video rendering run
  under a shared nonfatal guard across the off-policy, APPO, and rsl-rl
  play paths, so one artifact failure no longer blocks the other
  ([#1654](https://github.com/Motphys/UniLab/issues/1654),
  [#1656](https://github.com/Motphys/UniLab/pull/1656)).
  回放产物失败解耦：ONNX 导出与视频渲染在 off-policy、APPO 与 rsl-rl
  回放路径上统一走非致命保护，单个产物失败不再阻塞另一个
  （#1654、#1656）。

- Restored the ROCm runtime dependencies and covered SAC cold-start
  inference compilation
  ([#1650](https://github.com/Motphys/UniLab/pull/1650)); the CI test job
  no longer rolls git-tracked robot scene XMLs back to the cached snapshot
  revision after restoring the asset cache
  ([#1639](https://github.com/Motphys/UniLab/pull/1639)).
  恢复 ROCm 运行时依赖，并覆盖 SAC 冷启动推理编译（#1650）；CI 测试任务
  恢复资产缓存后不再将 git 跟踪的机器人场景 XML 回滚到缓存快照版本
  （#1639）。

## 1.3.2 (2026-09-22)

### Breaking changes / 破坏性变更

- Removed the TD3 algorithm: the `conf/td3` owner config tree, the
  `train_td3.py` entrypoint, the TD3 structured configs, and the TD3 dispatch
  branches in training, playback, and the CLI
  ([#1625](https://github.com/Motphys/UniLab/pull/1625)). The optional
  `unilab-rl` dependency moves to 1.3.2, the release that removed
  `uni_rl.algos.fast_td3`. Use SAC or FlashSAC for off-policy training.
  移除 TD3 算法：`conf/td3` owner 配置树、`train_td3.py` 入口、TD3 结构化
  配置以及训练、回放与 CLI 中的 TD3 分发分支（#1625）。可选 `unilab-rl`
  依赖升级到移除了 `uni_rl.algos.fast_td3` 的 1.3.2 版本。off-policy 训练
  请改用 SAC 或 FlashSAC。

### Added / 新增

- Added SAC owners for `g1_motion_tracking` on the Genesis, IsaacGym, Newton,
  and IsaacSim backends, with per-backend domain-randomization splits narrowed
  to each backend's declared capability set
  ([#1618](https://github.com/Motphys/UniLab/pull/1618),
  [#1619](https://github.com/Motphys/UniLab/pull/1619)).
  为 `g1_motion_tracking` 新增 Genesis、IsaacGym、Newton、IsaacSim 后端的
  SAC owner，并按后端拆分域随机化，收窄到各后端声明的 capability 集合
  （#1618、#1619）。

- Added IsaacSim PhysX solver knobs to `EnvCfg`
  (`isaacsim_solver_position_iteration_count`,
  `isaacsim_solver_velocity_iteration_count`,
  `isaacsim_bounce_threshold_velocity`, `isaacsim_contact_offset`,
  `isaacsim_rest_offset`, `isaacsim_max_depenetration_velocity`), forwarded
  by `env_backend_kwargs` to the bounded, readback-validated solver
  configuration UniSim 1.7.x exposes on the IsaacSim backend; `None` keeps
  the PhysX scene defaults
  ([#1617](https://github.com/Motphys/UniLab/issues/1617)).
  `EnvCfg` 新增 IsaacSim PhysX 求解器旋钮
  （`isaacsim_solver_position_iteration_count`、
  `isaacsim_solver_velocity_iteration_count`、
  `isaacsim_bounce_threshold_velocity`、`isaacsim_contact_offset`、
  `isaacsim_rest_offset`、`isaacsim_max_depenetration_velocity`），由
  `env_backend_kwargs` 转发至 UniSim 1.7.x 在 IsaacSim 后端暴露的有界、
  带读回验证的求解器配置；`None` 保持 PhysX 场景默认值
  ([#1617](https://github.com/Motphys/UniLab/issues/1617)）。

### Changed / 变更

- PPO now drives upstream `rsl-rl-lib` directly through the UniLab-owned
  VecEnv adapter and distributed helpers; `uni_rl` (the `unilab-rl` package)
  is an optional extra needed only for APPO, off-policy algorithms, and
  multi-GPU data-parallel PPO launches
  ([#1621](https://github.com/Motphys/UniLab/issues/1621),
  [#1622](https://github.com/Motphys/UniLab/pull/1622)). Single-process PPO
  training and playback work without `uni_rl` installed.
  PPO 改为通过 UniLab 自己的 VecEnv adapter 与分布式 helper 直接驱动上游
  `rsl-rl-lib`；`uni_rl`（`unilab-rl` 包）变为可选 extra，仅 APPO、
  off-policy 算法与多卡数据并行 PPO 启动需要（#1621、#1622）。单进程 PPO
  训练与回放不再依赖 `uni_rl`。

- Raised the base UniSim requirement to `unisim-core>=1.7.4` and pinned
  `unilab-rl==1.3.2` for the optional `uni_rl` extra and the dev environment;
  the MuJoCo backend uses the exact tracked-body-state path from the executor.
  基础 UniSim 依赖提升到 `unisim-core>=1.7.4`，可选 `uni_rl` extra 与 dev
  环境固定 `unilab-rl==1.3.2`；MuJoCo 后端改用执行器的精确
  tracked-body-state 路径。

## 1.3.1 (2026-09-20)

### Added / 新增

- Add the M2 entity consumer: typed physical sources/variants, explicit logical-to-physical binding, selected entity reset transactions and per-variant state/control defaults. A registered primitive task validates the same pickleable EnvFactory with MuJoCo and IsaacSim. Standard and ROCm dependency profiles require the released `unisim-core>=1.5.0` package, without a Git source override. Regression tests use the unified worker and construct the nonfirst-root fixture through the public factory.
  新增 M2 实体消费层：物理源/variant 类型化、显式逻辑到物理绑定、局部实体 reset 事务和逐 variant 状态/控制默认值。注册 primitive task 验证同一可 pickle EnvFactory 在 MuJoCo/IsaacSim 的行为。标准与 ROCm 依赖配置要求已发布的 `unisim-core>=1.5.0` 包，不使用 Git source 覆盖。回归测试使用统一 worker，并通过公共 factory 构造非首 free root 场景。
- Remove quadratic selected-row lookup and unused full-batch snapshots from entity reset staging. Reject mapped logical roots that point at descendant bodies, keeping reads, defaults and writes aligned. A bounded A/B script records separate row-index and sparse-field effects without claiming simulation throughput.
  删除实体 reset 暂存中的平方级行查找和无用全批状态快照。拒绝指向后代 body 的逻辑 root 绑定，使读取、默认值和写入保持一致。限定规模的 A/B 脚本分别记录行索引与稀疏字段的影响，不宣称仿真吞吐提升。

- Added IsaacGym fixed-variant protocol and real-runtime coverage. The
  deterministic worker mock validates and echoes the construction-time variant
  assignment, while the external Preview-4 slow lane realizes per-env actor
  asset selection and per-variant keyframes; public layout drift fails closed.
  IsaacGym fixed variants and the still-pending 600-variant support decision
  are documented on the backend page.
  新增 IsaacGym fixed-variant 协议层与真实 runtime 覆盖。确定性 worker mock
  校验并回显 construction-time variant assignment；外部 Preview 4 slow lane
  验证逐环境 actor 资产选择与逐变体 keyframe；公共布局漂移 fail closed。
  IsaacGym fixed variants 及仍待决策的 600 变体支持边界已写入后端文档。
- Added the IsaacGym fixed-variant scale benchmark. Each variant count runs in
  a fresh child process and records source generation, construction time,
  live worker RSS, and control/physics/env-step rates; results are written as
  a versioned JSON artifact for the #1579 support decision.
  新增 IsaacGym fixed-variant 规模 benchmark。每个 variant 数在独立子进程中
  运行，记录源生成、构造时间、worker 实时 RSS 与 control/physics/env-step
  速率，并输出版本化 JSON artifact 供 #1579 support 决策使用。

### Changed / 变更

- Moved the Motrix runtime pin into UniSim. The `motrix` extra now resolves
  `unisim-core[motrix]>=1.7.3` instead of pinning `motrixsim-core==0.8.2`
  directly, so the consumed Motrix runtime always matches the version the
  `unisim.backend.motrix` adapter is tested against (currently
  motrixsim-core 0.10.1).
  将 Motrix runtime 的版本固定移入 UniSim。`motrix` extra 现在解析
  `unisim-core[motrix]>=1.7.3`，不再直接固定 `motrixsim-core==0.8.2`，
  使消费的 Motrix runtime 始终与 `unisim.backend.motrix` 适配层的测试
  版本一致（当前为 motrixsim-core 0.10.1）。

- Raised the base and optional SuperDex UniSim requirements to
  `unisim-core>=1.7.3`. The released package adds IsaacSim mapped-scene
  per-body net contact force/found sensors, bounded PhysX solver
  configuration, per-entity self-collision and mapped reset domain
  randomization, plus IsaacGym mapped-scene reset randomization and interval
  body wrenches (UniSim #248/#249/#251/#255).
  将基础与可选 SuperDex 的 UniSim 依赖提升到 `unisim-core>=1.7.3`。已发布
  包新增 IsaacSim mapped scene 的逐 body 净接触力/found 传感器、有界
  PhysX solver 配置、逐实体 self-collision 与 mapped reset 域随机化，以及
  IsaacGym mapped scene 的 reset 域随机化和 interval body 力矩
  （UniSim #248/#249/#251/#255）。

- Raised the base and optional SuperDex UniSim requirements to
  `unisim-core>=1.7.2`. The released package adds the SuperDex portable-scene
  physical-root integration, including physical kinematic roots, portable
  collision-disabled mirrors and scoped selected-control reset restoration
  (UniSim #154).
  将基础与可选 SuperDex 的 UniSim 依赖提升到 `unisim-core>=1.7.2`。已发布
  包新增 SuperDex portable scene 的物理 root 集成，包括物理 kinematic root、
  portable collision-disabled mirror 和限定范围的 selected-control reset
  恢复（UniSim #154）。
- Raised the base and optional SuperDex UniSim requirements to
  `unisim-core>=1.7.1`. The released packages contain portable MJCF profile
  v1 and the IsaacSim worker dependency-isolation fix, so consumer acceptance
  no longer uses the provisional local-checkout skip and validates the
  robot/object/table/mirror fixture from PyPI dependencies (#1609; UniSim
  #154/#155).
  将基础与可选 SuperDex 的 UniSim 依赖提升到 `unisim-core>=1.7.1`。已发布
  包包含 portable MJCF profile v1 与 IsaacSim worker 依赖隔离修复，因此
  消费验收不再使用临时本地 checkout skip，并基于 PyPI 依赖验证
  robot/object/table/mirror fixture（#1609；UniSim #154/#155）。
- Raised the base UniSim requirement to `unisim-core>=1.4.1` to consume the
  published IsaacGym fixed-variant adapter. The optional `superdex` extra's
  own `>=1.4.0` constraint is unchanged: the base requirement already forces
  every installed profile to 1.4.1 or newer, and SuperDex has no 1.4.1-specific
  dependency change. The UniLab package version is unchanged.
  将基础 UniSim 依赖提升到 `unisim-core>=1.4.1`，以消费已发布的 IsaacGym
  fixed-variant adapter。可选 `superdex` extra 自身的 `>=1.4.0` 约束保持不变：
  基础依赖已经强制所有安装 profile 使用 1.4.1 或更新版本，且 SuperDex 在
  1.4.1 中没有专属依赖变化。UniLab 包版本保持不变。

## 1.3.0 (2026-09-14)

### Breaking changes / 破坏性变更

- The MuJoCo physics executor now uses the published `mjbatch-uni~=0.2.0`
  package instead of `mujoco-uni-runtime`/`mujoco_uni`
  ([#1552](https://github.com/Motphys/UniLab/issues/1552),
  [#1553](https://github.com/Motphys/UniLab/issues/1553)). The `mujoco`
  extra is aligned with MuJoCo 3.11 and checks for the `mjbatch` module at
  runtime. Chunk/forward-sizing knobs and the old Makefile bootstrap targets
  were removed because scheduling now belongs to `mjbatch`. Numerical
  equivalence with the previous executor is not guaranteed; the accepted Go2
  drift is recorded by the #1554 baseline. The backend remains Linux/macOS
  only because `mjbatch` has no Windows wheels.
  MuJoCo 物理执行器改用已发布的 `mjbatch-uni~=0.2.0`，不再使用
  `mujoco-uni-runtime`/`mujoco_uni`（#1552、#1553）。`mujoco` extra 对齐
  MuJoCo 3.11，并在运行时检查 `mjbatch` 模块。chunk/forward 调整项和旧
  Makefile 引导目标已删除，调度改由 `mjbatch` 负责。不保证与旧执行器数值
  等价；可接受的 Go2 漂移由 #1554 基线记录。由于 `mjbatch` 没有 Windows
  wheel，该后端仍仅支持 Linux/macOS。

- The legacy UniLab DomainRandomization provider protocol is removed
  ([#1563](https://github.com/Motphys/UniLab/issues/1563),
  [#1567](https://github.com/Motphys/UniLab/issues/1567)). Fixed model identity
  is now construction-time state; reset and interval randomization use
  backend-owned event terms, `ResetStateTransaction`, and the public UniSim
  plan contract. The `unilab.dr` namespace and provider-side compatibility
  surface are gone.
  移除 UniLab 旧版 DomainRandomization provider 协议（#1563、#1567）。固定
  模型身份改为 construction-time 状态；reset 与 interval 随机化使用后端拥有的
  event term、`ResetStateTransaction` 和公开 UniSim plan contract。
  `unilab.dr` namespace 与 provider 侧兼容面已删除。

### Added / 新增

- Task-owned fixed model/tool variants can differ per environment and are
  materialized through the UniSim construction-time plan contract
  ([#1568](https://github.com/Motphys/UniLab/issues/1568)). The SimToolReal
  representative workload covers fixed-tool rollout parity, reset-time
  mass/inertia randomization, CPU/MJWarp parity, and one PPO learning
  iteration.
  task-owned fixed model/tool variant 现在可以按环境不同，并通过 UniSim
  construction-time plan contract 物化（#1568）。SimToolReal 代表性工作负载覆盖
  fixed-tool rollout、reset-time 质量/惯量随机化、CPU/MJWarp parity 以及一次
  PPO learning iteration。

### Fixed / 修复

- Reward managers no longer emit duplicate `Episode_Reward/*` reset extras;
  the existing episode log remains the source for those metrics
  ([#1570](https://github.com/Motphys/UniLab/issues/1570)).
  Reward manager 不再在 reset extras 中重复输出 `Episode_Reward/*`；既有
  episode log 仍是这些指标的数据源（#1570）。

### Changed / 变更

- The MuJoCo executor dependency is pinned to `mjbatch-uni~=0.2.1` and
  `unisim-core` moves to `>=1.4.0`
  ([unisim#71](https://github.com/unilabsim/unisim/issues/71),
  [mjbatch_uni#28](https://github.com/unilabsim/mjbatch_uni/issues/28)).
  unisim-core 1.4.0 adds per-environment gravity reset, the cross-backend
  body wrench/torque contract, and per-substep callback wrenches through
  `PreStepControlOutput`; on the MuJoCo pre-step control path the executor's
  split-substep sensor copyout now refreshes tracked body state at every
  substep boundary (about 14x faster than the previous host-side recompute,
  with bit-identical trajectories). Tests that pinned the previous executor
  callback protocol and Isaac worker diagnostic text were updated to the
  published contracts.
  MuJoCo 执行器依赖固定为 `mjbatch-uni~=0.2.1`，`unisim-core` 升级到
  `>=1.4.0`（unisim#71、mjbatch_uni#28）。unisim-core 1.4.0 新增逐环境
  重力 reset、跨后端 body wrench/torque 契约，以及通过
  `PreStepControlOutput` 的逐子步 callback wrench；MuJoCo pre-step control
  路径改用执行器的 split-substep 传感器增量拷出，在每个子步边界刷新
  tracked body state（相比此前主机端重算约 14 倍加速，轨迹逐位一致）。
  原先固定旧执行器 callback 协议与 Isaac worker 诊断文案的测试已更新到
  已发布契约。

## 1.2.0 (2026-09-10)

### Breaking changes / 破坏性变更

- Playback overlays now use typed per-environment `DebugPrimitive` values;
  the old `extra_data_getter` marker-array API is removed.
  回放 overlay 改用类型化 per-environment `DebugPrimitive`；旧的
  `extra_data_getter` marker-array API 已移除。

- **Removed downstream-specific tasks.** Go2 arm manipulation/HIM-PPO moved to
  [legged-manipulation_unilab](https://github.com/unilabsim/legged-manipulation_unilab),
  and Sharpa in-hand/HORA moved to the dedicated `sharpa_rl_unilab` repository
  ([#1547](https://github.com/Motphys/UniLab/issues/1547)). Their task configs,
  assets, scripts, compatibility imports, and core-owned helpers were removed
  from UniLab. The historical 1.2.0 label is retained, but these removals are
  compatibility-breaking; consumers should use the coordinated external
  repository commits.
  **移除下游专属任务。** Go2 机械臂操作/HIM-PPO 迁移到
  [legged-manipulation_unilab](https://github.com/unilabsim/legged-manipulation_unilab)，
  Sharpa in-hand/HORA 迁移到专用 `sharpa_rl_unilab` 仓库（#1547）。相关任务
  配置、资产、脚本、兼容导入和核心内专属 helper 已从 UniLab 移除。历史版本号
  1.2.0 保持不变，但这些移除具有兼容性破坏；使用方应固定配套的外部仓库提交。

### Added / 新增

- **SuperDex integration.** Added the optional `superdex` extra, initial
  FR3 joint-target and Go2 joystick owners, native persistent CPU workers with
  rank-owned CPU partitions, and the FR3 bot asset download from Hugging Face
  ([#1533](https://github.com/Motphys/UniLab/issues/1533),
  [#1534](https://github.com/Motphys/UniLab/issues/1534)). Published
  SuperDex wheels replace the temporary source build on CPython 3.12/3.13
  Linux x86_64. FR3 playback is interactive-only because its `.superdex_bot`
  has no MJCF visual model; Go2 also supports recorded video playback.
  **SuperDex 集成。** 新增可选 `superdex` extra、首批 FR3 joint-target 与
  Go2 joystick owner、带 rank-owned CPU partition 的原生持久 CPU worker，以及
  来自 Hugging Face 的 FR3 bot 资产下载（#1533、#1534）。在 CPython
  3.12/3.13 Linux x86_64 上，已发布的
  SuperDex wheel 取代临时源码编译。FR3 资产 `.superdex_bot` 没有 MJCF visual
  model，因此只支持交互回放；Go2 另支持录制视频回放。

- **Third-party owner contracts.** Entity/reset transactions support additional
  geom and joint-parameter writes, explicitly bound fixed mocap bodies, and
  versioned training-progress export/import for downstream community packages
  such as Wuji. Playback uses typed `DebugPrimitive` overlays and exposes an
  embeddable `SnapshotPlaybackSession` for custom evaluation loops.
  **第三方 owner contract。** Entity/reset transaction 支持更多 geom 与 joint
  参数写入、显式绑定的固定 mocap body，以及供 Wuji 等下游社区包使用的版本化
  training-progress 导出/导入。回放改用类型化 `DebugPrimitive` overlay，并暴露可
  嵌入自定义评估循环的 `SnapshotPlaybackSession`。

### Changed / 变更

- **Compatibility updates.** Requires `unisim-core>=1.2.0`, pins
  `unilab-rl==1.2.0`, and updates the ROCm lock profile. This carries the
  shared backend, collector, and playback contracts used by the new owners.
  Because the SuperDex extra can also bring plain MuJoCo, `sim=mujoco` now
  checks the `mujoco_uni` runtime binding.
  **兼容性更新。** 要求 `unisim-core>=1.2.0`，固定 `unilab-rl==1.2.0`，并更新
  ROCm lock profile。这承载新 owner 所需的共享 backend、collector 与 playback
  contract。由于 SuperDex extra 也可能带入普通 MuJoCo，`sim=mujoco` 现在会检查
  `mujoco_uni` runtime binding。

### Fixed / 修复

- PPO action-standard-deviation logging now uses the current policy
  distribution, including state-dependent action scales. Nested play-profile
  merging also preserves unrelated fields and sibling observation terms when a
  partial override is applied.
  PPO action standard deviation 日志现在读取当前 policy distribution，可正确覆盖
  state-dependent action scale。嵌套 play profile 合并时，局部 override 也会保留
  未相关字段和 sibling observation term。

## 1.1.0 (2026-09-06)

- Added the Newton backend owner path and native ViewerGL playback, including
  the initial G1 walk PPO/SAC owners
  ([#1509](https://github.com/Motphys/UniLab/issues/1509),
  [#1511](https://github.com/Motphys/UniLab/issues/1511)).
  新增 Newton backend owner 路径与原生 ViewerGL 回放，包括首批 G1 walk
  PPO/SAC owner（#1509、#1511）。

- Fixed multi-GPU routing for spawned data-parallel collectors: rank-local
  backend devices are selected before CUDA/runtime initialization, including
  Genesis on non-zero physical GPUs and Newton’s rank-local device override.
  修复 spawn data-parallel collector 的多 GPU 路由：在 CUDA/runtime 初始化前选择
  rank-local backend 设备，包括非零物理 GPU 上的 Genesis 以及 Newton 的
  rank-local device override。

- Added third-party task-package discovery through the `unilab.tasks` entry
  point group and generic interval domain-randomization dispatch
  ([#1501](https://github.com/Motphys/UniLab/issues/1501),
  [#1504](https://github.com/Motphys/UniLab/issues/1504)).
  新增通过 `unilab.tasks` entry-point group 发现第三方 task package 的能力，
  以及通用 interval domain-randomization dispatch（#1501、#1504）。

- Updated the shared runtime contracts: `unisim-core>=1.1.3`, MuJoCo/MJWarp
  extras on the MuJoCo 3.11 line, `mujoco-uni-runtime==0.5.0`, and the matching
  ROCm profile. Go1 mesh assets also moved to the shared Hugging Face asset
  flow and out of the published wheel/sdist.
  更新共享 runtime contract：`unisim-core>=1.1.3`、MuJoCo/MJWarp extra 对齐
  MuJoCo 3.11、`mujoco-uni-runtime==0.5.0` 以及配套 ROCm profile。Go1 mesh
  资产同时迁移到共享 Hugging Face asset 流程，并从发布的 wheel/sdist 移除。

- Expanded the bilingual backend evidence, installation, sim-to-sim, and
  project-rationale documentation.
  扩展了 backend 证据、安装、sim-to-sim 与项目定位的双语文档。

## 1.0.0 (2026-09-04)

- Promoted the 0.1 architecture to the first stable package line: consume the
  production `unilab-rl==1.0.0` release instead of the 0.2 TestPyPI line,
  broaden the exact Torch pins to ranges below 2.12 (with the Linux aarch64
  floor at 2.9), and publish canonical project metadata and links.
  将 0.1 架构提升为首个稳定包版本线：消费生产版 `unilab-rl==1.0.0` 而不是
  0.2 TestPyPI 版本，将精确 Torch 钉版放宽到低于 2.12 的范围（Linux aarch64
  下限为 2.9），并发布规范项目元数据与链接。

- Narrowed the packaged task surface: non-production MicroDuck and T800 task
  families moved to downstream ecosystem packages, and unused large motion files
  were removed. The manager-based runtime and production task owners introduced
  in 0.1.0 remain the supported API.
  收窄打包任务面：非生产 MicroDuck 与 T800 task family 迁移到下游生态包，
  并移除未使用的大 motion 文件。0.1.0 引入的 manager-based runtime 与生产
  task owner 仍是受支持 API。

- Fixed event-curriculum velocity updates to re-read the live velocity range and
  fail closed when newly activated angular axes were not bound at construction.
  Reset terms can also read root poses already staged in the same transaction.
  修复 event-curriculum velocity 更新：每次事件应用都会重新读取当前 velocity
  range；构造期未绑定的角度轴被激活时会 fail closed。reset term 也可以读取同一
  transaction 中已 stage 的 root pose。

- Added tag-based trusted PyPI publishing with tag/version and successful-CI
  checks, distribution metadata validation, wheel installation, and an import
  smoke test.
  新增基于 tag 的 PyPI trusted publishing，包含 tag/版本与成功 CI 校验、发行
  元数据检查、wheel 安装和导入 smoke test。

## 0.1.0 (2026-09-04)

- First functional PyPI package. UniLab moved to the NumPy Manager-Based API
  with Hydra task owners for observations, actions, rewards, terminations,
  events, commands, curricula, and metrics; legacy monolithic environments were
  removed
  ([#1042](https://github.com/Motphys/UniLab/issues/1042)).
  首个可实际使用的 PyPI 包。UniLab 迁移到 NumPy Manager-Based API，使用 Hydra
  task owner 声明 observation、action、reward、termination、event、command、
  curriculum 与 metrics；旧的一体化 environment 已移除（#1042）。

- Physics adapters moved behind `unisim-core>=0.1.14` (`unisim`) with MuJoCo,
  Motrix, MJWarp, Drake, Genesis, IsaacGym, and IsaacSim identities. RL
  algorithms, runners, collectors, IPC, and training logs moved behind
  `unilab-rl==0.2.0` (`uni_rl`), preserving the package boundary that prevents
  learner code from importing UniLab.
  物理适配器迁移到 `unisim-core>=0.1.14`（`unisim`），覆盖 MuJoCo、Motrix、
  MJWarp、Drake、Genesis、IsaacGym 与 IsaacSim。RL 算法、runner、collector、
  IPC 与训练日志迁移到 `unilab-rl==0.2.0`（`uni_rl`），保持 learner 代码不得
  导入 UniLab 的包边界。

- The unified `train`, `eval`, and `demo` CLI covers PPO, APPO, SAC, TD3, and
  FlashSAC workflows; robot/scene/motion assets and demo checkpoints download
  from Hugging Face on first use. HORA and HIM-PPO remained script-level
  workflows at this release.
  统一 `train`、`eval` 与 `demo` CLI 覆盖 PPO、APPO、SAC、TD3 与 FlashSAC
  工作流；robot/scene/motion 资产和演示 checkpoint 首次使用时从 Hugging Face
  下载。HORA 与 HIM-PPO 在该版本仍是脚本级工作流。

## 0.0.0 (2026-05-30)

- Placeholder release used only to reserve the `unilab` PyPI name. It contained
  no UniLab runtime code and declared no dependencies.
  仅用于保留 `unilab` PyPI 名称的占位发布，不包含 UniLab runtime 代码，也没有
  声明依赖。
