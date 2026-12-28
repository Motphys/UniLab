---
orphan: true
---

# Architecture Decision Records (ADR)

语言: 简体中文

本目录记录 UniLab 的稳定架构决策。这里不跟踪阶段性执行状态，只记录已经落地并作为评审基线的 contract。

新增 ADR 使用 [ADR Template](ADR-TEMPLATE.md)。ADR 只记录已经或即将作为 review 基线的结构性决策，不记录阶段性执行状态。

## ADR 列表

| ADR | Layer / Topic | Status |
|-----|---------------|--------|
| [ADR-0001 Runtime Model And Layer Boundaries](ADR-0001-runtime-model-and-layer-boundaries.md) | Runtime / layering | Accepted |
| [ADR-0002 Backend Capability Boundary For Play And Snapshot](ADR-0002-backend-capability-boundary-for-play-and-snapshot.md) | Backend capability | Accepted |
| [ADR-0003 Task Owner And Config Compose Contract](ADR-0003-task-owner-and-config-compose-contract.md) | Config owner | Accepted |
| [ADR-0004 Registry Bootstrap Contract](ADR-0004-registry-bootstrap-contract.md) | Registry bootstrap | Accepted |
| [ADR-0005 Unified Obs Critic Env And IPC Contract](ADR-0005-unified-obs-critic-env-and-ipc-contract.md) | Observation / IPC | Accepted |
| [ADR-0006 Community Manager API On NumPy Runtime](ADR-0006-community-manager-api-on-numpy-runtime.md) | Manager API / NumPy runtime | Superseded |
| [ADR-0007 UniSim Extraction Boundary](ADR-0007-unisim-extraction-boundary.md) | Physics package extraction | Accepted |
| [ADR-0008 Debug Overlay Primitive Contract And Playback Session](ADR-0008-debug-overlay-primitive-contract-and-playback-session.md) | Debug overlay / playback session | Accepted |
| [ADR-0009 SuperDex Native C++ Scene Batch Executor](ADR-0009-superdex-persistent-cpu-workers.md) | Backend CPU scene execution | Accepted |
| [ADR-0010 Fixed Model Variant Ownership Boundary](ADR-0010-fixed-model-variant-ownership-boundary.md) | Fixed variants / cross-repository boundary | Accepted |
| [ADR-0011 Torch-Only Manager-Based Runtime](ADR-0011-torch-only-manager-based-runtime.md) | Manager runtime / tensor lifecycle | Superseded |
| [ADR-0012 Sole Tensor Manager And Scoped Backends](ADR-0012-sole-tensor-manager-and-scoped-backends.md) | Manager runtime / backend scope | Proposed |
| [ADR-0013 CUDA MPS Single-Rank Execution Sharing](ADR-0013-cuda-mps-single-rank-execution-sharing.md) | Training runtime / execution sharing | Proposed |
| [ADR-0014 CUDA MPS CLI Lifecycle Owner](ADR-0014-cuda-mps-cli-lifecycle-owner.md) | Training runtime / host tooling | Proposed |
| [ADR-0015 No Numba Runtime And Explicit NumPy Leaf Boundaries](ADR-0015-no-numba-and-explicit-numpy-leaf-boundaries.md) | Runtime dependency / NumPy boundary | Accepted |
| [ADR-0016 RL Reintegration Into unilab.rl And Single Distribution](ADR-0016-rl-reintegration-into-unilab-rl.md) | RL packaging / layer ownership | Proposed |
| [ADR-0017 FlashSAC Learner-Side Custom Actor Contract](ADR-0017-flashsac-learner-side-custom-actor-contract.md) | RL algorithm extension / checkpoint semantics | Proposed |
| [ADR-0018 Collector Tensor Device Sole Placement Knob](ADR-0018-collector-tensor-device-sole-placement-knob.md) | Training config / off-policy placement | Proposed |
| [ADR-0019 CUDA Learner Forbids CPU Carrier](ADR-0019-cuda-learner-forbids-cpu-carrier.md) | Training config / carrier pairing contract | Proposed |
| [ADR-0020 FlashSAC DP Graph Ownership And Wire Precision](ADR-0020-flashsac-dp-graph-and-wire-precision.md) | RL algorithm / distributed runtime | Proposed |
| [ADR-0021 Genesis Device-Resident DR Lifecycle](ADR-0021-genesis-device-resident-dr-lifecycle.md) | Backend DR / Manager reset plane | Accepted |
| [ADR-0022 UniSim Owns Math Rotation Primitives](ADR-0022-unisim-owns-math-rotation-primitives.md) | Math primitives / package ownership | Proposed |
| [ADR-0023 Task Sim Owner Inherits Same-Directory Base Only](ADR-0023-task-sim-owner-inherits-same-directory-base-only.md) | Config owner / task YAML inheritance | Proposed |
| [ADR-0024 Manager Camera Image Through UniSim Batch Render](ADR-0024-manager-camera-image-through-unisim-batch-render.md) | Observation / perception | Proposed |
| [ADR-0025 Custom Compiled Rollout Runtime Boundary](ADR-0025-custom-compiled-rollout-runtime-boundary.md) | Env / compiler / rollout contract | Proposed |
| [ADR-0231 Integration-only K=1 MJWarp Collector CUDA Graph](ADR-0231-k1-mjwarp-collector-cuda-graph-integration-only.md) | Collector CUDA graph / historical pre-registration | Rejected / no-go at M2 |
| [ADR-0238 State-Update-Only CUDA Graph Boundary](ADR-0238-state-update-only-cuda-graph-boundary.md) | Manager CUDA graph / historical pre-registration | Rejected / no-go |

## ADR Governance

每篇 ADR 应包含:

- `Status`
- `Date`
- `Owners`
- `Supersedes`
- `Superseded by`
- `Alternatives Considered`
- `Evidence In Repo`

当新 ADR 改写旧决策时，不直接删除旧 ADR；在旧 ADR 的 `Superseded by` 中指向新 ADR，并在新 ADR 的 `Supersedes` 中反向链接。

## 与主文档的关系

- 架构总览: {doc}`RL Infrastructure 开发标准 </zh_CN/4-developer_guide/0-index>`
- 后端能力和支持矩阵: {doc}`仿真后端 </zh_CN/2-user_guide/3-backends/0-index>`
- 协作流程与证据标准: {doc}`协作流程 </zh_CN/4-developer_guide/5-contributing_workflow>`
