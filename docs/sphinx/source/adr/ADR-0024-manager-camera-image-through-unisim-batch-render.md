---
orphan: true
---

# ADR-0024 Manager Camera Image Through UniSim Batch Render

语言: 简体中文

- Status: Proposed
- Date: 2026-12-12
- Owners: Env / RL adapter maintainers
- Supersedes: None
- Superseded by: None
- Roadmap: [UniLab #2727](https://github.com/Motphys/UniLab/issues/2727)、[UniSim #614](https://github.com/unilabsim/unisim/issues/614)
- Decision record: 新公开合同的范围决策记录在
  [UniLab #2727](https://github.com/Motphys/UniLab/issues/2727)（维护者
  TATP-233，2026-12-12）

## Context

Manager-Based 运行时此前没有相机图像观测：`src/unilab/envs/mdp/` 只有读取物理
状态的 term 和 `RayScan` 张量射线 term，策略无法消费视觉输入。UniSim 2.10.0
发布了 backend-neutral 的批量相机渲染契约：
`unisim.create_batch_renderer(renderer_type, *, num_envs, num_cameras, width,
height, **kwargs)` 返回 `BatchRenderer`，生命周期为 `materialize(scene)` →
`bind_pose_layout(body_names)` → `bind_cameras(camera_specs)` →
`update_pose_tensor(PoseTensorView)` → `render_tensor(env_origins, env_ids)` →
`close()`，输出 renderer 持有的 `(num_envs, num_cameras, height, width, 4)`
RGB-D；场景与相机来自 `SimBackend.get_render_scene_description` 与
`SimBackend.get_render_cameras` 投影，当前只有 MuJoCo 与 MJWarp 两个 backend
实现。

两个既有 contract 限制了实现方式：

- `TorchEnvState.obs` 是 `dict[str, torch.Tensor]`，每个 group 是展平的
  `(num_envs, dim)` 向量（ADR-0005）。下游 IPC、off-policy 传输与 sim2sim
  守卫都依赖这一形状，本决策不改它。
- `unilab.rl.adapters` 只能从 `unilab.base.contracts` 导入 base 层
  （`tests/test_library_import_boundary.py`），而 `unilab.base.contracts` 必须
  保持 stdlib/Torch 叶子。

渲染器插件的安装状态也不统一：UniSim manifest 把 `uniraster` 声明为
`planned`，`unisim.create_batch_renderer("uniraster")` 在包已安装时仍然拒绝，
只有插件包自己的 `create_batch_renderer` 入口可用。（2026-12-15 更新：
unisim-core 2.11.0 起该身份为 `available`，见 Decision 的渲染器接缝。）

## Decision

- `mdp.CameraImage`（`src/unilab/envs/mdp/camera_observation.py`）是相机图像
  观测的唯一 owner。它只消费 UniSim 公开契约：相机与视觉场景走 `SimBackend`
  渲染投影，渲染器走 `unisim.create_batch_renderer` 或插件包的契约入口，动态
  body 位姿在每个 read phase 从 Manager 打包 read plan 刷新。backend 不具备
  投影、相机名不存在、动态 body 未被 entity 覆盖、渲染器能力与 env 设备不
  匹配、插件包缺失，一律 fail closed。
- 每个控制步的读取渲染全部行。选定行自动重置会在重置边界再读一次 term，
  默认这次读取为少数几行重新渲染整个批次。`reset_render_max_envs` 为此绑定
  第二个固定行数的渲染器：`reset(env_ids)` 选中的行数不超过该值、且已发布过
  完整图像时，重置边界的读取只渲染这些行，其余行保留已发布的图像；行数更多
  的重置、整批重置与 `ResetSelection` 渲染全部行。渲染器必须保证单行图像与
  它所在的批次无关，`uniraster` 满足这一点（2026-12-14 追加）。
- `renderer` 是唯一可配置的渲染器接缝，按 UniSim manifest 状态分派：manifest
  状态为 `available` 的渲染器与参考渲染器 `fake` 交给
  `unisim.create_batch_renderer`；UniSim 仅声明（`planned`）的插件走其包内
  `create_batch_renderer` 入口；包缺失或包内没有入口时抛出
  `OptionalDependencyError`。UniLab 不探测 backend 私有方法，也不复制插件内部
  实现。（2026-12-15 追加：unisim-core 2.11.0 把 `uniraster` 标为
  `available`，UniLab 的依赖随之升到 `unisim-core~=2.11.0` 与
  `uniraster~=0.3.0`，接缝因此走 `unisim.create_batch_renderer`，由 UniSim
  在构造插件前校验它声明的 `UNISIM_PERCEPTION_CONTRACT_VERSION`。按状态分派
  的接缝不变；`planned` 分支当前没有已声明的身份。）
- 观测组形状不变。图像以 row-major `(height, width, channels)` 展平进
  `(num_envs, dim)` 的 group，`history_length > 1` 由 `ObservationManager` 的
  term 历史缓冲区堆叠。term 通过 `image_shape` 声明单帧的
  `(channels, height, width)`；`ObservationManager` 据此为每个 group 计算
  `ImageTermLayout(name, offset, shape, history_length)` 并与 group 维度校验，
  `ManagerBasedRlEnv.obs_image_spec` 按已发布 group 导出。适配器用
  `unilab.base.contracts.get_obs_image_spec` 读取布局，用 `image_from_flat`
  还原 `(batch, channels, height, width)`；帧堆叠为
  `(batch, history_length * channels, height, width)`，最旧帧在前。
- 位姿聚合与 `RayScan` 共用 `src/unilab/envs/mdp/full_scene_pose.py`。声明
  `reads_full_scene_pose = True` 的感知 term 让 env 在打包 read plan 中加入仅
  位姿的 entity body 读取。
- `RslRlVecEnvAdapter` 仅在配置的 actor / critic 类派生自
  `rsl_rl.models.CNNModel` 时，把该模型的图像 term 拆成独立条目
  `<entry>/<term>`（`entry` 为 `actor`、`policy`、`critic` 之一）；条目形状取自
  `ImageTermLayout`，没有硬编码尺寸。`MLPModel` 等 2-D 模型继续读取展平像素，
  现有任务行为不变。训练与回放入口用 `resolve_image_obs_models(algo_config)`
  从 `actor.class_name` / `critic.class_name` 推导 `ImageObsModels`。
- `unilab.base.contracts` 只新增图像布局类型（`ImageTermLayout`、
  `image_from_flat`、`SupportsObsImageSpecProtocol`、`get_obs_image_spec`），
  不引入渲染、相机或 backend 概念。

## Stable Contracts

- `TorchEnvState.obs` 仍是 `dict[str, torch.Tensor]`，每个 group 是
  `(num_envs, dim)`；图像 term 不改变 `obs_groups_spec` 的二维形状。证据：
  `tests/envs/test_manager_based_rl_env.py::test_mujoco_camera_image_observation_publishes_flat_images`。
- `CameraImage` 参数为 `camera`（必填）、`width=64`、`height=64`、
  `depth=False`、`far=50.0`、`textures="reject"`、`renderer="uniraster"`、
  `renderer_options={}`、`reset_render_max_envs=None`；输出是 env 设备上的 `float32`
  `(num_envs, height * width * channels)`，RGB 取值 `[0, 1]`，深度为米。
  证据：`tests/envs/mdp/test_camera_observation.py`。
- `reset_render_max_envs` 默认 `None`，重置边界因此渲染全部行；设置后截到
  `num_envs - 1`，因为整批重置本来就走主渲染器。owner 的取值因此适用于 env 更少的
  play 运行，只有一个 env 时为 `None`。重置边界的图像与同一状态下整批渲染的图像
  逐位一致。证据：
  `tests/envs/mdp/test_camera_observation.py` 的 Reset boundary 测试、
  `tests/envs/test_mjwarp_camera_observation.py`。
- 图像 term 必须声明 `image_shape = (channels, height, width)`，且
  `history_length * channels * height * width` 必须等于该 term 占用的 group
  列数。证据：`src/unilab/managers/observation_manager.py` 的
  `_image_term_layout`。
- 图像布局元数据只经 `unilab.base.contracts` 跨层传递；适配器不得从
  `unilab.envs` / `unilab.managers` 导入。证据：
  `tests/base/contracts/test_observations.py`、
  `tests/test_library_import_boundary.py`。
- 适配器图像条目命名为 `<entry>/<term>`；帧堆叠的通道顺序为
  `frame * channels + channel`。证据：
  `tests/rl/adapters/test_rsl_rl_image_obs.py`、
  `tests/rl/adapters/test_rsl_rl_camera_rollout.py`。
- 渲染器接缝按 UniSim manifest 状态分派；插件缺失或缺少入口点均 fail
  closed。证据：`tests/envs/mdp/test_camera_observation.py` 的 renderer seam
  测试。
- 不支持的能力 fail closed：backend 无渲染投影、相机名不存在、场景引用纹理且
  `textures="reject"`、动态 body 未列入任何 entity 的 `body_names`、渲染器与 env
  设备不匹配。证据：`tests/envs/mdp/test_camera_observation.py`、
  `tests/envs/test_manager_based_rl_env.py`。

## Alternatives Considered

- **把 `TorchEnvState.obs` 改成嵌套或 channel-first 的图像张量：** 拒绝。违背
  ADR-0005 的展平 group 契约，IPC、off-policy 传输与 sim2sim 守卫都要跟着改。
  展平向量加布局元数据既保留契约，又让适配器无需硬编码形状。
- **在适配器或 algo 配置里声明图像尺寸：** 拒绝。尺寸会出现两个来源（term 与
  algo 配置），漂移时静默出错；`ImageTermLayout` 由 `ObservationManager` 从
  term 实际占用的列计算，并与 group 维度校验。
- **由 `unilab.envs` 提供布局类型、适配器从 `unilab.envs` 导入：** 拒绝。
  `unilab.rl.adapters` 只能依赖 `unilab.base.contracts` 叶子，布局类型属于 env
  契约。
- **深度做成独立 term：** 拒绝。渲染器把深度与 RGB 一并返回，独立 term 需要
  每个相机两个渲染器并重复渲染。
- **直接调用 `unisim.create_batch_renderer("uniraster")`：** 拒绝。manifest
  状态为 `planned` 时该工厂在包已安装的情况下仍然拒绝；按状态分派的接缝在
  UniSim 把状态改为 `available` 后无需修改。
- **env 或训练代码探测 backend 私有相机接口：** 拒绝。违反 `SimBackend` 能力
  边界（ADR-0002）。
- **默认 `textures="base_color"`：** 拒绝。静默压平纹理会让策略看到与真实渲染
  不一致的画面；默认 fail closed，由任务作者显式选择。

## Consequences

- 新任务消费相机图像需要三处配置：observation group 中的 `mdp.CameraImage`
  term；`EntityCfg.body_names` 覆盖渲染场景中的每个动态 body；`algo.obs_groups`
  中的图像条目，配合 `rsl_rl.models.CNNModel`。
- 渲染器跟随 env 设备：CPU 上只能用 `fake` 参考渲染器，CUDA 上用
  `uniraster`（通过 `render` extra 安装）。CPU CI 的端到端测试走 MuJoCo +
  `fake`；真实 GPU 覆盖由 `tests/envs/test_mjwarp_camera_observation.py` 在
  插件与 CUDA 可用时执行，否则跳过。
- `CameraImage` 与 `RayScan` 一样未声明 `supports_reset_selection`：启用
  `masked_autoreset` 或 `autoreset_cuda_graph` 的 env 在 `init_state` fail
  closed 并列出该 term。感知 term 是否可以安全进入 masked autoreset 的 CUDA
  graph 尚未验证，需要单独决策。
- APPO 训练路径（`unilab.rl.algos.appo` 的 worker / learner）传输展平的
  `policy` 向量，图像 group 目前只到达 PPO 的 `OnPolicyRunner` 路径。
- sim2sim DENYLIST 不含 `algo.actor.class_name` / `algo.critic.class_name` /
  `cnn_cfg`；模型类决定观测的消费方式，是否把这些字段纳入 DENYLIST 是待记录的
  范围决策。
- `uniraster` 的当前限制（只支持环境固定相机、无纹理、无透明、单一 `fov_y`、
  无 per-camera hide filter）是插件限制而不是 UniLab contract，解除时只改插件
  与文档。

## Evidence In Repo

- term 与渲染器接缝：`src/unilab/envs/mdp/camera_observation.py`
- 位姿聚合：`src/unilab/envs/mdp/full_scene_pose.py`、
  `src/unilab/envs/mdp/ray_observation.py`
- 布局契约：`src/unilab/base/contracts/observations.py`、
  `src/unilab/base/contracts/env.py`
- 布局计算与导出：`src/unilab/managers/observation_manager.py`、
  `src/unilab/envs/manager_based_rl_env.py`
- 适配器：`src/unilab/rl/adapters/rsl_rl/vec_env.py`；入口：
  `src/unilab/scripts/train_rsl_rl.py`、
  `src/unilab/visualization/interactive_playback.py`
- 测试：`tests/envs/mdp/test_camera_observation.py`、
  `tests/envs/test_manager_based_rl_env.py`、
  `tests/envs/test_mjwarp_camera_observation.py`、
  `tests/rl/adapters/test_rsl_rl_image_obs.py`、
  `tests/rl/adapters/test_rsl_rl_camera_rollout.py`、
  `tests/base/contracts/test_observations.py`
- 文档：`docs/sphinx/source/en/5-reference/6-manager_terms/2-observations.md`、
  `docs/sphinx/source/zh_CN/5-reference/6-manager_terms/2-observations.md`

## Related Documents

- {doc}`ADR Index </adr/ADR-0000-index>`
- {doc}`ADR-0005 Unified Obs Critic Env And IPC Contract </adr/ADR-0005-unified-obs-critic-env-and-ipc-contract>`
- {doc}`ADR-0002 Backend Capability Boundary For Play And Snapshot </adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot>`
- {doc}`RL Infrastructure 开发标准 </zh_CN/4-developer_guide/0-index>`
