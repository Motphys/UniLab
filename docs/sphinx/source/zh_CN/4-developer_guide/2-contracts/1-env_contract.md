# Env 契约

Env 生命周期由 `src/unilab/base/base.py` 与 `src/unilab/base/torch_env.py`
拥有，注入 RL runner/collector 的结构契约位于 `src/unilab/base/contracts/`。
观测分组语义记录在 {doc}`/adr/ADR-0005-unified-obs-critic-env-and-ipc-contract`；
{doc}`/adr/ADR-0011-torch-only-manager-based-runtime` 与
{doc}`/adr/ADR-0012-sole-tensor-manager-and-scoped-backends` 更新了 tensor carrier，
并未取代 `obs` 加可选 `critic` 的语义。

## 必需形状

- `TorchEnvState.obs` 是 `dict[str, torch.Tensor]`，而不是扁平的 tensor。
- 必需的 actor 观测 key 是 `obs`。
- 唯一可选的、仅供 critic 使用的观测 key 是 `critic`。
- `obs_groups_spec` 将每个观测组名映射到其扁平维度。Wrapper 与 learner 利用该
  映射来确定 actor 与 critic 路径的尺寸。
- 图像观测 term 不改变该形状：图像展平后发布在其 `(num_envs, dim)` group 内。
  group 中带有图像 term 的 env 通过可选的 `obs_image_spec` 属性暴露其
  channel-first 布局，用 `unilab.base.contracts.get_obs_image_spec` 读取；
  没有该属性的 env 发布纯向量。参见
  {doc}`/adr/ADR-0024-manager-camera-image-through-unisim-batch-render`。
- `reset(env_ids)` 接受一维 Torch integer tensor 或 `None`，返回
  `(obs_dict, info_dict)`。observation tensor 保持全宽 `(num_envs, dim)`；只有选中行被
  reset 和更新，未选中行保留此前观测。
- 在 `TorchEnv` 上调用 `step(actions)` 接受 contiguous float32 Torch tensor，
  并返回 `TorchEnvState`；外部适配器只能在适配边界做 trainer device transfer。
- 公共 `obs`、`reward`、`terminated` 与 `truncated` 输出逐步 fresh 且归调用方
  所有，不与可变的 Manager 或内部 working/reset carrier 别名；后续 step 不会
  改写已返回输出。
- 不存在 legacy 环境 fallback。不支持的 device、carrier 和 backend tensor
  lifecycle 一律 fail closed。

## Owner 职责

- env 代码拥有 MDP 语义、观测构造、奖励、termination、truncation、reset 行为
  以及 final-observation 处理。
- 异步 backend 发布 `CompletionToken` 时，`TorchEnv` 通过这个公开 receipt
  在下一次 state-feedback Manager action/状态读取/控制写入之前，以及最终
  Manager state update 之前，为当前 Torch stream 建立顺序。feed-forward
  仍保持一次批量 backend 调用；无 receipt 的同步 producer 不执行 read gate。
  任务代码不得为建立该顺序覆写 physics stepping，也不得使用 backend 私有
  stream/event。
- runner 与 learner 不得在 env owner 层之外通过拼接字段来自行构造 critic 观测。
- 如果某个第三方库仍将 critic 观测称为 "privileged"，请把该名称转换保留在适配器
  内部。在 UniLab 内部，该 key 始终是 `critic`。
- Manager term 在冷路径声明 tensor 读取。普通
  `tensor_sensor_names` / `tensor_body_names` 请求仍进入 packed 标量/body 读取。
  消费 UniSim 有序 body-pair 聚合的 term 声明
  `tensor_body_pair_contact_names`；`EntityScene.compile_tensor_reads` 在请求的
  Torch device 上冷绑定有序名称，并通过
  `SceneTensorReadPlan.body_pair_contact_view` 暴露校验后的 live batch。访问本身
  不做绑定或刷新；reset、普通 update、阶段内 mutation 重打包以及 state-feedback
  substep 都调用 read plan 的显式刷新边界。
  event、reward、termination 与 observation 函数都可以声明该属性。同一 entity
  的声明必须使用完全相同的有序名称元组，从而在不逐 term 重绑定的情况下保持
  slot 语义明确。
- 声明了 `site_names` 的 entity 在每个 read phase 发布其 site 状态。
  `EntityData.site_pos_w`、`site_quat_w`、`site_lin_vel_w`、`site_ang_vel_w`
  是按声明 site 顺序排列的 `(num_envs, num_sites, ...)` carrier，由所属 body
  已跟踪的 link 状态和公开的 `SimBackend.get_ray_site_frames` 本地帧合成，线速度
  取 site 原点。`SceneTensorReadSpec.site_names` 发起该发布，
  `SceneTensorReadPlan.site_tensor_view` 返回 phase 视图。read plan 编译之前
  carrier 为零值，供 Manager 构造期探测 term 形状；编译之后未刷新的 phase
  会 fail closed。未声明 site 的 entity 返回空张量，挂在静态 world body 上的
  site 保持常量位姿和零速度。在 MuJoCo 与 MJWarp 上，Manager 在冷路径编译
  authored 模型源，除 root 与显式声明的 body 外只跟踪动态 site 的所属 body；
  无法在物化前解析的模型源仍保留完整命名 body 跟踪。由于公开的本地帧契约只有
  canonical 值，scene 或 physical entity 的 fixed variants 中任意 site 本地帧不同时会
  fail closed，错误信息指明 variant、site 与变化字段。

## 仓库中的证据

- Env base 契约：`src/unilab/base/base.py`
- RL 注入结构契约：`src/unilab/base/contracts/env.py`
- Torch env 生命周期：`src/unilab/base/torch_env.py`
- RSL-RL 适配边界：`src/unilab/rl/adapters/rsl_rl/vec_env.py`
- Final observation 生命周期：`src/unilab/base/torch_env.py`
- 测试：`tests/base/test_torch_env.py`、`tests/base/contracts/test_env.py`、
  `tests/envs/test_manager_based_rl_env.py`、`tests/rl/runtime/ipc/`
