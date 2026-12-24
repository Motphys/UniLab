---
orphan: true
---

# IsaacSim 后端

> **已退役后端。** IsaacSim 已从 UniLab 活跃 CLI、配置与运行时中移除；UniLab
> 现聚焦 `mujoco`、`mjwarp`、`motrix` 与 `mtxwarp`。本页作为 ADR 历史参考保留。

> **IsaacSim 是显式 external-worker owner。** 它需要隔离的 Python 3.11
> IsaacSim/IsaacLab runtime、mapped entity scene 以及同 GPU CUDA IPC。首个
> 恢复的 SAC owner 仅限 headless training。


UniLab 的 `isaacsim` 后端在独立的 Python 3.11 worker 进程中运行 IsaacSim
5.1.0 和 IsaacLab v2.3.0。管道传输生命周期 metadata，canonical
qpos/qvel/control/reset arena 通过同 GPU CUDA IPC 传输。当前恢复边界是使用
mapped entity scene 的 headless SAC `g1_walk_flat` training。原生
interactive/record 渲染协议已经实现，但已记录的真机 playback 尝试都在 renderer
初始化前受阻，不属于本次训练支持声明。

## 运行时边界

IsaacSim 5.1.0 只能在独立 Python 3.11 环境中运行，而 UniLab 主环境支持
Python 3.11--3.13。安装入口是 `scripts/tools/setup_isaacsim_env.sh`，默认安装
到 `$HOME/.cache/unisim/isaacsim`，也可通过 `UNISIM_ISAACSIM_HOME` 修改。worker
启动通过 `OMNI_KIT_ACCEPT_EULA=1` 非交互接受 Kit EULA。

后端不会在主进程导入 Kit，并支持以下环境变量：

- `UNISIM_ISAACSIM_HOME`：运行时根目录。
- `UNISIM_ISAACSIM_PYTHON`：覆盖 worker 解释器路径。
- `OMNI_KIT_ACCEPT_EULA=1`：保持 worker 启动非交互。

预期目录为 `$UNISIM_ISAACSIM_HOME/venv/bin/python`、该 venv 下的
site-packages 和 library 目录，以及
`$UNISIM_ISAACSIM_HOME/IsaacLab` 下的 IsaacLab v2.3.0 源码。

渲染意图属于 worker 的冷路径 `INIT` 握手。训练不注入渲染模式，使用低开销的
headless、camera-disabled Kit experience。eval 在 Kit 启动前选择以下模式：

- `auto`：存在 `DISPLAY` 或 `WAYLAND_DISPLAY` 时使用 Kit 交互窗口，否则使用
  headless 离线录制。
- `interactive`：启动非 headless Kit；没有 display 环境变量时在 worker 启动前
  显式失败。
- `record`：启动带 IsaacLab RGB camera 的 headless rendering experience；
  `training.play_steps` 必须是有限值。
- `none`：不启动 viewer 或 camera，只执行策略 eval。

离线帧 contract 为 `(height, width, 3)`、`uint8`、连续且非均匀。错误帧或占位帧
会 fail closed，不会写出伪视频。IsaacSim owner 默认 1280 x 720，可在 env 创建前
通过 `env.isaacsim_render_width` 和 `env.isaacsim_render_height` 覆盖。

mapped scene 使用 backend 默认 2 m 的网格克隆间距。可在 env 创建前用有限正数
`env.isaacsim_env_spacing` 扩大该间距；较大的任务局部支撑面应使用大于其半宽
两倍的间距，避免相邻 clone 重叠。IsaacSim 会把生效间距和 environment origin
回报给 host，host 检测到不一致时拒绝启动。

当前 worker 支持 MJCF 材质化、批量 articulation 状态、位置 target 步进、
masked root/joint reset、mapped-scene 接触传感器，以及 Kit 原生 viewer 和
headless IsaacLab RGB camera。mapped scene 还声明了部分 reset domain
randomization 与 interval body-force/body-torque randomization。当前 G1 owner
仍禁用 PD-gain reset randomization，host pre-step callback 仍不支持；未支持的
term 会 fail closed。

使用顶层 CLI 选择 backend 和 owner：

```bash
uv run train --algo sac --task g1_walk_flat --sim isaacsim
uv run eval --algo sac --task g1_walk_flat --sim isaacsim \
  --load-run <run-id> --render-mode record \
  training.play_steps=120 training.play_env_num=1 training.export_onnx=false
uv run eval --algo sac --task g1_walk_flat --sim isaacsim \
  --load-run <run-id> --render-mode interactive training.play_env_num=1
```

`record` 协议的目标是在所选 run 目录写入 `play_video.mp4`。这些命令需要外部
运行时和 NVIDIA CUDA 设备。仓库已有上方的 headless SAC training 完整运行记录；
已记录的真机 playback 尝试在 renderer 初始化前失败，当前不声称稳定可用。

## Training Validation

Issue #2387 在恢复后的 owner 上只执行了一次完整 headless SAC 运行
（RTX 4090，IsaacSim 5.1.0 / IsaacLab 2.3.0）。该运行完成 5000/5000
iterations 与 10,260,480 environment steps，tracked training wall time 为
350.03 秒（端到端 7:32.82）。final/best mean reward 为 15.021/18.840，mean
episode length 为 58.21，final/tail throughput 为 29,517/29,203 steps/s。

该记录证明 external worker、mapped scene、CUDA IPC arena、tensor reset 与
SAC training lifecycle 可以完整跑完。低 reward 和短 episode 使语义策略质量
相对 MuJoCo-family owner 仍保持开放；这不建立跨 backend 步态 parity。

### 2026-10-18 语义质量复测

修复 derived-sensor refresh 与 mapped finite floor 后，canonical SAC
`g1_walk_flat` 重新完成 5000/5000 iterations / 10,260,480 environment
steps。final/best mean reward 为 291.201/298.049，mean episode length 为
993.99/1000，tracked training wall time 为 363.04 秒，final/tail
throughput 为 28,673/29,314 steps/s。该结果的 reward 与 episode length 进入
已验证 MuJoCo-family SAC run 的区间；上方早期低 reward 记录已被本次语义修复
复测取代。native playback 仍是独立 renderer 验证。

## 当前运行时验证

已使用现有 SAC checkpoint 在 IsaacSim 5.1.0、IsaacLab v2.3.0、Kit 107.3.3、
Ubuntu 24.04.4、RTX 4090 和 NVIDIA driver 595.84 上分别执行有界 record eval
和 interactive eval。两条路径均在 `AppLauncher` 初始化期间、camera 或 viewer
创建之前崩溃；栈包含
`librtx.scenedb.plugin.so`、`libcarb.scenerenderer-rtx.plugin.so` 和
`libomni.hydra.rtx.plugin.so`，崩溃前有 EGL 初始化警告。最小 camera-enabled
`AppLauncher` probe 即使设置 `multi_gpu=False` 也失败。

这是真实 runtime blocker，不是 playback 成功证据。backend 保留渲染协议和
fail-closed 测试；SAC training cell 为 `Tested`，renderer/playback 能力仍不
提升。真实 renderer 未初始化时不会生成占位视频。

## 检查 Contract

```bash
VIRTUAL_ENV="$HOME/.cache/unisim/isaacsim/venv" \
OMNI_KIT_ACCEPT_EULA=1 \
uv run --active --no-project \
  scripts/tools/probe_isaacsim_contract.py \
  --model-file src/unilab/assets/robots/g1/scene_flat.xml \
  --num-envs 2 --steps 2 --device cuda:0 \
  --output /tmp/isaacsim-contract.json
```

该命令是有界的开发者探测，只在 cold-path 材质化阶段访问 XML/importer，适合
检查新安装的运行时；它不是训练或 playback 验证。

## Contract 矩阵

| UniLab contract | IsaacSim/IsaacLab 操作 | 实测结果 | 实现约束 |
|---|---|---|---|
| MJCF 场景材质化 | `isaaclab.sim.converters.MjcfConverter` | G1 MJCF 成功转换为 USD | headless worker 必须显式启用 `isaacsim.asset.importer.mjcf` |
| 批量 articulation | `Articulation` + `ArticulationCfg` | 2 个环境、29 joints、30 bodies | 材质化时按名称解析；不能假设 importer 顺序 |
| 四元数布局 | `robot.data.root_quat_w` / `body_quat_w` | `wxyz` | shared-memory 边界保持 `wxyz` |
| base 角速度 | `robot.data.root_ang_vel_w` | world frame | 公共 getter 保持 world frame；reset qvel 转换固定在 worker |
| partial reset | `write_root_pose_to_sim`、`write_root_velocity_to_sim`、`write_joint_state_to_sim`、`reset(env_ids)` | 只改变选中行，其他行 delta 为零 | 使用 masked batch write；拒绝重复或越界 id |
| 位置控制 | `set_joint_position_target`、`write_data_to_sim`、`SimulationContext.step` | 有界步数内首个 joint 移动 | `step(ctrl)` 传位置 target；gain/limit 在 cold path 显式材质化 |
| 状态 getter 边界 | `Articulation.data.*` tensor | getter 均为 batch，leading dimension 符合预期 | worker 将 tensor 拷贝到 host-owned shm；热路径不解析 asset |
| 渲染启动 | `AppLauncher` 冷路径模式选择 | mock worker 验证 none/record/interactive mode、尺寸和 graphics 握手 | env 材质化后不能切换 mode |
| 离线 RGB | IsaacLab `Camera` + `CameraCfg` | 协议测试验证视频写入，并拒绝错误 shape、dtype 或均匀帧；当前真实主机在 camera 创建前崩溃 | 要求有限步数；真实 playback 成功前 renderer/playback 声明不提升 |
| 交互窗口 | 非 headless Kit + `SimulationContext.set_camera_view` | 协议测试驱动一帧并将关闭窗口映射为 `RenderClosedError`；当前主机没有成功的有界 GUI 证据 | 显式 interactive 需要 display；无 display 时 `auto` 回退到 record |
| Domain randomization | mapped-scene 属性与 wrench 写入 | host 测试覆盖已声明的 reset 子集和 interval body force/torque；G1 owner 禁用 PD-gain reset DR | shared friction material 禁用 geom-friction DR；host pre-step callback 与未支持 term 会 fail closed |

Importer 返回的 joint/body 顺序与 MJCF 文档顺序不同（例如左右分支交错）。
worker 建立 name-to-index 映射并重排所有状态和控制数组；按位置假设顺序会
破坏 `SimBackend` index contract。完整 owner 和 capability 状态见
{doc}`../../5-reference/5-support_matrix`。
