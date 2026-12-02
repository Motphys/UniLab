# 回放与快照差异

回放包含两个相互独立的选择：哪个后端推进物理，以及哪个渲染器呈现状态。不能由其中一个
推断另一个。`--sim` 选择物理 owner；`--render-mode` 选择回放路径。

## 当前回放配置

| 后端 | 物理状态回放 | 原生交互渲染 / 视频 | UniLab 回放路径 |
|---|---|---|---|
| MuJoCo | 支持 | 否 / 否 | 共享 MuJoCo 交互和离线渲染 |
| MJWarp | 支持 | 否 / 否 | MJWarp 物理加共享 MuJoCo 渲染；owner 通常显式使用 `record` |
| Motrix | 支持 | 支持 / 支持，whole-model-variant 模式除外 | 原生 `interactive` / `record`，或受支持时的物理状态前端 |
| Genesis | UniSim 适配器支持 | 支持 / 支持 | 原生 `interactive` / `record`；顶层 `eval --render-mode viser` 当前显式拒绝 Genesis |

原生后端回放通过 `SimBackend.resolve_play_render_plan(...)` 解析
`training.play_render_mode`，不支持的模式在该边界失败。Viser 是 UniLab 层的例外：它使用
物理状态回放契约和逐环境 MuJoCo 回放模型，绕过后端原生 render-plan resolver，并且不录制
视频。

使用顶层 CLI，以确保 owner 组合、play-only 注入和契约预检全部执行：

```bash
# 用 MJWarp 物理和共享 MuJoCo 渲染器录制 G1 rollout。
uv run eval --algo ppo --task g1_walk_flat --sim mjwarp --load-run -1 --render-mode record

# 用 MuJoCo 物理进行浏览器回放；需要支持的 checkpoint/run。
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1 --render-mode viser
```

`scripts/play_viser.py` 是源码检出中指向 packaged viewer 的包装器。打包实现位于
`src/unilab/scripts/play_viser.py`，其 session 组装共享
`src/unilab/visualization/interactive_playback.py`。这些是实现证据，不能替代上面的标准
`uv run eval` 命令。

## “快照”的两种含义

**物理状态快照**是后端分离的 `[time, qpos, qvel, ...]` 表示，供交互/Viser 渲染使用。
它属于渲染/诊断 host 边界。可用性由
`get_play_capabilities().supports_physics_state_playback` 上报；viewer 在应用快照前还会
检查状态布局和回放模型。

**训练配置快照**是 run 的 checkpoint 旁的 `run_config.json`。`ExperimentTracker` 在训练
开始时写入其中的 `contract_snapshot` mapping。它用于策略 I/O 校验，不能用于恢复或渲染
物理状态。参见 {doc}`7-config_guard`。

环境和算法代码都不能调用后端私有的 snapshot 或 renderer 方法。新需求必须进入公共后端
能力契约；不支持的组合应直接失败，不能静默更换渲染器或物理后端。

## 另请参阅

- {doc}`6-capability_gaps`
- {doc}`7-config_guard`
- {doc}`/adr/ADR-0002-backend-capability-boundary-for-play-and-snapshot`
