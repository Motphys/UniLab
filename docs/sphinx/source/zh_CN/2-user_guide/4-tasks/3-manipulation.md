# 操作

UniLab 提供一个操作参考任务：Franka Emika Panda 抓取方块，分为纯像素和基于状态两个变体。
二者都是 MuJoCo Playground `PandaPickCubeCartesian` 的移植，运行在 `mjwarp` backend 上。

| CLI Task | Registered Env | 观测 | Owner 证据 |
| --- | --- | --- | --- |
| `franka_pick_cube_vision` | `FrankaPickCubeVision` | 一张 64x64 RGB 相机图像 | `src/unilab/conf/ppo/task/franka_pick_cube_vision/` |
| `franka_pick_cube_state` | `FrankaPickCubeState` | 关节状态（value function 同时读取方块状态） | `src/unilab/conf/ppo/task/franka_pick_cube_state/` |
| `franka_pick_cube_vision_privileged_critic` | `FrankaPickCubeVision` | 策略读相机图像，value function 读特权状态 | `src/unilab/conf/ppo/task/franka_pick_cube_vision_privileged_critic/` |

任务 term 位于 `src/unilab/tasks/manipulation/franka/`，场景位于
`src/unilab/assets/robots/franka/`。

## 视觉任务

`franka_pick_cube_vision` 即 MuJoCo Playground 的 `PandaPickCubeCartesian`（`vision=True`）：
一个红色方块放在手前的一条直线上，需要被抬到目标高度 0.20 m。

- 策略只读取固定 `front` 相机的一张 64x64 RGB 图像，不读关节状态，也不读方块状态。
- 动作为 `[dy, dz, gripper]`：手在 y-z 平面内移动，夹爪张开或闭合。一个控制步为 50 ms，
  包含 10 个 5 ms 的物理子步。
- 当方块中心高度处于 0.15 m 到 0.25 m 之间（与目标高度相差不超过 0.05 m）时回合以成功结束；
  控制步达到 200 步（10 s）或方块离开工作空间时回合也结束。视觉模式只检查高度。
- 5 % 的回合以方块夹在指间开始，用于帮助探索。此时方块的起点高度为 0.118 m，无论策略做什么，
  它都会在三个控制步内进入成功区间。这类回合接近于免费的成功，因此本页的每个成功率都是地面
  起点成功率。
- actor 与 critic 是两个独立的网络，结构与上游一致：两层卷积（16 个 5x5 滤波、32 个 3x3
  滤波，stride 2，ELU，max-pool）和一个 128x128x128 的 swish MLP。
- owner 训练 1024 个 env、977 次迭代（10,004,480 env steps），每 50 次迭代保存一个
  checkpoint，最后一个为 `model_976.pt`。

视频展示一次训练的最终 checkpoint：先是 16 个 env 的第三人称视角，然后是其中两个 env 的
策略相机图像（网络实际收到的输入）与第三人称视角并排。动作为确定性动作，回放为实时速度。

```{video} /_static/demos/franka_pick_cube_vision.mp4
:width: 100%
```

视频不是由下面的录制命令生成的，而是记录一次 rollout 的状态后用 MuJoCo 离线渲染
（1280x720，H.264，30 fps，每段 22 s）：

- 每个控制步一帧，因此文件每秒有 20 张不同的图像，每一帧都是仿真状态；
- 网格视频使用场景的一个仅保留 headlight 的光照变体，因为场景光源跟随模型质心，只能照亮
  最近的一个 env；
- 回合的最后一帧显示方块刚好在成功区间之下，高度为 0.11 m 到 0.15 m；回合在下一步结束，
  此时方块已进入该区间。

第二段视频的字幕写明了结束条件，即以 0.20 m 为目标、0.15 m 到 0.25 m 的区间，并写明策略的动作
并不限制在 -1 到 1 的范围内：它约 0.6 s 完成一次抓取。

## 命令

```bash
# 仅一次：Menagerie 网格与视觉孪生的精简网格。
uv run unilab-pull-assets --robot franka

# 训练视觉任务（10M env steps，RTX 4090 上约 12 分钟）。
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp

# 无渲染评估：1024 个 env 各 210 步，确定性动作。
# 210 步保证每个 env 都来得及完成一个回合（上限为 200 步）。
# 在 checkpoint 旁写入 play_episode_report.json。
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 training.play_env_num=1024 training.play_steps=210

# 评估同一 run 的另一个 checkpoint（每 50 次迭代一个）。
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 algo.checkpoint=model_500.pt \
  training.play_env_num=1024 training.play_steps=210

# 以限制在 -1 到 1 的手部动作训练并评估（见“手部动作限制在 -1 到 1”）。owner YAML 中没有
# 这个键，因此覆盖要写成 Hydra 的追加形式，即以加号开头。
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp +env.actions.arm.tip_action_limit=1.0
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 +env.actions.arm.tip_action_limit=1.0 \
  training.play_env_num=1024 training.play_steps=210

# 录制 16 个 env、200 步，输出到 checkpoint 旁的 play_video.mp4。
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --load-run -1 \
  training.play_env_num=16 training.play_steps=200
```

`--load-run` 接受 `-1`（最新的 run）或 run 目录名；run 位于其他 log root 时需要
`training.log_root=<root>`。一次录制最多显示 64 个 env，因为录制器把所有 env 画进同一帧
1280x720 图像；超过该上限的请求会让命令失败。录制多个 env 时，只有离模型质心最近的那个 env
能受到场景光源照射，其余 env 仅由 headlight 照亮。

## 读懂一次评估

`play_episode_report.json` 保存这次 rollout 完成的回合。日志中同样的数值以
`Episode_Metrics/<key>` 均值和 `Episode_Termination/<term>` 计数出现。

```json
"metric_means": {
  "bootstrapped": 0.0537,
  "bootstrapped_success": 0.0537,
  "floor_start_success": 0.9463
},
"outcomes": {"success": {"count": 18279, "rate": 1.0}, "time_out": {"count": 0, "rate": 0.0}}
```

两个成功率都是对全部已完成回合求均值（`reduce: last`：取回合最后一步的判定）。本页的成功率是
地面起点成功率：

- 地面起点成功率 = `floor_start_success / (1 - bootstrapped)`：0.9463 / 0.9463 = 100.00 %

`bootstrapped_success` 出现在报告中，是因为 env 会发布它，但它不是一项结果：夹持起点的回合无论
策略做什么都会在三个控制步内结束，因此接近于免费的成功。在本页的最终 checkpoint 上它为 99.5 %
到 100 %，而在每个从未从地面抓取成功的 checkpoint 上为 100.00 %。

每个 env 的 210 步保证即使策略从未成功也能完成一个回合。成功的策略会立即 reset 进入新回合，
因此完成的回合多得多：对表中的 checkpoint 为每个 env 8 到 18 个。评估结束时仍在进行中的回合
不计入。

## 结果

owner 配置的六次训练，每种 GPU 各三个 seed，最终 checkpoint `model_976.pt`，每个 checkpoint
做两次无渲染评估（1024 个 env x 210 步，确定性动作）。成功率为每次评估的地面起点成功率。

| Seed | GPU | 10M env steps 的墙钟时间 | env steps/s | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | --- | ---: | ---: | --- | --- | --- |
| 1 | RTX 4090 | 734 s | 13,661 | 100.00 % / 100.00 % | 0 / 0 | 18,207 / 18,200 |
| 2 | RTX 4090 | 732 s | 13,696 | 100.00 % / 100.00 % | 0 / 0 | 18,642 / 18,609 |
| 3 | RTX 4090 | 741 s | 13,524 | 98.76 % / 98.93 % | 100 / 86 | 8,545 / 8,487 |
| 1 | RTX 6000D | 558 s | 17,983 | 100.00 % / 100.00 % | 0 / 0 | 18,247 / 18,214 |
| 2 | RTX 6000D | 560 s | 17,937 | 100.00 % / 100.00 % | 0 / 0 | 16,719 / 16,673 |
| 3 | RTX 6000D | 561 s | 17,898 | 99.81 % / 99.82 % | 23 / 23 | 11,387 / 11,486 |

这些是最终 checkpoint 的数值，不是最好的 checkpoint 的数值。训练末期成功率并不单调：RTX 4090
上的 seed 3 在 4.10M 到 6.14M env steps 之间的每个 checkpoint 都是 100.00 %，而最后一个
checkpoint 为 98.84 %。因此较早的 checkpoint 可能比最终 checkpoint 得分更高；要使用它，请显式
指定（`algo.checkpoint=model_500.pt`）并用同样的方式评估。在同样的 210 步内完成回合较少的
训练，其回合较长：RTX 4090 上的 seed 3 为每回合 25 个控制步，RTX 6000D 上的 seed 3 为 19 步，
其余四次训练为 11.5 到 13 步。

### 其他配置

最终 checkpoint，除特别说明外评估方式相同。

| 配置 | Seeds | 各 seed 的地面起点成功率 | 说明 |
| --- | --- | --- | --- |
| Menagerie 网格（`env.scene.visual_model_file=null`） | 1, 2, 3 | 99.36 %，99.98 %，100.00 % | 两个 seed 在 RTX 4090，一个在 RTX 6000D |
| 每 env 20 步（上游 batch 几何），489 次迭代 | 1, 2, 3 | 97.06 %，100.00 %，100.00 % | seed 1 在约 9.3M 步处失稳 |
| TF32 矩阵乘 | 3 | Menagerie 网格下 100.00 % 与 99.72 %，视觉孪生下 99.90 % | 依次为 RTX 4090、RTX 6000D、RTX 4090 |
| 特权 critic（`franka_pick_cube_vision_privileged_critic`） | 1 | 100.00 % | 在 RTX 6000D 上 |
| 4096 个 env，245 次迭代 | 1 | 0.10 % | 没有学会 |

每个数值为两次评估的均值；20 步配置的 seed 1 在 2.05M 到 9.22M 步之间均为 100.00 %，随后在
第 453 次迭代 value loss 从 0.013 升到 2.9，平均回合长度从 12 步升到 40 再到 80 步。基于这个
原因，owner 保留每 env 10 步。

### 手部动作限制在 -1 到 1

动作 term `env.actions.arm` 上的 `tip_action_limit` 在应用 `action_scale` 之前，把两个手部动作
`dy` 与 `dz` 限制在负该值到正该值的范围内。夹爪动作不受限制。owner 默认值 `None` 保持动作无界。
`1.0` 是上游 tanh-normal 策略的范围；`tip_action_limit: 1.0` 即本节的变体。

使用该限制的三个 seed，GPU 与上表相同，最终 checkpoint，各做两次无渲染评估：

| Seed | GPU | 地面起点成功率，评估 1 / 2 | 回合数，评估 1 / 2 | 超时，评估 1 / 2 | 到达 90 % | 地面起点抓取 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | RTX 4090 | 99.75 % / 99.66 % | 3,447 / 3,479 | 8 / 11 | 第 300 次迭代（3.07M env steps） | 约 50 个控制步 |
| 2 | RTX 4090 | 0.10 % / 0.10 % | 1,134 / 1,128 | 1,023 / 1,023 | 从未 | 无 |
| 3 | RTX 6000D | 100.00 % / 100.00 % | 4,373 / 4,378 | 0 / 0 | 第 100 次迭代（1.02M env steps） | 48 个控制步 |

手部动作限制在 -1 到 1 时，三个 seed 中有两个在最终 checkpoint 上达到至少 99.66 %。第三个在
10M env steps 内始终没有学会：0.10 %，其动作标准差降到 0.13；而同一个 seed 在不限制时到第 100 次
迭代已超过 90 %。此时一次地面起点抓取需要 48 到 52 个控制步，而不是约 12 步。所以该配方在上游的
动作范围内不那么可靠，这是相对于上游 tanh-normal 策略的一个未解决的差距。

限制约束的是手，而不是策略。在学会的两个 seed 中，95 % 和 99.96 % 的竖直动作超过 1，因此实际
施加的动作几乎一直处在界限上。限制把本 owner 的高斯分布在范围的两端截断；上游则用 tanh 对它做
变换。二者不是同一种分布。

对该选项的预期：训练耗时与不限制时相同，成功的策略每次抓取需要约四倍的控制步，三个 seed 中有
一个在 10M env steps 内没有学会抓取。因此 owner 保持动作无界。

## 吞吐

每个 GPU 一个训练进程，不渲染视频；只为策略输入渲染 64x64 相机图像。

| GPU | 视觉网格 | env steps/s | 10M env steps 的墙钟时间 | 每次迭代的采样 / 学习时间 |
| --- | --- | ---: | ---: | --- |
| RTX 4090 | Menagerie | 7,995 到 8,115 | 1,264 到 1,283 s | 0.77 s / 0.49 s |
| RTX 4090 | 视觉孪生 | 13,524 到 13,696 | 732 到 741 s | 0.26 s / 0.49 s |
| RTX 6000D | Menagerie | 10,893 | 921 s | 0.60 s / 0.32 s |
| RTX 6000D | 视觉孪生 | 17,898 到 17,983 | 558 到 561 s | 0.25 s / 0.32 s |

开启 TF32 矩阵乘没有带来收益。RTX 4090 上使用 Menagerie 网格时吞吐为 8,175，对比 7,995 与
8,115 env steps/s；RTX 6000D 上使用 Menagerie 网格时为 10,649，对比 10,893；RTX 4090 上使用视觉
孪生时为 13,677，对比 13,524 到 13,696：差异最多约 2 %，方向不一，与两台 RTX 4090 机器在不开启
TF32 时的差距相当。每次迭代的学习时间在 RTX 4090 上为 0.483 s，对比 0.485 s 与 0.489 s；在
RTX 6000D 上为 0.307 s，对比 0.323 s，但该次训练的采样时间同时从 0.597 s 升到 0.635 s。

上游训练同样为 10M env steps 的预算。其视觉 notebook 写道该策略"takes roughly 7 minutes to
train on a RTX 4090 GPU"（MuJoCo Playground 仓库的 `rss2025/learning/notebooks/vision.ipynb`，
commit `6f0fd184`），换算约为每秒 24k env steps。这是用 Brax 与 MJX 测得的 notebook 陈述，
本文没有复现它；本文实测的数值只有上表中的这些。

## 与上游的差异

环境为 MuJoCo Playground commit `6f0fd184` 的 `PandaPickCubeCartesian`（`vision=True`）。PPO
配方为 Brax 的视觉 PPO；下文的 Brax 事实读取于 2026-12-13 的 `google/brax` `main` 分支，因为
Playground 仓库没有固定 Brax 版本。

| 主题 | 上游 | 本 owner |
| --- | --- | --- |
| PPO batch 几何 | 每个训练步 20,480 env steps（256 条序列 x 10 步 x 8 个 minibatch），minibatch 为 2,560 条 transition | 每次迭代 10,240 env steps（10 步 x 1024 个 env），minibatch 为 1,280，977 次迭代：在一半的 batch 上做两倍的梯度步。20 步变体作为备选在上文报告 |
| 动作分布 | tanh-normal，标准差与状态无关。动作保持在 -1 到 1 之间，因此每个控制步手最多移动 0.005 m | 高斯分布，标准差为与状态无关的可学习参数（录制 run 的最终 checkpoint 上三个动作分别为 0.19、0.24、1.31），不做 tanh 压缩也不裁剪。录制的 rollout 中动作达到 4.6（`dy`）、15.6（`dz`）、43.5（gripper），91 % 的动作中 `dz` 大于 1。因此手在 10 到 13 个控制步内（中位数 12）下降 0.15 m 并把方块抬进成功区间。按每步 0.005 m 计，这条竖直路径至少需要 55 个控制步，中位数回合需要 56 步。在 `tip_action_limit: 1.0` 下训练的策略走的是另一条更短的路径，48 步完成抓取（seed 3），约 50 步（seed 1）；三个 seed 中有一个没有学会 |
| 相机图像中的地面 | 白色：上游以 `use_textures=False` 训练，渲染器绘制材质颜色，而其 groundplane 材质没有设置颜色 | 纯色深蓝，rgba 0.15 0.25 0.35 |
| 指垫 | 在 `modify_model` 中改为 off-white，"for increased visibility" | 黑色，与 Menagerie 模型一致 |
| 场景光源 | 仅 headlight | 相同的 headlight，外加一个光源 `<light name="top" pos="0 0 2" mode="trackcom"/>` |
| 方块放置线标记 | 一个 plane geom | 一个薄的 box geom；批量相机渲染器把 plane 视为无界 |
| NaN 终止 | 任一关节位置或速度为 NaN 时回合结束 | 没有该 term |
| `no_box_collision` | 在缩放后的 reward 构建完成后加入 metrics | 不存在 |
| value loss | 不裁剪：`clipping_epsilon_value` 默认为 `None`，配方也未设置 | 裁剪（`use_clipped_value_loss: true`），范围正负 0.3 |
| Adam epsilon | optax 默认值：Brax 只传入学习率 | PyTorch 默认值：rsl-rl 只传入学习率。没有差异 |
| 评估 | notebook 的 rollout 使用 `deterministic=True`；`ppo.train` 内部的评估默认 `deterministic_eval=False` | `uv run eval` 始终使用确定性动作 |
| 渲染网格 | Menagerie 网格 | 视觉孪生：精简网格，每个机械臂 20,114 个三角形而非 134,264，物理与碰撞不变。用 `env.scene.visual_model_file=null` 关闭 |

地面与指垫的颜色是有意为之：本文的策略使用这些图像训练和评估，而不是上游的图像。动作分布对
数值有一个后果：本文的策略被允许以数倍于上游策略的速度移动手，因此一次地面起点抓取在这里
约需 12 个控制步、约 0.6 s。所以本文的成功率不能与上游的数值一一对应地比较。把动作限制在上游
的范围内并不能消除这一差距：限制约束的是手而不是策略，并且三个 seed 中有一个没有学会（见
“手部动作限制在 -1 到 1”）。视觉孪生
由 `src/unilab/assets/robots/franka/decimation_plan.json` 定义；用
`uv run python -m scripts.tools.franka_visual_twin --decimate` 重新生成，用 `--check` 把本地副本
与清单比对。见 {doc}`../../4-developer_guide/7-motion_assets`。

## 局限

- 不同 seed 到达平台的时刻不同。使用 Menagerie 网格时，seed 1 只在 5.63M 到 6.14M env steps
  之间才超过 90 % 地面起点成功率；其他 seed 在 0.5M 到 3.07M 之间。
- 同一 seed 在另一款 GPU 上不是同一条轨迹。使用视觉孪生时，seed 3 在 RTX 6000D 上 1.02M 步后
  为 92.2 %，而在 RTX 4090 上同样的步数后为 0.0 %。
- 4096 个 env 的变体没有学会（0.10 %）。
- 在上游的动作范围内（`tip_action_limit: 1.0`），三个 seed 中有一个在 10M env steps 内没有学会
  抓取（0.10 %）。该配方在那里不那么可靠；这是相对于上游 tanh-normal 策略的一个未解决的差距。
- 只有一个固定相机，没有视觉随机化。这也是上游的默认设置。
- 本文的全部内容都在仿真中，不声称任何 sim-to-real 结果。
