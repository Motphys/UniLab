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
- 5 % 的回合以方块夹在指间开始，用于帮助探索。此时方块的起点高度为 0.118 m，除非策略把
  方块甩开，它都会在三个控制步内进入成功区间。这类回合接近于免费的成功，因此本页的每个
  成功率都是地面起点成功率。
- actor 与 critic 是两个独立的网络，结构与上游一致：两层卷积（16 个 5x5 滤波、32 个 3x3
  滤波，stride 2，ELU，max-pool）和一个 128x128x128 的 swish MLP。
- 两个视觉 owner 都在策略达到成功标准时结束训练，而不是跑完步数预算：从第 50 次迭代起，每隔 25 次迭代，
  在训练用的 env 上用确定性策略做一次探测；地面起点成功率达到 99 % 即保存 checkpoint 并结束
  训练（见“到达成功标准的训练时间”）。`algo.max_iterations: 147`（1,505,280 env steps，
  1.5M）既是默认预算也是上限；探测落在第 50、75、100、125 次迭代。每 50 次迭代保存一个
  checkpoint，跑到上限的训练最后一个为 `model_146.pt`。上游的 10M env steps 对应
  `training.stop_on_success=null algo.max_iterations=977`。
- `franka_pick_cube_vision_privileged_critic` 训练同一个纯像素策略，只是 value function 读取关节状态、
  上一步动作与方块状态；策略不读取其中任何一项。它每批数据训练 4 个 epoch 而不是 8 个，到达标准
  所需的时间约为一半。

## 命令

```bash
# 仅一次：Menagerie 网格与视觉孪生的精简网格。
uv run unilab-pull-assets --robot franka

# 用默认预算 1.5M env steps（147 次迭代）训练视觉任务。确定性策略通过成功标准时训练结束：
# “到达成功标准的训练时间”一节达标的四次训练为 54 s 到 85 s。
# 五个 seed 中有一个跑完预算仍未达标；见该一节。
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp

# 同一个策略，value function 读取状态：该一节的八次训练为 20 s 到 44 s，
# 中位数 32 s。
uv run train --algo ppo --task franka_pick_cube_vision_privileged_critic --sim mjwarp

# 改为训练上游的 10M env steps 预算：关闭停止规则并训练 977 次迭代，RTX 4090 上约
# 10 分钟。
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp \
  training.stop_on_success=null algo.max_iterations=977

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

# 用 uniraster 的 OptiX 后端代替 SplitSpace 光栅化器训练（见“uniraster 的 OptiX
# 后端”）。该后端需要 UniLab 的 `optix` extra、NVIDIA GPU 和 R590 及以上的驱动。
# `env.observations` 属于 sim2sim 契约，因此这样训练的 run 回放时要带同一条 override。
uv sync --extra mjwarp --extra optix
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp \
  '+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}'
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 '+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}' \
  training.play_env_num=1024 training.play_steps=210

# 录制 16 个 env、200 步，输出到 checkpoint 旁的 play_video.mp4。
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --load-run -1 \
  training.play_env_num=16 training.play_steps=200
```

`--load-run` 接受 `-1`（最新的 run）或 run 目录名；run 位于其他 log root 时需要
`training.log_root=<root>`。一次录制最多显示 64 个 env，因为录制器把所有 env 画进同一帧
1280x720 图像；超过该上限的请求会让命令失败。

录制的第三视角带展示装饰，参照 Isaac Lab 同一任务的场景：地面上的白色网格线、每条抓取
通道的琥珀色标线、`front` 相机下的支架立柱、机器人左后方放有三个备用方块的黑色低台，
以及一盏带阴影的主光和一盏补光。装饰只进 MuJoCo 渲染的第三视角，policy 图像与装饰之前
一致：装饰全部落在 `front` 相机视野之外，单元测试
`test_showcase_decoration_stays_outside_the_camera_view` 从编译后的场景守住这一点；渲染相机
图像的 uniraster 只读几何和颜色，不读灯光、天空盒和 `<visual>`。在 RTX 4090 上，用
uniraster 渲染 1024 行相机图像，改动前后的差异与同一份场景连渲两次的差异处于同一水平
（逐像素最大差 0.93，均值约 2e-4：uniraster 在少数行的边缘像素上本身不逐位确定），整批
渲染前后都是 3.67 ms。装饰按以机器人底座为中心的 2 m 瓦片铺开，所以 owner 把录制的
`training.render_spacing` 设为 2.0，默认相机放在右前方俯视（`cam_azimuth=-50`、
`cam_elevation=-38`）：16 条抓取通道都可见，地平线不入画。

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

`bootstrapped_success` 出现在报告中，是因为 env 会发布它，但它不是一项结果：夹持起点的回合
按设计会在三个控制步内结束，因此接近于免费的成功。在本页各表的最终 checkpoint 上它为
100.00 %，唯一的例外是状态 baseline 的 seed 1：那里的策略把方块甩开，每个夹持起点的回合都
超时了（0.00 %，超时 38 与 54 次）。

每个 env 的 210 步保证即使策略从未成功也能完成一个回合。成功的策略会立即 reset 进入新回合，
因此完成的回合多得多：对上表中达标的 checkpoint 为每个 env 7 到 17 个，未达标的那个为
1.4 个。评估结束时仍在进行中的回合不计入。

## 结果

### 到达成功标准的训练时间

两个视觉 owner 都在策略达到成功标准时结束训练，而不是跑完步数预算。从第 50 次迭代起，
每隔 25 次迭代，在某次迭代的第一个动作处，确定性策略在 1024 个训练 env 上运行，每个 env
都从一个新重置的回合开始。初筛持续 40 个控制步。已结束的地面起点回合中，地面起点成功率
达到 99 % 时，保存最后一个已完成迭代的 checkpoint 并结束训练。低于 99 % 但不低于 90 % 的
初筛继续到 210 步，即评估的步数，此时较晚成功的回合也计入。结论一旦确定探测立即结束：
通过的探测耗时 0.2 到 1.1 s，未通过的初筛约 0.6 s，未通过的确认约 3.5 s。探测不产生
训练数据。

纯像素配方，五个 seed 各训练一次，在 RTX 4090 上；默认预算作为上限，最终 checkpoint 各做两次
评估（1024 个 env x 210 步，确定性动作）。四个 seed 达标，第五个跑到了上限：

| Seed | 停止于迭代 | Env steps | 训练进程 | 相对完整预算 | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 75 | 768,000 | 54 s | 11.4x | 99.94 % / 99.89 % | 5 / 10 | 9,247 / 9,220 |
| 2 | 100 | 1,024,000 | 70 s | 8.8x | 99.87 % / 99.88 % | 9 / 8 | 7,260 / 7,242 |
| 3 | 125 | 1,280,000 | 85 s | 7.3x | 100.00 % / 99.99 % | 0 / 1 | 13,665 / 13,663 |
| 4 | 147 (cap) | 1,505,280 | 97 s | 6.4x | 50.00 % / 51.65 % | 636 / 615 | 1,386 / 1,394 |
| 5 | 100 | 1,024,000 | 72 s | 8.6x | 99.90 % / 99.95 % | 9 / 5 | 9,693 / 9,879 |

训练进程指带 `training.no_play=true` 的整个 `train` 命令。“相对完整预算”以 618 s
（下一节在 RTX 4090 上训练上游 10M env steps 的两次训练的均值）除以训练进程时间。

seed 1 在第 75 次迭代通过，此前第 50 次的初筛为 36.8 %。seed 2 与 5 在第 75 次分别为 46.2 %
与 93.7 %；seed 5 的确认未通过，二者都在第 100 次通过。seed 3 在第 75 与 100 次分别为 19.9 %
与 77.4 %，在第 125 次通过。这四次训练用时 54 s 到 85 s：比完整预算快
7.3 到 11.4 倍，比下文 Playground 的陈述快 5.0 到 7.8 倍。
seed 4 在第 50、75、100 次的初筛都是 0.00 %，第 125 次（默认预算内的最后一次探测）为
3.70 %。它跑满 147 次迭代到达上限，最终的策略在一半的地面起点回合中成功：
50.00 % / 51.65 %。上限刚好落在第 150 次迭代的探测之前，而同一配方此前的五次训练中
有两次是在那里通过的（见“局限”）。在 uniraster 0.2.0 与默认预算之前，同一配方与同一
规则的五次训练用时 70 s 到 111 s，停在第 100 到 150 次迭代。

`franka_pick_cube_vision_privileged_critic` 用读取状态的 value function 训练同一个策略：
纯像素 critic 必须从图像中推断的信息，它可以直接读取。每批数据 4 个 epoch 对它已经足够；
纯像素 critic 保持上游的 8 个，一次迭代耗时约 0.64 s 到 0.69 s，而这里为
0.31 s 到 0.37 s。八个 seed，GPU、评估方式与上限相同：

| Seed | 停止于迭代 | Env steps | 训练进程 | 相对 Playground | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 75 | 768,000 | 32 s | 13.1x | 100.00 % / 100.00 % | 0 / 0 | 17,179 / 17,121 |
| 2 | 75 | 768,000 | 28 s | 15.2x | 100.00 % / 100.00 % | 0 / 0 | 13,187 / 13,194 |
| 3 | 75 | 768,000 | 31 s | 13.4x | 100.00 % / 100.00 % | 0 / 0 | 16,498 / 16,497 |
| 4 | 75 | 768,000 | 29 s | 14.4x | 100.00 % / 100.00 % | 0 / 0 | 13,992 / 13,969 |
| 5 | 125 | 1,280,000 | 44 s | 9.6x | 100.00 % / 100.00 % | 0 / 0 | 14,981 / 14,991 |
| 6 | 100 | 1,024,000 | 36 s | 11.7x | 99.99 % / 100.00 % | 1 / 0 | 13,364 / 13,434 |
| 7 | 50 | 512,000 | 20 s | 20.7x | 100.00 % / 100.00 % | 0 / 0 | 13,429 / 13,403 |
| 8 | 100 | 1,024,000 | 39 s | 10.9x | 100.00 % / 100.00 % | 0 / 0 | 15,182 / 15,179 |

“相对 Playground”以下文 Playground 陈述的 420 s 除以训练进程时间。

在 RTX 4090 上，同样两条命令：特权 critic 在 uniraster 0.3.1 下五个 seed 全过，用时
17 s 到 32 s；在本仓库锁定的 0.3.2 下五个里过四个，用时 18 s 到 32 s。把 seed 扩到 1 到 25，
0.3.2 下 25 个里 21 个通过，4 个没有（3 个停在 0 %，1 个最后一次探测为 97.8 %）；0.3.1 下
25 个里 23 个通过。停在 0 % 的是这套配方的难解 seed，seed 23 在两个版本下都是。纯像素在
0.3.1 下五次中三次通过（55 s 到 91 s），在 0.3.2 下五次全过（49 s 到 80 s）。本页其余数值
是在这些版本之前测得的（见“uniraster 的 OptiX 后端”）。

seed 7 在第 50 次迭代即第一次探测时通过。seed 1 与 3 在该初筛上为 92.5 % 与 92.6 %，
确认未通过；seed 2、4、5、6、8 的初筛分别为 0.4 %、81.0 %，以及三次 0.00 %。seed 1 到 4
与 8 在第 75 或 100 次通过，seed 6 在第 100 次，seed 5 在第 125 次。每个停止时的 checkpoint
在两次评估中都至少为 99.99 %。八次训练用时 20 s 到 44 s，用了 0.51M 到
1.28M env steps。在 uniraster 0.1.1 与 977 次迭代的上限下，同一配方与同一规则的八次训练停在
第 50 到 75 次，用时 21 s 到 33 s。

MuJoCo Playground 的视觉 notebook 对这个任务写道：“The policy takes roughly 7 minutes to
train on a RTX 4090 GPU”（MuJoCo Playground 仓库的 `rss2025/learning/notebooks/vision.ipynb`，
commit `6f0fd184`），即 420 s。对照这一陈述，上表八次训练中特权 critic 到达标准快
9.6 到 20.7 倍，中位数为 32 s。纯像素配方在达标的四次训练中用时
54 s 到 85 s，快 5.0 到 7.8 倍。这一比较有两点局限。
Playground 的时间是其 notebook 对固定 10M env steps 预算的陈述，这里没有复现；notebook 也
没有给出其最终策略的成功率。本页的标准是本移植自己的标准：约 970 个回合中地面起点成功率
达到 99 %。因此这些数字比较的是这里到达该标准的时间，与 Playground 报告的其在同一款 GPU
上的训练时间。

### 默认预算下的状态 baseline

`franka_pick_cube_state` 没有停止规则，训练默认预算的 147 次迭代，即 1,505,280 env steps。
五个 seed，seed 1 与 2 在一台 RTX 4090 上，其余在另一台上，最终 checkpoint `model_146.pt`，
评估方式相同：

| Seed | 训练进程 | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | ---: | --- | --- | --- |
| 1 | 33 s | 100.00 % / 100.00 % | 38 / 54 | 8,640 / 8,529 |
| 2 | 33 s | 100.00 % / 100.00 % | 0 / 0 | 13,955 / 13,908 |
| 3 | 32 s | 100.00 % / 100.00 % | 0 / 0 | 12,273 / 12,269 |
| 4 | 32 s | 100.00 % / 99.99 % | 0 / 1 | 12,395 / 12,374 |
| 5 | 32 s | 100.00 % / 100.00 % | 0 / 0 | 11,761 / 11,789 |

五个最终 checkpoint 在两次评估中都至少达到 99.99 % 的地面起点成功率。seed 1 的超时
都出现在夹持起点的回合上，本页不把它们计入。一次迭代耗时 0.19 s：采样 0.10 s（没有相机图像要渲染），学习 0.09 s。

### 完整的 10M 预算

`training.stop_on_success=null algo.max_iterations=977` 训练上游的预算，也就是本 owner 在 1.5M env
steps 成为默认值之前的步数预算。当时的六次训练，每种 GPU 各三个 seed，最终 checkpoint
`model_976.pt`，每个 checkpoint 做两次无渲染评估（1024 个 env x 210 步，确定性动作）。
成功率为每次评估的地面起点成功率。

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

其中两次训练用当前源码的编码器（见“吞吐”）在另外两台 RTX 4090 机器上重跑：

| Seed | 10M env steps 的墙钟时间 | env steps/s | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 684 s | 14,631 | 100.00 % / 100.00 % | 0 / 0 | 18,089 / 18,082 |
| 3 | 687 s | 14,573 | 100.00 % / 100.00 % | 0 / 0 | 18,043 / 18,042 |

同样两个 seed 再带上 `mdp.CameraImage` 的重置边界渲染（见“吞吐”），在 uniraster 0.1.1 上于
两台机器上各跑一次：

| Seed | 10M env steps 的墙钟时间 | env steps/s | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 643 s | 15,564 | 100.00 % / 100.00 % | 0 / 0 | 17,304 / 17,374 |
| 3 | 630 s | 15,880 | 100.00 % / 100.00 % | 0 / 0 | 17,963 / 17,909 |

同样两个 seed 在 uniraster 0.2.0（当前源码）上再于两台机器上各跑一次：

| Seed | 10M env steps 的墙钟时间 | env steps/s | 地面起点成功率，评估 1 / 2 | 超时，评估 1 / 2 | 回合数，评估 1 / 2 |
| --- | ---: | ---: | --- | --- | --- | --- |
| 1 | 619 s | 16,173 | 100.00 % / 100.00 % | 0 / 0 | 16,170 / 16,211 |
| 3 | 617 s | 16,235 | 100.00 % / 100.00 % | 0 / 0 | 18,012 / 17,963 |

`franka_pick_cube_vision_privileged_critic` 用同一预算训练了一次（第二台机器上的 seed 3）：302 s，33,143 env steps/s，地面起点成功率 100.00 % / 100.00 %，超时 0 / 0（回合数 19,816 / 19,835）。

### 其他配置

最终 checkpoint，除特别说明外评估方式相同。

| 配置 | Seeds | 各 seed 的地面起点成功率 | 说明 |
| --- | --- | --- | --- |
| Menagerie 网格（`env.scene.visual_model_file=null`） | 1, 2, 3 | 99.36 %，99.98 %，100.00 % | 两个 seed 在 RTX 4090，一个在 RTX 6000D |
| 每 env 20 步（上游 batch 几何），489 次迭代 | 1, 2, 3 | 97.06 %，100.00 %，100.00 % | seed 1 在约 9.3M 步处失稳 |
| TF32 矩阵乘 | 3 | Menagerie 网格下 100.00 % 与 99.72 %，视觉孪生下 99.90 % | 依次为 RTX 4090、RTX 6000D、RTX 4090 |
| 特权 critic（`franka_pick_cube_vision_privileged_critic`） | 1 | 100.00 % | 在 RTX 6000D 上，8 个 epoch 与 Menagerie 网格 |
| 4096 个 env，245 次迭代 | 1 | 0.10 % | 没有学会 |

每个数值为两次评估的均值；20 步配置的 seed 1 在 2.05M 到 9.22M 步之间均为 100.00 %，随后在
第 453 次迭代 value loss 从 0.013 升到 2.9，平均回合长度从 12 步升到 40 再到 80 步。基于这个
原因，owner 保留每 env 10 步。

修改 PPO 配方没有让纯像素 owner 到达标准的时间更短、更稳定。下表的训练都由本页的规则停止，每种
改动一到两次；“未通过”指跑到上限仍未通过的运行：

| 改动 | 停止于迭代 | 说明 |
| --- | --- | --- |
| 纯像素 owner，4 个 epoch | 125，175 | 两个停止时的 checkpoint 均为 100.00 % |
| 纯像素 owner，16 个 epoch | 200 次未通过，200 次未通过 | 最终 checkpoint 为 58.93 % 与 3.90 % |
| 纯像素 owner，16 个 minibatch | 250 次未通过，200 | 第一次运行的最终 checkpoint 为 99.97 % |
| 纯像素 owner，学习率 2e-3 | 350 次未通过，100 | 第一次运行的最终 checkpoint 为 3.61 % |
| 纯像素 owner，自适应学习率（`desired_kl` 0.02） | 350 次未通过 | 最终 checkpoint 为 98.75 % |
| 纯像素 owner，初始标准差 0.5 | 300，200 | |
| 纯像素 owner，每 env 20 步 | 75，125 | 1.5M 与 2.6M env steps，110 s 与 178 s |
| 特权 critic，8 个 epoch | 75，125，50，75，50，50，75，200 | 29 s 到 104 s；一次迭代 0.50 s |
| 特权 critic，2 个 epoch | 100，50，100，75 | 同样 seed 上 4 个 epoch 为 50，50，50，75 |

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

### uniraster 的 OptiX 后端

uniraster 有两个后端：`splitspace` 是 CUDA 光栅化器，本文各 owner 默认使用它；`optix` 用
NVIDIA OptiX 追踪相机光线，在 0.3.0 引入。后者只差一条追加 override（见“命令”），需要本包的
`optix` extra、NVIDIA GPU 和 R590 及以上的驱动。上表所用的 RTX 4090 主机是 R580 驱动，无法
加载该后端，因此下面的后端对比在一块 RTX 6000D（驱动 595.112.07）上进行，`splitspace` 的各次
训练也包括在内，其数值不能与上面的 RTX 4090 表格直接比较。以下数值除渲染时间和标注 0.3.2 的
训练外，都是在 uniraster 0.3.1 上测得的。0.3.2 是 0.3.1 加上 `splitspace` 边缘像素
的修复（见下文），本仓库锁定的 0.3.4 在本任务上渲染出相同的图像（见下文）；与 0.3.0
不同之处会引用 0.3.0 的数值。

**0.3.1 改变了图像。** 0.3.1 重写了 `splitspace` 光栅化器，并把它的着色和焦距对齐到 `optix`，
所以本任务默认的相机图像变暗了：1024 个 env 上的平均颜色从 0.3.0 的 (0.60, 0.71, 0.78) 变为
(0.38, 0.51, 0.60)，也就是 `optix` 一直以来的值。在旧图像上训练的策略换到新图像上会丢失成功率。
两台 RTX 4090 主机上 0.3.0 的各次训练留下的十个 checkpoint，各在 0.3.0 下评估一次、再在 0.3.1
下评估一次（1024 个 env x 210 步，确定性动作，地面起点成功率）：

| Owner | Seed | 0.3.0 的图像 | 0.3.1 的图像 |
| --- | --- | ---: | ---: |
| 特权 critic | 1 | 100.00 % | 86.09 % |
| 特权 critic | 2 | 100.00 % | 98.39 % |
| 特权 critic | 3 | 100.00 % | 93.80 % |
| 特权 critic | 4 | 100.00 % | 7.58 % |
| 特权 critic | 5 | 100.00 % | 93.12 % |
| 纯像素 | 1 | 99.97 % | 91.78 % |
| 纯像素 | 2 | 97.41 % | 86.71 % |
| 纯像素 | 3 | 99.85 % | 55.16 % |
| 纯像素 | 4 | 99.98 % | 78.36 % |
| 纯像素 | 5 | 99.99 % | 91.39 % |

前后配置相同，所以 sim2sim 契约看不到这一变化。0.3.1 之前训练的视觉 checkpoint 要先重新评估再
依赖它，或者重新训练。在新图像上训练与以前一样：在 RTX 4090 上用默认命令，特权 critic 五次
全过，用时 17 s 到 32 s；纯像素五次中三次通过（55 s、75 s 和 91 s；另外两次跑到上限，最终为
99.99 % 和 5.41 %）。在同样两台主机上用 0.3.2，特权 critic 五次中四次通过，用时 18 s 到 32 s
（第五次停在 0.59 %）；纯像素五次全过（49 s 到 80 s）。

**两个后端现在渲染出几乎相同的图像。**

```{figure} /_static/images/uniraster_optix_franka.png
:alt: 同一组位姿下八个 env 的 front 相机图像，分别由 uniraster 的 splitspace 后端和 optix 后端渲染，中间为二者的绝对差，下方为更亮的 uniraster 0.3.0 图像
:width: 100%

特权 critic 训练 8 次迭代之后，1024 个 env 中八个 env 的 `front` 相机在同一组位姿下的图像，按
任务的 64x64 用最近邻放大 4 倍：`splitspace`、`optix`，以及放大八倍的绝对差，像素越亮差值越大。
最后一行是 0.3.0 的 `splitspace` 图像，来自另一次训练，位姿也不同。
```

在该次渲染的全部 1024 个 env 上，两个后端的 RGB 平均绝对差为 0.002（0 到 1 的尺度上；0.3.0
为 0.204），相差超过 2/255 的值占 0.27 %（0.3.0 为 99.76 %）。机械臂、地面和背景相差 255 分
之一到二级；红色方块在 `splitspace` 下更暗，图中红通道为 139 到 184，`optix` 为 162 到 215。
深度的平均差为 0.00002 m，相差超过 1 cm 的像素占 0.009 %。同一组位姿再渲染一次，两个后端
都逐位相同。

0.3.1 带来一个缺陷，0.3.2 修复了它（unilabsim/uniraster#13）：`splitspace` 会在动态网格上
留下个别像素，显示的是网格的背面或它后面的东西。在
`tests/envs/test_mjwarp_camera_observation.py` 的场景（相机下方一个球体）里，8x8 下球体的四个
像素中有一个读到 1.06 m 而不是 0.93 m；64x64 下球体的 188 个像素里少了 4 个。0.3.2 把三角形
的边函数改为以它的一个顶点为锚点，从 8x8 到 256x256 的各种分辨率下球体都不再漏像素，固定
相机和挂载相机都一样；0.3.0 没有这两种缺陷。同样一组位姿下各渲染一次 1024 个 env，0.3.2
的图像与 0.3.1 相比，420 万个像素里约有 70 个不同。与 `optix` 相比，不在轮廓边缘上、深度差
超过 1 cm 的像素从 1 个降到 0 个；轮廓边缘上的 307 到 311 个前后相同，因为光栅化器和光线
追踪器填充边缘的方式不同。该测试重新用球体的中心像素来判断。

**0.3.3 和 0.3.4 保持该图像不变。** 0.3.3 原样沿用 0.3.2 的 CUDA 库，并为 `splitspace`
增加原生 AMD GPU 支持。0.3.4 让光栅化器更快，并且在某个 tile 内的三角形数超过其列表
容量时把它们全部光栅化，此前的版本会丢掉一部分。0.3.4 与 0.3.3 的差别只在 `splitspace`
的 CUDA 库和版本号；它的 `optix` 后端没有重新运行。在本任务的 64x64 下没有任何像素
改变：在 RTX 4090 上，用 0.3.4 渲染特权 critic 训练中一次 run 的位姿下的 1024 个 env，
得到的帧与 0.3.3 的帧逐位相同，RGB 和深度都一样。0.3.4 没有在训练中计时。

**渲染时间**：同一组位姿一次接一次地渲染，每次用 CUDA event 计时，预热 10 次后取 100 次的
中位数，RTX 6000D：

| 一个相机 | `splitspace` 0.3.0 | `splitspace` 0.3.2 | `optix` |
| --- | ---: | ---: | ---: |
| 1024 个 env，64x64，本任务 | 7.2 ms | 1.7 ms | 0.45 ms |
| 128 个 env，64x64 | 1.5 ms | 0.29 ms | 0.15 ms |
| 1024 个 env，128x128 | 7.2 ms | 2.3 ms | 1.3 ms |
| 1024 个 env，256x256 | 9.8 ms | 3.4 ms | 4.3 ms |

在只能运行 `splitspace` 的 RTX 4090 上，同一循环在 64x64 下从 7.2 ms 降到 1.9 ms，128x128 下
从 7.4 ms 降到 2.6 ms，256x256 下在 0.3.2 下从 10.1 ms 降到 3.7 ms（各版本分别在两台同型号
GPU 的主机上测得）。一个渲染 1024 张 256x256 图像的 `splitspace` 渲染器占用 2.4 GB 的 torch 分配量，原来
是 6.3 GB。训练循环里的收益没有这么大，因为渲染只是控制步的一部分。每次迭代的采样在特权
critic 上为 `splitspace` 140 ms 到 149 ms、`optix` 105 ms 到 140 ms，纯像素上为 120 ms 到
144 ms 对 106 ms 到 140 ms；`splitspace` 0.3.0 为 166 ms 到 186 ms 和 166 ms 到 201 ms。在
RTX 4090 上，特权 critic 每次迭代的采样从 169 ms 到 187 ms 降到 136 ms 到 142 ms。

每个 owner、每个后端各 5 个 seed，在 RTX 6000D 上用 uniraster 0.3.1 各训练一次，默认预算和
停止规则；训练进程指整条 `train` 命令。随后每个 run 的最后一个 checkpoint 分别用训练它的后端的图像和另一个后端的
图像评估（1024 个 env x 210 步，确定性动作）：

| Owner | Seed | 后端 | 停止于迭代 | 训练进程 | 地面起点成功率，自己的图像 | 地面起点成功率，另一个后端的图像 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 特权 critic | 1 | `splitspace` | 75 | 28 s | 100.00 % | 100.00 % |
| 特权 critic | 1 | `optix` | 50 | 21 s | 100.00 % | 100.00 % |
| 特权 critic | 2 | `splitspace` | 50 | 19 s | 99.92 % | 99.89 % |
| 特权 critic | 2 | `optix` | 75 | 25 s | 100.00 % | 100.00 % |
| 特权 critic | 3 | `splitspace` | 100 | 31 s | 99.99 % | 99.99 % |
| 特权 critic | 3 | `optix` | 147 (cap) | 40 s | 79.79 % | 77.19 % |
| 特权 critic | 4 | `splitspace` | 75 | 26 s | 100.00 % | 100.00 % |
| 特权 critic | 4 | `optix` | 100 | 29 s | 99.95 % | 100.00 % |
| 特权 critic | 5 | `splitspace` | 75 | 23 s | 100.00 % | 100.00 % |
| 特权 critic | 5 | `optix` | 75 | 24 s | 99.99 % | 100.00 % |
| 纯像素 | 1 | `splitspace` | 125 | 62 s | 99.94 % | 99.92 % |
| 纯像素 | 1 | `optix` | 100 | 52 s | 99.93 % | 99.87 % |
| 纯像素 | 2 | `splitspace` | 147 (cap) | 80 s | 81.41 % | 79.70 % |
| 纯像素 | 2 | `optix` | 147 (cap) | 78 s | 99.89 % | 99.81 % |
| 纯像素 | 3 | `splitspace` | 125 | 61 s | 100.00 % | 100.00 % |
| 纯像素 | 3 | `optix` | 147 (cap) | 69 s | 0.39 % | 0.20 % |
| 纯像素 | 4 | `splitspace` | 100 | 53 s | 99.97 % | 99.94 % |
| 纯像素 | 4 | `optix` | 147 (cap) | 73 s | 99.91 % | 99.97 % |
| 纯像素 | 5 | `splitspace` | 147 (cap) | 70 s | 99.68 % | 99.18 % |
| 纯像素 | 5 | `optix` | 100 | 53 s | 99.94 % | 99.98 % |

特权 critic 用 `splitspace` 五次全过（19 s 到 31 s），用 `optix` 五次中四次通过（21 s 到 29 s；
第五次在最后一次探测上为 1.44 %，跑到上限时为 79.79 %）。纯像素用 `splitspace` 五次中三次
通过（53 s 到 62 s），用 `optix` 两次通过（52 s 和 53 s）；跑到上限的其余几次最终在
`splitspace` 下为 99.68 % 和 81.41 %，在 `optix` 下为 99.89 %、99.91 % 和 0.39 %。两个后端在
训练循环里已经接近：通过的 `splitspace` 训练与通过的 `optix` 训练用时相当。在自己图像上达到
99 % 的十七次训练，换到另一个后端的图像上最多损失 0.50 个百分点。0.3.0 下同样的二十次训练
是：特权 critic 五次全过对四次通过，纯像素两个后端都是两次通过，而且策略不能跨后端：十次
`optix` 训练只有一次在 `splitspace` 图像上仍高于 95 %，而学会了的九次 `splitspace` 训练有七次
在 `optix` 图像上高于 95 %。

`env.observations` 属于 sim2sim 契约，所以 `uv run eval` 在构建环境之前先比对 run 与 override。
用 `optix` 训练的 run 带同一条 override 即可评估；override 写的是 `splitspace` 或者没有带
override 时，评估以 `CrossBackendIncompatibleError` 拒绝。`training.sim2sim_strict=false` 把
拒绝变成警告，上表最后一列就是这样测的。用“命令”一节的这两条命令再训练一次特权 critic
（`optix`），第 100 次迭代通过，用时 32 s，带同一条 override 评估为 99.87 %。

## 吞吐

每个 GPU 一个训练进程，不渲染视频；只为策略输入渲染 64x64 相机图像。

| GPU | 视觉网格 | env steps/s | 10M env steps 的墙钟时间 | 每次迭代的采样 / 学习时间 |
| --- | --- | ---: | ---: | --- |
| RTX 4090 | Menagerie | 7,995 到 8,115 | 1,264 到 1,283 s | 0.77 s / 0.49 s |
| RTX 4090 | 视觉孪生 | 14,573 到 14,631 | 684 到 687 s | 0.26 s / 0.44 s |
| RTX 6000D | Menagerie | 10,893 | 921 s | 0.60 s / 0.32 s |
| RTX 6000D | 视觉孪生 | 17,898 到 17,983 | 558 到 561 s | 0.25 s / 0.32 s |
| RTX 4090 | 视觉孪生，特权 critic，4 个 epoch | 26,231 到 30,345 | 未运行 | 0.26 s / 0.12 s |
| RTX 4090 | 视觉孪生，重置边界渲染 | 14,410 到 15,542 | 630 到 643 s | 0.20 s / 0.47 s |
| RTX 4090 | 视觉孪生，特权 critic，4 个 epoch，重置边界渲染 | 26,599 到 30,756 | 未运行 | 0.20 s / 0.14 s |
| RTX 4090 | 视觉孪生，重置边界渲染，uniraster 0.2.0 | 16,173 到 16,235 | 617 到 619 s | 0.19 s / 0.44 s |
| RTX 4090 | 视觉孪生，特权 critic，4 个 epoch，重置边界渲染，uniraster 0.2.0 | 33,143 | 302 s | 0.18 s / 0.12 s |

RTX 4090 视觉孪生的两行是当前的编码器；其余三行在编码器改动之前测得，没有重测。该改动
很小：编码器不再在第一个 max-pool 之前补零（对 64x64 图像这个 padding 为空，显式 pad 只是
复制了一份激活值），并原地应用 ELU。前向逐位相同。在同一台 RTX 4090 上用视觉孪生先后测
两种编码器，一次迭代从 0.77 s 降到 0.71 s：采样从 0.28 s 降到 0.27 s，学习从 0.49 s 降到
0.44 s。改动之前，视觉孪生的训练跑完 10M env steps 用时 732 到 741 s，吞吐为 13,524 到
13,696 env steps/s，每次迭代 0.26 s / 0.49 s。在反向上，梯度与此前编码器的梯度相差约
1e-6（相对），这与同一编码器两次运行之间的差相当：cuDNN 的卷积反向不是逐位可复现的。

uniraster 0.3.1 和 0.3.2 把 RTX 4090 上特权 critic 的每次迭代采样降到 0.14 s
（上表最后一行为 0.18 s，0.3.0 为 0.17 s 到 0.19 s）。本仓库锁定的 0.3.4 渲染出相同的
图像（见“uniraster 的 OptiX 后端”），没有在训练中计时。

开启 TF32 矩阵乘没有带来收益。RTX 4090 上使用 Menagerie 网格时吞吐为 8,175，对比 7,995 与
8,115 env steps/s；RTX 6000D 上使用 Menagerie 网格时为 10,649，对比 10,893；RTX 4090 上使用视觉
孪生时为 13,677，对比 13,524 到 13,696：差异最多约 2 %，方向不一，与两台 RTX 4090 机器在不开启
TF32 时的差距相当。每次迭代的学习时间在 RTX 4090 上为 0.483 s，对比 0.485 s 与 0.489 s；在
RTX 6000D 上为 0.307 s，对比 0.323 s，但该次训练的采样时间同时从 0.597 s 升到 0.635 s。

第五行是重置边界渲染之前的 4 个 epoch 特权 critic，数值取自使用停止规则的八次训练。它的学习
时间为 0.12 s，因为 value function 是一个小 MLP，并且每批数据只训练 4 次而不是 8 次。

第六、七行是带 `mdp.CameraImage` 重置边界渲染（`reset_render_max_envs: 128`）的两个 owner，
在 uniraster 0.1.1 上对上一轮的各次训练测得。选定行自动重置几乎在每个控制步都会重置少数
几行，并在重置边界再读取一次相机 term；此前这次读取会把整个批次再渲染一遍。现在它通过一个
最多 128 行的第二个渲染器只渲染被重置的行，行数更多的重置则渲染所有行。在 uniraster 0.1.1
的一台 RTX 4090 上，特权 critic 的一个控制步从 26.0 ms 降到 19.7 ms：重置边界渲染耗时
1.4 ms，而此前的第二次整批渲染为 7.5 ms。纯像素 owner 的一次迭代从 0.71 s 降到 0.67 s，
特权 critic 从 0.39 s 降到 0.34 s。

最后两行是这两个 owner 在 uniraster 0.2.0（当前源码）上对上表各次训练的数值。纯像素
critic 的一次迭代约 0.64 s 到 0.69 s（采样 0.19 s，学习 0.44 s），特权 critic 约
0.31 s 到 0.37 s（0.18 s 与 0.12 s）。训练回路的一个控制步在纯像素 critic 下为
19.6 ms，在特权 critic 下为 18.8 ms。uniraster 0.2.0 把动态网格的投影、着色与分块合并为一个
内核，使 1024 个 env 渲染一次的 GPU 时间减半：紧循环中为 2.6 ms，此前为 5.1 ms。在训练
回路内部收益要小一些，因为一次渲染的耗时取决于位姿：所有 env 位姿相同时紧循环为 2.8 ms，
在未训练策略的位姿上为 4.3 ms，而同一次渲染在几次 PPO 更新之后介于两个设备同步之间测量
时为 6.9 ms。重置边界渲染在这一版本上又测了一次：关闭停止规则、固定 60 次迭代、同一
seed、渲染器开与关，纯像素 critic 下一个控制步的采样时间为 20.4 ms（关时
26.2 ms），特权 critic 下为 19.6 ms（关时 23.4 ms）。在同步之间，特权 critic 的一个
控制步中整批相机渲染占 6.9 ms，十个物理子步占
5.7 ms，重置路径的其余部分占 2.5 ms，重置边界渲染占 1.4 ms，策略与动作的逆运动学各占
1.0 ms，termination、reward 与 metric term 占 0.6 ms。它们相加为 20.7 ms，超过控制步的
18.8 ms，因为同步使 CPU 的 kernel 发射无法与 GPU 的工作重叠。学习时间为纯像素 critic
0.44 s，特权 critic 0.12 s。

上游训练同样为 10M env steps 的预算。其视觉 notebook 写道该策略"takes roughly 7 minutes to
train on a RTX 4090 GPU"（MuJoCo Playground 仓库的 `rss2025/learning/notebooks/vision.ipynb`，
commit `6f0fd184`），换算约为每秒 24k env steps。这是用 Brax 与 MJX 测得的 notebook 陈述，
本文没有复现它；本文实测的数值只有上表中的这些。按这个度量，纯像素 owner 比该陈述慢（RTX
4090 上 uniraster 0.2.0 下约 16.2k env steps/s），特权 critic 更快
（33k）；它训练时间更短，是因为在 0.51M 到 1.28M env steps 内到达了标准，而不只是
因为单步更快。

## 与上游的差异

环境为 MuJoCo Playground commit `6f0fd184` 的 `PandaPickCubeCartesian`（`vision=True`）。PPO
配方为 Brax 的视觉 PPO；下文的 Brax 事实读取于 2026-12-13 的 `google/brax` `main` 分支，因为
Playground 仓库没有固定 Brax 版本。

| 主题 | 上游 | 本 owner |
| --- | --- | --- |
| PPO batch 几何 | 每个训练步 20,480 env steps（256 条序列 x 10 步 x 8 个 minibatch），minibatch 为 2,560 条 transition | 每次迭代 10,240 env steps（10 步 x 1024 个 env），minibatch 为 1,280，默认 147 次迭代（上游的 10M env steps 为 977 次）：在一半的 batch 上做两倍的梯度步。20 步变体作为备选在上文报告 |
| 动作分布 | tanh-normal，标准差与状态无关。动作保持在 -1 到 1 之间，因此每个控制步手最多移动 0.005 m | 高斯分布，标准差为与状态无关的可学习参数（默认训练命令 seed 1 的最终 checkpoint 上三个动作分别为 0.48、0.81、0.55），不做 tanh 压缩也不裁剪。对该 checkpoint 的一次 16-env rollout 录制中，动作达到 3.2（`dy`）、7.3（`dz`）、6.4（gripper），42 % 的动作中 `dz` 大于 1。因此在 305 个地面起点回合中，手下降 0.15 m 并把方块抬进成功区间所用控制步的中位数为 18（14 到 76）。按每步 0.005 m 计，这条竖直路径至少需要 53 个控制步，中位数回合需要 58 步。在 `tip_action_limit: 1.0` 下训练的策略走的是另一条更短的路径，48 步完成抓取（seed 3），约 50 步（seed 1）；三个 seed 中有一个没有学会 |
| 相机图像中的地面 | 白色：上游以 `use_textures=False` 训练，渲染器绘制材质颜色，而其 groundplane 材质没有设置颜色 | 纯色深蓝，rgba 0.15 0.25 0.35 |
| 指垫 | 在 `modify_model` 中改为 off-white，"for increased visibility" | 黑色，与 Menagerie 模型一致 |
| 场景光源 | 仅 headlight | MuJoCo 渲染里减弱的 headlight，外加带阴影的主光 `top` 和补光 `fill`；相机图像由 uniraster 渲染，不读灯光 |
| 方块放置线标记 | 一个 plane geom | geom group 1 中的一个薄的 box geom；批量相机渲染器把 plane 视为无界，离线录制器则复制 group 0 里的 worldbody geom |
| 展示装饰 | 没有 | 地面网格线、抓取通道标线、相机支架和备用方块低台，只在 MuJoCo 的第三视角里，全部位于 `front` 相机视野之外（见“命令”） |
| NaN 终止 | 任一关节位置或速度为 NaN 时回合结束 | 没有该 term |
| `no_box_collision` | 在缩放后的 reward 构建完成后加入 metrics | 不存在 |
| value loss | 不裁剪：`clipping_epsilon_value` 默认为 `None`，配方也未设置 | 裁剪（`use_clipped_value_loss: true`），范围正负 0.3 |
| Adam epsilon | optax 默认值：Brax 只传入学习率 | PyTorch 默认值：rsl-rl 只传入学习率。没有差异 |
| 评估 | notebook 的 rollout 使用 `deterministic=True`；`ppo.train` 内部的评估默认 `deterministic_eval=False` | `uv run eval` 始终使用确定性动作 |
| 渲染网格 | Menagerie 网格 | 视觉孪生：精简网格，每个机械臂 20,114 个三角形而非 134,264，物理与碰撞不变。用 `env.scene.visual_model_file=null` 关闭 |

地面与指垫的颜色是有意为之：本文的策略使用这些图像训练和评估，而不是上游的图像。动作分布对
数值有一个后果：本文的策略被允许以数倍于上游策略的速度移动手，因此在对默认训练命令最终
checkpoint 的一次 16-env rollout 录制中，一次地面起点抓取的中位数约需 18 个控制步、约 0.9 s
（10M 预算的最终 checkpoint 为 12 个控制步、约 0.6 s）。所以本文的成功率不能与上游的数值
一一对应地比较。把动作限制在上游
的范围内并不能消除这一差距：限制约束的是手而不是策略，并且三个 seed 中有一个没有学会（见
“手部动作限制在 -1 到 1”）。视觉孪生
由 `src/unilab/assets/robots/franka/decimation_plan.json` 定义；用
`uv run python -m scripts.tools.franka_visual_twin --decimate` 重新生成，用 `--check` 把本地副本
与清单比对。见 {doc}`../../4-developer_guide/7-motion_assets`。

## 局限

- 不同 seed 到达标准的时刻不同，而且同一个 seed 也不对应同一条轨迹：cuDNN 的卷积反向不是
  逐位可复现的，停止的迭代在每次训练之间都不同。纯像素配方在上面达标的四次训练中停在第
  75 到 125 次迭代，而有一个 seed 在默认预算内没有达标：它在最后一次探测上为 3.70 %，在
  跑到上限时的最终 checkpoint 上为 50.00 % 与 51.65 %。在上限为 977 次迭代时，同一配方此前的
  各次训练停在第 100 到 150 次，在更早的两次训练中为第 200 与第 75 次，在更早的 40 步探测下
  的各次训练中为第 100 到 325 次。特权 critic 在上面停在第 50 到 125 次，在 uniraster 0.2.0
  之前的八次训练中为第 50 到 75 次，在重置边界渲染之前的八次训练中为第 75 到 250 次，在
  调整其配方的十六次训练中为第 50 到 100 次。在上限之前没有通过的策略会让训练跑完上限，
  其最后一个 checkpoint 可能离标准很远。
- 不同 seed 到达平台的时刻不同。使用 Menagerie 网格时，seed 1 只在 5.63M 到 6.14M env steps
  之间才超过 90 % 地面起点成功率；其他 seed 在 0.5M 到 3.07M 之间。
- 停止规则只在探测处结束训练，它不会让策略学得更快。探测从第 50 次迭代开始、每 25 次一次，
  因此训练最多会比策略首次通过的时刻多跑 24 次迭代：纯像素配方约 15 s，特权 critic 约
  8 s。没有一次训练在第 25 次迭代通过。通过的探测耗时 0.2 到 1.1 s，未通过的
  初筛约 0.6 s，未通过的确认约 3.5 s。
- Playground 的时间是没有在这里复现的 notebook 陈述，Playground 也没有给出其最终策略的成功率。
  相对它的加速比较的是同一款 GPU 上的训练时间，而不是到同一个标准的实测时间。
- 一次迭代中剩下的时间不容易再去掉：0.19 s 的采样，每个约 19 ms 的控制步中整批相机渲染依位姿
  不同占 4 ms 到 7 ms、物理步占 5.7 ms；以及纯像素 critic 0.44 s 的学习（特权 critic 为
  0.12 s）。在特权 critic 的一次更新中，卷积反向约占 0.12 s GPU 时间的三分之一，PPO
  更新中的小型逐元素算子约占另外三分之一。第一次迭代之前还有约 3 s 的进程时间：1 s 的
  import 与 2 s 的 env、后端和渲染器构建。
- 同一 seed 在另一款 GPU 上不是同一条轨迹。使用视觉孪生时，seed 3 在 RTX 6000D 上 1.02M 步后
  为 92.2 %，而在 RTX 4090 上同样的步数后为 0.0 %。
- 4096 个 env 的变体没有学会（0.10 %）。
- 在上游的动作范围内（`tip_action_limit: 1.0`），三个 seed 中有一个在 10M env steps 内没有学会
  抓取（0.10 %）。该配方在那里不那么可靠；这是相对于上游 tanh-normal 策略的一个未解决的差距。
- 只有一个固定相机，没有视觉随机化。这也是上游的默认设置。
- 本文的全部内容都在仿真中，不声称任何 sim-to-real 结果。
