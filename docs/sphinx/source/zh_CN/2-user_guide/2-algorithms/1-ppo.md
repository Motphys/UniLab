# PPO

PPO 是默认的同步 on-policy 训练路径。它使用 `src/unilab/scripts/train_rsl_rl.py`，从
`src/unilab/conf/ppo/config.yaml` 组合配置，并直接驱动上游 RSL-RL（rsl-rl-lib）：
`unilab.rl.RslRlVecEnvAdapter` 把 env 适配到 RSL-RL 的 `VecEnv` 契约，
由 RSL-RL 自己的 `OnPolicyRunner` 训练 `rsl_rl.algorithms:PPO`。配置采用 RSL-RL v5
原生 schema —— `algo.actor:` / `algo.critic:` 模型块（如
`class_name: rsl_rl.models.MLPModel`、`hidden_dims`、`obs_normalization`），外加
`algo.algorithm:` 块（`class_name: rsl_rl.algorithms:PPO`）。

## 快速开始

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco
uv run train --algo ppo --task go2_joystick_flat --sim mujoco training.no_play=true
```

## 常用 Override

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.num_envs=2048 \
  algo.max_iterations=300 \
  training.no_play=true
```

使用 `uv run eval` 进行检查点回放：

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1
```

日志按 `algo.algo_log_name` 分组；`src/unilab/conf/ppo/config.yaml` 中的默认值为
`rsl_rl_ppo`。

### 回合报告、无渲染评估与录制上限

playback 会收集 Manager-Based env 发布的各 termination term 回合计数
（`Episode_Termination/<term>`）与回合指标（`Episode_Metrics/<name>`）。playback
结束后，`train` 和 `eval` 把它们打印为回合报告，并在 checkpoint 旁保存为
`play_episode_report.json`。只统计已完结的回合。

- 在 `eval` 下使用 `--render-mode none` 无需渲染器即可评估。策略以确定性动作在
  `training.play_env_num` 个环境上运行 `training.play_steps` 步，只写出报告。
  大样本成功率统计请使用这种方式。若要每个环境恰好一个回合，把
  `training.play_steps` 设为略高于单个回合的步数上限。
- `--render-mode record` 把 `training.play_env_num` 个环境录制为视频，写入运行
  目录。一次录制最多显示 64 个环境；更大的网格会在任何渲染开始前失败，错误信息
  会指出 `training.play_env_num` 与 `training.play_render_mode`。

```bash
uv run eval --algo ppo --task go2_joystick_flat --sim mujoco --load-run -1 \
  --render-mode none training.play_env_num=1024 training.play_steps=200
```

### 在达到成功标准时停止

固定的步数预算会让训练在策略已经达到任务的成功标准之后继续运行。
`training.stop_on_success` 让训练在达到标准时结束；`algo.max_iterations` 与
`training.num_timesteps` 仍然是上限。`franka_pick_cube_vision` owner 的设置如下：

```yaml
training:
  stop_on_success:
    success_metric: floor_start_success  # 必填：reduce 为 last 的回合指标
    cohort_metric: bootstrapped          # 可选：在标准不计入的行上为 1.0
    threshold: 0.99                      # 结束训练的 cohort 成功率
    warmup_iterations: 50                # 第一次探测的迭代
    interval: 25                         # 两次探测之间的迭代数
    steps: 40                            # 初筛的控制步数
    confirm_steps: 210                   # 可选，与 confirm_rate 成对：接近阈值的初筛延伸到的步数
    confirm_rate: 0.90                   # 初筛成功率到此值以上即继续确认
```

从 `warmup_iterations` 起，每隔 `interval` 次迭代，runner 在某次迭代的第一个动作处
暂停：重置环境，让确定性策略运行。每个环境开始一个回合；某一行的第一个探测回合以
`success_metric` 置位结束时，该行计为成功。第一步上 `cohort_metric` 读数为 `1.0` 的行
不计入分子和分母；不设 `cohort_metric` 时所有行都计入。探测结束时回合仍在进行的行不计
为成功。

初筛持续 `steps` 个控制步。不设 `confirm_steps` 时它就是整个探测。设置 `confirm_steps`
与 `confirm_rate` 后，低于 `threshold` 但不低于 `confirm_rate` 的初筛会继续到
`confirm_steps`，此时较晚成功的回合也计入，与完整的评估一致。把这个步数设为评估的步数：
`franka_pick_cube_vision` 的评估运行 210 步。结论一旦确定探测立即结束：成功数达到阈值，
或仍在运行的回合已无法弥补失败数，因此通过的探测很短。

成功率达到 `threshold` 时，runner 保存最后一个已完成迭代的 checkpoint
`model_<iteration>.pt` 并结束训练：`run_summary.json` 中写入
`completion_reason: success_criterion_met` 与最后一次探测 `success_probe`（含其控制步数，
以及在初筛之后继续确认时的初筛成功率），之后不再回放。每次探测都记录为 TensorBoard 标量
`Train/success_probe_rate`，并在日志中打印一行。探测未通过时，训练从探测留下的状态继续；
探测不产生训练数据，其回报不进入回合统计。

默认值 `null` 保持步数预算。指标不存在，或其 `reduce` 不是 `last`，会在第一次迭代之前
报错；只设 `confirm_steps` 而不设 `confirm_rate`、确认步数不长于初筛、或比率不在
`(0, 1]` 内，同样报错。该规则只支持单进程：与多于一个 rank 同时使用时，训练开始前即报错。

## 单机多卡训练

`CUDA_VISIBLE_DEVICES`（每个 rank 一项）打开 RSL-RL 的同步数据并行 PPO：

```bash
export CUDA_VISIBLE_DEVICES=<gpu-a>,<gpu-b>
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  training.no_play=true

uv run train --algo ppo --task g1_motion_tracking --sim mujoco \
  training.no_play=true
```

`CUDA_VISIBLE_DEVICES` 是唯一的 GPU 拓扑来源。父进程列表可以包含物理序号、UUID 或
MIG token；torchrun 为每个 worker 重映射成单卡可见，因此每个 rank 内部都使用本地
`cuda:0`。`training.device` 仅保留为显式单设备覆盖，不能替代 rank-local 可见性。

对 IsaacGym、IsaacSim 和 Genesis owner，同一拓扑也会传给环境仿真器。Genesis 会在
`gs.init` 前选择每个进程的 session 设备。

`algo.num_envs` 是**每个 rank** 的环境数，不是全局预算。设 rank 数为 `W`、配置
环境数为 `N`、rollout 长度为 `T`：

```text
每 rank 每轮样本数 = N * T
全局每轮样本数     = W * N * T
```

每个 rank 独立持有 env、policy copy 和 rollout storage；rollout、GAE、advantage
normalization 与 mini-batch shuffle 都留在本地。RSL-RL 在启动时广播 rank 0 的模型
状态，并在每个 PPO mini-batch backward 后平均梯度。rank `i` 使用
`algo.seed + i`。`training.num_timesteps` 按全局样本预算解释，因此推导 iteration
数时使用 `W * N * T`。

只有 rank 0 写 TensorBoard/W&B、checkpoint、`run_config.json` 与
`run_summary.json`；所有 rank 销毁 process group 后，才由 rank 0 可选进入
playback。`run_summary.json` 记录 world size、每 rank/全局环境数、每轮样本数和
聚合训练吞吐率。RSL-RL 的 `Perf/total_fps` 同样是全局 samples/s；reward 与
episode 统计仍是 rank 0 的本地视角。

RSL-RL 启动后不会同步 observation normalizer buffer 或环境 curriculum 状态。因此，
启用 observation normalization（`algo.actor.obs_normalization`，包括当前 Go2 flat owner）的 task 保留 rank-local
统计，checkpoint 保存 rank 0 的副本。这是上游 RSL-RL 的分布式语义，不是先拼接
全局 rollout 再训练的 PPO。

集成 launcher 只覆盖单机。仓库已有 `go2_joystick_flat` 与
`g1_motion_tracking` 的双卡 MuJoCo smoke；这不构成多机或 Motrix 多卡 support
声明。launcher 设置 NCCL 兼容默认值 `NCCL_P2P_DISABLE=1`、
`NCCL_SHM_DISABLE=1`，用户显式环境变量优先。

## 相机观测

任务通过 `mdp.CameraImage` 把相机图像加入 observation group（参数与渲染器
选择见 {doc}`observation term </zh_CN/5-reference/6-manager_terms/2-observations>`）：

```yaml
env:
  observations:
    policy:
      terms:
        rgb:
          func: unilab.envs.mdp.CameraImage
          params:
            camera: wrist
            width: 64
            height: 64
            renderer: uniraster
```

图像保持展平，留在 `(num_envs, dim)` 的 observation group 内。要以图像形式
消费它，需要把 actor（或 critic）的模型类设为 `rsl_rl.models.CNNModel`，并在
`algo.obs_groups` 中列出图像条目：

```yaml
algo:
  obs_groups:
    actor: [policy, policy/rgb]
    critic: [policy, policy/rgb]
  actor:
    class_name: rsl_rl.models.CNNModel
    cnn_cfg: {output_channels: [32], kernel_size: [3], stride: [2], padding: zeros}
  critic:
    class_name: rsl_rl.models.CNNModel
    cnn_cfg: {output_channels: [32], kernel_size: [3], stride: [2], padding: zeros}
```

`unilab.rl.RslRlVecEnvAdapter` 把每个图像 term 发布为独立的
`(batch, channels, height, width)` 条目，命名为 `<entry>/<term>`，其中
`<entry>` 为 `actor`、`policy` 或 `critic`；对应的列会从 group 向量中移除。
`history_length > 1` 时条目形状为
`(batch, history_length * channels, height, width)`，最旧帧在前。`MLPModel`
actor 或 critic 仍读取展平后的像素，因此现有任务不受影响。训练与
`uv run eval` 会根据配置的模型类自动推导，无需其他设置。

渲染器跟随 env 设备：CPU 上为 `fake`，CUDA 上为 `uniraster`（默认值；通过
`render` extra 安装）。

## 配置参考

默认值以 `src/unilab/conf/ppo/config.yaml` 为准；所有字段都可以在命令行上 override：

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  algo.algorithm.lam=0.92 \
  algo.algorithm.entropy_coef=0.005
```

### 训练效率

| Override key | 类型 | 默认值 | 实际影响 |
| --- | --- | --- | --- |
| `algo.num_envs` | int | 4096 | 每个 rank 的并行环境数（go2_joystick_flat/mujoco owner 设为 1024） |
| `algo.num_steps_per_env` | int | 24 | 每个环境的 rollout 长度；每轮迭代样本数 = num_envs × 该值 |
| `algo.max_iterations` | int | 101 | 训练迭代数（go2 owner 设为 151） |
| `algo.save_interval` | int | 100 | checkpoint 保存间隔（迭代数） |
| `algo.algorithm.num_learning_epochs` | int | 5 | 每批采集数据上的 SGD epoch 数 |
| `algo.algorithm.num_mini_batches` | int | 4 | 每个 epoch 的 mini-batch 数 |
| `algo.seed` | int | 1 | 基础随机种子；rank `i` 使用 `seed + i` |
| `training.device` | str / null | null | 显式单设备覆盖；null = 自动放置 |
| `training.log_interval` | int | 1 | TensorBoard/W&B 标量上报间隔（迭代数） |

### 策略性能

| Override key | 类型 | 默认值 | 实际影响 |
| --- | --- | --- | --- |
| `algo.algorithm.gamma` | float | 0.99 | 折扣因子 |
| `algo.algorithm.lam` | float | 0.95 | GAE lambda；调小以偏差换方差 |
| `algo.algorithm.entropy_coef` | float | 0.01 | 熵奖励系数（go2 owner 降为 1e-3） |
| `algo.algorithm.learning_rate` | float | 1e-3 | Adam 学习率；adaptive schedule 下为初始值（go2 owner 设为 3e-4） |
| `algo.algorithm.schedule` | str | adaptive | 学习率 schedule；`adaptive` 将 KL 拉向 `desired_kl` |
| `algo.algorithm.desired_kl` | float | 0.01 | adaptive 学习率 schedule 的 KL 目标 |
| `algo.algorithm.clip_param` | float | 0.2 | PPO surrogate 裁剪范围 |
| `algo.algorithm.value_loss_coef` | float | 1.0 | value loss 项的权重 |
| `algo.algorithm.use_clipped_value_loss` | bool | true | 像策略目标一样裁剪 value target |
| `algo.algorithm.max_grad_norm` | float | 1.0 | 梯度范数裁剪 |
| `algo.actor.hidden_dims` | list[int] | [512, 256, 128] | 策略 MLP 各层宽度 |
| `algo.actor.activation` | str | elu | 策略 MLP 激活函数 |
| `algo.actor.obs_normalization` | bool | false | 归一化策略观测（go2 owner 开启） |
| `algo.actor.distribution_cfg.init_std` | float | 1.0 | 高斯动作初始标准差（go2 owner 设为 0.5） |
| `algo.critic.hidden_dims` | list[int] | [512, 256, 128] | Critic MLP 各层宽度 |
| `algo.critic.obs_normalization` | bool | false | 归一化 critic 观测（go2 owner 开启） |

### 训练运行（`training:` 段）

| Override key | 类型 | 默认值 | 实际影响 |
| --- | --- | --- | --- |
| `training.no_play` | bool | false | 训练结束后跳过策略回放 |
| `training.play_only` | bool | false | 跳过训练，只回放已有 checkpoint |
| `training.tf32_matmul` | str | ieee | learner FP32 矩阵乘后端；`tf32` 启用 tensor core 并自动回退 IEEE |
| `training.nan_guard.enabled` | bool | true | 检测非有限张量并转储诊断信息 |
| `training.nan_guard.check_interval` | int | 32 | NaN 检查之间的 env step 数 |
| `env.finite_validation_interval` | int | 32 | 每个批量有限性检查轮询周期的步数（env 持有的校验严格度） |
| `training.collector_tensor_device` | str | auto | collector 侧张量设备；`auto` 跟随 learner |
| `training.logger` | str | tensorboard | 标量日志后端（`tensorboard` 或 `wandb`） |
| `training.num_timesteps` | int / null | null | 全局样本预算；设置后覆盖推导出的迭代数 |
| `training.stop_on_success` | mapping / null | null | 确定性探测通过某个成功指标时结束训练；`success_metric` 必填，其余键有默认值（见“在达到成功标准时停止”） |

### Reward 权重

Reward 项位于任务 owner YAML 的 `reward:` 段 —— 每项一个块，含 `func`、`weight`
与 `params`（示例：`src/unilab/conf/ppo/task/go2_joystick_flat/base.yaml`）。调整某个
项可以编辑该 owner YAML，也可以在命令行覆盖其权重：

```bash
uv run train --algo ppo --task go2_joystick_flat --sim mujoco \
  reward.tracking_lin_vel.weight=1.5 \
  reward.action_rate.weight=-0.01
```

各项名称与默认权重因任务而异；请查看所训练任务 owner YAML 的 `reward:` 段
（`src/unilab/conf/ppo/task/<task>/base.yaml`）。
