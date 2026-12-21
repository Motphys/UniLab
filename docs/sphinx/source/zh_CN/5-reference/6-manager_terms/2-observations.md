# Observation Term

内置 observation term，由源码整理。框架级 term 在
`unilab.envs.mdp.<name>` 处重导出。

:::{only} api_ref
```{raw} html
<ul>
  <li>权威签名见 <a href="../../../api_reference/envs/index.html"><code>unilab.envs</code> API 参考</a>、
      <a href="../../../api_reference/tasks/locomotion.html"><code>unilab.tasks.locomotion</code> API 参考</a>、
      <a href="../../../api_reference/tasks/motion_tracking.html"><code>unilab.tasks.motion_tracking</code> API 参考</a>。</li>
</ul>
```
:::

:::{only} prose_only
权威签名见源码树：
[unilab/envs/mdp](https://github.com/unilabsim/UniLab/tree/main/src/unilab/envs/mdp)、
[unilab/tasks](https://github.com/unilabsim/UniLab/tree/main/src/unilab/tasks)。
:::

## 框架级（`unilab.envs.mdp.observations`）

源码：`src/unilab/envs/mdp/observations.py`。读取物理状态的 term 走
Manager 打包的 Torch read plan；传感器 term 在构造期绑定一个已存在的具名
后端传感器，后端不具备该能力时直接抛错（fail-closed）。

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - 函数 / 类
  - 参数
  - 语义
* - `base_lin_vel`
  - `unilab.envs.mdp.observations.base_lin_vel`（函数）
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 根线速度在根 body 系下的表示（3 维）。
* - `base_ang_vel`
  - `unilab.envs.mdp.observations.base_ang_vel`（函数）
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 根角速度在根 body 系下的表示（3 维）。
* - `projected_gravity`
  - `unilab.envs.mdp.observations.projected_gravity`（函数）
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 世界重力向量在根 body 系下的表示（3 维）。
* - `joint_pos_rel`
  - `unilab.envs.mdp.observations.joint_pos_rel`（函数）
  - `biased: bool = False`；
    `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 关节位置相对默认位姿；`biased=True` 时额外加上逐关节编码器偏置。
* - `joint_vel_rel`
  - `unilab.envs.mdp.observations.joint_vel_rel`（函数）
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 关节速度相对默认关节速度。
* - `last_action`
  - `unilab.envs.mdp.observations.last_action`（函数）
  - `action_name: str | None = None`
  - 动作管理器的原始动作；设置 `action_name` 时只取该具名动作 term。
* - `generated_commands`
  - `unilab.envs.mdp.observations.generated_commands`（函数）
  - `command_name: str`（必填）
  - 具名指令 term 的当前指令向量。
* - `builtin_sensor`
  - `unilab.envs.mdp.observations.builtin_sensor`（类）
  - `sensor_name: str`（必填）；`entity_name: str = "robot"`
  - 通过缓存视图读取一个已存在的后端传感器。
* - `projected_gravity_from_sensor`
  - `unilab.envs.mdp.observations.projected_gravity_from_sensor`（类）
  - `sensor_name: str`（必填；3 维朝上向量传感器）；
    `entity_name: str = "robot"`
  - 朝上向量传感器读数取负，得到投影重力（3 维）。
* - `base_ang_vel_imu_misaligned`
  - `unilab.envs.mdp.observations.base_ang_vel_imu_misaligned`（类）
  - `max_angle_deg: float = 1.0`（度）；
    `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 基座角速度叠加逐 env 恒定的 IMU 安装偏差旋转；偏差由 Manager RNG
    采样一次并在整个运行期间固定。
* - `projected_gravity_imu_misaligned`
  - `unilab.envs.mdp.observations.projected_gravity_imu_misaligned`（类）
  - `max_angle_deg: float = 1.0`（度）；
    `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - 投影重力叠加与同一 env、同一角度下
    `base_ang_vel_imu_misaligned` 相同的 IMU 安装偏差。
```

## 射线扫描（`unilab.envs.mdp.ray_observation`）

源码：`src/unilab/envs/mdp/ray_observation.py`。`RayScan` 绑定一个
UniSim 张量射线投射器（工厂名见 `RayPatternCfg.caster`，默认
`"uni_ray"`），挂接在场景 body 或 site 上，每步按声明的图样投射并返回逐
射线距离；`include_normal` / `include_hit_point` 各自为每条射线追加 3 个
值并展平。投射器能力在读阶段绑定时检查，不支持的特性 fail-closed。当前
没有随仓库发布的 owner YAML 引用 `RayScan`；覆盖见
`tests/envs/mdp/test_ray_observation.py`。

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - 函数 / 类
  - 参数
  - 语义
* - `RayScan`
  - `unilab.envs.mdp.ray_observation.RayScan`（类）
  - `ray_pattern: RayPatternCfg`（必填）
  - 按配置图样返回逐射线距离（`ray_count` 个值；启用时追加法向 / 命中
    点）。
```

`RayPatternCfg`（冻结 dataclass）声明挂接方式与图样：

```{list-table}
:header-rows: 1
:widths: 30 70

* - 字段
  - 类型 / 默认值
* - `entity_name`
  - `str`（必填）；挂接 body 所属的 entity
* - `pattern`
  - `RayRingPatternCfg | RayGridPatternCfg | RayCameraPatternCfg`（必填）
* - `max_distance`
  - `float`（必填，> 0）
* - `attachment_body_name` / `attachment_site_name`
  - `str | None`；两者必须恰好设置其一
* - `alignment`
  - `"body" | "yaw" | "world"`，默认 `"body"`
* - `caster`
  - `str`，默认 `"uni_ray"`（UniSim 公开投射器工厂名）
* - `sensor_offset`
  - 3 元浮点序列，默认 `(0.0, 0.0, 0.0)`
* - `min_distance`
  - `float = 0.0`（满足 `0 <= min_distance < max_distance`）
* - `include_normal` / `include_hit_point`
  - `bool = False`
* - `sync_geometry`
  - `bool = False`；reset 时重新同步后端持有的几何
* - `allowed_geom_names` / `allowed_tags` / `excluded_body_names` /
    `excluded_ancestor_body_names`
  - `Sequence[str] | None = None`；冷路径解析的静态射线过滤器
* - `caster_options`
  - `dict`，默认 `{}`；透传给投射器工厂
```

图样配置（均为冻结 dataclass；除注明外角度均为弧度）：

```{list-table}
:header-rows: 1
:widths: 22 40 38

* - 图样
  - 字段
  - 语义
* - `RayRingPatternCfg`
  - `num_rays: int`（必填，> 0）；`start: float`（必填）；
    `stop: float`（必填）；`pitch: float = 0.0`
  - body 局部系下一段 yaw 圆弧上的射线，共享同一俯仰角。
* - `RayGridPatternCfg`
  - `size: (float, float)`（必填，> 0）；
    `resolution: float | (float, float)`（必填，> 0）；
    `offset: (float, float) = (0.0, 0.0)`；
    `direction: (float, float, float) = (0.0, 0.0, -1.0)`（非零）
  - 局部二维含端点网格上的平行射线。
* - `RayCameraPatternCfg`
  - `width: int`（必填，> 0）；`height: int`（必填，> 0）；
    `fovy: float`（必填，角度制，范围 (0, 180)）；
    `forward: (float, float, float) = (1.0, 0.0, 0.0)`；
    `up: (float, float, float) = (0.0, 0.0, 1.0)`（须与 `forward`
    正交）
  - 显式局部系下针孔相机的单位射线方向。
```

## 相机图像（`unilab.envs.mdp.camera_observation`）

源码：`src/unilab/envs/mdp/camera_observation.py`。`CameraImage` 通过 UniSim
批量相机渲染契约（batch camera-render contract）为每个环境渲染一个固定
相机，并把展平后的图像发布在其 observation group 内。相机与视觉场景来自
公开的 `SimBackend` 渲染投影，渲染器插件由 `renderer` 指定，被渲染 body
的位姿在每次读取时从 Manager 打包的 read plan 刷新。覆盖见
`tests/envs/mdp/test_camera_observation.py` 与
`tests/envs/test_manager_based_rl_env.py`；
`tests/envs/test_mjwarp_camera_observation.py` 在 CUDA 设备上覆盖真实的
`uniraster` 渲染器。

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - 函数 / 类
  - 参数
  - 语义
* - `CameraImage`
  - `unilab.envs.mdp.camera_observation.CameraImage`（类）
  - `camera: str`（必填）；`width: int = 64`；`height: int = 64`；
    `depth: bool = False`；`far: float = 50.0`；`textures: str = "reject"`；
    `renderer: str = "uniraster"`；`renderer_options: dict = {}`；
    `reset_render_max_envs: int | None = None`
  - `height * width * channels` 个值：一行一幅 row-major 图像，RGB 取值
    `[0, 1]`；设置 `depth` 时追加以米为单位的 z 深度作为最后一个通道。
```

**布局。** term 返回 env 设备上的 `float32` 张量，形状为
`(num_envs, height * width * channels)`。每一行是一幅 row-major 的
`(height, width, channels)` 图像；通道依次为 RGB、深度。`depth` 是一个开关
而不是独立的 term，因为渲染器会把深度与 RGB 一并返回：一个 term 对应一个
相机、一个渲染器。`history_length > 1` 在同一个展平向量内按最旧帧在前的
顺序堆叠帧，`obs_groups_spec` 中的 group 形状因此保持二维。

**重置边界。** 每个控制步的读取都会渲染所有行。选定行自动重置
（selected-row autoreset）会重置一部分行，并在重置边界再读取一次该 term，
因此默认情况下这次读取为了少数几行而重新渲染整个批次。`reset_render_max_envs`
会额外绑定一个这么多行的渲染器（最多 `num_envs - 1` 行）：当 `reset` 选中的行数
不超过该值、且已经发布过完整图像时，重置边界的读取只渲染这些行，其余各行保留
已发布的图像。行数更多的重置、整批重置以及 `ResetSelection` 仍渲染所有行。不小于
`num_envs` 的取值会被截到 `num_envs - 1`，因此 owner 的容量可以原样用于 env 更少的
play 运行；只有一个 env 时没有部分重置。在 Franka
取方块视觉任务上（1024 个环境、64x64 相机、uniraster 0.2.0），128 行的重置边界渲染约耗时
1.4 ms，而整批渲染为 6.9 ms，二者都在两个设备同步之间测得。渲染器必须保证一行的图像与它所在的批次无关；
`tests/envs/test_mjwarp_camera_observation.py` 对 `uniraster` 逐位验证了这一点。

`ManagerBasedRlEnv.obs_image_spec`（或
`unilab.base.contracts.get_obs_image_spec`）把每个已发布的 group 映射到其
图像 term 的 `ImageTermLayout(name, offset, shape, history_length)` 元组，
其中 `shape` 是单帧的 channel-first 布局 `(channels, height, width)`。
`unilab.base.contracts.image_from_flat` 按 layout 把 group 中的展平图像还原
成 `(batch, channels, height, width)` 张量；帧堆叠得到
`(batch, history_length * channels, height, width)`，最旧帧在前。没有图像
term 的 env 返回空映射。

**渲染器。** 渲染器必须支持 env 设备上的张量位姿/渲染/输出能力，不匹配
时在读阶段绑定时 fail-closed。

| Env 设备 | `renderer` | 依赖 |
| --- | --- | --- |
| CPU | `"fake"` | 无。UniSim 参考渲染器，用于 CPU 运行与测试。 |
| CUDA | `"uniraster"`（默认） | 可选包 `uniraster`（`render` extra）。 |

已声明但未安装的插件抛出 `OptionalDependencyError` 并指明缺失的包。
`renderer_options` 透传给渲染器工厂，不能覆盖 `num_envs`、`num_cameras`、
`width` 或 `height`。

ROCm PyTorch 构建走 CUDA 这一行：它的设备同样是 `cuda`，ROCm 配置档也声明了
`render` extra。此时 uniraster 在第一次渲染时用主机上的 `hipcc` 为 GPU 编译
`splitspace`（见“安装”页的 ROCm 说明）；`optix` 需要 NVIDIA。

**`uniraster` 的后端。** uniraster 0.3.0 起有两个后端，由 `renderer_options.backend`
选择：`"splitspace"` 是 CUDA 光栅化器，也是 uniraster 的默认值；`"optix"` 用
NVIDIA OptiX 追踪相机光线。自 0.3.1 起两个后端渲染的图像几乎相同。`"optix"` 需要
`optix` extra（`uv sync --extra optix`：
Linux、Python 3.12 及以上）、NVIDIA GPU 和 R590 及以上的驱动，因为该后端基于
OptiX 9.1 构建；驱动过旧时渲染器会在读阶段绑定时失败。Franka 取方块视觉任务的
owner 不带 `renderer_options`，因此切换使用 Hydra 的追加形式：
`+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}`。
`env.observations` 属于 sim2sim 契约，所以在一种后端上训练的策略默认用该后端回放，
除非设置 `training.sim2sim_strict=false`。两个后端在该任务上的对比见“任务”下的
Franka 取方块页面。

新版本的 `uniraster` 也可能改变默认后端的图像。0.3.1 把它变暗了，在 Franka 取方块
任务上，用 0.3.0 训练的 checkpoint 在新图像上丢失了成功率。前后配置相同，因此 sim2sim
契约看不到这类变化：升级渲染器之后要重新评估视觉 checkpoint。

**Fail-closed 场景。** 后端没有渲染投影（当前只有 `mujoco` 与 `mjwarp`
声明了该能力）、相机名不存在、场景缺少 Manager 打包的 read plan、某个动态
body 没有出现在任何 scene entity 的 `body_names` 中，以及场景引用了纹理而
`textures="reject"`（默认值）。设置 `textures="base_color"` 可把所有纹理
压平为各自的材质颜色。

**`uniraster` 的当前限制。** 只能使用环境固定的相机（挂在偏离原点的 body
上的相机会渲染出错误的背景）；不支持纹理与透明。

**策略侧。** 当配置的 actor 或 critic 类继承自 `rsl_rl.models.CNNModel`
时，`unilab.rl.RslRlVecEnvAdapter` 会把每个图像 term 发布为独立的
`(batch, channels, height, width)` 条目，命名为 `<entry>/<term>`（例如
`policy/rgb`）；`MLPModel` 策略仍然读取展平后的像素。参见
{doc}`PPO </zh_CN/2-user_guide/2-algorithms/1-ppo>`。

## Locomotion —— 通用 term

`quadruped_gait_phase` 定义于
`src/unilab/tasks/locomotion/common/manager_terms.py`；四个特权（critic）
逐脚观测 term 定义于 `src/unilab/tasks/locomotion/common/gait_terms.py`，
对应 mjlab velocity 任务 critic 的观测。

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - 函数 / 类
  - 参数
  - 语义
* - `quadruped_gait_phase`
  - `unilab.tasks.locomotion.common.manager_terms.quadruped_gait_phase`
    （类）
  - `frequency: float = 2.0`（Hz）；
    `phase_offsets: list[float] = (0.0, 0.5, 0.5, 0.0)`；
    `command_name: str | None = None`；`command_threshold: float = 0.0`
  - 四脚相位观测，取值 [0, 1)，对角小跑步态顺序；设置 `command_name`
    后仅当指令模长超过 `command_threshold` 时推进。
* - `foot_height`
  - `unilab.tasks.locomotion.common.gait_terms.foot_height`（类）
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`（脚部 body）
  - 世界系脚部 body 高度 z，形状 `(num_envs, num_feet)`；平地上精确。
* - `foot_air_time`
  - `unilab.tasks.locomotion.common.gait_terms.foot_air_time`（类）
  - `sensor_groups: list[list[str]]`（必填）；
    `contact_threshold: float = 0.0`
  - 当前逐脚腾空时间（秒），形状 `(num_envs, num_feet)`。
* - `foot_contact`
  - `unilab.tasks.locomotion.common.gait_terms.foot_contact`（类）
  - `sensor_groups: list[list[str]]`（必填）；
    `contact_threshold: float = 0.0`
  - 逐脚接触标志（浮点），形状 `(num_envs, num_feet)`。
* - `foot_contact_forces`
  - `unilab.tasks.locomotion.common.gait_terms.foot_contact_forces`（类）
  - `sensor_groups: list[list[str]]`（必填；3 维力传感器）；
    `contact_threshold: float = 0.0`
  - 对数压缩的逐脚接触力 `sign(f) * log1p(|f|)`，形状
    `(num_envs, 3 * num_feet)`。
```

## Locomotion —— G1（`unilab.tasks.locomotion.g1.manager_terms`）

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - 函数 / 类
  - 参数
  - 语义
* - `G1GaitPhase`
  - `unilab.tasks.locomotion.g1.manager_terms.G1GaitPhase`（类）
  - `frequency: float = 1.5`（Hz）；
    `init_mode: str = "offset_phase"`（`"offset_phase"` 或
    `"independent"`）
  - 双脚步态相位（弧度，[0, 2 pi)），形状 `(num_envs, 2)`；每次 reset
    重采样，并与 G1 步态奖励 term 共享。
```

## Motion tracking（`unilab.tasks.motion_tracking.common.manager_terms`）

源码：`src/unilab/tasks/motion_tracking/common/manager_terms.py`。所有
term 按 `command_name` 解析 `MotionCommand` term，并读取其驻留设备的
carrier。

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - 函数 / 类
  - 参数
  - 语义
* - `motion_anchor_pos_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_anchor_pos_b`（函数）
  - `command_name: str`（必填）
  - 动作 anchor 相对机器人 anchor 的位置，在机器人 anchor 系下表示
    （3 维）。
* - `motion_anchor_ori_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_anchor_ori_b`（函数）
  - `command_name: str`（必填）
  - anchor 相对姿态（动作相对机器人）的 6 维旋转表示。
* - `robot_body_pos_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.robot_body_pos_b`（函数）
  - `command_name: str`（必填）
  - 机器人各 body 位置在机器人 anchor 系下表示，展平为
    `(num_envs, 3 * num_bodies)`。
* - `robot_body_ori_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.robot_body_ori_b`（函数）
  - `command_name: str`（必填）
  - 机器人各 body 姿态在机器人 anchor 系下的 6 维旋转表示，展平为
    `(num_envs, 6 * num_bodies)`。
* - `motion_joint_pos_rel`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_joint_pos_rel`（函数）
  - `command_name: str`（必填）
  - 关节位置相对默认位姿与逐回合 `joint_default_bias`。
* - `motion_joint_pos_rel_biased`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_joint_pos_rel_biased`（函数）
  - `command_name: str`（必填）
  - 在 `motion_joint_pos_rel` 基础上加入逐关节编码器偏置。
* - `MotionAnchorPositionObservation`
  - `unilab.tasks.motion_tracking.common.manager_terms.MotionAnchorPositionObservation`（类）
  - `command_name: str = "motion"`
  - 张量原生 anchor 相对动作位置（3 维），由打包场景 body 读取提供。
* - `MotionAnchorOrientationObservation`
  - `unilab.tasks.motion_tracking.common.manager_terms.MotionAnchorOrientationObservation`（类）
  - `command_name: str = "motion"`
  - 张量原生 anchor 相对动作姿态（6 维旋转表示），由打包场景 body
    读取提供。
```

## 触觉扫描（`unilab.envs.mdp.tactile_observation`）

`TactileSensorCfg` 声明 UniTac provider、实体上的安装 site、检测目标、型号参数
和所选输出字段。每个 `func=mdp.TactileScan` 的 `ObservationTermCfg` 选择一个字段。
多个 actor、critic 或其他观测组使用同一传感器配置时，共享一次 materialize、同一
接触数据批次和传感器推进。触觉字段由 ObservationManager 的观测计算阶段驱动；部分
reset 只刷新选中的环境行。

`compute(update_history=True)` 表示新的观测事件；即使物理状态未变化，也会让每个共享
传感器推进一次。`compute(update_history=False)` 命中缓存或调用 `env.get_observations()`
只读取当前结果，不推进传感器。部分 reset 会使缓存失效，只重置并重新计算选中行，其他
环境行的传感器时序状态保持不变。

输出字段只在 `TactileSensorCfg.outputs` 中声明；`model_types` 为每个安装 site 声明
硬件型号，`model_config` 只放其余 provider 专属的模型参数。传感器张量设备继承环境张量设备。若物理后端使用 CPU、传感器需要 CUDA，
将环境的 `collector_tensor_device` 设为 CUDA。`attachment_sites` 定义传感器坐标系；
可选的 `contact_body_names` 为每个 site 指定提供已声明接触传感器的 body，该 body
可以不同于 site 所属 body。

碰撞场景在后端物化和 startup events 之后绑定。设置 `sync_geometry=True` 后，UniLab
会在绑定及 reset 边界读取后端几何。Sharpa 原位更新射线几何并保留未 reset 环境的触觉
历史；HydroShear 只在全量 reset 时重建静态几何。若部分 reset 改变 HydroShear 几何，
系统会明确报错，因为重建会清除未 reset 环境的历史。

该观测项通过现有打包 `SceneTensorReadPlan` 读取 body 位姿和已声明的 body-pair
接触传感器。接触传感器按有序 body 名称解析；场景必须定义当前后端所需的接触配置。
UniLab 不会创建或猜测接触传感器。使用触觉观测前需安装所选 UniTac provider；未配置
`TactileScan` 的任务不会加载触觉 provider。

```python
from unilab.envs import mdp
from unilab.managers.observation_manager import ObservationTermCfg

tactile = mdp.TactileSensorCfg(
    sensor_type="sharpa-tacmap",
    entity_name="hand",
    attachment_sites=("thumb_pad", "index_pad"),
    target_bodies=("object",),
    outputs=("tactile_forces", "distance_along_normal"),
    model_types=("W01", "W01"),
    model_config={"map_types": ("TH", "TH")},
)

force = ObservationTermCfg(
    func=mdp.TactileScan,
    params={"tactile_sensor": tactile, "field": "tactile_forces"},
)
image = ObservationTermCfg(
    func=mdp.TactileScan,
    params={"tactile_sensor": tactile, "field": "distance_along_normal"},
)
```

`target_geom_names` 可进一步缩小碰撞检测目标。依赖接触数据的输出要求每个有序
安装 body 与目标 body 对都在场景中声明接触传感器。字段形状及物理元数据来自
`TactileSensor.describe_outputs`；图像字段会转换为 Manager 要求的 `float32`
观测载体，同时保留原始数值和维度。
