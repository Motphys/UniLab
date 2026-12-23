# Observation Terms

Built-in observation terms, compiled from source. Framework-level terms are
re-exported at `unilab.envs.mdp.<name>`.

:::{only} api_ref
```{raw} html
<ul>
  <li>Authoritative signatures: <a href="../../../api_reference/envs/index.html"><code>unilab.envs</code> API reference</a>,
      <a href="../../../api_reference/tasks/locomotion.html"><code>unilab.tasks.locomotion</code> API reference</a>,
      <a href="../../../api_reference/tasks/motion_tracking.html"><code>unilab.tasks.motion_tracking</code> API reference</a></li>
</ul>
```
:::

:::{only} prose_only
Authoritative signatures live in the source tree:
[unilab/envs/mdp](https://github.com/unilabsim/UniLab/tree/main/src/unilab/envs/mdp),
[unilab/tasks](https://github.com/unilabsim/UniLab/tree/main/src/unilab/tasks).
:::

## Framework (`unilab.envs.mdp.observations`)

Source: `src/unilab/envs/mdp/observations.py`. Terms that read the physics
state go through the Manager packed Torch read plan; sensor terms bind one
existing named backend sensor at construction and fail closed when the backend
cannot provide it.

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - Function / class
  - Parameters
  - Semantics
* - `base_lin_vel`
  - `unilab.envs.mdp.observations.base_lin_vel` (function)
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - Root linear velocity expressed in the root body frame (3).
* - `base_ang_vel`
  - `unilab.envs.mdp.observations.base_ang_vel` (function)
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - Root angular velocity expressed in the root body frame (3).
* - `projected_gravity`
  - `unilab.envs.mdp.observations.projected_gravity` (function)
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - World gravity vector expressed in the root body frame (3).
* - `joint_pos_rel`
  - `unilab.envs.mdp.observations.joint_pos_rel` (function)
  - `biased: bool = False`;
    `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - Joint positions relative to the default pose; `biased=True` additionally
    adds the per-joint encoder bias.
* - `joint_vel_rel`
  - `unilab.envs.mdp.observations.joint_vel_rel` (function)
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - Joint velocities relative to the default joint velocities.
* - `last_action`
  - `unilab.envs.mdp.observations.last_action` (function)
  - `action_name: str | None = None`
  - Raw actions of the action manager, or of one named action term when
    `action_name` is set.
* - `generated_commands`
  - `unilab.envs.mdp.observations.generated_commands` (function)
  - `command_name: str` (required)
  - Current command vector of the named command term.
* - `builtin_sensor`
  - `unilab.envs.mdp.observations.builtin_sensor` (class)
  - `sensor_name: str` (required); `entity_name: str = "robot"`
  - Reads one existing backend sensor through a cached view.
* - `projected_gravity_from_sensor`
  - `unilab.envs.mdp.observations.projected_gravity_from_sensor` (class)
  - `sensor_name: str` (required; 3-D up-vector sensor);
    `entity_name: str = "robot"`
  - Negated up-vector sensor reading, yielding projected gravity (3).
* - `base_ang_vel_imu_misaligned`
  - `unilab.envs.mdp.observations.base_ang_vel_imu_misaligned` (class)
  - `max_angle_deg: float = 1.0` (deg);
    `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - Base angular velocity rotated by a per-env constant IMU mounting
    misalignment, sampled once per env from the Manager RNG and fixed for the
    whole run.
* - `projected_gravity_imu_misaligned`
  - `unilab.envs.mdp.observations.projected_gravity_imu_misaligned` (class)
  - `max_angle_deg: float = 1.0` (deg);
    `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")`
  - Projected gravity rotated by the same per-env IMU misalignment as
    `base_ang_vel_imu_misaligned` of that env and angle.
```

## Ray scans (`unilab.envs.mdp.ray_observation`)

Source: `src/unilab/envs/mdp/ray_observation.py`. `RayScan` binds a UniSim
tensor ray caster (factory name in `RayPatternCfg.caster`, default
`"uni_ray"`) attached to a scene body or site, traces the declared pattern
every step, and returns per-ray distances; `include_normal` /
`include_hit_point` append 3 values per ray each, flattened. Caster
capabilities are checked at read-phase binding and unsupported features fail
closed. No shipped owner YAML references `RayScan` yet; coverage lives in
`tests/envs/mdp/test_ray_observation.py`.

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - Function / class
  - Parameters
  - Semantics
* - `RayScan`
  - `unilab.envs.mdp.ray_observation.RayScan` (class)
  - `ray_pattern: RayPatternCfg` (required)
  - Per-ray distances from the configured pattern
    (`ray_count` values, plus normals / hit points when enabled).
```

`RayPatternCfg` (frozen dataclass) declares the attachment and the pattern:

```{list-table}
:header-rows: 1
:widths: 30 70

* - Field
  - Type / default
* - `entity_name`
  - `str` (required); owner entity of the attachment body
* - `pattern`
  - `RayRingPatternCfg | RayGridPatternCfg | RayCameraPatternCfg` (required)
* - `max_distance`
  - `float` (required, > 0)
* - `attachment_body_name` / `attachment_site_name`
  - `str | None`; exactly one of the two must be set
* - `alignment`
  - `"body" | "yaw" | "world"`, default `"body"`
* - `caster`
  - `str`, default `"uni_ray"` (public UniSim caster factory name)
* - `sensor_offset`
  - 3-float sequence, default `(0.0, 0.0, 0.0)`
* - `min_distance`
  - `float = 0.0` (`0 <= min_distance < max_distance`)
* - `include_normal` / `include_hit_point`
  - `bool = False`
* - `sync_geometry`
  - `bool = False`; re-sync backend-owned geometry on reset
* - `allowed_geom_names` / `allowed_tags` / `excluded_body_names` /
    `excluded_ancestor_body_names`
  - `Sequence[str] | None = None`; static ray filters resolved on the cold
    path
* - `caster_options`
  - `dict`, default `{}`; forwarded to the caster factory
```

Pattern configs (all frozen dataclasses; angles in radians unless noted):

```{list-table}
:header-rows: 1
:widths: 22 40 38

* - Pattern
  - Fields
  - Semantics
* - `RayRingPatternCfg`
  - `num_rays: int` (required, > 0); `start: float` (required);
    `stop: float` (required); `pitch: float = 0.0`
  - Rays on a body-local yaw arc with one shared pitch.
* - `RayGridPatternCfg`
  - `size: (float, float)` (required, > 0);
    `resolution: float | (float, float)` (required, > 0);
    `offset: (float, float) = (0.0, 0.0)`;
    `direction: (float, float, float) = (0.0, 0.0, -1.0)` (nonzero)
  - Parallel rays on an inclusive two-dimensional local grid.
* - `RayCameraPatternCfg`
  - `width: int` (required, > 0); `height: int` (required, > 0);
    `fovy: float` (required, degrees in (0, 180));
    `forward: (float, float, float) = (1.0, 0.0, 0.0)`;
    `up: (float, float, float) = (0.0, 0.0, 1.0)` (orthogonal to `forward`)
  - Unit ray directions for a pinhole camera in an explicit local frame.
```

## Camera images (`unilab.envs.mdp.camera_observation`)

Source: `src/unilab/envs/mdp/camera_observation.py`. `CameraImage` renders one
fixed camera for every environment through the UniSim batch camera-render
contract and publishes the flattened image inside its observation group. The
camera and the visual scene come from the public `SimBackend` render
projection, the renderer plugin is named by `renderer`, and the poses of the
rendered bodies are refreshed from the Manager packed read plan on every read.
Coverage lives in `tests/envs/mdp/test_camera_observation.py` and
`tests/envs/test_manager_based_rl_env.py`; `tests/envs/test_mjwarp_camera_observation.py`
covers the real `uniraster` renderer on a CUDA device.

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - Function / class
  - Parameters
  - Semantics
* - `CameraImage`
  - `unilab.envs.mdp.camera_observation.CameraImage` (class)
  - `camera: str` (required); `width: int = 64`; `height: int = 64`;
    `depth: bool = False`; `far: float = 50.0`; `textures: str = "reject"`;
    `renderer: str = "uniraster"`; `renderer_options: dict = {}`;
    `reset_render_max_envs: int | None = None`
  - `height * width * channels` values: a row-major image with RGB in
    `[0, 1]`, plus z-depth in metres as the last channel when `depth` is set.
```

**Layout.** The term returns `float32` of shape
`(num_envs, height * width * channels)` on the env device. One row is one
row-major `(height, width, channels)` image; channels are RGB, then depth.
`depth` is a flag rather than a sibling term because the renderer returns depth
alongside RGB, so one term keeps one renderer per camera. `history_length > 1`
stacks frames oldest first inside the same flat vector, which keeps the
two-dimensional group shape of `obs_groups_spec`.

**Reset boundary.** Every per-step read renders all rows. The selected-row
autoreset of a control step resets some rows and reads the term once more at the
reset boundary, so by default that second read renders the whole batch for the
sake of a few rows. `reset_render_max_envs` binds a second renderer of that many
rows, cut to `num_envs - 1`: when `reset` selected at most that many rows and a
full image is already published, the reset-boundary read renders only those rows
and every other row keeps its published image. A larger reset, a full reset, and
a `ResetSelection` render every row. A value of `num_envs` or more is cut to
`num_envs - 1`, so an owner's capacity carries over to a play run of fewer
environments; one environment has no partial reset. On the Franka pick-cube
vision task (1024 environments, a
64x64 camera, uniraster 0.2.0) the reset-boundary render of 128 rows costs about
1.4 ms against 6.9 ms for the whole batch, measured between two device syncs.
The renderer must keep the image of a row independent
of the batch it is rendered in; `tests/envs/test_mjwarp_camera_observation.py`
checks that for `uniraster` bit for bit.

`ManagerBasedRlEnv.obs_image_spec` (or `unilab.base.contracts.get_obs_image_spec`)
maps every published group to its image terms as
`ImageTermLayout(name, offset, shape, history_length)` tuples, where `shape`
is the channel-first `(channels, height, width)` of one frame.
`unilab.base.contracts.image_from_flat` turns one layout of the flat group into
a `(batch, channels, height, width)` tensor; a frame stack becomes
`(batch, history_length * channels, height, width)` with the oldest frame
first. An env without image terms publishes an empty mapping.

**Renderers.** The renderer must support the tensor pose/render/output profile
of the env device; a mismatch fails closed at read-phase binding.

| Env device | `renderer` | Requires |
| --- | --- | --- |
| CPU | `"fake"` | Nothing. UniSim reference renderer, for CPU runs and tests. |
| CUDA | `"uniraster"` (default) | The optional `uniraster` package (`render` extra). |

A declared plugin whose package is not installed raises `OptionalDependencyError`
naming the package. `renderer_options` are forwarded to the renderer factory
and may not override `num_envs`, `num_cameras`, `width` or `height`.

A ROCm PyTorch build takes the CUDA row: its devices are `cuda` as well, and the
ROCm profile declares the `render` extra. uniraster then compiles `splitspace` for
the GPU with the host's `hipcc` at the first render (see the ROCm notes under
Installation); `optix` needs NVIDIA.

**Backend of `uniraster`.** uniraster 0.3.0 and later ship two backends, selected with
`renderer_options.backend`: `"splitspace"`, the CUDA rasterizer and uniraster's
default, and `"optix"`, which traces the camera rays with NVIDIA OptiX. Since 0.3.1
the two render nearly the same image. `"optix"`
needs the `optix` extra (`uv sync --extra optix`: Linux, Python 3.12 or newer), an
NVIDIA GPU and an R590 driver or later, because the backend is built against
OptiX 9.1; on an older driver the renderer fails at read-phase binding. The
Franka pick-cube vision owners carry no `renderer_options`, so the switch takes
Hydra's append form:
`+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}`.
`env.observations` is part of the sim2sim contract, so a policy trained on one
backend plays with that backend unless `training.sim2sim_strict=false`. The
Franka pick-cube page under Tasks compares the two backends on that task.

A new version of `uniraster` can change the image of the default backend as well.
0.3.1 made it darker, and on the Franka pick-cube task the checkpoints trained on
0.3.0 lost success on the new image. The configuration is the same before and
after, so the sim2sim contract does not see such a change: evaluate a vision
checkpoint again after a renderer upgrade.

**Fail-closed cases.** A backend without the render projection (only `mujoco`
and `mjwarp` declare it), an unknown camera, a scene without the Manager packed
read plan, a dynamic body that no scene entity lists in its `body_names`, and a
scene that references a texture while `textures="reject"` (the default). Set
`textures="base_color"` to flatten every texture to its material colour.

**Current limits of `uniraster`.** Use environment-fixed cameras only (a camera
mounted on a body away from the origin renders a wrong background), and expect
neither textures nor transparency.

**Policies.** `unilab.rl.RslRlVecEnvAdapter` publishes every image term as its
own `(batch, channels, height, width)` entry named `<entry>/<term>` (for
example `policy/rgb`) when the configured actor or critic class derives from
`rsl_rl.models.CNNModel`; `MLPModel` policies keep reading the flattened
pixels. See {doc}`PPO </en/2-user_guide/2-algorithms/1-ppo>`.

## Locomotion — shared terms

`quadruped_gait_phase` is defined in
`src/unilab/tasks/locomotion/common/manager_terms.py`; the four privileged
per-foot terms are defined in
`src/unilab/tasks/locomotion/common/gait_terms.py` and mirror the mjlab
velocity-task critic observations.

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - Function / class
  - Parameters
  - Semantics
* - `quadruped_gait_phase`
  - `unilab.tasks.locomotion.common.manager_terms.quadruped_gait_phase`
    (class)
  - `frequency: float = 2.0` (Hz);
    `phase_offsets: list[float] = (0.0, 0.5, 0.5, 0.0)`;
    `command_name: str | None = None`; `command_threshold: float = 0.0`
  - Four-foot phase observation in [0, 1) with the diagonal-trot ordering;
    advances only while the command norm exceeds `command_threshold` when
    `command_name` is set.
* - `foot_height`
  - `unilab.tasks.locomotion.common.gait_terms.foot_height` (class)
  - `asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")` (foot bodies)
  - World-frame foot body z, shape `(num_envs, num_feet)`; exact on flat
    terrain.
* - `foot_air_time`
  - `unilab.tasks.locomotion.common.gait_terms.foot_air_time` (class)
  - `sensor_groups: list[list[str]]` (required);
    `contact_threshold: float = 0.0`
  - Current per-foot air time in seconds, shape `(num_envs, num_feet)`.
* - `foot_contact`
  - `unilab.tasks.locomotion.common.gait_terms.foot_contact` (class)
  - `sensor_groups: list[list[str]]` (required);
    `contact_threshold: float = 0.0`
  - Per-foot contact flag as float, shape `(num_envs, num_feet)`.
* - `foot_contact_forces`
  - `unilab.tasks.locomotion.common.gait_terms.foot_contact_forces` (class)
  - `sensor_groups: list[list[str]]` (required; 3-D force sensors);
    `contact_threshold: float = 0.0`
  - Log-compressed per-foot contact forces `sign(f) * log1p(|f|)`, shape
    `(num_envs, 3 * num_feet)`.
```

## Locomotion — G1 (`unilab.tasks.locomotion.g1.manager_terms`)

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - Function / class
  - Parameters
  - Semantics
* - `G1GaitPhase`
  - `unilab.tasks.locomotion.g1.manager_terms.G1GaitPhase` (class)
  - `frequency: float = 1.5` (Hz); `init_mode: str = "offset_phase"`
    (`"offset_phase"` or `"independent"`)
  - Two-foot gait phase in radians in [0, 2 pi), shape `(num_envs, 2)`;
    phases are resampled per reset and shared with the G1 gait reward terms.
```

## Motion tracking (`unilab.tasks.motion_tracking.common.manager_terms`)

Source: `src/unilab/tasks/motion_tracking/common/manager_terms.py`. All terms
resolve the `MotionCommand` term named by `command_name` and read its
device-resident carriers.

```{list-table}
:header-rows: 1
:widths: 15 27 33 25

* - Term
  - Function / class
  - Parameters
  - Semantics
* - `motion_anchor_pos_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_anchor_pos_b`
    (function)
  - `command_name: str` (required)
  - Motion anchor position relative to the robot anchor, expressed in the
    robot anchor frame (3).
* - `motion_anchor_ori_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_anchor_ori_b`
    (function)
  - `command_name: str` (required)
  - Relative anchor orientation (motion w.r.t. robot) as a 6-D rotation
    representation.
* - `robot_body_pos_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.robot_body_pos_b`
    (function)
  - `command_name: str` (required)
  - Robot body positions in the robot anchor frame, flattened to
    `(num_envs, 3 * num_bodies)`.
* - `robot_body_ori_b`
  - `unilab.tasks.motion_tracking.common.manager_terms.robot_body_ori_b`
    (function)
  - `command_name: str` (required)
  - Robot body orientations in the robot anchor frame as 6-D rotations,
    flattened to `(num_envs, 6 * num_bodies)`.
* - `motion_joint_pos_rel`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_joint_pos_rel`
    (function)
  - `command_name: str` (required)
  - Joint positions relative to the default pose and the per-episode
    `joint_default_bias`.
* - `motion_joint_pos_rel_biased`
  - `unilab.tasks.motion_tracking.common.manager_terms.motion_joint_pos_rel_biased`
    (function)
  - `command_name: str` (required)
  - `motion_joint_pos_rel` plus the per-joint encoder bias.
* - `MotionAnchorPositionObservation`
  - `unilab.tasks.motion_tracking.common.manager_terms.MotionAnchorPositionObservation`
    (class)
  - `command_name: str = "motion"`
  - Tensor-native anchor-relative motion position (3), served by the packed
    scene body read.
* - `MotionAnchorOrientationObservation`
  - `unilab.tasks.motion_tracking.common.manager_terms.MotionAnchorOrientationObservation`
    (class)
  - `command_name: str = "motion"`
  - Tensor-native anchor-relative motion orientation as 6-D rotation, served
    by the packed scene body read.
```

## Tactile scans (`unilab.envs.mdp.tactile_observation`)

`TactileSensorCfg` declares a UniTac provider, an entity's attachment sites,
target bodies, provider options, and selected output fields. Each
`ObservationTermCfg` with `func=mdp.TactileScan` selects one field. Terms that
reuse the same sensor config share one materialized sensor, contact batch, and
advance across actor, critic, and other observation groups. Tactile fields
update when the ObservationManager computes observations; a selected reset
refreshes only those environment rows.

`compute(update_history=True)` starts a new observation event and advances each
shared sensor once, including when the physics state has not changed. A cache
hit from `compute(update_history=False)` or `env.get_observations()` reads the
current result without advancing. A partial reset invalidates that result,
resets and recomputes only the selected rows, and leaves other rows' sensor
history unchanged.

Declare output selection only in `TactileSensorCfg.outputs`; `model_types`
declares the hardware model for each attachment site, while `model_config`
holds the remaining provider-specific model parameters. Sensor tensors inherit the
environment tensor device. To run a CUDA sensor with a CPU physics backend,
set the environment's `collector_tensor_device` to CUDA. `attachment_sites`
define sensor frames; `contact_body_names` optionally names the bodies whose
authored contact sensors feed each frame, which may differ from the frame's
owning body.

Collision scenes bind after backend materialization and startup events. Set
`sync_geometry=True` to read backend geometry at bind and reset boundaries.
Sharpa updates its ray geometry in place, preserving unreset tactile history;
HydroShear rebuilds its static geometry only for a full reset. A partial reset
that changes HydroShear geometry fails explicitly because rebuilding would
clear history for unreset environments.

The term uses the existing packed `SceneTensorReadPlan` for body poses and
authored body-pair contact sensors. Contact sensors are resolved by ordered
body names; the scene must define the backend-specific contact profile required
by the selected backend. UniLab does not create or infer contact sensors.
Install the selected UniTac provider package to use tactile terms; tasks that
do not configure `TactileScan` do not load a provider.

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

`target_geom_names` can narrow the collision target set. Contact-dependent
outputs require authored contact sensors for each ordered attachment-body and
target-body pair. Provider field shapes and physical metadata come from
`TactileSensor.describe_outputs`; image fields are converted to the Manager's
required `float32` observation carrier while retaining their original numeric
values and dimensions.
