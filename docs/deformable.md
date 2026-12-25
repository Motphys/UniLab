# Portable deformable training

This task requires the FEM contract in the paired UniSim development build. The published 2.13.0 wheel cannot create these meshes. Soft-body support covers finite element meshes only.

The `soft_gripper_lift` task uses an authored MJCF articulation and a tetrahedral object in the same UniSim `SceneCfg`. Its position-controlled gripper has three actuators, and the actor and critic observe joint state and all four soft nodes' positions and velocities. The reward measures the lowest point of the deformable object above the ground.

Use a UniSim checkout with the coupled deformable adapters installed. From the UniLab checkout:

```bash
uv sync --frozen
uv pip install -e "/path/to/unisim[newton]"
uv run --no-sync train --algo ppo --task soft_gripper_lift --sim newton \
  algo.num_envs=2 algo.max_iterations=1
```

The model and mesh declaration are included in the repository. The default two-environment configuration serves as a small integration fixture. For longer training, increase `algo.max_iterations`.

The Newton adapter provides device-resident deformable views through `SimBackend.get_deformable_views`. The same interface is available to observation and reward terms; external nodal loads are set through `SimBackend.set_deformable_force_tensor`. The Manager environment's `reset_scene_to_default` event restores both joint and nodal state in the selected environment rows.

The same tetrahedral task has an Isaac Sim 5.1 owner. With an Isaac Sim and IsaacLab worker installed separately, select its Python interpreter through `UNISIM_ISAACSIM_PYTHON` and run:

```bash
uv run --no-sync train --algo ppo --task soft_gripper_lift --sim isaacsim \
  algo.num_envs=2 algo.max_iterations=1
```

The Isaac owner enables CUDA IPC for device-resident rigid and deformable observations. Native nodal force control is available on Newton; Isaac Sim publishes deformable state into GPU IPC buffers and supports selected nodal state commits.

The libuipc owner uses the CUDA-enabled `pyuipc` runtime in the UniLab Python environment. The GPU solver and policy communicate through an explicit packed host bridge that publishes stable CUDA observation buffers. Install the optional runtime and run the same task.

```bash
uv pip install pyuipc==1.0.1
uv run --no-sync train --algo ppo --task soft_gripper_lift --sim libuipc \
  algo.num_envs=2 algo.max_iterations=1
```

The owner selects a CUDA learner and routes its rank-local device to the libuipc engine. Native solver-memory aliasing is a separate capability from the stable public CUDA state buffers. Joint efforts and selected resets use measured host staging with the official wheel, while state readback uses native GPU-to-GPU copies. The Manager episode reset restores the selected rigid and soft rows together, and the deformable force interface stages CUDA node forces through the native host setter.

The companion libuipc SDK extension provides native CUDA buffer setters for joint efforts, affine-body and FEM state, and FEM forces. Install a build exposing these features and opt into the direct device profile with `env.libuipc_device_io=true`. UniLab routes the solver to the learner's rank-local CUDA device without a host-bridge carrier. For a separate SDK installation, provide its Python package directory on `PYTHONPATH`.

```bash
PYTHONPATH=/path/to/extended/libuipc/site-packages \
  uv run --no-sync train --algo ppo --task soft_gripper_lift --sim libuipc \
  env.libuipc_device_io=true algo.num_envs=8 algo.max_iterations=1
```

The direct profile copies native state into stable CUDA tensors and submits effort, reset-state and node-force payloads device-to-device. The selected reset API may read back row indices to determine native ranges. Requesting direct device I/O with the unextended official SDK produces a capability error.

## Local training validation

All three owners completed a PPO rollout and optimizer update on an NVIDIA RTX 4090 with Python 3.12 and locked PyTorch 2.14.0+cu130. Newton 1.5.1 collected 256 steps using 32 environments. Isaac Sim 5.1 with IsaacLab 2.3 collected 64 steps using eight environments and a separate Python 3.11 worker. libuipc collected 64 steps using eight environments both with the official 1.0.1 host-ingress profile and with the rebuilt SDK's direct device profile. Each run saved `model_0.pt` and local TensorBoard events. The two-environment Manager smoke tests also verified device-view address stability and selected rigid/deformable reset isolation. The libuipc rollouts additionally exercised persistent node forces and measured device-to-device state transfers. For the native device profile, the measured force submission and step boundaries performed zero device-to-host transfers.

To reproduce the PPO smoke runs, replace `algo.num_envs=2` in the commands above with `32` for Newton or `8` for Isaac Sim and libuipc. These checks cover rollout and learning integration. Grasp success requires a longer training evaluation.

## Backend-neutral deformable observations in the EnJade grasp tasks

`franka_grasp_cloth` and `wuji_grasp_ball` read the cloth and ball through the derived deformable named sensors that every coupled UniSim adapter serves, instead of the EnJade-private `deformable` and `vertex_position` sensor kinds. The policy observation terms bind `deformable:cloth` / `deformable:ball` (a 12-value nodal summary: centroid, mean velocity, element-wise minimum and maximum) and `vertex:cloth:2` (one node position) through the ordinary `builtin_sensor` term and the packed read plan. `GraspReward` takes `mesh_name` and `edge_vertex` so the reward reads the same names. Only the fingertip offsets still need EnJade link sensors (`first`, `second`), because the portable tracked-body sensors report link origins rather than a grasp point offset.

The Franka task now follows the existing `FrankaPickCubeState` interaction pattern: `scene_grasp_cloth.xml` uses the Franka MJCF asset, fingertip sites are ordinary `framepos` sensors, and the cloth is produced by `unilab.base.deformables.cloth_grid` as a `DeformableMesh`. The FEM task uses a nine-actuator Franka variant with one actuator per joint (the pick-cube asset keeps its mimic-coupled eight-actuator variant), so MJCF and URDF-backed EnJade expose the same action names. The same `base.yaml` has been exercised on MJWarp and EnJade; Newton, libuipc and Isaac Sim owners inherit the same scene declaration.

The Wuji task uses the vendor `wuji-hand-description` 0.2.4 MJCF and meshes (MIT, vendored under `assets/robots/wuji/`) without modifying the vendor files. UniSim's `root_mode="prismatic"` mounts that clean-rooted hand on a compiler-created vertical rail whose `lift` joint is an ordinary Manager/action joint. The ball is generated by `unilab.base.deformables.delaunay_ball` as 158 nodes and 517 tetrahedra. The same scene path is available to MJWarp and EnJade; EnJade uses its native `Model.mesh` tetrahedral construction after the MJCF bridge.

Newton's pinned local runtime path is validated at the UniSim contract level with `newton==1.5.1`, `warp-lang==1.17.0`, `mujoco==3.11.0` and `mujoco-warp==3.11.0`; the coupled FEM state/force/reset tests pass. Isaac Sim requires the mapped `entity_assets` scene form and `tensor_cuda_ipc`; its available local runtime reaches worker materialization but the MJCF importer plugin must be enabled by the IsaacLab installation. libuipc uses the local compiled `pyuipc` build for adapter tests; its device-resident FEM path is validated through the adapter tests and framepos projection contract.

With this change the deformable observation path is identical on EnJade, Newton, Isaac Sim, libuipc and Genesis. Moving a grasp task to another coupled backend still needs that backend's rigid scene (MJCF entities instead of a native `.npz` model) and fingertip sensors, which is a scene-porting task rather than a deformable one.

## Genesis and SuperDex deformable status

The paired UniSim build adds a coupled Genesis 1.3.3 FEM profile (declared-topology tetrahedra and shells in the MJCF scene) and a standalone SuperDex 1.3.0 FEM profile. UniLab 1.8.0 does not register `genesis` as a training backend and has no Genesis process-device binder, so `soft_gripper_lift` has no Genesis entry until that backend wiring is restored; the UniSim contract is ready for it. SuperDex's `SceneBatchExecutor` rejects soft actors, so its FEM profile cannot host the articulated `soft_gripper_lift` scene; it is available through `create_deformable_backend("superdex", ...)` for standalone use.
