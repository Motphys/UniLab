# Portable deformable training

These tasks require the FEM contract in the paired UniSim development build. The published 2.13.0 wheel cannot create these meshes. Soft-body support covers finite element meshes only. UniLab forwards the selected engine’s options through the regular UniSim factory. Manager tasks in this guide still require a named robot root. Declare FEM meshes alongside the model or entity assets.

The grasp reward's `sensor_names` refer to the policy's object summary, two fingertips and optional target point. Change the mesh name in the scene or a fingertip sensor in the observation configuration to update both consumers. The success metric names its source reward with `reward_name` and reuses the current control step's score. A recovered simulation failure terminates the affected row with zero reward and zero final success. The restored state does not enter episode means, sums or maxima. An episode rejected on its first step reports zero for all reductions.

The `soft_gripper_lift` task uses an authored MJCF articulation and a tetrahedral object in the same UniSim `SceneCfg`. Its position-controlled gripper has three actuators, and the actor and critic observe joint state and all four soft nodes' positions and velocities. The reward measures the lowest point of the deformable object above the ground.

Use a UniSim checkout with the coupled deformable adapters installed. From the UniLab checkout:

```bash
uv sync --frozen
uv pip install -e "/path/to/unisim[newton]"
uv run --no-sync train --algo ppo --task soft_gripper_lift --sim newton \
  algo.num_envs=2 algo.max_iterations=1
```

The model and mesh declaration are included in the repository. The default two-environment configuration serves as a small integration fixture. For longer training, increase `algo.max_iterations`.

The Newton adapter provides device-resident deformable views through `SimBackend.get_deformable_views`. Terms list the meshes they read in `tensor_deformable_names` on the term configuration. They read the bound views from `env.scene.deformable_views(mesh_name)`. The scene read plan shares the binding across terms and releases it on close. External nodal loads are set through `SimBackend.set_deformable_force_tensor`. The Manager environment's `reset_scene_to_default` event restores both joint and nodal state in the selected environment rows.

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

The direct profile copies native state into stable CUDA tensors and submits effort, reset-state and node-force payloads device-to-device. A force write and a control batch each return one byte for finite-value validation. The selected reset API may read back row indices to determine native ranges. Requesting direct device I/O with the unextended official SDK produces a capability error.

### EnJade

Use an EnJade build with `SolidMaterial`, `SolidCfg` and the solid mass preparation kernel. Both `soft_gripper_lift/enjade` and `wuji_grasp_ball/enjade` use the portable tetrahedra without a precompiled model. SoftGripper uses the native plane at z=0 to avoid [a finite box contact error](https://github.com/HaizhouZ/enjade/issues/2). Wuji retains its finite floor.

## Local training validation

Newton, Isaac Sim and libuipc completed a PPO rollout and optimizer update on an NVIDIA RTX 4090 with Python 3.12 and locked PyTorch 2.14.0+cu130. Newton 1.5.1 collected 256 steps using 32 environments. Isaac Sim 5.1 with IsaacLab 2.3 collected 64 steps using eight environments and a separate Python 3.11 worker. libuipc collected 64 steps using eight environments both with the official 1.0.1 host-ingress profile and with the rebuilt SDK's direct device profile. Each run saved `model_0.pt` and local TensorBoard events. The two-environment Manager smoke tests also verified device-view address stability and selected rigid/deformable reset isolation. The libuipc rollouts additionally exercised persistent node forces and measured device-to-device state transfers. For the native device profile, the measured force submission and step boundaries performed zero device-to-host transfers.

To reproduce the PPO smoke runs, replace `algo.num_envs=2` in the commands above with `32` for Newton or `8` for Isaac Sim and libuipc. These checks cover rollout and learning integration. Grasp success requires a longer training evaluation.

## Grasp scenes and observations

Both grasp tasks use `SceneCfg.entity_assets` for the robot and fixed floor. The mesh generators populate `SceneCfg.deformable_meshes`. The policy and reward read the same named sensors through the scene read plan. Each `deformable:<mesh>` summary contains the centroid, mean velocity, minimum and maximum xyz coordinates. `vertex:cloth:2` selects a single cloth node. Both robots declare fingertip sites with MJCF `framepos` sensors.

Franka uses `franka_fem.xml`, nine independent joint actuators and a shell generated by `unilab.assets.deformables.cloth_grid`. The EnJade configuration keeps analytic robot collision geometry, uses a triangle mesh for the finite static floor and sets the affine body stiffness to 1e6. These settings belong to the backend configuration. The policy action space is shared across backends.

The Wuji task uses the vendor `wuji-hand-description` 0.2.4 MJCF and meshes (MIT, vendored under `assets/robots/wuji/`) with a home keyframe and two fingertip frame-position sensors added locally. UniSim's `root_mode="prismatic"` mounts that clean-rooted hand on a compiler-created vertical rail with an explicit mount-frame axis and drive whose `lift` joint is an ordinary Manager/action joint. A fixed floor supplies ground contact. The ball is generated by `unilab.assets.deformables.delaunay_ball` as 158 nodes and 517 tetrahedra.

Newton uses its coupled VBD solver. Isaac Sim requires mapped `entity_assets`, the MJCF importer and `tensor_cuda_ipc`. libuipc reports unsupported armature by default. The Wuji libuipc and EnJade configurations explicitly omit motor armature. MuJoCo and MJWarp lack native density-based mesh construction. EnJade builds the tetrahedral ball directly from its declared rest mesh and density.

## Genesis and SuperDex deformable status

Genesis 1.3.3 cannot preserve declared mesh topology through its public importer. UniSim reports Genesis and SuperDex FEM as unsupported.
