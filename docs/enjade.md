# Headless PPO with EnJade

These headless training configurations use one visible GPU per worker on Linux. Run commands
from the UniLab checkout. Use a matching UniSim checkout with the EnJade adapter in a sibling directory.
Build EnJade with box–triangle contact support
for the target GPU following its native build guide. The commands below use
its source tree and native build together.

## Prepare the environment

```bash
uv sync --frozen --extra mujoco
uv pip install --no-deps -e ../unisim
uv pip install 'nvidia-cutlass-dsl==4.6.1' 'cuda-bindings>=13,<14' 'yourdfpy>=0.0.60,<0.1' 'trimesh>=4'
export VERTEX_NATIVE_DIR="$PWD/../enjade/build/native"
export PYTHONPATH="$PWD/../enjade/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
```

Use `uv run --no-sync` to keep the editable UniSim adapter. A normal sync
restores the released package from the lockfile. EnJade uses logical
`cuda:0`, so select the physical GPU before launching the process.

## Compile the G1 model once

```bash
mkdir -p cache/enjade
curl -fL https://raw.githubusercontent.com/unitreerobotics/unitree_ros/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/g1_description/g1_29dof.urdf \
  -o cache/enjade/g1_29dof.urdf
uv run --no-sync python scripts/tools/prepare_enjade_g1.py --urdf cache/enjade/g1_29dof.urdf
```

An existing Unitree 29-DoF URDF also works as the input. EnJade loads the
URDF articulation and inertias. MuJoCo resolves UniLab's collision shapes
and PD gains during preparation. The compiler also applies the stand pose
and four excluded body pairs. Rebuild `cache/enjade/g1.npz` when these
inputs change. Training uses native EnJade physics with self-contact and
eight sphere/plane contact flags for the feet. Visual meshes are unnecessary.

## Train and resume G1WalkFlat

```bash
uv run --no-sync train --algo ppo --task g1_walk_flat --sim enjade \
  algo.max_iterations=100 algo.save_interval=20
```

The default batch contains 16 environments. The policy has 29 actions,
98 actor observations and 101 critic observations. Checkpoints are under
`logs/rsl_rl_ppo/G1WalkFlat/`. To continue from `model_99.pt`, replace
`RUN_DIRECTORY_NAME` below with the name of the completed run directory.

```bash
uv run --no-sync train --algo ppo --task g1_walk_flat --sim enjade \
  algo.load_run=RUN_DIRECTORY_NAME algo.checkpoint=99 algo.max_iterations=5
```

The task keeps the G1WalkFlat reward terms and reset randomization. The
native model uses Unitree inertias and EnJade's drive dynamics. MJCF joint
and actuator force limits are not reproduced. Treat reward and trajectory
comparisons with MuJoCo accordingly. Viser playback is unsupported.

For a two-GPU smoke test, expose both devices to the launcher. It starts
one worker per GPU. Each worker sees its own device as `cuda:0` and runs
64 environments, giving 128 environments in total.

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync train --algo ppo --task g1_walk_flat \
  --sim enjade algo.num_envs=64 algo.max_iterations=5 algo.save_interval=4
```

## Train Franka cloth grasping

The [portable FEM scene](deformable.md) uses a 19 × 19 shell. EnJade computes the nodal masses from the shell material. Portable tetrahedral tasks require a backend with native volume density support.

```bash
uv run --no-sync train --algo ppo --task franka_grasp_cloth --sim enjade algo.max_iterations=100
uv run --no-sync pytest -o addopts='' -q -rs tests/tasks/manipulation/test_deformable_grasp.py -k enjade
```

The policy receives 48 inputs and controls nine joints at 40 Hz. It observes a vertex on the grasp edge. The success metric requires a stable hold with the entire cloth at least 4 cm off the ground.

## Evaluate without rendering

Use a run directory from the corresponding task and the checkpoint number
from its filename. Evaluation writes `play_episode_report.json` beside the
checkpoint. A completed training run alone does not measure grasp success.

```bash
uv run --no-sync eval --algo ppo --task franka_grasp_cloth --sim enjade \
  --render-mode none --load-run RUN_DIRECTORY_NAME algo.checkpoint=99 \
  training.play_env_num=2 training.play_steps=200
```
