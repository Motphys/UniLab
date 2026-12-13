# Manipulation

UniLab ships one manipulation reference: the Franka Emika Panda pick-cube task, in a
pixels-only and a state-based variant. Both are ports of MuJoCo Playground's
`PandaPickCubeCartesian` and run on the `mjwarp` backend.

| CLI Task | Registered Env | Observation | Owner Evidence |
| --- | --- | --- | --- |
| `franka_pick_cube_vision` | `FrankaPickCubeVision` | one 64x64 RGB camera image | `src/unilab/conf/ppo/task/franka_pick_cube_vision/` |
| `franka_pick_cube_state` | `FrankaPickCubeState` | joint state (the value function also reads the box) | `src/unilab/conf/ppo/task/franka_pick_cube_state/` |
| `franka_pick_cube_vision_privileged_critic` | `FrankaPickCubeVision` | camera image for the policy, privileged state for the value function | `src/unilab/conf/ppo/task/franka_pick_cube_vision_privileged_critic/` |

The task terms live in `src/unilab/tasks/manipulation/franka/`, the scene in
`src/unilab/assets/robots/franka/`.

## The vision task

`franka_pick_cube_vision` is MuJoCo Playground's `PandaPickCubeCartesian` with
`vision=True`: a red box is placed on a line in front of the hand and has to be lifted to the
target height, 0.20 m.

- The policy reads one 64x64 RGB image from the fixed `front` camera and nothing else: no
  joint state, no box state.
- The action is `[dy, dz, gripper]`: the hand moves in the y-z plane, the gripper opens or
  closes. One control step is 50 ms with ten physics substeps of 5 ms.
- An episode ends with success when the centre of the box is between 0.15 m and 0.25 m high
  (within 0.05 m of the target), at 200 control steps (10 s), or when the box leaves the
  workspace. In vision mode only the height is checked.
- 5 % of the episodes start with the box held between the fingers, to aid exploration. The box
  then starts at 0.118 m and enters the success band within three control steps, whatever the
  policy does. These episodes are close to free successes, so every success rate on this page
  is the floor-start success rate.
- Actor and critic are two separate networks with the upstream shape: two convolution layers
  (16 filters at 5x5, 32 at 3x3, stride 2, ELU, max-pool) and a 128x128x128 swish MLP.
- The owner trains 1024 envs for 977 iterations (10,004,480 env steps) and saves a checkpoint
  every 50 iterations; the final one is `model_976.pt`.

The video shows the final checkpoint of one run: 16 envs in a third-person view, then two of
them with the camera image the network receives next to a third-person view. Actions are
deterministic and the playback is real time.

```{video} /_static/demos/franka_pick_cube_vision.mp4
:width: 100%
```

The video was not taken by the recording command below. The states of one rollout were
recorded and rendered offline with MuJoCo (1280x720, H.264, 30 fps, 22 s per clip):

- one frame per control step, so the file has 20 distinct images per second and every shown
  frame is a simulated state;
- the grid clip uses a lighting variant of the scene in which the headlight is the only light,
  because the scene light follows the model's centre of mass and lights only the nearest env;
- the last frame of an episode shows the box just below the success band, 0.11 m to 0.15 m
  high; the episode ends on the following step, when the box has entered the band.

The caption of the second clip states the end condition, the band from 0.15 m to 0.25 m around
the 0.20 m target, and that the policy's actions are not bounded to the range from -1 to 1: it
finishes a pick in about 0.6 s.

## Commands

```bash
# Once: the Menagerie meshes and the decimated meshes of the visual twin.
uv run unilab-pull-assets --robot franka

# Train the vision task (10M env steps, about 12 minutes on an RTX 4090).
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp

# Evaluate without rendering: 1024 envs for 210 steps, deterministic actions.
# 210 steps give every env time to finish an episode (the limit is 200).
# Writes play_episode_report.json beside the checkpoint.
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 training.play_env_num=1024 training.play_steps=210

# The same for another checkpoint of that run (one every 50 iterations).
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 algo.checkpoint=model_500.pt \
  training.play_env_num=1024 training.play_steps=210

# Train and evaluate with the tip actions clamped to the range from -1 to 1 (see
# "Tip actions limited to the range from -1 to 1"). The key is not in the owner YAML, so
# the override takes Hydra's append form, with a leading plus.
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp +env.actions.arm.tip_action_limit=1.0
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 +env.actions.arm.tip_action_limit=1.0 \
  training.play_env_num=1024 training.play_steps=210

# Record 16 envs for 200 steps to play_video.mp4 beside the checkpoint.
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --load-run -1 \
  training.play_env_num=16 training.play_steps=200
```

`--load-run` takes `-1` (the newest run) or a run directory name; a run in another log root
needs `training.log_root=<root>`. A recording may show at most 64 envs, because the recorder
draws every env into one 1280x720 frame; a request above that fails the command. In a
recording of several envs only the one nearest the model's centre of mass receives the scene
light; the others are lit by the headlight.

## Reading an evaluation

`play_episode_report.json` holds the completed episodes of the rollout. In the log the same
numbers appear as `Episode_Metrics/<key>` means and `Episode_Termination/<term>` counts.

```json
"metric_means": {
  "bootstrapped": 0.0537,
  "bootstrapped_success": 0.0537,
  "floor_start_success": 0.9463
},
"outcomes": {"success": {"count": 18279, "rate": 1.0}, "time_out": {"count": 0, "rate": 0.0}}
```

Both success metrics are means over all completed episodes (`reduce: last`: the verdict of an
episode's final step). The success rate of this page is the floor-start success:

- floor-start success = `floor_start_success / (1 - bootstrapped)`: 0.9463 / 0.9463 = 100.00 %

`bootstrapped_success` is in the report because the env publishes it, but it is not a result:
a bootstrapped episode ends within three control steps whatever the policy does, so it is
close to a free success. It was 99.5 % to 100 % at the final checkpoints on this page, and
100.00 % at every checkpoint that never picks from the floor.

210 steps per env give every env time to finish an episode even when the policy never
succeeds. A policy that succeeds resets into a new episode at once and completes many more:
between 8 and 18 per env for the checkpoints in the table. An episode still running when the
evaluation ends is not counted.

## Results

Six runs of the owner configuration, three seeds on each GPU class, final checkpoint
`model_976.pt`, two render-free evaluations each (1024 envs x 210 steps, deterministic
actions). Success is the floor-start success rate of each evaluation.

| Seed | GPU | Wall time for 10M env steps | Env steps/s | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | --- | ---: | ---: | --- | --- | --- |
| 1 | RTX 4090 | 734 s | 13,661 | 100.00 % / 100.00 % | 0 / 0 | 18,207 / 18,200 |
| 2 | RTX 4090 | 732 s | 13,696 | 100.00 % / 100.00 % | 0 / 0 | 18,642 / 18,609 |
| 3 | RTX 4090 | 741 s | 13,524 | 98.76 % / 98.93 % | 100 / 86 | 8,545 / 8,487 |
| 1 | RTX 6000D | 558 s | 17,983 | 100.00 % / 100.00 % | 0 / 0 | 18,247 / 18,214 |
| 2 | RTX 6000D | 560 s | 17,937 | 100.00 % / 100.00 % | 0 / 0 | 16,719 / 16,673 |
| 3 | RTX 6000D | 561 s | 17,898 | 99.81 % / 99.82 % | 23 / 23 | 11,387 / 11,486 |

These are the numbers of the final checkpoints, not of the best ones. Success is not
monotonic near the end of training: seed 3 on the RTX 4090 scored 100.00 % at every
checkpoint between 4.10M and 6.14M env steps and 98.84 % at the last one. An earlier
checkpoint can therefore score higher than the final one; to use one, pass it explicitly
(`algo.checkpoint=model_500.pt`) and evaluate it the same way. A run that completes fewer
episodes in the same 210 steps has longer episodes: 25 control steps per episode for seed 3
on the RTX 4090 and 19 for seed 3 on the RTX 6000D, 11.5 to 13 for the other four runs.

### Other configurations

Final checkpoints, evaluated the same way unless noted.

| Configuration | Seeds | Floor-start success per seed | Note |
| --- | --- | --- | --- |
| Menagerie meshes (`env.scene.visual_model_file=null`) | 1, 2, 3 | 99.36 %, 99.98 %, 100.00 % | two seeds on an RTX 4090, one on an RTX 6000D |
| 20 steps per env (the upstream batch geometry), 489 iterations | 1, 2, 3 | 97.06 %, 100.00 %, 100.00 % | seed 1 destabilised at about 9.3M steps |
| TF32 matmul | 3 | 100.00 % and 99.72 % with Menagerie meshes, 99.90 % with the visual twin | RTX 4090, RTX 6000D, RTX 4090 |
| Privileged critic (`franka_pick_cube_vision_privileged_critic`) | 1 | 100.00 % | on an RTX 6000D |
| 4096 envs, 245 iterations | 1 | 0.10 % | did not learn |

Each value is the mean of two evaluations; the 20-step seed-1 run was at 100.00 % from 2.05M
to 9.22M steps, then its value loss rose from 0.013 to 2.9 at iteration 453 and its mean
episode length from 12 to 40 to 80 steps. The owner keeps 10 steps per env for that reason.

### Tip actions limited to the range from -1 to 1

`tip_action_limit` on the action term `env.actions.arm` clamps the two tip actions, `dy` and
`dz`, to the range from minus the limit to plus the limit before `action_scale` is applied.
The gripper action is not clamped. `None`, the owner default, leaves the actions unbounded.
`1.0` is the range of upstream's tanh-normal policy; `tip_action_limit: 1.0` is the variant
of this section.

Three seeds with the clamp, same GPUs as the table above, final checkpoint, two render-free
evaluations each:

| Seed | GPU | Floor-start success, evaluation 1 / 2 | Episodes, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Passes 90 % | Floor-start pick |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | RTX 4090 | 99.75 % / 99.66 % | 3,447 / 3,479 | 8 / 11 | at iteration 300 (3.07M env steps) | about 50 control steps |
| 2 | RTX 4090 | 0.10 % / 0.10 % | 1,134 / 1,128 | 1,023 / 1,023 | never | none |
| 3 | RTX 6000D | 100.00 % / 100.00 % | 4,373 / 4,378 | 0 / 0 | at iteration 100 (1.02M env steps) | 48 control steps |

With the tip actions limited to the range from -1 to 1, two of three seeds reach at least
99.66 % at the final checkpoint. The third never learns in 10M env steps: 0.10 %, and its
action standard deviation falls to 0.13, where the same seed unbounded passes 90 % by
iteration 100. A floor-start pick then takes 48 to 52 control steps instead of about 12. So
the recipe is less reliable inside the upstream action range, and this is an open gap against
upstream's tanh-normal policy.

The clamp bounds the hand and not the policy. In the two seeds that learned, 95 % and 99.96 %
of the vertical actions exceed 1, so the applied action sits at the limit almost all the time.
A clamp cuts this owner's Gaussian at the ends of the range; upstream transforms it with a
tanh. The two are not the same distribution.

What to expect from the option: training takes as long as without the clamp, a successful
policy needs about four times as many control steps per pick, and one of three seeds did not
learn to pick within 10M env steps. The owner therefore keeps the actions unbounded.

## Throughput

One training process per GPU, no rendering of a video; the 64x64 camera image is rendered
for the policy input only.

| GPU | Visual meshes | Env steps/s | Wall time for 10M env steps | Collection / learning time per iteration |
| --- | --- | ---: | ---: | --- |
| RTX 4090 | Menagerie | 7,995 to 8,115 | 1,264 to 1,283 s | 0.77 s / 0.49 s |
| RTX 4090 | visual twin | 13,524 to 13,696 | 732 to 741 s | 0.26 s / 0.49 s |
| RTX 6000D | Menagerie | 10,893 | 921 s | 0.60 s / 0.32 s |
| RTX 6000D | visual twin | 17,898 to 17,983 | 558 to 561 s | 0.25 s / 0.32 s |

Enabling TF32 matmuls gave no gain. The throughput was 8,175 against 7,995 and 8,115 env
steps/s on the RTX 4090 with Menagerie meshes, 10,649 against 10,893 on the RTX 6000D with
Menagerie meshes, and 13,677 against 13,524 to 13,696 on the RTX 4090 with the visual twin:
differences of at most about 2 %, in both directions, which is also the spread between the two
RTX 4090 machines without TF32. The learning time per iteration was 0.483 s against 0.485 s
and 0.489 s on the RTX 4090 and 0.307 s against 0.323 s on the RTX 6000D, where the collection
time rose at the same time, from 0.597 s to 0.635 s.

Upstream trains the same budget of 10M env steps. Its vision notebook says that the policy
"takes roughly 7 minutes to train on a RTX 4090 GPU"
(`rss2025/learning/notebooks/vision.ipynb` in the MuJoCo Playground repository, commit
`6f0fd184`), which is about 24k env steps per second by division. That is a notebook
statement measured with Brax and MJX; it was not reproduced here, and the only numbers
measured for this page are the ones in the table.

## Differences from upstream

The environment is `PandaPickCubeCartesian` with `vision=True` from MuJoCo Playground at
commit `6f0fd184`. The PPO recipe is Brax's vision PPO; Brax facts below were read from the
`google/brax` `main` branch on 2026-12-13, because the Playground repository pins no Brax
version.

| Topic | Upstream | This owner |
| --- | --- | --- |
| PPO batch geometry | 20,480 env steps per training step (256 sequences x 10 steps x 8 minibatches), minibatches of 2,560 transitions | 10,240 env steps per iteration (10 steps x 1024 envs), minibatches of 1,280, 977 iterations: twice the gradient steps on half the batch. The 20-step variant is reported above as an alternative |
| Action distribution | tanh-normal with a state-independent standard deviation. The action stays within -1 and 1, so the hand moves at most 0.005 m per control step | Gaussian with a state-independent learnable standard deviation (0.19, 0.24 and 1.31 for the three actions at the final checkpoint of the recorded run), neither squashed nor clipped. In the recorded rollout the actions reach 4.6 (`dy`), 15.6 (`dz`) and 43.5 (gripper), and `dz` is above 1 in 91 % of the actions. The hand therefore goes down 0.15 m and lifts the box into the band in 10 to 13 control steps (median 12). Taken at 0.005 m per step, that vertical path needs at least 55 control steps, 56 for the median episode. A policy trained under `tip_action_limit: 1.0` takes a different, shorter path and picks in 48 steps (seed 3) and about 50 (seed 1); one of three seeds does not learn |
| Floor in the camera image | white: upstream trains with `use_textures=False`, so the renderer draws the material colour, and its groundplane material has none | flat dark blue, rgba 0.15 0.25 0.35 |
| Finger pads | recoloured to off-white "for increased visibility" in `modify_model` | black, as in the Menagerie model |
| Scene light | the headlight only | the same headlight and one more light, `<light name="top" pos="0 0 2" mode="trackcom"/>` |
| Box line marker | a plane geom | a thin box geom; the batched camera renderer treats planes as unbounded |
| NaN termination | an episode ends when a joint position or velocity is NaN | no such term |
| `no_box_collision` | added to the metrics after the scaled rewards are built | not present |
| Value loss | not clipped: `clipping_epsilon_value` defaults to `None` and the recipe does not set it | clipped (`use_clipped_value_loss: true`), range plus or minus 0.3 |
| Adam epsilon | the optax default: Brax passes only the learning rate | the PyTorch default: rsl-rl passes only the learning rate. No difference |
| Evaluation | the notebook's rollout uses `deterministic=True`; the evaluation inside `ppo.train` has `deterministic_eval=False` by default | `uv run eval` always acts deterministically |
| Rendered meshes | the Menagerie meshes | the visual twin: decimated meshes with 20,114 triangles per arm instead of 134,264, physics and collision untouched. Switch it off with `env.scene.visual_model_file=null` |

The floor and finger-pad colours are deliberate: the policies on this page were trained and
evaluated with these images, not with upstream's. The action distribution has a consequence
for the numbers: our policy is allowed to move the hand several times as fast as an upstream
one, so a floor-start pick takes about 12 control steps here and about 0.6 s. The success
rates on this page are therefore not comparable with an upstream number one to one.
Clamping the actions to the upstream range does not close the gap: the clamp bounds the hand
and not the policy, and one of three seeds did not learn (see "Tip actions limited to the
range from -1 to 1"). The visual twin is defined by
`src/unilab/assets/robots/franka/decimation_plan.json`; the plan is rebuilt with
`uv run python -m scripts.tools.franka_visual_twin --decimate` and a local copy is compared
with it by `--check`. See {doc}`../../4-developer_guide/7-motion_assets`.

## Limitations

- Seeds reach the plateau at different times. With Menagerie meshes, seed 1 passes 90 %
  floor-start success only between 5.63M and 6.14M env steps; the other seeds do so between
  0.5M and 3.07M.
- The same seed is not the same trajectory on another GPU. With the visual twin, seed 3 is at
  92.2 % after 1.02M steps on an RTX 6000D and at 0.0 % after the same number of steps on an
  RTX 4090.
- The 4096-env variant did not learn (0.10 %).
- Inside the upstream action range (`tip_action_limit: 1.0`) one of three seeds did not learn
  to pick in 10M env steps (0.10 %). The recipe is less reliable there; this is an open gap
  against upstream's tanh-normal policy.
- One fixed camera and no visual randomization. This is upstream's default setting as well.
- Everything on this page is in simulation. No sim-to-real result is claimed.
