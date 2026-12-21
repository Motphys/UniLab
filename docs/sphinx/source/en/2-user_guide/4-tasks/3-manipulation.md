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
  then starts at 0.118 m and enters the success band within three control steps, unless the
  policy throws it off. These episodes are close to free successes, so every success rate on
  this page is the floor-start success rate.
- Actor and critic are two separate networks with the upstream shape: two convolution layers
  (16 filters at 5x5, 32 at 3x3, stride 2, ELU, max-pool) and a 128x128x128 swish MLP.
- Both vision owners end a run at the success criterion, not at the step budget: from
  iteration 50 on, every 25 iterations, the deterministic policy is probed on the
  training environments, and a floor-start success rate of at least 99 % saves the
  checkpoint and ends the run (see "Training time to the success criterion").
  `algo.max_iterations: 147` (1,505,280 env steps, 1.5M) is the default budget
  and the cap; its probes fall at iterations 50, 75, 100 and 125. A checkpoint is
  saved every 50 iterations, and the last one of a run that reaches the cap is
  `model_146.pt`. Upstream's 10M env steps are
  `training.stop_on_success=null algo.max_iterations=977`.
- `franka_pick_cube_vision_privileged_critic` trains the same pixels-only policy with a
  value function over the joint state, the last action and the box state. The policy
  reads none of it. It trains on four epochs per batch instead of eight and reaches the
  criterion in about half the time.

## Commands

```bash
# Once: the Menagerie meshes and the decimated meshes of the visual twin.
uv run unilab-pull-assets --robot franka

# Train the vision task with the default budget of 1.5M env steps (147 iterations). The
# run ends when the deterministic policy passes the success criterion: 54 s to
# 85 s in the four runs of "Training time to the success criterion" that passed.
# One of the five seeds reached the budget without passing; see that section.
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp

# The same policy with a value function over the state: 20 s to 44 s in the eight runs
# of that section, with a median of 32 s.
uv run train --algo ppo --task franka_pick_cube_vision_privileged_critic --sim mjwarp

# Train upstream's budget of 10M env steps instead: no stop rule and 977 iterations,
# about 10 minutes on an RTX 4090.
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp \
  training.stop_on_success=null algo.max_iterations=977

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

# Train with uniraster's OptiX backend instead of its SplitSpace rasterizer (see
# "uniraster's OptiX backend"). The backend needs UniLab's `optix` extra, an NVIDIA
# GPU and an R590 driver or later. `env.observations` is part of the sim2sim contract,
# so a run trained this way plays with the same override.
uv sync --extra mjwarp --extra optix
uv run train --algo ppo --task franka_pick_cube_vision --sim mjwarp \
  '+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}'
uv run eval --algo ppo --task franka_pick_cube_vision --sim mjwarp --render-mode none \
  --load-run -1 '+env.observations.policy.terms.rgb.params.renderer_options={backend: optix}' \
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
a bootstrapped episode is meant to end within three control steps, so it is close to a free
success. It was 100.00 % at the final checkpoints of the tables on this page, except for the
state baseline of seed 1, where the policy throws the box off and every bootstrapped episode
timed out (0.00 %, 38 and 54 time-outs).

210 steps per env give every env time to finish an episode even when the policy never
succeeds. A policy that succeeds resets into a new episode at once and completes many more:
between 7 and 17 per env for the checkpoints of the tables that met the
criterion, and 1.4 for the one that did not. An episode still running when the evaluation
ends is not counted.

## Results

### Training time to the success criterion

Both vision owners end a run at the criterion instead of after the step budget.
From iteration 50 on, every 25 iterations, at the first action of an iteration,
the deterministic policy runs on the 1024 training environments, each from a
fresh reset. The screen lasts 40 control steps. A floor-start success rate of at
least 99 % over the finished floor-start episodes saves the checkpoint of the
last completed iteration and ends the run. A screen below 99 % but at least 90 %
goes on to 210 steps, the horizon of the evaluation, where episodes that succeed
late count too. The probe ends as soon as its verdict is decided: a passing
probe takes 0.2 s to 1.1 s, a failing screen about 0.6 s and a failing
confirmation about 3.5 s. The probe is not training data.

The pixels-only recipe, five seeds, one run each on an RTX 4090, with the default
budget as the cap and the final checkpoint evaluated twice (1024 envs x 210 steps,
deterministic actions). Four seeds met the criterion; the fifth reached the cap:

| Seed | Stopped at iteration | Env steps | Training process | Speed-up vs full budget | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 75 | 768,000 | 54 s | 11.4x | 99.94 % / 99.89 % | 5 / 10 | 9,247 / 9,220 |
| 2 | 100 | 1,024,000 | 70 s | 8.8x | 99.87 % / 99.88 % | 9 / 8 | 7,260 / 7,242 |
| 3 | 125 | 1,280,000 | 85 s | 7.3x | 100.00 % / 99.99 % | 0 / 1 | 13,665 / 13,663 |
| 4 | 147 (cap) | 1,505,280 | 97 s | 6.4x | 50.00 % / 51.65 % | 636 / 615 | 1,386 / 1,394 |
| 5 | 100 | 1,024,000 | 72 s | 8.6x | 99.90 % / 99.95 % | 9 / 5 | 9,693 / 9,879 |

The training process is the whole `train` command with `training.no_play=true`.
"Speed-up" divides 618 s, the mean of the two runs of the next section that
trained upstream's 10M env steps on the RTX 4090, by the training process.

Seed 1 passed at iteration 75, after a screen of 36.8 % at 50. Seeds 2 and 5 read
46.2 % and 93.7 % at 75; the confirmation of seed 5 did not pass, and both passed at
100. Seed 3 read 19.9 % and 77.4 % at 75 and 100 and passed at 125. The four runs
took 54 s to 85 s: 7.3 to 11.4 times
faster than the full budget and 5.0 to 7.8 times faster than the
Playground statement below. Seed 4 read 0.00 % at 50, 75 and 100 and 3.70 % at 125,
the last probe inside the default budget. It reached the cap at 147 iterations with
a policy that succeeds in half of the floor-start episodes: 50.00 % / 51.65 %.
The cap lies just before the probe at iteration 150, where two of five earlier runs
of the same recipe passed (see Limitations). Before uniraster 0.2.0 and the default
budget, five runs of the same recipe and rule took 70 s to 111 s and stopped at
iterations 100 to 150.

`franka_pick_cube_vision_privileged_critic` trains the same policy with a value
function over the state, which it reads directly where the pixels-only critic
has to infer it from the image. Four epochs over each batch are enough for it;
the pixels-only critic keeps the eight of upstream, and an iteration takes about
0.64 s to 0.69 s instead of 0.31 s to 0.37 s. Eight seeds, same GPU,
evaluation and cap:

| Seed | Stopped at iteration | Env steps | Training process | Speed-up vs Playground | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 75 | 768,000 | 32 s | 13.1x | 100.00 % / 100.00 % | 0 / 0 | 17,179 / 17,121 |
| 2 | 75 | 768,000 | 28 s | 15.2x | 100.00 % / 100.00 % | 0 / 0 | 13,187 / 13,194 |
| 3 | 75 | 768,000 | 31 s | 13.4x | 100.00 % / 100.00 % | 0 / 0 | 16,498 / 16,497 |
| 4 | 75 | 768,000 | 29 s | 14.4x | 100.00 % / 100.00 % | 0 / 0 | 13,992 / 13,969 |
| 5 | 125 | 1,280,000 | 44 s | 9.6x | 100.00 % / 100.00 % | 0 / 0 | 14,981 / 14,991 |
| 6 | 100 | 1,024,000 | 36 s | 11.7x | 99.99 % / 100.00 % | 1 / 0 | 13,364 / 13,434 |
| 7 | 50 | 512,000 | 20 s | 20.7x | 100.00 % / 100.00 % | 0 / 0 | 13,429 / 13,403 |
| 8 | 100 | 1,024,000 | 39 s | 10.9x | 100.00 % / 100.00 % | 0 / 0 | 15,182 / 15,179 |

"Speed-up" here divides the 420 s of the Playground statement below by the
training process.

On the RTX 4090, the same two commands took 17 s to 32 s in five of five seeds for
the privileged critic with uniraster 0.3.1, and 18 s to 32 s in four of five with
0.3.2, the version this repository locks. Over seeds 1 to 25 with 0.3.2, 21 passed and
four did not (three stayed at 0 % and one read 97.8 % at its last probe), against 23 of
25 with 0.3.1: the runs that stay at 0 % are hard seeds of the recipe, and seed 23 is
one under both versions. Pixels only passed in three of five seeds with 0.3.1 (55 s to
91 s) and in five of five with 0.3.2 (49 s to 80 s). The other numbers of this page were
measured before those versions (see "uniraster's OptiX backend").

Seed 7 passed at iteration 50, the first probe. Seeds 1 and 3 read 92.5 % and
92.6 % on that screen and failed their confirmations; seeds 2, 4, 5, 6 and 8 read
0.4 %, 81.0 % and 0.00 % three times. Seeds 1 to 4 and 8 passed at 75 or 100, seed
6 at 100 and seed 5 at 125. Every stopped checkpoint scored at least 99.99 % in
both evaluations. The eight runs took 20 s to 44 s and used 0.51M to
1.28M env steps. With uniraster 0.1.1 and a cap of 977 iterations, eight runs of
the same recipe and rule stopped at iterations 50 to 75 and took 21 s to 33 s.

MuJoCo Playground's vision notebook says of this task: "The policy takes roughly 7
minutes to train on a RTX 4090 GPU" (`rss2025/learning/notebooks/vision.ipynb` at commit
`6f0fd184`), which is 420 s. Against that statement, the privileged critic reached the
criterion 9.6 to 20.7 times faster in the eight runs above, with a median
of 32 s. The pixels-only recipe took 54 s to
85 s in the four runs that met the criterion, 5.0 to
7.8 times faster. The comparison has two limits. The Playground time is a notebook statement for
its fixed budget of 10M env steps that was not reproduced here, and the notebook states
no success rate for its final policy; the criterion on this page is this port's own,
99 % floor-start success over about 970 episodes. What the numbers compare is the time
to that criterion here with the time Playground reports for its training on the same
GPU.

### The state-based baseline at the default budget

`franka_pick_cube_state` has no stop rule and trains the default budget of 147
iterations, 1,505,280 env steps. Five seeds, seeds 1 and 2 on one RTX 4090 and the
others on another, final checkpoint `model_146.pt`, evaluated the same way:

| Seed | Training process | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | ---: | --- | --- | --- |
| 1 | 33 s | 100.00 % / 100.00 % | 38 / 54 | 8,640 / 8,529 |
| 2 | 33 s | 100.00 % / 100.00 % | 0 / 0 | 13,955 / 13,908 |
| 3 | 32 s | 100.00 % / 100.00 % | 0 / 0 | 12,273 / 12,269 |
| 4 | 32 s | 100.00 % / 99.99 % | 0 / 1 | 12,395 / 12,374 |
| 5 | 32 s | 100.00 % / 100.00 % | 0 / 0 | 11,761 / 11,789 |

All five final checkpoints score at least 99.99 % floor-start success in both
evaluations. The time-outs of seed 1 fall on bootstrapped episodes, which this
page does not count. An
iteration takes 0.19 s: 0.10 s of collection, with no camera image to
render, and 0.09 s of learning.

### The full 10M budget

`training.stop_on_success=null algo.max_iterations=977` trains upstream's budget, the
step budget the owner had before 1.5M env steps became its default. Six runs at
that time, three seeds on each GPU class, final checkpoint `model_976.pt`, two
render-free evaluations each (1024 envs x 210 steps, deterministic actions).
Success is the floor-start success rate of each evaluation.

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

Two of the runs were repeated with the encoder of the current source (see
"Throughput"), on two other RTX 4090 machines:

| Seed | Wall time for 10M env steps | Env steps/s | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 684 s | 14,631 | 100.00 % / 100.00 % | 0 / 0 | 18,089 / 18,082 |
| 3 | 687 s | 14,573 | 100.00 % / 100.00 % | 0 / 0 | 18,043 / 18,042 |

The same two seeds again with the reset-boundary render of `mdp.CameraImage` (see
"Throughput"), on uniraster 0.1.1, one run on each of the two machines:

| Seed | Wall time for 10M env steps | Env steps/s | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 643 s | 15,564 | 100.00 % / 100.00 % | 0 / 0 | 17,304 / 17,374 |
| 3 | 630 s | 15,880 | 100.00 % / 100.00 % | 0 / 0 | 17,963 / 17,909 |

The same two seeds with uniraster 0.2.0, the current source, once more one run on
each of the two machines:

| Seed | Wall time for 10M env steps | Env steps/s | Floor-start success, evaluation 1 / 2 | Time-outs, evaluation 1 / 2 | Episodes, evaluation 1 / 2 |
| --- | ---: | ---: | --- | --- | --- | --- |
| 1 | 619 s | 16,173 | 100.00 % / 100.00 % | 0 / 0 | 16,170 / 16,211 |
| 3 | 617 s | 16,235 | 100.00 % / 100.00 % | 0 / 0 | 18,012 / 17,963 |

`franka_pick_cube_vision_privileged_critic` trained the same budget once, seed 3 on the second machine: 302 s, 33,143 env steps/s, 100.00 % / 100.00 % floor-start success, time-outs 0 / 0 (19,816 / 19,835 episodes).

### Other configurations

Final checkpoints, evaluated the same way unless noted.

| Configuration | Seeds | Floor-start success per seed | Note |
| --- | --- | --- | --- |
| Menagerie meshes (`env.scene.visual_model_file=null`) | 1, 2, 3 | 99.36 %, 99.98 %, 100.00 % | two seeds on an RTX 4090, one on an RTX 6000D |
| 20 steps per env (the upstream batch geometry), 489 iterations | 1, 2, 3 | 97.06 %, 100.00 %, 100.00 % | seed 1 destabilised at about 9.3M steps |
| TF32 matmul | 3 | 100.00 % and 99.72 % with Menagerie meshes, 99.90 % with the visual twin | RTX 4090, RTX 6000D, RTX 4090 |
| Privileged critic (`franka_pick_cube_vision_privileged_critic`) | 1 | 100.00 % | on an RTX 6000D, with eight epochs and the Menagerie meshes |
| 4096 envs, 245 iterations | 1 | 0.10 % | did not learn |

Each value is the mean of two evaluations; the 20-step seed-1 run was at 100.00 % from 2.05M
to 9.22M steps, then its value loss rose from 0.013 to 2.9 at iteration 453 and its mean
episode length from 12 to 40 to 80 steps. The owner keeps 10 steps per env for that reason.

Changes of the PPO recipe did not make the time to the criterion shorter and more
reliable on the pixels-only owner. The runs below were stopped by the rule of this page,
one or two per change; "not passed" is a run that reached its cap without passing:

| Change | Stopped at iteration | Note |
| --- | --- | --- |
| Pixels-only owner, 4 epochs | 125, 175 | 100.00 % at both stopped checkpoints |
| Pixels-only owner, 16 epochs | not passed at 200, not passed at 200 | 58.93 % and 3.90 % at the final checkpoints |
| Pixels-only owner, 16 minibatches | not passed at 250, 200 | 99.97 % at the final checkpoint of the first run |
| Pixels-only owner, learning rate 2e-3 | not passed at 350, 100 | 3.61 % at the final checkpoint of the first run |
| Pixels-only owner, adaptive learning rate (`desired_kl` 0.02) | not passed at 350 | 98.75 % at the final checkpoint |
| Pixels-only owner, initial standard deviation 0.5 | 300, 200 | |
| Pixels-only owner, 20 steps per env | 75, 125 | 1.5M and 2.6M env steps, 110 s and 178 s |
| Privileged critic, 8 epochs | 75, 125, 50, 75, 50, 50, 75, 200 | 29 s to 104 s; an iteration takes 0.50 s |
| Privileged critic, 2 epochs | 100, 50, 100, 75 | four epochs on the same seeds: 50, 50, 50, 75 |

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

### uniraster's OptiX backend

uniraster has two backends: `splitspace`, the CUDA rasterizer that the owners of this
page use by default, and `optix`, which traces the camera rays with NVIDIA OptiX and
arrived in 0.3.0. The second is one append override away ("Commands") and needs the
`optix` extra of this package, an NVIDIA GPU and an R590 driver or later. The RTX 4090
hosts behind the tables above run R580 drivers, on which the backend does not load, so
the backend comparison below ran on one RTX 6000D with driver 595.112.07, the
`splitspace` runs included, and is not comparable with the RTX 4090 tables above.
Everything below was measured on uniraster 0.3.1, except the render times and the
runs marked 0.3.2. 0.3.2 is 0.3.1 with the edge pixels of `splitspace` repaired (see
below), and 0.3.4, the version this repository locks, renders the same image on this
task (see below); the numbers of 0.3.0 are quoted where they differ.

**The image changed in 0.3.1.** 0.3.1 rebuilt the `splitspace` rasterizer and aligned
its shading and focal length with `optix`, so the default camera image of this task got
darker: the mean colour over 1024 environments went from (0.60, 0.71, 0.78) in 0.3.0 to
(0.38, 0.51, 0.60), the value `optix` had all along. A policy trained on the earlier
image loses success on the new one. The ten checkpoints that the 0.3.0 runs of the two
RTX 4090 hosts left, each evaluated once more under 0.3.0 and then under 0.3.1 (1024
envs x 210 steps, deterministic actions, floor-start success):

| Owner | Seed | Images of 0.3.0 | Images of 0.3.1 |
| --- | --- | ---: | ---: |
| Privileged critic | 1 | 100.00 % | 86.09 % |
| Privileged critic | 2 | 100.00 % | 98.39 % |
| Privileged critic | 3 | 100.00 % | 93.80 % |
| Privileged critic | 4 | 100.00 % | 7.58 % |
| Privileged critic | 5 | 100.00 % | 93.12 % |
| Pixels only | 1 | 99.97 % | 91.78 % |
| Pixels only | 2 | 97.41 % | 86.71 % |
| Pixels only | 3 | 99.85 % | 55.16 % |
| Pixels only | 4 | 99.98 % | 78.36 % |
| Pixels only | 5 | 99.99 % | 91.39 % |

The configuration is the same before and after, so the sim2sim contract does not see
the change. Evaluate a vision checkpoint trained before 0.3.1 before relying on it, or
train it again. Training on the new image works as before: on the RTX 4090 with the
default command, the privileged critic passed in five of five runs in 17 s to 32 s and
pixels only in three of five (55 s, 75 s and 91 s; the other two reached the cap at
99.99 % and 5.41 %). With 0.3.2 on the same two hosts the privileged critic passed in
four of five runs in 18 s to 32 s (the fifth stayed at 0.59 %) and pixels only in five
of five (49 s to 80 s).

**The two backends now render nearly the same image.**

```{figure} /_static/images/uniraster_optix_franka.png
:alt: The front camera of eight environments at the same poses, rendered by uniraster's splitspace backend and by its optix backend with the absolute difference between them, and below it the brighter image of uniraster 0.3.0
:width: 100%

The `front` camera of eight of the 1024 environments at the same poses after eight
iterations of the privileged critic, at the 64x64 of the task and enlarged 4x with
nearest neighbours: `splitspace`, `optix`, and eight times their absolute difference,
where a brighter pixel is a larger one. The last row is the `splitspace` image of
0.3.0, from another run and at other poses.
```

Over the 1024 environments of that render, the mean absolute RGB difference between the
two backends is 0.002 on the scale from 0 to 1 (0.204 in 0.3.0), and 0.27 % of the
values differ by more than 2/255 (99.76 % in 0.3.0). The arm, the floor and the
background differ by one or two levels of 255; the red box is darker under
`splitspace`, with a red channel of 139 to 184 against 162 to 215 in the frames of the
figure. The depth buffer has a mean difference of 0.00002 m, and 0.009 % of the pixels
lie further apart than 1 cm. Rendered a second time from the same poses, both backends
return the same image to the last bit.

0.3.1 had one defect, which 0.3.2 fixes (unilabsim/uniraster#13): `splitspace` left
single pixels of a dynamic mesh showing its far side or what lies behind it. In the
scene of `tests/envs/test_mjwarp_camera_observation.py`, a sphere under a camera, one of
the four pixels of the sphere read 1.06 m instead of 0.93 m at 8x8, and at 64x64 four of
its 188 pixels were missing. 0.3.2 anchors the edge functions of a triangle to one of
its vertices, and the sphere is watertight again at every size from 8x8 to 256x256,
with a fixed and with a mounted camera; 0.3.0 had neither defect. In one render
of 1024 environments, at poses where both versions ran, the image of 0.3.2 differs
from that of 0.3.1 in about 70 of 4.2 million pixels. Against `optix`, the depth
differences beyond 1 cm that do not lie on a silhouette edge go from one pixel to
none; the 307 to 311 on silhouette edges are the same before and after, because a
rasterizer and a ray tracer fill an edge differently. The test judges the sphere by
its centre pixel again.

**0.3.3 and 0.3.4 keep that image.** 0.3.3 ships the CUDA library of 0.3.2 unchanged
and adds native AMD GPU support to `splitspace`. 0.3.4 makes the rasterizer faster
and, in a tile that holds more triangles than its list takes, rasterizes all of
them, where the versions before it dropped some. 0.3.4 differs from 0.3.3 only in
the `splitspace` CUDA library and the version string; its `optix` backend was not run
again. On this task at 64x64 no pixel changes: on the RTX 4090, the 1024
environments at the poses of a privileged critic run in training, rendered by 0.3.4,
are bit for bit the frames of 0.3.3, RGB and depth alike. 0.3.4 was not timed in
training.

**Render time**, one render after another from the same poses, each timed with CUDA
events, the median of 100 renders after 10 of warm-up, on the RTX 6000D:

| One camera | `splitspace` 0.3.0 | `splitspace` 0.3.2 | `optix` |
| --- | ---: | ---: | ---: |
| 1024 envs at 64x64, this task | 7.2 ms | 1.7 ms | 0.45 ms |
| 128 envs at 64x64 | 1.5 ms | 0.29 ms | 0.15 ms |
| 1024 envs at 128x128 | 7.2 ms | 2.3 ms | 1.3 ms |
| 1024 envs at 256x256 | 9.8 ms | 3.4 ms | 4.3 ms |

On the RTX 4090, where only `splitspace` runs, the same loop went from 7.2 ms to
1.9 ms at 64x64, from 7.4 ms to 2.6 ms at 128x128 and from 10.1 ms to 3.7 ms at
256x256 with 0.3.2 (the versions on two hosts with that GPU). A `splitspace`
renderer of 1024 images at 256x256 holds 2.4 GB of torch allocation instead of
6.3 GB. The training loop
gains a smaller share than that, because the render is one part of the control step.
The collection of one iteration took 140 ms to 149 ms with `splitspace` and 105 ms to
140 ms with `optix` for the privileged critic, and 120 ms to 144 ms against 106 ms to
140 ms for pixels only; with `splitspace` 0.3.0 it was 166 ms to 186 ms and 166 ms to
201 ms. On the RTX 4090 the privileged critic's collection went from 169 ms to 187 ms
per iteration to 136 ms to 142 ms.

Five seeds per backend and owner, one run each on the RTX 6000D with uniraster 0.3.1,
with the default budget and the stop rule; the training process is the whole `train`
command. The last
checkpoint of every run was evaluated with the images of the backend it was trained
with and with those of the other backend (1024 envs x 210 steps, deterministic
actions):

| Owner | Seed | Backend | Stopped at iteration | Training process | Floor-start success, own images | Floor-start success, other backend's images |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Privileged critic | 1 | `splitspace` | 75 | 28 s | 100.00 % | 100.00 % |
| Privileged critic | 1 | `optix` | 50 | 21 s | 100.00 % | 100.00 % |
| Privileged critic | 2 | `splitspace` | 50 | 19 s | 99.92 % | 99.89 % |
| Privileged critic | 2 | `optix` | 75 | 25 s | 100.00 % | 100.00 % |
| Privileged critic | 3 | `splitspace` | 100 | 31 s | 99.99 % | 99.99 % |
| Privileged critic | 3 | `optix` | 147 (cap) | 40 s | 79.79 % | 77.19 % |
| Privileged critic | 4 | `splitspace` | 75 | 26 s | 100.00 % | 100.00 % |
| Privileged critic | 4 | `optix` | 100 | 29 s | 99.95 % | 100.00 % |
| Privileged critic | 5 | `splitspace` | 75 | 23 s | 100.00 % | 100.00 % |
| Privileged critic | 5 | `optix` | 75 | 24 s | 99.99 % | 100.00 % |
| Pixels only | 1 | `splitspace` | 125 | 62 s | 99.94 % | 99.92 % |
| Pixels only | 1 | `optix` | 100 | 52 s | 99.93 % | 99.87 % |
| Pixels only | 2 | `splitspace` | 147 (cap) | 80 s | 81.41 % | 79.70 % |
| Pixels only | 2 | `optix` | 147 (cap) | 78 s | 99.89 % | 99.81 % |
| Pixels only | 3 | `splitspace` | 125 | 61 s | 100.00 % | 100.00 % |
| Pixels only | 3 | `optix` | 147 (cap) | 69 s | 0.39 % | 0.20 % |
| Pixels only | 4 | `splitspace` | 100 | 53 s | 99.97 % | 99.94 % |
| Pixels only | 4 | `optix` | 147 (cap) | 73 s | 99.91 % | 99.97 % |
| Pixels only | 5 | `splitspace` | 147 (cap) | 70 s | 99.68 % | 99.18 % |
| Pixels only | 5 | `optix` | 100 | 53 s | 99.94 % | 99.98 % |

The privileged critic passed in five of five runs with `splitspace` (19 s to 31 s) and
in four of five with `optix` (21 s to 29 s; the fifth read 1.44 % at the last probe
and 79.79 % at the cap). Pixels only passed in three of five runs with `splitspace`
(53 s to 62 s) and in two of five with `optix` (52 s and 53 s); at the cap the others
ended at 99.68 % and 81.41 % with `splitspace`, and at 99.89 %, 99.91 % and 0.39 %
with `optix`. The two backends are now close in the training loop: the passing
`splitspace` runs took about as long as the passing `optix` runs. Of the seventeen
runs that reached 99 % on their own images, the largest loss on the other backend's
images is 0.50 points. With 0.3.0 the same twenty runs gave five of five and four of
five for the privileged critic and two of five for pixels only on both backends, and a
policy did not move between the backends: of the ten `optix` runs only one stayed
above 95 % on `splitspace` images, while seven of the nine learned `splitspace` runs
did on `optix` images.

`env.observations` is part of the sim2sim contract, so `uv run eval` compares the
override with the run before it builds the environment. A run trained with `optix`
evaluates with the same override and is refused with `CrossBackendIncompatibleError`
when the override names `splitspace` or is missing. `training.sim2sim_strict=false`
turns the refusal into a warning; the last column above was measured with it. With
the two commands of the Commands block, one more run of the privileged critic with
`optix` passed at iteration 100 in 32 s and evaluated at 99.87 % with the same
override.

## Throughput

One training process per GPU, no rendering of a video; the 64x64 camera image is rendered
for the policy input only.

| GPU | Visual meshes | Env steps/s | Wall time for 10M env steps | Collection / learning time per iteration |
| --- | --- | ---: | ---: | --- |
| RTX 4090 | Menagerie | 7,995 to 8,115 | 1,264 to 1,283 s | 0.77 s / 0.49 s |
| RTX 4090 | visual twin | 14,573 to 14,631 | 684 to 687 s | 0.26 s / 0.44 s |
| RTX 6000D | Menagerie | 10,893 | 921 s | 0.60 s / 0.32 s |
| RTX 6000D | visual twin | 17,898 to 17,983 | 558 to 561 s | 0.25 s / 0.32 s |
| RTX 4090 | visual twin, privileged critic with four epochs | 26,231 to 30,345 | not run | 0.26 s / 0.12 s |
| RTX 4090 | visual twin, reset-boundary render | 14,410 to 15,542 | 630 to 643 s | 0.20 s / 0.47 s |
| RTX 4090 | visual twin, privileged critic with four epochs, reset-boundary render | 26,599 to 30,756 | not run | 0.20 s / 0.14 s |
| RTX 4090 | visual twin, reset-boundary render, uniraster 0.2.0 | 16,173 to 16,235 | 617 to 619 s | 0.19 s / 0.44 s |
| RTX 4090 | visual twin, privileged critic with four epochs, reset-boundary render, uniraster 0.2.0 | 33,143 | 302 s | 0.18 s / 0.12 s |

The RTX 4090 rows with the visual twin are the current encoder; the other three rows
were measured before the encoder change and were not repeated. The change is small:
the encoder no longer pads before its first max-pool, whose padding is empty for a
64x64 image and only copied the activation, and it applies ELU in place. The
forward is the same to the last bit. Measured on one RTX 4090 with the visual twin
and the two encoders in turn, an iteration went from 0.77 s to 0.71 s: collection
from 0.28 s to 0.27 s and learning from 0.49 s to 0.44 s. Before the change the
visual-twin runs took 732 to 741 s for 10M env steps at 13,524 to 13,696 env
steps/s with 0.26 s / 0.49 s per iteration. On the backward pass the gradient
differs from the previous encoder's by about 1e-6 relative, which is also how much
it differs between two runs of the same encoder: the convolution backward of cuDNN
is not reproducible to the last bit.

uniraster 0.3.1 and 0.3.2 bring the privileged critic's collection on the RTX 4090
down to 0.14 s per iteration (0.18 s in the last row, 0.17 s to 0.19 s with 0.3.0).
0.3.4, the version this repository locks, renders the same image ("uniraster's OptiX
backend") and was not timed in training.

Enabling TF32 matmuls gave no gain. The throughput was 8,175 against 7,995 and 8,115 env
steps/s on the RTX 4090 with Menagerie meshes, 10,649 against 10,893 on the RTX 6000D with
Menagerie meshes, and 13,677 against 13,524 to 13,696 on the RTX 4090 with the visual twin:
differences of at most about 2 %, in both directions, which is also the spread between the two
RTX 4090 machines without TF32. The learning time per iteration was 0.483 s against 0.485 s
and 0.489 s on the RTX 4090 and 0.307 s against 0.323 s on the RTX 6000D, where the collection
time rose at the same time, from 0.597 s to 0.635 s.

The fifth row is the privileged critic with four epochs before the reset-boundary
render, measured over eight runs with the stop rule. Its learning time is 0.12 s,
because the value function is a small MLP and each batch is trained four times
instead of eight.

Rows six and seven are the two owners with the reset-boundary render of
`mdp.CameraImage` (`reset_render_max_envs: 128`), measured on uniraster 0.1.1 over
the runs of the round before. The selected-row autoreset resets a few rows of
almost every control step and reads the camera term once more at the reset
boundary; before, that read rendered the whole batch a second time. Now it renders
the reset rows through a second renderer of at most 128 rows, and a larger reset
renders every row. On one RTX 4090 with uniraster 0.1.1 a control step of the
privileged critic went from 26.0 ms to 19.7 ms: the reset-boundary render costs
1.4 ms where the second full render cost 7.5 ms. An iteration of the pixels-only
owner went from 0.71 s to 0.67 s and one of the privileged critic from 0.39 s to
0.34 s.

The last two rows repeat the two owners on uniraster 0.2.0, the current source,
over the runs of the tables above. An iteration takes about 0.64 s to 0.69 s
with the pixels-only critic (0.19 s of collection and 0.44 s of learning) and
about 0.31 s to 0.37 s with the privileged one (0.18 s and 0.12 s). A
control step of the training loop takes 19.6 ms with the pixels-only critic and
18.8 ms with the privileged one. uniraster 0.2.0 projects, shades and bins the
dynamic meshes in one kernel, which halves the GPU time of one render of the 1024
envs: 2.6 ms in a tight loop against 5.1 ms before. Inside the training loop the
gain is smaller, because the cost of a render depends on the poses: 2.8 ms in a
tight loop when every env has the same pose, 4.3 ms on the poses of an untrained
policy and 6.9 ms for the same render measured between two device syncs after a
few PPO updates. The reset-boundary render was measured once more on this version
with the stop rule off and a fixed 60 iterations, the same seed and the renderer
on and off: the collection time of a control step is 20.4 ms
against 26.2 ms with the pixels-only critic and 19.6 ms against
23.4 ms with the privileged one. Between syncs a step of the privileged critic spends 6.9 ms in
the camera render of the whole batch, 5.7 ms in the ten physics substeps, 2.5 ms
in the rest of the reset path, 1.4 ms in the reset-boundary render, 1.0 ms each
in the policy and in the inverse kinematics of the action and 0.6 ms in the
termination, reward and metric terms. The 20.7 ms they add up to exceed the
18.8 ms of the step, because the syncs keep the CPU launches from overlapping the
GPU work. The learning time is 0.44 s with the pixels-only critic and 0.12 s
with the privileged one.

Upstream trains the same budget of 10M env steps. Its vision notebook says that the policy
"takes roughly 7 minutes to train on a RTX 4090 GPU"
(`rss2025/learning/notebooks/vision.ipynb` in the MuJoCo Playground repository, commit
`6f0fd184`), which is about 24k env steps per second by division. That is a notebook
statement measured with Brax and MJX; it was not reproduced here, and the only numbers
measured for this page are the ones in the table. By that measure the pixels-only owner is
slower than the statement (about 16.2k env steps/s on the RTX 4090 with
uniraster 0.2.0) and the privileged critic is above it (33k); its shorter
training time comes from reaching the criterion in 0.51M to 1.28M env steps, not
only from a faster step.

## Differences from upstream

The environment is `PandaPickCubeCartesian` with `vision=True` from MuJoCo Playground at
commit `6f0fd184`. The PPO recipe is Brax's vision PPO; Brax facts below were read from the
`google/brax` `main` branch on 2026-12-13, because the Playground repository pins no Brax
version.

| Topic | Upstream | This owner |
| --- | --- | --- |
| PPO batch geometry | 20,480 env steps per training step (256 sequences x 10 steps x 8 minibatches), minibatches of 2,560 transitions | 10,240 env steps per iteration (10 steps x 1024 envs), minibatches of 1,280, 147 iterations by default (977 for upstream's 10M env steps): twice the gradient steps on half the batch. The 20-step variant is reported above as an alternative |
| Action distribution | tanh-normal with a state-independent standard deviation. The action stays within -1 and 1, so the hand moves at most 0.005 m per control step | Gaussian with a state-independent learnable standard deviation (0.48, 0.81, 0.55 for the three actions at the final checkpoint of the default training command with seed 1), neither squashed nor clipped. In a recorded 16-env rollout of that checkpoint the actions reach 3.2 (`dy`), 7.3 (`dz`) and 6.4 (gripper), and `dz` is above 1 in 42 % of the actions. The hand therefore goes down 0.15 m and lifts the box into the band in a median of 18 control steps (14 to 76) over the 305 floor-start episodes. Taken at 0.005 m per step, that vertical path needs at least 53 control steps, 58 for the median episode. A policy trained under `tip_action_limit: 1.0` takes a different, shorter path and picks in 48 steps (seed 3) and about 50 (seed 1); one of three seeds does not learn |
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
one, so a floor-start pick takes a median of 18 control steps here, about 0.9 s, in a
recorded 16-env rollout of the final checkpoint of the default training command (12 and
about 0.6 s for a final checkpoint of the 10M budget). The success rates on this page are
therefore not comparable with an upstream number one to one.
Clamping the actions to the upstream range does not close the gap: the clamp bounds the hand
and not the policy, and one of three seeds did not learn (see "Tip actions limited to the
range from -1 to 1"). The visual twin is defined by
`src/unilab/assets/robots/franka/decimation_plan.json`; the plan is rebuilt with
`uv run python -m scripts.tools.franka_visual_twin --decimate` and a local copy is compared
with it by `--check`. See {doc}`../../4-developer_guide/7-motion_assets`.

## Limitations

- Seeds reach the criterion at different times, and one seed is not one trajectory:
  the stopping iteration differs from run to run, because the convolution backward of
  cuDNN is not reproducible to the last bit. The pixels-only recipe stopped at
  iterations 75 to 125 in the four runs above that passed, and one seed did not
  pass inside the default budget: it read 3.70 % at the last probe and 50.00 % and
  51.65 % at the final checkpoint of the cap. With a cap of 977 iterations, earlier
  runs of the same recipe stopped at 100 to 150, at 200 and 75 in two earlier runs,
  and at 100 to 325 in the runs under the earlier 40-step probe. The privileged
  critic stopped at 50 to 125 above, at 50 to 75 in eight runs before uniraster
  0.2.0, at 75 to 250 in eight runs before the reset-boundary render, and at 50 to
  100 in the sixteen runs made while its recipe was tuned. A policy that does not
  pass before the cap ends the run at the cap, and its last checkpoint can be far
  from the criterion.
- Seeds reach the plateau at different times. With Menagerie meshes, seed 1 passes 90 %
  floor-start success only between 5.63M and 6.14M env steps; the other seeds do so between
  0.5M and 3.07M.
- The stop rule ends a run only at a probe, and it does not make a policy learn
  faster. Probes start at iteration 50 and come every 25, so a run can train up to
  24 iterations past the point where its policy first passes: about 15 s with the
  pixels-only recipe and 8 s with the privileged critic. No run passed at iteration 25.
  A passing probe costs 0.2 s to 1.1 s, a failing screen about 0.6 s and a failing
  confirmation about 3.5 s.
- The Playground time is a notebook statement that was not reproduced here, and
  Playground reports no success rate for its final policy. The speed-ups against it
  compare training times on the same GPU, not measured times to one criterion.
- The rest of an iteration is harder to remove: 0.19 s of collection, about 19 ms per control
  step, of which the camera render of the whole batch takes 4 ms to 7 ms depending
  on the poses and the physics step 5.7 ms; and 0.44 s of learning with the pixels-only critic
  (0.12 s with the privileged one). In one update of the privileged critic the
  convolution backward takes about a third of the 0.12 s of GPU time and small
  elementwise operators of the PPO update another third. About 3 s of process time
  lie before the first iteration: 1 s of imports and 2 s of building the env, the
  backend and the renderer.
- The same seed is not the same trajectory on another GPU. With the visual twin, seed 3 is at
  92.2 % after 1.02M steps on an RTX 6000D and at 0.0 % after the same number of steps on an
  RTX 4090.
- The 4096-env variant did not learn (0.10 %).
- Inside the upstream action range (`tip_action_limit: 1.0`) one of three seeds did not learn
  to pick in 10M env steps (0.10 %). The recipe is less reliable there; this is an open gap
  against upstream's tanh-normal policy.
- One fixed camera and no visual randomization. This is upstream's default setting as well.
- Everything on this page is in simulation. No sim-to-real result is claimed.
