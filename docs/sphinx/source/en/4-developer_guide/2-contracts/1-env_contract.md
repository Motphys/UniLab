# Env Contract

The environment lifecycle is owned by `src/unilab/base/base.py` and
`src/unilab/base/torch_env.py`; the structural contract injected into RL
runners and collectors lives in `src/unilab/base/contracts/`. Observation-group
semantics are recorded in
{doc}`/adr/ADR-0005-unified-obs-critic-env-and-ipc-contract`.
{doc}`/adr/ADR-0011-torch-only-manager-based-runtime` and
{doc}`/adr/ADR-0012-sole-tensor-manager-and-scoped-backends` update the tensor
carrier; they do not replace the `obs` plus optional `critic` semantics.

## Required Shape

- `TorchEnvState.obs` is `dict[str, torch.Tensor]`. It is not a flat tensor.
- The required actor observation key is `obs`.
- The only optional critic-only observation key is `critic`.
- `obs_groups_spec` maps each observation group name to its flat dimension.
  Wrappers and learners use this map to size actor and critic paths.
- Image observation terms never change that shape: an image is published
  flattened inside its `(num_envs, dim)` group. An env whose groups carry image
  terms exposes their channel-first layouts through the optional
  `obs_image_spec` property, read with
  `unilab.base.contracts.get_obs_image_spec`; an env without it publishes plain
  vectors. See
  {doc}`/adr/ADR-0024-manager-camera-image-through-unisim-batch-render`.
- `reset(env_ids)` accepts a one-dimensional Torch integer tensor (or `None`)
  and returns `(obs_dict, info_dict)`. Observation tensors remain full-width
  `(num_envs, dim)`; only selected rows are reset and updated, while unselected
  rows retain their previous observations.
- `step(actions)` on `TorchEnv` accepts a contiguous float32 Torch tensor and
  returns `TorchEnvState`; external adapters may transfer tensors to a trainer
  device only at the adapter boundary.
- Public `obs`, `reward`, `terminated`, and `truncated` outputs are fresh and
  caller-owned. They do not alias mutable Manager or internal working/reset
  carriers, and later steps do not mutate them.
- There is no legacy environment fallback. Unsupported devices, carriers, and
  backend tensor lifecycles fail closed.

## Owner Responsibilities

- Env code owns MDP semantics, observation construction, rewards, termination,
  truncation, reset behavior, and final-observation handling.
- When an async backend publishes a `CompletionToken`, `TorchEnv` uses that
  public receipt to order the current Torch stream before the next
  state-feedback Manager action/read/control write and before final Manager
  state update. Feed-forward stepping remains one batched backend call, and
  synchronous producers without a receipt perform no read gate. Task code must
  not override physics stepping or use backend-private streams/events for this
  ordering.
- Runners and learners must not invent critic observations by concatenating
  fields outside the env owner layer.
- If a third-party library still calls critic observations "privileged", keep
  that name translation inside the adapter. Inside UniLab, the key is `critic`.
- Manager terms declare tensor reads on the cold path. Ordinary
  `tensor_sensor_names` / `tensor_body_names` requests remain packed scalar/body
  reads. A term that consumes UniSim's ordered body-pair aggregation declares
  `tensor_body_pair_contact_names`; `EntityScene.compile_tensor_reads` cold-binds
  the ordered names on the requested Torch device and exposes the validated
  live batch through `SceneTensorReadPlan.body_pair_contact_view`. Access never
  binds or refreshes; reset, ordinary update, in-phase mutation repacking, and
  state-feedback substeps all call the plan's explicit refresh boundary.
  Event, reward, termination, and observation functions may declare this
  attribute. Declarations for one entity must use the identical ordered name
  tuple, which keeps slot semantics unambiguous without per-term rebinding.
- An entity that declares `site_names` publishes its site state every read
  phase. `EntityData.site_pos_w`, `site_quat_w`, `site_lin_vel_w`, and
  `site_ang_vel_w` are `(num_envs, num_sites, ...)` carriers in the declared
  site order, derived from each owning body's tracked link state and the public
  `SimBackend.get_ray_site_frames` local frame; the linear velocity is taken at
  the site origin. `SceneTensorReadSpec.site_names` requests the publish and
  `SceneTensorReadPlan.site_tensor_view` returns the phase view. Before a plan
  is compiled the carrier is zero-valued so Manager construction can probe term
  shapes; afterwards an unrefreshed phase fails closed. Entities without sites
  return empty tensors, and sites owned by the static world body keep a constant
  pose with zero velocity. On MuJoCo and MJWarp, the Manager cold-compiles
  authored model sources to track only dynamic site-owning bodies in addition to
  the root and explicitly declared bodies; sources that cannot be resolved before
  materialization retain full named-body tracking. Because the public local-frame
  contract is canonical, scene and physical-entity fixed variants with different
  site frames are rejected with the variant, site, and changed fields identified.

## Evidence In Repo

- Env base contract: `src/unilab/base/base.py`
- RL injection contract: `src/unilab/base/contracts/env.py`
- Torch env lifecycle: `src/unilab/base/torch_env.py`
- RSL-RL adapter boundary: `src/unilab/rl/adapters/rsl_rl/vec_env.py`
- Final-observation lifecycle: `src/unilab/base/torch_env.py`
- Tests: `tests/base/test_torch_env.py`, `tests/base/contracts/test_env.py`,
  `tests/envs/test_manager_based_rl_env.py`, `tests/rl/runtime/ipc/`
