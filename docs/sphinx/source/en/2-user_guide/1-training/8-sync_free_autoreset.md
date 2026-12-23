# Sync-Free Autoreset and Reset CUDA Graph

By default, `TorchEnv` resets done rows through row indices: it reads the done
mask on the host (`any()`), builds `env_ids` with `nonzero`, and launches reset
kernels whose shape depends on the number of reset rows. Each of these steps
synchronizes the host with the GPU.

A fixed-shape path removes these synchronizations, and on CUDA it can
replay the whole reset segment as one CUDA graph. The path is controlled by a
single public switch, `env.autoreset_cuda_graph`, which defaults to `false`;
tasks that opt in with an explicit `true` enable the fixed-shape behavior.

Implementation: `src/unilab/base/torch_env.py`,
`src/unilab/base/reset_selection.py`, `src/unilab/base/autoreset_graph.py`,
`src/unilab/base/host_transitions.py`. Tests:
`tests/envs/test_fixed_shape_autoreset.py`,
`tests/tasks/test_g1_motion_fixed_shape.py`.

## Requirements

- A Manager-based task whose every reset participant accepts a
  `ResetSelection` (see "Opting terms into `ResetSelection`" below).
  The G1 motion-tracking terms (`MotionCommand`, `JointPositionAction`, the
  motion body rewards and the anchor/body height terminations) already opt in.
- For the CUDA graph: a CUDA env device, and a backend that declares the
  `external_graph_capture` capability and implements
  `torch_graph_capture_scope`. MJWarp provides both in the pinned
  `unisim-core` 2.9.0 release.

## Configuration flags

`env.autoreset_cuda_graph` is the single public switch and defaults to
`false`. When enabled, it implies the whole fixed-shape chain; the intermediate
switches (`masked_autoreset`, `persistent_step_buffers`) and the graph warmup
are internal — derived from this switch or owned as constants by `TorchEnv` —
and are no longer configuration keys. Supplying a deleted key fails closed with
a config error. The fixed-shape chain also requires the deferred finite
validation mode: `finite_validation_mode='deferred'` is the default, and
`autoreset_cuda_graph=true` with `finite_validation_mode='strict'` fails closed
at env construction. Set the switch to `true` explicitly to opt in; the default
`false` keeps the selected-row eager path.

```bash
uv run train --algo flashsac --task g1_motion_tracking --sim mjwarp env.autoreset_cuda_graph=true
```

| Flag | Default | Effect |
| --- | --- | --- |
| `autoreset_cuda_graph` | `False` | Runs the autoreset on every step as a full-width `reset(ResetSelection)` under the device done mask (no `any()` gate, no `nonzero`), keeps internal working/reset carriers at fixed addresses, defers every fail-closed finite check to the poll boundary, and — on CUDA — captures the masked autoreset segment, including the backend reset, into one `torch.cuda.graph` and replays it afterwards. Public step outputs are freshly published outside that segment. Requires a CUDA device, a backend with external graph capture, and `finite_validation_mode='deferred'`. |
| `autoreset_graph_capture_mode` | `"thread_local"` | `torch.cuda.graph` capture error mode: `"global"`, `"thread_local"` or `"relaxed"`. |

The MJWarp backend options follow the env's single validation strictness
(`env.finite_validation_mode`, issue #2618): deferred mode latches MJWarp's
fail-closed operand and reset-mask checks into device verdicts (the removed
`mjwarp_defer_tensor_validation` switch) that the env publishes at its
deferred-validation poll, and also removes the host reads from the eager steps
outside the captured segment; strict mode keeps MJWarp's per-call operand check
immediate (`mjwarp_validate_tensor_finite`). Inside a graph capture MJWarp
always defers.

Capture happens after two eager warmup executions so that lazily allocated
internal buffers exist outside the graph. Fresh public output publication runs
after the captured reset segment and does not participate in graph capture.

Invalid combinations fail when the environment is constructed: for example,
`autoreset_cuda_graph` on a non-CUDA device, or a backend without the
`external_graph_capture` capability.

## Behavior notes

**RNG draw order.** On the fixed-shape path the reset lifecycle runs on every
step; an all-false mask leaves the state unchanged. Full-width samplers, such as
the `MotionCommand` resample or the reset-event interval times, therefore draw
from the Manager RNG on steps where no row is done. With the same seed,
trajectories differ from the selected-row path. Compare the two modes
statistically, not value by value; MJWarp is not bitwise deterministic in any
case.

**Reset-mode DR replay cannot be disabled.** On backends that restore
model-field defaults at reset (such as MJWarp), the built-in reset-mode domain
randomization terms re-randomize through the packed reset transaction on every
step of the fixed-shape path. Skipping that replay is not supported: with
model-field writes restored to defaults, an un-replayed randomization would let
privileged observations and physics diverge from the first step. Running the
full reset lifecycle every step is the cost the fixed-shape path pays for its
sync-free, graph-capturable reset.

**`final_observation`.** It is published on every step and is meaningful only
on done rows.

**Deferred validation polling.** Every fail-closed check in the reset segment is
latched on the device. This covers finite checks, `TorchEnv.require` verdicts,
reset-mask containment and MJWarp/packed-reset verdicts.
`poll_finite_validation` reads all of them together every
`env.finite_validation_interval` steps (32 in the shipped configs). A
failure is therefore raised at the next poll, up to `interval - 1` steps after
the faulty step. Packed-reset failures name the poll step
(`first detected at poll boundary, step N`). To localize a fault, rerun with
`env.finite_validation_interval=1` so every step is a poll boundary.

**Reset diagnostics and episode logs use poll intervals.** Fixed-shape reset
counters and phase timings accumulate in persistent device buffers without a
host read in the step hot path. At each deferred-validation poll,
`RESET_DONE_DETAIL_TIMING_KEYS` in `src/unilab/base/backend_timing.py` are
drained into `info["timing"]` and the accumulators restart from zero:

- `reset_done_count` is the total number of reset rows in the interval. The
  other `*_count` keys sum their per-reset invocation counts (for example,
  active event terms or sampler dispatches); they are not row counts.
- `*_ms` keys sum phase elapsed time over every fixed-shape reset in the
  interval. CPU uses wall-clock spans; eager CUDA combines existing host owner
  timings with device spans; captured CUDA uses device-clock spans for every
  published env-owned phase, including graph replays. The outer
  `reset_done_reset_call_ms` overlaps its nested phases by design.
- Steps between polls publish `0` for every detail key as a no-publication
  placeholder. Do not interpret those zeros as an empty interval. At a poll,
  zero instead means no accumulated work or that the key has no producer on
  the current path (the same N/A convention as the selected-row schema).
  Backend-returned host-only nested `set_state_*` sub-timings cannot be
  replayed by a CUDA graph and stay N/A there; use the device-timed
  `dr_reset_set_state_ms` and higher-level reset phases for graph attribution.
- Device clock kernels come from `torch.cuda._compile_kernel` (NVRTC). If a driver
  rejects the PTX emitted by that NVRTC (for example an older driver paired with a
  newer PyTorch CUDA toolkit), compilation failure is cached per device and emits a
  single `RuntimeWarning` instead of failing the reset. Measured device phases run
  without timing and keep `0` in their timing keys, so reset phase `*_ms` values are
  N/A on that device; `reset_done_count` and other `*_count` keys are unaffected.

Episode logs (`Episode_Termination/*`, `Episode_Metrics/*` and command reset
metrics) drain at the same poll into `info["log"]`. Each value covers every
episode that completed since the previous poll, not just the current step.
With `autoreset_cuda_graph=false`, the selected-row lifecycle and its per-reset
publication semantics are unchanged.

**Host state under graph replay.** A CUDA graph replays device work only. Python
state that the reset segment changes, such as a pending-metrics flag or a host
lower bound, must be declared with
`unilab.base.host_transitions.record_host_transition`. The graph owner
re-applies these transitions after every replay. Undeclared host state keeps the
value it had at capture time.

**Tensor addresses under graph replay.** A CUDA graph records the storage
address of every tensor read by the captured segment. Read-plan packet tensors,
including named sensors, body blocks, site carriers, joint state and custom term
packet reads, must keep the same address across refreshes and replays; refresh
their values in place rather than rebinding the packet to a new tensor. A tensor
created afresh on every step is capture-safe only when it is both created and
consumed inside the captured segment.

When `autoreset_cuda_graph` is enabled, the read plan probes every device-resident
sensor and tracked-body source across two construction-time refreshes and rejects
unstable storage. From then on it reads the body blocks in the backend's declared
tracked-body order and selects its own rows itself: `mjwarp` serves its stable
sensor block only for that order and gathers a new tensor for any other request.
The same probe runs again right before the first capture, so a plan that the owner
compiled itself and installed on `scene.read_plan` after construction is covered
too. During capture the plan records the packet and site-carrier addresses
actually read. The existing replay-guard lifecycle compares them during early
replays and on the first replay after every refresh, and raises `GraphCaptureError`
before replay if an address changes. The guard checks addresses only; it does not
synchronize or read tensor values from the device.

## Step-output ownership

On both the eager and fixed-shape paths, `state.obs`, `state.reward`,
`state.terminated` and `state.truncated` are freshly published, caller-owned
tensors. They do not alias mutable Manager or internal working/reset carriers,
and later steps do not change their values. Consumers can therefore retain
`obs_t` and `next_obs_t` across transitions without defensive clones. The
fixed-address buffers required by reset capture remain internal and are not
publication slots.

Two fields have separate lifetimes:

- `state.info` is shared by reference: `info["steps"]` is a device tensor, but
  `info["timing"]`, `info["log"]` and other entries are replaced or mutated
  every step. Read them before the next `step` returns.
- `state.final_observation` aliases the env's single working scratch. It is
  valid until the next reset segment runs (every step on the fixed-shape
  path); clone it if it must be kept longer.

Tasks that retain custom per-step data must publish fresh tensors explicitly
or let the consumer take an ownership copy at its boundary. `TorchEnv` has no
custom-carrier registration or rotating public-output protocol.

## Opting terms into `ResetSelection`

A `ResetSelection` (`src/unilab/base/reset_selection.py`) is a persistent
full-width bool `mask` plus `row_ids = arange(num_envs)`. It is passed through
the existing `env_ids` reset arguments. A participant opts in by declaring
support and handling the selection as a masked full-width write.

- **Class-based terms** (commands, actions, class reward/termination/metric
  terms, class observation terms, stateful event terms) set
  `supports_reset_selection = True` and accept a `ResetSelection` in `reset`.
- **Function-style terms** (for example reset-mode event functions) use the
  `@reset_selection_capable` decorator, and their body must handle a
  `ResetSelection` argument.
- Write reset state with the helpers instead of indexing:
  - `fill_rows_(tensor, env_ids, value)` writes a constant;
  - `assign_rows_(tensor, env_ids, values)` writes a full-width tensor, or
    calls a factory `values(n)` that returns `n` rows (`num_envs` rows under a
    selection).

  Both accept row ids, `None`, or a selection.
- Do not read the mask on the host (`bool(mask.any())`, `.item()`,
  `nonzero`) inside `reset`; that reintroduces the synchronization.

```python
from typing import ClassVar

import torch

from unilab.base.reset_selection import ResetSelection, fill_rows_
from unilab.envs.mdp.actions.actions import BaseAction


class MyAction(BaseAction):
    # Re-declare on every subclass that overrides reset().
    supports_reset_selection: ClassVar[bool] = True

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        super().reset(env_ids)
        fill_rows_(self._my_state, env_ids, 0.0)
```

A declaration counts only at or below the class that defines the effective
`reset`. A subclass that overrides `reset` does not inherit its parent's opt-in
and is reported as a blocker until it declares support itself. A
`ResetSelection` is not a tensor, so unconverted code that receives one by
mistake fails at the first indexing operation instead of resetting wrong rows.

Some managers impose extra rules:

- `CurriculumManager` terms cannot run in a sync-free reset, because they
  publish host curriculum state.
- The reward, termination, observation and metrics managers check only their
  class-based terms. Stateless function terms need no declaration.

### Debugging `reset_selection_blockers`

With the fixed-shape path, `init_state` calls
`ManagerBasedRlEnv.reset_selection_blockers()`. It collects one entry per
unsupported participant from every manager and raises:

```text
NotImplementedError: masked_autoreset needs every reset participant to accept a
ResetSelection; unsupported: EventManager: <term name> (<function name>); ...
```

Each entry has the form `<Manager>: <term name> (<function or class name>)`. A
manager that cannot take a selection for a structural reason reports a sentence
instead. One example is `TerminationManager: episode counts are read on the
host unless finite_validation_mode='deferred'`.

To list blockers without starting a training run, construct the env with the
flag off and call the method:

```python
env.reset_selection_blockers()  # [] when the task can enable the fixed-shape path
```

Then convert, replace or remove each named term. Reset-randomization events are
common blockers; when a backend cannot negotiate them, the task owner must
disable those terms explicitly. The G1 motion-tracking owners keep the
canonical DR contract in
`src/unilab/conf/<algo>/task/g1_motion_tracking/base.yaml`, and backends without
reset-randomization support (for example the FlashSAC Newton owner) set the
unsupported event terms to `null` in their own leaf instead of forking the
contract.
