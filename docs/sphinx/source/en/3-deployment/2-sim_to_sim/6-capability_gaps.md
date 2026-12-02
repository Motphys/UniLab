# Capability Gaps

This page records selected, test-backed gaps in the current playback and
terrain/DR contracts. Task support still requires an owner YAML, registration,
and runtime evidence.

## Playback and height scanning

```{list-table}
:header-rows: 1
:widths: 30 14 14 18 24

* - Capability
  - MuJoCo
  - MJWarp
  - Motrix
  - Genesis
* - `supports_physics_state_playback`
  - Yes
  - Yes
  - Yes
  - Yes
* - `supports_native_interactive_renderer`
  - No
  - No
  - Conditional
  - Yes
* - `supports_native_video_capture`
  - No
  - No
  - Conditional
  - Yes
* - `bind_height_scanner(...)`
  - Yes
  - No
  - Yes
  - No
```

Motrix disables its two native-renderer flags in whole-model-variant mode.
Although the Genesis adapter declares physics-state playback, the top-level CLI
currently rejects `eval --render-mode viser` for Genesis and directs users to
its native renderer. These distinctions are implemented in the UniSim adapters,
`src/unilab/cli.py`, and tests including `tests/base/test_mjwarp_playback.py`,
`tests/base/test_mjwarp_capabilities.py`, `tests/base/test_genesis_backend.py`,
and `tests/base/test_motrix_backend_options.py`.

## DR is a runtime capability set

`apply_interval_randomization(...)` existing on the base interface does not mean
that every DR field is implemented. Inspect `get_dr_capabilities()` for the
concrete backend and bind every requested term on the cold path. Missing
capabilities fail closed; they are not warning-only no-ops.

Current owner examples make the remaining gaps explicit:

- SAC/FlashSAC G1 motion owners disable `foot_friction` on Genesis because the
  required per-environment geom-friction operation is unavailable.
- The Motrix G1 motion owner disables `push_robot`; the MJWarp owner narrows
  angular push components to zero because that capability is absent.
- Position-actuator gain and geom-friction support on Motrix depends on runtime
  capability detection, rather than being universally available in every mode.

Disabling or narrowing an event can preserve a valid training configuration,
but it changes the training distribution. It is not physics or reward parity.
Record that difference with the owner and re-run the nominal and randomized
parity checks.

## Contract and config-audit limits

The config guard covers selected policy-I/O fields, not every backend feature.
Likewise, `scripts/audit_sim2sim_contracts.py` compares only its configured
backend pairs and reports `N/A` when none applies. Neither result proves that a
task's sensors, terrain, DR, contacts, renderer, or convergence are supported.

Use `unisim.backend.base` as the interface source, concrete UniSim adapters and
`tests/base/` as implementation evidence, and the generated support matrix for
support claims. When a capability changes, update its adapter/tests and the
relevant support evidence rather than treating this page as the source of truth.

## See also

- {doc}`1-backend_swap`
- {doc}`5-playback_and_snapshot_differences`
- {doc}`7-config_guard`
- {doc}`../../4-developer_guide/2-contracts/2-backend_contract`
