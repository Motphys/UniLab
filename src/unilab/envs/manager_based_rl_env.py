# Derived from mujocolab/mjlab v1.6.0 (0fb8a681),
# src/mjlab/envs/manager_based_rl_env.py.
# Copyright 2025, The mjlab Developers.
# Modified by UniLab for the Manager-Based/Torch runtime contracts; MITNC-1.0.
"""Community-compatible Manager-Based lifecycle with a Torch public contract."""

from __future__ import annotations

import gc
import math
import re
import secrets
import time
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import torch
from unisim.backend.base import (
    COMPLETION_CONTRACT_VERSION,
    CompletionToken,
    DebugOverlayGetter,
    DebugPrimitive,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
)
from unisim.backend.graph_capture import ExternalGraphCapture, GraphCaptureError

from unilab.base.backend_factory import (
    SELECTIVE_TRACKED_BODY_BACKENDS,
    close_backend,
    create_backend,
    env_backend_kwargs,
)
from unilab.base.base import EnvCfg
from unilab.base.config_overrides import (
    CONFIG_MAPPING_POLICY_KEY,
    MANAGER_TERM_MAPPING_POLICY,
)
from unilab.base.contracts.env import SIMULATION_ERROR_FIELDS, EnvAlgoCapabilities
from unilab.base.contracts.observations import ImageTermLayout
from unilab.base.contracts.rollout import CompiledStepRuntime, RolloutTensorBuffers
from unilab.base.cpu_runtime import apply_cpu_confinement
from unilab.base.entity import (
    EntityCfg,
    EntityScene,
    SceneBodyPairContactReadSpec,
    SceneTensorReadPlan,
    SceneTensorReadSpec,
)
from unilab.base.phase_timer import PhaseTimer
from unilab.base.reset_selection import ResetSelection
from unilab.base.reset_selectors import ResetMaskBuffer, resolve_reset_env_ids
from unilab.base.reset_state import ResetStateTransaction
from unilab.base.scene import (
    SceneCfg,
    resolve_scene_default_qpos,
    resolve_site_parent_body_names,
)
from unilab.base.torch_env import TorchEnv, TorchEnvState
from unilab.base.variants import (
    build_fixed_variant_plan,
    require_fixed_variant_support,
)
from unilab.compiler.config import CompileCfg
from unilab.dtype_config import get_global_dtype
from unilab.envs import mdp
from unilab.managers import (
    ActionManager,
    ActionTermCfg,
    CommandManager,
    CommandTermCfg,
    CurriculumManager,
    CurriculumTermCfg,
    EventManager,
    EventTermCfg,
    ManagerRng,
    MetricsManager,
    MetricsTermCfg,
    NullCommandManager,
    NullCurriculumManager,
    NullMetricsManager,
    NullRecorderManager,
    NullResetOwnerManager,
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
    RecorderManager,
    RecorderTermCfg,
    ResetOwnerCfg,
    ResetOwnerManager,
    RewardManager,
    RewardTermCfg,
    TerminationManager,
    TerminationTermCfg,
)
from unilab.managers.manager_base import ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg


def _finite_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _manager_terms_field() -> Any:
    return field(
        default_factory=dict,
        metadata={CONFIG_MAPPING_POLICY_KEY: MANAGER_TERM_MAPPING_POLICY},
    )


@dataclass
class ManagerBasedRlEnvCfg(EnvCfg):
    """Configuration for the Manager-Based Torch environment.

    Production task owners declare these fields in Hydra. The Registry materializes
    them into this plain typed config on the cold path; Python factories do not mirror
    task-specific manager or term declarations.
    """

    observations: dict[str, ObservationGroupCfg | None] = _manager_terms_field()
    actions: dict[str, ActionTermCfg | None] = _manager_terms_field()
    events: dict[str, EventTermCfg | None] = _manager_terms_field()
    rewards: dict[str, RewardTermCfg | None] = _manager_terms_field()
    terminations: dict[str, TerminationTermCfg | None] = _manager_terms_field()
    commands: dict[str, CommandTermCfg | None] = _manager_terms_field()
    curriculum: dict[str, CurriculumTermCfg | None] = _manager_terms_field()
    metrics: dict[str, MetricsTermCfg | None] = _manager_terms_field()
    recorders: dict[str, RecorderTermCfg | None] = _manager_terms_field()
    reset_owners: dict[str, ResetOwnerCfg | None] = _manager_terms_field()

    # HOST_BRIDGE physics crosses an explicit host-staging boundary. CPU remains
    # the default where the backend declares CPU carriers; a training process may
    # request accelerator Torch carriers shared with its learner. This selects
    # public-manager carrier placement independently of the solver device.
    collector_tensor_device: str | None = None
    seed: int | None = None
    is_finite_horizon: bool = False
    auto_reset: bool = True
    scale_rewards_by_dt: bool = True
    policy_observation_group: str = "policy"
    critic_observation_group: str | None = None
    finite_validation_interval: int = 1
    # Single public validation-strictness switch for all finite (NaN/Inf)
    # checks. "deferred" (default) latches every fail-closed verdict on the
    # device and publishes them at one host poll every
    # ``finite_validation_interval`` steps; "strict" raises at each check
    # site immediately (host-syncing). The concept derives the env's deferred
    # finite validation, the NaN guard defer mode (an attached guard follows
    # the env), and the backend options (MJWarp: strict keeps its per-call
    # operand check, deferred latches its fail-closed checks into device
    # verdicts). ``autoreset_cuda_graph`` requires the deferred mode: the
    # fixed-shape chain publishes its fail-closed checks at the poll boundary.
    finite_validation_mode: str = "deferred"
    # Single public switch for the fixed-shape, host-sync-free autoreset fast
    # path, off by default. ``true`` implies the whole chain: the
    # autoreset runs on every step as a full-width ``reset(ResetSelection)``
    # under the device done mask (no ``any()`` gate, no ``nonzero``), internal
    # working/reset carriers have fixed addresses, and fail-closed finite
    # checks are deferred to the poll boundary. On CUDA the masked autoreset
    # segment is additionally captured into one CUDA graph and replayed
    # afterwards. Public obs/reward/done outputs are freshly published outside
    # that segment and remain caller-owned across later steps. Every reset
    # participant must accept a ``ResetSelection`` (see
    # unilab.base.reset_selection); the env reports unsupported participants by
    # name at init_state. The reset lifecycle runs on every step (an all-false
    # mask is a no-op), so full-width reset samplers also draw RNG on steps
    # without a done row and same-seed trajectories differ from the
    # selected-row lifecycle; ``final_observation`` is published every step and
    # is meaningful on done rows only. The intermediate chain switches
    # (``masked_autoreset`` and ``persistent_step_buffers``) are internal,
    # derived from this one; the graph warmup is owned as a constant by
    # ``TorchEnv``; deferred finite validation comes from
    # ``finite_validation_mode='deferred'`` (required, validated below).
    #
    # Unsupported combinations fail closed at startup instead of silently
    # falling back to eager: a non-CUDA env device, or a backend without the
    # ``external_graph_capture`` capability. Set the switch explicitly to
    # ``true`` to opt in; the default ``false`` keeps the eager path.
    autoreset_cuda_graph: bool = False
    autoreset_graph_capture_mode: str = "thread_local"
    compile: CompileCfg = field(default_factory=CompileCfg)

    def validate(self) -> None:
        if not isinstance(self.compile, CompileCfg):
            raise TypeError(
                f"ManagerBasedRlEnvCfg compile must be CompileCfg, got {type(self.compile).__name__}"
            )
        self.compile.validate()
        if self.collector_tensor_device is not None:
            if (
                not isinstance(self.collector_tensor_device, str)
                or not self.collector_tensor_device.strip()
            ):
                raise TypeError(
                    "ManagerBasedRlEnvCfg collector_tensor_device must be 'cpu', "
                    f"'cuda', or 'cuda:<index>', or None; got {self.collector_tensor_device!r}"
                )
            try:
                requested_device = torch.device(self.collector_tensor_device)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ValueError(
                    "ManagerBasedRlEnvCfg collector_tensor_device is not a valid Torch "
                    f"device: {self.collector_tensor_device!r}"
                ) from exc
            if requested_device.type not in {"cpu", "cuda"}:
                raise ValueError(
                    "ManagerBasedRlEnvCfg collector_tensor_device must be cpu, cuda, or "
                    f"None; got {self.collector_tensor_device!r}"
                )
        for name, value in (("sim_dt", self.sim_dt), ("ctrl_dt", self.ctrl_dt)):
            if not _finite_real(value):
                raise TypeError(f"ManagerBasedRlEnvCfg {name} must be a real number")
            if value <= 0.0:
                raise ValueError(f"ManagerBasedRlEnvCfg {name} must be finite and positive")
        super().validate()
        ratio = self.ctrl_dt / self.sim_dt
        if not math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "ManagerBasedRlEnvCfg ctrl_dt must be an integer multiple of sim_dt; "
                f"received ctrl_dt={self.ctrl_dt}, sim_dt={self.sim_dt}"
            )
        if self.max_episode_seconds is None:
            raise ValueError("ManagerBasedRlEnvCfg max_episode_seconds must be finite and positive")
        if not _finite_real(self.max_episode_seconds):
            raise TypeError("ManagerBasedRlEnvCfg max_episode_seconds must be a real number")
        if self.max_episode_seconds <= 0.0:
            raise ValueError("ManagerBasedRlEnvCfg max_episode_seconds must be finite and positive")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValueError("ManagerBasedRlEnvCfg seed must be a non-negative integer or None")
        if self.seed is not None:
            self.seed = int(self.seed)
        for name in (
            "observations",
            "actions",
            "events",
            "rewards",
            "terminations",
            "commands",
            "curriculum",
            "metrics",
            "recorders",
            "reset_owners",
        ):
            if not isinstance(getattr(self, name), dict):
                raise TypeError(f"ManagerBasedRlEnvCfg {name} must be a dict")
        for name in (
            "is_finite_horizon",
            "auto_reset",
            "scale_rewards_by_dt",
            "autoreset_cuda_graph",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"ManagerBasedRlEnvCfg {name} must be bool")
        if self.autoreset_graph_capture_mode not in ("global", "thread_local", "relaxed"):
            raise ValueError(
                "ManagerBasedRlEnvCfg autoreset_graph_capture_mode must be 'global', "
                "'thread_local' or 'relaxed'"
            )
        if (
            isinstance(self.finite_validation_interval, bool)
            or not isinstance(self.finite_validation_interval, int)
            or self.finite_validation_interval <= 0
        ):
            raise ValueError(
                "ManagerBasedRlEnvCfg finite_validation_interval must be a positive integer"
            )
        if self.finite_validation_mode not in ("strict", "deferred"):
            raise ValueError(
                "ManagerBasedRlEnvCfg finite_validation_mode must be 'strict' or "
                f"'deferred', got {self.finite_validation_mode!r}"
            )
        if self.autoreset_cuda_graph and self.finite_validation_mode != "deferred":
            raise ValueError(
                "ManagerBasedRlEnvCfg autoreset_cuda_graph requires "
                "finite_validation_mode='deferred': its fail-closed checks are "
                "published at the deferred validation boundary"
            )
        if not isinstance(self.policy_observation_group, str) or not self.policy_observation_group:
            raise ValueError("policy_observation_group must be a non-empty string")
        if self.critic_observation_group is not None:
            if (
                not isinstance(self.critic_observation_group, str)
                or not self.critic_observation_group
            ):
                raise ValueError("critic_observation_group must be a non-empty string or None")
            if self.critic_observation_group == self.policy_observation_group:
                raise ValueError("policy and critic observation groups must be different")
        if not isinstance(self.scene, SceneCfg):
            raise TypeError(
                "ManagerBasedRlEnvCfg scene must be a SceneCfg instance, "
                f"got {type(self.scene).__name__}"
            )
        self.scene.__post_init__()


def _resolve_backend_entity_contract(
    cfg: ManagerBasedRlEnvCfg,
    *,
    backend_type: str = "mujoco",
) -> tuple[str, bool, tuple[str, ...] | None]:
    """Resolve task-independent backend inputs from declared scene entities."""
    assert cfg.scene is not None
    if cfg.scene.entity_assets:
        names = {entity.name: entity for entity in cfg.scene.entity_assets}
        primary = cfg.scene.primary_entity
        if primary is None:
            controlled = [
                name
                for name, selector in cfg.scene.entities.items()
                if isinstance(selector, EntityCfg) and selector.actuator_names
            ]
            if len(controlled) != 1:
                raise ValueError("composed manager scene requires explicit primary_entity")
            selector = cfg.scene.entities[controlled[0]]
            assert isinstance(selector, EntityCfg)
            primary = selector.physical_entity
            if primary is None and selector.root_body_name:
                primary = selector.root_body_name.split("/", 1)[0]
        if primary is None or primary not in names:
            raise ValueError("primary entity must name a physical scene entity")
        root_names = [
            selector.root_body_name
            for selector in cfg.scene.entities.values()
            if isinstance(selector, EntityCfg)
            and selector.root_body_name
            and selector.root_body_name.startswith(primary + "/")
        ]
        if not root_names:
            raise ValueError("primary_entity needs an entity-qualified logical root selector")
        selected = cfg.scene.tracked_body_names
        return root_names[0], True, None if selected is None else tuple(selected)
    root_entities: list[tuple[str, str]] = []
    body_state_requested = False
    tracked_body_names: list[str] | None = []
    for entity_name, entity_cfg in cfg.scene.entities.items():
        if not isinstance(entity_name, str) or not entity_name:
            raise TypeError(
                f"ManagerBasedRlEnv scene entity names must be non-empty strings; "
                f"got {entity_name!r}"
            )
        if not isinstance(entity_cfg, EntityCfg):
            raise TypeError(
                f"ManagerBasedRlEnv scene entity '{entity_name}' must be EntityCfg, "
                f"got {type(entity_cfg).__name__}"
            )
        root_body_name = entity_cfg.root_body_name
        if root_body_name is not None:
            if not isinstance(root_body_name, str) or not root_body_name:
                raise TypeError(
                    f"ManagerBasedRlEnv root entity '{entity_name}' root_body_name must be "
                    "a non-empty string"
                )
            root_entities.append((entity_name, root_body_name))
            body_state_requested = True
            if tracked_body_names is not None:
                tracked_body_names.append(root_body_name)
        if entity_cfg.body_names is not None:
            body_state_requested = True
            selector_names = (
                (entity_cfg.body_names,)
                if isinstance(entity_cfg.body_names, str)
                else entity_cfg.body_names
            )
            if tracked_body_names is not None and any(
                not isinstance(name, str) or not name or re.search(r"[\\^$.|?*+()\[\]{}]", name)
                for name in selector_names
            ):
                tracked_body_names = None
            elif tracked_body_names is not None:
                tracked_body_names.extend(selector_names)
        if entity_cfg.site_names:
            body_state_requested = True
            if tracked_body_names is not None and backend_type in SELECTIVE_TRACKED_BODY_BACKENDS:
                site_parents = resolve_site_parent_body_names(cfg.scene, entity_cfg.site_names)
                if site_parents is None:
                    tracked_body_names = None
                else:
                    tracked_body_names.extend(site_parents)

    if not root_entities:
        raise ValueError(
            "ManagerBasedRlEnv factory requires at least one scene entity with an explicit "
            "root_body_name"
        )
    primary_root = next((item for item in root_entities if item[0] == "robot"), None)
    if primary_root is None and len(root_entities) != 1:
        declared = [name for name, _ in root_entities]
        raise ValueError(
            "ManagerBasedRlEnv factory requires a conventional 'robot' root entity when "
            f"multiple floating entities are declared; found {declared}"
        )
    selected_names = (
        None if tracked_body_names is None else tuple(dict.fromkeys(tracked_body_names))
    )
    if cfg.scene.tracked_body_names is not None:
        # An explicit SceneCfg selection remains a capability request and fails
        # closed at the backend owner even when EntityCfg selectors are present.
        selected_names = tuple(cfg.scene.tracked_body_names)
    elif backend_type not in SELECTIVE_TRACKED_BODY_BACKENDS:
        # EntityCfg selectors describe Manager reads, not a selective-sensor
        # capability. Preserve the legacy full body-state request for backends
        # without synthetic named-body tracking.
        selected_names = None
    return (primary_root or root_entities[0])[1], body_state_requested, selected_names


_G1_TERM_MOD = "unilab.tasks.locomotion.g1.manager_terms"
_G1_FOOT_CONTACT_SENSORS: tuple[str, ...] = (
    "left_foot_contact_0",
    "left_foot_contact_1",
    "left_foot_contact_2",
    "left_foot_contact_3",
    "right_foot_contact_0",
    "right_foot_contact_1",
    "right_foot_contact_2",
    "right_foot_contact_3",
)
_STATIC_IMPLICIT_SENSORS: dict[str, tuple[str, ...]] = {
    f"{_G1_TERM_MOD}.g1_tilt_exceeded": ("torso_upvector",),
    f"{_G1_TERM_MOD}.penalty_feet_ori": ("left_foot_quat", "right_foot_quat"),
    f"{_G1_TERM_MOD}.feet_phase": ("left_foot_pos", "right_foot_pos", "pelvis_local_linvel"),
    f"{_G1_TERM_MOD}.feet_phase_contrast": (
        "left_foot_pos",
        "right_foot_pos",
        "pelvis_local_linvel",
    ),
    f"{_G1_TERM_MOD}.feet_phase_contact": (
        "left_foot_pos",
        "right_foot_pos",
        "pelvis_local_linvel",
        *_G1_FOOT_CONTACT_SENSORS,
    ),
    f"{_G1_TERM_MOD}.feet_double_stance": (
        "left_foot_pos",
        "right_foot_pos",
        "pelvis_local_linvel",
        *_G1_FOOT_CONTACT_SENSORS,
    ),
    f"{_G1_TERM_MOD}.feet_air_time": _G1_FOOT_CONTACT_SENSORS,
    f"{_G1_TERM_MOD}.penalty_close_feet_xy": ("left_foot_pos", "right_foot_pos"),
    f"{_G1_TERM_MOD}.forward_progress": ("pelvis_local_linvel",),
    f"{_G1_TERM_MOD}.under_speed": ("pelvis_local_linvel",),
    f"{_G1_TERM_MOD}.G1WalkRewardPack": (
        "pelvis_local_linvel",
        "torso_gyro",
        "torso_upvector",
        "left_foot_quat",
        "right_foot_quat",
        "left_foot_pos",
        "right_foot_pos",
    ),
    f"{_G1_TERM_MOD}.G1WalkTerminationPack": ("torso_upvector",),
}


def _resolve_active_sensor_names(cfg: ManagerBasedRlEnvCfg) -> tuple[str, ...] | None:
    """Statically collect XML sensor names consumed by ``cfg`` for cold-path pruning.

    Returns ``None`` if any unknown custom term could access undeclared sensors
    so pruning always fails safe.
    """
    sensors: list[str] = []

    def _collect_from_term(term_cfg: Any) -> bool:
        if term_cfg is None:
            return True
        explicit_declared = False
        params = getattr(term_cfg, "params", None) or {}
        if isinstance(params, Mapping):
            sname = params.get("sensor_name")
            if isinstance(sname, str) and sname:
                sensors.append(sname)
                explicit_declared = True
            snames = params.get("sensor_names")
            if isinstance(snames, (list, tuple)):
                for s in snames:
                    if isinstance(s, str) and s:
                        sensors.append(s)
                        explicit_declared = True
            sgroups = params.get("sensor_groups")
            if isinstance(sgroups, (list, tuple)):
                for grp in sgroups:
                    if isinstance(grp, (list, tuple)):
                        for s in grp:
                            if isinstance(s, str) and s:
                                sensors.append(s)
                                explicit_declared = True
        func = getattr(term_cfg, "func", None)
        if isinstance(func, str):
            mod_ok = func.startswith("unilab.")
            qual = func
        else:
            fmod = getattr(func, "__module__", "") or ""
            mod_ok = fmod.startswith("unilab.")
            qual = f"{fmod}.{getattr(func, '__qualname__', type(func).__qualname__)}"
        if not mod_ok:
            return False
        implicit = _STATIC_IMPLICIT_SENSORS.get(qual)
        if implicit is not None:
            sensors.extend(implicit)
            return True
        # Inspect class-level or instance-level tensor_sensor_names
        t_sensors = getattr(func, "tensor_sensor_names", None)
        if isinstance(t_sensors, (list, tuple)):
            sensors.extend(s for s in t_sensors if isinstance(s, str) and s)
        elif isinstance(t_sensors, property) and not explicit_declared:
            # Class declares dynamic tensor_sensor_names without static params or
            # implicit registration: fail safe and disable cold-path pruning.
            return False
        return True

    for group_cfg in (cfg.observations or {}).values():
        if group_cfg is None:
            continue
        for tcfg in (group_cfg.terms or {}).values():
            if not _collect_from_term(tcfg):
                return None
    for mapping in (cfg.rewards, cfg.terminations, cfg.events, cfg.metrics):
        for m_tcfg in (mapping or {}).values():
            if not _collect_from_term(m_tcfg):
                return None

    # Scan commands for command-owned sensor reads (e.g. UniformVelocityCommand).
    from unilab.envs.mdp.commands.velocity_command import (
        UniformVelocityCommand,
        UniformVelocityCommandCfg,
    )

    for cmd_cfg in (cfg.commands or {}).values():
        if cmd_cfg is None:
            continue
        cmd_qual = f"{type(cmd_cfg).__module__}.{type(cmd_cfg).__qualname__}"
        if cmd_qual == "unilab.tasks.motion_tracking.common.manager_terms.MotionCommandCfg":
            continue
        if cmd_qual == f"{_G1_TERM_MOD}.G1VelocityCommandCfg":
            sensors.extend(("pelvis_local_linvel", "torso_gyro"))
            continue
        if isinstance(cmd_cfg, UniformVelocityCommandCfg):
            # UniformVelocityCommand accepts robot-specific sensor aliases
            # (G1 ``pelvis_local_linvel``/``torso_gyro`` vs Go2 ``local_linvel``/``gyro``).
            # If the task's observations/rewards already declare one alias per
            # required channel, keep that exact model-native sensor; otherwise
            # fail safe so we never request a sensor missing from the XML.
            collected = set(sensors)
            for aliases in UniformVelocityCommand.packed_sensor_aliases.values():
                if not any(alias in collected for alias in aliases):
                    return None
            continue
        # Unknown command term: check explicit attributes or fail safe
        cmd_t_sensors = getattr(cmd_cfg, "tensor_sensor_names", None)
        if isinstance(cmd_t_sensors, (list, tuple)):
            sensors.extend(s for s in cmd_t_sensors if isinstance(s, str) and s)
        else:
            return None

    if not sensors:
        return None
    return tuple(dict.fromkeys(sensors))


class _TorchStreamCompletionToken(CompletionToken):
    """CUDA-event-backed completion receipt for compiled ``step()`` callers.

    Recorded on the current Torch CUDA stream immediately after the compiled
    step (or standalone CUDA graph replay) finishes enqueuing all transition
    writes, ordering legacy subprocess replay ingress consumers without
    adding allocations to ``step_in_place()``.
    """

    def __init__(self, *, sequence: int, producer_id: str, event: torch.cuda.Event) -> None:
        object.__setattr__(self, "contract_version", COMPLETION_CONTRACT_VERSION)
        object.__setattr__(self, "operation", "step")
        object.__setattr__(self, "sequence", int(sequence))
        object.__setattr__(self, "producer_id", str(producer_id))
        object.__setattr__(self, "_event", event)
        self.__post_init__()

    def wait_before_read(self, stream: Any | None = None) -> None:
        event: torch.cuda.Event = object.__getattribute__(self, "_event")
        if stream is None:
            event.synchronize()
        else:
            event.wait(stream)


class ManagerBasedRlEnv(TorchEnv):
    """Manager-Based runtime with a Torch public lifecycle.

    P1 keeps Manager terms, Entity state, reset transactions, and recorder
    scratch on an explicit NumPy host boundary. Public action/reset inputs,
    backend control, state, observations, reward, termination, truncation, and
    final observations are Torch tensors. This is a migration boundary, not a
    durable NumPy fallback: unsupported tensor capabilities fail closed.
    """

    # Protected subclass opt-in for CompiledRolloutEnv when _compiled_runtime is None:
    # subclasses setting this True must provide a CUDA-graph-capturable step_in_place()
    # (fixed addresses, no host syncs) that also advances eager counters on non-capturing
    # calls; host transitions recorded through record_host_transition() and the Python
    # step counters are handled by bind_step_capture() and on_graph_replay().
    _step_in_place_graph_capture: bool = False
    _external_rollout_capture: ExternalGraphCapture | None = None
    _external_rollout_captures: list[ExternalGraphCapture]

    is_vector_env = True
    _cfg: ManagerBasedRlEnvCfg
    event_manager: EventManager
    command_manager: CommandManager | NullCommandManager
    action_manager: ActionManager
    observation_manager: ObservationManager
    termination_manager: TerminationManager
    reward_manager: RewardManager
    curriculum_manager: CurriculumManager | NullCurriculumManager
    metrics_manager: MetricsManager | NullMetricsManager
    recorder_manager: RecorderManager | NullRecorderManager
    _last_reset_manager_timing_ms: dict[str, float]
    tensor_reset_pose_bounds: torch.Tensor | None
    tensor_reset_velocity_bounds: torch.Tensor | None
    tensor_reset_bounds_key: tuple[Any, ...] | None
    event_term_mask_buffer: ResetMaskBuffer

    def __init__(self, cfg: ManagerBasedRlEnvCfg, backend: SimBackend, num_envs: int):
        if not isinstance(cfg, ManagerBasedRlEnvCfg):
            raise TypeError(
                f"ManagerBasedRlEnv expected ManagerBasedRlEnvCfg, received {type(cfg).__name__}"
            )
        cfg.validate()
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError(
                f"ManagerBasedRlEnv num_envs must be a positive integer, got {num_envs!r}"
            )
        if backend.num_envs != num_envs:
            raise ValueError(
                f"ManagerBasedRlEnv num_envs={num_envs} does not match backend "
                f"'{backend.backend_type}' num_envs={backend.num_envs}"
            )

        self._publishes_simulation_errors = getattr(backend, "publishes_simulation_errors", False)
        if self._publishes_simulation_errors and cfg.compile.mode != "eager":
            raise NotImplementedError(
                "Recoverable simulation errors require env.compile.mode=eager. "
                "Compiled rollouts cannot consume per-row simulation diagnostics."
            )
        initial_capabilities = backend.get_tensor_capabilities()
        runtime_device = self._resolve_runtime_device(
            initial_capabilities, cfg.collector_tensor_device
        )
        super().__init__(cfg, backend, num_envs, device=runtime_device)
        actual_seed = cfg.seed if cfg.seed is not None else secrets.randbits(63)
        cfg.seed = actual_seed
        self._rng_owner = ManagerRng(device=self.device).manual_seed(actual_seed)
        self.rng = self._rng_owner
        self._reward_log_names: tuple[str, ...] = ()
        self._reward_log_means = torch.empty(0, dtype=torch.float32, device=self.device)
        self._last_reset_manager_timing_ms = {}
        self.tensor_reset_pose_bounds = None
        self.tensor_reset_velocity_bounds = None
        self.tensor_reset_bounds_key = None

        assert cfg.scene is not None
        default_qpos = resolve_scene_default_qpos(cfg.scene, backend)
        self._control = torch.zeros(
            (num_envs, backend.num_actuators), dtype=torch.float32, device=self.device
        )
        if cfg.scene.entity_assets:
            self._control.copy_(self._initial_backend_control())
        self._reset_state = ResetStateTransaction(
            backend,
            default_qpos=default_qpos,
            scene_layout=backend.get_scene_layout() if cfg.scene.entity_assets else None,
        )
        # Deferred finite validation carries reset-payload verdicts on the
        # env's device-resident carrier; eager mode keeps the immediate raise.
        self._reset_state.set_finite_verdict_sink(
            self._finite_verdict if self.defer_finite_validation else None
        )
        if self.masked_autoreset:
            self._reset_state.set_deferred_mask_checks(self.require)
        self.scene = EntityScene.from_scene_cfg(
            cfg.scene,
            backend,
            self._control,
            reset_state=self._reset_state,
            default_qpos=default_qpos,
            device=self.device,
        )
        for entity in self.scene.entities.values():
            entity.data.set_defer_finite_validation(self.defer_finite_validation)
            entity.set_finite_validation_recorder(
                self.record_finite_validation if self.defer_finite_validation else None
            )

        self.common_step_counter = 0
        self._sim_step_counter = 0
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self.reset_buf = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.reset_terminated = torch.zeros_like(self.reset_buf)
        self.reset_time_outs = torch.zeros_like(self.reset_buf)
        self.reward_buf = torch.zeros(num_envs, dtype=self._dtype, device=self.device)
        self.obs_buf: dict[str, torch.Tensor] = {}
        self.extras: dict[str, Any] = {"log": {}}
        self._command_dt = torch.full(
            (num_envs,), self.step_dt, dtype=self._dtype, device=self.device
        )
        self.time_out_scratch = torch.empty_like(self.reset_buf)
        self._manual_reset_pending = torch.zeros_like(self.reset_buf)
        self._all_env_rows = torch.arange(num_envs, dtype=torch.int64, device=self.device)
        self._all_env_reset_mask = torch.ones_like(self.reset_buf)
        # Reusable ids→mask adapters (roadmap #2461): ``_reset_mask_buffer``
        # backs the reset-transaction entry mask, which stays live across the
        # whole reset; ``event_term_mask_buffer`` is the short-lived scratch
        # for tensor-mask event terms dispatched inside the transaction. The
        # two never alias each other, so term masks cannot clobber the live
        # transaction mask.
        self._reset_mask_buffer = ResetMaskBuffer(num_envs, self.device)
        self.event_term_mask_buffer = ResetMaskBuffer(num_envs, self.device)
        self._has_transition = False
        # Cold-path binds happen while managers construct. Declare the Manager
        # carrier's device now so the packed reset transaction uses that same
        # device after materialize.
        self._reset_state.declare_packed_reset_device(self.device)
        try:
            self._load_managers()
            self._mapped_obs_dims = self._validate_observation_mapping()
            self._validate_substep_capabilities()
            self._configure_action_control()
            self.set_autoreset(cfg.auto_reset)

            self._materialize_backend()
            materialized_capabilities = self._backend.get_tensor_capabilities()
            if not (
                materialized_capabilities.packed_reset
                and materialized_capabilities.device_reset_randomization
            ):
                raise NotImplementedError(
                    "backend does not declare the packed_reset capability required "
                    "by the packed reset contract: SimBackend.bind_packed_reset"
                )
            self._reset_state.declare_packed_reset_device(self.device)
            if "startup" in self.event_manager.available_modes:
                # Startup model-field DR uses the same public set_state transaction
                # as reset DR. Materialize the backend first: adapters may make the
                # packed reset boundary and model pools available only there.
                # This remains a cold-path commit before read-plan binding/reset.
                with self._reset_state.scoped_startup(self._all_env_rows):
                    self.event_manager.apply(
                        mode="startup",
                        env_ids=(
                            self._all_env_rows if self.event_manager.uses_startup_rows else None
                        ),
                    )
            self._compile_tensor_read_plan()
            self.observation_manager.bind_read_phase()
            self.command_manager.bind_read_phase()
            self._validate_manager_tensor_runtime()
            self._rollout_buffers: RolloutTensorBuffers = self._allocate_rollout_buffers()
            self._external_rollout_capture = None
            self._external_rollout_captures = []
            self._compiled_runtime: CompiledStepRuntime | None = None
            if cfg.compile.mode != "eager":
                runtime = self._build_compiled_runtime(cfg.compile, self._rollout_buffers)
                if runtime is not None:
                    if not isinstance(runtime, CompiledStepRuntime):
                        raise TypeError(
                            f"{type(self).__name__}._build_compiled_runtime() must return a "
                            f"CompiledStepRuntime or None; got {type(runtime).__name__}"
                        )
                    if runtime.rollout_buffers is not self._rollout_buffers:
                        raise ValueError(
                            f"{type(self).__name__}._build_compiled_runtime() must bind the "
                            "RolloutTensorBuffers allocated by ManagerBasedRlEnv"
                        )
                self._compiled_runtime = runtime
            self._compiled_step_state: TorchEnvState | None = None
            self._compiled_completion_seq: int = 0
            self._compiled_completion_producer_id: str = (
                f"compiled-{self._backend.backend_type}-{id(self)}"
            )
        except BaseException as exc:
            self._cleanup_failed_initialization(exc)
            raise

    def _allocate_rollout_buffers(self) -> RolloutTensorBuffers:
        """Allocate persistent fixed-address ``RolloutTensorBuffers`` without importing compiler backends."""
        device = self.device
        num_envs = self.num_envs
        act_dim = int(self.action_manager.total_action_dim)
        obs_spec = self.obs_groups_spec
        actor_dim = int(obs_spec["obs"])
        has_critic = "critic" in obs_spec
        critic_dim = int(obs_spec["critic"]) if has_critic else actor_dim

        action = torch.zeros((num_envs, act_dim), dtype=torch.float32, device=device)
        obs_actor = torch.zeros((num_envs, actor_dim), dtype=torch.float32, device=device)
        next_obs_actor = torch.zeros((num_envs, actor_dim), dtype=torch.float32, device=device)
        if has_critic:
            obs_critic = torch.zeros((num_envs, critic_dim), dtype=torch.float32, device=device)
            next_obs_critic = torch.zeros(
                (num_envs, critic_dim), dtype=torch.float32, device=device
            )
        else:
            obs_critic = obs_actor
            next_obs_critic = next_obs_actor

        obs_groups: dict[str, torch.Tensor] = {"obs": obs_actor}
        next_obs_groups: dict[str, torch.Tensor] = {"obs": next_obs_actor}
        if has_critic:
            obs_groups["critic"] = obs_critic
            next_obs_groups["critic"] = next_obs_critic

        reward = self.reward_buf
        # Keep rollout_buffers.{terminated, truncated, done} distinct from
        # env.{reset_terminated, reset_time_outs, reset_buf}: the latter are
        # pending-reset flags cleared in place by _reset() (including during
        # autoreset so subsequent explicit resets do not re-count episodes in
        # curriculum terms), whereas rollout_buffers must preserve the completed
        # transition's done flags across autoreset for ColocatedOffPolicyRunner.
        terminated = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        truncated = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        done = torch.zeros((num_envs,), dtype=torch.bool, device=device)

        finite_ok = torch.ones((1,), dtype=torch.bool, device=device)
        return RolloutTensorBuffers(
            action=action,
            obs_actor=obs_actor,
            obs_critic=obs_critic,
            next_obs_actor=next_obs_actor,
            next_obs_critic=next_obs_critic,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            done=done,
            finite_ok=finite_ok,
            obs_groups=obs_groups,
            next_obs_groups=next_obs_groups,
        )

    def _cleanup_failed_initialization(self, error: BaseException) -> None:
        """Release observation-owned tactile resources after constructor failure."""
        cleanup_errors: list[Exception] = []
        observation_manager = getattr(self, "observation_manager", None)
        close_manager = getattr(observation_manager, "close", None)
        if callable(close_manager):
            try:
                close_manager()
            except Exception as exc:
                cleanup_errors.append(exc)

        for runtime in getattr(self, "_tactile_scan_runtimes", {}).values():
            try:
                runtime.close()
            except Exception as exc:
                cleanup_errors.append(exc)

        scene = getattr(self, "scene", None)
        if scene is not None:
            read_plan = getattr(scene, "read_plan", None)
            if read_plan is not None:
                try:
                    read_plan.close()
                except Exception as exc:
                    cleanup_errors.append(exc)
                scene.read_plan = None
        add_note = getattr(error, "add_note", None)
        if cleanup_errors and callable(add_note):
            add_note(
                "Constructor cleanup errors: "
                + "; ".join(f"{type(exc).__name__}: {exc}" for exc in cleanup_errors)
            )

    def _compile_tensor_read_plan(self) -> None:
        """Compile the scene's only packed tensor read phase."""
        specs: list[SceneTensorReadSpec] = []
        body_pair_specs: list[SceneBodyPairContactReadSpec] = []
        specs.extend(self._observation_pose_read_specs())
        specs.extend(self._action_tensor_read_specs())
        narrow = (
            self._backend.get_tensor_capabilities().execution is TensorExecution.DEVICE_RESIDENT
        )
        specs.extend(self._observation_tensor_read_specs(narrow=narrow))
        specs.extend(self._task_tensor_state_read_specs())
        self._reset_events_read_state = False
        for name, term_cfg in self.event_manager.term_cfgs.items():
            reads = self._term_tensor_read_specs("event", name, term_cfg, narrow=narrow)
            reads.extend(self._manager_term_body_read_specs("event", name, term_cfg.func))
            contacts = self._body_pair_contact_read_specs(
                "event", name, term_cfg.func, term_cfg.params
            )
            if term_cfg.mode == "reset" and (reads or contacts):
                self._reset_events_read_state = True
            specs.extend(reads)
            body_pair_specs.extend(contacts)
        specs.extend(self._manager_term_tensor_read_specs(narrow=narrow))
        specs.extend(self._command_tensor_read_specs())
        specs.extend(self._site_tensor_read_specs())
        body_pair_specs.extend(self._manager_term_body_pair_contact_read_specs())
        body_pair_specs.extend(self._observation_body_pair_contact_read_specs())
        self.scene.read_plan = (
            self.scene.compile_tensor_reads(self.device, specs, body_pair_specs)
            if specs or body_pair_specs
            else None
        )
        if self._autoreset_cuda_graph and self.scene.read_plan is not None:
            self.scene.read_plan.validate_capture_read_addresses()

    def _prepare_autoreset_capture(self) -> None:
        # The owner may have replaced ``scene.read_plan`` after construction,
        # so the construction-time probe is repeated here for whichever plan the
        # capture will read. An already validated plan returns immediately.
        if self.scene.read_plan is not None:
            self.scene.read_plan.validate_capture_read_addresses()

    def _bind_graph_capture(self, capture: ExternalGraphCapture | None) -> None:
        super()._bind_graph_capture(capture)
        if self.scene.read_plan is not None:
            self.scene.read_plan.bind_graph_capture(capture)

    def _site_tensor_read_specs(self) -> list[SceneTensorReadSpec]:
        """Publish every declared entity site in the packed phase.

        A backend without public site frames keeps the entity usable for name
        resolution; reading ``EntityData.site_*_w`` then fails closed with the
        recorded capability error instead of breaking scene construction.
        """
        specs: list[SceneTensorReadSpec] = []
        for name, entity in self.scene.entities.items():
            try:
                frames = entity.data.site_frames(self.device)
            except NotImplementedError:
                continue
            if frames.site_names:
                specs.append(SceneTensorReadSpec(entity=name, site_names=frames.site_names))
        return specs

    def _action_tensor_read_specs(self) -> list[SceneTensorReadSpec]:
        specs: list[SceneTensorReadSpec] = []
        for name in self.action_manager.active_terms:
            term = self.action_manager.get_term(name)
            body_names = getattr(term, "tensor_body_names", None)
            if body_names is None:
                continue
            if (
                not isinstance(body_names, (tuple, list))
                or any(not isinstance(value, str) or not value for value in body_names)
                or len(set(body_names)) != len(body_names)
            ):
                raise TypeError(
                    "ManagerBasedRlEnv tensor read declaration for action term "
                    f"'{name}' must be a unique sequence of body names; got {body_names!r}"
                )
            specs.append(
                SceneTensorReadSpec(entity=term.cfg.entity_name, body_names=tuple(body_names))
            )
        return specs

    def _observation_tensor_read_specs(self, *, narrow: bool) -> list[SceneTensorReadSpec]:
        specs: list[SceneTensorReadSpec] = []
        for group_name, terms in self.observation_manager.active_terms.items():
            for name in terms:
                term_cfg = self.observation_manager.get_term_cfg(group_name, name)
                specs.extend(
                    self._term_tensor_read_specs(
                        "observation",
                        f"{group_name}/{name}",
                        term_cfg,
                        narrow=narrow,
                    )
                )
                if term_cfg.func in (
                    mdp.joint_pos_rel,
                    mdp.joint_vel_rel,
                ):
                    specs.append(
                        SceneTensorReadSpec(
                            entity=self._tensor_term_entity(term_cfg), body_names=()
                        )
                    )
                term = term_cfg.func
                if (
                    getattr(term, "reads_full_scene_pose", False)
                    or getattr(term, "requires_full_scene_pose", False)
                    or getattr(term, "ray_pattern", None) is not None
                ):
                    # Perception and tactile terms declare their pose-only reads
                    # above; they must not add the legacy four-field body-state set.
                    continue
                body_names = term_cfg.params.get("tensor_body_names")
                if body_names is None:
                    body_names = getattr(term, "tensor_body_names", None)
                if body_names is None:
                    continue
                if (
                    not isinstance(body_names, (tuple, list))
                    or any(not isinstance(value, str) or not value for value in body_names)
                    or len(set(body_names)) != len(body_names)
                ):
                    raise TypeError(
                        "ManagerBasedRlEnv tensor read declaration for observation term "
                        f"'{name}' must be a unique sequence of body names; got {body_names!r}"
                    )
                entity_name = term_cfg.params.get("entity_name")
                if not isinstance(entity_name, str) or not entity_name:
                    entity_name = getattr(term, "entity_name", None)
                if not isinstance(entity_name, str) or not entity_name:
                    raise TypeError(
                        "ManagerBasedRlEnv observation tensor read declaration "
                        f"'{name}' requires an entity_name parameter"
                    )
                body_fields = getattr(term, "tensor_body_fields", None)
                specs.append(
                    SceneTensorReadSpec(
                        entity=entity_name,
                        body_names=tuple(body_names),
                        body_fields=(
                            ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w")
                            if body_fields is None
                            else tuple(body_fields)
                        ),
                    )
                )
        return specs

    def _observation_pose_read_specs(self) -> list[SceneTensorReadSpec]:
        """Collect pose-only blocks needed by perception and tactile observations."""
        specs: list[SceneTensorReadSpec] = []
        requested_entities: set[str] = set()
        for group_name, terms in self.observation_manager.active_terms.items():
            for name in terms:
                term_cfg = self.observation_manager.get_term_cfg(group_name, name)
                ray_pattern = getattr(term_cfg.func, "ray_pattern", None)
                requires_scene_pose = getattr(term_cfg.func, "requires_full_scene_pose", False)
                reads_scene_pose = getattr(term_cfg.func, "reads_full_scene_pose", False)
                if ray_pattern is None and not requires_scene_pose and not reads_scene_pose:
                    continue
                if ray_pattern is not None and not isinstance(ray_pattern, mdp.RayPatternCfg):
                    raise TypeError(
                        "ManagerBasedRlEnv ray declaration for observation term "
                        f"'{group_name}/{name}' must be RayPatternCfg; got "
                        f"{type(ray_pattern).__name__}"
                    )
                for entity_name, entity in self.scene.entities.items():
                    if entity_name in requested_entities:
                        continue
                    try:
                        body_names = tuple(entity.body_names)
                    except NotImplementedError:
                        continue
                    if not body_names:
                        continue
                    requested_entities.add(entity_name)
                    specs.append(
                        SceneTensorReadSpec(
                            entity=entity_name,
                            body_names=body_names,
                            body_fields=("pos_w", "quat_w"),
                        )
                    )
        return specs

    def _manager_term_tensor_read_specs(self, *, narrow: bool) -> list[SceneTensorReadSpec]:
        specs: list[SceneTensorReadSpec] = []
        for name, metric_cfg in (self.metrics_manager.cfg or {}).items():
            if metric_cfg is not None:
                specs.extend(
                    self._term_tensor_read_specs("metric", name, metric_cfg, narrow=narrow)
                )
        for manager_name, manager in (
            ("reward", self.reward_manager),
            ("termination", self.termination_manager),
        ):
            for name in manager.active_terms:
                specs.extend(
                    self._term_tensor_read_specs(
                        manager_name,
                        name,
                        manager.get_term_cfg(name),
                        narrow=narrow,
                    )
                )
                term = manager.get_term_cfg(name).func
                specs.extend(self._manager_term_body_read_specs(manager_name, name, term))
                if term in (
                    mdp.bad_orientation,
                    mdp.flat_orientation_l2,
                    mdp.root_height,
                    mdp.track_linear_velocity,
                    mdp.track_angular_velocity,
                    mdp.root_height_below_minimum,
                    mdp.nan_detection,
                ):
                    entity_name = self._tensor_term_entity(manager.get_term_cfg(name))
                    specs.append(
                        SceneTensorReadSpec(
                            entity=entity_name,
                            body_names=(self._term_root_body_name(entity_name),),
                        )
                    )
        return specs

    def _manager_term_body_pair_contact_read_specs(
        self,
    ) -> list[SceneBodyPairContactReadSpec]:
        specs: list[SceneBodyPairContactReadSpec] = []
        for manager_name, manager in (
            ("reward", self.reward_manager),
            ("termination", self.termination_manager),
        ):
            for name in manager.active_terms:
                specs.extend(
                    self._body_pair_contact_read_specs(
                        manager_name,
                        name,
                        manager.get_term_cfg(name).func,
                        manager.get_term_cfg(name).params,
                    )
                )
        return specs

    def _observation_body_pair_contact_read_specs(
        self,
    ) -> list[SceneBodyPairContactReadSpec]:
        specs: list[SceneBodyPairContactReadSpec] = []
        for name, terms in self.observation_manager.active_terms.items():
            for term_name in terms:
                term_cfg = self.observation_manager.get_term_cfg(name, term_name)
                specs.extend(
                    self._body_pair_contact_read_specs(
                        f"observation/{name}", term_name, term_cfg.func, term_cfg.params
                    )
                )
        return specs

    @staticmethod
    def _body_pair_contact_read_specs(
        manager_name: str,
        term_name: str,
        term: Any,
        params: Mapping[str, Any] | None = None,
    ) -> list[SceneBodyPairContactReadSpec]:
        sensor_names = getattr(term, "tensor_body_pair_contact_names", None)
        if sensor_names is None:
            return []
        if (
            not isinstance(sensor_names, (tuple, list))
            or any(not isinstance(name, str) or not name for name in sensor_names)
            or len(set(sensor_names)) != len(sensor_names)
        ):
            raise TypeError(
                f"ManagerBasedRlEnv body-pair contact declaration for {manager_name} term "
                f"'{term_name}' must be a unique sequence of sensor names; got {sensor_names!r}"
            )
        params = getattr(getattr(term, "cfg", None), "params", {})
        entity_name = params.get("entity_name") if isinstance(params, dict) else None
        if not isinstance(entity_name, str) or not entity_name:
            asset_cfg = params.get("asset_cfg") if isinstance(params, dict) else None
            entity_name = getattr(asset_cfg, "name", None)
        if not isinstance(entity_name, str) or not entity_name:
            entity_name = getattr(term, "entity_name", None)
        if not isinstance(entity_name, str) or not entity_name:
            entity_name = "robot"
        return [SceneBodyPairContactReadSpec(entity=entity_name, sensor_names=tuple(sensor_names))]

    def _term_root_body_name(self, entity_name: str) -> str:
        entity = self.scene[entity_name]
        root_body_name = getattr(entity, "root_body_name", None)
        if not isinstance(root_body_name, str) or not root_body_name:
            raise TypeError(
                "ManagerBasedRlEnv tensor root-state term for entity "
                f"'{entity_name}' requires a declared root_body_name"
            )
        return root_body_name

    def _task_tensor_state_read_specs(self) -> list[SceneTensorReadSpec]:
        """Collect explicit task-owned state-only packed reads."""
        specs: list[SceneTensorReadSpec] = []
        seen: set[str] = set()
        for group_name, terms in self.observation_manager.active_terms.items():
            for name in terms:
                term_cfg = self.observation_manager.get_term_cfg(group_name, name)
                entity_name = self._declared_tensor_state_entity(
                    term_cfg.func, f"observation/{group_name}/{name}"
                )
                if entity_name is None:
                    continue
                self._append_tensor_state_spec(specs, seen, entity_name)
        for manager_name, manager in (
            ("reward", self.reward_manager),
            ("termination", self.termination_manager),
        ):
            for name in manager.active_terms:
                term = manager.get_term_cfg(name).func
                entity_name = self._declared_tensor_state_entity(term, f"{manager_name}/{name}")
                if entity_name is None:
                    continue
                self._append_tensor_state_spec(specs, seen, entity_name)
        return specs

    @staticmethod
    def _declared_tensor_state_entity(term: Any, label: str) -> str | None:
        entity_name = getattr(term, "tensor_state_entity", None)
        if entity_name is None:
            return None
        if not isinstance(entity_name, str) or not entity_name:
            raise TypeError(
                f"Manager tensor state declaration for term '{label}' requires a "
                "non-empty entity_name"
            )
        return entity_name

    @staticmethod
    def _append_tensor_state_spec(
        specs: list[SceneTensorReadSpec], seen: set[str], entity_name: str
    ) -> None:
        if entity_name in seen:
            return
        seen.add(entity_name)
        specs.append(SceneTensorReadSpec(entity=entity_name))

    @staticmethod
    def _manager_term_body_read_specs(
        manager_name: str, term_name: str, term: Any
    ) -> list[SceneTensorReadSpec]:
        body_names = getattr(term, "tensor_body_names", None)
        if body_names is None:
            return []
        if (
            not isinstance(body_names, (tuple, list))
            or any(not isinstance(body_name, str) or not body_name for body_name in body_names)
            or len(set(body_names)) != len(body_names)
        ):
            raise TypeError(
                f"ManagerBasedRlEnv tensor body declaration for {manager_name} term "
                f"'{term_name}' must be a unique sequence of body names; got {body_names!r}"
            )
        params = getattr(getattr(term, "cfg", None), "params", {})
        entity_name = params.get("entity_name") if isinstance(params, dict) else None
        if not isinstance(entity_name, str) or not entity_name:
            asset_cfg = params.get("asset_cfg") if isinstance(params, dict) else None
            entity_name = getattr(asset_cfg, "name", None)
        if not isinstance(entity_name, str) or not entity_name:
            entity_name = getattr(term, "entity_name", None)
        if not isinstance(entity_name, str) or not entity_name:
            entity_name = "robot"
        return [SceneTensorReadSpec(entity=entity_name, body_names=tuple(body_names))]

    def _command_tensor_read_specs(self) -> list[SceneTensorReadSpec]:
        """Collect optional command-term reads for the packed phase."""
        specs: list[SceneTensorReadSpec] = []
        capabilities = self._backend.get_tensor_capabilities()
        narrow = capabilities.execution is TensorExecution.DEVICE_RESIDENT
        command_cfgs = self._cfg.commands or {}
        for name in self.command_manager.active_terms:
            command_cfg = command_cfgs.get(name)
            if command_cfg is None:
                raise KeyError(
                    f"Manager command term '{name}' has no ManagerBasedRlEnvCfg declaration"
                )
            command_term = self.command_manager.get_term(name)
            entity_name = getattr(command_cfg, "entity_name", "robot") if command_cfg else "robot"
            entity_name = entity_name if isinstance(entity_name, str) and entity_name else "robot"
            body_names = getattr(command_term, "tensor_body_names", None)
            if body_names is not None:
                if (
                    not isinstance(body_names, (tuple, list))
                    or any(
                        not isinstance(body_name, str) or not body_name for body_name in body_names
                    )
                    or len(set(body_names)) != len(body_names)
                ):
                    raise TypeError(
                        "ManagerBasedRlEnv tensor body declaration for command term "
                        f"'{name}' must be a unique sequence of body names; got {body_names!r}"
                    )
                specs.append(
                    SceneTensorReadSpec(
                        entity=entity_name,
                        body_names=tuple(body_names),
                    )
                )
                continue
            sensor_names = getattr(command_term, "tensor_sensor_names", None)
            if sensor_names is None:
                continue
            if not isinstance(sensor_names, (tuple, list)) or any(
                not isinstance(sensor_name, str) or not sensor_name for sensor_name in sensor_names
            ):
                raise TypeError(
                    "ManagerBasedRlEnv tensor read declaration for command term "
                    f"'{name}' must be a sequence of sensor names; got {sensor_names!r}"
                )
            names = tuple(sensor_names)
            if narrow:
                names = self._resolve_packed_sensor_names(
                    command_term, names, "command", name, require_all=True
                )
                self._require_device_resident_sensors(names, f"command term '{name}'")
            elif capabilities.packed_host_bridge:
                names = self._resolve_packed_sensor_names(
                    command_term,
                    names,
                    "command",
                    name,
                )
            if not names:
                continue
            specs.append(
                SceneTensorReadSpec(
                    entity=entity_name,
                    sensor_names=names,
                )
            )
        return specs

    def _published_device_resident_sensors(self) -> frozenset[str] | None:
        """Return the backend-declared named sensor namespace when it exists."""
        try:
            return frozenset(self._backend.get_sensor_names())
        except (AttributeError, NotImplementedError, KeyError, ValueError, RuntimeError):
            return None

    def _require_device_resident_sensors(
        self, sensor_names: tuple[str, ...], term_label: str
    ) -> None:
        """Fail closed on tensor sensors a DEVICE_RESIDENT backend does not publish.

        Validation consumes the backend-declared named sensor namespace. A
        backend that cannot declare one is probed through the public cold-path
        sensor binding instead, so unsupported declared names never silently
        select a host reader.
        """
        backend = self._backend
        declared = self._published_device_resident_sensors()
        if declared is not None:
            missing = tuple(name for name in sensor_names if name not in declared)
        else:
            unpublished: list[str] = []
            for name in sensor_names:
                try:
                    backend.bind_sensor_data((name,))
                except (KeyError, ValueError):
                    unpublished.append(name)
                except (TypeError, NotImplementedError, AttributeError) as exc:
                    raise type(exc)(
                        "Manager DEVICE_RESIDENT sensor negotiation on backend "
                        f"'{backend.backend_type}': {exc}"
                    ) from exc
            missing = tuple(unpublished)
        if missing:
            raise NotImplementedError(
                "DEVICE_RESIDENT backend "
                f"'{backend.backend_type}' does not publish tensor "
                f"sensors {missing} required by {term_label}"
            )

    def _resolve_packed_sensor_names(
        self,
        term: Any,
        requested: tuple[str, ...],
        manager_name: str,
        term_name: str,
        *,
        require_all: bool = False,
    ) -> tuple[str, ...]:
        """Negotiate packed reads against the scene's named sensor inventory.

        A Go2 scene exposes ``local_linvel`` where a G1 scene exposes
        ``pelvis_local_linvel``. Unresolved DEVICE_RESIDENT names are kept
        for validation. HOST_BRIDGE can omit unavailable optional reads.
        """
        aliases = getattr(term, "packed_sensor_aliases", None)
        if aliases is None:
            return requested
        if not isinstance(aliases, Mapping) or any(
            not isinstance(canonical, str)
            or not canonical
            or not isinstance(local_names, (tuple, list))
            or any(not isinstance(local_name, str) or not local_name for local_name in local_names)
            for canonical, local_names in aliases.items()
        ):
            raise TypeError(
                f"ManagerBasedRlEnv packed sensor declaration for {manager_name} term "
                f"'{term_name}' must map canonical names to sequences of names; "
                f"got {aliases!r}"
            )
        candidates = tuple(
            dict.fromkeys(local for name in requested for local in aliases.get(name, (name,)))
        )
        inventory = self._published_device_resident_sensors() if require_all else None
        available = (
            inventory if inventory is not None else self._available_entity_sensors(candidates)
        )
        resolved: list[str] = []
        for name in requested:
            if name in resolved:
                continue
            local = next(
                (
                    alias
                    for alias in aliases.get(name, (name,))
                    if alias in available and alias not in resolved
                ),
                None,
            )
            if local is None and require_all:
                local = name
            if local is not None and local not in resolved:
                resolved.append(local)
        return tuple(resolved)

    def _available_entity_sensors(self, names: tuple[str, ...]) -> set[str]:
        """Resolve requested names through the public cold-path sensor binding."""
        available: set[str] = set()
        for name in names:
            try:
                self._backend.bind_sensor_data((name,))
            except (KeyError, RuntimeError) as exc:
                missing_sensor = isinstance(exc, RuntimeError) and str(exc) == (
                    f"sensor '{name}' not found"
                )
                if not isinstance(exc, KeyError) and not missing_sensor:
                    raise type(exc)(
                        "Manager packed sensor negotiation on backend "
                        f"'{self._backend.backend_type}': {exc}"
                    ) from exc
                continue
            except (TypeError, ValueError, NotImplementedError, AttributeError) as exc:
                raise type(exc)(
                    "Manager packed sensor negotiation on backend "
                    f"'{self._backend.backend_type}': {exc}"
                ) from exc
            available.add(name)
        return available

    def _term_tensor_read_specs(
        self,
        manager_name: str,
        term_name: str,
        term_cfg: ManagerTermBaseCfg,
        *,
        narrow: bool = False,
    ) -> list[SceneTensorReadSpec]:
        sensor_names = getattr(term_cfg.func, "tensor_sensor_names", None)
        if sensor_names is None and not term_cfg.tensor_deformable_names:
            return []
        if sensor_names is None:
            sensor_names = ()
        if (
            not isinstance(sensor_names, (tuple, list))
            or any(not isinstance(name, str) or not name for name in sensor_names)
            or len(set(sensor_names)) != len(sensor_names)
        ):
            raise TypeError(
                f"ManagerBasedRlEnv tensor read declaration for {manager_name} term "
                f"'{term_name}' must be a unique sequence of sensor names; got "
                f"{sensor_names!r}"
            )
        if narrow and sensor_names:
            self._require_device_resident_sensors(
                tuple(sensor_names), f"{manager_name} term '{term_name}'"
            )
        return [
            SceneTensorReadSpec(
                entity=self._tensor_term_entity(term_cfg),
                sensor_names=tuple(sensor_names),
                deformable_names=term_cfg.tensor_deformable_names,
            )
        ]

    def _initial_backend_control(self) -> torch.Tensor:
        """Return mapped-scene initial control without assuming a ctrl state view."""

        try:
            return self._backend.get_state_views(("ctrl",))["ctrl"].to(device=self.device)
        except KeyError:
            # Backends whose state views omit ctrl start from zero control on
            # the cold bootstrap path.
            return torch.zeros_like(self._control)

    @staticmethod
    def _tensor_term_entity(term_cfg: ManagerTermBaseCfg) -> str:
        asset_cfg = term_cfg.params.get("asset_cfg")
        if isinstance(asset_cfg, SceneEntityCfg):
            return asset_cfg.name
        entity_name = term_cfg.params.get("entity_name")
        if entity_name is None:
            return "robot"
        if not isinstance(entity_name, str) or not entity_name:
            raise TypeError(
                f"Manager tensor term entity_name must be a non-empty string; got {entity_name!r}"
            )
        return entity_name

    def _validate_manager_tensor_runtime(self) -> None:
        """Bind the tensor lifecycle after backend materialization."""
        self._bind_tensor_runtime()

    @staticmethod
    def _resolve_runtime_device(
        capabilities: TensorLifecycleCapabilities, requested_device: str | None
    ) -> torch.device:
        """Resolve authoritative Manager carrier placement.

        ``DEVICE_RESIDENT`` owns accelerator storage and has no CPU public
        carrier. For ``HOST_BRIDGE``, capability inventory says which device
        families are possible, while the caller's request chooses whether this
        process pays the packed H2D/D2H boundary. CPU is the default; explicit
        ``cuda`` resolves to the current Torch ordinal (including ROCm/HIP's
        CUDA namespace). Final capability validation remains fail-closed in
        ``TorchEnv._bind_tensor_runtime``.
        """

        if capabilities.execution is TensorExecution.DEVICE_RESIDENT:
            cuda_devices = [name for name in capabilities.torch_devices if name.startswith("cuda")]
            requested_name = (
                cuda_devices[0] if cuda_devices else next(iter(capabilities.torch_devices), "cpu")
            )
            requested_device = torch.device(str(requested_name))
            if requested_device == torch.device("cuda"):
                return torch.device("cuda", index=torch.cuda.current_device())
            return requested_device
        if capabilities.execution is not TensorExecution.HOST_BRIDGE:
            raise ValueError(
                "TorchEnv got a non-tensor backend capability "
                f"{capabilities.execution!r}; expected HOST_BRIDGE or DEVICE_RESIDENT"
            )
        if requested_device is None:
            if "cpu" not in capabilities.torch_devices:
                raise ValueError(
                    "Manager HOST_BRIDGE runtime requires an explicit collector_tensor_device; "
                    f"accepted devices: {capabilities.torch_devices}"
                )
            return torch.device("cpu")
        try:
            device = torch.device(requested_device)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Manager HOST_BRIDGE runtime device is not a valid Torch device: "
                f"{requested_device!r}"
            ) from exc
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", index=torch.cuda.current_device())
        return device

    def _materialize_backend(self) -> None:
        """Finalize backend runtime resources before the first reset or step."""
        try:
            self._backend.materialize()
        except NotImplementedError as exc:
            raise NotImplementedError(
                "ManagerBasedRlEnv lifecycle capability 'SimBackend.materialize' is "
                f"unavailable on backend '{self._backend.backend_type}': {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "ManagerBasedRlEnv failed to materialize backend "
                f"'{self._backend.backend_type}' after startup events: {exc}"
            ) from exc

    @property
    def physics_dt(self) -> float:
        return self._cfg.sim_dt

    @property
    def step_dt(self) -> float:
        return self._cfg.ctrl_dt

    @property
    def max_episode_length_s(self) -> float:
        assert self._cfg.max_episode_seconds is not None
        return self._cfg.max_episode_seconds

    @property
    def max_episode_length(self) -> int:
        return math.ceil(self.max_episode_length_s / self.step_dt)

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return dict(self._mapped_obs_dims)

    @property
    def obs_image_spec(self) -> dict[str, tuple[ImageTermLayout, ...]]:
        """Image term layouts of each published observation group, in term order."""
        return {
            output_name: self.observation_manager.group_image_layouts[group_name]
            for output_name, group_name in self._published_observation_groups().items()
        }

    @property
    def action_space(self) -> gym.Space:
        return gym.spaces.Box(
            low=-float("inf"),
            high=float("inf"),
            shape=(self.action_manager.total_action_dim,),
            dtype="float32",
        )

    @property
    def unwrapped(self) -> ManagerBasedRlEnv:
        return self

    def get_playback_debug_overlays(self) -> DebugOverlayGetter | None:
        """Aggregate playback overlays from command terms that provide one.

        Terms opt in by implementing ``playback_debug_overlay_getter()``,
        which returns a per-frame getter following the
        :data:`unisim.backend.base.DebugOverlayGetter` contract. The returned
        getter merges primitives per env across all providing terms. Returns
        ``None`` when no term provides an overlay.
        """
        getters: list[DebugOverlayGetter] = []
        for name in self.command_manager.active_terms:
            term = self.command_manager.get_term(name)
            provider = getattr(term, "playback_debug_overlay_getter", None)
            if provider is None:
                continue
            getter = provider()
            if getter is not None:
                getters.append(getter)
        if not getters:
            return None
        num_envs = self.num_envs

        def _get_overlay() -> list[list[DebugPrimitive]] | None:
            per_term = [getter() for getter in getters]
            if all(overlays is None for overlays in per_term):
                return None
            merged: list[list[DebugPrimitive]] = []
            for env_idx in range(num_envs):
                env_primitives: list[DebugPrimitive] = []
                for overlays in per_term:
                    if overlays is None:
                        continue
                    entry = overlays[env_idx]
                    if entry:
                        env_primitives.extend(entry)
                merged.append(env_primitives)
            return merged

        return _get_overlay

    def _load_managers(self) -> None:
        """Construct managers in the pinned community dependency order."""
        self.event_manager = EventManager(self._cfg.events, self)
        self.command_manager = (
            CommandManager(self._cfg.commands, self) if self._cfg.commands else NullCommandManager()
        )
        self.action_manager = ActionManager(self._cfg.actions, self)
        self.observation_manager = ObservationManager(self._cfg.observations, self)
        self.termination_manager = TerminationManager(
            self._cfg.terminations, self, simulation_errors=self._publishes_simulation_errors
        )
        self.reward_manager = RewardManager(
            self._cfg.rewards,
            self,
            scale_by_dt=self._cfg.scale_rewards_by_dt,
        )
        self.curriculum_manager = (
            CurriculumManager(self._cfg.curriculum, self)
            if self._cfg.curriculum
            else NullCurriculumManager()
        )
        self.metrics_manager = (
            MetricsManager(self._cfg.metrics, self) if self._cfg.metrics else NullMetricsManager()
        )
        self.recorder_manager = (
            RecorderManager(self._cfg.recorders, self)
            if self._cfg.recorders
            else NullRecorderManager()
        )
        self.reset_owner_manager = (
            ResetOwnerManager(self._cfg.reset_owners, self)
            if self._cfg.reset_owners
            else NullResetOwnerManager()
        )

    def _published_observation_groups(self) -> dict[str, str]:
        """Map each published ``TorchEnvState.obs`` key to its observation group."""
        mapping = {"obs": self._cfg.policy_observation_group}
        if self._cfg.critic_observation_group is not None:
            mapping["critic"] = self._cfg.critic_observation_group
        return mapping

    def _validate_observation_mapping(self) -> dict[str, int]:
        dims: dict[str, int] = {}
        for output_name, group_name in self._published_observation_groups().items():
            if group_name not in self.observation_manager.active_terms:
                raise KeyError(
                    f"ManagerBasedRlEnv observation mapping '{output_name}' requests group "
                    f"'{group_name}', available={list(self.observation_manager.active_terms)}"
                )
            if not self.observation_manager.group_obs_concatenate[group_name]:
                raise ValueError(
                    f"ManagerBasedRlEnv observation group '{group_name}' mapped to "
                    f"TorchEnvState.obs['{output_name}'] must concatenate terms"
                )
            group_dim = self.observation_manager.group_obs_dim[group_name]
            if not isinstance(group_dim, tuple) or len(group_dim) != 1:
                raise ValueError(
                    f"ManagerBasedRlEnv observation group '{group_name}' mapped to "
                    f"TorchEnvState.obs['{output_name}'] must be one-dimensional; got {group_dim}"
                )
            dims[output_name] = int(group_dim[0])
        return dims

    def _validate_substep_capabilities(self) -> None:
        per_substep_terms = [
            name
            for name, term_cfg in self._cfg.metrics.items()
            if term_cfg is not None and term_cfg.per_substep
        ]
        if self._cfg.sim_substeps > 1 and per_substep_terms:
            raise NotImplementedError(
                "MetricsManager capability 'post-physics per-substep metrics' is unavailable "
                f"on backend '{self._backend.backend_type}' with sim_substeps="
                f"{self._cfg.sim_substeps}; terms={per_substep_terms}. SimBackend does not "
                "declare a post-substep hook."
            )

    def _configure_action_control(self) -> None:
        return

    def _control_to_backend_boundary(self) -> torch.Tensor:
        """Return the contiguous authoritative Torch control tensor."""
        return self._control

    def _manager_tensor(self, values: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        """Publish one completed Manager result on the public Torch carrier."""
        if not isinstance(values, torch.Tensor):
            raise TypeError(
                f"ManagerBasedRlEnv public results must be torch.Tensor, "
                f"got {type(values).__name__}"
            )
        if values.device == self.device and values.dtype == dtype and values.is_contiguous():
            return values
        return values.to(device=self.device, dtype=dtype, copy=True)

    def _initial_episode_steps(self) -> torch.Tensor:
        max_steps = self._cfg.max_episode_steps
        if max_steps is None:
            return super()._initial_episode_steps()
        if max_steps <= 1:
            raise ValueError(
                "ManagerBasedRlEnv randomized initial episode counters require "
                f"max_episode_steps > 1; got {max_steps}"
            )
        return self.rng.integers(0, max_steps, self.num_envs, dtype=torch.int64).to(
            device=self.device, dtype=torch.int64
        )

    def reset_selection_blockers(self) -> list[str]:
        """Collect every reset participant that cannot take a ``ResetSelection``."""
        blockers: list[str] = []
        for name in (
            "curriculum_manager",
            "event_manager",
            "command_manager",
            "observation_manager",
            "action_manager",
            "reward_manager",
            "metrics_manager",
            "termination_manager",
            "recorder_manager",
            "reset_owner_manager",
        ):
            manager = getattr(self, name)
            report = getattr(manager, "reset_selection_blockers", None)
            if not callable(report):
                blockers.append(f"{type(manager).__qualname__} has no reset_selection_blockers")
                continue
            blockers.extend(report())
        return blockers

    def _graph_generators(self) -> list[torch.Generator]:
        generator = self.rng.generator
        return [generator] if generator.device.type == "cuda" else []

    def init_state(self) -> TorchEnvState:
        state = super().init_state()
        # TorchEnv's initial state allocates counters, marks every row
        # terminated, and performs one full bootstrap reset (which clears the
        # public counters).  The old NpEnv production behavior kept randomized
        # initial offsets from the seed stream, preventing all vector rows in a
        # large rollout from synchronizing on the same timeout boundary.  Keep
        # the original draw made by ``super().init_state()`` rather than drawing
        # a second time.
        initial_steps = self._last_initial_episode_steps
        self._last_initial_episode_steps = None
        state.info["steps"].copy_(initial_steps)
        self.episode_length_buf.copy_(state.info["steps"])
        self.extras = state.info
        if self.persistent_step_buffers:
            # The working observation carriers are the env's persistent
            # ``obs_buf``: update_state and the masked reset write them in place.
            assert self._working_state is not None
            self.obs_buf = self._working_state.obs
        return state

    def _build_compiled_runtime(
        self,
        compile_cfg: CompileCfg,
        rollout_buffers: RolloutTensorBuffers,
    ) -> CompiledStepRuntime | None:
        """Protected subclass hook constructing the compiled step runtime.

        Invoked during ``__init__`` after ``self._rollout_buffers`` is allocated
        whenever ``compile_cfg.mode != "eager"``. The default builds UniLab's
        built-in single-entity :class:`~unilab.compiler.runtime.CompiledTaskRuntime`
        for ``"inductor"``, ``"triton"``, ``"warp"``, and ``"agent_cuda"`` (and
        fails closed on ``"custom"``).

        Subclasses (such as multi-entity tasks that ``trace_task_ir`` does not
        lower) may override this hook to construct and return a task-owned
        :class:`~unilab.base.contracts.rollout.CompiledStepRuntime` bound to
        ``rollout_buffers``, or return ``None`` to stay on the eager / subclass
        ``step_in_place()`` lifecycle. Returning an object that does not satisfy
        :class:`CompiledStepRuntime` or does not bind ``rollout_buffers`` fails
        closed during construction.
        """
        from unilab.compiler.runtime import CompiledTaskRuntime

        return CompiledTaskRuntime(self, compile_cfg, rollout_buffers)

    @property
    def compiled_runtime(self) -> CompiledStepRuntime | None:
        """Return the active compiled step runtime, or ``None`` in eager mode."""
        return self._compiled_runtime

    @property
    def rollout_buffers(self) -> RolloutTensorBuffers:
        """Return persistent fixed-address ``RolloutTensorBuffers`` for in-place rollout."""
        return self._rollout_buffers

    def _supports_external_step_capture(self) -> bool:
        """Protected hook checking whether this env's backend/device can capture ``step_in_place()``."""
        if self.device.type != "cuda":
            return False
        recorder_manager = getattr(self, "recorder_manager", None)
        if recorder_manager is not None and bool(getattr(recorder_manager, "active_terms", ())):
            return False
        caps = self._backend.get_tensor_capabilities()
        return caps.execution is TensorExecution.DEVICE_RESIDENT and bool(
            getattr(caps, "external_graph_capture", False)
        )

    @property
    def supports_device_graph_capture(self) -> bool:
        """Whether ``step_in_place()`` can be captured into an external CUDA graph."""
        if self._compiled_runtime is not None:
            return self._compiled_runtime.supports_device_graph_capture
        return self._step_in_place_graph_capture and self._supports_external_step_capture()

    def graph_generators(self) -> tuple[torch.Generator, ...]:
        """Return CUDA random generators that must be registered before CUDA graph capture."""
        if self._compiled_runtime is not None:
            return self._compiled_runtime.graph_generators()
        return tuple(self._graph_generators())

    def _replay_external_rollout_capture(self) -> None:
        """Protected hook replaying recorded host transitions and advancing counters after graph replay."""
        capture = self._external_rollout_capture
        if capture is not None:
            capture.replay_host_transitions()
        self.step_counter += 1
        self.common_step_counter += 1
        self._sim_step_counter += self._cfg.sim_substeps
        self._step_counter_tensor.fill_(self.step_counter)

    def _release_external_rollout_captures(self) -> None:
        """Protected hook releasing retained external graph capture handles."""
        self._external_rollout_capture = None
        captures = getattr(self, "_external_rollout_captures", None)
        if captures is not None:
            captures.clear()

    def on_graph_replay(self) -> None:
        """Replay capture-time host transitions and advance host counters after a graph replay."""
        if self._compiled_runtime is not None:
            self._compiled_runtime.on_graph_replay()
            return
        self._replay_external_rollout_capture()

    def bind_step_capture(self, stream: torch.cuda.Stream) -> AbstractContextManager[None]:
        """Bind backend & scene stream state for whole-step CUDA graph capture."""
        if self._compiled_runtime is not None:
            return self._compiled_runtime.bind_step_capture(stream)
        if not self.supports_device_graph_capture:
            raise NotImplementedError(
                f"Backend '{self._backend.backend_type}' on {self.device} "
                "does not support device CUDA graph capture"
            )
        return self._bind_external_rollout_capture(stream)

    @contextmanager
    def _bind_external_rollout_capture(self, stream: torch.cuda.Stream) -> Iterator[None]:
        # ``thread_local`` matches ColocatedOffPolicyRunner's torch.cuda.graph mode
        # and the CompiledRolloutEnv contract; binding _active_graph_capture makes
        # record_host_transition() record callbacks instead of running them now.
        gc_enabled = gc.isenabled()
        gc.disable()
        previous_capture = self._active_graph_capture
        try:
            with self._backend.torch_graph_capture_scope(
                stream, capture_error_mode="thread_local"
            ) as capture:
                self._bind_graph_capture(capture)
                try:
                    yield
                except BaseException:
                    self._external_rollout_capture = None
                    raise
                else:
                    self._external_rollout_capture = capture
                    captures = getattr(self, "_external_rollout_captures", None)
                    if captures is None:
                        captures = []
                        self._external_rollout_captures = captures
                    captures.append(capture)
                finally:
                    self._bind_graph_capture(previous_capture)
        finally:
            if gc_enabled:
                gc.enable()

    def reset_in_place(self) -> None:
        """Reset all environments and populate ``rollout_buffers`` in place."""
        if self._compiled_runtime is not None:
            self._compiled_runtime.reset_in_place()
            return
        state = self.init_state() if self._state is None else self._reset_to_state()
        buf = self._rollout_buffers
        buf.obs_actor.copy_(state.obs["obs"])
        buf.next_obs_actor.copy_(state.obs["obs"])
        if "critic" in state.obs:
            buf.obs_critic.copy_(state.obs["critic"])
            buf.next_obs_critic.copy_(state.obs["critic"])
        buf.reward.zero_()
        buf.terminated.fill_(False)
        buf.truncated.fill_(False)
        buf.done.fill_(False)
        buf.finite_ok.fill_(True)

    def _reset_to_state(self) -> TorchEnvState:
        self.reset(None)
        assert self._state is not None
        return self._state

    def step_in_place(self) -> None:
        """Advance all environments in place from ``rollout_buffers.action``."""
        if self._compiled_runtime is not None:
            if self._state is None:
                self._compiled_runtime.reset_in_place()
            self._compiled_runtime.step_in_place()
            return
        if self._step_in_place_graph_capture and (
            self._active_graph_capture is not None
            or (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        ):
            raise NotImplementedError(
                f"{type(self).__name__} enabled _step_in_place_graph_capture without "
                "overriding step_in_place() with a CUDA-graph-capturable implementation"
            )
        # Eager Tier 0 fallback populating RolloutTensorBuffers in place
        buf = self._rollout_buffers
        state = self.step(buf.action)
        final_obs = state.final_observation
        if final_obs is not None:
            buf.next_obs_actor.copy_(final_obs["obs"])
            if "critic" in final_obs:
                buf.next_obs_critic.copy_(final_obs["critic"])
        else:
            buf.next_obs_actor.copy_(state.obs["obs"])
            if "critic" in state.obs:
                buf.next_obs_critic.copy_(state.obs["critic"])
        buf.obs_actor.copy_(state.obs["obs"])
        if "critic" in state.obs:
            buf.obs_critic.copy_(state.obs["critic"])
        if buf.reward.data_ptr() != state.reward.data_ptr():
            buf.reward.copy_(state.reward)
        if buf.terminated.data_ptr() != state.terminated.data_ptr():
            buf.terminated.copy_(state.terminated)
        if buf.truncated.data_ptr() != state.truncated.data_ptr():
            buf.truncated.copy_(state.truncated)
        torch.logical_or(buf.terminated, buf.truncated, out=buf.done)
        buf.finite_ok[0] = self._finite_verdict

    def step(self, actions: torch.Tensor) -> TorchEnvState:
        if self._compiled_runtime is not None:
            if self._state is None:
                self._compiled_runtime.reset_in_place()
            if not self._autoreset and bool(self._manual_reset_pending.any()):
                pending = (
                    self._manual_reset_pending.nonzero(as_tuple=False)
                    .flatten()
                    .detach()
                    .cpu()
                    .tolist()
                )
                raise RuntimeError(
                    f"ManagerBasedRlEnv environments {pending} must be reset before step() "
                    "when auto_reset=False"
                )
            buf = self._rollout_buffers
            buf.action.copy_(actions)
            self._compiled_runtime.step_with_standalone_graph()
            if self._compiled_step_state is None:
                state_info = self._state.info if self._state is not None else self.extras
                self._compiled_step_state = TorchEnvState(
                    obs=buf.obs_groups,
                    reward=buf.reward,
                    terminated=buf.terminated,
                    truncated=buf.truncated,
                    info=state_info,
                    final_observation=buf.next_obs_groups,
                )
            self._publish_reward_components(self._compiled_step_state)
            if not self._autoreset:
                self._manual_reset_pending.logical_or_(buf.done)
            if getattr(self.recorder_manager, "active_terms", ()):
                self.recorder_manager.record_post_step()
            if self.produces_completion_receipts and self.device.type == "cuda":
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.device))
                self._compiled_completion_seq += 1
                self._compiled_step_state.info["completion"] = _TorchStreamCompletionToken(
                    sequence=self._compiled_completion_seq,
                    producer_id=self._compiled_completion_producer_id,
                    event=event,
                )
            self._state = self._compiled_step_state
            return self._compiled_step_state
        if not self._autoreset and bool(self._manual_reset_pending.any()):
            pending = (
                self._manual_reset_pending.nonzero(as_tuple=False).flatten().detach().cpu().tolist()
            )
            raise RuntimeError(
                f"ManagerBasedRlEnv environments {pending} must be reset before step() "
                "when auto_reset=False"
            )
        state = super().step(actions)
        self._publish_reward_components(state)
        if not self._autoreset:
            self._manual_reset_pending.logical_or_(state.terminated | state.truncated)
        self.recorder_manager.record_post_step()
        return state

    @property
    def requires_substep_state_feedback(self) -> bool:
        return self.action_manager.requires_substep_state_feedback

    def apply_substep_action(self) -> torch.Tensor:
        self.scene._invalidate_state_reads()
        read_plan = self.scene.read_plan
        if read_plan is not None and self.action_manager.uses_tensor_state_packet:
            read_plan.refresh()
        self._sim_step_counter += 1
        self.action_manager.apply_action()
        return self._control_to_backend_boundary()

    def poll_finite_validation(self, *, force: bool = False) -> bool:
        """Publish completed episodes at the same fixed host boundary as finite checks."""
        valid = super().poll_finite_validation(force=force)
        if not self.defer_finite_validation:
            return valid
        if not force and self.step_counter % self.finite_validation_interval != 0:
            return valid
        if self._state is None or self.step_counter == 0:
            return valid
        packed = self._reset_state.packed_reset_transaction
        if packed is not None and packed.has_pending_verdict():
            names = packed.take_verdict()
            raise ValueError(
                "Packed reset validation failed for slot(s): "
                + ", ".join(names)
                + f" (first detected at poll boundary, step {self.step_counter})"
            )
        log = self._state.info.setdefault("log", {})
        log.update(self.command_manager.publish_pending_reset_metrics())
        log.update(self.metrics_manager.publish_pending_reset_metrics())
        log.update(self.termination_manager.publish_pending_reset_metrics())
        return valid

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        del state
        read_plan = self.scene.read_plan
        if read_plan is not None and self.action_manager.uses_tensor_state_packet:
            # State-feedback action terms consume the current packet before
            # physics. Ordinary feed-forward terms match mjlab's ordering:
            # process control from the previous state boundary, then refresh
            # state once after physics.
            read_plan.refresh()
        self.action_manager.process_public_action(actions)
        self._sim_step_counter += (
            1 if self.requires_substep_state_feedback else self._cfg.sim_substeps
        )
        self.action_manager.apply_action()
        return self._control_to_backend_boundary()

    def update_state(self, state: TorchEnvState) -> TorchEnvState:
        # Physics stepping and reset/set_state lifecycles sit outside this private
        # scope, so values packed before ``step_tensor`` are stale here. Drop
        # the action-phase packet first; in-phase mutations explicitly invalidate
        # it below.
        timing = state.info.setdefault("timing", {})
        timer = PhaseTimer(cpu=False, enabled=self._enable_diagnostics)
        timer.mark("update_state_read_boundary")
        self.scene._invalidate_state_reads()
        with self.scene._scoped_state_reads():
            read_plan = self.scene.read_plan
            if read_plan is not None and not read_plan.ready:
                read_plan.refresh()
            timing["update_state_read_boundary_ms"] = timer.span_ms("update_state_read_boundary")
            return self._update_state_in_read_phase(state)

    def _update_state_in_read_phase(self, state: TorchEnvState) -> TorchEnvState:
        timing = state.info.setdefault("timing", {})
        timer = PhaseTimer(cpu=False, enabled=self._enable_diagnostics)
        codes = state.info.get("simulation_error")
        failed = None if codes is None else codes != 0
        timer.mark("update_state_queue")
        with timer.phase("update_state_termination"):
            with timer.phase("update_state_prelude"):
                log: dict[str, Any] = {}
                state.info["log"] = log
                self.extras = state.info

                self.common_step_counter = self.step_counter + 1
                self._sim_step_counter = self.common_step_counter * self._cfg.sim_substeps
            timing["update_state_prelude_ms"] = timer.wall_ms("update_state_prelude")

            with timer.phase("update_state_termination_host"):
                self._advance_episode_steps(state.info["steps"])
                self._compute_termination_and_reset_flags(failed)
            termination_timing = getattr(self.termination_manager, "last_step_timing_ms", {})
            timing.update(termination_timing)
            state.info["update_state_timing"] = dict(termination_timing)
            # Termination is normally the first update-state reduction after the
            # backend step. Its wall time can therefore drain pre-update GPU work;
            # keep that synchronization attribution separate from Manager work.
            timing["update_state_queue_drain_ms"] = timer.span_ms("update_state_queue")
        timing["update_state_termination_ms"] = timer.wall_ms("update_state_termination")
        timing["update_state_termination_host_ms"] = timer.wall_ms("update_state_termination_host")

        with timer.phase("update_state_reset_flags"):
            pass
        timing["update_state_reset_flags_ms"] = timer.wall_ms("update_state_reset_flags")

        with timer.phase("update_state_reward"):
            self.reward_buf = self._compute_rewards(failed)
            reward_timing = getattr(self.reward_manager, "last_step_timing_ms", {})
            state.info["update_state_timing"].update(reward_timing)
            timing.update(reward_timing)
        timing["update_state_reward_ms"] = timer.wall_ms("update_state_reward")

        with timer.phase("update_state_metrics"):
            self._reward_log_names = self.reward_manager.step_reward_names
            self._reward_log_means = self.reward_manager.step_reward_means

            if self._cfg.sim_substeps == 1:
                self.metrics_manager.compute_substep(simulation_failure=failed)
            self._compute_metrics(failed)
        timing["update_state_metrics_ms"] = timer.wall_ms("update_state_metrics")

        with timer.phase("update_state_command"):
            with timer.phase("update_state_events"):
                self._apply_runtime_events()
            timing["update_state_events_ms"] = timer.wall_ms("update_state_events")

            with timer.phase("update_state_command_preflight"):
                step_reset_context = self._prepare_command_update()
            timing["update_state_command_preflight_ms"] = timer.wall_ms(
                "update_state_command_preflight"
            )

            with timer.phase("update_state_command_compute"):
                with step_reset_context:
                    self._compute_commands()
                    step_timing = getattr(self.command_manager, "last_step_timing_ms", {})
                    state.info["update_state_timing"].update(step_timing)
                    timing.update(step_timing)
            timing["update_state_command_compute_ms"] = timer.wall_ms(
                "update_state_command_compute"
            )

            with timer.phase("update_state_command_epilogue"):
                read_refresh_ms = self._refresh_reads_after_command_commit()
                with timer.phase("update_state_command_post_compute"):
                    self._post_compute_commands()
                post_compute_ms = timer.wall_ms("update_state_command_post_compute")
            timing["update_state_command_read_refresh_ms"] = read_refresh_ms
            timing["update_state_command_post_compute_ms"] = post_compute_ms
            timing["update_state_command_epilogue_ms"] = timer.wall_ms(
                "update_state_command_epilogue"
            )
        timing["update_state_command_ms"] = timer.wall_ms("update_state_command")

        with timer.phase("update_state_observation"):
            manager_obs = self._compute_observations()
            observation_timing = getattr(self.observation_manager, "last_step_timing_ms", {})
            state.info["update_state_timing"].update(observation_timing)
            timing.update(observation_timing)
        timing["update_state_observation_ms"] = timer.wall_ms("update_state_observation")

        with timer.phase("update_state_map"):
            mapped_obs = self._map_observations(manager_obs)
            if not self.persistent_step_buffers:
                self.obs_buf = mapped_obs
            self._has_transition = True
        timing["update_state_map_ms"] = timer.wall_ms("update_state_map")

        with timer.phase("update_state_publish"):
            with timer.phase("update_state_publication"):
                if self.persistent_step_buffers:
                    self._copy_step_outputs(state, mapped_obs)
                else:
                    public_obs, public_reward, public_terminated, public_truncated = (
                        self._publish_step_outputs(mapped_obs)
                    )
            timing["update_state_publication_ms"] = timer.wall_ms("update_state_publication")

            with timer.phase("update_state_state_replace"):
                if self.persistent_step_buffers:
                    replacement = state
                else:
                    replacement = state.replace(
                        obs=public_obs,
                        reward=public_reward,
                        terminated=public_terminated,
                        truncated=public_truncated,
                    )
            timing["update_state_state_replace_ms"] = timer.wall_ms("update_state_state_replace")
        timing["update_state_publish_ms"] = timer.wall_ms("update_state_publish")
        update_children = (
            timing.get("update_state_termination_ms"),
            timing.get("update_state_reward_ms"),
            timing.get("update_state_metrics_ms"),
            timing.get("update_state_command_ms"),
            timing.get("update_state_observation_ms"),
            timing.get("update_state_map_ms"),
            timing.get("update_state_publish_ms"),
        )
        if all(value is not None for value in update_children):
            with timer.phase("update_state_timing_epilogue"):
                # Queue drain and the same boundary inside termination are excluded:
                # they drain pre-update GPU work already timed by step_core_ms.
                drain_ns = int(float(timing["update_state_queue_drain_ms"]) * 1.0e6)
                child_sum_ms = sum(float(value) for value in update_children)
                timing["update_state_child_sum_ms"] = child_sum_ms
                timing["update_state_nonattributed_ms"] = (
                    timer.total_wall_ms() - child_sum_ms + drain_ns / 1.0e6
                )
            timing["update_state_timing_epilogue_ms"] = timer.wall_ms(
                "update_state_timing_epilogue"
            )
        return replacement

    def _advance_episode_steps(self, steps: torch.Tensor) -> None:
        """Advance the fixed-width device episode-step carrier by one."""
        self.episode_length_buf.copy_(steps).add_(1)

    def _compute_termination_and_reset_flags(self, failed: torch.Tensor | None = None) -> None:
        """Compute termination and publish fixed-width reset-flag carriers."""
        self.termination_manager.compute(simulation_failure=failed)
        terminated = self.termination_manager.terminated
        time_outs = self.termination_manager.time_outs
        if self._cfg.is_finite_horizon:
            torch.logical_or(terminated, time_outs, out=self.reset_terminated)
            self.reset_time_outs.fill_(False)
        else:
            self.reset_terminated.copy_(terminated)
            self.reset_time_outs.copy_(time_outs)
        torch.logical_or(self.reset_terminated, self.reset_time_outs, out=self.reset_buf)

    def _compute_rewards(self, failed: torch.Tensor | None = None) -> torch.Tensor:
        """Compute and return the persistent full-width reward carrier."""
        return self.reward_manager.compute(dt=self.step_dt, simulation_failure=failed)

    def _compute_metrics(self, failed: torch.Tensor | None = None) -> None:
        """Advance Manager metric carriers after the step boundary."""
        self.metrics_manager.compute(simulation_failure=failed)

    def _apply_runtime_events(self) -> None:
        """Apply runtime events and repack any backend state they mutate."""
        applied_runtime_event = False
        if "step" in self.event_manager.available_modes:
            self.event_manager.apply(mode="step", dt=self.step_dt)
            applied_runtime_event = True
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
            applied_runtime_event = True
        if applied_runtime_event:
            # Event terms may mutate simulation state through their formal
            # interval/step capabilities; EventManager does not expose whether a
            # particular interval fired, so this boundary stays fail-closed.
            self.scene._invalidate_state_reads()
            self._refresh_tensor_reads_after_mutation()

    def _prepare_command_update(self):
        """Pin command dt and return the fixed-width owner transaction scope."""
        self._command_dt.fill_(self.step_dt)
        self._command_dt.masked_fill_(self.reset_buf, 0.0)
        self._reset_state.declare_packed_reset_device(self.device)
        return self._reset_state.scoped_device_owner_tensor(self._all_env_reset_mask)

    def _compute_commands(self) -> None:
        """Advance command state using the persistent per-env dt carrier."""
        self.command_manager.compute(dt=self._command_dt)

    def _refresh_reads_after_command_commit(self) -> float:
        """Repack backend reads if the fixed-width command commit wrote state."""
        started = time.perf_counter()
        if self._reset_state.last_commit_had_writes:
            self.scene._invalidate_state_reads()
            self._refresh_tensor_reads_after_mutation()
        return (time.perf_counter() - started) * 1000.0

    def _post_compute_commands(self) -> None:
        """Publish command post-compute state on its owner boundary."""
        self.command_manager.post_compute()

    def _compute_observations(self) -> dict[str, Any]:
        """Compute all observation groups, histories, and noise carriers."""
        return self.observation_manager.compute(update_history=True)

    def publish_reward_log(self) -> dict[str, float]:
        """Publish the latest device reward means as ``reward/<term>`` entries."""
        if not self._reward_log_names:
            return {}
        means = self._reward_log_means.detach().cpu().tolist()
        return {
            f"reward/{name}": float(mean)
            for name, mean in zip(self._reward_log_names, means, strict=True)
        }

    @property
    def algo_capabilities(self) -> Any:
        """Expose cold-path metadata to algorithm owners."""
        return EnvAlgoCapabilities(
            reward_component_names=self.reward_manager.step_reward_names,
        )

    def _publish_reward_components(self, state: TorchEnvState) -> None:
        """Publish fixed-width reward components for tensor-native consumers."""
        if self.reward_manager.step_reward_names:
            state.info["reward_components"] = self.reward_manager.step_rewards

    def _record_action_finite(self, actions: torch.Tensor) -> None:
        """Let the action owner record the public finite verdict."""
        self.action_manager.record_public_action_finite(actions)

    def _refresh_tensor_reads_after_mutation(self) -> None:
        """Repack scene tensor reads after an in-phase simulation mutation."""
        read_plan = self.scene.read_plan
        if read_plan is not None:
            read_plan.refresh()

    def _publish_step_outputs(
        self, mapped_obs: Mapping[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Publish fresh step outputs without aliasing mutable manager carriers."""
        eager_obs = {}
        for name, values in mapped_obs.items():
            published = self._manager_tensor(values, dtype=self._dtype)
            eager_obs[name] = published.clone() if published is values else published
        eager_reward = self._manager_tensor(self.reward_buf, dtype=self._dtype)
        eager_terminated = self._manager_tensor(self.reset_terminated, dtype=torch.bool)
        eager_truncated = self._manager_tensor(self.reset_time_outs, dtype=torch.bool)
        if eager_reward is self.reward_buf:
            eager_reward = eager_reward.clone()
        if eager_terminated is self.reset_terminated:
            eager_terminated = eager_terminated.clone()
        if eager_truncated is self.reset_time_outs:
            eager_truncated = eager_truncated.clone()
        return eager_obs, eager_reward, eager_terminated, eager_truncated

    def _copy_step_outputs(
        self, state: TorchEnvState, mapped_obs: Mapping[str, torch.Tensor]
    ) -> None:
        """Write the step outputs into the persistent working carriers."""
        for name, values in mapped_obs.items():
            state.obs[name].copy_(values)
        state.reward.copy_(self.reward_buf)
        state.terminated.copy_(self.reset_terminated)
        state.truncated.copy_(self.reset_time_outs)

    def _compute_truncated(self, state: TorchEnvState) -> None:
        """TerminationManager already resolved time limits and rejected rows."""
        return None

    def _collect_reset_backend_timing_ms(self) -> dict[str, float]:
        timing = dict(super()._collect_reset_backend_timing_ms())
        timing.update(self._reset_state.last_set_state_timing_ms)
        timing.update(self._last_reset_manager_timing_ms)
        return timing

    def _collect_step_core_drain_ms(self, state: TorchEnvState) -> float:
        # Termination is the first update-state reduction after the backend
        # step; for an event-backed asynchronous step its window (measured as
        # update_state_queue_drain_ms) drains the queued device work, which is
        # backend step time rather than Manager work.
        timing = state.info.get("timing")
        if not isinstance(timing, dict):
            return 0.0
        value = timing.get("update_state_queue_drain_ms")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        value_float = float(value)
        return value_float if math.isfinite(value_float) else 0.0

    def reset(
        self,
        env_ids: torch.Tensor | ResetSelection | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Execute the selected-row (``env_ids``) Manager reset lifecycle.

        ``env_ids`` may be a ``ResetSelection`` (fixed-shape rows under a
        persistent device mask) when every participant supports it; the
        masked autoreset uses this form.
        """
        previous_state = self._state
        try:
            return self._reset(env_ids, seed=seed)
        except BaseException:
            self._state = previous_state
            raise

    def _reset(
        self,
        env_ids: torch.Tensor | ResetSelection | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        if seed is not None:
            self.seed(seed)
        if self._state is None:
            state = self.init_state()
            return state.obs, {"log": state.info.get("log", {})}
        self._activate_working_state(copy_outputs=not self._autoreset_reset_active)
        selection = env_ids if isinstance(env_ids, ResetSelection) else None
        if selection is not None:
            if selection is not self._reset_selection:
                raise ValueError(
                    "ManagerBasedRlEnv.reset accepts only the env-owned ResetSelection"
                )
            reset_mask = self._reset_mask_buffer.scatter(selection)
        elif env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
            reset_mask = self._all_env_reset_mask
        else:
            env_ids = resolve_reset_env_ids(
                env_ids,
                num_envs=self.num_envs,
                device=self.device,
                owner="ManagerBasedRlEnv.reset",
            )
            reset_mask = self._reset_mask_buffer.scatter(env_ids)
        reset_timing: dict[str, float] = {}
        read_plan = self.scene.read_plan
        # An empty explicit reset does not publish a pre-reset recorder boundary.
        if self._has_transition and (
            selection is not None or (isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0)
        ):
            self.recorder_manager.record_pre_reset(env_ids)
        # Match the selected-row lifecycle: curriculum consumes the terminal
        # episode state before reset clears the public counters.
        self.curriculum_manager.compute(env_ids)
        self._reset_state.declare_packed_reset_device(
            read_plan.device if read_plan is not None else self.device
        )
        reset_context = self._reset_state.scoped_device_event_tensor(
            reset_mask,
            measure=self.measure_reset_done,
        )
        log: dict[str, Any] = {}
        with self.measure_reset_done("reset_done_command_event_ms"):
            with reset_context:
                if "reset" in self.event_manager.available_modes:
                    # The first reset has no post-physics packet to reuse.
                    if (
                        self._reset_events_read_state
                        and read_plan is not None
                        and not read_plan.ready
                    ):
                        read_plan.refresh()
                    self.event_manager.apply(
                        mode="reset", env_ids=env_ids, global_env_step_count=self.step_counter
                    )
                reset_owner = self.reset_owner_manager.owner
                owns_command_reset = bool(
                    reset_owner is not None and reset_owner.cfg.owns_command_reset
                )
                if owns_command_reset:
                    assert reset_owner is not None
                    log.update(reset_owner.reset_transaction(env_ids))
                else:
                    log.update(self.command_manager.reset(env_ids))
                reset_timing.update(getattr(self.command_manager, "last_reset_timing_ms", {}))
                reset_timing.update(self.command_manager.reset_diagnostics())

        self.episode_length_buf.masked_fill_(reset_mask, 0)
        self._control.copy_(
            torch.where(
                reset_mask[:, None],
                (
                    self._initial_backend_control()
                    if self._reset_state.scene_layout is not None
                    else torch.zeros_like(self._control)
                ),
                self._control,
            )
        )
        self._manual_reset_pending.masked_fill_(reset_mask, False)
        self._state.info["steps"].masked_fill_(reset_mask, 0)

        # Post-reset observations must see cleared Manager-owned state. In
        # particular, ``last_action`` and stateful observation terms must not
        # publish the terminated episode's action or phase at the new boundary.
        reset_managers: tuple[Any, ...] = (
            *(
                ()
                if reset_owner is not None and reset_owner.cfg.owns_observation_reset
                else (self.observation_manager,)
            ),
            *(
                ()
                if reset_owner is not None and reset_owner.cfg.owns_action_reset
                else (self.action_manager,)
            ),
            self.reward_manager,
            *(
                ()
                if reset_owner is not None and reset_owner.cfg.owns_metric_reset
                else (self.metrics_manager,)
            ),
            self.curriculum_manager,
            self.event_manager,
            self.termination_manager,
        )
        with self.measure_reset_done("reset_done_manager_state_ms"):
            for manager in reset_managers:
                reset_impl = getattr(manager, "reset", None)
                if not callable(reset_impl):
                    raise NotImplementedError(
                        f"{type(manager).__name__} does not define the reset boundary"
                    )
                log.update(reset_impl(env_ids))
        reset_counts = {
            "reset_done_event_term_count": float(
                len(self.event_manager.active_terms.get("reset", ()))
            ),
            "reset_done_command_term_count": float(len(self.command_manager.active_terms)),
            "reset_done_manager_reset_count": float(len(reset_managers)),
            "reset_done_observation_term_count": float(
                sum(len(terms) for terms in self.observation_manager.active_terms.values())
            ),
        }
        reset_timing.update(reset_counts)
        for key, value in reset_counts.items():
            self.record_reset_done_count(key, value)
        if reset_owner is not None:
            log.update(reset_owner.reset_committed(env_ids))

        with self.measure_reset_done("reset_done_state_publish_ms"):
            with self.scene._scoped_state_reads():
                read_plan = self.scene.read_plan
                if read_plan is not None:
                    read_plan.refresh()
                with self.measure_reset_done("reset_done_command_refresh_ms"):
                    self.command_manager.refresh_reset(reset_mask)
                with self.measure_reset_done("reset_done_command_post_compute_ms"):
                    self.command_manager.post_compute_reset()
                reset_timing.update(
                    getattr(self.command_manager, "last_post_compute_timing_ms", {})
                )
                # env_ids scopes the temporal reset boundary: delay/history terms
                # backfill the reset rows and peek, so non-reset rows keep their
                # history, lag schedule, and lag RNG untouched. The publication
                # stays full-width and merges through the reset mask below.
                with self.measure_reset_done("reset_done_observation_ms"):
                    manager_obs = self.observation_manager.compute(
                        update_history=True, env_ids=env_ids
                    )

        mapped_obs = self._map_observations(manager_obs)
        reset_obs = {
            name: self._manager_tensor(values, dtype=self._dtype)
            for name, values in mapped_obs.items()
        }
        self._last_reset_manager_timing_ms = reset_timing
        with self.measure_reset_done("reset_done_observation_scatter_ms"):
            for name in mapped_obs:
                self._state.obs[name].copy_(
                    torch.where(reset_mask[:, None], reset_obs[name], self._state.obs[name])
                )
        self._autoreset_scattered_reset_obs = True
        if selection is not None and log and self._active_graph_capture is not None:
            raise GraphCaptureError(
                "a captured reset cannot replay host log entries published by reset "
                f"participants: {sorted(log)}"
            )
        step_log = self._state.info.get("log")
        if self._autoreset_reset_active and step_log:
            log = {**step_log, **log}
        self._state.info["log"] = log
        if not self._autoreset_reset_active:
            self._state.terminated.logical_and_(~reset_mask)
            self._state.truncated.logical_and_(~reset_mask)
            for key in SIMULATION_ERROR_FIELDS:
                if key in self._state.info:
                    # Never mutate the backend receipt or a prior policy packet.
                    self._state.info[key] = self._state.info[key].masked_fill(reset_mask, 0)
        self.reset_buf.masked_fill_(reset_mask, False)
        self.reset_terminated.masked_fill_(reset_mask, False)
        self.reset_time_outs.masked_fill_(reset_mask, False)
        if not self._autoreset_reset_active and hasattr(self, "_rollout_buffers"):
            buf = self._rollout_buffers
            if "obs" in self._state.obs:
                torch.where(
                    reset_mask[:, None],
                    self._state.obs["obs"],
                    buf.obs_actor,
                    out=buf.obs_actor,
                )
                torch.where(
                    reset_mask[:, None],
                    self._state.obs["obs"],
                    buf.next_obs_actor,
                    out=buf.next_obs_actor,
                )
            if "critic" in self._state.obs and buf.obs_critic is not buf.obs_actor:
                torch.where(
                    reset_mask[:, None],
                    self._state.obs["critic"],
                    buf.obs_critic,
                    out=buf.obs_critic,
                )
                torch.where(
                    reset_mask[:, None],
                    self._state.obs["critic"],
                    buf.next_obs_critic,
                    out=buf.next_obs_critic,
                )
            buf.terminated.masked_fill_(reset_mask, False)
            buf.truncated.masked_fill_(reset_mask, False)
            buf.done.masked_fill_(reset_mask, False)
            buf.finite_ok.fill_(True)
        if self.obs_buf is not self._state.obs:
            for name, values in mapped_obs.items():
                if set(self.obs_buf) != set(mapped_obs):
                    self.obs_buf = mapped_obs
                else:
                    self.obs_buf[name].copy_(
                        torch.where(reset_mask[:, None], values, self.obs_buf[name])
                    )
        self.extras = self._state.info
        self.recorder_manager.record_post_reset(env_ids)
        if self.persistent_step_buffers and not self._autoreset_reset_active:
            # A caller-driven reset is its own fresh-publication boundary.
            self._publish_step_state()
        return self._state.obs, {"log": log}

    def _map_observations(
        self,
        manager_obs: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        num_rows: int | None = None,
    ) -> dict[str, torch.Tensor]:
        mapped: dict[str, torch.Tensor] = {}
        for output_name, group_name in self._published_observation_groups().items():
            value = manager_obs[group_name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"ManagerBasedRlEnv observation group '{group_name}' returned "
                    f"{type(value).__name__}, expected torch.Tensor"
                )
            expected = (
                self.num_envs if num_rows is None else num_rows,
                self._mapped_obs_dims[output_name],
            )
            if value.shape != expected:
                raise ValueError(
                    f"ManagerBasedRlEnv observation group '{group_name}' returned shape "
                    f"{value.shape}, expected {expected} for TorchEnvState.obs['{output_name}']"
                )
            mapped[output_name] = value
        return mapped

    def get_observations(self) -> dict[str, torch.Tensor]:
        if self._state is None:
            return self.init_state().obs
        return self._state.obs

    def set_episode_length_buf(self, values: torch.Tensor) -> None:
        """Overwrite per-env episode counters (cold path, runner-init only).

        ``episode_length_buf`` mirrors ``state.info["steps"]``: each step writes
        ``info["steps"] + 1`` into the buffer and ``reset()`` zeroes both, so a
        direct assignment must update the two together. RL runners (e.g. RSL-RL
        ``init_at_random_ep_len``) call this once before learning starts to
        stagger initial episode lengths across envs.
        """
        if not isinstance(values, torch.Tensor):
            raise TypeError(
                "ManagerBasedRlEnv episode counters must be a torch.Tensor, "
                f"got {type(values).__name__}"
            )
        if values.shape != (self.num_envs,):
            raise ValueError(
                f"ManagerBasedRlEnv.set_episode_length_buf expects shape "
                f"({self.num_envs},), got {values.shape}"
            )
        if values.dtype != torch.int64 or values.device != self.device:
            raise TypeError(
                f"ManagerBasedRlEnv episode counters must be int64 tensors on {self.device}"
            )
        if bool((values < 0).any()):
            raise ValueError("episode length counters must be non-negative")
        self.episode_length_buf.copy_(values)
        if self._state is not None:
            self._state.info["steps"].copy_(values)

    def seed(self, seed: int = -1) -> int:
        if seed == -1:
            seed = secrets.randbits(63)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"ManagerBasedRlEnv seed must be a non-negative integer, got {seed!r}")
        if self._rng_owner is not None:
            self._rng_owner.manual_seed(seed)
        self._cfg.seed = seed
        return seed

    def import_training_state(self, state: Mapping[str, Any]) -> None:
        """Restore the authoritative counter and its manager-derived counters."""
        super().import_training_state(state)
        self.common_step_counter = self.step_counter
        self._sim_step_counter = self.step_counter * self._cfg.sim_substeps

    def close(self) -> None:
        try:
            if self._compiled_runtime is not None:
                self._compiled_runtime.release_graphs()
            self._release_external_rollout_captures()
            self.observation_manager.close()
            read_plan = self.scene.read_plan
            if read_plan is not None:
                read_plan.close()
                self.scene.read_plan = None
            self.recorder_manager.close()
        finally:
            super().close()


def make_manager_based_rl_env(
    cfg: ManagerBasedRlEnvCfg,
    num_envs: int = 1,
    backend_type: str = "mujoco",
    *,
    env_cls: type[ManagerBasedRlEnv] | None = None,
) -> ManagerBasedRlEnv:
    """Construct the shared runtime, optionally using a task-owned subclass.

    The subclass shares the backend allocation and cleanup lifecycle and must
    accept the same (cfg, backend, num_envs) constructor contract.
    """
    from unilab.base.backend_names import SUPPORTED_SIMS

    if env_cls is not None and (
        not isinstance(env_cls, type) or not issubclass(env_cls, ManagerBasedRlEnv)
    ):
        raise TypeError("env_cls must be a ManagerBasedRlEnv subclass")
    if not isinstance(cfg, ManagerBasedRlEnvCfg):
        raise TypeError(
            "make_manager_based_rl_env expected ManagerBasedRlEnvCfg, "
            f"received {type(cfg).__name__}"
        )
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
        raise ValueError(
            f"make_manager_based_rl_env num_envs must be a positive integer, got {num_envs!r}"
        )
    if not isinstance(backend_type, str) or not backend_type:
        raise ValueError(
            "make_manager_based_rl_env backend_type must be a non-empty string, "
            f"got {backend_type!r}"
        )
    if backend_type not in SUPPORTED_SIMS:
        raise ValueError(
            "make_manager_based_rl_env supports only the tensor Manager backends "
            f"{', '.join(SUPPORTED_SIMS)}; got {backend_type!r}."
        )

    cfg.validate()
    if cfg.fixed_model_variants is not None and cfg.scene is not None:
        # Validate the complete task identity before allocating backend resources.
        cfg.scene.fixed_variant_plan = build_fixed_variant_plan(cfg.fixed_model_variants, num_envs)
    # Constrain the process before backend materialization so native pools size
    # themselves from the rank-owned CPU block.
    apply_cpu_confinement(cfg.cpu_ids)
    assert cfg.scene is not None
    base_name, body_state_requested, tracked_body_names = _resolve_backend_entity_contract(
        cfg, backend_type=backend_type
    )
    active_sensor_names = _resolve_active_sensor_names(cfg)
    backend_kwargs = env_backend_kwargs(cfg, backend_type)
    backend_kwargs["base_name"] = base_name

    backend = create_backend(
        backend_type,
        cfg.scene,
        num_envs,
        cfg.sim_dt,
        body_state_required=body_state_requested,
        tracked_body_names=tracked_body_names,
        active_sensor_names=active_sensor_names,
        **backend_kwargs,
    )
    try:
        if cfg.scene.fixed_variant_plan is not None:
            require_fixed_variant_support(
                backend.get_dr_capabilities(), cfg.scene.fixed_variant_plan
            )
        return (ManagerBasedRlEnv if env_cls is None else env_cls)(cfg, backend, num_envs)
    except Exception:
        close_backend(backend)
        raise


# Isaac Lab capitalization is a spelling-only alias.  There is one implementation.
ManagerBasedRLEnv = ManagerBasedRlEnv
ManagerBasedRLEnvCfg = ManagerBasedRlEnvCfg

__all__ = [
    "ManagerBasedRLEnv",
    "ManagerBasedRLEnvCfg",
    "ManagerBasedRlEnv",
    "ManagerBasedRlEnvCfg",
    "make_manager_based_rl_env",
]
