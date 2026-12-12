"""Base-owned NumPy scene/entity facade for manager terms.

The facade deliberately describes partitions of an already materialized UniLab scene.
It is not a second scene composer: all name resolution and state reads go through the
public :class:`~unisim.backend.base.SimBackend` contract.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, cast

import numpy as np
import torch
from unisim.backend.base import (
    BodyPairContactBatch,
    HostBridgeTransferPlan,
    RootStateLayout,
    SensorView,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    torch_device_matches,
)
from unisim.backend.graph_capture import ExternalGraphCapture, GraphCaptureError
from unisim.dr.interval import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
)
from unisim.dr.types import (
    RESET_TERM_BODY_IPOS,
    RESET_TERM_BODY_MASS,
    RESET_TERM_DOF_ARMATURE,
    RESET_TERM_GEOM_FRICTION,
    RESET_TERM_KD,
    RESET_TERM_KP,
    IntervalRandomizationPlan,
    IntervalTermOp,
)

from unilab.base.terrain import Terrain
from unilab.utils.math import np_quat_apply, np_quat_apply_inverse, quat_apply, quat_mul

if TYPE_CHECKING:
    from unisim.scene import TerrainSceneCfg

    from unilab.base.reset_state import ResetStateTransaction
    from unilab.base.scene import SceneCfg


NamesCfg = tuple[str, ...] | list[str] | None
BodyStateCopyFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class EntityCfg:
    """Declare one logical entity inside an existing backend scene.

    Names are explicit because UniLab keeps scene composition in task-owned XML and
    backend adapters.  ``None`` means that the namespace is not exposed by this
    entity; an empty sequence means that it is exposed but contains no elements.
    """

    root_body_name: str | None = None
    joint_names: NamesCfg = None
    body_names: NamesCfg = None
    geom_names: NamesCfg = None
    site_names: NamesCfg = None
    actuator_names: NamesCfg = None
    physical_entity: str | None = None


def _normalize_names(entity_name: str, kind: str, names: NamesCfg) -> tuple[str, ...] | None:
    if names is None:
        return None
    if isinstance(names, str):
        raise TypeError(
            f"Entity '{entity_name}' {kind} names must be a sequence of strings, not a scalar"
        )
    invalid = [value for value in names if not isinstance(value, str)]
    if invalid:
        raise TypeError(f"Entity '{entity_name}' {kind} names must be strings; got {invalid}")
    normalized = tuple(names)
    if any(not name for name in normalized):
        raise ValueError(f"Entity '{entity_name}' {kind} names must be non-empty strings")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Entity '{entity_name}' {kind} names must be unique: {normalized}")
    return normalized


def _readonly_ids(values: np.ndarray | Sequence[int], *, expected: int, label: str) -> np.ndarray:
    raw_ids = np.asarray(values)
    if not np.issubdtype(raw_ids.dtype, np.integer) or np.issubdtype(raw_ids.dtype, np.bool_):
        raise TypeError(f"{label} resolver must return integer IDs, got dtype {raw_ids.dtype}")
    ids = np.asarray(raw_ids, dtype=np.int32)
    if ids.shape != (expected,):
        raise ValueError(f"{label} resolver returned shape {ids.shape}, expected ({expected},)")
    if np.any(ids < 0):
        raise ValueError(f"{label} resolver returned negative IDs: {ids.tolist()}")
    if np.unique(ids).size != ids.size:
        raise ValueError(f"{label} resolver returned duplicate IDs: {ids.tolist()}")
    ids = np.array(ids, copy=True, dtype=np.int32)
    ids.setflags(write=False)
    return ids


def _as_column_index(ids: np.ndarray) -> slice | np.ndarray:
    """Use a slice for contiguous columns and advanced indexing otherwise."""
    if ids.size:
        start = int(ids[0])
        if np.array_equal(ids, np.arange(start, start + ids.size, dtype=ids.dtype)):
            return slice(start, start + ids.size)
    index = np.asarray(ids, dtype=np.intp).copy()
    index.setflags(write=False)
    return index


def _host_array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().contiguous().cpu().numpy()
    return np.asarray(value)


def _readonly_array(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values)
    if result.flags.writeable:
        result = result.copy()
    result.setflags(write=False)
    return result


# Matching semantics derived from mujocolab/mjlab v1.6.0 (0fb8a681),
# src/mjlab/utils/lab_api/string.py. Copyright 2025, The mjlab Developers;
# adapted for the UniLab NumPy facade under Apache-2.0.
def _resolve_matching_names(
    keys: str | Sequence[str], names: Sequence[str], preserve_order: bool
) -> tuple[list[int], list[str]]:
    """Pinned mjlab-compatible full-regex matching over cached entity names."""
    patterns = (keys,) if isinstance(keys, str) else tuple(keys)
    matches: list[tuple[int, int, str]] = []
    matched_by: list[str | None] = [None] * len(names)
    per_pattern: list[list[str]] = [[] for _ in patterns]

    for name_index, candidate in enumerate(names):
        for pattern_index, pattern in enumerate(patterns):
            try:
                matched = re.fullmatch(pattern, candidate) is not None
            except re.error as exc:
                raise ValueError(f"Invalid entity selector regex {pattern!r}: {exc}") from exc
            if not matched:
                continue
            if matched_by[name_index] is not None:
                raise ValueError(
                    f"Multiple matches for '{candidate}': "
                    f"'{matched_by[name_index]}' and '{pattern}'!"
                )
            matched_by[name_index] = pattern
            matches.append((pattern_index, name_index, candidate))
            per_pattern[pattern_index].append(candidate)

    if any(not values for values in per_pattern):
        rendered = ", ".join(
            f"{pattern!r}: {values}" for pattern, values in zip(patterns, per_pattern)
        )
        raise ValueError(
            "Not all entity selector regular expressions matched; "
            f"matches=({rendered}), available={list(names)}"
        )

    if preserve_order:
        matches.sort(key=lambda item: item[0])
    return [item[1] for item in matches], [item[2] for item in matches]


_StateReadKey = tuple[str, tuple[int, ...] | tuple[str, ...] | None]


@dataclass(frozen=True)
class EntityTensorStateView:
    """Entity-scoped Torch qpos/qvel-derived joint state for one read phase."""

    joint_pos: torch.Tensor
    joint_vel: torch.Tensor


@dataclass(frozen=True)
class EntityTensorSensorViews:
    """Validated named tensor sensors in the declared request order."""

    names: tuple[str, ...]
    values: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True)
class EntityTensorBodyStateView:
    """Entity-ordered world-frame Torch body state for one read phase."""

    body_names: tuple[str, ...]
    pos_w: torch.Tensor | None
    quat_w: torch.Tensor | None
    lin_vel_w: torch.Tensor | None
    ang_vel_w: torch.Tensor | None


@dataclass(frozen=True)
class EntityTensorSiteStateView:
    """Entity-ordered world-frame Torch site state for one read phase.

    ``pos_w``/``quat_w`` are the site frame's world pose (wxyz) and
    ``lin_vel_w``/``ang_vel_w`` the world-frame velocity of the site origin,
    matching mjlab ``EntityData`` site semantics. Each tensor has shape
    ``(num_envs, num_sites, 3|4)`` in the entity's declared site order.
    """

    site_names: tuple[str, ...]
    pos_w: torch.Tensor
    quat_w: torch.Tensor
    lin_vel_w: torch.Tensor
    ang_vel_w: torch.Tensor


@dataclass(frozen=True)
class EntitySiteFrames:
    """Cold-path site-to-owning-body frames in the declared site order.

    ``pos``/``quat`` (wxyz) locate each site in its owning body's frame. A site
    owned by the static world body is flagged in ``static``; its frame is
    already a world pose and its velocity is zero for every environment.
    """

    site_names: tuple[str, ...]
    body_names: tuple[str, ...]
    pos: torch.Tensor
    quat: torch.Tensor
    static: torch.Tensor


@dataclass(frozen=True)
class SceneTensorPoseView:
    """Full-batch Torch body pose backed by packed scene tensor views.

    The packet-backed tensors may be row-strided column views. Consumers can
    wrap them in a backend-specific view without copying the packed tensors.
    """

    body_names: tuple[str, ...]
    pos_w: torch.Tensor
    quat_w: torch.Tensor


_TENSOR_BODY_SENSOR_FIELDS: tuple[tuple[str, str], ...] = (
    ("pos_w", "track_pos_w_"),
    ("quat_w", "track_quat_w_"),
    ("lin_vel_w", "track_linvel_w_"),
    ("ang_vel_w", "track_angvel_w_"),
)
_TENSOR_POSE_BODY_FIELDS = ("pos_w", "quat_w")
_TENSOR_BODY_FIELDS = frozenset((*_TENSOR_POSE_BODY_FIELDS, "lin_vel_w", "ang_vel_w"))
_TENSOR_BODY_FIELD_ORDER = ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w")
_TENSOR_BODY_PACKET_FIELDS = {
    "pos_w": "body_pos_w",
    "quat_w": "body_quat_w",
    "lin_vel_w": "body_lin_vel_w",
    "ang_vel_w": "body_ang_vel_w",
}
_TENSOR_PACKET_FIELD_WIDTHS = {
    "body_pos_w": 3,
    "body_quat_w": 4,
    "body_lin_vel_w": 3,
    "body_ang_vel_w": 3,
}
_PACKET_FIELD_BODY_FIELDS = {
    packet_name: field for field, packet_name in _TENSOR_BODY_PACKET_FIELDS.items()
}
_TRACKED_BODY_SENSOR_PREFIXES = {field: prefix for field, prefix in _TENSOR_BODY_SENSOR_FIELDS}
_TENSOR_SENSOR_WIDTHS = {"pos_w": 3, "quat_w": 4, "lin_vel_w": 3, "ang_vel_w": 3}
_TENSOR_SITE_FIELD_WIDTHS = {"pos_w": 3, "quat_w": 4, "lin_vel_w": 3, "ang_vel_w": 3}
# MuJoCo names its static world body "world"; sites it owns have no tracked state.
_STATIC_SITE_BODY_NAME = "world"


def _packet_body_name(entity_name: str, body_name: str) -> str:
    return f"{entity_name}/{body_name}"


@dataclass(frozen=True)
class SceneTensorReadSpec:
    """Declare one entity's named state reads for the scene tensor phase.

    ``sensor_names`` are explicit backend names. ``body_names`` are entity-local
    names; ``body_fields`` selects their public semantic blocks. The legacy
    default is the exact four-field body-state set; pose-only ray and tactile
    consumers select ``(pos_w, quat_w)`` so velocities never enter the packed
    transfer.
    ``site_names`` are entity-local declared sites whose world pose and
    site-origin velocity the phase publishes through
    ``SceneTensorReadPlan.site_tensor_view`` and ``EntityData.site_*_w``.
    """

    entity: str
    sensor_names: tuple[str, ...] = ()
    body_names: tuple[str, ...] = ()
    body_fields: tuple[str, ...] = (
        "pos_w",
        "quat_w",
        "lin_vel_w",
        "ang_vel_w",
    )
    site_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not self.entity:
            raise TypeError("Scene tensor read entity must be a non-empty string")
        if isinstance(self.sensor_names, (str, bytes)):
            raise TypeError("Scene tensor read sensor_names must be a sequence of strings")
        if isinstance(self.body_names, (str, bytes)):
            raise TypeError("Scene tensor read body_names must be a sequence of strings")
        if isinstance(self.body_fields, (str, bytes)):
            raise TypeError("Scene tensor read body_fields must be a sequence of strings")
        if isinstance(self.site_names, (str, bytes)):
            raise TypeError("Scene tensor read site_names must be a sequence of strings")
        sensors = tuple(self.sensor_names)
        bodies = tuple(self.body_names)
        fields = tuple(self.body_fields)
        sites = tuple(self.site_names)
        if not sensors and not bodies:
            # Generic joint observations request the entity's packed qpos/qvel
            # packet without named sensors or body-projected state. This is a
            # state-only request and remains valid for a runtime read phase.
            pass
        for label, names in (("sensor", sensors), ("body", bodies), ("site", sites)):
            if any(not isinstance(name, str) or not name for name in names):
                raise TypeError(f"Scene tensor read {label} names must be non-empty strings")
            if len(set(names)) != len(names):
                raise ValueError(f"Scene tensor read {label} names must be unique: {names}")
        if bodies and not fields:
            raise ValueError("Scene tensor read body_fields cannot be empty when bodies are set")
        unknown = [field for field in fields if field not in _TENSOR_BODY_FIELDS]
        if unknown:
            raise ValueError(
                f"Scene tensor read body_fields are unknown: {unknown}; "
                f"expected={sorted(_TENSOR_BODY_FIELDS)}"
            )
        if len(set(fields)) != len(fields):
            raise ValueError(f"Scene tensor read body_fields must be unique: {fields}")
        object.__setattr__(self, "sensor_names", sensors)
        object.__setattr__(self, "body_names", bodies)
        object.__setattr__(self, "body_fields", fields)
        object.__setattr__(self, "site_names", sites)


@dataclass(frozen=True)
class SceneBodyPairContactReadSpec:
    """Declare one entity's ordered batched body-pair contact reads.

    Names are public backend sensor names because UniSim owns the body-pair
    contract and its aggregation semantics. The entity records ownership only;
    names are not translated to EntityCfg body selectors.
    """

    entity: str
    sensor_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not self.entity:
            raise TypeError("Scene body-pair contact read entity must be a non-empty string")
        if isinstance(self.sensor_names, (str, bytes)):
            raise TypeError("Scene body-pair contact sensor_names must be a sequence of strings")
        names = tuple(self.sensor_names)
        if not names:
            raise ValueError("Scene body-pair contact sensor_names cannot be empty")
        if any(not isinstance(name, str) or not name for name in names):
            raise TypeError("Scene body-pair contact sensor_names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError(f"Scene body-pair contact sensor_names must be unique: {names}")
        object.__setattr__(self, "sensor_names", names)


@dataclass(frozen=True)
class _SitePhaseLayout:
    """One entity's site rows resolved against the compiled phase packet."""

    frames: EntitySiteFrames
    parents: tuple[str, ...]
    rows: torch.Tensor
    axis_rows: Mapping[str, torch.Tensor] | None
    static: torch.Tensor | None


def _site_state_from_parent_bodies(
    parent_fields: Mapping[str, torch.Tensor],
    *,
    rows: torch.Tensor,
    pos: torch.Tensor,
    quat: torch.Tensor,
    static: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Rigidly transfer owning-body link state to each site origin.

    Tracked body velocity is the world-frame velocity of the link origin, so
    ``v_site = v_body + w x (p_site - p_body)`` is exact. Static sites keep
    their constant world frame and zero velocity.
    """
    body_pos = parent_fields["pos_w"].index_select(1, rows)
    body_quat = parent_fields["quat_w"].index_select(1, rows)
    offset = quat_apply(body_quat, pos)
    state = {
        "pos_w": body_pos + offset,
        "quat_w": quat_mul(body_quat, quat),
        "lin_vel_w": parent_fields["lin_vel_w"].index_select(1, rows)
        + torch.cross(parent_fields["ang_vel_w"].index_select(1, rows), offset, dim=-1),
        "ang_vel_w": parent_fields["ang_vel_w"].index_select(1, rows),
    }
    if static is None:
        return state
    dynamic = ~static
    return {
        "pos_w": torch.where(dynamic, state["pos_w"], pos),
        "quat_w": torch.where(dynamic, state["quat_w"], quat),
        "lin_vel_w": torch.where(dynamic, state["lin_vel_w"], 0.0),
        "ang_vel_w": torch.where(dynamic, state["ang_vel_w"], 0.0),
    }


class _ObservedPacket(Mapping[str, torch.Tensor]):
    def __init__(
        self,
        values: Mapping[str, torch.Tensor],
        on_read: Callable[[str, torch.Tensor], None],
    ) -> None:
        self._values = values
        self._on_read = on_read

    def __getitem__(self, name: str) -> torch.Tensor:
        value = self._values[name]
        self._on_read(name, value)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


_CAPTURE_ADDRESS_REPLAY_CHECKS = 8


class SceneTensorReadPlan:
    """Phase-scoped packed tensor reads for one ``EntityScene``.

    The plan is the Manager read boundary. A phase calls ``refresh()`` (or
    ``refresh_selected()`` after a mask reset) once and then slices entity
    views from the resulting packet. Host-bridge execution therefore performs
    one packed H2D transfer per read phase regardless of the number of terms,
    entities, sensors, or bodies.
    """

    def __init__(
        self,
        *,
        scene: "EntityScene",
        device: torch.device,
        entities: Mapping[str, "Entity"],
        sensor_names: Mapping[str, tuple[str, ...]],
        body_names: Mapping[str, tuple[str, ...]],
        body_fields: Mapping[str, tuple[str, ...]],
        packet_names: tuple[str, ...],
        packet_sensor_owners: Mapping[str, str],
        packet_body_axes: Mapping[str, tuple[str, ...]],
        packet_body_blocks: bool,
        host_plan: HostBridgeTransferPlan | None,
        body_pair_contact_names: Mapping[str, tuple[str, ...]],
        body_pair_contact_batches: Mapping[str, BodyPairContactBatch] | None = None,
        site_names: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self._scene = scene
        self._device = torch.device(device)
        self._entities = MappingProxyType(dict(entities))
        self._sensor_names = MappingProxyType(dict(sensor_names))
        self._body_names = MappingProxyType(dict(body_names))
        self._body_fields = MappingProxyType(dict(body_fields))
        self._host_plan_value = host_plan
        self._packet_names = packet_names
        self._packet_body_axes = MappingProxyType(dict(packet_body_axes))
        self._packet_body_blocks = packet_body_blocks
        self._site_names = MappingProxyType(
            {name: names for name, names in (site_names or {}).items() if names}
        )
        self._site_layouts = {
            entity_name: self._compile_site_layout(
                entity_name, names, packet_body_blocks=packet_body_blocks
            )
            for entity_name, names in self._site_names.items()
        }
        owners = dict(packet_sensor_owners)
        if not packet_body_blocks:
            for entity_name, body_names_value in self._body_names.items():
                for body_name in body_names_value:
                    for field, prefix in _TENSOR_BODY_SENSOR_FIELDS:
                        if field not in self._body_fields[entity_name]:
                            continue
                        name = prefix + body_name
                        owners.setdefault(name, entity_name)
            for entity_name, layout in self._site_layouts.items():
                for body_name in layout.parents:
                    for prefix in _TRACKED_BODY_SENSOR_PREFIXES.values():
                        owners.setdefault(prefix + body_name, entity_name)
        self._packet_sensor_owners = MappingProxyType(owners)
        self._aggregate_body_views: dict[str, EntityTensorBodyStateView] = {}
        self._joint_column_indices: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._packet_body_index_cache: dict[
            tuple[str, tuple[str, ...], tuple[str, ...]], torch.Tensor
        ] = {}
        self._packet: Mapping[str, torch.Tensor] = MappingProxyType({})
        self._body_packet_buffers: dict[str, torch.Tensor] = {}
        self._body_packet_sources: dict[str, torch.Tensor] = {}
        self._body_pair_contact_names = MappingProxyType(dict(body_pair_contact_names))
        self._body_pair_contact_batches: dict[str, BodyPairContactBatch] = dict(
            body_pair_contact_batches or {}
        )
        self._contact_reads_ready = False
        self._refreshed = False
        self._closed = False
        self._active_graph_capture: ExternalGraphCapture | None = None
        self._capture_read_addresses: dict[str, tuple[int, Callable[[], torch.Tensor | None]]] = {}
        self._capture_address_checks = 0
        self._capture_address_check_pending = False
        self._capture_addresses_validated = False
        self._stable_body_sources = False

    def bind_graph_capture(self, capture: ExternalGraphCapture | None) -> None:
        """Bind an autoreset capture and record its packet and site-carrier reads."""
        if capture is None:
            self._active_graph_capture = None
            self._packet = MappingProxyType(dict(self._packet))
            return
        self._require_not_closed()
        self._active_graph_capture = capture
        self._aggregate_body_views.clear()
        self._capture_read_addresses.clear()
        self._capture_address_checks = 0
        self._capture_address_check_pending = False
        self._packet = _ObservedPacket(self._packet, self._record_capture_packet_read)

    def validate_capture_read_addresses(self) -> None:
        """Require stable device-resident sensor and body source storage before capture."""
        self._require_not_closed()
        if (
            self._capture_addresses_validated
            or self._host_plan_value is not None
            or not (self._packet_sensor_owners or self._packet_body_axes)
        ):
            return
        # From here on the plan reads body blocks the way a capture needs (see
        # ``_read_packet``), so the probe below validates the storage a capture
        # will actually read. This also runs for a plan the owner installs on
        # the scene after construction: the env calls it before the first capture.
        self._stable_body_sources = True
        was_ready = self._refreshed
        try:
            self.refresh()
            addresses = {name: self._packet[name].data_ptr() for name in self._packet_sensor_owners}
            body_addresses = {
                name: value.data_ptr() for name, value in self._body_packet_sources.items()
            }
            self.refresh()
            for name, captured in body_addresses.items():
                current = self._body_packet_sources[name].data_ptr()
                if current != captured:
                    raise GraphCaptureError(
                        f"backend '{self._scene._backend.backend_type}' body source '{name}' "
                        "does not have stable tensor storage across read-plan refreshes "
                        f"(0x{captured:x} != 0x{current:x}); the read plan cannot prove "
                        "its captured inputs are stable"
                    )
            for name, captured in addresses.items():
                current = self._packet[name].data_ptr()
                if current != captured:
                    raise GraphCaptureError(
                        f"backend '{self._scene._backend.backend_type}' sensor '{name}' "
                        "does not have stable tensor storage across read-plan refreshes "
                        f"(0x{captured:x} != 0x{current:x}); it cannot participate in "
                        "autoreset graph capture"
                    )
        finally:
            self.invalidate()
            # Leave the plan as the caller found it. Before the first capture the
            # step is mid-flight and the packet may already have been read.
            if was_ready:
                self.refresh()
        self._capture_addresses_validated = True

    @property
    def scene(self) -> "EntityScene":
        return self._scene

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def entities(self) -> Mapping[str, "Entity"]:
        return self._entities

    @property
    def sensor_names(self) -> Mapping[str, tuple[str, ...]]:
        return self._sensor_names

    @property
    def body_names(self) -> Mapping[str, tuple[str, ...]]:
        return self._body_names

    @property
    def body_fields(self) -> Mapping[str, tuple[str, ...]]:
        """Return the semantic body blocks compiled for each entity."""
        return self._body_fields

    @property
    def packet_body_blocks(self) -> bool:
        """Return whether the backend publishes native packed body blocks."""
        return self._packet_body_blocks

    @property
    def host_plan(self) -> HostBridgeTransferPlan | None:
        return self._host_plan_value

    @property
    def ready(self) -> bool:
        """Return whether the current packet is available to phase readers."""
        return self._refreshed and not self._closed

    @property
    def packet_names(self) -> tuple[str, ...]:
        """Return the immutable backend sensor names compiled into this plan."""
        return self._packet_names

    @property
    def body_pair_contact_names(self) -> Mapping[str, tuple[str, ...]]:
        """Return each entity's immutable ordered body-pair contact request."""
        return self._body_pair_contact_names

    @property
    def site_names(self) -> Mapping[str, tuple[str, ...]]:
        """Return the immutable site order compiled for each entity."""
        return self._site_names

    def _compile_site_layout(
        self, entity_name: str, names: tuple[str, ...], *, packet_body_blocks: bool
    ) -> _SitePhaseLayout:
        owner = self._entities[entity_name]
        frames = owner.data.site_frames(self._device)
        if frames.site_names != names:
            raise ValueError(
                f"Entity '{entity_name}' site frames {frames.site_names} do not match the "
                f"compiled site request {names}"
            )
        # From here on a read phase, not the cold construction probe, owns the
        # published values.
        owner.data._arm_site_state()
        static = [bool(value) for value in frames.static.tolist()]
        parents = tuple(
            dict.fromkeys(
                body_name
                for body_name, is_static in zip(frames.body_names, static, strict=True)
                if not is_static
            )
        )
        axis_rows = None
        if parents and packet_body_blocks:
            qualified = [_packet_body_name(entity_name, name) for name in parents]
            axis_rows = {}
            for field in _TENSOR_BODY_FIELD_ORDER:
                axis = self._packet_body_axes[_TENSOR_BODY_PACKET_FIELDS[field]]
                positions = {name: index for index, name in enumerate(axis)}
                missing = [name for name in qualified if name not in positions]
                if missing:
                    raise ValueError(
                        f"Entity '{entity_name}' site owning bodies {missing} were not compiled "
                        f"into the packed {field} read; compiled={list(axis)}"
                    )
                axis_rows[field] = torch.tensor(
                    [positions[name] for name in qualified],
                    dtype=torch.int64,
                    device=self._device,
                )
        return _SitePhaseLayout(
            frames=frames,
            parents=parents,
            rows=torch.tensor(
                [
                    0 if is_static else parents.index(body_name)
                    for body_name, is_static in zip(frames.body_names, static, strict=True)
                ],
                dtype=torch.int64,
                device=self._device,
            ),
            axis_rows=axis_rows,
            static=frames.static.unsqueeze(1) if any(static) else None,
        )

    def _current_packet_value(self, name: str) -> torch.Tensor | None:
        return self._packet.get(name)

    def _current_body_packet_source(self, name: str) -> torch.Tensor | None:
        return self._body_packet_sources.get(name)

    def _current_site_value(self, owner: "Entity", field: str) -> torch.Tensor:
        return getattr(owner.data._site_carrier_view(), field)

    def _record_capture_packet_read(self, name: str, value: torch.Tensor) -> None:
        self._record_capture_read(
            f"packet:{name}", value, partial(self._current_packet_value, name)
        )

    def _record_capture_read(
        self,
        name: str,
        value: torch.Tensor,
        current: Callable[[], torch.Tensor | None],
    ) -> None:
        capture = self._active_graph_capture
        if capture is None:
            return
        address = value.data_ptr()
        previous = self._capture_read_addresses.get(name)
        if previous is not None:
            if previous[0] != address:
                raise GraphCaptureError(
                    f"autoreset graph capture read '{name}' changed tensor storage "
                    f"from 0x{previous[0]:x} to 0x{address:x} during capture"
                )
            return
        self._capture_read_addresses[name] = (address, current)
        if len(self._capture_read_addresses) == 1:
            capture.record_replay_guard("scene.tensor_read_addresses", self._capture_address_guard)

    def _capture_address_guard(self) -> str | None:
        check = (
            self._capture_address_check_pending
            or self._capture_address_checks < _CAPTURE_ADDRESS_REPLAY_CHECKS
        )
        self._capture_address_check_pending = False
        if not check:
            return None
        self._capture_address_checks += 1
        for name, (captured, current) in self._capture_read_addresses.items():
            value = current()
            if value is None:
                return f"captured read '{name}' has no published tensor"
            address = value.data_ptr()
            if address != captured:
                return (
                    f"captured read '{name}' changed tensor storage from 0x{captured:x} "
                    f"to 0x{address:x}; backend '{self._scene._backend.backend_type}' "
                    "must keep captured read addresses stable"
                )
        return None

    def site_tensor_view(
        self, entity: "str | Entity", site_names: Sequence[str] | None = None
    ) -> EntityTensorSiteStateView:
        """Return entity-ordered world-frame site state from the phase packet.

        ``site_names`` selects a subset of the compiled site order; ``None``
        returns every compiled site. The tensors are stable phase carriers and
        are valid until the next phase refresh, invalidation, or close. An
        entity without compiled sites returns empty ``(num_envs, 0, ...)``.
        """
        self._require_open()
        owner = self._require_entity(entity)
        compiled = self._site_names.get(owner.name, ())
        if site_names is None:
            requested = compiled
        else:
            if isinstance(site_names, (str, bytes)):
                raise TypeError(
                    f"Entity '{owner.name}' tensor site names must be a sequence of strings"
                )
            requested = tuple(site_names)
            if any(not isinstance(name, str) or not name for name in requested):
                raise TypeError(
                    f"Entity '{owner.name}' tensor site names must be non-empty strings"
                )
            if len(set(requested)) != len(requested):
                raise ValueError(
                    f"Entity '{owner.name}' tensor site names must be unique: {requested}"
                )
            missing = [name for name in requested if name not in set(compiled)]
            if missing:
                raise ValueError(
                    f"Entity '{owner.name}' tensor sites {missing} were not compiled into "
                    f"the packed read; compiled={list(compiled)}"
                )
        if owner.name not in self._site_layouts:
            empty = {
                field: torch.empty(
                    (self._scene._backend.num_envs, 0, width),
                    dtype=torch.float32,
                    device=self._device,
                )
                for field, width in _TENSOR_SITE_FIELD_WIDTHS.items()
            }
            return EntityTensorSiteStateView(site_names=(), **empty)
        published = owner.data._site_carrier_view()
        for field in _TENSOR_SITE_FIELD_WIDTHS:
            self._record_capture_read(
                f"site:{owner.name}.{field}",
                getattr(published, field),
                partial(self._current_site_value, owner, field),
            )
        if requested == published.site_names:
            return published
        columns = torch.tensor(
            [published.site_names.index(name) for name in requested],
            dtype=torch.int64,
            device=self._device,
        )
        return EntityTensorSiteStateView(
            site_names=requested,
            pos_w=published.pos_w.index_select(1, columns),
            quat_w=published.quat_w.index_select(1, columns),
            lin_vel_w=published.lin_vel_w.index_select(1, columns),
            ang_vel_w=published.ang_vel_w.index_select(1, columns),
        )

    def _site_parent_fields(self, layout: _SitePhaseLayout) -> dict[str, torch.Tensor]:
        """Gather the owning bodies' four link-state blocks from the phase packet."""
        if self._packet_body_blocks:
            fields: dict[str, torch.Tensor] = {}
            for field in _TENSOR_BODY_FIELD_ORDER:
                packet_name = _TENSOR_BODY_PACKET_FIELDS[field]
                axis = self._packet_body_axes[packet_name]
                block = self._packet[packet_name].unflatten(
                    1, (len(axis), _TENSOR_SENSOR_WIDTHS[field])
                )
                if layout.axis_rows is None:
                    raise RuntimeError("Packed site body rows were not compiled")
                fields[field] = block.index_select(1, layout.axis_rows[field])
            return fields
        return {
            field: torch.stack([self._packet[prefix + name] for name in layout.parents], dim=1)
            for field, prefix in _TENSOR_BODY_SENSOR_FIELDS
        }

    def _publish_site_states(self) -> None:
        """Write each compiled entity's site state into its stable phase carrier.

        The carrier is allocated once by the entity and written in place, so
        graph capture records fixed addresses exactly like the device-resident
        body blocks.
        """
        num_envs = self._scene._backend.num_envs
        for entity_name, layout in self._site_layouts.items():
            frames = layout.frames
            if layout.parents:
                state = _site_state_from_parent_bodies(
                    self._site_parent_fields(layout),
                    rows=layout.rows,
                    pos=frames.pos,
                    quat=frames.quat,
                    static=layout.static,
                )
            else:
                state = {
                    "pos_w": frames.pos.unsqueeze(0).expand(num_envs, -1, -1),
                    "quat_w": frames.quat.unsqueeze(0).expand(num_envs, -1, -1),
                    "lin_vel_w": torch.zeros(
                        (num_envs, len(frames.site_names), 3), device=self._device
                    ),
                    "ang_vel_w": torch.zeros(
                        (num_envs, len(frames.site_names), 3), device=self._device
                    ),
                }
            data = self._entities[entity_name].data
            carrier = data._site_carrier_view()
            for field in _TENSOR_SITE_FIELD_WIDTHS:
                getattr(carrier, field).copy_(state[field])
            data._publish_site_state()

    def body_pose_view(
        self, entity: "str | Entity", body_names: Sequence[str] | None = None
    ) -> SceneTensorPoseView:
        """Return a full-batch body pose view backed by this phase packet.
        The tensors are persistent packed views in the requested body order.
        They are valid until the next phase refresh, invalidation, or close.
        """
        self._require_open()
        owner = self._require_entity(entity)
        requested = self._compiled_body_request(owner, body_names)
        fields = self._packet_body_fields(
            owner,
            requested,
            required_fields=_TENSOR_POSE_BODY_FIELDS,
            capability="body pose tensor read",
        )
        return SceneTensorPoseView(
            body_names=requested,
            pos_w=fields["pos_w"],
            quat_w=fields["quat_w"],
        )

    def packet_body_axis(self, packet_field: str) -> tuple[str, ...]:
        """Return immutable aggregate body identity for one packed body field."""
        try:
            return self._packet_body_axes[packet_field]
        except KeyError as exc:
            raise KeyError(
                f"Scene tensor body field '{packet_field}' was not compiled into the "
                f"packed read; compiled={list(self._packet_body_axes)}"
            ) from exc

    def refresh(self) -> None:
        """Publish one full-batch packet for the current read phase."""
        self._require_not_closed()
        self._contact_reads_ready = False
        self._refresh_body_pair_contacts()
        if self._host_plan_value is not None:
            if self._packet_body_blocks:

                def reader() -> dict[str, torch.Tensor]:
                    return self._read_host_body_blocks(selected=False)

            else:
                reader = cast(
                    Callable[[], dict[str, torch.Tensor]],
                    self._host_plan_value.read_state_sensors,
                )
            packet = self._read_packet(reader)
        else:
            packet = self._read_device_resident_packet()
        self._publish_packet(packet)
        self._contact_reads_ready = True

    def refresh_selected(self) -> None:
        """Publish the post-selected-reset packet for the current read phase.

        Host bridges use the backend's selected-row boundary so reset rebuild
        does not trigger a second full read. Device-resident backends refresh
        their stable public views through the same normal read path.
        """
        self._require_not_closed()
        self._contact_reads_ready = False
        self._refresh_body_pair_contacts()
        if self._host_plan_value is not None:
            if self._packet_body_blocks:

                def reader() -> dict[str, torch.Tensor]:
                    return self._read_host_body_blocks(selected=True)

            else:
                reader = cast(
                    Callable[[], dict[str, torch.Tensor]],
                    self._host_plan_value.read_selected_state_sensors,
                )
            packet = self._read_packet(reader)
        else:
            packet = self._read_device_resident_packet()
        self._publish_packet(packet)
        self._contact_reads_ready = True

    def _read_device_resident_packet(self) -> dict[str, torch.Tensor]:
        """Publish one authoritative device-resident packet for this phase.

        Some device-resident backends materialize derived sensors into
        adapter-owned outputs when their public ``get_sensor_view`` boundary is
        crossed. Those outputs are stable storage, but they are not necessarily
        aliases of native physics state. Refresh every compiled sensor name so
        post-step and post-reset packets cannot republish stale projections.
        """
        return self._read_packet(None)

    def _read_host_body_blocks(self, *, selected: bool) -> dict[str, torch.Tensor]:
        """Expose packed body blocks as views of the single host-bridge packet."""
        host_plan = self._host_plan_value
        assert host_plan is not None
        source = (
            host_plan.read_selected_state_sensors() if selected else host_plan.read_state_sensors()
        )
        packet = dict(source)
        poses = host_plan.get_body_pose_views()
        for field in _TENSOR_POSE_BODY_FIELDS:
            packet_name = _TENSOR_BODY_PACKET_FIELDS[field]
            value = getattr(poses, field)
            if value is not None:
                packet[packet_name] = value.reshape(value.shape[0], -1)
        return packet

    def invalidate(self) -> None:
        """Drop phase values after an in-phase simulation mutation."""
        self._require_not_closed()
        self._packet = MappingProxyType({})
        self._contact_reads_ready = False
        self._refreshed = False
        for entity_name in self._site_layouts:
            self._entities[entity_name].data._invalidate_site_state()

    def body_pair_contact_view(
        self, entity: "str | Entity", names: Sequence[str]
    ) -> BodyPairContactBatch:
        """Return a validated entity-owned batched body-pair contact view.

        Access never refreshes or binds. :meth:`refresh` owns the only hot
        publication boundary, so a term cannot accidentally make “read the first
        sensor” part of the Manager lifecycle.
        """
        self._require_not_closed()
        name = entity if isinstance(entity, str) else entity.name
        try:
            owner = self._entities[name]
        except KeyError as exc:
            raise KeyError(
                f"Scene tensor read entity '{name}' was not compiled into this plan; "
                f"compiled={list(self._entities)}"
            ) from exc
        if isinstance(names, (str, bytes)):
            raise TypeError(
                f"Entity '{owner.name}' body-pair contact names must be a sequence of strings"
            )
        requested = tuple(names)
        compiled = self._body_pair_contact_names.get(owner.name, ())
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("body-pair contact view names must be non-empty and unique")
        if any(name not in compiled for name in requested):
            raise ValueError(
                f"Entity '{owner.name}' body-pair contacts {requested} were not compiled "
                f"into this plan; compiled={list(compiled)}"
            )
        if not self._contact_reads_ready:
            raise RuntimeError(
                "Scene body-pair contact reads must be refreshed before the read phase"
            )
        batch = self._body_pair_contact_batches[owner.name]
        self._validate_body_pair_contact_batch(owner.name, compiled, batch)
        if requested == compiled:
            return batch
        columns = torch.tensor(
            tuple(compiled.index(name) for name in requested),
            dtype=torch.long,
            device=batch.active.device,
        )
        return BodyPairContactBatch(
            sensor_names=requested,
            active=batch.active.index_select(1, columns),
            count=batch.count.index_select(1, columns),
            position_w=batch.position_w.index_select(1, columns),
            force_w=batch.force_w.index_select(1, columns),
        )

    def body_pair_contact_device(self, entity: "str | Entity") -> torch.device:
        """Return the bound contact batch device without reading its current values."""
        self._require_not_closed()
        name = entity if isinstance(entity, str) else entity.name
        try:
            owner = self._entities[name]
        except KeyError as exc:
            raise KeyError(
                f"Scene tensor read entity '{name}' was not compiled into this plan; "
                f"compiled={list(self._entities)}"
            ) from exc
        if not self._body_pair_contact_names.get(owner.name):
            raise KeyError(f"Entity '{owner.name}' has no compiled body-pair contact reads")
        try:
            batch = self._body_pair_contact_batches[owner.name]
        except KeyError as exc:
            raise RuntimeError(
                f"Entity '{owner.name}' body-pair contact views were not bound"
            ) from exc
        return batch.active.device

    def joint_tensor_view(self, entity: "str | Entity") -> EntityTensorStateView:
        """Return one entity's validated joint state from the phase packet."""
        owner = self._require_entity(entity)
        names = owner._joint_names
        if names is None:
            raise owner._capability_error(
                "scene joint tensor state", "joint_names were not declared in EntityCfg"
            )
        columns = self._joint_columns(owner)

        result: dict[str, torch.Tensor] = {}
        expected_width = len(names)
        for field, state_field, columns in (
            ("joint_pos", "qpos", columns[0]),
            ("joint_vel", "qvel", columns[1]),
        ):
            raw = self._packet[state_field]
            expected_shape = (self._scene._backend.num_envs, expected_width)
            if raw.ndim != 2 or raw.shape[0] != expected_shape[0]:
                raise ValueError(
                    f"Entity '{owner.name}' tensor {field} view on backend "
                    f"'{owner._backend_type}' has shape {tuple(raw.shape)}; expected "
                    f"{expected_shape} after entity column selection"
                )
            selected = raw.index_select(1, columns)
            if tuple(selected.shape) != expected_shape:
                raise ValueError(
                    f"Entity '{owner.name}' tensor {field} selected shape "
                    f"{tuple(selected.shape)} does not match {expected_shape}"
                )
            result[field] = selected
        return EntityTensorStateView(**result)

    def _joint_columns(self, owner: "Entity") -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._joint_column_indices.get(owner.name)
        if cached is not None:
            return cached
        names = owner._joint_names
        assert names is not None
        try:
            qpos_ids = (
                owner._reset_joint_qpos_ids
                if owner._reset_joint_qpos_ids is not None
                else self._scene._backend.get_joint_state_qpos_indices(names)
            )
            qvel_ids = self._scene._backend.get_joint_state_qvel_indices(names)
        except (AttributeError, NotImplementedError) as exc:
            raise owner._capability_error("scene joint tensor state layout", str(exc)) from exc
        expected = (len(names),)
        if qpos_ids.shape != expected or qvel_ids.shape != expected:
            raise ValueError(
                f"Entity '{owner.name}' scene tensor joint-state layout on backend "
                f"'{owner._backend_type}' returned shapes {qpos_ids.shape} and "
                f"{qvel_ids.shape}; expected {expected}"
            )
        if np.any(qpos_ids < 0) or np.any(qvel_ids < 0):
            raise ValueError(
                f"Entity '{owner.name}' scene tensor joint-state layout contains negative columns"
            )
        indices = (
            torch.as_tensor(np.asarray(qpos_ids, dtype=np.int64), device=self._device),
            torch.as_tensor(np.asarray(qvel_ids, dtype=np.int64), device=self._device),
        )
        packet_qpos = self._packet.get("qpos")
        packet_qvel = self._packet.get("qvel")
        packet_qpos_width = None if packet_qpos is None else int(packet_qpos.shape[1])
        packet_qvel_width = None if packet_qvel is None else int(packet_qvel.shape[1])
        for field, field_ids, packet_width in (
            ("qpos", qpos_ids, packet_qpos_width),
            ("qvel", qvel_ids, packet_qvel_width),
        ):
            if packet_width is not None and int(np.max(field_ids)) >= packet_width:
                raise ValueError(
                    f"Entity '{owner.name}' scene tensor joint-state {field} columns "
                    f"exceed backend width {packet_width}"
                )
        self._joint_column_indices[owner.name] = indices
        return indices

    def sensor_tensor_views(
        self, entity: "str | Entity", names: Sequence[str]
    ) -> EntityTensorSensorViews:
        """Return explicit named sensors from the phase packet."""
        owner = self._require_entity(entity)
        if isinstance(names, (str, bytes)):
            raise TypeError(
                f"Entity '{owner.name}' scene tensor sensor names must be a sequence of strings"
            )
        sensor_names = tuple(names)
        if not sensor_names:
            raise ValueError(f"Entity '{owner.name}' scene tensor sensor request is empty")
        if any(not isinstance(name, str) or not name for name in sensor_names):
            raise TypeError(
                f"Entity '{owner.name}' scene tensor sensor names must be non-empty strings"
            )
        if len(set(sensor_names)) != len(sensor_names):
            raise ValueError(
                f"Entity '{owner.name}' scene tensor sensor names must be unique: {sensor_names}"
            )
        missing = [name for name in sensor_names if name not in self._packet]
        if missing:
            raise ValueError(
                f"Entity '{owner.name}' scene tensor sensors {missing} were not compiled "
                f"into the packed read; compiled={list(self._packet_names)}"
            )
        values = {
            name: Entity._validate_tensor_sensor(
                self._packet[name],
                entity_name=owner.name,
                backend_type=owner._backend_type,
                sensor_name=name,
                expected_width=None,
                num_envs=self._scene._backend.num_envs,
                device=self._device,
                finite=False,
            )
            for name in sensor_names
        }
        return EntityTensorSensorViews(names=sensor_names, values=values)

    def body_tensor_view(
        self, entity: "str | Entity", body_names: Sequence[str] | None = None
    ) -> EntityTensorBodyStateView:
        """Return entity-local body state from canonical phase sensors."""
        self._require_open()
        owner = self._require_entity(entity)
        requested = self._compiled_body_request(owner, body_names)
        missing = [name for name in requested if name not in set(self._body_names[owner.name])]
        if missing:
            raise ValueError(
                f"Entity '{owner.name}' scene tensor bodies {missing} were not compiled "
                f"into the packed read; compiled={list(self._body_names[owner.name])}"
            )

        aggregate = self._aggregate_body_views.get(owner.name)
        if aggregate is not None and aggregate.body_names == requested:
            return aggregate

        compiled_fields = self._body_fields[owner.name]
        packet_fields_available = all(
            _TENSOR_BODY_PACKET_FIELDS[field] in self._packet for field in compiled_fields
        )
        if packet_fields_available:
            fields = self._packet_body_fields(
                owner,
                requested,
                required_fields=compiled_fields,
                capability="aggregate body tensor read",
            )
            view = EntityTensorBodyStateView(
                body_names=requested,
                pos_w=fields.get("pos_w"),
                quat_w=fields.get("quat_w"),
                lin_vel_w=fields.get("lin_vel_w"),
                ang_vel_w=fields.get("ang_vel_w"),
            )
            if requested == self._body_names[owner.name]:
                self._aggregate_body_views[owner.name] = view
            return view
        capabilities = self._scene._backend.get_tensor_capabilities()
        if getattr(capabilities, "tracked_body_views", False) and set(compiled_fields) == set(
            _TENSOR_BODY_FIELDS
        ):
            try:
                # A single requested body needs no four-block column projection;
                # the per-body canonical sensors are already the exact packed
                # layout for that body. Use them directly to avoid four extra
                # gathers on hot termination/reward checks.
                if len(requested) == 1 and all(
                    prefix + requested[0] in self._packet
                    for prefix, _ in _TENSOR_BODY_SENSOR_FIELDS
                ):
                    single_fields = {
                        field: self._packet[prefix + requested[0]]
                        for field, prefix in _TENSOR_BODY_SENSOR_FIELDS
                    }
                    return EntityTensorBodyStateView(
                        body_names=requested,
                        pos_w=single_fields["pos_w"].unsqueeze(1),
                        quat_w=single_fields["quat_w"].unsqueeze(1),
                        lin_vel_w=single_fields["lin_vel_w"].unsqueeze(1),
                        ang_vel_w=single_fields["ang_vel_w"].unsqueeze(1),
                    )
                backend_views = self._scene._backend.get_tracked_body_views(
                    requested, device=self._device
                )
            except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
                raise type(exc)(
                    f"Manager scene aggregate body tensor read on backend "
                    f"'{self._scene._backend.backend_type}': {exc}"
                ) from exc
            view = self._validated_aggregate_body_view(owner, backend_views)
            self._aggregate_body_views[owner.name] = view
            return view

        stacked_fields: dict[str, torch.Tensor] = {}
        for field in compiled_fields:
            prefix = _TRACKED_BODY_SENSOR_PREFIXES[field]
            stacked = [
                Entity._validate_tensor_sensor(
                    self._packet[prefix + body_name],
                    entity_name=owner.name,
                    backend_type=owner._backend_type,
                    sensor_name=prefix + body_name,
                    expected_width=_TENSOR_SENSOR_WIDTHS[field],
                    num_envs=self._scene._backend.num_envs,
                    device=self._device,
                    finite=False,
                )
                for body_name in requested
            ]
            stacked_fields[field] = torch.stack(stacked, dim=1)
        return EntityTensorBodyStateView(
            body_names=requested,
            pos_w=stacked_fields["pos_w"],
            quat_w=stacked_fields["quat_w"],
            lin_vel_w=stacked_fields["lin_vel_w"],
            ang_vel_w=stacked_fields["ang_vel_w"],
        )

    def _compiled_body_request(
        self, owner: "Entity", body_names: Sequence[str] | None
    ) -> tuple[str, ...]:
        if owner._body_names is None:
            raise owner._capability_error(
                "scene body tensor state", "body_names were not declared in EntityCfg"
            )
        return self._scene._normalize_tensor_body_request(
            owner, tuple(body_names) if body_names is not None else owner._body_names
        )

    def _packet_body_fields(
        self,
        owner: "Entity",
        requested: tuple[str, ...],
        *,
        required_fields: tuple[str, ...],
        capability: str,
    ) -> dict[str, torch.Tensor]:
        fields: dict[str, torch.Tensor] = {}
        missing: list[str] = []
        compiled_fields = self._body_fields[owner.name]
        for field in required_fields:
            if field not in compiled_fields:
                missing.append(field)
        if missing:
            raise ValueError(
                f"Entity '{owner.name}' {capability} fields {missing} were not compiled "
                f"into the packed read; compiled={list(compiled_fields)}"
            )
        compiled_bodies = self._body_names[owner.name]
        if not self._packet_body_blocks:
            canonical_fields: dict[str, torch.Tensor] = {}
            for field, prefix in _TENSOR_BODY_SENSOR_FIELDS:
                if field not in required_fields:
                    continue
                values = tuple(self._packet.get(prefix + name) for name in requested)
                if any(value is None for value in values):
                    missing.append(field)
                    continue
                canonical_fields[field] = torch.stack(
                    tuple(value for value in values if value is not None), dim=1
                )
            if missing:
                raise ValueError(
                    f"Entity '{owner.name}' {capability} fields {missing} were not compiled "
                    f"into the packed read; compiled={list(compiled_fields)}"
                )
            return canonical_fields
        for field in required_fields:
            packet_name = _TENSOR_BODY_PACKET_FIELDS[field]
            raw = self._packet.get(packet_name)
            if raw is None:
                missing.append(field)
                continue
            axis = self._packet_body_axes.get(packet_name, ())
            if not axis:
                missing.append(field)
                continue
            width = _TENSOR_PACKET_FIELD_WIDTHS[packet_name]
            expected = (self._scene._backend.num_envs, len(axis) * width)
            if tuple(raw.shape) != expected:
                raise ValueError(
                    f"Entity '{owner.name}' {capability} field '{field}' has shape "
                    f"{tuple(raw.shape)}; expected {expected}"
                )
            if raw.dtype != torch.float32 or raw.device != self._device:
                raise TypeError(
                    f"Entity '{owner.name}' {capability} field '{field}' must be float32 "
                    f"on {self._device}; got {raw.dtype} on {raw.device}"
                )
            # ``unflatten`` preserves a view for row-strided packet slices.
            # ``reshape`` would silently materialize a contiguous copy when the
            # backend publishes one packed body block beside unrelated columns.
            value = raw.unflatten(1, (len(axis), width))
            if self._host_plan_value is not None:
                owner_axis = compiled_bodies
                requested_axis = requested
            else:
                owner_axis = tuple(_packet_body_name(owner.name, name) for name in compiled_bodies)
                requested_axis = tuple(_packet_body_name(owner.name, name) for name in requested)
            if requested_axis != owner_axis or owner_axis != axis:
                rows = self._packet_body_indices(requested_axis, axis)
                value = value.index_select(1, rows)
            fields[field] = value
        if missing:
            raise ValueError(
                f"Entity '{owner.name}' {capability} fields {missing} were not compiled "
                f"into the packed read; compiled={list(self._body_fields.get(owner.name, ()))}"
            )
        return fields

    def _packet_body_indices(
        self, requested: tuple[str, ...], compiled: tuple[str, ...]
    ) -> torch.Tensor:
        # Cache key includes `requested`: two entities may request different
        # subsets of the same aggregate body axis (e.g. robot vs mocap obstacle
        # bodies), and a key on `compiled` alone would return the first entity's
        # row indices for the second.
        key = ("body", tuple(requested), compiled)
        cached = self._packet_body_index_cache.get(key)
        if cached is not None:
            return cached
        positions = {name: index for index, name in enumerate(compiled)}
        value = torch.tensor(
            [positions[name] for name in requested],
            dtype=torch.int64,
            device=self._device,
        )
        self._packet_body_index_cache[key] = value
        return value

    def _validated_aggregate_body_view(
        self, owner: "Entity", views: Any
    ) -> EntityTensorBodyStateView:
        num_envs = self._scene._backend.num_envs
        fields: dict[str, torch.Tensor] = {}
        for field, width in _TENSOR_SENSOR_WIDTHS.items():
            value = views.__getattribute__(field)
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Entity '{owner.name}' aggregate body tensor {field} on backend "
                    f"'{owner._backend_type}' is {type(value).__name__}, expected torch.Tensor"
                )
            expected = (num_envs, len(views.body_names), width)
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"Entity '{owner.name}' aggregate body tensor {field} on backend "
                    f"'{owner._backend_type}' has shape {tuple(value.shape)}; expected {expected}"
                )
            if value.dtype != torch.float32 or value.device != self._device:
                raise TypeError(
                    f"Entity '{owner.name}' aggregate body tensor {field} must be float32 on "
                    f"{self._device}; got {value.dtype} on {value.device}"
                )
            fields[field] = value
        return EntityTensorBodyStateView(
            body_names=tuple(views.body_names),
            pos_w=fields["pos_w"],
            quat_w=fields["quat_w"],
            lin_vel_w=fields["lin_vel_w"],
            ang_vel_w=fields["ang_vel_w"],
        )

    def _refresh_body_pair_contacts(self) -> None:
        """Publish every bound body-pair batch as one explicit backend phase."""
        if not self._body_pair_contact_names:
            return
        backend = self._scene._backend
        names = tuple(
            name
            for entity_name in self._body_pair_contact_names
            for name in self._body_pair_contact_names[entity_name]
        )
        try:
            backend.refresh_body_pair_contact_views(names)
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise type(exc)(
                "Manager scene batched body-pair contact refresh on backend "
                f"'{backend.backend_type}': {exc}"
            ) from exc

    @staticmethod
    def _static_validate_body_pair_contact_batch(
        backend: SimBackend,
        entity_name: str,
        requested: tuple[str, ...],
        batch: BodyPairContactBatch,
    ) -> None:
        label = f"Entity '{entity_name}' batched body-pair contacts"
        if batch.sensor_names != requested:
            raise ValueError(
                f"{label} on backend '{backend.backend_type}' returned slots "
                f"{batch.sensor_names}; expected {requested}"
            )
        num_envs = backend.num_envs
        slots = len(requested)
        specifications = (
            ("active", (num_envs, slots), torch.bool),
            ("count", (num_envs, slots), torch.int32),
            ("position_w", (num_envs, slots, 3), torch.float32),
            ("force_w", (num_envs, slots, 3), torch.float32),
        )
        batch_device: torch.device | None = None
        for field, shape, dtype in specifications:
            value = getattr(batch, field, None)
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"{label} field '{field}' is {type(value).__name__}, expected torch.Tensor"
                )
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"{label} field '{field}' has shape {tuple(value.shape)}; expected {shape}"
                )
            if batch_device is None:
                batch_device = value.device
            if value.dtype != dtype or value.device != batch_device:
                raise TypeError(
                    f"{label} field '{field}' must be {dtype} on shared contact device "
                    f"{batch_device}; "
                    f"got {value.dtype} on {value.device}"
                )
        capabilities = backend.get_tensor_capabilities()
        supported_devices = {torch.device(value).type for value in capabilities.torch_devices}
        assert batch_device is not None
        if batch_device.type not in supported_devices:
            raise TypeError(
                f"{label} on backend '{backend.backend_type}' uses {batch_device}, "
                f"outside declared Torch devices {capabilities.torch_devices}"
            )

    def _validate_body_pair_contact_batch(
        self, entity_name: str, requested: tuple[str, ...], batch: BodyPairContactBatch
    ) -> None:
        self._static_validate_body_pair_contact_batch(
            self._scene._backend,
            entity_name,
            requested,
            batch,
        )

    @property
    def transfer_stats(self) -> dict[str, int]:
        self._require_open()
        if self._host_plan_value is None:
            return {}
        return dict(self._host_plan_value.transfer_stats)

    @property
    def last_timing(self) -> dict[str, float]:
        self._require_open()
        if self._host_plan_value is None:
            return {}
        return dict(self._host_plan_value.last_timing)

    def close(self) -> None:
        """Release the backend-owned packed read plan."""
        if self._closed:
            return
        try:
            if self._host_plan_value is not None:
                self._host_plan_value.close()
        finally:
            self._aggregate_body_views.clear()
            self._body_packet_buffers.clear()
            self._body_packet_sources.clear()
            self._body_pair_contact_batches.clear()
            self._contact_reads_ready = False
            self._packet_body_index_cache.clear()
            self._packet = MappingProxyType({})
            for entity_name in self._site_layouts:
                self._entities[entity_name].data._invalidate_site_state()
            self._refreshed = False
            self._closed = True

    @staticmethod
    def _aggregate_packet_body_axes(
        body_names: Mapping[str, tuple[str, ...]],
        body_fields: Mapping[str, set[str] | tuple[str, ...]],
        site_parents: Mapping[str, tuple[str, ...]] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        axes: dict[str, tuple[str, ...]] = {}
        for entity_name, names in body_names.items():
            if not names:
                continue
            for field in body_fields[entity_name]:
                packet_name = _TENSOR_BODY_PACKET_FIELDS[field]
                axis = axes.setdefault(packet_name, ())
                axes[packet_name] = (
                    *axis,
                    *(
                        _packet_body_name(entity_name, body_name)
                        for body_name in names
                        if _packet_body_name(entity_name, body_name) not in axis
                    ),
                )
        # Site state needs all four link-state blocks of every owning body.
        for entity_name, parents in (site_parents or {}).items():
            for packet_name in _TENSOR_BODY_PACKET_FIELDS.values():
                axis = axes.setdefault(packet_name, ())
                axes[packet_name] = (
                    *axis,
                    *(
                        _packet_body_name(entity_name, body_name)
                        for body_name in parents
                        if _packet_body_name(entity_name, body_name) not in axis
                    ),
                )
        return axes

    def _read_packet(
        self, reader: Callable[[], Mapping[str, Any]] | None
    ) -> dict[str, torch.Tensor]:
        backend = self._scene._backend
        if reader is not None:
            try:
                raw = reader()
            except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
                raise type(exc)(
                    f"Manager scene packed tensor read on backend '{backend.backend_type}': {exc}"
                ) from exc
        else:
            try:
                # Every sensor must cross its public backend boundary. Genesis,
                # Newton, and Isaac workers may project derived values into
                # stable adapter-owned storage here; only a fresh call proves
                # that storage reflects the current post-step/post-reset state.
                raw = dict(backend.get_state_views(("qpos", "qvel"), device=self._device))
                body_packet_names = tuple(
                    name for name in self._packet_names if name not in self._packet_sensor_owners
                )
                body_view: Any = None
                body_names: tuple[str, ...] = ()
                body_rows: torch.Tensor | None = None
                if body_packet_names:
                    body_names = tuple(
                        name.partition("/")[2] if "/" in name else name
                        for name in self._packet_body_axes[body_packet_names[0]]
                    )
                    if self._stable_body_sources:
                        # A captured read must come from storage that outlives the
                        # capture. Backends serve their stable tracked-body block
                        # only for the declared order and gather a new tensor for
                        # any other request (mjwarp), so read the declared block
                        # and select the plan's bodies here. The selection index
                        # is cached before capture by the capture probe.
                        body_view = backend.get_tracked_body_views(device=self._device)
                        if body_names != tuple(body_view.body_names):
                            body_rows = self._packet_body_indices(
                                body_names, tuple(body_view.body_names)
                            )
                    else:
                        body_view = backend.get_tracked_body_views(body_names, device=self._device)
                for name in self._packet_names:
                    if name in self._packet_sensor_owners:
                        raw[name] = backend.get_sensor_view(name, device=self._device)
                        continue
                    block = getattr(body_view, _PACKET_FIELD_BODY_FIELDS[name])
                    self._body_packet_sources[name] = block
                    self._record_capture_read(
                        f"body-source:{name}",
                        block,
                        partial(self._current_body_packet_source, name),
                    )
                    if body_rows is not None:
                        block = block[:, body_rows]
                    if tuple(self._packet_body_axes[name]) != tuple(
                        self._packet_body_axes[body_packet_names[0]]
                    ):
                        # Device-resident backends return one tracked-body view
                        # for the first packet field's aggregate axis. Fields
                        # with narrower axes (e.g. a pose-only floor body is
                        # absent from the velocity fields) must select their
                        # columns from that shared view by public body name;
                        # host-bridge plans compile per-field widths instead.
                        requested = tuple(
                            part.partition("/")[2] if "/" in part else part
                            for part in self._packet_body_axes[name]
                        )
                        columns = self._packet_body_indices(requested, body_names)
                        block = block[:, columns]
                    raw[name] = block.reshape(backend.num_envs, -1)
            except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
                raise type(exc)(
                    "Manager scene device-resident tensor read on backend "
                    f"'{backend.backend_type}': {exc}"
                ) from exc
        if not isinstance(raw, Mapping):
            raise TypeError(
                "Manager scene tensor read packet on backend "
                f"'{backend.backend_type}' is {type(raw).__name__}, expected a mapping"
            )
        return dict(raw)

    def _publish_packet(self, packet: dict[str, torch.Tensor]) -> None:
        backend = self._scene._backend
        expected_keys = {"qpos", "qvel", *self._packet_names}
        missing = sorted(expected_keys - set(packet))
        if missing:
            raise ValueError(
                "Manager scene tensor read packet on backend "
                f"'{backend.backend_type}' is missing {missing}"
            )
        num_envs = backend.num_envs
        for field in ("qpos", "qvel"):
            value = packet[field]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Scene tensor {field} view on backend '{backend.backend_type}' is "
                    f"{type(value).__name__}, expected torch.Tensor"
                )
            if value.ndim != 2 or value.shape[0] != num_envs or value.shape[1] < 1:
                raise ValueError(
                    f"Scene tensor {field} view on backend '{backend.backend_type}' has "
                    f"shape {tuple(value.shape)}; expected ({num_envs}, width)"
                )
            if value.dtype != torch.float32 or value.device != self._device:
                raise TypeError(
                    f"Scene tensor {field} view must be float32 on {self._device}; "
                    f"got {value.dtype} on {value.device}"
                )
        for name in self._packet_names:
            value = packet[name]
            if name in self._packet_sensor_owners:
                packet[name] = Entity._validate_tensor_sensor(
                    value,
                    entity_name=self._packet_sensor_owners[name],
                    backend_type=backend.backend_type,
                    sensor_name=name,
                    expected_width=None,
                    num_envs=num_envs,
                    device=self._device,
                    finite=False,
                )
                continue
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Scene tensor body field '{name}' on backend "
                    f"'{backend.backend_type}' is {type(value).__name__}, expected torch.Tensor"
                )
            expected = (
                num_envs,
                len(self._packet_body_axes[name]) * _TENSOR_PACKET_FIELD_WIDTHS[name],
            )
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"Scene tensor body field '{name}' on backend "
                    f"'{backend.backend_type}' has shape {tuple(value.shape)}; expected {expected}"
                )
            if value.dtype != torch.float32 or value.device != self._device:
                raise TypeError(
                    f"Scene tensor body field '{name}' must be float32 on {self._device}; "
                    f"got {value.dtype} on {value.device}"
                )
            if self._host_plan_value is None:
                # Graph capture records packet addresses, so refresh body blocks in place.
                carrier = self._body_packet_buffers.get(name)
                if carrier is None:
                    carrier = torch.empty(expected, dtype=value.dtype, device=value.device)
                    self._body_packet_buffers[name] = carrier
                carrier.copy_(value)
                packet[name] = carrier
        self._packet = (
            MappingProxyType(packet)
            if self._active_graph_capture is None
            else _ObservedPacket(packet, self._record_capture_packet_read)
        )
        self._aggregate_body_views.clear()
        self._refreshed = True
        self._publish_site_states()
        if self._capture_read_addresses:
            self._capture_address_check_pending = True

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Scene tensor read plan is closed")
        self._require_refreshed()

    def _require_not_closed(self) -> None:
        if self._closed:
            raise RuntimeError("Scene tensor read plan is closed")

    def _require_refreshed(self) -> None:
        if not self._refreshed:
            raise RuntimeError("Scene tensor read plan must be refreshed before the read phase")

    def _require_entity(self, entity: "str | Entity") -> "Entity":
        self._require_open()
        name = entity if isinstance(entity, str) else entity.name
        try:
            return self._entities[name]
        except KeyError as exc:
            raise KeyError(
                f"Scene tensor read entity '{name}' was not compiled into this plan; "
                f"compiled={list(self._entities)}"
            ) from exc


class _EntityStateReadCache:
    """Update-phase cache shared by every entity bound to one backend scene."""

    def __init__(self) -> None:
        self._active = False
        self._values: dict[_StateReadKey, np.ndarray] = {}

    def get(self, key: _StateReadKey) -> np.ndarray | None:
        if not self._active:
            return None
        return self._values.get(key)

    def put(self, key: _StateReadKey, value: np.ndarray) -> None:
        if self._active:
            self._values[key] = value

    def invalidate(self) -> None:
        self._values.clear()

    @contextmanager
    def scoped(self) -> Iterator[None]:
        if self._active:
            raise RuntimeError("Entity state-read cache phase is already active")
        self._active = True
        self._values.clear()
        try:
            yield
        finally:
            self._values.clear()
            self._active = False


def _state_selector_key(ids: np.ndarray | None) -> tuple[int, ...] | None:
    """Freeze a cold-path backend selector into a cheap hot-path cache key."""
    if ids is None:
        return None
    return tuple(int(value) for value in ids)


class EntityData:
    """Backend host adapter plus Torch cold tables owned by the entity facade.

    The remaining host getters and default arrays are explicit adapter internals;
    Manager runtime reads use packed Torch views or cached tensor tables. Control
    writes publish into the same actuator layout without touching backend-private
    state.
    """

    def __init__(
        self,
        backend: SimBackend,
        *,
        root_body_ids: np.ndarray | None,
        joint_pos_ids: np.ndarray | None,
        joint_qpos_ids: np.ndarray | None,
        joint_vel_ids: np.ndarray | None,
        default_root_state: np.ndarray | None,
        default_root_state_error: str | None,
        default_joint_pos: np.ndarray | None,
        default_joint_vel: np.ndarray | None,
        soft_joint_pos_limits: np.ndarray | None,
        gravity_vec_w: np.ndarray | None,
        body_ids: np.ndarray | None,
        root_body_name: str | None,
        body_names: tuple[str, ...] | None,
        site_names: tuple[str, ...] | None,
        actuator_ids: np.ndarray | None,
        actuator_ctrl_range: np.ndarray | None,
        control_buffer: np.ndarray | torch.Tensor | None,
        entity_name: str,
        backend_type: str,
        state_read_cache: _EntityStateReadCache,
    ) -> None:
        self._backend = backend
        self._entity_name = entity_name
        self._backend_type = backend_type
        self._defer_finite_validation = False
        self._root_body_ids = root_body_ids
        self._root_body_state_key = _state_selector_key(root_body_ids)
        self._joint_pos_index = None if joint_pos_ids is None else _as_column_index(joint_pos_ids)
        self._joint_qpos_index = (
            None if joint_qpos_ids is None else _as_column_index(joint_qpos_ids)
        )
        self._joint_vel_index = None if joint_vel_ids is None else _as_column_index(joint_vel_ids)
        self._default_root_state = default_root_state
        self._default_root_state_error = default_root_state_error
        self._default_root_state_tensor: torch.Tensor | None = None
        self._default_joint_pos = default_joint_pos
        self._default_joint_vel = default_joint_vel
        self._default_joint_pos_tensor: torch.Tensor | None = None
        self._default_joint_vel_tensor: torch.Tensor | None = None
        self._soft_joint_pos_limits = soft_joint_pos_limits
        self._soft_joint_pos_limits_tensor: torch.Tensor | None = None
        self._gravity_vec_w = gravity_vec_w
        self._gravity_vec_w_tensor: torch.Tensor | None = None
        self._encoder_bias = (
            None
            if default_joint_pos is None
            else np.zeros(default_joint_pos.shape, dtype=default_joint_pos.dtype)
        )
        self._body_ids = body_ids
        self._body_state_key = _state_selector_key(body_ids)
        self._root_body_name = root_body_name
        self._body_names = body_names
        self._site_names = site_names
        self._site_frames: dict[torch.device, EntitySiteFrames] = {}
        self._site_frame_error: str | None = None
        self._site_frame_device: torch.device | None = None
        self._site_carrier: EntityTensorSiteStateView | None = None
        self._site_state_armed = False
        self._site_state_ready = False
        self._empty_site_state: dict[int, torch.Tensor] = {}
        self._actuator_ids = actuator_ids
        self._actuator_ctrl_range = actuator_ctrl_range
        self._control_buffer = control_buffer
        self._tensor_actuator_id_cache: torch.Tensor | None = None
        self._encoder_bias_tensor: torch.Tensor | None = None
        self._state_read_cache = state_read_cache

    def set_defer_finite_validation(self, enabled: bool) -> None:
        """Let the environment aggregate tensor-write verdicts at its boundary."""
        self._defer_finite_validation = bool(enabled)

    def _cached_getter(
        self,
        method: str,
        fn: Any,
        *args: Any,
        selector: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        key = (method, selector)
        cached = self._state_read_cache.get(key)
        if cached is not None:
            return cached
        value = fn(*args)
        self._state_read_cache.put(key, value)
        return value

    def _require(self, value, capability: str):
        if value is None:
            raise NotImplementedError(
                f"Entity '{self._entity_name}' data capability '{capability}' is unavailable "
                f"on backend '{self._backend_type}': it was not materialized"
            )
        return value

    def _state_table(self, field: str) -> np.ndarray:
        key = (f"state_view:{field}", None)
        cached = self._state_read_cache.get(key)
        if cached is not None:
            return cached
        try:
            views = self._backend.get_state_views((field,), device=None)
            value = _host_array(views[field])
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise NotImplementedError(
                f"Entity '{self._entity_name}' capability '{field}' tensor state view is "
                f"unavailable on backend '{self._backend_type}': {exc}"
            ) from exc
        self._state_read_cache.put(key, value)
        return value

    def _tracked_table(self, field: str, names: tuple[str, ...]) -> np.ndarray:
        key = (f"tracked_view:{field}", names)
        cached = self._state_read_cache.get(key)
        if cached is not None:
            return cached
        try:
            sensor_prefix = _TRACKED_BODY_SENSOR_PREFIXES[field]
            values = [
                _host_array(self._backend.get_sensor_view(sensor_prefix + name, device=None))
                for name in names
            ]
            value = values[0] if len(values) == 1 else np.stack(values, axis=1)
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise NotImplementedError(
                f"Entity '{self._entity_name}' tracked body '{field}' tensor view is "
                f"unavailable on backend '{self._backend_type}': {exc}"
            ) from exc
        expected = (
            (self._backend.num_envs, _TENSOR_SENSOR_WIDTHS[field])
            if len(names) == 1
            else (
                self._backend.num_envs,
                len(names),
                _TENSOR_SENSOR_WIDTHS[field],
            )
        )
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(
                f"Entity '{self._entity_name}' tracked body '{field}' tensor view has "
                f"shape {value.shape}; expected {expected} and finite values"
            )
        self._state_read_cache.put(key, value)
        return value

    @property
    def _host_root_link_pos_w(self) -> np.ndarray:
        """Root world position host adapter (explicit backend/test-only path)."""
        name = self._require(self._root_body_name, "root body state")
        return self._tracked_table("pos_w", (name,))

    @property
    def _host_root_link_quat_w(self) -> np.ndarray:
        """Root world quaternion host adapter (explicit backend/test-only path)."""
        name = self._require(self._root_body_name, "root body state")
        return self._tracked_table("quat_w", (name,))

    @property
    def _host_root_link_lin_vel_w(self) -> np.ndarray:
        """Root world linear velocity host adapter (backend/test-only path)."""
        name = self._require(self._root_body_name, "root body state")
        return self._tracked_table("lin_vel_w", (name,))

    @property
    def _host_root_link_ang_vel_w(self) -> np.ndarray:
        """Root world angular velocity host adapter (backend/test-only path)."""
        name = self._require(self._root_body_name, "root body state")
        return self._tracked_table("ang_vel_w", (name,))

    @property
    def _host_root_link_lin_vel_b(self) -> np.ndarray:
        """Root body-frame linear velocity host adapter (backend/test-only)."""
        name = self._require(self._root_body_name, "root body state")
        quat = self._tracked_table("quat_w", (name,))
        value = self._tracked_table("lin_vel_w", (name,))
        return np_quat_apply_inverse(quat, value)

    @property
    def _host_root_link_ang_vel_b(self) -> np.ndarray:
        """Root body-frame angular velocity host adapter (backend/test-only)."""
        name = self._require(self._root_body_name, "root body state")
        quat = self._tracked_table("quat_w", (name,))
        value = self._tracked_table("ang_vel_w", (name,))
        return np_quat_apply_inverse(quat, value)

    @property
    def _host_gravity_vec_w(self) -> np.ndarray:
        """World gravity host source (backend/test-only; tensor table is public)."""
        return self._require(self._gravity_vec_w, "world-frame gravity")

    def gravity_vec_w(self, device: str | torch.device) -> torch.Tensor:
        """Return the immutable world-frame gravity vector as a cached tensor table."""
        resolved = torch.device(device)
        if self._gravity_vec_w_tensor is None or self._gravity_vec_w_tensor.device != resolved:
            source = self._host_gravity_vec_w
            self._gravity_vec_w_tensor = (
                source.to(device=resolved, dtype=torch.float32)
                if isinstance(source, torch.Tensor)
                else torch.from_numpy(np.array(source, copy=True)).to(
                    device=resolved, dtype=torch.float32
                )
            )
        return self._gravity_vec_w_tensor

    def default_root_state(self, device: str | torch.device) -> torch.Tensor:
        """Return the immutable default root state as a cached tensor table."""
        resolved = torch.device(device)
        if (
            self._default_root_state_tensor is None
            or self._default_root_state_tensor.device != resolved
        ):
            source = self._default_root_state
            if source is None:
                detail = self._default_root_state_error or "root_body_name was not declared"
                raise NotImplementedError(
                    f"Entity '{self._entity_name}' data capability 'default root state' is "
                    f"unavailable on backend '{self._backend_type}': {detail}"
                )
            self._default_root_state_tensor = (
                source.to(device=resolved, dtype=torch.float32)
                if isinstance(source, torch.Tensor)
                else torch.from_numpy(np.array(source, copy=True)).to(
                    device=resolved, dtype=torch.float32
                )
            )
        return self._default_root_state_tensor

    @property
    def _host_joint_pos(self) -> np.ndarray:
        """Joint position host adapter (backend/test-only; packed views are public)."""
        index = self._require(self._joint_qpos_index, "joint position")
        return self._state_table("qpos")[:, index]

    @property
    def _host_joint_vel(self) -> np.ndarray:
        """Joint velocity host adapter (backend/test-only; packed views are public)."""
        index = self._require(self._joint_vel_index, "joint velocity")
        return self._state_table("qvel")[:, index]

    def default_joint_pos(self, device: str | torch.device) -> torch.Tensor:
        """Return the cold-path default joint positions as a cached tensor."""
        resolved = torch.device(device)
        cached = self._default_joint_pos_tensor
        if cached is None or cached.device != resolved:
            source = self._require(self._default_joint_pos, "default joint position")
            cached = (
                source.to(device=resolved, dtype=torch.float32)
                if isinstance(source, torch.Tensor)
                else torch.from_numpy(np.ascontiguousarray(source)).to(
                    device=resolved, dtype=torch.float32
                )
            )
            self._default_joint_pos_tensor = cached
        return cached

    def default_joint_vel(self, device: str | torch.device) -> torch.Tensor:
        """Return the cold-path default joint velocities as a cached tensor."""
        resolved = torch.device(device)
        cached = self._default_joint_vel_tensor
        if cached is None or cached.device != resolved:
            source = self._require(self._default_joint_vel, "default joint velocity")
            cached = (
                source.to(device=resolved, dtype=torch.float32)
                if isinstance(source, torch.Tensor)
                else torch.from_numpy(np.ascontiguousarray(source)).to(
                    device=resolved, dtype=torch.float32
                )
            )
            self._default_joint_vel_tensor = cached
        return cached

    def soft_joint_pos_limits(self, device: str | torch.device) -> torch.Tensor:
        """Return the cold-path joint position limits as a cached tensor."""
        resolved = torch.device(device)
        cached = self._soft_joint_pos_limits_tensor
        if cached is None or cached.device != resolved:
            source = self._require(self._soft_joint_pos_limits, "joint position limits")
            cached = (
                source.to(device=resolved, dtype=torch.float32)
                if isinstance(source, torch.Tensor)
                else torch.from_numpy(np.array(source, copy=True)).to(
                    device=resolved, dtype=torch.float32
                )
            )
            self._soft_joint_pos_limits_tensor = cached
        return cached

    @property
    def encoder_bias(self) -> np.ndarray:
        """Mutable per-environment joint encoder bias used by position actions."""
        return self._require(self._encoder_bias, "joint encoder bias")

    @property
    def encoder_bias_tensor(self) -> torch.Tensor:
        """Return the mutable encoder bias as a same-storage Torch view."""
        resolved_device = self._tensor_control_device()
        if resolved_device is None:
            bias = self._require(self._encoder_bias, "joint encoder bias")
            return torch.from_numpy(bias)
        cached = self._encoder_bias_tensor
        if cached is None or cached.device != resolved_device:
            bias = self._require(self._encoder_bias, "joint encoder bias")
            cached = torch.from_numpy(np.ascontiguousarray(bias)).to(
                device=resolved_device, dtype=torch.float32
            )
            self._encoder_bias_tensor = cached
        return cached

    def set_encoder_bias_tensor(self, values: torch.Tensor) -> None:
        """Publish a device-resident encoder-bias transaction.

        The tensor becomes the authoritative same-storage carrier. This is an
        explicit public tensor boundary for DEVICE_RESIDENT owners; CPU/HOST
        bridge owners retain the existing NumPy carrier.
        """
        control = self._require(self._control_buffer, "joint encoder bias")
        if not isinstance(control, torch.Tensor):
            raise NotImplementedError("Device-resident encoder bias requires a Torch control plane")
        self._require(self._encoder_bias, "joint encoder bias")
        if values.dtype != torch.float32 or not values.is_contiguous():
            raise TypeError("encoder_bias_tensor must be contiguous float32")
        if values.device != control.device:
            raise ValueError(
                f"encoder_bias_tensor must live on {control.device}, got {values.device}"
            )
        self._encoder_bias_tensor = values

    def update_encoder_bias_tensor_mask(
        self,
        reset_mask: torch.Tensor,
        columns: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Merge full-width authoritative encoder-bias values by mask."""
        bias = self.encoder_bias_tensor
        if reset_mask.device != bias.device:
            raise ValueError(
                f"encoder-bias mask must live on {bias.device}; got {reset_mask.device}"
            )
        if columns.device != bias.device:
            raise ValueError(
                f"encoder-bias columns must live on {bias.device}; got {columns.device}"
            )
        if values.device != bias.device:
            raise ValueError(f"encoder-bias values must live on {bias.device}; got {values.device}")
        if values.dtype != bias.dtype or not values.is_contiguous():
            raise TypeError("encoder-bias values must be contiguous and match the bias dtype")
        expected = (bias.shape[0], columns.numel())
        if tuple(values.shape) != expected:
            raise ValueError(
                f"encoder-bias values have shape {tuple(values.shape)}; expected {expected}"
            )
        selected = bias.index_select(1, columns)
        merged = torch.where(reset_mask[:, None], values.to(dtype=bias.dtype), selected)
        bias.index_copy_(1, columns, merged)

    def _tensor_control_device(self) -> torch.device | None:
        control = self._control_buffer
        if not isinstance(control, torch.Tensor):
            return None
        return control.device

    @property
    def control_buffer(self) -> np.ndarray | torch.Tensor | None:
        """Return the authoritative actuator control buffer without copying."""
        return self._control_buffer

    @property
    def _host_body_link_pos_w(self) -> np.ndarray:
        """Body world position host adapter (backend/test-only)."""
        names = self._require(self._body_names, "body state")
        return self._tracked_table("pos_w", names)

    @property
    def _host_body_link_quat_w(self) -> np.ndarray:
        """Body world quaternion host adapter (backend/test-only)."""
        names = self._require(self._body_names, "body state")
        return self._tracked_table("quat_w", names)

    @property
    def _host_body_link_lin_vel_w(self) -> np.ndarray:
        """Body world linear velocity host adapter (backend/test-only)."""
        names = self._require(self._body_names, "body state")
        return self._tracked_table("lin_vel_w", names)

    @property
    def _host_body_link_ang_vel_w(self) -> np.ndarray:
        """Body world angular velocity host adapter (backend/test-only)."""
        names = self._require(self._body_names, "body state")
        return self._tracked_table("ang_vel_w", names)

    def site_frames(self, device: str | torch.device) -> EntitySiteFrames:
        """Return the immutable site-to-owning-body frames as cached tensors.

        Frames come from the public ``SimBackend.get_ray_site_frames`` contract
        on the cold path, in the declared ``site_names`` order. An entity that
        declares no sites returns empty frames without a backend read.
        """
        resolved = torch.device(device)
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", index=torch.cuda.current_device())
        cached = self._site_frames.get(resolved)
        if cached is not None:
            return cached
        names = self._site_names or ()
        empty = EntitySiteFrames(
            site_names=(),
            body_names=(),
            pos=torch.empty((0, 3), dtype=torch.float32, device=resolved),
            quat=torch.empty((0, 4), dtype=torch.float32, device=resolved),
            static=torch.empty((0,), dtype=torch.bool, device=resolved),
        )
        if not names:
            self._site_frames[resolved] = empty
            return empty
        try:
            frames = self._backend.get_ray_site_frames(names)
        except (AttributeError, NotImplementedError) as exc:
            self._site_frame_error = (
                f"Entity '{self._entity_name}' data capability 'site frames' is unavailable "
                f"on backend '{self._backend_type}': {exc}"
            )
            raise NotImplementedError(self._site_frame_error) from exc
        by_name = {frame.site_name: frame for frame in frames}
        missing = [name for name in names if name not in by_name]
        if missing or len(by_name) != len(names):
            raise ValueError(
                f"Entity '{self._entity_name}' site frames on backend "
                f"'{self._backend_type}' returned {tuple(by_name)}; expected {names}"
            )
        ordered = [by_name[name] for name in names]
        static = [frame.body_name == _STATIC_SITE_BODY_NAME for frame in ordered]
        value = EntitySiteFrames(
            site_names=names,
            body_names=tuple(frame.body_name for frame in ordered),
            pos=torch.as_tensor(
                np.asarray([frame.pos for frame in ordered], dtype=np.float32),
                device=resolved,
            ),
            quat=torch.as_tensor(
                np.asarray([frame.quat for frame in ordered], dtype=np.float32),
                device=resolved,
            ),
            static=torch.as_tensor(static, dtype=torch.bool, device=resolved),
        )
        self._site_frames[resolved] = value
        if self._site_carrier is None:
            self._site_frame_device = resolved
        return value

    def _site_tensor_device(self) -> torch.device | None:
        if self._site_carrier is not None:
            return self._site_carrier.pos_w.device
        return self._site_frame_device or self._tensor_control_device()

    def _site_carrier_view(self) -> EntityTensorSiteStateView:
        """Return the zero-valued cold carrier that the read phase writes in place.

        Manager construction probes term shapes before the scene read plan is
        compiled; the same carrier later carries every published phase, so
        tensor identity never changes across that transition.
        """
        carrier = self._site_carrier
        if carrier is None:
            count = len(self._site_names or ())
            device = self._site_tensor_device()
            carrier = EntityTensorSiteStateView(
                site_names=self._site_names or (),
                pos_w=torch.zeros(
                    (self._backend.num_envs, count, 3), dtype=torch.float32, device=device
                ),
                quat_w=torch.zeros(
                    (self._backend.num_envs, count, 4), dtype=torch.float32, device=device
                ),
                lin_vel_w=torch.zeros(
                    (self._backend.num_envs, count, 3), dtype=torch.float32, device=device
                ),
                ang_vel_w=torch.zeros(
                    (self._backend.num_envs, count, 3), dtype=torch.float32, device=device
                ),
            )
            self._site_carrier = carrier
        return carrier

    def _arm_site_state(self) -> None:
        """Let the compiled read plan own site values from now on (cold path)."""
        self._site_state_armed = True
        self._site_state_ready = False

    def _publish_site_state(self) -> None:
        self._site_state_ready = True

    def _invalidate_site_state(self) -> None:
        self._site_state_ready = False

    def _site_state(self, field: str) -> torch.Tensor:
        width = _TENSOR_SITE_FIELD_WIDTHS[field]
        if not self._site_names:
            empty = self._empty_site_state.get(width)
            if empty is None:
                empty = torch.empty(
                    (self._backend.num_envs, 0, width),
                    dtype=torch.float32,
                    device=self._site_tensor_device(),
                )
                self._empty_site_state[width] = empty
            return empty
        if self._site_frame_error is not None:
            raise NotImplementedError(self._site_frame_error)
        if self._site_state_armed and not self._site_state_ready:
            raise RuntimeError(
                f"Entity '{self._entity_name}' site state must be published by a refreshed scene "
                "tensor read phase; refresh the plan before reading"
            )
        return getattr(self._site_carrier_view(), field)

    @property
    def site_pos_w(self) -> torch.Tensor:
        """World-frame site positions in ``site_names`` order, shape ``(B, S, 3)``.

        Values are the scene read phase's published carrier. Before a scene
        tensor read plan is compiled the carrier is zero-valued, which serves
        Manager construction-time shape probes; afterwards an unrefreshed phase
        fails closed. Entities that declare no sites return an empty
        ``(B, 0, 3)`` tensor.
        """
        return self._site_state("pos_w")

    @property
    def site_quat_w(self) -> torch.Tensor:
        """World-frame site orientations (wxyz) in ``site_names`` order, ``(B, S, 4)``."""
        return self._site_state("quat_w")

    @property
    def site_lin_vel_w(self) -> torch.Tensor:
        """World-frame velocity of each site origin in ``site_names`` order, ``(B, S, 3)``."""
        return self._site_state("lin_vel_w")

    @property
    def site_ang_vel_w(self) -> torch.Tensor:
        """World-frame site angular velocity in ``site_names`` order, ``(B, S, 3)``."""
        return self._site_state("ang_vel_w")

    def write_ctrl(
        self,
        values: np.ndarray | torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
        *,
        actuator_ids: np.ndarray | Sequence[int] | slice | None = None,
    ) -> None:
        """Write entity-local actuator controls into the env-owned control buffer.

        This is an in-memory scene write, analogous to the pinned manager runtime's
        entity target buffers.  Physics remains owned by ``TorchEnv``/``SimBackend``;
        this method never steps or calls a backend-private API.
        """
        entity_actuator_ids = self._require(self._actuator_ids, "actuator control write")
        control = self._require(self._control_buffer, "actuator control write")
        if not isinstance(values, np.ndarray):
            if not isinstance(values, torch.Tensor):
                raise TypeError(
                    f"Entity '{self._entity_name}' write_ctrl expected np.ndarray or "
                    f"torch.Tensor, received {type(values).__name__}"
                )
            tensor_control = self._require_tensor_control_buffer()
            self._write_tensor_ctrl(
                values,
                tensor_control,
                env_ids=env_ids,
                actuator_ids=actuator_ids,
            )
            return
        row_index: np.ndarray | slice
        if env_ids is None:
            row_index = slice(None)
            row_count = control.shape[0]
        elif isinstance(env_ids, slice):
            row_index = env_ids
            row_count = len(range(*env_ids.indices(control.shape[0])))
        else:
            raw_ids = np.asarray(env_ids)
            if (
                raw_ids.ndim != 1
                or not np.issubdtype(raw_ids.dtype, np.integer)
                or np.issubdtype(raw_ids.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self._entity_name}' write_ctrl env_ids must be a 1-D "
                    f"integer array or slice, got shape={raw_ids.shape}, dtype={raw_ids.dtype}"
                )
            row_index = np.asarray(raw_ids, dtype=np.intp)
            if np.any(row_index < 0) or np.any(row_index >= control.shape[0]):
                raise IndexError(
                    f"Entity '{self._entity_name}' write_ctrl env_ids out of range for "
                    f"{control.shape[0]} environments: {row_index.tolist()}"
                )
            if np.unique(row_index).size != row_index.size:
                raise ValueError(
                    f"Entity '{self._entity_name}' write_ctrl env_ids contain duplicates: "
                    f"{row_index.tolist()}"
                )
            row_count = len(row_index)

        if actuator_ids is None:
            selected_actuator_ids = entity_actuator_ids
        elif isinstance(actuator_ids, slice):
            selected_actuator_ids = entity_actuator_ids[actuator_ids]
        else:
            raw_actuator_ids = np.asarray(actuator_ids)
            if (
                raw_actuator_ids.ndim != 1
                or not np.issubdtype(raw_actuator_ids.dtype, np.integer)
                or np.issubdtype(raw_actuator_ids.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self._entity_name}' write_ctrl actuator_ids must be a 1-D "
                    "integer array or slice"
                )
            local_actuator_ids = np.asarray(raw_actuator_ids, dtype=np.intp)
            if np.any(local_actuator_ids < 0) or np.any(
                local_actuator_ids >= len(entity_actuator_ids)
            ):
                raise IndexError(
                    f"Entity '{self._entity_name}' write_ctrl actuator_ids out of range for "
                    f"{len(entity_actuator_ids)} entity actuators: {local_actuator_ids.tolist()}"
                )
            if np.unique(local_actuator_ids).size != local_actuator_ids.size:
                raise ValueError(
                    f"Entity '{self._entity_name}' write_ctrl actuator_ids contain duplicates: "
                    f"{local_actuator_ids.tolist()}"
                )
            selected_actuator_ids = entity_actuator_ids[local_actuator_ids]

        actuator_index = _as_column_index(np.asarray(selected_actuator_ids, dtype=np.int32))
        actuator_count = len(selected_actuator_ids)
        expected = (row_count, actuator_count)
        if values.shape != expected:
            raise ValueError(
                f"Entity '{self._entity_name}' write_ctrl expected shape {expected}, "
                f"received {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Entity '{self._entity_name}' write_ctrl received NaN or Inf")

        if isinstance(control, torch.Tensor):
            self._write_tensor_ctrl(
                torch.as_tensor(values, dtype=torch.float32, device=control.device),
                control,
                env_ids=env_ids,
                actuator_ids=actuator_ids,
            )
        elif isinstance(row_index, slice) or isinstance(actuator_index, slice):
            control[row_index, actuator_index] = values
        else:
            control[row_index[:, None], actuator_index[None, :]] = values

    def _require_tensor_control_buffer(self) -> torch.Tensor:
        control = self._require(self._control_buffer, "actuator control write")
        if not isinstance(control, torch.Tensor):
            raise TypeError(
                f"Entity '{self._entity_name}' tensor write_ctrl requires a Torch control buffer"
            )
        return control

    def _write_tensor_ctrl(
        self,
        values: torch.Tensor,
        control: torch.Tensor,
        *,
        env_ids: torch.Tensor | slice | None,
        actuator_ids: np.ndarray | Sequence[int] | slice | None,
    ) -> None:
        entity_actuator_ids = self._require(self._actuator_ids, "actuator control write")
        if values.dtype != torch.float32:
            raise TypeError(
                f"Entity '{self._entity_name}' tensor write_ctrl must be float32, "
                f"got {values.dtype}"
            )
        if values.device != control.device:
            raise TypeError(
                f"Entity '{self._entity_name}' tensor write_ctrl must live on "
                f"{control.device}, got {values.device}"
            )
        if not values.is_contiguous():
            raise TypeError(f"Entity '{self._entity_name}' tensor write_ctrl must be contiguous")

        row_index: torch.Tensor | slice
        if env_ids is None:
            row_index = slice(None)
            row_count = control.shape[0]
        elif isinstance(env_ids, slice):
            row_index = env_ids
            row_count = len(range(*env_ids.indices(control.shape[0])))
        else:
            raw_ids = np.asarray(env_ids)
            if (
                raw_ids.ndim != 1
                or not np.issubdtype(raw_ids.dtype, np.integer)
                or np.issubdtype(raw_ids.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self._entity_name}' tensor write_ctrl env_ids must be a "
                    f"1-D integer array or slice, got shape={raw_ids.shape}, "
                    f"dtype={raw_ids.dtype}"
                )
            host_ids = np.asarray(raw_ids, dtype=np.int64)
            if np.any(host_ids < 0) or np.any(host_ids >= control.shape[0]):
                raise IndexError(
                    f"Entity '{self._entity_name}' tensor write_ctrl env_ids are out of "
                    f"range for {control.shape[0]} environments: {host_ids.tolist()}"
                )
            if np.unique(host_ids).size != host_ids.size:
                raise ValueError(
                    f"Entity '{self._entity_name}' tensor write_ctrl env_ids contain "
                    f"duplicates: {host_ids.tolist()}"
                )
            row_index = torch.from_numpy(host_ids).to(device=control.device)
            row_count = int(host_ids.size)

        if actuator_ids is None:
            selected_actuator_ids = entity_actuator_ids
        elif isinstance(actuator_ids, slice):
            selected_actuator_ids = entity_actuator_ids[actuator_ids]
        else:
            raw_actuator_ids = np.asarray(actuator_ids)
            if (
                raw_actuator_ids.ndim != 1
                or not np.issubdtype(raw_actuator_ids.dtype, np.integer)
                or np.issubdtype(raw_actuator_ids.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self._entity_name}' tensor write_ctrl actuator_ids must be "
                    "a 1-D integer array or slice"
                )
            local_actuator_ids = np.asarray(raw_actuator_ids, dtype=np.intp)
            if np.any(local_actuator_ids < 0) or np.any(
                local_actuator_ids >= len(entity_actuator_ids)
            ):
                raise IndexError(
                    f"Entity '{self._entity_name}' tensor write_ctrl actuator_ids are out "
                    f"of range for {len(entity_actuator_ids)}: {local_actuator_ids.tolist()}"
                )
            if np.unique(local_actuator_ids).size != local_actuator_ids.size:
                raise ValueError(
                    f"Entity '{self._entity_name}' tensor write_ctrl actuator_ids contain "
                    f"duplicates: {local_actuator_ids.tolist()}"
                )
            selected_actuator_ids = entity_actuator_ids[local_actuator_ids]

        selected_ids_array = np.asarray(selected_actuator_ids, dtype=np.int64)
        entity_ids_array = np.asarray(entity_actuator_ids, dtype=np.int64)
        expected = (row_count, int(selected_ids_array.size))
        if tuple(values.shape) != expected:
            raise ValueError(
                f"Entity '{self._entity_name}' tensor write_ctrl expected shape "
                f"{expected}, received {tuple(values.shape)}"
            )
        full_width = (
            isinstance(row_index, slice)
            and row_index == slice(None)
            and selected_ids_array.size == entity_ids_array.size
            and np.array_equal(selected_ids_array, entity_ids_array)
        )
        if not self._defer_finite_validation and not bool(torch.isfinite(values).all()):
            raise ValueError(f"Entity '{self._entity_name}' tensor write_ctrl got NaN or Inf")

        if full_width:
            control.copy_(values)
            return

        column_index = torch.from_numpy(selected_ids_array).to(device=control.device)
        if isinstance(row_index, slice):
            control[:, column_index] = values
        else:
            control[row_index[:, None], column_index[None, :]] = values

    def _tensor_actuator_ids(self, device: torch.device) -> torch.Tensor:
        cached = self._tensor_actuator_id_cache
        if cached is None or cached.device != device:
            entity_actuator_ids = self._require(self._actuator_ids, "actuator control write")
            cached = torch.from_numpy(np.ascontiguousarray(entity_actuator_ids, dtype=np.int64)).to(
                device=device
            )
            self._tensor_actuator_id_cache = cached
        return cached


class Entity:
    """Logical entity with cached local-to-backend mappings."""

    def __init__(
        self,
        name: str,
        cfg: EntityCfg,
        backend: SimBackend,
        control_buffer: np.ndarray | torch.Tensor | None = None,
        reset_state: ResetStateTransaction | None = None,
        *,
        default_qpos: np.ndarray | None = None,
        state_read_cache: _EntityStateReadCache | None = None,
    ) -> None:
        if not name:
            raise ValueError("Entity name must be a non-empty string")
        self.name = name
        self.root_body_name = cfg.root_body_name
        self._backend_type = backend.backend_type
        self._backend = backend
        # When the owning env defers finite validation, per-step write checks
        # accumulate into the env's device-resident verdict instead of
        # synchronizing on every call; the env's poll boundary raises.
        self._finite_validation_recorder: Callable[[torch.Tensor], None] | None = None
        self._interval_operand_device_value: torch.device | None = None
        self._interval_root_body_ids_value: torch.Tensor | None = None
        self._body_tensor_layouts: dict[tuple[str, ...], np.ndarray] = {}
        self._reset_state = reset_state
        self._reset_root_layout: RootStateLayout | None = None
        self._reset_root_layout_error: str | None = None
        self._reset_joint_qpos_ids: np.ndarray | None = None
        self._reset_joint_qvel_ids: np.ndarray | None = None
        self._joint_model_dof_ids: np.ndarray | None = None
        self._motion_body_ids: np.ndarray | None = None
        self._mocap_body_name: str | None = None
        self._physical_entity: str | None = None
        self._entity_defaults: dict[str, np.ndarray] | None = None
        if reset_state is not None and reset_state.scene_layout is not None:
            layout = reset_state.scene_layout
            physical = cfg.physical_entity
            if physical is None and cfg.root_body_name is not None and "/" in cfg.root_body_name:
                physical = cfg.root_body_name.split("/", 1)[0]
            if physical is None:
                raise ValueError(f"Entity '{name}' requires physical_entity in a composed scene")
            owner = layout.get_entity(physical)
            expected_root = physical + "/" + owner.root_body
            if cfg.root_body_name is not None and cfg.root_body_name != expected_root:
                raise ValueError(
                    f"Entity '{name}' root_body_name must name physical root {expected_root!r}; "
                    f"got {cfg.root_body_name!r}"
                )
            if any(j.kind not in ("hinge", "slide") for j in owner.joints):
                raise NotImplementedError("UniLab entity consumer currently supports scalar joints")
            self._physical_entity = physical
            self._entity_defaults = dict(backend.get_entity_default_state(physical))

        self._joint_names = _normalize_names(name, "joint", cfg.joint_names)
        self._body_names = _normalize_names(name, "body", cfg.body_names)
        self._geom_names = _normalize_names(name, "geom", cfg.geom_names)
        self._site_names = _normalize_names(name, "site", cfg.site_names)
        self._actuator_names = _normalize_names(name, "actuator", cfg.actuator_names)
        if self._physical_entity is not None:
            prefix = self._physical_entity + "/"
            selected = [
                value
                for values in (self._joint_names, self._body_names, self._actuator_names)
                if values
                for value in values
            ]
            if cfg.root_body_name:
                selected.append(cfg.root_body_name)
            if any(not value.startswith(prefix) for value in selected):
                raise ValueError("mapped logical selectors must belong to their physical entity")

        root_body_ids = None
        if cfg.root_body_name is not None:
            if not isinstance(cfg.root_body_name, str) or not cfg.root_body_name:
                raise TypeError(f"Entity '{self.name}' root_body_name must be a non-empty string")
            root_body_ids = self._resolve_ids(
                "root body",
                (cfg.root_body_name,),
                backend.get_body_ids,
            )
        self._root_body_ids = root_body_ids

        joint_pos_ids = joint_vel_ids = None
        if self._joint_names is not None:
            joint_pos_ids = self._resolve_ids(
                "joint position index",
                self._joint_names,
                backend.get_joint_dof_pos_indices,
            )
            joint_vel_ids = self._resolve_ids(
                "joint velocity index",
                self._joint_names,
                backend.get_joint_dof_vel_indices,
            )
            state_qpos_ids = self._resolve_ids(
                "joint position state layout",
                self._joint_names,
                backend.get_joint_state_qpos_indices,
            )
            self._reset_joint_qpos_ids = state_qpos_ids
        self._joint_dof_ids = (joint_pos_ids, joint_vel_ids)

        body_ids = None
        if self._body_names is not None:
            body_ids = self._resolve_ids("body", self._body_names, backend.get_body_ids)
        self._body_ids = body_ids

        self._geom_ids = None
        if self._geom_names is not None:
            self._geom_ids = self._resolve_enumerated_ids(
                "geom", self._geom_names, backend.get_geom_names
            )

        self._site_ids = None
        if self._site_names is not None:
            self._site_ids = self._resolve_ids("site", self._site_names, backend.get_site_ids)

        actuator_ids = None
        if self._actuator_names is not None:
            actuator_ids = self._resolve_enumerated_ids(
                "actuator", self._actuator_names, backend.get_actuator_names
            )
        self._actuator_ids = actuator_ids

        # Mapped DEVICE_RESIDENT backends deliberately release their legacy
        # host state slots after materialization.  Their immutable public
        # layout already validates the selected addresses without a cold D2H.
        cold_layout_readonly = (
            self._entity_defaults is not None
            and backend.get_tensor_capabilities().execution is TensorExecution.DEVICE_RESIDENT
        )
        if cold_layout_readonly:
            assert reset_state is not None and reset_state.scene_layout is not None
            self._validate_mapped_state_addresses(
                reset_state.scene_layout,
                self._physical_entity,
                joint_pos_ids,
                joint_vel_ids,
                root_body_ids,
                body_ids,
            )
        else:
            self._validate_joint_state(backend, joint_pos_ids, joint_vel_ids)
            self._validate_body_state(backend, cfg.root_body_name, self._body_names)
        (
            self._reset_root_layout,
            default_root_state,
            self._reset_root_layout_error,
        ) = self._materialize_root_state(backend, cfg.root_body_name, default_qpos)
        default_joint_pos = self._materialize_default_joint_pos(
            backend,
            joint_pos_ids,
            default_qpos,
        )

        default_joint_vel = self._materialize_default_joint_vel(backend, joint_vel_ids)
        soft_joint_pos_limits = self._materialize_soft_joint_pos_limits(backend, joint_pos_ids)
        gravity_vec_w = self._materialize_gravity_vector(
            backend, cfg.root_body_name, entity_defaults=self._entity_defaults
        )
        actuator_ctrl_range = self._materialize_actuator_ctrl_range(backend, actuator_ids)
        (
            self._actuator_target_joint_names,
            self._joint_to_actuator_local,
        ) = self._materialize_joint_actuator_mapping(backend, actuator_ids)
        self._full_width_control_index_host: np.ndarray | None = None
        self._full_width_natural_index_host: np.ndarray | None = None
        self._full_width_control_index_tensor: torch.Tensor | None = None
        self._full_width_natural_index_tensor: torch.Tensor | None = None
        self._full_width_index_device: torch.device | None = None
        if control_buffer is not None:
            expected_control_shape = (backend.num_envs, backend.num_actuators)
            if control_buffer.shape != expected_control_shape:
                raise ValueError(
                    f"Entity '{self.name}' control buffer has shape {control_buffer.shape}; "
                    f"expected {expected_control_shape} on backend '{self._backend_type}'"
                )
            if isinstance(control_buffer, torch.Tensor):
                if control_buffer.dtype != torch.float32:
                    raise TypeError(
                        f"Entity '{self.name}' control buffer must be float32 Torch, "
                        f"got {control_buffer.dtype}"
                    )
            elif not np.issubdtype(control_buffer.dtype, np.floating):
                raise TypeError(
                    f"Entity '{self.name}' control buffer must have floating dtype, "
                    f"got {control_buffer.dtype}"
                )

        self.data = EntityData(
            backend,
            root_body_ids=root_body_ids,
            joint_pos_ids=joint_pos_ids,
            joint_qpos_ids=self._reset_joint_qpos_ids,
            joint_vel_ids=joint_vel_ids,
            default_root_state=default_root_state,
            default_root_state_error=self._reset_root_layout_error,
            default_joint_pos=default_joint_pos,
            default_joint_vel=default_joint_vel,
            soft_joint_pos_limits=soft_joint_pos_limits,
            gravity_vec_w=gravity_vec_w,
            body_ids=body_ids,
            root_body_name=cfg.root_body_name,
            body_names=self._body_names,
            site_names=self._site_names,
            actuator_ids=actuator_ids,
            actuator_ctrl_range=actuator_ctrl_range,
            control_buffer=control_buffer,
            entity_name=self.name,
            backend_type=self._backend_type,
            state_read_cache=(
                state_read_cache if state_read_cache is not None else _EntityStateReadCache()
            ),
        )

    @property
    def motion_body_ids(self) -> np.ndarray:
        """Motion-dataset body columns for the declared entity body order."""
        if self._body_names is None:
            raise self._capability_error(
                "motion body IDs",
                "body_names were not declared in EntityCfg",
            )
        if self._motion_body_ids is None:
            if self._physical_entity is not None:
                # Motion datasets use MuJoCo world-inclusive body numbering.
                # Mapped public body IDs exclude the unowned world row, so the
                # immutable layout gives the same mapping without coupling the
                # cold command materialization to backend-specific getters.
                assert self._reset_state is not None and self._reset_state.scene_layout is not None
                assert self._body_names is not None
                owner = self._reset_state.scene_layout.get_entity(self._physical_entity)
                local_motion_body_ids = {
                    local_name: index for index, local_name in enumerate(owner.body_names)
                }
                self._motion_body_ids = np.asarray(
                    [local_motion_body_ids[name.split("/", 1)[1]] + 1 for name in self._body_names],
                    dtype=np.int32,
                )
            else:
                self._motion_body_ids = self._resolve_ids(
                    "motion body",
                    self._body_names,
                    self._backend.get_motion_body_ids,
                )
            self._motion_body_ids.setflags(write=False)
        return self._motion_body_ids

    def set_finite_validation_recorder(
        self, recorder: Callable[[torch.Tensor], None] | None
    ) -> None:
        """Route per-step tensor-write finite verdicts into the env boundary.

        ``None`` (the default) keeps the eager fail-closed host check. A
        recorder must only be installed while the owning environment defers
        finite validation, since the recorder's poll boundary is what raises.
        """
        self._finite_validation_recorder = recorder

    def _capability_error(self, capability: str, detail: str) -> NotImplementedError:
        return NotImplementedError(
            f"Entity '{self.name}' capability '{capability}' is unavailable on "
            f"backend '{self._backend_type}': {detail}"
        )

    def joint_tensor_view(self, device: torch.device) -> EntityTensorStateView:
        """Read entity joint state as validated Torch tensors on ``device``.

        The backend owns the transfer topology: host bridges return packed
        copies and device-resident adapters return stable live views.  This
        facade resolves entity joint columns and validates layout, dtype,
        device, and finite values without exposing the backend.
        """
        names = self._joint_names
        if names is None:
            raise self._capability_error(
                "joint tensor state", "joint_names were not declared in EntityCfg"
            )
        if self._joint_dof_ids[0] is None or self._joint_dof_ids[1] is None:
            raise self._capability_error(
                "joint tensor state", "joint position/velocity state was not materialized"
            )
        try:
            qpos_ids = self._backend.get_joint_state_qpos_indices(names)
            qvel_ids = self._backend.get_joint_state_qvel_indices(names)
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error("joint tensor state layout", str(exc)) from exc
        expected = (len(names),)
        if qpos_ids.shape != expected or qvel_ids.shape != expected:
            raise ValueError(
                f"Entity '{self.name}' tensor joint-state layout on backend "
                f"'{self._backend_type}' returned shapes {qpos_ids.shape} and "
                f"{qvel_ids.shape}; expected {expected}"
            )
        if np.any(qpos_ids < 0) or np.any(qvel_ids < 0):
            raise ValueError(
                f"Entity '{self.name}' tensor joint-state layout contains negative columns"
            )

        capabilities = self._backend.get_tensor_capabilities()
        state_fields = ("qpos", "qvel")
        if capabilities.execution not in {
            TensorExecution.HOST_BRIDGE,
            TensorExecution.DEVICE_RESIDENT,
        }:
            raise self._capability_error(
                "joint tensor state", f"tensor execution is {capabilities.execution}"
            )
        if not capabilities.state_views or not set(state_fields).issubset(
            capabilities.state_fields
        ):
            raise self._capability_error("joint tensor state", "qpos/qvel views are unavailable")
        if not torch_device_matches(capabilities.torch_devices, device):
            raise ValueError(
                f"Entity '{self.name}' tensor joint-state device {device} is "
                f"unsupported on backend '{self._backend_type}'; "
                f"accepted={capabilities.torch_devices}"
            )
        try:
            views = self._backend.get_state_views(state_fields, device=device)
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise type(exc)(
                f"Entity '{self.name}' tensor joint-state read on backend "
                f"'{self._backend_type}': {exc}"
            ) from exc

        result: dict[str, torch.Tensor] = {}
        expected_width = len(names)
        for field, state_field, columns in (
            ("joint_pos", "qpos", qpos_ids),
            ("joint_vel", "qvel", qvel_ids),
        ):
            raw = views[state_field]
            if not isinstance(raw, torch.Tensor):
                raise TypeError(
                    f"Entity '{self.name}' tensor {field} view on backend "
                    f"'{self._backend_type}' is {type(raw).__name__}, expected torch.Tensor"
                )
            expected_shape = (self._backend.num_envs, expected_width)
            if raw.ndim != 2 or raw.shape[0] != expected_shape[0]:
                raise ValueError(
                    f"Entity '{self.name}' tensor {field} view on backend "
                    f"'{self._backend_type}' has shape {tuple(raw.shape)}; expected "
                    f"{expected_shape} after entity column selection"
                )
            if int(np.max(columns)) >= raw.shape[1]:
                raise ValueError(
                    f"Entity '{self.name}' tensor {field} columns exceed backend "
                    f"width {raw.shape[1]}"
                )
            if raw.dtype != torch.float32 or raw.device != torch.device(device):
                raise TypeError(
                    f"Entity '{self.name}' tensor {field} view must be float32 "
                    f"on {device}; got {raw.dtype} on {raw.device}"
                )
            selected = raw[:, np.asarray(columns, dtype=np.intp)]
            if tuple(selected.shape) != expected_shape:
                raise ValueError(
                    f"Entity '{self.name}' tensor {field} selected shape "
                    f"{tuple(selected.shape)} does not match {expected_shape}"
                )
            if not bool(torch.isfinite(selected).all()):
                raise ValueError(f"Entity '{self.name}' tensor {field} has NaN or Inf")
            result[field] = selected
        return EntityTensorStateView(**result)

    def _require_tensor_sensors(
        self, capability: str, device: str | torch.device
    ) -> tuple[TensorLifecycleCapabilities, torch.device]:
        resolved_device = torch.device(device)
        capabilities = self._backend.get_tensor_capabilities()
        if capabilities.execution not in {
            TensorExecution.HOST_BRIDGE,
            TensorExecution.DEVICE_RESIDENT,
        }:
            raise self._capability_error(
                capability, f"tensor execution is {capabilities.execution}"
            )
        if not capabilities.sensor_views:
            raise self._capability_error(capability, "named sensor views are unavailable")
        if not torch_device_matches(capabilities.torch_devices, resolved_device):
            raise ValueError(
                f"Entity '{self.name}' tensor {capability} device {resolved_device} is "
                f"unsupported on backend '{self._backend_type}'; "
                f"accepted={capabilities.torch_devices}"
            )
        return capabilities, resolved_device

    @staticmethod
    def _validate_tensor_sensor(
        value: Any,
        *,
        entity_name: str,
        backend_type: str,
        sensor_name: str,
        expected_width: int | None,
        num_envs: int,
        device: torch.device,
        finite: bool = True,
    ) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"Entity '{entity_name}' tensor sensor '{sensor_name}' on backend "
                f"'{backend_type}' is {type(value).__name__}, expected torch.Tensor"
            )
        if (
            value.ndim != 2
            or value.shape[0] != num_envs
            or (expected_width is not None and value.shape[1] != expected_width)
        ):
            rendered = (
                f"({num_envs}, {expected_width})"
                if expected_width is not None
                else f"({num_envs}, width)"
            )
            raise ValueError(
                f"Entity '{entity_name}' tensor sensor '{sensor_name}' on backend "
                f"'{backend_type}' has shape {tuple(value.shape)}; expected {rendered}"
            )
        if value.dtype != torch.float32:
            raise TypeError(
                f"Entity '{entity_name}' tensor sensor '{sensor_name}' must be "
                f"float32; got {value.dtype}"
            )
        if value.device != device:
            raise TypeError(
                f"Entity '{entity_name}' tensor sensor '{sensor_name}' must live on "
                f"{device}; got {value.device}"
            )
        if finite and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Entity '{entity_name}' tensor sensor '{sensor_name}' has NaN or Inf")
        return value

    def _sensor_tensor_view(
        self,
        sensor_name: str,
        *,
        capability: str,
        device: torch.device,
        expected_width: int | None,
        context: str,
    ) -> torch.Tensor:
        try:
            raw = self._backend.get_sensor_view(sensor_name, device=device)
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise type(exc)(
                f"Entity '{self.name}' {capability} '{context}' tensor sensor "
                f"'{sensor_name}' read on backend '{self._backend_type}': {exc}"
            ) from exc
        return self._validate_tensor_sensor(
            raw,
            entity_name=self.name,
            backend_type=self._backend_type,
            sensor_name=sensor_name,
            expected_width=expected_width,
            num_envs=self._backend.num_envs,
            device=device,
        )

    def sensor_tensor_views(
        self,
        device: str | torch.device,
        names: Sequence[str],
    ) -> EntityTensorSensorViews:
        """Read explicit named backend sensors as validated Torch tensors.

        Requests are explicit strings (not patterns), so callers resolve regex
        selectors on their own cold path. This narrow direct path is for
        single-name diagnostic or device-resident reads. Host-bridge Manager
        execution must aggregate the same names into one packed read plan; it
        must not call this method per term.
        """
        if isinstance(names, (str, bytes)):
            raise TypeError(
                f"Entity '{self.name}' tensor sensor names must be a sequence of strings"
            )
        sensor_names = tuple(names)
        if not sensor_names:
            raise ValueError(f"Entity '{self.name}' tensor sensor request is empty")
        if any(not isinstance(name, str) or not name for name in sensor_names):
            raise TypeError(f"Entity '{self.name}' tensor sensor names must be non-empty strings")
        if len(set(sensor_names)) != len(sensor_names):
            raise ValueError(
                f"Entity '{self.name}' tensor sensor names must be unique: {sensor_names}"
            )
        capabilities, resolved_device = self._require_tensor_sensors("sensor views", device)
        if capabilities.execution is TensorExecution.HOST_BRIDGE and len(sensor_names) > 1:
            raise NotImplementedError(
                f"Entity '{self.name}' multi-name host-bridge sensor reads require a "
                "scene-owned packed host-bridge plan; direct per-name reads would "
                "create scattered H2D transfers"
            )
        values = {
            name: self._sensor_tensor_view(
                name,
                capability="sensor views",
                device=resolved_device,
                expected_width=None,
                context="request",
            )
            for name in sensor_names
        }
        return EntityTensorSensorViews(names=sensor_names, values=values)

    def body_tensor_view(
        self,
        device: str | torch.device,
        body_names: Sequence[str] | None = None,
    ) -> EntityTensorBodyStateView:
        """Read explicit entity bodies as validated world-frame Torch state.

        Body tensor reads consume the canonical backend ``track_*`` sensor
        contract through the public ``SimBackend`` boundary. The direct API is
        available for device-resident adapters with stable live views. CPU
        host-bridge execution must aggregate the canonical names into one packed
        scene plan before Manager term use.
        """
        if self._body_names is None:
            raise self._capability_error(
                "body tensor state", "body_names were not declared in EntityCfg"
            )
        declared = self._body_names
        if body_names is None:
            requested = declared
        elif isinstance(body_names, (str, bytes)):
            raise TypeError(f"Entity '{self.name}' tensor body names must be a sequence of strings")
        else:
            requested = tuple(body_names)
            if any(not isinstance(name, str) or not name for name in requested):
                raise TypeError(f"Entity '{self.name}' tensor body names must be non-empty strings")
            if len(set(requested)) != len(requested):
                raise ValueError(
                    f"Entity '{self.name}' tensor body names must be unique: {requested}"
                )
            missing = [name for name in requested if name not in set(declared)]
            if missing:
                raise ValueError(
                    f"Entity '{self.name}' tensor body names {missing} are not declared; "
                    f"available={list(declared)}"
                )
        if not requested:
            raise ValueError(f"Entity '{self.name}' tensor body request selected no bodies")

        layout = self._body_tensor_layouts.get(requested)
        if layout is None:
            layout = self._resolve_ids("body tensor state", requested, self._backend.get_body_ids)
            self._body_tensor_layouts[requested] = layout

        capabilities, resolved_device = self._require_tensor_sensors("body tensor state", device)
        if capabilities.execution is TensorExecution.HOST_BRIDGE:
            raise NotImplementedError(
                f"Entity '{self.name}' host-bridge body tensor reads require a "
                "scene-owned packed host-bridge plan; direct per-field/per-body reads "
                "would create scattered H2D transfers"
            )
        del layout

        fields: dict[str, torch.Tensor] = {}
        for field, prefix in _TENSOR_BODY_SENSOR_FIELDS:
            stacked = [
                self._sensor_tensor_view(
                    prefix + body_name,
                    capability="body tensor state",
                    device=resolved_device,
                    expected_width=_TENSOR_SENSOR_WIDTHS[field],
                    context=f"body '{body_name}' {field}",
                )
                for body_name in requested
            ]
            fields[field] = torch.stack(stacked, dim=1)
        return EntityTensorBodyStateView(
            body_names=requested,
            pos_w=fields["pos_w"],
            quat_w=fields["quat_w"],
            lin_vel_w=fields["lin_vel_w"],
            ang_vel_w=fields["ang_vel_w"],
        )

    def _resolve_ids(self, capability: str, names: tuple[str, ...], resolver) -> np.ndarray:
        try:
            values = resolver(names)
        except NotImplementedError as exc:
            raise self._capability_error(capability, str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"Entity '{self.name}' could not resolve {capability} names {list(names)} "
                f"on backend '{self._backend_type}': {exc}"
            ) from exc
        return _readonly_ids(
            values,
            expected=len(names),
            label=f"Entity '{self.name}' {capability}",
        )

    def _resolve_enumerated_ids(
        self, capability: str, names: tuple[str, ...], resolver
    ) -> np.ndarray:
        try:
            all_names = tuple(resolver())
        except NotImplementedError as exc:
            raise self._capability_error(capability, str(exc)) from exc
        invalid = [value for value in all_names if not isinstance(value, str)]
        if invalid:
            raise TypeError(
                f"Entity '{self.name}' {capability} name resolver on backend "
                f"'{self._backend_type}' returned non-string names: {invalid}"
            )
        nonempty_names = [value for value in all_names if value]
        if len(set(nonempty_names)) != len(nonempty_names):
            raise ValueError(
                f"Entity '{self.name}' {capability} name resolver on backend "
                f"'{self._backend_type}' returned duplicate names"
            )
        ids_by_name = {value: index for index, value in enumerate(all_names) if value}
        missing = [value for value in names if value not in ids_by_name]
        if missing:
            raise ValueError(
                f"Entity '{self.name}' could not resolve {capability} names {missing} on "
                f"backend '{self._backend_type}'; available={list(all_names)}"
            )
        return _readonly_ids(
            np.asarray([ids_by_name[value] for value in names], dtype=np.int32),
            expected=len(names),
            label=f"Entity '{self.name}' {capability}",
        )

    def _read_state(self, capability: str, getter, *args) -> np.ndarray:
        try:
            return np.asarray(getter(*args))
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error(capability, str(exc)) from exc

    def _read_state_view(self, backend: SimBackend, field: str, capability: str) -> np.ndarray:
        try:
            views = backend.get_state_views((field,), device=None)
            return _host_array(views[field])
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise self._capability_error(capability, str(exc)) from exc

    def _tracked_body_views(self, backend: SimBackend, names: tuple[str, ...], capability: str):
        try:
            return backend.get_tracked_body_views(names, device=None)
        except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise self._capability_error(capability, str(exc)) from exc

    def _validate_joint_state(
        self,
        backend: SimBackend,
        pos_ids: np.ndarray | None,
        vel_ids: np.ndarray | None,
    ) -> None:
        for capability, field, ids in (
            ("joint position state", "qpos", pos_ids),
            ("joint velocity state", "qvel", vel_ids),
        ):
            if ids is None:
                continue
            value = self._read_state_view(backend, field, capability)
            if value.ndim != 2 or value.shape[0] != backend.num_envs:
                raise ValueError(
                    f"Entity '{self.name}' capability '{capability}' on backend "
                    f"'{self._backend_type}' returned shape {value.shape}; expected "
                    f"({backend.num_envs}, num_dof)"
                )
            if ids.size and int(np.max(ids)) >= value.shape[1]:
                raise ValueError(
                    f"Entity '{self.name}' capability '{capability}' resolved index "
                    f"{int(np.max(ids))}, but backend '{self._backend_type}' returned "
                    f"only {value.shape[1]} columns"
                )

    def _validate_mapped_state_addresses(
        self,
        layout: Any,
        physical_entity: str | None,
        pos_ids: np.ndarray | None,
        vel_ids: np.ndarray | None,
        root_body_ids: np.ndarray | None,
        body_ids: np.ndarray | None,
    ) -> None:
        """Validate mapped joint and body addresses without reading live state.

        Cold DEVICE_RESIDENT construction checks joint columns against the
        immutable scene layout. Public body names bind scene model IDs to
        backend body-state rows, allowing selection validation after legacy
        host state slots are released and without copying CUDA state to host.
        """
        assert physical_entity is not None
        if pos_ids is not None and pos_ids.size and int(np.max(pos_ids)) >= layout.nq:
            raise ValueError(
                f"Entity '{self.name}' joint position index {int(np.max(pos_ids))} "
                f"exceeds mapped qpos width {layout.nq}"
            )
        if vel_ids is not None and vel_ids.size and int(np.max(vel_ids)) >= layout.nv:
            raise ValueError(
                f"Entity '{self.name}' joint velocity index {int(np.max(vel_ids))} "
                f"exceeds mapped qvel width {layout.nv}"
            )

        # SceneLayout body IDs are model addresses and may include unowned world
        # rows. Backend body IDs address public body-state storage and need not
        # use the same origin. Bind the two cold-path layouts by public name,
        # then keep using backend rows for state reads, reset and randomization.
        layout_body_names = tuple(
            f"{entity.name}/{body_name}"
            for entity in layout.entities
            for body_name in entity.body_names
        )
        layout_body_ids = layout.get_body_ids(layout_body_names)
        body_state_rows = self._resolve_ids(
            "mapped body state", layout_body_names, self._backend.get_body_ids
        )
        body_state_width = int(np.max(body_state_rows)) + 1 if body_state_rows.size else 0
        row_by_layout_id = dict(zip(layout_body_ids, body_state_rows, strict=True))
        for label, ids in (("root body", root_body_ids), ("body", body_ids)):
            if ids is not None and ids.size and int(np.max(ids)) >= body_state_width:
                raise ValueError(
                    f"Entity '{self.name}' {label} row {int(np.max(ids))} exceeds "
                    f"mapped body-state count {body_state_width}"
                )
        if root_body_ids is not None and len(root_body_ids) != 1:
            raise ValueError(f"Entity '{self.name}' root body selection must contain one row")

        selections = (
            (
                "root body",
                (self.root_body_name,) if self.root_body_name is not None else None,
                root_body_ids,
            ),
            ("body", self._body_names, body_ids),
        )
        for label, names, ids in selections:
            if ids is None:
                continue
            assert names is not None
            expected_rows = np.asarray(
                [row_by_layout_id[body_id] for body_id in layout.get_body_ids(names)],
                dtype=np.intp,
            )
            if not np.array_equal(ids, expected_rows):
                raise ValueError(
                    f"Entity '{self.name}' selected {label} rows {ids.tolist()}; "
                    f"mapped body-state layout declares {expected_rows.tolist()}"
                )

    def _validate_body_state(
        self,
        backend: SimBackend,
        root_body_name: str | None,
        body_names: tuple[str, ...] | None,
    ) -> None:
        """Validate that construction resolved every requested public body."""
        declared_names = ((root_body_name,) if root_body_name is not None else ()) + (
            body_names or ()
        )
        if not declared_names:
            return

    def _materialize_actuator_ctrl_range(
        self, backend: SimBackend, actuator_ids: np.ndarray | None
    ) -> np.ndarray | None:
        if actuator_ids is None:
            return None
        ranges = self._read_state("actuator control range", backend.get_actuator_ctrl_range)
        expected = (backend.num_actuators, 2)
        if ranges.shape != expected:
            raise ValueError(
                f"Entity '{self.name}' capability 'actuator control range' on backend "
                f"'{self._backend_type}' returned shape {ranges.shape}; expected {expected}"
            )
        selected = np.array(ranges[_as_column_index(actuator_ids)], copy=True)
        selected.setflags(write=False)
        return selected

    def _materialize_default_joint_pos(
        self,
        backend: SimBackend,
        joint_pos_ids: np.ndarray | None,
        default_qpos: np.ndarray | None,
    ) -> np.ndarray | None:
        if joint_pos_ids is None:
            return None
        if self._entity_defaults is not None:
            return self._selected_entity_default_joints("joint_positions")
        assert self._reset_joint_qpos_ids is not None
        full_qpos = self._read_state_view(backend, "qpos", "joint position state")
        current = full_qpos[:, _as_column_index(self._reset_joint_qpos_ids)]
        if default_qpos is None:
            defaults = self._read_state("default joint position", backend.get_default_dof_pos)
            if defaults.ndim != 1:
                raise ValueError(
                    f"Entity '{self.name}' capability 'default joint position' on backend "
                    f"'{self._backend_type}' returned shape {defaults.shape}; expected "
                    "a 1-D backend DoF layout"
                )
            if joint_pos_ids.size and int(np.max(joint_pos_ids)) >= defaults.size:
                raise ValueError(
                    f"Entity '{self.name}' default joint-position layout on backend "
                    f"'{self._backend_type}' resolved index {int(np.max(joint_pos_ids))} "
                    f"outside width {defaults.size}"
                )
            selected = np.asarray(defaults[_as_column_index(joint_pos_ids)])
        else:
            assert self._joint_names is not None
            defaults = self._validate_root_default_vector(default_qpos, "selected default qpos")
            resolved_qpos_ids = self._reset_joint_qpos_ids
            if resolved_qpos_ids.size and int(np.max(resolved_qpos_ids)) >= defaults.size:
                raise ValueError(
                    f"Entity '{self.name}' default qpos layout exceeds backend "
                    f"'{self._backend_type}' width {defaults.size}: {resolved_qpos_ids.tolist()}"
                )
            selected = np.asarray(defaults[_as_column_index(resolved_qpos_ids)])
            self._reset_joint_qpos_ids = resolved_qpos_ids
        materialized = np.broadcast_to(
            selected,
            (backend.num_envs, len(joint_pos_ids)),
        ).astype(current.dtype, copy=True)
        materialized.setflags(write=False)
        return materialized

    def _materialize_soft_joint_pos_limits(
        self,
        backend: SimBackend,
        joint_pos_ids: np.ndarray | None,
    ) -> np.ndarray | None:
        if joint_pos_ids is None:
            return None
        if self._physical_entity is not None:
            result = np.asarray(backend.get_joint_range(names=self._joint_names)).copy()
            result.setflags(write=False)
            return result
        try:
            named_ranges = backend.get_joint_range(names=self._joint_names)
        except NotImplementedError:
            pass
        else:
            if named_ranges is None:
                return None
            result = np.asarray(named_ranges).copy()
            result.setflags(write=False)
            return result
        try:
            raw_ranges = backend.get_joint_range()
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error("joint position limits", str(exc)) from exc
        if raw_ranges is None:
            return None
        ranges = np.asarray(raw_ranges)
        if ranges.ndim != 2 or ranges.shape[1] != 2:
            raise ValueError(
                f"Entity '{self.name}' capability 'joint position limits' on backend "
                f"'{self._backend_type}' returned shape {ranges.shape}; expected (num_dof, 2)"
            )
        if joint_pos_ids.size and int(np.max(joint_pos_ids)) >= ranges.shape[0]:
            raise ValueError(
                f"Entity '{self.name}' capability 'joint position limits' resolved index "
                f"{int(np.max(joint_pos_ids))}, but backend '{self._backend_type}' returned "
                f"only {ranges.shape[0]} rows"
            )
        selected = np.array(ranges[_as_column_index(joint_pos_ids)], copy=True)
        selected.setflags(write=False)
        return selected

    def _materialize_root_state(
        self,
        backend: SimBackend,
        root_body_name: str | None,
        default_qpos: np.ndarray | None,
    ) -> tuple[RootStateLayout | None, np.ndarray | None, str | None]:
        if root_body_name is None:
            return None, None, "root_body_name was not declared in EntityCfg"
        if self._entity_defaults is not None:
            defaults = self._entity_defaults
            value = np.concatenate((defaults["root_pose"], defaults["root_velocity"]), axis=1)
            value.setflags(write=False)
            return None, value, None
        try:
            layout = backend.get_root_state_layout(root_body_name)
        except (AttributeError, NotImplementedError) as exc:
            return None, None, str(exc)
        if not isinstance(layout, RootStateLayout):
            raise TypeError(
                f"Entity '{self.name}' capability 'root-state layout' on backend "
                f"'{self._backend_type}' must return RootStateLayout, got "
                f"{type(layout).__name__}"
            )
        try:
            qpos = backend.get_default_qpos() if default_qpos is None else default_qpos
            qvel = backend.get_init_qvel()
        except (AttributeError, NotImplementedError) as exc:
            return None, None, str(exc)
        qpos_default = self._validate_root_default_vector(qpos, "default qpos")
        qvel_default = self._validate_root_default_vector(qvel, "initial qvel")
        qpos_indices = np.asarray(layout.qpos_indices, dtype=np.intp)
        qvel_indices = np.asarray(layout.qvel_indices, dtype=np.intp)
        if np.any(qpos_indices >= qpos_default.size):
            raise ValueError(
                f"Entity '{self.name}' root qpos layout exceeds backend "
                f"'{self._backend_type}' width {qpos_default.size}: {qpos_indices.tolist()}"
            )
        if np.any(qvel_indices >= qvel_default.size):
            raise ValueError(
                f"Entity '{self.name}' root qvel layout exceeds backend "
                f"'{self._backend_type}' width {qvel_default.size}: {qvel_indices.tolist()}"
            )

        pose = np.asarray(qpos_default[qpos_indices])
        quaternion = pose[3:7]
        norm = float(np.linalg.norm(quaternion))
        if not np.isclose(norm, 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"Entity '{self.name}' default root quaternion on backend "
                f"'{self._backend_type}' must be unit length; norm={norm}"
            )
        generalized_velocity = np.asarray(qvel_default[qvel_indices])
        velocity_w = np.array(generalized_velocity, copy=True)
        velocity_w[3:6] = np_quat_apply(quaternion, generalized_velocity[3:6])
        root_state = np.concatenate((pose, velocity_w))
        materialized = np.broadcast_to(root_state, (backend.num_envs, 13)).copy()
        materialized.setflags(write=False)
        return layout, materialized, None

    def _validate_root_default_vector(self, value: np.ndarray, capability: str) -> np.ndarray:
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"Entity '{self.name}' capability '{capability}' on backend "
                f"'{self._backend_type}' must return np.ndarray, got {type(value).__name__}"
            )
        if value.ndim != 1 or not np.issubdtype(value.dtype, np.floating):
            raise TypeError(
                f"Entity '{self.name}' capability '{capability}' on backend "
                f"'{self._backend_type}' must be a 1-D floating array; got "
                f"shape={value.shape}, dtype={value.dtype}"
            )
        if not np.isfinite(value).all():
            raise ValueError(
                f"Entity '{self.name}' capability '{capability}' on backend "
                f"'{self._backend_type}' returned NaN or Inf"
            )
        return value

    def _materialize_default_joint_vel(
        self, backend: SimBackend, joint_vel_ids: np.ndarray | None
    ) -> np.ndarray | None:
        if joint_vel_ids is None:
            return None
        if self._entity_defaults is not None:
            return self._selected_entity_default_joints("joint_velocities")
        current = self._read_state_view(backend, "qvel", "joint velocity state")
        materialized = np.zeros(
            (backend.num_envs, len(joint_vel_ids)),
            dtype=current.dtype,
        )
        materialized.setflags(write=False)
        return materialized

    def _selected_entity_default_joints(self, field: str) -> np.ndarray:
        assert self._reset_state is not None and self._reset_state.scene_layout is not None
        assert self._physical_entity is not None and self._entity_defaults is not None
        owner = self._reset_state.scene_layout.get_entity(self._physical_entity)
        names = [joint.name for joint in owner.joints]
        selected = [names.index(name.split("/", 1)[1]) for name in self._joint_names or ()]
        result = self._entity_defaults[field][:, selected].copy()
        result.setflags(write=False)
        return result

    def _materialize_gravity_vector(
        self,
        backend: SimBackend,
        root_body_name: str | None,
        *,
        entity_defaults: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray | None:
        if root_body_name is None:
            return None
        gravity = np.zeros((backend.num_envs, 3), dtype=np.float32)
        gravity[:, 2] = -1.0
        gravity.setflags(write=False)
        return gravity

    def _materialize_joint_actuator_mapping(
        self, backend: SimBackend, actuator_ids: np.ndarray | None
    ) -> tuple[tuple[str, ...] | None, np.ndarray | None]:
        if actuator_ids is None or self._joint_names is None:
            return None, None
        try:
            all_target_names = tuple(backend.get_actuator_joint_names())
        except NotImplementedError as exc:
            raise self._capability_error("actuator target joint", str(exc)) from exc
        if len(all_target_names) != backend.num_actuators:
            raise ValueError(
                f"Entity '{self.name}' capability 'actuator target joint' on backend "
                f"'{self._backend_type}' returned {len(all_target_names)} names for "
                f"{backend.num_actuators} actuators"
            )
        target_names = tuple(all_target_names[int(index)] for index in actuator_ids)
        if any(not isinstance(name, str) or not name for name in target_names):
            raise ValueError(
                f"Entity '{self.name}' actuator target joint names must be non-empty strings; "
                f"got {target_names}"
            )
        if len(set(target_names)) != len(target_names):
            raise ValueError(
                f"Entity '{self.name}' actuator target joints must be unique for position "
                f"control; got {target_names}"
            )
        joint_index_by_name = {name: index for index, name in enumerate(self._joint_names)}
        missing = [name for name in target_names if name not in joint_index_by_name]
        if missing:
            raise ValueError(
                f"Entity '{self.name}' actuators target joints outside its declared joint "
                f"partition on backend '{self._backend_type}': {missing}"
            )
        joint_to_actuator = np.full(len(self._joint_names), -1, dtype=np.int32)
        for actuator_local_id, joint_name in enumerate(target_names):
            joint_to_actuator[joint_index_by_name[joint_name]] = actuator_local_id
        joint_to_actuator.setflags(write=False)
        return target_names, joint_to_actuator

    def _require_names(self, kind: str, names: tuple[str, ...] | None) -> tuple[str, ...]:
        if names is None:
            raise self._capability_error(kind, "the namespace was not declared in EntityCfg")
        return names

    def _unsupported_names(self, kind: str) -> NoReturn:
        raise self._capability_error(kind, "SimBackend does not declare this namespace")

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._require_names("joint", self._joint_names)

    @property
    def body_names(self) -> tuple[str, ...]:
        return self._require_names("body", self._body_names)

    @property
    def geom_names(self) -> tuple[str, ...]:
        return self._require_names("geom", self._geom_names)

    @property
    def site_names(self) -> tuple[str, ...]:
        return self._require_names("site", self._site_names)

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return self._require_names("actuator", self._actuator_names)

    @property
    def tendon_names(self) -> tuple[str, ...]:
        return self._unsupported_names("tendon")

    @property
    def camera_names(self) -> tuple[str, ...]:
        return self._unsupported_names("camera")

    @property
    def light_names(self) -> tuple[str, ...]:
        return self._unsupported_names("light")

    @property
    def material_names(self) -> tuple[str, ...]:
        return self._unsupported_names("material")

    @property
    def texture_names(self) -> tuple[str, ...]:
        return self._unsupported_names("texture")

    @property
    def pair_names(self) -> tuple[str, ...]:
        return self._unsupported_names("pair")

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def num_bodies(self) -> int:
        return len(self.body_names)

    @property
    def num_geoms(self) -> int:
        return len(self.geom_names)

    @property
    def num_sites(self) -> int:
        return len(self.site_names)

    @property
    def num_actuators(self) -> int:
        return len(self.actuator_names)

    @property
    def num_tendons(self) -> int:
        return len(self.tendon_names)

    @property
    def num_cameras(self) -> int:
        return len(self.camera_names)

    @property
    def num_lights(self) -> int:
        return len(self.light_names)

    @property
    def num_materials(self) -> int:
        return len(self.material_names)

    @property
    def num_textures(self) -> int:
        return len(self.texture_names)

    @property
    def num_pairs(self) -> int:
        return len(self.pair_names)

    def _find(
        self,
        kind: str,
        names: tuple[str, ...] | None,
        keys: str | Sequence[str],
        preserve_order: bool,
    ) -> tuple[list[int], list[str]]:
        return _resolve_matching_names(keys, self._require_names(kind, names), preserve_order)

    def find_joints(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return self._find("joint", self._joint_names, keys, preserve_order)

    def find_joints_by_actuator_names(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        """Resolve actuator-target joint patterns in natural or key order.

        With ``preserve_order=False`` (default) matched joints follow the
        entity's natural joint order; with ``preserve_order=True`` they follow
        the order of the ``keys`` patterns (mjlab ``BaseActionCfg.preserve_order``
        semantics on the joint transmission path).
        """
        target_names = self._actuator_target_joint_names
        if target_names is None:
            raise self._capability_error(
                "actuator target joint",
                "joint_names and actuator_names must both be declared in EntityCfg",
            )
        target_set = set(target_names)
        natural_ids = [index for index, name in enumerate(self.joint_names) if name in target_set]
        natural_names = [self.joint_names[index] for index in natural_ids]
        matched_ids, matched_names = _resolve_matching_names(keys, natural_names, preserve_order)
        return [natural_ids[index] for index in matched_ids], matched_names

    def set_joint_position_target(
        self,
        target: np.ndarray | torch.Tensor,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Map entity-local joint targets to the env-owned actuator control buffer."""
        joint_to_actuator = self._joint_to_actuator_local
        if joint_to_actuator is None:
            raise self._capability_error(
                "joint position target",
                "joint-to-actuator metadata was not materialized",
            )
        local_joint_ids = self._normalize_local_joint_ids(
            joint_ids,
            capability="joint position target",
        )
        actuator_ids = joint_to_actuator[local_joint_ids]
        if np.any(actuator_ids < 0):
            passive_names = [
                self.joint_names[int(index)] for index in local_joint_ids[actuator_ids < 0]
            ]
            raise NotImplementedError(
                f"Entity '{self.name}' capability 'joint position target' is unavailable "
                f"for passive joints on backend '{self._backend_type}': {passive_names}"
            )
        self.data.write_ctrl(target, env_ids, actuator_ids=actuator_ids)

    def set_full_width_joint_position_target(self, target: torch.Tensor) -> None:
        """Fuse the canonical all-joints/all-rows position target publication.

        ``target`` is in the entity's natural joint order. This method resolves
        the immutable joint-to-actuator mapping once on the cold path and
        writes directly into the full Torch control plane, avoiding separate
        index selection and control scatter kernels. Partial/reordered targets
        use ``set_joint_position_target``.
        """
        joint_to_actuator = self._joint_to_actuator_local
        if joint_to_actuator is None:
            raise self._capability_error(
                "joint position target",
                "joint-to-actuator metadata was not materialized",
            )
        joint_count = len(self.joint_names)
        if joint_count == 0 or joint_to_actuator.shape != (joint_count,):
            raise ValueError(
                f"Entity '{self.name}' full-width position target requires a one-actuator "
                f"mapping for all {joint_count} joints"
            )
        if np.any(joint_to_actuator < 0):
            passive_names = [
                self.joint_names[int(i)] for i in np.flatnonzero(joint_to_actuator < 0)
            ]
            raise NotImplementedError(
                f"Entity '{self.name}' capability 'joint position target' is unavailable "
                f"for passive joints on backend '{self._backend_type}': {passive_names}"
            )
        if target.dtype != torch.float32:
            raise TypeError("full-width joint position target must be float32")
        control = self._require_tensor_control_buffer_public()
        if target.device != control.device:
            raise ValueError(
                f"full-width joint position target must live on {control.device}, got {target.device}"
            )
        if tuple(target.shape) != (control.shape[0], joint_count):
            raise ValueError(
                f"full-width joint position target has shape {tuple(target.shape)}; "
                f"expected {(control.shape[0], joint_count)} in natural joint order"
            )
        if self._actuator_ids is None:
            raise self._capability_error(
                "actuator control write", "actuator_names were not declared in EntityCfg"
            )
        control_index, natural_index = self._full_width_control_indices(
            control, joint_to_actuator, joint_count
        )
        control[:, control_index] = target.index_select(1, natural_index)

    def _full_width_control_indices(
        self,
        control: torch.Tensor,
        joint_to_actuator: np.ndarray,
        joint_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._actuator_ids is not None
        if self._full_width_control_index_host is None:
            backend_to_natural = np.full(control.shape[1], -1, dtype=np.intp)
            backend_to_natural[self._actuator_ids[joint_to_actuator]] = np.arange(
                joint_count, dtype=np.intp
            )
            self._full_width_control_index_host = np.flatnonzero(backend_to_natural >= 0)
            self._full_width_natural_index_host = backend_to_natural[
                self._full_width_control_index_host
            ]
        if (
            self._full_width_control_index_tensor is None
            or self._full_width_natural_index_tensor is None
            or self._full_width_index_device != control.device
        ):
            self._full_width_control_index_tensor = torch.from_numpy(
                self._full_width_control_index_host
            ).to(device=control.device)
            self._full_width_natural_index_tensor = torch.from_numpy(
                self._full_width_natural_index_host
            ).to(device=control.device)
            self._full_width_index_device = control.device
        return (
            self._full_width_control_index_tensor,
            self._full_width_natural_index_tensor,
        )

    def _require_tensor_control_buffer_public(self) -> torch.Tensor:
        control = self.data.control_buffer
        if not isinstance(control, torch.Tensor):
            raise NotImplementedError(
                f"Entity '{self.name}' full-width tensor target requires a Torch control plane"
            )
        return control

    def _set_joint_control_target(
        self,
        target: np.ndarray,
        joint_ids: np.ndarray | Sequence[int] | slice | None,
        env_ids: torch.Tensor | slice | None,
        *,
        capability: str,
    ) -> None:
        """Map a joint target to the entity-owned actuator control buffer.

        The action term selects the semantic transmission while this helper
        owns only the stable joint-to-actuator mapping and validation. The
        backend remains responsible for interpreting each actuator's control
        signal, and no backend-private model access is needed in the manager
        hot path.
        """
        joint_to_actuator = self._joint_to_actuator_local
        if joint_to_actuator is None:
            raise self._capability_error(
                capability, "joint-to-actuator metadata was not materialized"
            )
        local_joint_ids = self._normalize_local_joint_ids(joint_ids, capability=capability)
        actuator_ids = joint_to_actuator[local_joint_ids]
        if np.any(actuator_ids < 0):
            passive_names = [
                self.joint_names[int(index)] for index in local_joint_ids[actuator_ids < 0]
            ]
            raise NotImplementedError(
                f"Entity '{self.name}' capability '{capability}' is unavailable "
                f"for passive joints on backend '{self._backend_type}': {passive_names}"
            )
        self.data.write_ctrl(target, env_ids, actuator_ids=actuator_ids)

    def set_joint_velocity_target(
        self,
        target: np.ndarray,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Map joint velocity targets to the entity actuator control buffer."""
        self._set_joint_control_target(
            target,
            joint_ids,
            env_ids,
            capability="joint velocity target",
        )

    def set_joint_effort_target(
        self,
        target: np.ndarray,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Map joint effort (torque) targets to the actuator control buffer."""
        self._set_joint_control_target(
            target,
            joint_ids,
            env_ids,
            capability="joint effort target",
        )

    def bind_body_state_copy(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
    ) -> BodyStateCopyFn:
        """Bind entity-local body columns to the public tracked-view contract."""
        if self._body_ids is None:
            raise self._capability_error(
                "body-state copy",
                "body_names were not declared in EntityCfg",
            )
        local_ids = self._normalize_local_body_ids(body_ids, capability="body-state copy")
        if local_ids.size == 0:
            raise ValueError(f"Entity '{self.name}' body-state copy selected no bodies")
        assert self._body_names is not None
        selected_names = tuple(self._body_names[int(index)] for index in local_ids)

        def copy_body_state(
            out_pos: np.ndarray,
            out_quat: np.ndarray,
            out_lin_vel: np.ndarray,
            out_ang_vel: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            views = self._backend.get_tracked_body_views(selected_names, device=None)
            np.copyto(out_pos, _host_array(views.pos_w))
            np.copyto(out_quat, _host_array(views.quat_w))
            np.copyto(out_lin_vel, _host_array(views.lin_vel_w))
            np.copyto(out_ang_vel, _host_array(views.ang_vel_w))
            return out_pos, out_quat, out_lin_vel, out_ang_vel

        return copy_body_state

    def write_root_state_to_sim(
        self,
        root_state: torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Stage a 13-D world-frame root state in the active reset transaction."""
        if self._physical_entity is not None:
            if root_state.ndim != 2 or root_state.shape[1] != 13:
                raise ValueError("root_state must have 13 columns")
            self._stage_entity_write(
                env_ids, root_pose=root_state[:, :7], root_velocity=root_state[:, 7:]
            )
            return
        reset_state, layout = self._require_root_state_write()
        resolved_env_ids = self._normalize_reset_env_ids(env_ids)
        reset_state.write_root_state(
            resolved_env_ids,
            layout,
            root_state,
            term_name=f"{self.name}.write_root_state_to_sim",
        )

    def write_root_state_tensor_to_sim(
        self,
        root_state: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> None:
        """Stage a full-width device-resident 13-D world-frame root state."""
        if self._physical_entity is not None:
            assert self._reset_state is not None
            assert self._reset_state.scene_layout is not None
            owner = self._reset_state.scene_layout.get_entity(self._physical_entity)
            layout = RootStateLayout(
                qpos_indices=tuple(owner.root_qpos_indices),
                qvel_indices=tuple(owner.root_qvel_indices),
            )
            self._reset_state.write_root_state_tensor(
                reset_mask,
                layout,
                root_state.contiguous(),
                term_name=f"{self.name}.write_root_state_tensor_to_sim",
            )
            return
        reset_state, layout = self._require_root_state_write()
        reset_state.write_root_state_tensor(
            reset_mask,
            layout,
            root_state,
            term_name=f"{self.name}.write_root_state_tensor_to_sim",
        )

    def write_motion_state_tensor_to_sim(
        self,
        root_state: torch.Tensor,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> None:
        """Stage one full-width motion root and joint state."""
        if self._physical_entity is not None:
            raise NotImplementedError(
                "mapped entity tensor motion-state reset requires a public entity transaction"
            )
        reset_state, layout = self._require_root_state_write()
        if self._joint_names is None:
            raise self._capability_error(
                "tensor reset motion-state write",
                "joint_names were not declared in EntityCfg",
            )
        self._materialize_reset_joint_indices()
        assert self._reset_joint_qpos_ids is not None
        assert self._reset_joint_qvel_ids is not None
        reset_state.write_motion_state_tensor(
            reset_mask,
            layout,
            self._reset_joint_qpos_ids,
            self._reset_joint_qvel_ids,
            root_state,
            position,
            velocity,
            term_name=f"{self.name}.write_motion_state_tensor_to_sim",
        )

    @property
    def reset_state_tensor_active(self) -> bool:
        """Whether the active env-owned reset transaction composes device tensor rows.

        Manager terms probe this before choosing the device-resident DR staging
        path: a host-composed reset (including the packed host bridge and the
        NumPy ``scoped_device_tensor`` commit) must keep the NumPy write path.
        """
        return self._reset_state is not None and self._reset_state.tensor_active

    def bind_actuator_gain_write(
        self,
        actuator_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """Bind selected actuator columns and immutable gain defaults on the cold path."""
        if self._reset_state is None:
            raise self._capability_error(
                "reset actuator-gain write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        if self._actuator_ids is None:
            raise self._capability_error(
                "reset actuator-gain write",
                "actuator_names were not declared in EntityCfg",
            )
        local_ids = self._normalize_local_actuator_ids(
            actuator_ids,
            capability="reset actuator-gain write",
        )
        if local_ids.size == 0:
            raise ValueError(
                f"Entity '{self.name}' reset actuator-gain write selected no actuators"
            )
        backend_ids = self._actuator_ids[local_ids]
        _, default_kp, default_kd = self._reset_state.bind_actuator_gain_write(
            backend_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return local_ids, default_kp, default_kd

    def write_actuator_gains_to_sim(
        self,
        kp: torch.Tensor,
        kd: torch.Tensor,
        actuator_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "pd_gains",
    ) -> None:
        """Stage entity-local actuator gains in the active reset transaction."""
        if self._reset_state is None or self._actuator_ids is None:
            raise self._capability_error(
                "reset actuator-gain write",
                "actuator metadata or the env-owned reset transaction was not materialized",
            )
        local_ids = self._normalize_local_actuator_ids(
            actuator_ids,
            capability="reset actuator-gain write",
        )
        resolved_env_ids = self._normalize_reset_env_ids(env_ids)
        self._reset_state.write_actuator_gains(
            resolved_env_ids,
            self._actuator_ids[local_ids],
            kp,
            kd,
            term_name=f"{term_name}:{self.name}",
        )

    def write_actuator_gains_tensor_mask(
        self,
        reset_mask: torch.Tensor,
        kp: torch.Tensor,
        kd: torch.Tensor,
        actuator_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str = "pd_gains",
    ) -> None:
        """Stage full-width actuator gains selected by the transaction mask."""
        if self._reset_state is None or self._actuator_ids is None:
            raise self._capability_error(
                "reset actuator-gain write",
                "actuator metadata or the env-owned reset transaction was not materialized",
            )
        local_ids = self._normalize_local_actuator_ids(
            actuator_ids,
            capability="reset actuator-gain write",
        )
        backend_ids = self._actuator_ids[local_ids]
        owner_name = f"{term_name}:{self.name}"
        self._reset_state.write_randomization_tensor_mask(
            RESET_TERM_KP,
            reset_mask,
            backend_ids,
            kp,
            term_name=owner_name,
        )
        self._reset_state.write_randomization_tensor_mask(
            RESET_TERM_KD,
            reset_mask,
            backend_ids,
            kd,
            term_name=owner_name,
        )

    def bind_geom_size_write(
        self,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bind entity-local geom_size columns and immutable defaults."""
        transaction, local_ids, model_ids = self._reset_model_field_ids(
            "geom",
            geom_ids,
            term_name=term_name,
        )
        _, defaults = transaction.bind_geom_size_write(
            model_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return self._readonly_local_binding(local_ids, defaults)

    def write_geom_size_to_sim(
        self,
        values: torch.Tensor,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "geom_size",
    ) -> None:
        """Stage geom_size values through the reset transaction."""
        transaction, _, model_ids = self._reset_model_field_ids(
            "geom",
            geom_ids,
            term_name=term_name,
        )
        transaction.write_geom_size(
            self._normalize_reset_env_ids(env_ids),
            model_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_geom_solref_write(
        self,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bind entity-local geom_solref columns and immutable defaults."""
        transaction, local_ids, model_ids = self._reset_model_field_ids(
            "geom",
            geom_ids,
            term_name=term_name,
        )
        _, defaults = transaction.bind_geom_solref_write(
            model_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return self._readonly_local_binding(local_ids, defaults)

    def write_geom_solref_to_sim(
        self,
        values: torch.Tensor,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "geom_solref",
    ) -> None:
        """Stage geom_solref values through the reset transaction."""
        transaction, _, model_ids = self._reset_model_field_ids(
            "geom",
            geom_ids,
            term_name=term_name,
        )
        transaction.write_geom_solref(
            self._normalize_reset_env_ids(env_ids),
            model_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_geom_solimp_write(
        self,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bind entity-local geom_solimp columns and immutable defaults."""
        transaction, local_ids, model_ids = self._reset_model_field_ids(
            "geom",
            geom_ids,
            term_name=term_name,
        )
        _, defaults = transaction.bind_geom_solimp_write(
            model_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return self._readonly_local_binding(local_ids, defaults)

    def write_geom_solimp_to_sim(
        self,
        values: torch.Tensor,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "geom_solimp",
    ) -> None:
        """Stage geom_solimp values through the reset transaction."""
        transaction, _, model_ids = self._reset_model_field_ids(
            "geom",
            geom_ids,
            term_name=term_name,
        )
        transaction.write_geom_solimp(
            self._normalize_reset_env_ids(env_ids),
            model_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_joint_damping_write(
        self,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bind entity-local joint_damping columns and immutable defaults."""
        transaction, local_ids, model_ids = self._reset_model_field_ids(
            "joint",
            joint_ids,
            term_name=term_name,
        )
        _, defaults = transaction.bind_dof_damping_write(
            model_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return self._readonly_local_binding(local_ids, defaults)

    def write_joint_damping_to_sim(
        self,
        values: torch.Tensor,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "joint_damping",
    ) -> None:
        """Stage joint_damping values through the reset transaction."""
        transaction, _, model_ids = self._reset_model_field_ids(
            "joint",
            joint_ids,
            term_name=term_name,
        )
        transaction.write_dof_damping(
            self._normalize_reset_env_ids(env_ids),
            model_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_joint_frictionloss_write(
        self,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bind entity-local joint_frictionloss columns and immutable defaults."""
        transaction, local_ids, model_ids = self._reset_model_field_ids(
            "joint",
            joint_ids,
            term_name=term_name,
        )
        _, defaults = transaction.bind_dof_frictionloss_write(
            model_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return self._readonly_local_binding(local_ids, defaults)

    def write_joint_frictionloss_to_sim(
        self,
        values: torch.Tensor,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "joint_frictionloss",
    ) -> None:
        """Stage joint_frictionloss values through the reset transaction."""
        transaction, _, model_ids = self._reset_model_field_ids(
            "joint",
            joint_ids,
            term_name=term_name,
        )
        transaction.write_dof_frictionloss(
            self._normalize_reset_env_ids(env_ids),
            model_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def _reset_model_field_ids(
        self,
        kind: str,
        ids: np.ndarray | Sequence[int] | slice | None,
        *,
        term_name: str,
    ) -> tuple[ResetStateTransaction, np.ndarray, np.ndarray]:
        if self._reset_state is None:
            raise self._capability_error(term_name, "no env-owned reset transaction")
        if kind == "geom":
            if self._geom_ids is None:
                raise self._capability_error(term_name, "geom names were not declared")
            local_ids = self._normalize_local_geom_ids(ids, capability=term_name)
            model_ids = self._geom_ids[local_ids]
        else:
            local_ids = self._normalize_local_joint_ids(ids, capability=term_name)
            model_ids = self._materialize_joint_model_dof_ids()[local_ids]
        if local_ids.size == 0:
            raise ValueError(f"Entity '{self.name}' {term_name} selected no {kind}s")
        return self._reset_state, local_ids, model_ids

    def bind_mocap_pose_write(self, body_name: str, *, term_name: str) -> np.ndarray:
        """Bind an explicitly named mocap body, independently of the floating root."""
        if self._reset_state is None:
            raise self._capability_error(term_name, "no env-owned reset transaction")
        if body_name not in self.body_names:
            raise ValueError(f"Entity '{self.name}' does not expose mocap body {body_name!r}")
        if self._mocap_body_name is not None and self._mocap_body_name != body_name:
            raise ValueError(
                f"Entity '{self.name}' already bound mocap body {self._mocap_body_name!r}"
            )
        binding = self._reset_state.bind_mocap_pose(body_name)
        self._mocap_body_name = body_name
        return binding.default_pose.copy()

    def read_mocap_pose(self) -> np.ndarray:
        """Read full-batch mocap poses, including pending reset writes."""
        if self._reset_state is None or self._mocap_body_name is None:
            raise RuntimeError(f"Entity '{self.name}' must bind its mocap pose before reading")
        return self._reset_state.read_mocap_pose(self._mocap_body_name)

    def write_mocap_pose_to_sim(
        self,
        poses: np.ndarray,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "mocap_pose",
    ) -> None:
        """Stage poses to commit after the ordinary reset state upload."""
        if self._reset_state is None or self._mocap_body_name is None:
            raise RuntimeError(f"Entity '{self.name}' must bind its mocap pose before writing")
        self._reset_state.write_mocap_pose(
            self._mocap_body_name,
            self._normalize_reset_env_ids(env_ids),
            poses,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_joint_armature_write(
        self,
        joint_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bind entity-local joints and immutable default DOF armatures."""
        if self._reset_state is None:
            raise self._capability_error(
                "reset joint-armature write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        model_dof_ids = self._materialize_joint_model_dof_ids()
        local_ids = self._normalize_local_joint_ids(
            joint_ids,
            capability="reset joint-armature write",
        )
        if local_ids.size == 0:
            raise ValueError(f"Entity '{self.name}' reset joint-armature write selected no joints")
        _, defaults = self._reset_state.bind_dof_armature_write(
            model_dof_ids[local_ids],
            term_name=f"{term_name}:{self.name}",
        )
        return torch.as_tensor(local_ids), defaults

    def write_joint_armature_to_sim(
        self,
        values: torch.Tensor,
        joint_ids: torch.Tensor | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "joint_armature",
    ) -> None:
        """Stage selected entity joint armatures in the active reset transaction."""
        if self._reset_state is None:
            raise self._capability_error(
                "reset joint-armature write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        model_dof_ids = self._materialize_joint_model_dof_ids()
        local_ids = self._normalize_local_joint_ids(
            joint_ids,
            capability="reset joint-armature write",
        )
        self._reset_state.write_dof_armature(
            self._normalize_reset_env_ids(env_ids),
            model_dof_ids[local_ids],
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def write_joint_armature_tensor_mask(
        self,
        reset_mask: torch.Tensor,
        values: torch.Tensor,
        joint_ids: torch.Tensor | Sequence[int] | slice | None = None,
        *,
        term_name: str = "joint_armature",
    ) -> None:
        """Stage full-width joint armatures selected by the transaction mask.

        Fixed-shape counterpart of :meth:`write_joint_armature_to_sim` for the
        ``ResetSelection`` reset dispatch: ``values`` must be a contiguous
        float32 tensor of shape ``(num_envs, selected_joints)`` on the packed
        reset device; the transaction validates width, dtype, and device.
        """
        if self._reset_state is None:
            raise self._capability_error(
                "reset joint-armature write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        model_dof_ids = self._materialize_joint_model_dof_ids()
        local_ids = self._normalize_local_joint_ids(
            joint_ids,
            capability="reset joint-armature write",
        )
        self._reset_state.write_randomization_tensor_mask(
            RESET_TERM_DOF_ARMATURE,
            reset_mask,
            model_dof_ids[local_ids],
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_geom_friction_write(
        self,
        geom_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bind entity-local geoms and immutable default friction vectors."""
        if self._reset_state is None or self._geom_ids is None:
            raise self._capability_error(
                "reset geom-friction write",
                "geom metadata or the env-owned reset transaction was not materialized",
            )
        local_ids = self._normalize_local_geom_ids(
            geom_ids,
            capability="reset geom-friction write",
        )
        if local_ids.size == 0:
            raise ValueError(f"Entity '{self.name}' reset geom-friction write selected no geoms")
        _, defaults = self._reset_state.bind_geom_friction_write(
            self._geom_ids[local_ids],
            term_name=f"{term_name}:{self.name}",
        )
        return torch.as_tensor(local_ids), defaults

    def write_geom_friction_to_sim(
        self,
        values: torch.Tensor,
        geom_ids: torch.Tensor | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "geom_friction",
    ) -> None:
        """Stage selected entity geom friction in the active reset transaction."""
        if self._reset_state is None or self._geom_ids is None:
            raise self._capability_error(
                "reset geom-friction write",
                "geom metadata or the env-owned reset transaction was not materialized",
            )
        local_ids = self._normalize_local_geom_ids(
            geom_ids,
            capability="reset geom-friction write",
        )
        self._reset_state.write_geom_friction(
            self._normalize_reset_env_ids(env_ids),
            self._geom_ids[local_ids],
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def write_geom_friction_tensor_mask(
        self,
        reset_mask: torch.Tensor,
        values: torch.Tensor,
        geom_ids: torch.Tensor | Sequence[int] | slice | None = None,
        *,
        term_name: str = "geom_friction",
    ) -> None:
        """Stage full-width geom friction selected by the transaction mask.

        Fixed-shape counterpart of :meth:`write_geom_friction_to_sim` for the
        ``ResetSelection`` reset dispatch: ``values`` must be a contiguous
        float32 tensor of shape ``(num_envs, selected_geoms, 3)`` on the packed
        reset device; the transaction validates width, dtype, and device.
        """
        if self._reset_state is None or self._geom_ids is None:
            raise self._capability_error(
                "reset geom-friction write",
                "geom metadata or the env-owned reset transaction was not materialized",
            )
        local_ids = self._normalize_local_geom_ids(
            geom_ids,
            capability="reset geom-friction write",
        )
        self._reset_state.write_randomization_tensor_mask(
            RESET_TERM_GEOM_FRICTION,
            reset_mask,
            self._geom_ids[local_ids],
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_body_mass_write(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Bind entity-local body columns and immutable default masses."""
        reset_state, local_ids, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-mass write",
        )
        _, defaults = reset_state.bind_body_mass_write(
            backend_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return local_ids, defaults

    def write_body_mass_to_sim(
        self,
        values: torch.Tensor,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "randomize_rigid_body_mass",
    ) -> None:
        """Stage selected entity body masses in the active reset transaction."""
        reset_state, _, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-mass write",
        )
        reset_state.write_body_mass(
            self._normalize_reset_env_ids(env_ids),
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def record_startup_body_mass_to_sim(
        self,
        values: torch.Tensor,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "randomize_rigid_body_mass",
    ) -> None:
        """Stage a startup body-mass write and promote its committed baseline."""
        reset_state, _, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-mass write",
        )
        normalized_ids = self._normalize_reset_env_ids(env_ids)
        reset_state.write_body_mass(
            normalized_ids,
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )
        reset_state.record_startup_randomization(
            RESET_TERM_BODY_MASS,
            normalized_ids,
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_body_ipos_write(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Bind entity-local body columns and immutable inertial positions."""
        reset_state, local_ids, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-ipos write",
        )
        _, defaults = reset_state.bind_body_ipos_write(
            backend_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return local_ids, defaults

    def write_body_ipos_to_sim(
        self,
        values: torch.Tensor,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "randomize_rigid_body_com",
    ) -> None:
        """Stage selected entity body inertial positions in the reset transaction."""
        reset_state, _, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-ipos write",
        )
        reset_state.write_body_ipos(
            self._normalize_reset_env_ids(env_ids),
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def write_body_ipos_tensor_mask(
        self,
        reset_mask: torch.Tensor,
        values: torch.Tensor,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str = "randomize_rigid_body_com",
    ) -> None:
        """Stage full-width body inertial positions selected by the transaction mask.

        Fixed-shape counterpart of :meth:`write_body_ipos_to_sim` for the
        ``ResetSelection`` reset dispatch: ``values`` must be a contiguous
        float32 tensor of shape ``(num_envs, selected_bodies, 3)`` on the packed
        reset device; the transaction validates width, dtype, and device.
        """
        reset_state, _, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-ipos write",
        )
        reset_state.write_randomization_tensor_mask(
            RESET_TERM_BODY_IPOS,
            reset_mask,
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def record_startup_body_ipos_to_sim(
        self,
        values: torch.Tensor,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "randomize_rigid_body_com",
    ) -> None:
        """Stage a startup body-CoM write and promote its committed baseline."""
        reset_state, _, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-ipos write",
        )
        normalized_ids = self._normalize_reset_env_ids(env_ids)
        reset_state.write_body_ipos(
            normalized_ids,
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )
        reset_state.record_startup_randomization(
            RESET_TERM_BODY_IPOS,
            normalized_ids,
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_body_inertia_write(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        term_name: str,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Bind entity-local body columns and authoritative default inertias.

        The backend returns either canonical or per-environment default rows;
        entity-local columns are selected without compiling a model in UniLab.
        """
        reset_state, local_ids, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-inertia write",
        )
        _, defaults = reset_state.bind_body_inertia_write(
            backend_ids,
            term_name=f"{term_name}:{self.name}",
        )
        return local_ids, defaults

    def write_body_inertia_to_sim(
        self,
        values: torch.Tensor,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "randomize_body_mass_inertia",
    ) -> None:
        """Stage selected entity body principal inertias in the reset transaction."""
        reset_state, _, backend_ids = self._bind_body_randomization(
            body_ids,
            capability="reset body-inertia write",
        )
        reset_state.write_body_inertia(
            self._normalize_reset_env_ids(env_ids),
            backend_ids,
            values,
            term_name=f"{term_name}:{self.name}",
        )

    def bind_root_linear_velocity_delta(self, *, term_name: str) -> None:
        """Validate the interval root-velocity capability on the cold path."""
        self._bind_root_velocity_delta(angular=False, term_name=term_name)

    def bind_root_angular_velocity_delta(self, *, term_name: str) -> None:
        """Validate the interval root angular-velocity capability on the cold path."""
        self._bind_root_velocity_delta(angular=True, term_name=term_name)

    def _bind_root_velocity_delta(self, *, angular: bool, term_name: str) -> None:
        if self._root_body_ids is None:
            raise self._capability_error(
                "interval root velocity delta",
                "root_body_name was not declared in EntityCfg",
            )
        try:
            capabilities = self._backend.get_dr_capabilities()
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error("interval root velocity delta", str(exc)) from exc
        term = (
            INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA
            if angular
            else INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA
        )
        supported = capabilities.supports_interval_term(term)
        if not supported:
            raise self._capability_error(
                "interval root velocity delta",
                f"EventManager term '{term_name}' requested an unsupported backend capability",
            )

    def apply_root_linear_velocity_delta_to_sim(
        self,
        values: np.ndarray | torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "push_by_setting_velocity",
    ) -> None:
        """Dispatch a cached root linear-velocity delta through the formal interval plan."""
        self.apply_root_velocity_delta_to_sim(
            values,
            None,
            env_ids=env_ids,
            term_name=term_name,
        )

    def apply_root_velocity_delta_to_sim(
        self,
        linear_delta: np.ndarray | torch.Tensor | None,
        angular_delta: np.ndarray | torch.Tensor | None,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str = "push_by_setting_velocity",
    ) -> None:
        """Dispatch world-frame root linear/angular velocity deltas in one interval plan."""
        if linear_delta is None and angular_delta is None:
            return
        if self._root_body_ids is None:
            raise self._capability_error(
                "interval root velocity delta",
                "root_body_name was not declared in EntityCfg",
            )
        ids = self._normalize_reset_env_ids(env_ids)
        linear_plan = self._validate_root_velocity_delta(
            linear_delta,
            ids,
            term_name=term_name,
        )
        angular_plan = self._validate_root_velocity_delta(
            angular_delta,
            ids,
            term_name=term_name,
        )
        ops = []
        if linear_plan is not None:
            ops.append(
                IntervalTermOp(
                    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    linear_plan,
                    body_ids=self._interval_root_body_ids(),
                )
            )
        if angular_plan is not None:
            ops.append(
                IntervalTermOp(
                    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                    angular_plan,
                    body_ids=self._interval_root_body_ids(),
                )
            )
        try:
            self._backend.apply_interval_randomization(IntervalRandomizationPlan(ops=tuple(ops)))
        except NotImplementedError as exc:
            raise self._capability_error(
                "interval root velocity delta",
                f"EventManager term '{term_name}': {exc}",
            ) from exc

    def _interval_root_body_ids(self) -> torch.Tensor:
        """Return immutable root body IDs on the backend-bound interval plane."""
        assert self._root_body_ids is not None
        device = self._interval_operand_device()
        cached = self._interval_root_body_ids_value
        if cached is not None and cached.device == device:
            return cached
        cached = torch.as_tensor(
            np.asarray(self._root_body_ids).copy(),
            dtype=torch.int64,
            device=device,
        )
        self._interval_root_body_ids_value = cached
        return cached

    def _validate_root_velocity_delta(
        self,
        values: np.ndarray | torch.Tensor | None,
        ids: torch.Tensor,
        *,
        term_name: str,
    ) -> torch.Tensor | None:
        if values is None:
            return None
        if isinstance(values, np.ndarray):
            # Legacy cold leaf: host arrays are lifted once, then stay torch.
            values = torch.as_tensor(np.ascontiguousarray(values))
        if not isinstance(values, torch.Tensor):
            raise TypeError(
                f"EventManager term '{term_name}' root velocity delta must be np.ndarray "
                f"or a torch.Tensor, got {type(values).__name__}"
            )
        expected = (ids.numel(), 3)
        if tuple(values.shape) != expected:
            raise ValueError(
                f"EventManager term '{term_name}' root velocity delta has shape "
                f"{tuple(values.shape)}; expected {expected}"
            )
        if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
            raise ValueError(
                f"EventManager term '{term_name}' root velocity delta must be finite floating data"
            )
        device = self._interval_operand_device()
        if values.device != device:
            raise ValueError(
                f"EventManager term '{term_name}' root velocity delta must live on "
                f"{device}; got {values.device}"
            )
        assert self._root_body_ids is not None
        delta = torch.zeros(
            (self._backend.num_envs, len(self._root_body_ids), 3),
            dtype=torch.float32,
            device=device,
        )
        delta[ids.to(device=device, dtype=torch.int64), 0, :] = values.to(dtype=torch.float32)
        return delta

    def bind_body_wrench(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None = None,
        *,
        torque: bool,
        term_name: str,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Resolve entity-local and backend body columns for interval wrench writes.

        Returns readonly ``(local_ids, backend_ids)``; ``local_ids`` index the
        entity's declared body order and ``backend_ids`` are the columns accepted by
        :meth:`apply_body_wrench_to_sim`.
        """
        if self._body_ids is None:
            raise self._capability_error(
                "interval body wrench",
                "body_names were not declared in EntityCfg",
            )
        local_ids = self._normalize_local_body_ids(body_ids, capability="interval body wrench")
        if local_ids.size == 0:
            raise ValueError(f"Entity '{self.name}' interval body wrench selected no bodies")
        try:
            capabilities = self._backend.get_dr_capabilities()
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error("interval body wrench", str(exc)) from exc
        if not capabilities.supports_interval_term(INTERVAL_TERM_BODY_FORCE):
            raise self._capability_error(
                "interval body wrench",
                f"EventManager term '{term_name}' requested an unsupported backend capability",
            )
        if torque and not capabilities.supports_interval_term(INTERVAL_TERM_BODY_TORQUE):
            raise self._capability_error(
                "interval body wrench",
                f"EventManager term '{term_name}' requested an unsupported backend "
                "capability: interval body torque",
            )
        return torch.as_tensor(local_ids, device=self._interval_operand_device()), self._body_ids[
            local_ids
        ]

    def _interval_operand_device(self) -> torch.device:
        """Return the backend-bound device for direct interval operands."""

        if self._interval_operand_device_value is not None:
            return self._interval_operand_device_value
        views = self._backend.get_state_views(("qpos",), device=None)
        device = views["qpos"].device
        self._interval_operand_device_value = device
        return device

    def apply_body_wrench_to_sim(
        self,
        forces: np.ndarray | torch.Tensor,
        torques: np.ndarray | torch.Tensor | None,
        body_ids: np.ndarray,
        env_ids: torch.Tensor | slice | None = None,
        *,
        term_name: str,
    ) -> None:
        """Dispatch world-frame body forces/torques through the formal interval plan.

        ``body_ids`` are the immutable backend columns returned by
        :meth:`bind_body_wrench`; ``forces``/``torques`` are world-frame rows
        for ``env_ids`` staged for the upcoming step.
        """
        ids = self._normalize_reset_env_ids(env_ids)
        force_values = self._validate_body_wrench_values(
            forces,
            ids,
            body_ids,
            label="force",
            term_name=term_name,
        )
        torque_values = self._validate_body_wrench_values(
            torques,
            ids,
            body_ids,
            label="torque",
            term_name=term_name,
        )
        ops = []
        device = self._interval_operand_device()
        torch_body_ids = torch.tensor(np.asarray(body_ids), dtype=torch.int64, device=device)
        if force_values is not None:
            force_values = force_values.to(device=device, dtype=torch.float32)
        if torque_values is not None:
            torque_values = torque_values.to(device=device, dtype=torch.float32)
        if force_values is not None:
            ops.append(
                IntervalTermOp(INTERVAL_TERM_BODY_FORCE, force_values, body_ids=torch_body_ids)
            )
        if torque_values is not None:
            ops.append(
                IntervalTermOp(INTERVAL_TERM_BODY_TORQUE, torque_values, body_ids=torch_body_ids)
            )
        try:
            self._backend.apply_interval_randomization(IntervalRandomizationPlan(ops=tuple(ops)))
        except NotImplementedError as exc:
            raise self._capability_error(
                "interval body wrench",
                f"EventManager term '{term_name}': {exc}",
            ) from exc

    def _validate_body_wrench_values(
        self,
        values: np.ndarray | torch.Tensor | None,
        ids: torch.Tensor,
        body_ids: np.ndarray,
        *,
        label: str,
        term_name: str,
    ) -> torch.Tensor | None:
        if values is None:
            return None
        if isinstance(values, np.ndarray):
            # Legacy cold leaf: host arrays are lifted once, then stay torch.
            values = torch.as_tensor(np.ascontiguousarray(values))
        if not isinstance(values, torch.Tensor):
            raise TypeError(
                f"EventManager term '{term_name}' body {label} must be np.ndarray or a "
                f"torch.Tensor, got {type(values).__name__}"
            )
        expected = (ids.numel(), body_ids.size, 3)
        if tuple(values.shape) != expected:
            raise ValueError(
                f"EventManager term '{term_name}' body {label} has shape "
                f"{tuple(values.shape)}; expected {expected}"
            )
        if not values.is_floating_point():
            raise ValueError(
                f"EventManager term '{term_name}' body {label} must be finite floating data"
            )
        recorder = self._finite_validation_recorder
        if recorder is not None:
            recorder(values)
        elif not bool(torch.isfinite(values).all()):
            raise ValueError(
                f"EventManager term '{term_name}' body {label} must be finite floating data"
            )
        full = torch.zeros(
            (self._backend.num_envs, body_ids.size, 3),
            dtype=values.dtype,
            device=values.device,
        )
        full[ids.to(device=values.device, dtype=torch.int64)] = values
        return full

    def write_root_link_pose_to_sim(
        self,
        root_pose: torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Stage world position and wxyz root orientation during reset."""
        if self._physical_entity is not None:
            self._stage_entity_write(env_ids, root_pose=root_pose)
            return
        reset_state, layout = self._require_root_state_write()
        resolved_env_ids = self._normalize_reset_env_ids(env_ids)
        reset_state.write_root_pose(
            resolved_env_ids,
            layout,
            root_pose,
            term_name=f"{self.name}.write_root_link_pose_to_sim",
        )

    def write_root_link_velocity_to_sim(
        self,
        root_velocity: torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Stage world linear/angular root velocity during reset."""
        if self._physical_entity is not None:
            self._stage_entity_write(env_ids, root_velocity=root_velocity)
            return
        reset_state, layout = self._require_root_state_write()
        resolved_env_ids = self._normalize_reset_env_ids(env_ids)
        reset_state.write_root_velocity(
            resolved_env_ids,
            layout,
            root_velocity,
            term_name=f"{self.name}.write_root_link_velocity_to_sim",
        )

    def read_reset_root_pose(
        self,
        env_ids: torch.Tensor | slice | None = None,
    ) -> np.ndarray:
        """Read the world position and wxyz root orientation staged in the reset.

        Returns a detached ``(len(env_ids), 7)`` copy of the pose currently
        staged in the active reset transaction (backend default for rows no
        term has written yet), so a later reset term can build on an earlier
        term's root placement.
        """
        if self._physical_entity is not None:
            assert self._reset_state is not None
            return self._reset_state.read_entity_root_pose(
                self._physical_entity, self._normalize_reset_env_ids(env_ids)
            )
        reset_state, layout = self._require_root_state_write()
        resolved_env_ids = self._normalize_reset_env_ids(env_ids)
        return reset_state.read_root_pose(
            resolved_env_ids,
            layout,
            term_name=f"{self.name}.read_reset_root_pose",
        )

    def _require_root_state_write(
        self,
    ) -> tuple[ResetStateTransaction, RootStateLayout]:
        if self._reset_state is None:
            raise self._capability_error(
                "reset root-state write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        if self._reset_root_layout is None:
            detail = self._reset_root_layout_error or "root-state layout was not materialized"
            raise self._capability_error("reset root-state layout", detail)
        return self._reset_state, self._reset_root_layout

    def write_joint_state_to_sim(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        joint_ids: torch.Tensor | Sequence[int] | slice | None = None,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Stage community-style joint state writes in the active reset transaction."""
        if self._reset_state is None:
            raise self._capability_error(
                "reset joint-state write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        if self._joint_names is None:
            raise self._capability_error(
                "reset joint-state write",
                "joint_names were not declared in EntityCfg",
            )
        local_joint_ids = self._normalize_local_joint_ids(
            joint_ids,
            capability="reset joint-state write",
        )
        resolved_env_ids = self._normalize_reset_env_ids(env_ids)
        if self._physical_entity is not None:
            names = tuple(self._joint_names[int(i)].split("/", 1)[1] for i in local_joint_ids)
            self._stage_entity_write(
                resolved_env_ids,
                joint_positions=position,
                joint_velocities=velocity,
                joint_names=names,
            )
            return
        self._materialize_reset_joint_indices()
        assert self._reset_joint_qpos_ids is not None
        assert self._reset_joint_qvel_ids is not None
        self._reset_state.write_joint_state(
            resolved_env_ids,
            self._reset_joint_qpos_ids[local_joint_ids],
            self._reset_joint_qvel_ids[local_joint_ids],
            position,
            velocity,
            term_name=f"{self.name}.write_joint_state_to_sim",
        )

    def write_joint_state_to_sim_mask(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        reset_mask: torch.Tensor,
        joint_ids: torch.Tensor | Sequence[int] | slice | None = None,
    ) -> None:
        """Stage full-width joint values for the active reset mask."""
        if self._reset_state is None:
            raise self._capability_error(
                "reset joint-state write",
                "EntityScene was materialized without an env-owned reset transaction",
            )
        if self._joint_names is None:
            raise self._capability_error(
                "reset joint-state write",
                "joint_names were not declared in EntityCfg",
            )
        if self._physical_entity is not None:
            raise NotImplementedError("mask reset does not support mapped entity joint writes")
        local_joint_ids = self._normalize_local_joint_ids(
            joint_ids,
            capability="reset joint-state write",
        )
        self._materialize_reset_joint_indices()
        assert self._reset_joint_qpos_ids is not None
        assert self._reset_joint_qvel_ids is not None
        self._reset_state.write_joint_state_mask(
            reset_mask,
            self._reset_joint_qpos_ids[local_joint_ids],
            self._reset_joint_qvel_ids[local_joint_ids],
            position,
            velocity,
            term_name=f"{self.name}.write_joint_state_to_sim_mask",
        )

    def _stage_entity_write(self, env_ids, **fields) -> None:
        assert self._reset_state is not None and self._physical_entity is not None
        self._reset_state.write_entity_state(
            self._physical_entity,
            self._normalize_reset_env_ids(env_ids),
            term_name=f"{self.name}.entity_state",
            **fields,
        )

    def _materialize_reset_joint_indices(self) -> None:
        if self._reset_joint_qpos_ids is not None and self._reset_joint_qvel_ids is not None:
            return
        assert self._joint_names is not None
        try:
            qpos_ids = (
                self._reset_joint_qpos_ids
                if self._reset_joint_qpos_ids is not None
                else self._backend.get_joint_state_qpos_indices(self._joint_names)
            )
            qvel_ids = self._backend.get_joint_state_qvel_indices(self._joint_names)
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error("reset joint-state layout", str(exc)) from exc
        self._reset_joint_qpos_ids = _readonly_ids(
            qpos_ids,
            expected=len(self._joint_names),
            label=f"Entity '{self.name}' reset qpos",
        )
        self._reset_joint_qvel_ids = _readonly_ids(
            qvel_ids,
            expected=len(self._joint_names),
            label=f"Entity '{self.name}' reset qvel",
        )

    def _bind_body_randomization(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None,
        *,
        capability: str,
    ) -> tuple[ResetStateTransaction, np.ndarray, np.ndarray]:
        if self._reset_state is None:
            raise self._capability_error(
                capability,
                "EntityScene was materialized without an env-owned reset transaction",
            )
        if self._body_ids is None:
            raise self._capability_error(
                capability,
                "body_names were not declared in EntityCfg",
            )
        local_ids = self._normalize_local_body_ids(body_ids, capability=capability)
        if local_ids.size == 0:
            raise ValueError(f"Entity '{self.name}' {capability} selected no bodies")
        return self._reset_state, local_ids, self._body_ids[local_ids]

    def _readonly_local_binding(
        self,
        local_ids: np.ndarray,
        defaults: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return _readonly_array(local_ids), _readonly_array(defaults)

    def _materialize_joint_model_dof_ids(self) -> np.ndarray:
        """Resolve full model DOF addresses once for reset-time model fields."""
        cached = self._joint_model_dof_ids
        if cached is not None:
            return cached
        if self._joint_names is None:
            raise self._capability_error(
                "reset joint-armature write",
                "joint_names were not declared in EntityCfg",
            )
        try:
            values = self._backend.get_joint_dof_indices(self._joint_names)
        except (AttributeError, NotImplementedError) as exc:
            raise self._capability_error("reset joint-armature write", str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"Entity '{self.name}' could not resolve joint model DOF names "
                f"{list(self._joint_names)} on backend '{self._backend_type}': {exc}"
            ) from exc
        resolved = _readonly_ids(
            values,
            expected=len(self._joint_names),
            label=f"Entity '{self.name}' joint model DOF",
        )
        self._joint_model_dof_ids = resolved
        return resolved

    def _normalize_local_body_ids(
        self,
        body_ids: np.ndarray | Sequence[int] | slice | None,
        *,
        capability: str,
    ) -> np.ndarray:
        if body_ids is None:
            ids = np.arange(self.num_bodies, dtype=np.intp)
        elif isinstance(body_ids, slice):
            ids = np.arange(self.num_bodies, dtype=np.intp)[body_ids]
        else:
            raw = np.asarray(body_ids)
            if (
                raw.ndim != 1
                or not np.issubdtype(raw.dtype, np.integer)
                or np.issubdtype(raw.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self.name}' {capability} body_ids must be a 1-D integer "
                    "array or slice"
                )
            ids = np.asarray(raw, dtype=np.intp)
        if np.any(ids < 0) or np.any(ids >= self.num_bodies):
            raise IndexError(
                f"Entity '{self.name}' {capability} body_ids out of range for "
                f"{self.num_bodies} bodies: {ids.tolist()}"
            )
        if np.unique(ids).size != ids.size:
            raise ValueError(
                f"Entity '{self.name}' {capability} body_ids contain duplicates: {ids.tolist()}"
            )
        return ids

    def _normalize_local_joint_ids(
        self,
        joint_ids: np.ndarray | Sequence[int] | torch.Tensor | slice | None,
        *,
        capability: str,
    ) -> np.ndarray:
        if joint_ids is None:
            ids = np.arange(self.num_joints, dtype=np.intp)
        elif isinstance(joint_ids, slice):
            ids = np.arange(self.num_joints, dtype=np.intp)[joint_ids]
        else:
            raw = np.asarray(joint_ids)
            if (
                raw.ndim != 1
                or not np.issubdtype(raw.dtype, np.integer)
                or np.issubdtype(raw.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self.name}' {capability} joint_ids must be a 1-D integer "
                    "array or slice"
                )
            ids = np.asarray(raw, dtype=np.intp)
        if np.any(ids < 0) or np.any(ids >= self.num_joints):
            raise IndexError(
                f"Entity '{self.name}' {capability} joint_ids out of range for "
                f"{self.num_joints} joints: {ids.tolist()}"
            )
        if np.unique(ids).size != ids.size:
            raise ValueError(
                f"Entity '{self.name}' {capability} joint_ids contain duplicates: {ids.tolist()}"
            )
        return ids

    def _normalize_local_geom_ids(
        self,
        geom_ids: np.ndarray | Sequence[int] | torch.Tensor | slice | None,
        *,
        capability: str,
    ) -> np.ndarray:
        if geom_ids is None:
            ids = np.arange(self.num_geoms, dtype=np.intp)
        elif isinstance(geom_ids, slice):
            ids = np.arange(self.num_geoms, dtype=np.intp)[geom_ids]
        else:
            raw = np.asarray(geom_ids)
            if (
                raw.ndim != 1
                or not np.issubdtype(raw.dtype, np.integer)
                or np.issubdtype(raw.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self.name}' {capability} geom_ids must be a 1-D integer "
                    "array or slice"
                )
            ids = np.asarray(raw, dtype=np.intp)
        if np.any(ids < 0) or np.any(ids >= self.num_geoms):
            raise IndexError(
                f"Entity '{self.name}' {capability} geom_ids out of range for "
                f"{self.num_geoms} geoms: {ids.tolist()}"
            )
        if np.unique(ids).size != ids.size:
            raise ValueError(
                f"Entity '{self.name}' {capability} geom_ids contain duplicates: {ids.tolist()}"
            )
        return ids

    def _normalize_local_actuator_ids(
        self,
        actuator_ids: np.ndarray | Sequence[int] | slice | None,
        *,
        capability: str,
    ) -> np.ndarray:
        if actuator_ids is None:
            ids = np.arange(self.num_actuators, dtype=np.intp)
        elif isinstance(actuator_ids, slice):
            ids = np.arange(self.num_actuators, dtype=np.intp)[actuator_ids]
        else:
            raw = np.asarray(actuator_ids)
            if (
                raw.ndim != 1
                or not np.issubdtype(raw.dtype, np.integer)
                or np.issubdtype(raw.dtype, np.bool_)
            ):
                raise TypeError(
                    f"Entity '{self.name}' {capability} actuator_ids must be a 1-D "
                    "integer array or slice"
                )
            ids = np.asarray(raw, dtype=np.intp)
        if np.any(ids < 0) or np.any(ids >= self.num_actuators):
            raise IndexError(
                f"Entity '{self.name}' {capability} actuator_ids out of range for "
                f"{self.num_actuators} actuators: {ids.tolist()}"
            )
        if np.unique(ids).size != ids.size:
            raise ValueError(
                f"Entity '{self.name}' {capability} actuator_ids contain duplicates: {ids.tolist()}"
            )
        return ids

    def _normalize_reset_env_ids(self, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self._backend.num_envs, dtype=torch.int64)
        if isinstance(env_ids, slice):
            return torch.arange(self._backend.num_envs, dtype=torch.int64)[env_ids]
        return env_ids

    def find_bodies(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return self._find("body", self._body_names, keys, preserve_order)

    def find_geoms(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return self._find("geom", self._geom_names, keys, preserve_order)

    def find_sites(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return self._find("site", self._site_names, keys, preserve_order)

    def find_actuators(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return self._find("actuator", self._actuator_names, keys, preserve_order)

    def find_tendons(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        del keys, preserve_order
        return self._unsupported_names("tendon")

    def find_cameras(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        del keys, preserve_order
        return self._unsupported_names("camera")

    def find_lights(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        del keys, preserve_order
        return self._unsupported_names("light")

    def find_materials(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        del keys, preserve_order
        return self._unsupported_names("material")

    def find_textures(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        del keys, preserve_order
        return self._unsupported_names("texture")

    def find_pairs(
        self, keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        del keys, preserve_order
        return self._unsupported_names("pair")


class EntityScene(Mapping[str, Entity]):
    """Read-only name-addressable collection of backend-bound entities."""

    def __init__(
        self,
        entities: Mapping[str, EntityCfg],
        backend: SimBackend,
        control_buffer: np.ndarray | torch.Tensor | None = None,
        *,
        reset_state: ResetStateTransaction | None = None,
        default_qpos: np.ndarray | None = None,
        terrain_cfg: TerrainSceneCfg | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self._backend = backend
        self._state_read_cache = _EntityStateReadCache()
        self.read_plan: SceneTensorReadPlan | None = None
        materialized: dict[str, Entity] = {}
        for name, cfg in entities.items():
            if not isinstance(name, str) or not name:
                raise TypeError(f"Scene entity names must be non-empty strings; got {name!r}")
            if not isinstance(cfg, EntityCfg):
                raise TypeError(
                    f"Scene entity '{name}' must be EntityCfg, got {type(cfg).__name__}"
                )
            materialized[name] = Entity(
                name,
                cfg,
                backend,
                control_buffer,
                reset_state,
                default_qpos=default_qpos,
                state_read_cache=self._state_read_cache,
            )
        self._entities = MappingProxyType(materialized)
        self._reset_state = reset_state
        if device is None:
            device = control_buffer.device if isinstance(control_buffer, torch.Tensor) else "cpu"
        self.terrain = Terrain(terrain_cfg, backend, device=device)

    @classmethod
    def from_scene_cfg(
        cls,
        cfg: SceneCfg,
        backend: SimBackend,
        control_buffer: np.ndarray | torch.Tensor | None = None,
        *,
        reset_state: ResetStateTransaction | None = None,
        default_qpos: np.ndarray | None = None,
        device: str | torch.device | None = None,
    ) -> EntityScene:
        return cls(
            cast(Mapping[str, EntityCfg], cfg.entities),
            backend,
            control_buffer,
            reset_state=reset_state,
            default_qpos=default_qpos,
            terrain_cfg=cfg.terrain,
            device=device,
        )

    @property
    def entities(self) -> Mapping[str, Entity]:
        """Pinned community-style read-only entity mapping."""
        return self._entities

    def env_origins(self, device: str | torch.device) -> torch.Tensor:
        """Return stable owner-device origins or a fresh requested-device copy."""
        resolved = torch.device(device)
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", index=torch.cuda.current_device())
        origins = self.terrain.env_origins
        if resolved == origins.device:
            return origins
        return origins.to(device=resolved, copy=True)

    def compile_tensor_reads(
        self,
        device: str | torch.device,
        specs: Sequence[SceneTensorReadSpec],
        body_pair_specs: Sequence[SceneBodyPairContactReadSpec] = (),
    ) -> "SceneTensorReadPlan":
        """Compile the scene's only packed tensor read layout for one device.

        ``HOST_BRIDGE`` execution aggregates every entity's sensors and canonical
        body views into one public ``TensorIOSpec``, so a read phase performs one
        H2D transfer. ``DEVICE_RESIDENT`` execution keeps stable backend views but
        exposes the same phase API; manager terms therefore do not branch on the
        backend topology.
        """
        if isinstance(specs, SceneTensorReadSpec):
            raise TypeError("Scene tensor read specs must be a sequence of SceneTensorReadSpec")
        if isinstance(body_pair_specs, SceneBodyPairContactReadSpec):
            raise TypeError(
                "Scene body-pair contact read specs must be a sequence of "
                "SceneBodyPairContactReadSpec"
            )
        normalized = tuple(specs)
        contact_specs = tuple(body_pair_specs)
        if not normalized and not contact_specs:
            raise ValueError("Scene tensor read request is empty")
        if any(not isinstance(spec, SceneTensorReadSpec) for spec in normalized):
            raise TypeError("Scene tensor read specs must be SceneTensorReadSpec instances")
        if any(not isinstance(spec, SceneBodyPairContactReadSpec) for spec in contact_specs):
            raise TypeError(
                "Scene body-pair contact read specs must be SceneBodyPairContactReadSpec instances"
            )

        entities: dict[str, Entity] = {}
        per_entity_sensors: dict[str, tuple[str, ...]] = {}
        per_entity_bodies: dict[str, tuple[str, ...]] = {}
        per_entity_body_fields: dict[str, set[str]] = {}
        per_entity_sites: dict[str, tuple[str, ...]] = {}
        request_owners: dict[str, str] = {}
        for spec in normalized:
            try:
                entity = self._entities[spec.entity]
            except KeyError as exc:
                raise KeyError(
                    f"Scene tensor read entity '{spec.entity}' not found; "
                    f"available={list(self._entities)}"
                ) from exc
            entities[spec.entity] = entity
            sensors = per_entity_sensors.setdefault(spec.entity, ())
            bodies = per_entity_bodies.setdefault(spec.entity, ())
            fields = per_entity_body_fields.setdefault(spec.entity, set())
            for name in spec.sensor_names:
                owner = request_owners.get(name)
                if owner is not None and owner != spec.entity:
                    raise ValueError(
                        f"Scene tensor sensor '{name}' is requested by entities "
                        f"'{owner}' and '{spec.entity}'"
                    )
                request_owners[name] = spec.entity
            per_entity_sensors[spec.entity] = (*sensors, *spec.sensor_names)
            per_entity_bodies[spec.entity] = (*bodies, *spec.body_names)
            if spec.body_names:
                fields.update(spec.body_fields)
            if spec.site_names:
                sites = per_entity_sites.setdefault(spec.entity, ())
                per_entity_sites[spec.entity] = (*sites, *spec.site_names)
        for entity_name, sites in per_entity_sites.items():
            declared = entities[entity_name]._site_names or ()
            missing = [name for name in sites if name not in set(declared)]
            if missing:
                raise ValueError(
                    f"Entity '{entity_name}' tensor sites {missing} are not declared; "
                    f"available={list(declared)}"
                )
            per_entity_sites[entity_name] = tuple(dict.fromkeys(sites))

        body_pair_entities: dict[str, Entity] = {}
        body_pair_contact_names: dict[str, tuple[str, ...]] = {}
        body_pair_request_owners: dict[str, str] = {}
        entity_contact_requests: dict[str, tuple[str, ...]] = {}
        for contact_spec in contact_specs:
            try:
                body_pair_entities[contact_spec.entity] = self._entities[contact_spec.entity]
            except KeyError as exc:
                raise KeyError(
                    f"Scene body-pair contact read entity '{contact_spec.entity}' not found; "
                    f"available={list(self._entities)}"
                ) from exc
            for name in contact_spec.sensor_names:
                owner = body_pair_request_owners.get(name)
                if owner is not None and owner != contact_spec.entity:
                    raise ValueError(
                        f"Scene body-pair contact '{name}' is requested by entities "
                        f"'{owner}' and '{contact_spec.entity}'"
                    )
                body_pair_request_owners[name] = contact_spec.entity
            previous = entity_contact_requests.get(contact_spec.entity, ())
            combined = tuple(dict.fromkeys((*previous, *contact_spec.sensor_names)))
            entity_contact_requests[contact_spec.entity] = combined
            body_pair_contact_names[contact_spec.entity] = combined

        expanded_bodies: dict[str, tuple[str, ...]] = {}
        for entity_name, body_names in per_entity_bodies.items():
            if not body_names:
                expanded_bodies[entity_name] = ()
                continue
            expanded_bodies[entity_name] = self._normalize_tensor_body_request(
                entities[entity_name], body_names
            )

        resolved_device = torch.device(device)
        if resolved_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA scene tensor reads requested but CUDA is unavailable")
            if resolved_device.index is None:
                resolved_device = torch.device("cuda", index=torch.cuda.current_device())

        capabilities = self._backend.get_tensor_capabilities()
        self._validate_tensor_read_capabilities(capabilities, resolved_device)
        # Site owning bodies resolve on the materialized backend, so they join
        # the packed read after the declared body selectors.
        site_parents: dict[str, tuple[str, ...]] = {}
        for entity_name, sites in per_entity_sites.items():
            if not sites:
                continue
            frames = entities[entity_name].data.site_frames(resolved_device)
            site_parents[entity_name] = tuple(
                dict.fromkeys(
                    body_name
                    for body_name, is_static in zip(
                        frames.body_names, frames.static.tolist(), strict=True
                    )
                    if not is_static
                )
            )
        sites_request_body_state = any(site_parents.values())
        host_plan: HostBridgeTransferPlan | None = None
        host_body_blocks = False
        host_sensor_packet_names: tuple[str, ...] | None = None
        sensor_packet_names = self._aggregate_tensor_read_names(tuple(entities), per_entity_sensors)
        requested_body_fields = any(expanded_bodies.values()) or sites_request_body_state
        packet_body_blocks = False
        if capabilities.execution is TensorExecution.DEVICE_RESIDENT and requested_body_fields:
            packet_body_blocks = bool(getattr(capabilities, "tracked_body_views", False))
        packet_names = self._aggregate_tensor_read_names(
            tuple(entities), per_entity_sensors, expanded_bodies, per_entity_body_fields
        )
        if sites_request_body_state:
            packet_names = (
                *packet_names,
                *self._site_parent_sensor_names(site_parents, set(packet_names)),
            )
        packet_body_axes: dict[str, tuple[str, ...]] = {}
        packet_body_names = tuple(
            _TENSOR_BODY_PACKET_FIELDS[field]
            for field in _TENSOR_BODY_FIELD_ORDER
            if sites_request_body_state
            or any(field in fields for fields in per_entity_body_fields.values())
        )
        if packet_body_blocks:
            packet_body_axes = SceneTensorReadPlan._aggregate_packet_body_axes(
                expanded_bodies, per_entity_body_fields, site_parents
            )
            packet_names = (*sensor_packet_names, *packet_body_names)
        if sites_request_body_state:
            self._validate_site_parent_tracking(
                entities,
                site_parents,
                packet_body_blocks=packet_body_blocks,
                device=resolved_device,
            )
        if capabilities.execution is TensorExecution.HOST_BRIDGE:
            host_body_blocks = {"body_names", "body_fields"}.issubset(
                inspect.signature(TensorIOSpec).parameters
            )
            native_body_names: tuple[str, ...] = ()
            # Site velocities need the owning bodies' velocity sensors, so a
            # site request can never use the pose-only host body blocks.
            host_pose_only_blocks = (
                host_body_blocks
                and not sites_request_body_state
                and all(
                    not (set(fields) - set(_TENSOR_POSE_BODY_FIELDS))
                    for fields in per_entity_body_fields.values()
                )
            )
            if host_pose_only_blocks and any(expanded_bodies.values()):
                packet_body_blocks = True
                packet_names = (*sensor_packet_names, *packet_body_names)
                host_sensor_packet_names = sensor_packet_names
                # Host-bridge body blocks use the backend's native public body
                # namespace. Entity ownership remains available through the
                # per-entity read-plan mappings below.
                native_body_names = tuple(
                    dict.fromkeys(
                        body_name
                        for body_names_value in expanded_bodies.values()
                        for body_name in body_names_value
                    )
                )
                for packet_name in packet_body_names:
                    packet_body_axes[packet_name] = native_body_names
            tensor_io_options: dict[str, Any] = {
                "state_fields": ("qpos", "qvel"),
                "sensor_names": (
                    sensor_packet_names if host_sensor_packet_names is not None else packet_names
                ),
                "device": resolved_device,
            }
            if host_pose_only_blocks and any(expanded_bodies.values()):
                tensor_io_options.update(
                    {
                        "body_names": native_body_names,
                        "body_fields": ("pos_w", "quat_w"),
                    }
                )
            spec = TensorIOSpec(**tensor_io_options)
            try:
                host_plan = self._backend.bind_host_bridge_io(spec)
            except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError) as exc:
                raise type(exc)(
                    "Manager scene packed tensor read compilation on backend "
                    f"'{self._backend.backend_type}': {exc}"
                ) from exc

        body_pair_batches: dict[str, BodyPairContactBatch] = {}
        if body_pair_contact_names:
            if not bool(getattr(capabilities, "batched_body_pair_contacts", False)):
                raise NotImplementedError(
                    "backend does not declare the batched_body_pair_contacts capability "
                    "required by Manager body-pair contact terms: "
                    "SimBackend.bind_body_pair_contact_views"
                )
            for entity_name, names in body_pair_contact_names.items():
                try:
                    batch = self._backend.bind_body_pair_contact_views(names)
                except (
                    AttributeError,
                    KeyError,
                    TypeError,
                    ValueError,
                    NotImplementedError,
                ) as exc:
                    raise type(exc)(
                        "Manager scene batched body-pair contact binding on backend "
                        f"'{self._backend.backend_type}': {exc}"
                    ) from exc
                body_pair_batches[entity_name] = batch
            entities.update(body_pair_entities)
            entities = {name: entities[name] for name in dict.fromkeys(entities)}
            for entity_name, batch in body_pair_batches.items():
                SceneTensorReadPlan._static_validate_body_pair_contact_batch(
                    self._backend,
                    entity_name,
                    body_pair_contact_names[entity_name],
                    batch,
                )

        return SceneTensorReadPlan(
            scene=self,
            device=resolved_device,
            entities=entities,
            sensor_names=per_entity_sensors,
            body_names=expanded_bodies,
            body_fields={
                name: tuple(field for field in _TENSOR_BODY_FIELD_ORDER if field in fields)
                for name, fields in per_entity_body_fields.items()
            },
            packet_names=packet_names,
            packet_sensor_owners={
                name: entity_name
                for entity_name, names in per_entity_sensors.items()
                for name in names
            },
            packet_body_axes=packet_body_axes,
            packet_body_blocks=packet_body_blocks,
            host_plan=host_plan,
            body_pair_contact_names=body_pair_contact_names,
            body_pair_contact_batches=body_pair_batches,
            site_names=per_entity_sites,
        )

    @staticmethod
    def _site_parent_sensor_names(
        site_parents: Mapping[str, tuple[str, ...]], compiled: set[str]
    ) -> tuple[str, ...]:
        """Canonical link-state sensors of every dynamic site owning body."""
        names: list[str] = []
        for parents in site_parents.values():
            for body_name in parents:
                for prefix in _TRACKED_BODY_SENSOR_PREFIXES.values():
                    name = prefix + body_name
                    if name not in compiled:
                        compiled.add(name)
                        names.append(name)
        return tuple(names)

    def _validate_site_parent_tracking(
        self,
        entities: Mapping[str, Entity],
        site_parents: Mapping[str, tuple[str, ...]],
        *,
        packet_body_blocks: bool,
        device: torch.device,
    ) -> None:
        """Fail closed at compile time when a site's owning body is not tracked."""
        for entity_name, parents in site_parents.items():
            if not parents:
                continue
            owner = entities[entity_name]
            detail = ""
            if packet_body_blocks:
                untracked: tuple[str, ...] = ()
                for body_name in parents:
                    try:
                        self._backend.get_tracked_body_views((body_name,), device=device)
                    except (
                        AttributeError,
                        KeyError,
                        TypeError,
                        ValueError,
                        NotImplementedError,
                    ) as exc:
                        untracked = (*untracked, body_name)
                        detail = f": {exc}"
                if not untracked:
                    continue
            else:
                try:
                    sensor_names = set(self._backend.get_sensor_names())
                except (AttributeError, NotImplementedError) as exc:
                    raise owner._capability_error("site tensor read", str(exc)) from exc
                untracked = tuple(
                    body_name
                    for body_name in parents
                    if any(
                        prefix + body_name not in sensor_names
                        for prefix in _TRACKED_BODY_SENSOR_PREFIXES.values()
                    )
                )
                if not untracked:
                    continue
            raise NotImplementedError(
                f"Entity '{entity_name}' site owning bodies {list(untracked)} are not tracked "
                f"on backend '{self._backend.backend_type}'{detail}; site state needs the link "
                "state of every owning body, so widen SceneCfg.tracked_body_names or leave it unset"
            )

    @staticmethod
    def _normalize_tensor_body_request(
        entity: "Entity", requested: tuple[str, ...]
    ) -> tuple[str, ...]:
        declared = entity.body_names
        missing = [name for name in requested if name not in set(declared)]
        if missing:
            raise ValueError(
                f"Entity '{entity.name}' tensor body names {missing} are not declared; "
                f"available={list(declared)}"
            )
        return tuple(dict.fromkeys(requested))

    @staticmethod
    def _validate_tensor_read_capabilities(
        capabilities: TensorLifecycleCapabilities, device: torch.device
    ) -> None:
        backend_type = "backend"
        if capabilities.execution not in {
            TensorExecution.HOST_BRIDGE,
            TensorExecution.DEVICE_RESIDENT,
        }:
            raise NotImplementedError(
                f"Manager scene tensor reads are unavailable on {backend_type}: "
                f"tensor execution is {capabilities.execution}"
            )
        if not capabilities.state_views or not {"qpos", "qvel"}.issubset(capabilities.state_fields):
            raise NotImplementedError(
                "Manager scene tensor reads require public qpos/qvel state views"
            )
        if not capabilities.sensor_views:
            raise NotImplementedError(
                "Manager scene tensor reads require public named sensor views"
            )
        if capabilities.execution is TensorExecution.HOST_BRIDGE and not (
            capabilities.packed_host_bridge
            and capabilities.process_topology is TensorProcessTopology.IN_PROCESS
            and capabilities.data_plane is TensorDataPlane.HOST_BRIDGE
        ):
            raise NotImplementedError(
                "Manager scene HOST_BRIDGE tensor reads require an in-process packed host bridge"
            )
        if not torch_device_matches(capabilities.torch_devices, device):
            raise ValueError(
                f"Manager scene tensor read device {device} is unsupported; "
                f"accepted={capabilities.torch_devices}"
            )

    @staticmethod
    def _aggregate_tensor_read_names(
        entity_names: Sequence[str],
        sensor_names: Mapping[str, tuple[str, ...]],
        body_names: Mapping[str, tuple[str, ...]] | None = None,
        body_fields: Mapping[str, set[str] | tuple[str, ...]] | None = None,
    ) -> tuple[str, ...]:
        aggregate: list[str] = []

        def add(name: str) -> None:
            if name not in seen:
                seen.add(name)
                aggregate.append(name)

        seen: set[str] = set()
        for entity_name in entity_names:
            for name in sensor_names[entity_name]:
                add(name)
        if body_names is not None and body_fields is not None:
            for entity_name in entity_names:
                fields = body_fields[entity_name]
                if entity_name not in body_names:
                    continue
                for body_name in body_names[entity_name]:
                    for field, prefix in _TENSOR_BODY_SENSOR_FIELDS:
                        if field in fields:
                            add(prefix + body_name)
        return tuple(aggregate)

    @staticmethod
    def _aggregate_tensor_read_body_names(
        body_names: Mapping[str, tuple[str, ...]],
    ) -> tuple[str, ...]:
        aggregate: list[str] = []
        for entity_name, names in body_names.items():
            if not names:
                continue
            for name in names:
                packet_name = _packet_body_name(entity_name, name)
                if packet_name not in aggregate:
                    aggregate.append(packet_name)
        return tuple(aggregate)

    @contextmanager
    def _scoped_state_reads(self) -> Iterator[None]:
        """Internal ManagerBasedRlEnv boundary for one stable update phase."""
        with self._state_read_cache.scoped():
            yield

    def _invalidate_state_reads(self) -> None:
        """Discard cached backend state after an in-phase simulation mutation."""
        self._state_read_cache.invalidate()
        if self.read_plan is not None:
            self.read_plan.invalidate()

    def reset_to_default(self, reset_mask: torch.Tensor, *, term_name: str) -> None:
        """Stage a full-scene default state in the active mask transaction."""
        if self._reset_state is None:
            raise NotImplementedError(
                f"EventManager term '{term_name}' reset-state capability is unavailable: "
                "EntityScene was materialized without an env-owned reset transaction"
            )
        self._reset_state.reset_to_default(reset_mask, term_name=term_name)

    def bind_gravity_write(self, *, term_name: str) -> np.ndarray:
        """Bind immutable backend gravity for a reset event on the cold path."""
        if self._reset_state is None:
            raise NotImplementedError(
                f"EventManager term '{term_name}' gravity capability is unavailable: "
                "EntityScene was materialized without an env-owned reset transaction"
            )
        return self._reset_state.bind_gravity_write(term_name=term_name)

    def bind_gravity_write_tensor(
        self, *, term_name: str, device: str | torch.device
    ) -> torch.Tensor:
        """Bind immutable backend gravity as a tensor table for tensor events."""
        if self._reset_state is None:
            raise NotImplementedError(
                f"EventManager term '{term_name}' gravity capability is unavailable: "
                "EntityScene was materialized without an env-owned reset transaction"
            )
        return self._reset_state.bind_gravity_write_tensor(
            term_name=term_name, device=torch.device(device)
        )

    def write_gravity_to_sim(
        self,
        values: torch.Tensor,
        env_ids: torch.Tensor,
        *,
        term_name: str,
    ) -> None:
        """Stage gravity values in the exactly-once reset transaction."""
        if self._reset_state is None:
            raise NotImplementedError(
                f"EventManager term '{term_name}' gravity capability is unavailable: "
                "EntityScene was materialized without an env-owned reset transaction"
            )
        self._reset_state.write_gravity(env_ids, values, term_name=term_name)

    def bind_sensor_data(self, names: Sequence[str]) -> SensorView:
        """Bind existing backend sensors for a manager term on the cold path.

        The returned view owns the backend-specific reader.  Terms retain that
        view and only call :meth:`SensorView.read` while stepping, so the
        scene facade never exposes a backend model, data object, or native handle.
        """
        try:
            return self._backend.bind_sensor_data(names)
        except (KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise type(exc)(
                "Manager scene named-sensor capability on backend "
                f"'{self._backend.backend_type}': {exc}"
            ) from exc

    def __getitem__(self, name: str) -> Entity:
        try:
            return self._entities[name]
        except KeyError as exc:
            raise KeyError(
                f"Scene entity '{name}' not found; available={list(self._entities)}"
            ) from exc

    def __iter__(self) -> Iterator[str]:
        return iter(self._entities)

    def __len__(self) -> int:
        return len(self._entities)


__all__ = [
    "Entity",
    "EntityCfg",
    "EntityData",
    "EntityScene",
    "EntitySiteFrames",
    "EntityTensorBodyStateView",
    "EntityTensorSensorViews",
    "EntityTensorSiteStateView",
    "EntityTensorStateView",
    "SceneTensorReadPlan",
    "SceneTensorPoseView",
    "SceneTensorReadSpec",
    "SceneBodyPairContactReadSpec",
]
