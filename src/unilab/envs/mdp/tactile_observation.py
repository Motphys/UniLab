"""UniTac-backed tactile observations for the Manager runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from unisim.perception.ray_query import (
    RayCollisionDescription,
    RayGeometryState,
    RaySceneDescription,
)

from unilab.envs.mdp.scene_pose_reader import ScenePoseReader
from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


def _names(
    value: Sequence[str],
    name: str,
    *,
    allow_empty: bool = False,
    allow_duplicates: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of names")
    result = tuple(value)
    if (not result and not allow_empty) or any(
        not isinstance(item, str) or not item for item in result
    ):
        raise ValueError(f"{name} must contain non-empty strings")
    if not allow_duplicates and len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


@dataclass(frozen=True)
class TactileSensorCfg:
    """Declare one UniTac sensor mounted at entity sites.

    ``model_types`` optionally declares one hardware model identity per
    attachment site; ``model_config`` contains remaining provider-specific
    options. Select output fields only through ``outputs``; the sensor device follows the environment's
    tensor device. Configure ``collector_tensor_device`` on the environment
    when a sensor needs CUDA alongside a CPU physics backend. ``target_bodies``
    explicitly limits collision and contact inputs; backend contact sensors
    must already be authored in the scene.
    """

    sensor_type: str
    entity_name: str
    attachment_sites: Sequence[str]
    outputs: Sequence[str]
    target_bodies: Sequence[str] = ()
    target_geom_names: Sequence[str] | None = None
    model_config: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None
    contact_body_names: Sequence[str] | None = None
    sync_geometry: bool = False
    model_types: Sequence[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_type, str) or not self.sensor_type:
            raise TypeError("TactileSensorCfg sensor_type must be a non-empty string")
        if not isinstance(self.entity_name, str) or not self.entity_name:
            raise TypeError("TactileSensorCfg entity_name must be a non-empty string")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise TypeError("TactileSensorCfg name must be a non-empty string or None")
        if not isinstance(self.sync_geometry, bool):
            raise TypeError("TactileSensorCfg sync_geometry must be a boolean")
        object.__setattr__(
            self, "attachment_sites", _names(self.attachment_sites, "attachment_sites")
        )
        object.__setattr__(self, "outputs", _names(self.outputs, "outputs"))
        object.__setattr__(
            self, "target_bodies", _names(self.target_bodies, "target_bodies", allow_empty=True)
        )
        if self.contact_body_names is not None:
            if isinstance(self.contact_body_names, (str, bytes)) or not isinstance(
                self.contact_body_names, Sequence
            ):
                raise TypeError(
                    "contact_body_names must be a sequence aligned with attachment_sites"
                )
            contact_body_names = tuple(self.contact_body_names)
            if len(contact_body_names) != len(self.attachment_sites) or any(
                not isinstance(name, str) or not name for name in contact_body_names
            ):
                raise ValueError(
                    "contact_body_names must contain one non-empty body name per attachment site"
                )
            object.__setattr__(self, "contact_body_names", contact_body_names)
        if self.target_geom_names is not None:
            object.__setattr__(
                self,
                "target_geom_names",
                _names(self.target_geom_names, "target_geom_names"),
            )
        if self.model_types is not None:
            model_types = _names(self.model_types, "model_types", allow_duplicates=True)
            if len(model_types) != len(self.attachment_sites):
                raise ValueError("model_types must contain one model type per attachment site")
            object.__setattr__(self, "model_types", model_types)
        if not isinstance(self.model_config, Mapping):
            raise TypeError("TactileSensorCfg model_config must be a mapping")
        reserved = {"model_types", "outputs", "device"}.intersection(self.model_config)
        if reserved:
            names = ", ".join(sorted(reserved))
            raise ValueError(
                f"TactileSensorCfg {names} must be configured through the UniLab tactile "
                "config or environment tensor device, not model_config"
            )
        object.__setattr__(self, "model_config", dict(self.model_config))

    @property
    def runtime_key(self) -> str:
        """Stable per-environment sensor identity used by multiple terms."""
        if self.name is not None:
            return self.name
        sites = ",".join(self.attachment_sites)
        return f"{self.sensor_type}:{self.entity_name}:{sites}"


def _select_tactile_collision(
    collision: RayCollisionDescription,
    object_geom_names: Sequence[str],
    object_body_names: Sequence[str],
    sensor_body_names: Sequence[str],
) -> RayCollisionDescription:
    """Keep only requested object geometry and the bodies needed to pose it."""
    geom_index = {name: index for index, name in enumerate(collision.geom_names)}
    missing_geoms = tuple(name for name in object_geom_names if name not in geom_index)
    if missing_geoms:
        raise ValueError(
            f"tactile target geoms are absent from collision geometry: {missing_geoms}"
        )
    selected_geom_names = set(object_geom_names)
    selected_geom_indices = tuple(
        index for index, name in enumerate(collision.geom_names) if name in selected_geom_names
    )
    body_index = {name: index for index, name in enumerate(collision.scene.body_names)}
    required_body_names = set(object_body_names) | set(sensor_body_names)
    missing_bodies = tuple(name for name in required_body_names if name not in body_index)
    if missing_bodies:
        raise ValueError(
            f"tactile pose bodies are absent from collision geometry: {missing_bodies}"
        )
    if collision.body_parent_ids is None or int(collision.body_parent_ids[0]) == -1:
        required_body_names.add(collision.scene.body_names[0])
    required_body_names.update(
        collision.scene.body_names[int(collision.scene.geom_body_ids[index])]
        for index in selected_geom_indices
    )
    selected_body_names = tuple(
        name for name in collision.scene.body_names if name in required_body_names
    )
    selected_body_indices = tuple(body_index[name] for name in selected_body_names)
    selected_body_index = {old: new for new, old in enumerate(selected_body_indices)}
    selected_scene = RaySceneDescription(
        num_bodies=len(selected_body_names),
        geom_types=tuple(collision.scene.geom_types[index] for index in selected_geom_indices),
        geom_sizes=collision.scene.geom_sizes[list(selected_geom_indices)],
        geom_local_pos=collision.scene.geom_local_pos[list(selected_geom_indices)],
        geom_local_quat=collision.scene.geom_local_quat[list(selected_geom_indices)],
        geom_body_ids=[
            selected_body_index[int(collision.scene.geom_body_ids[index])]
            for index in selected_geom_indices
        ],
        body_names=selected_body_names,
    )
    # RayCollisionDescription materializes this table even for primitive-only scenes.
    assert collision.geom_mesh_ids is not None
    source_mesh_ids = collision.geom_mesh_ids[list(selected_geom_indices)]
    selected_mesh_ids = tuple(sorted({int(mesh_id) for mesh_id in source_mesh_ids if mesh_id >= 0}))
    mesh_index_map = {old: new for new, old in enumerate(selected_mesh_ids)}
    geom_mesh_ids = [mesh_index_map.get(int(mesh_id), -1) for mesh_id in source_mesh_ids]
    body_parent_ids = None
    if collision.body_parent_ids is not None:
        body_parent_ids = [
            selected_body_index.get(int(collision.body_parent_ids[index]), -1)
            for index in selected_body_indices
        ]
    return RayCollisionDescription(
        scene=selected_scene,
        geom_names=tuple(collision.geom_names[index] for index in selected_geom_indices),
        geom_tags=tuple(collision.geom_tags[index] for index in selected_geom_indices),
        meshes=tuple(collision.meshes[index] for index in selected_mesh_ids),
        geom_mesh_ids=geom_mesh_ids,
        body_parent_ids=body_parent_ids,
    )


def _select_tactile_geometry_state(
    geometry_state: RayGeometryState | None,
    geom_names: Sequence[str],
) -> RayGeometryState | None:
    if geometry_state is None:
        return None
    names = tuple(geom_names)
    if geometry_state.geom_names == names:
        return geometry_state
    state_index = {name: index for index, name in enumerate(geometry_state.geom_names)}
    missing = tuple(name for name in names if name not in state_index)
    if missing:
        raise ValueError(f"tactile geometry state is missing collision geoms: {missing}")
    indices = [state_index[name] for name in names]
    return RayGeometryState(
        num_envs=geometry_state.num_envs,
        geom_names=names,
        geom_sizes=geometry_state.geom_sizes[:, indices],
        geom_local_pos=geometry_state.geom_local_pos[:, indices],
        geom_local_quat=geometry_state.geom_local_quat[:, indices],
        geom_enabled=geometry_state.geom_enabled[:, indices],
        geom_mesh_ids=geometry_state.geom_mesh_ids[:, indices],
    )


def _sensor_cfg(value: Any) -> TactileSensorCfg:
    if isinstance(value, Mapping):
        value = TactileSensorCfg(**value)
    if not isinstance(value, TactileSensorCfg):
        raise TypeError("TactileScan requires params['tactile_sensor'] to be a config mapping")
    return value


class _TactileRuntime:
    """One shared sensor lifecycle and result carrier per environment config."""

    def __init__(self, cfg: TactileSensorCfg, env: ManagerBasedRlEnv) -> None:
        from unisim import create_tactile_sensor
        from unisim.perception.tactile import TactileContactBatch, TactileSceneDescription

        self.cfg = cfg
        self.env = env
        self.device = torch.device(env.device)
        if self.device.type == "cuda" and self.device.index is None:
            if not torch.cuda.is_available():
                raise RuntimeError("TactileScan requires an available CUDA device")
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.closed = False
        self._collision = None
        self._geometry_state = None
        self._object_geom_names: tuple[str, ...] | None = None
        self._scene_description = None
        self._pose_reader: ScenePoseReader | None = None
        self._contact_names: tuple[str, ...] = ()
        self._pair_indices_by_site: tuple[tuple[int, ...], ...] = ()
        self._compiled_pair_indices_by_site: tuple[torch.Tensor, ...] = ()
        self._contact_batch_type = TactileContactBatch
        self._scene_description_type = TactileSceneDescription
        self._frames = tuple(env.backend.get_ray_site_frames(cfg.attachment_sites))
        if tuple(frame.site_name for frame in self._frames) != tuple(cfg.attachment_sites):
            raise ValueError("backend site frames did not preserve attachment_sites order")

        model_config = dict(cfg.model_config)
        model_config["outputs"] = tuple(cfg.outputs)
        model_config["device"] = str(self.device)
        if cfg.model_types is not None:
            model_config["model_types"] = tuple(cfg.model_types)
        self.sensor = create_tactile_sensor(
            cfg.sensor_type,
            num_envs=env.num_envs,
            num_sensors=len(self._frames),
            config=model_config,
        )
        try:
            self._initialize_sensor(cfg, env)
        except BaseException:
            self.sensor.close()
            self.closed = True
            raise

    def _initialize_sensor(self, cfg: TactileSensorCfg, env: ManagerBasedRlEnv) -> None:
        capabilities = self.sensor.get_tactile_capabilities()
        self._capabilities = capabilities
        profile = f"torch_{self.device.type}"
        if profile not in capabilities.output_profiles:
            raise NotImplementedError(
                f"tactile sensor '{cfg.sensor_type}' has no {profile} output profile"
            )
        if not (
            capabilities.supports_selected_environments and capabilities.supports_selected_advance
        ):
            raise NotImplementedError(
                f"tactile sensor '{cfg.sensor_type}' does not support selected environment reset"
            )
        if self.device.type == "cuda" and capabilities.stream_event_ownership != "caller":
            raise NotImplementedError(
                f"tactile sensor '{cfg.sensor_type}' does not use the caller-owned CUDA stream"
            )
        self.specs = {spec.name: spec for spec in self.sensor.describe_outputs(len(self._frames))}
        unknown_outputs = set(cfg.outputs) - set(self.specs)
        if unknown_outputs:
            raise ValueError(
                f"tactile provider does not declare outputs: {sorted(unknown_outputs)}"
            )
        self._output_dtypes: dict[str, torch.dtype] = {}
        for name in cfg.outputs:
            spec = self.specs[name]
            if not spec.shape or spec.shape[0] != env.num_envs:
                raise ValueError(
                    f"tactile output {name!r} must declare environment axis "
                    f"{env.num_envs}, got {spec.shape}"
                )
            if any(dimension is None for dimension in spec.shape):
                raise ValueError(f"tactile output {name!r} must have a fixed shape")
            dtype = getattr(torch, spec.dtype, None)
            if not isinstance(dtype, torch.dtype):
                raise TypeError(
                    f"tactile output {name!r} declares unsupported Torch dtype {spec.dtype!r}"
                )
            self._output_dtypes[name] = dtype
        self.inputs = frozenset(
            input_name for name in cfg.outputs for input_name in self.specs[name].inputs
        )
        self.requires_collision = "collision_geometry" in self.inputs
        self.requires_pose = "pose" in self.inputs
        self.requires_contacts = "contact_data" in self.inputs
        if self.requires_pose and profile not in capabilities.pose_input_profiles:
            raise NotImplementedError(
                f"tactile sensor '{cfg.sensor_type}' has no {profile} pose input profile"
            )
        if self.requires_contacts and profile not in capabilities.contact_input_profiles:
            raise NotImplementedError(
                f"tactile sensor '{cfg.sensor_type}' has no {profile} contact input profile"
            )
        if (self.requires_collision or self.requires_contacts) and not cfg.target_bodies:
            raise ValueError("collision and contact tactile outputs require explicit target_bodies")
        if cfg.sync_geometry and not self.requires_collision:
            raise ValueError(
                "sync_geometry requires a selected output that uses collision geometry"
            )
        if cfg.sync_geometry and not (
            capabilities.supports_geometry_sync or capabilities.supports_geometry_rebuild
        ):
            raise NotImplementedError(
                f"tactile sensor '{cfg.sensor_type}' does not support geometry synchronization"
            )

        if self.requires_contacts:
            contact_body_names = cfg.contact_body_names or tuple(
                frame.body_name for frame in self._frames
            )
            ordered_pairs = tuple(
                dict.fromkeys(
                    (contact_body_name, target_body)
                    for contact_body_name in contact_body_names
                    for target_body in cfg.target_bodies
                )
            )
            if any(first == second for first, second in ordered_pairs):
                raise ValueError("tactile contact target cannot be the sensor attachment body")
            self._contact_names = tuple(
                env.backend.resolve_body_pair_contact_sensor_names(ordered_pairs)
            )
            pair_index = {pair: index for index, pair in enumerate(ordered_pairs)}
            self._pair_indices_by_site = tuple(
                tuple(pair_index[(contact_body_name, target)] for target in cfg.target_bodies)
                for contact_body_name in contact_body_names
            )
        self._bound = False

        self._contact_active = torch.zeros(
            (env.num_envs, len(self._frames)), dtype=torch.bool, device=self.device
        )
        self._contact_count = torch.zeros(
            (env.num_envs, len(self._frames)), dtype=torch.int32, device=self.device
        )
        self._contact_position = torch.zeros(
            (env.num_envs, len(self._frames), 3), dtype=torch.float32, device=self.device
        )
        self._contact_force = torch.zeros_like(self._contact_position)
        self._contact_input = self._contact_batch_type(
            sensor_names=tuple(frame.site_name for frame in self._frames),
            active=self._contact_active,
            count=self._contact_count,
            position_w=self._contact_position,
            force_w=self._contact_force,
        )
        self._float_outputs: dict[str, torch.Tensor] = {}
        self._latest_outputs: Mapping[str, torch.Tensor] | None = None
        for name in cfg.outputs:
            spec = self.specs[name]
            if spec.dtype != "float32":
                self._float_outputs[name] = torch.empty(
                    tuple(spec.shape), dtype=torch.float32, device=self.device
                )

    @property
    def requires_full_scene_pose(self) -> bool:
        return self.requires_pose and self.requires_collision

    @property
    def tensor_body_names(self) -> tuple[str, ...] | None:
        if not self.requires_pose or self.requires_full_scene_pose:
            return None
        return tuple(dict.fromkeys(frame.body_name for frame in self._frames))

    @property
    def tensor_body_fields(self) -> tuple[str, ...]:
        return ("pos_w", "quat_w")

    @property
    def tensor_body_pair_contact_names(self) -> tuple[str, ...] | None:
        return self._contact_names or None

    def bind_read_phase(self) -> None:
        if self.closed:
            return
        if self._bound:
            return
        try:
            plan = getattr(self.env.scene, "read_plan", None)
            if plan is None:
                raise NotImplementedError("TactileScan requires the Manager packed Torch read plan")
            if self.requires_contacts:
                compiled_names = tuple(plan.body_pair_contact_names.get(self.cfg.entity_name, ()))
                compiled_index = {name: index for index, name in enumerate(compiled_names)}
                contact_device = plan.body_pair_contact_device(self.cfg.entity_name)
                missing = tuple(name for name in self._contact_names if name not in compiled_index)
                if missing:
                    raise KeyError(
                        f"tactile contact sensors are absent from the read plan: {missing}"
                    )
                self._compiled_pair_indices_by_site = tuple(
                    torch.tensor(
                        tuple(
                            compiled_index[self._contact_names[pair_index]] for pair_index in site
                        ),
                        dtype=torch.long,
                        device=contact_device,
                    )
                    for site in self._pair_indices_by_site
                )
            if self.requires_pose and self._pose_reader is None:
                scene_description = self._make_scene_description()
                self._scene_description = scene_description
                pose_body_names = tuple(scene_description.pose_body_names)
                static_root = None
                if self._collision is not None and (
                    self._collision.body_parent_ids is None
                    or int(self._collision.body_parent_ids[0]) == -1
                ):
                    static_root = pose_body_names[0]
                self._pose_reader = ScenePoseReader(
                    self.env,
                    pose_body_names,
                    required_body_names=tuple(
                        dict.fromkeys(frame.body_name for frame in self._frames)
                    ),
                    required_entity=self.cfg.entity_name,
                    static_root=static_root,
                )
            elif self._scene_description is None:
                self._scene_description = self._make_scene_description()
            assert self._scene_description is not None
            self.sensor.materialize(self._scene_description)
            self._geometry_state = self._scene_description.geometry_state
            self._bound = True
        except BaseException:
            self.close()
            raise

    def _make_scene_description(
        self,
        *,
        collision: Any = None,
        object_geom_names: tuple[str, ...] | None = None,
        geometry_state: Any = None,
    ) -> Any:
        pose_body_names: tuple[str, ...]
        if self.requires_collision:
            if collision is None:
                collision = self.env.backend.get_ray_collision_description()
            full_collision = collision
            body_names = tuple(full_collision.scene.body_names)
            if object_geom_names is not None:
                object_geom_names = tuple(object_geom_names)
            elif self.cfg.target_geom_names is None:
                object_geom_names = tuple(
                    geom_name
                    for geom_name, body_id in zip(
                        full_collision.geom_names,
                        full_collision.scene.geom_body_ids.tolist(),
                        strict=True,
                    )
                    if body_names[int(body_id)] in self.cfg.target_bodies
                )
            else:
                object_geom_names = tuple(self.cfg.target_geom_names)
            if not object_geom_names:
                raise ValueError("target_bodies resolve to no collision geometry")
            collision = _select_tactile_collision(
                full_collision,
                object_geom_names,
                self.cfg.target_bodies,
                tuple(frame.body_name for frame in self._frames),
            )
            pose_body_names = tuple(collision.scene.body_names)
            self._collision = collision
            self._object_geom_names = object_geom_names
            if self.cfg.sync_geometry and geometry_state is None:
                geometry_state = self.env.backend.get_ray_geometry_state()
            geometry_state = _select_tactile_geometry_state(geometry_state, collision.geom_names)
        else:
            pose_body_names = tuple(dict.fromkeys(frame.body_name for frame in self._frames))
        return self._scene_description_type(
            collision=collision,
            object_body_names=tuple(self.cfg.target_bodies),
            sensor_frames=self._frames,
            object_geom_names=object_geom_names,
            geometry_state=geometry_state,
            pose_body_names=pose_body_names,
        )

    def compute(self, env_ids: torch.Tensor | None = None) -> Mapping[str, torch.Tensor]:
        if self.closed:
            raise RuntimeError("tactile runtime is closed")
        if not self._bound:
            raise RuntimeError("TactileScan must bind its read phase before compute")
        self._latest_outputs = None
        rows = env_ids
        if rows is not None and rows.shape[0] == self.env.num_envs:
            rows = None
        plan = getattr(self.env.scene, "read_plan", None)
        if plan is None or not plan.ready:
            raise RuntimeError("TactileScan requires a refreshed SceneTensorReadPlan")
        if self.requires_pose:
            assert self._pose_reader is not None
            pose = self._pose_reader.refresh(plan)
            self.sensor.update_pose(pose.pos_w, pose.quat_w, env_ids=rows)
        if self.requires_contacts:
            compiled_names = tuple(plan.body_pair_contact_names[self.cfg.entity_name])
            contacts = plan.body_pair_contact_view(self.cfg.entity_name, compiled_names)
            self._aggregate_contacts(contacts, rows)
            self.sensor.update_contact_data(self._contact_input, env_ids=rows)
        self.sensor.advance(env_ids=rows)
        outputs = self.sensor.read()
        if not isinstance(outputs, Mapping):
            raise TypeError("tactile sensor read() must return a field mapping")
        published: dict[str, torch.Tensor] = {}
        for name in self.cfg.outputs:
            if name not in outputs:
                raise TypeError(f"tactile sensor did not return selected output {name!r}")
            output = outputs[name]
            spec = self.specs[name]
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"tactile output {name!r} must be a Torch tensor for UniLab")
            if tuple(output.shape) != tuple(spec.shape):
                raise ValueError(
                    f"tactile output {name!r} shape {tuple(output.shape)} "
                    f"does not match declared shape {spec.shape}"
                )
            if output.dtype != self._output_dtypes[name]:
                raise TypeError(
                    f"tactile output {name!r} dtype {output.dtype} "
                    f"does not match declared dtype {spec.dtype}"
                )
            if output.device != self.device:
                raise ValueError(
                    f"tactile output {name!r} is on {output.device}, expected {self.device}"
                )
            buffer = self._float_outputs.get(name)
            if buffer is None:
                published[name] = output
            else:
                buffer.copy_(output)
                published[name] = buffer
        self._latest_outputs = published
        return published

    def field(self, name: str) -> torch.Tensor:
        if name not in self.cfg.outputs:
            raise KeyError(f"tactile field {name!r} was not selected")
        return self.compute()[name]

    def read_current(self, name: str) -> torch.Tensor:
        """Read a field from the most recent observation compute without advancing."""
        if name not in self.cfg.outputs:
            raise KeyError(f"tactile field {name!r} was not selected")
        return self.read_current_outputs()[name]

    def read_current_outputs(self) -> Mapping[str, torch.Tensor]:
        """Return the last valid output mapping without advancing the sensor."""
        if self.closed:
            raise RuntimeError("tactile runtime is closed")
        if self._latest_outputs is None:
            raise RuntimeError("TactileScan has no current output; compute an observation first")
        return self._latest_outputs

    def _aggregate_contacts(self, contacts: Any, rows: torch.Tensor | None) -> None:
        source_count = contacts.count
        source_position = contacts.position_w
        source_force = contacts.force_w
        source_rows = None if rows is None else rows.to(device=source_count.device)
        destination_rows = None if rows is None else rows.to(device=self.device)
        for site_index, index in enumerate(self._compiled_pair_indices_by_site):
            if rows is None:
                counts = source_count.index_select(1, index)
                forces = source_force.index_select(1, index)
                pair_positions = source_position.index_select(1, index)
            else:
                assert source_rows is not None
                counts = source_count.index_select(0, source_rows).index_select(1, index)
                forces = source_force.index_select(0, source_rows).index_select(1, index)
                pair_positions = source_position.index_select(0, source_rows).index_select(1, index)
            total_count = counts.sum(dim=1)
            total_force = forces.sum(dim=1)
            weighted_position = (pair_positions * counts.to(pair_positions.dtype)[..., None]).sum(
                dim=1
            )
            total_position = torch.where(
                total_count[:, None] > 0,
                weighted_position / total_count.clamp_min(1).to(weighted_position.dtype)[:, None],
                0.0,
            )
            if rows is None:
                self._contact_active[:, site_index].copy_(total_count > 0)
                self._contact_count[:, site_index].copy_(total_count)
                self._contact_force[:, site_index].copy_(total_force)
                self._contact_position[:, site_index].copy_(total_position)
            else:
                assert destination_rows is not None
                self._contact_active[:, site_index].index_copy_(
                    0, destination_rows, (total_count > 0).to(device=self.device)
                )
                self._contact_count[:, site_index].index_copy_(
                    0,
                    destination_rows,
                    total_count.to(device=self.device, dtype=self._contact_count.dtype),
                )
                self._contact_force[:, site_index].index_copy_(
                    0, destination_rows, total_force.to(device=self.device)
                )
                self._contact_position[:, site_index].index_copy_(
                    0, destination_rows, total_position.to(device=self.device)
                )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._latest_outputs = None
        if self.cfg.sync_geometry:
            self._sync_geometry_after_reset(env_ids)
        self.sensor.reset(env_ids)

    def _sync_geometry_after_reset(self, env_ids: Any) -> None:
        if self._scene_description is None or self._collision is None:
            raise RuntimeError("geometry synchronization requires a materialized collision scene")
        geometry_state = _select_tactile_geometry_state(
            self.env.backend.get_ray_geometry_state(), self._collision.geom_names
        )
        if not _geometry_state_changed(self._geometry_state, geometry_state):
            return
        scene = self._make_scene_description(
            collision=self._collision,
            object_geom_names=self._object_geom_names,
            geometry_state=geometry_state,
        )
        if self._capabilities.supports_geometry_sync:
            self.sensor.sync_geometry(scene)
        elif self._capabilities.supports_geometry_rebuild:
            if not _selects_all_rows(env_ids, self.env.num_envs):
                raise NotImplementedError(
                    f"tactile sensor '{self.cfg.sensor_type}' can only rebuild geometry "
                    "at a full environment reset; partial reset geometry changes would "
                    "clear non-reset sensor history"
                )
            self.sensor.rebuild(scene)
        else:
            raise NotImplementedError(
                f"tactile sensor '{self.cfg.sensor_type}' cannot synchronize changed geometry"
            )
        self._scene_description = scene
        self._geometry_state = geometry_state

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._latest_outputs = None
        self.sensor.close()


class TactileScan(ManagerTermBase):
    """Publish one declared field from a shared, environment-owned UniTac sensor."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        tactile_cfg = cfg.params.get("tactile_sensor")
        field_name = cfg.params.get("field")
        tactile_cfg = _sensor_cfg(tactile_cfg)
        if not isinstance(field_name, str) or not field_name:
            raise TypeError("TactileScan requires a non-empty params['field']")
        if field_name not in tactile_cfg.outputs:
            raise KeyError(f"tactile output {field_name!r} is not selected by this sensor")
        runtimes = getattr(env, "_tactile_scan_runtimes", None)
        if runtimes is None:
            runtimes = {}
            setattr(env, "_tactile_scan_runtimes", runtimes)
        runtime = runtimes.get(tactile_cfg.runtime_key)
        if runtime is None:
            runtime = _TactileRuntime(tactile_cfg, env)
            runtimes[tactile_cfg.runtime_key] = runtime
        elif runtime.cfg != tactile_cfg:
            raise ValueError(
                f"tactile sensor runtime name {tactile_cfg.runtime_key!r} is already used "
                "with a different configuration"
            )
        if field_name not in runtime.specs or field_name not in tactile_cfg.outputs:
            raise KeyError(f"tactile output {field_name!r} is not selected by this sensor")
        self._runtime = runtime
        self.field_name = field_name
        self.entity_name = tactile_cfg.entity_name
        self.observation_shape = tuple(runtime.specs[field_name].shape[1:])

    @property
    def requires_full_scene_pose(self) -> bool:
        return self._runtime.requires_full_scene_pose

    @property
    def tensor_body_names(self) -> tuple[str, ...] | None:
        return self._runtime.tensor_body_names

    @property
    def tensor_body_pair_contact_names(self) -> tuple[str, ...] | None:
        return self._runtime.tensor_body_pair_contact_names

    @property
    def tensor_body_fields(self) -> tuple[str, ...]:
        return self._runtime.tensor_body_fields

    def bind_read_phase(self) -> None:
        self._runtime.bind_read_phase()

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        tactile_sensor: TactileSensorCfg | None = None,
        field: str | None = None,
    ) -> torch.Tensor:
        if env is not self._env:
            raise ValueError("TactileScan cannot be called with a different environment")
        if tactile_sensor is not None and _sensor_cfg(tactile_sensor) != self._runtime.cfg:
            raise ValueError("TactileScan was bound to a different TactileSensorCfg")
        if field is not None and field != self.field_name:
            raise ValueError("TactileScan was bound to a different tactile field")
        return self._runtime.field(self.field_name)

    def compute_with_cache(
        self,
        env: ManagerBasedRlEnv,
        *,
        share_cache: dict[Any, Any],
        update_history: bool,
        env_ids: torch.Tensor | None,
        tactile_sensor: TactileSensorCfg | None = None,
        field: str | None = None,
    ) -> torch.Tensor:
        if env is not self._env:
            raise ValueError("TactileScan cannot be called with a different environment")
        if tactile_sensor is not None and _sensor_cfg(tactile_sensor) != self._runtime.cfg:
            raise ValueError("TactileScan was bound to a different TactileSensorCfg")
        if field is not None and field != self.field_name:
            raise ValueError("TactileScan was bound to a different tactile field")
        cache_key = ("tactile_runtime", id(self._runtime))
        if cache_key not in share_cache:
            share_cache[cache_key] = (
                self._runtime.compute(env_ids)
                if update_history
                else self._runtime.read_current_outputs()
            )
        return share_cache[cache_key][self.field_name]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._runtime.reset(env_ids)

    def read_current(self) -> torch.Tensor:
        """Return this term's latest field without advancing the sensor."""
        return self._runtime.read_current(self.field_name)

    def close(self) -> None:
        self._runtime.close()


__all__ = ["TactileScan", "TactileSensorCfg"]


def _geometry_state_changed(previous: Any, current: Any) -> bool:
    if previous is None:
        return True
    if previous.num_envs != current.num_envs or previous.geom_names != current.geom_names:
        return True
    return any(
        memoryview(getattr(previous, name)) != memoryview(getattr(current, name))
        for name in (
            "geom_sizes",
            "geom_local_pos",
            "geom_local_quat",
            "geom_enabled",
            "geom_mesh_ids",
        )
    )


def _selects_all_rows(env_ids: Any, num_envs: int) -> bool:
    if env_ids is None:
        return True
    return isinstance(env_ids, torch.Tensor) and env_ids.ndim == 1 and env_ids.numel() == num_envs
