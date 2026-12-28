"""UniLab configuration owner layered over the package-neutral UniSim scene."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from hydra.utils import instantiate
from unisim.dr.types import FixedVariantLayout, FixedVariantPlan, ModelSourceDescriptor
from unisim.scene import (
    SceneCfg as _UniSimSceneCfg,
)
from unisim.scene import (
    TerrainSceneCfg,
    resolve_scene_default_qpos,
    resolve_scene_fragment_path,
)
from unisim.scene.entities import EntityInitialState, EntityVariantBinding, SceneEntitySpec

from unilab.base.entity import EntityCfg, NamesCfg

if TYPE_CHECKING:
    from unisim.perception.descriptors import SiteFrameDescription


_Mesh = TypeVar("_Mesh")


def _materialize_mesh(raw: object, mesh_type: type[_Mesh]) -> _Mesh:
    """Resolve a mesh record or Hydra generator against the installed FEM type."""
    if isinstance(raw, mesh_type):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError("deformable_meshes entries must be DeformableMesh or mappings")
    if "_target_" not in raw:
        return mesh_type(**raw)
    mesh = instantiate(raw)
    if not isinstance(mesh, mesh_type):
        raise TypeError(
            f"deformable_meshes _target_ {raw['_target_']!r} must return "
            f"{mesh_type.__name__}, got {type(mesh).__name__}"
        )
    return mesh


@dataclass
class SceneCfg(_UniSimSceneCfg):
    """Task-owned scene declaration with UniLab entity materialization.

    Physics scene fields and all backend-facing behavior are implemented by
    UniSim.  UniLab only converts Hydra/OmegaConf entity mappings into the
    manager facade's :class:`EntityCfg` records on the cold configuration path.

    ``tracked_body_names`` is an explicit, ordered selection for backends that
    inject named body-state sensors. ``None`` preserves the backend's existing
    full request; EntityCfg selectors remain the source of truth for Manager
    body reads. Concrete (non-pattern) EntityCfg selectors may still derive the
    default selection on MuJoCo and MJWarp for backward compatibility. Declared
    sites contribute their dynamic owning bodies when the authored model can be
    compiled before backend materialization; composed or unavailable sources
    retain the full request.
    """

    model_file: str = ""
    fragment_files: list[str] = field(default_factory=list)
    terrain: TerrainSceneCfg | None = None
    entities: dict[str, object] = field(default_factory=dict)
    entity_assets: tuple[SceneEntitySpec, ...] = ()
    entity_variant: EntityVariantBinding | None = None
    primary_entity: str | None = None
    tracked_body_names: tuple[str, ...] | list[str] | None = None

    @classmethod
    def physical_fields(cls, values: Mapping[str, Any]) -> tuple[str, ...]:
        """Leave physical records and nested generators for scene materialization."""
        fields = ("entity_assets", "entity_variant")
        if "deformable_meshes" not in values:
            return fields
        if not hasattr(cls, "deformable_meshes"):
            cls.require_fem()
        return (*fields, "deformable_meshes")

    @staticmethod
    def require_fem() -> type[Any]:
        """Resolve the optional FEM contract before interpreting a mesh override."""
        from unisim import scene as scene_api

        mesh_type = getattr(scene_api, "DeformableMesh", None)
        if not isinstance(mesh_type, type) or not hasattr(_UniSimSceneCfg, "deformable_meshes"):
            raise RuntimeError(
                "FEM meshes require a UniSim build with DeformableMesh. "
                "See docs/deformable.md for the paired installation."
            )
        return mesh_type

    def materialize_entities(self) -> None:
        """Convert task/Hydra physical records without importing a physics SDK."""
        records = getattr(self, "deformable_meshes", None)
        if records is not None:
            mesh_type = self.require_fem() if records else None
            self.deformable_meshes = (
                tuple(_materialize_mesh(raw, mesh_type) for raw in records) if mesh_type else ()
            )
        physical = []
        for raw in self.entity_assets:
            if isinstance(raw, SceneEntitySpec):
                physical.append(raw)
                continue
            if not isinstance(raw, Mapping):
                raise TypeError("entity_assets entries must be SceneEntitySpec or mappings")
            values = dict(raw)
            source = values.get("source")
            if isinstance(source, Mapping):
                values["source"] = ModelSourceDescriptor(**source)
            state = values.get("initial_state")
            drive = values.get("root_drive")
            if isinstance(drive, Mapping):
                from unisim.scene import entities

                drive_type = getattr(entities, "PrismaticDrive", None)
                if drive_type is None:
                    raise RuntimeError("Prismatic mounts require the paired UniSim build")
                values["root_drive"] = drive_type(**drive)
            if isinstance(state, Mapping):
                values["initial_state"] = EntityInitialState(
                    **{key: tuple(value) for key, value in state.items()}
                )
            physical.append(SceneEntitySpec(**values))
        self.entity_assets = tuple(physical)
        if isinstance(self.entity_variant, Mapping):
            binding = dict(self.entity_variant)
            plan = binding.get("plan")
            if isinstance(plan, Mapping):
                data = dict(plan)
                data["assignment"] = np.asarray(data["assignment"])
                data["variants"] = tuple(
                    ModelSourceDescriptor(**source) if isinstance(source, Mapping) else source
                    for source in data["variants"]
                )
                if "layout" in data:
                    data["layout"] = FixedVariantLayout(data["layout"])
                binding["plan"] = FixedVariantPlan(**data)
            self.entity_variant = EntityVariantBinding(**binding)
        if (
            self.entity_assets
            and self.primary_entity is not None
            and self.primary_entity not in {entity.name for entity in self.entity_assets}
        ):
            raise ValueError("primary_entity must name a declared physical entity")
        self.validate_composition()

    def __post_init__(self) -> None:
        self.materialize_entities()
        materialized: dict[str, object] = {}
        for name, value in self.entities.items():
            if isinstance(value, EntityCfg):
                materialized[name] = value
            elif isinstance(value, Mapping):
                materialized[name] = EntityCfg(**value)
            else:
                materialized[name] = value
        self.entities = materialized
        if self.tracked_body_names is not None:
            if isinstance(self.tracked_body_names, str):
                raise TypeError("SceneCfg tracked_body_names must be a sequence of body names")
            names = tuple(self.tracked_body_names)
            if not names or any(not isinstance(name, str) or not name for name in names):
                raise ValueError("SceneCfg tracked_body_names must contain non-empty body names")
            if len(set(names)) != len(names):
                raise ValueError(f"SceneCfg tracked_body_names must be unique: {names}")
            self.tracked_body_names = names
        super().__post_init__()


def _load_authored_site_frames(
    model_file: str, site_names: tuple[str, ...]
) -> tuple["SiteFrameDescription", ...]:
    import mujoco
    from unisim.backend.ray_scene import ray_site_frames_from_mujoco_model

    model_type = getattr(mujoco, "MjModel")
    model = (
        model_type.from_binary_path(model_file)
        if model_file.lower().endswith(".mjb")
        else model_type.from_xml_path(model_file)
    )
    frames: tuple[SiteFrameDescription, ...] = ray_site_frames_from_mujoco_model(model, site_names)
    return frames


def _resolve_authored_site_frames(
    sources: tuple[str, ...], names: tuple[str, ...]
) -> tuple["SiteFrameDescription", ...] | None:
    resolved: list[tuple[SiteFrameDescription, ...]] = []
    for source in sources:
        try:
            resolved.append(_load_authored_site_frames(source, names))
        except (ImportError, OSError, ValueError):
            return None

    mismatches: list[str] = []
    canonical = resolved[0]
    for variant_index, frames in enumerate(resolved[1:], start=1):
        for reference, candidate in zip(canonical, frames, strict=True):
            fields = []
            if reference.body_name != candidate.body_name:
                fields.append("site_bodyid")
            if not np.array_equal(reference.pos, candidate.pos):
                fields.append("site_pos")
            if not (
                np.array_equal(reference.quat, candidate.quat)
                or np.array_equal(reference.quat, -candidate.quat)
            ):
                fields.append("site_quat")
            if fields:
                mismatches.append(
                    f"variant {variant_index} ({sources[variant_index]!r}) changes site "
                    f"{reference.site_name!r} ({', '.join(fields)})"
                )
    if mismatches:
        raise ValueError(
            "Fixed variants must keep site frames identical because "
            "SimBackend.get_ray_site_frames exposes one canonical local frame: "
            + "; ".join(mismatches)
        )
    return canonical


def resolve_authored_site_frames(
    scene: SceneCfg, site_names: NamesCfg
) -> tuple["SiteFrameDescription", ...] | None:
    """Resolve declared sites from authored models before backend construction.

    The first fixed variant is the parent-layout reference. Site frames must be
    identical across every variant because the public backend frame contract
    exposes only one canonical local frame. ``None`` means that the source
    cannot be compiled or does not contain the declared sites, so a caller must
    retain its materialized-backend resolution path.
    """
    if not site_names:
        return ()
    if isinstance(site_names, str):
        return None
    plan = scene.fixed_variant_plan
    sources = (
        tuple(variant.model_file for variant in plan.variants)
        if plan is not None
        else (scene.model_file,)
    )
    if any(not source for source in sources):
        return None
    return _resolve_authored_site_frames(sources, tuple(site_names))


def resolve_site_parent_body_names(scene: SceneCfg, site_names: NamesCfg) -> tuple[str, ...] | None:
    """Return dynamic site-owning bodies in declaration order, or ``None`` if unresolved."""
    frames = resolve_authored_site_frames(scene, site_names)
    if frames is None:
        return None
    return tuple(dict.fromkeys(frame.body_name for frame in frames if frame.body_name != "world"))


def validate_fixed_variant_site_frames(scene: SceneCfg) -> None:
    """Fail closed when declared site frames differ between fixed model variants."""
    if scene.fixed_variant_plan is not None:
        for entity_name, entity in scene.entities.items():
            if not isinstance(entity, EntityCfg) or not entity.site_names:
                continue
            if resolve_authored_site_frames(scene, entity.site_names) is None:
                raise NotImplementedError(
                    f"Entity '{entity_name}' fixed-variant site frames cannot be validated from "
                    "the authored model sources; declare sites in complete MJCF/MJB variant "
                    "sources so per-world poses cannot be published incorrectly"
                )
        return

    binding = scene.entity_variant
    if binding is None:
        return
    prefix = binding.target_entity + "/"
    sources = tuple(variant.model_file for variant in binding.plan.variants)
    for entity_name, entity in scene.entities.items():
        if not isinstance(entity, EntityCfg) or not entity.site_names:
            continue
        physical_entity = entity.physical_entity
        if physical_entity is None and entity.root_body_name and "/" in entity.root_body_name:
            physical_entity = entity.root_body_name.split("/", 1)[0]
        if physical_entity != binding.target_entity:
            continue
        if isinstance(entity.site_names, str):
            resolved = None
        else:
            names = tuple(entity.site_names)
            if any(not name.startswith(prefix) for name in names):
                raise ValueError("mapped logical selectors must belong to their physical entity")
            resolved = _resolve_authored_site_frames(
                sources, tuple(name[len(prefix) :] for name in names)
            )
        if resolved is None:
            raise NotImplementedError(
                f"Entity '{entity_name}' fixed-variant site frames cannot be validated from "
                "the authored model sources; declare sites in complete MJCF/MJB variant "
                "sources so per-world poses cannot be published incorrectly"
            )


__all__ = [
    "SceneCfg",
    "TerrainSceneCfg",
    "resolve_authored_site_frames",
    "resolve_scene_default_qpos",
    "resolve_scene_fragment_path",
    "resolve_site_parent_body_names",
    "validate_fixed_variant_site_frames",
]
