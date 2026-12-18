"""Manager integration tests for UniTac tactile observations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from tests.managers.conftest import FakeEnv
from unisim.perception.descriptors import SiteFrameDescription
from unisim.perception.ray_query import (
    GeomType,
    RayCollisionDescription,
    RayGeometryState,
    RaySceneDescription,
)

pytest.importorskip(
    "unisim.perception.tactile",
    reason="tactile contract is provided by the UniSim feat/unitac change",
)
from unisim.perception.tactile import TactileFieldSpec, TactileSensorCapabilities

from unilab.envs import ManagerBasedRlEnv
from unilab.envs.mdp.tactile_observation import TactileScan, TactileSensorCfg
from unilab.managers import (
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
    UniformNoiseCfg,
)


class _ReadPlan:
    ready = True

    def __init__(self, num_envs: int) -> None:
        self.pos_w = torch.zeros((num_envs, 1, 3), dtype=torch.float32)
        self.quat_w = torch.zeros((num_envs, 1, 4), dtype=torch.float32)
        self.quat_w[..., 0] = 1.0

    def ray_pose_view(self, entity_name: str, body_names: tuple[str, ...]) -> Any:
        assert entity_name == "robot"
        assert body_names == ("finger",)
        return SimpleNamespace(body_names=body_names, pos_w=self.pos_w, quat_w=self.quat_w)


class _Backend:
    def __init__(self, num_envs: int) -> None:
        self._num_envs = num_envs
        self.body_ids = {"finger": 0}
        self.site_frame = SiteFrameDescription(
            "finger_pad",
            "finger",
            np.zeros(3, dtype=np.float64),
            np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64),
        )

    def get_ray_site_frames(self, names: tuple[str, ...]) -> tuple[SiteFrameDescription, ...]:
        assert names == ("finger_pad",)
        return (self.site_frame,)

    def get_body_ids(self, names: tuple[str, ...]) -> np.ndarray:
        return np.asarray([self.body_ids[name] for name in names], dtype=np.int64)


class _Sensor:
    tactile_type = "fake"

    def __init__(self, num_envs: int, num_sensors: int) -> None:
        self.num_envs = num_envs
        self.num_sensors = num_sensors
        self.capabilities = TactileSensorCapabilities(
            pose_input_profiles=("torch_cpu",),
            output_profiles=("torch_cpu",),
            supports_selected_environments=True,
            supports_selected_advance=True,
        )
        self.fields = {
            "image": TactileFieldSpec(
                "image",
                (num_envs, num_sensors, 2, 3),
                "uint8",
                "index",
                "sensor_local",
                ("environment", "sensor", "row", "column"),
                "sensor",
                "until next advance, reset, or close",
                ("pose",),
            ),
            "depth": TactileFieldSpec(
                "depth",
                (num_envs, num_sensors, 2),
                "float32",
                "mm",
                "sensor_local",
                ("environment", "sensor", "sample"),
                "sensor",
                "until next advance, reset, or close",
                ("pose",),
            ),
        }
        self.image = torch.zeros((num_envs, num_sensors, 2, 3), dtype=torch.uint8)
        self.depth = torch.zeros((num_envs, num_sensors, 2), dtype=torch.float32)
        self.pose_updates = 0
        self.advance_calls: list[torch.Tensor | None] = []
        self.read_calls = 0
        self.closed = 0

    def get_tactile_capabilities(self) -> TactileSensorCapabilities:
        return self.capabilities

    def describe_outputs(self, sensor_count: int) -> tuple[TactileFieldSpec, ...]:
        assert sensor_count == self.num_sensors
        return tuple(self.fields.values())

    def materialize(self, scene: Any) -> None:
        self.scene = scene

    def update_pose(self, body_pos: torch.Tensor, body_quat: torch.Tensor, env_ids=None) -> None:
        assert body_pos.shape == (self.num_envs, 1, 3)
        assert body_quat.shape == (self.num_envs, 1, 4)
        self.pose_updates += 1

    def update_contact_data(self, contacts: Any, env_ids=None) -> None:
        raise AssertionError("the fake outputs do not require contact input")

    def advance(self, env_ids=None) -> None:
        rows = None if env_ids is None else env_ids.clone()
        self.advance_calls.append(rows)
        if env_ids is None:
            self.image.add_(1)
            self.depth.add_(1.0)
        else:
            self.image.index_add_(0, env_ids, torch.ones_like(self.image.index_select(0, env_ids)))
            self.depth.index_add_(0, env_ids, torch.ones_like(self.depth.index_select(0, env_ids)))

    def read(self) -> dict[str, torch.Tensor]:
        self.read_calls += 1
        return {"image": self.image, "depth": self.depth}

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.image.zero_()
            self.depth.zero_()
        else:
            self.image.index_fill_(0, env_ids, 0)
            self.depth.index_fill_(0, env_ids, 0.0)

    def close(self) -> None:
        self.closed += 1


def _tactile_env(monkeypatch: pytest.MonkeyPatch, *, num_envs: int = 4):
    env = FakeEnv(num_envs=num_envs)
    env.backend = _Backend(num_envs)
    env.sensor_factory_configs = []
    env.scene = SimpleNamespace(
        read_plan=_ReadPlan(num_envs),
        entities={"robot": SimpleNamespace(body_names=("finger",))},
    )
    created: list[_Sensor] = []

    def create_sensor(sensor_type: str, *, num_envs: int, num_sensors: int, config: Any):
        assert sensor_type == "fake"
        assert config["outputs"] == ("image", "depth")
        assert config["device"] == str(env.device)
        env.sensor_factory_configs.append(dict(config))
        sensor = _Sensor(num_envs, num_sensors)
        created.append(sensor)
        return sensor

    monkeypatch.setattr("unisim.create_tactile_sensor", create_sensor)
    return env, created


def _cfg() -> TactileSensorCfg:
    return TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("finger_pad",),
        outputs=("image", "depth"),
    )


def test_tactile_config_has_no_independent_update_interval() -> None:
    config = _cfg()
    assert not hasattr(config, "update_interval_steps")
    with pytest.raises(TypeError, match="update_interval_steps"):
        TactileSensorCfg(
            sensor_type="fake",
            entity_name="robot",
            attachment_sites=("finger_pad",),
            outputs=("image",),
            update_interval_steps=1,
        )


def test_tactile_sensor_config_supports_per_site_contact_bodies() -> None:
    config = TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("thumb_site", "index_site"),
        contact_body_names=("thumb_pad", "shared_pad"),
        target_bodies=("object",),
        outputs=("tactile_forces",),
    )
    assert config.contact_body_names == ("thumb_pad", "shared_pad")

    with pytest.raises(ValueError, match="one non-empty body name per attachment site"):
        TactileSensorCfg(
            sensor_type="fake",
            entity_name="robot",
            attachment_sites=("thumb_site", "index_site"),
            contact_body_names=("thumb_pad",),
            outputs=("tactile_forces",),
        )


def test_tactile_sensor_config_exposes_per_site_model_types() -> None:
    config = TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("thumb_site", "index_site"),
        outputs=("tactile_forces",),
        model_types=("W01", "W01"),
    )
    assert config.model_types == ("W01", "W01")

    with pytest.raises(ValueError, match="one model type per attachment site"):
        TactileSensorCfg(
            sensor_type="fake",
            entity_name="robot",
            attachment_sites=("thumb_site", "index_site"),
            outputs=("tactile_forces",),
            model_types=("W01",),
        )

    with pytest.raises(ValueError, match="model_types"):
        TactileSensorCfg(
            sensor_type="fake",
            entity_name="robot",
            attachment_sites=("thumb_site",),
            outputs=("tactile_forces",),
            model_config={"model_types": ("W01",)},
        )


@pytest.mark.parametrize("reserved", ("outputs", "device"))
def test_tactile_sensor_config_rejects_duplicate_runtime_fields(reserved: str) -> None:
    value = ("depth",) if reserved == "outputs" else "cuda:0"
    with pytest.raises(ValueError, match=reserved):
        TactileSensorCfg(
            sensor_type="fake",
            entity_name="robot",
            attachment_sites=("finger_pad",),
            outputs=("image",),
            model_config={reserved: value},
        )


class _GeometryReadPlan:
    ready = True

    def __init__(self, num_envs: int) -> None:
        self.body_names = ("object", "finger")
        self.pos_w = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
        self.quat_w = torch.zeros((num_envs, 2, 4), dtype=torch.float32)
        self.quat_w[..., 0] = 1.0

    def ray_pose_view(self, entity_name: str, body_names: tuple[str, ...]) -> Any:
        assert entity_name == "robot"
        index = {name: position for position, name in enumerate(self.body_names)}
        selected = torch.tensor([index[name] for name in body_names], dtype=torch.long)
        return SimpleNamespace(
            body_names=body_names,
            pos_w=self.pos_w.index_select(1, selected),
            quat_w=self.quat_w.index_select(1, selected),
        )


class _GeometryBackend(_Backend):
    def __init__(self, num_envs: int) -> None:
        super().__init__(num_envs)
        self.body_ids.update(world=0, object=1)
        self.geom_sizes = np.asarray(
            ((0.0, 0.0, 0.0), (0.05, 0.04, 0.03), (0.01, 0.01, 0.01)),
            dtype=np.float64,
        )
        self.collision_reads = 0
        self.geometry_reads = 0

    def get_body_ids(self, names: tuple[str, ...]) -> np.ndarray:
        return np.asarray([self.body_ids[name] for name in names], dtype=np.int64)

    def get_ray_collision_description(self) -> RayCollisionDescription:
        self.collision_reads += 1
        scene = RaySceneDescription(
            num_bodies=3,
            geom_types=(GeomType.BOX, GeomType.BOX, GeomType.BOX),
            geom_sizes=self.geom_sizes.copy(),
            geom_local_pos=np.zeros((3, 3), dtype=np.float64),
            geom_local_quat=np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)),
            geom_body_ids=np.asarray((0, 1, 2), dtype=np.int32),
            body_names=("world", "object", "finger"),
        )
        return RayCollisionDescription(
            scene=scene,
            geom_names=("world_geom", "object_geom", "finger_geom"),
            geom_mesh_ids=np.full(3, -1, dtype=np.int32),
            body_parent_ids=np.asarray((-1, 0, 0), dtype=np.int32),
        )

    def get_ray_geometry_state(self) -> RayGeometryState:
        self.geometry_reads += 1
        collision = self.get_ray_collision_description_without_count()
        return RayGeometryState(
            num_envs=self._num_envs,
            geom_names=collision.geom_names,
            geom_sizes=np.broadcast_to(self.geom_sizes, (self._num_envs, *self.geom_sizes.shape)),
            geom_local_pos=np.zeros((self._num_envs, 3, 3), dtype=np.float64),
            geom_local_quat=np.broadcast_to(
                np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)), (self._num_envs, 3, 4)
            ),
            geom_enabled=np.ones((self._num_envs, 3), dtype=np.bool_),
            geom_mesh_ids=np.full((self._num_envs, 3), -1, dtype=np.int32),
        )

    def get_ray_collision_description_without_count(self) -> RayCollisionDescription:
        scene = RaySceneDescription(
            num_bodies=3,
            geom_types=(GeomType.BOX, GeomType.BOX, GeomType.BOX),
            geom_sizes=self.geom_sizes.copy(),
            geom_local_pos=np.zeros((3, 3), dtype=np.float64),
            geom_local_quat=np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)),
            geom_body_ids=np.asarray((0, 1, 2), dtype=np.int32),
            body_names=("world", "object", "finger"),
        )
        return RayCollisionDescription(
            scene=scene,
            geom_names=("world_geom", "object_geom", "finger_geom"),
            geom_mesh_ids=np.full(3, -1, dtype=np.int32),
            body_parent_ids=np.asarray((-1, 0, 0), dtype=np.int32),
        )


class _GeometrySensor:
    tactile_type = "fake"

    def __init__(self, num_envs: int, *, supports_sync: bool) -> None:
        self.num_envs = num_envs
        self.capabilities = TactileSensorCapabilities(
            pose_input_profiles=("torch_cpu",),
            output_profiles=("torch_cpu",),
            supports_selected_environments=True,
            supports_selected_advance=True,
            supports_geometry_sync=supports_sync,
            supports_geometry_rebuild=not supports_sync,
        )
        self.spec = TactileFieldSpec(
            "depth",
            (num_envs, 1),
            "float32",
            "m",
            "sensor_local",
            ("environment", "sample"),
            "sensor",
            "until next advance, reset, rebuild, or close",
            ("collision_geometry", "pose"),
        )
        self.value = torch.zeros((num_envs, 1), dtype=torch.float32)
        self.materialized = None
        self.sync_calls: list[Any] = []
        self.rebuild_calls: list[Any] = []
        self.reset_calls: list[torch.Tensor | None] = []

    def get_tactile_capabilities(self) -> TactileSensorCapabilities:
        return self.capabilities

    def describe_outputs(self, sensor_count: int) -> tuple[TactileFieldSpec, ...]:
        assert sensor_count == 1
        return (self.spec,)

    def materialize(self, scene: Any) -> None:
        self.materialized = scene

    def update_pose(self, body_pos: torch.Tensor, body_quat: torch.Tensor, env_ids=None) -> None:
        assert body_pos.shape == (self.num_envs, 3, 3)
        assert body_quat.shape == (self.num_envs, 3, 4)

    def advance(self, env_ids=None) -> None:
        if env_ids is None:
            self.value.add_(1.0)
        else:
            self.value.index_add_(0, env_ids, torch.ones_like(self.value.index_select(0, env_ids)))

    def read(self) -> dict[str, torch.Tensor]:
        return {"depth": self.value}

    def reset(self, env_ids=None) -> None:
        self.reset_calls.append(None if env_ids is None else env_ids.clone())
        if env_ids is None:
            self.value.zero_()
        else:
            self.value.index_fill_(0, env_ids, 0.0)

    def sync_geometry(self, scene: Any) -> None:
        self.sync_calls.append(scene)
        self.materialized = scene

    def rebuild(self, scene: Any) -> None:
        self.rebuild_calls.append(scene)
        self.materialized = scene
        self.value.zero_()

    def close(self) -> None:
        pass


def _geometry_manager(monkeypatch: pytest.MonkeyPatch, *, supports_sync: bool):
    num_envs = 3
    env = FakeEnv(num_envs=num_envs)
    backend = _GeometryBackend(num_envs)
    env.backend = backend
    env.scene = SimpleNamespace(
        read_plan=_GeometryReadPlan(num_envs),
        entities={"robot": SimpleNamespace(body_names=("object", "finger"))},
    )
    created: list[_GeometrySensor] = []

    def create_sensor(sensor_type: str, *, num_envs: int, num_sensors: int, config: Any):
        assert sensor_type == "fake" and num_sensors == 1
        assert config["outputs"] == ("depth",)
        sensor = _GeometrySensor(num_envs, supports_sync=supports_sync)
        created.append(sensor)
        return sensor

    monkeypatch.setattr("unisim.create_tactile_sensor", create_sensor)
    tactile_cfg = TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("finger_pad",),
        target_bodies=("object",),
        outputs=("depth",),
        sync_geometry=True,
    )
    manager = ObservationManager(
        {
            "policy": ObservationGroupCfg(
                terms={
                    "depth": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": tactile_cfg, "field": "depth"},
                    )
                }
            )
        },
        env,
    )
    return env, backend, manager, created


def test_tactile_scene_binds_after_startup_and_syncs_geometry_on_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, backend, manager, created = _geometry_manager(monkeypatch, supports_sync=True)
    assert backend.collision_reads == 0
    backend.geom_sizes[1, 0] = 0.08
    manager.bind_read_phase()
    assert backend.collision_reads == 1
    assert backend.geometry_reads == 1
    assert created[0].materialized.geometry_state.geom_names == ("object_geom",)
    assert created[0].materialized.geometry_state.geom_sizes[0, 0, 0] == pytest.approx(0.08)

    manager.compute(update_history=True)
    assert torch.equal(created[0].value, torch.ones_like(created[0].value))
    backend.geom_sizes[1, 0] = 0.09
    reset_rows = torch.tensor((1,), dtype=torch.int64)
    manager.reset(reset_rows)

    assert backend.geometry_reads == 2
    assert len(created[0].sync_calls) == 1
    torch.testing.assert_close(created[0].value[[0, 2]], torch.ones_like(created[0].value[[0, 2]]))
    torch.testing.assert_close(created[0].value[[1]], torch.zeros_like(created[0].value[[1]]))
    manager.compute(update_history=True, env_ids=reset_rows)
    torch.testing.assert_close(created[0].value[[0, 2]], torch.ones_like(created[0].value[[0, 2]]))
    torch.testing.assert_close(created[0].value[[1]], torch.ones_like(created[0].value[[1]]))
    manager.close()


def test_hydroshear_geometry_rebuild_rejects_partial_reset_without_clearing_other_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _env, backend, manager, created = _geometry_manager(monkeypatch, supports_sync=False)
    manager.bind_read_phase()
    manager.compute(update_history=True)
    runtime = manager.get_term_cfg("policy", "depth").func._runtime
    original_geometry = runtime._geometry_state
    backend.geom_sizes[1, 0] = 0.09
    with pytest.raises(NotImplementedError, match="only rebuild geometry at a full"):
        manager.reset(torch.tensor((1,), dtype=torch.int64))

    assert not created[0].rebuild_calls
    assert not created[0].reset_calls
    torch.testing.assert_close(created[0].value, torch.ones_like(created[0].value))
    assert runtime._geometry_state is original_geometry
    with pytest.raises(RuntimeError, match="no current output"):
        manager.compute(update_history=False)
    manager.close()


def test_rebuild_only_provider_rebuilds_after_full_geometry_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _env, backend, manager, created = _geometry_manager(monkeypatch, supports_sync=False)
    manager.bind_read_phase()
    manager.compute(update_history=True)
    backend.geom_sizes[1, 0] = 0.09
    manager.reset(torch.arange(backend._num_envs, dtype=torch.int64))

    assert len(created[0].rebuild_calls) == 1
    assert created[0].rebuild_calls[0].geometry_state.geom_names == ("object_geom",)
    assert created[0].rebuild_calls[0].geometry_state.geom_sizes[0, 0, 0] == pytest.approx(0.09)
    torch.testing.assert_close(created[0].value, torch.zeros_like(created[0].value))
    manager.close()


def test_tactile_runtime_forwards_model_types(monkeypatch: pytest.MonkeyPatch) -> None:
    env, created = _tactile_env(monkeypatch)
    sensor_cfg = TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("finger_pad",),
        outputs=("image", "depth"),
        model_types=("W01",),
    )
    manager = ObservationManager(
        {
            "actor": ObservationGroupCfg(
                terms={
                    "image": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": sensor_cfg, "field": "image"},
                    )
                }
            )
        },
        env,
    )
    manager.bind_read_phase()
    assert created[0].num_sensors == 1
    assert env.sensor_factory_configs[0]["model_types"] == ("W01",)
    manager.close()


def test_observation_manager_shares_runtime_and_advance_across_groups(monkeypatch) -> None:
    env, created = _tactile_env(monkeypatch)
    sensor_cfg = _cfg()
    params = {"tactile_sensor": sensor_cfg, "field": "image"}
    cfg = {
        "actor": ObservationGroupCfg(
            terms={
                "image": ObservationTermCfg(func=TactileScan, params=params),
                "depth": ObservationTermCfg(
                    func=TactileScan,
                    params={"tactile_sensor": sensor_cfg, "field": "depth"},
                ),
            },
            concatenate_terms=False,
        ),
        "critic": ObservationGroupCfg(
            terms={"image": ObservationTermCfg(func=TactileScan, params=params)},
        ),
    }
    manager = ObservationManager(cfg, env)
    manager.bind_read_phase()

    with pytest.raises(RuntimeError, match="no current output"):
        manager.compute(update_history=False)
    assert created[0].advance_calls == []
    assert created[0].read_calls == 0

    output = manager.compute(update_history=True)

    assert len(created) == 1
    assert created[0].pose_updates == 1
    assert created[0].advance_calls == [None]
    assert created[0].read_calls == 1
    assert output["actor"]["image"].shape == (env.num_envs, 1, 2, 3)
    assert output["actor"]["depth"].shape == (env.num_envs, 1, 2)
    assert output["critic"].shape == (env.num_envs, 1, 2, 3)
    assert output["actor"]["image"].dtype == torch.float32
    image_term = manager.get_term_cfg("actor", "image").func
    assert isinstance(image_term, TactileScan)
    torch.testing.assert_close(image_term.read_current(), created[0].image.float())
    manager.compute(update_history=False)
    assert created[0].advance_calls == [None]

    retained_rows = torch.tensor((0, 2), dtype=torch.int64)
    created[0].image.index_fill_(0, retained_rows, 5)
    created[0].depth.index_fill_(0, retained_rows, 5.0)
    rows = torch.tensor((1, 3), dtype=torch.int64)
    manager.reset(rows)
    with pytest.raises(RuntimeError, match="no current output"):
        image_term.read_current()
    with pytest.raises(RuntimeError, match="no current output"):
        manager.compute(update_history=False)
    assert created[0].advance_calls == [None]
    reset_output = manager.compute(update_history=True, env_ids=rows)
    torch.testing.assert_close(image_term.read_current(), created[0].image.float())
    assert torch.equal(created[0].advance_calls[-1], rows)
    assert created[0].read_calls == 2
    assert reset_output["actor"]["image"].shape == (env.num_envs, 1, 2, 3)
    assert manager._obs_buffer is None
    reset_reread = manager.compute(update_history=False)
    assert reset_reread is not reset_output
    assert manager._obs_buffer is reset_reread
    assert manager.compute(update_history=False) is reset_reread
    assert created[0].read_calls == 2
    assert torch.equal(created[0].advance_calls[-1], rows)
    torch.testing.assert_close(
        created[0].image[[0, 2]], torch.full_like(created[0].image[[0, 2]], 5)
    )
    torch.testing.assert_close(created[0].image[[1, 3]], torch.ones_like(created[0].image[[1, 3]]))
    torch.testing.assert_close(
        created[0].depth[[0, 2]], torch.full_like(created[0].depth[[0, 2]], 5.0)
    )
    torch.testing.assert_close(created[0].depth[[1, 3]], torch.ones_like(created[0].depth[[1, 3]]))
    manager.close()
    assert created[0].closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        image_term.read_current()


def test_observation_events_and_consecutive_partial_resets_preserve_other_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, created = _tactile_env(monkeypatch)
    env.common_step_counter = 0
    ordinary_calls = 0

    def ordinary_state(env: FakeEnv) -> torch.Tensor:
        nonlocal ordinary_calls
        ordinary_calls += 1
        return env.obs.clone()

    sensor_cfg = _cfg()
    manager = ObservationManager(
        {
            "policy": ObservationGroupCfg(
                terms={
                    "image": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": sensor_cfg, "field": "image"},
                    ),
                    "ordinary": ObservationTermCfg(func=ordinary_state),
                },
                concatenate_terms=False,
            )
        },
        env,
    )
    constructor_calls = ordinary_calls
    manager.bind_read_phase()

    initial = manager.compute(update_history=True)
    sensor = created[0]
    assert sensor.advance_calls == [None]
    assert ordinary_calls == constructor_calls + 1
    torch.testing.assert_close(sensor.image, torch.ones_like(sensor.image))

    cached = manager.compute(update_history=False)
    assert cached is initial
    env._state = SimpleNamespace(obs=initial)
    state_cached = ManagerBasedRlEnv.get_observations(env)
    assert ManagerBasedRlEnv.get_observations(env) is state_cached
    assert sensor.advance_calls == [None]
    assert ordinary_calls == constructor_calls + 1

    # Explicitly updating history is a new observation event, even if physics
    # has not advanced; a normal cached read above is not.
    second_event = manager.compute(update_history=True)
    assert sensor.advance_calls == [None, None]
    assert ordinary_calls == constructor_calls + 2
    torch.testing.assert_close(sensor.image, torch.full_like(sensor.image, 2))
    env._state = SimpleNamespace(obs=second_event)

    first_rows = torch.tensor((1,), dtype=torch.int64)
    manager.reset(first_rows)
    first_reset = manager.compute(update_history=True, env_ids=first_rows)
    assert manager._obs_buffer is None
    assert sensor.advance_calls[-1].tolist() == [1]
    assert ordinary_calls == constructor_calls + 3
    torch.testing.assert_close(sensor.image[[1]], torch.ones_like(sensor.image[[1]]))
    torch.testing.assert_close(sensor.image[[0, 2, 3]], torch.full_like(sensor.image[[0, 2, 3]], 2))
    first_reread = manager.compute(update_history=False)
    assert first_reread is not first_reset
    assert manager._obs_buffer is first_reread
    assert ordinary_calls == constructor_calls + 4
    assert manager.compute(update_history=False) is first_reread
    assert ordinary_calls == constructor_calls + 4
    assert sensor.advance_calls[-1].tolist() == [1]

    second_rows = torch.tensor((3,), dtype=torch.int64)
    manager.reset(second_rows)
    second_reset = manager.compute(update_history=True, env_ids=second_rows)
    assert manager._obs_buffer is None
    assert sensor.advance_calls[-1].tolist() == [3]
    assert ordinary_calls == constructor_calls + 5
    torch.testing.assert_close(sensor.image[[3]], torch.ones_like(sensor.image[[3]]))
    torch.testing.assert_close(sensor.image[[0, 2]], torch.full_like(sensor.image[[0, 2]], 2))
    torch.testing.assert_close(sensor.image[[1]], torch.ones_like(sensor.image[[1]]))
    assert env.common_step_counter == 0
    second_reread = manager.compute(update_history=False)
    assert second_reread is not second_reset
    assert manager._obs_buffer is second_reread
    assert ordinary_calls == constructor_calls + 6
    assert manager.compute(update_history=False) is second_reread
    assert ordinary_calls == constructor_calls + 6
    assert sensor.advance_calls == [None, None, first_rows, second_rows]
    manager.close()


def test_independently_named_tactile_sensors_keep_separate_state_and_share_per_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, created = _tactile_env(monkeypatch)
    first_cfg = TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("finger_pad",),
        outputs=("image", "depth"),
        name="first",
    )
    second_cfg = TactileSensorCfg(
        sensor_type="fake",
        entity_name="robot",
        attachment_sites=("finger_pad",),
        outputs=("image", "depth"),
        name="second",
    )
    manager = ObservationManager(
        {
            "actor": ObservationGroupCfg(
                terms={
                    "first_image": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": first_cfg, "field": "image"},
                    ),
                    "first_depth": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": first_cfg, "field": "depth"},
                    ),
                    "second_image": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": second_cfg, "field": "image"},
                    ),
                },
                concatenate_terms=False,
            ),
            "critic": ObservationGroupCfg(
                terms={
                    "first_image": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": first_cfg, "field": "image"},
                    )
                }
            ),
        },
        env,
    )
    manager.bind_read_phase()

    output = manager.compute(update_history=True)
    assert len(created) == 2
    assert created[0].advance_calls == [None]
    assert created[1].advance_calls == [None]
    torch.testing.assert_close(output["actor"]["first_image"], output["critic"])
    torch.testing.assert_close(created[0].image, torch.ones_like(created[0].image))
    torch.testing.assert_close(created[1].image, torch.ones_like(created[1].image))

    created[0].image[0].fill_(7)
    created[1].image[0].fill_(11)
    rows = torch.tensor((2,), dtype=torch.int64)
    manager.reset(rows)
    reset_output = manager.compute(update_history=True, env_ids=rows)

    assert torch.equal(created[0].advance_calls[-1], rows)
    assert torch.equal(created[1].advance_calls[-1], rows)
    torch.testing.assert_close(created[0].image[0], torch.full_like(created[0].image[0], 7))
    torch.testing.assert_close(created[1].image[0], torch.full_like(created[1].image[0], 11))
    torch.testing.assert_close(created[0].image[2], torch.ones_like(created[0].image[2]))
    torch.testing.assert_close(created[1].image[2], torch.ones_like(created[1].image[2]))
    torch.testing.assert_close(reset_output["actor"]["first_image"], reset_output["critic"])
    assert manager._obs_buffer is None
    manager.close()
    assert [sensor.closed for sensor in created] == [1, 1]


def test_observation_manager_closes_tactile_sensor_when_later_term_fails(monkeypatch) -> None:
    env, created = _tactile_env(monkeypatch)
    cfg = {
        "policy": ObservationGroupCfg(
            terms={
                "image": ObservationTermCfg(
                    func=TactileScan,
                    params={"tactile_sensor": _cfg(), "field": "image"},
                ),
                "invalid": ObservationTermCfg(
                    func=lambda env: torch.zeros((env.num_envs, 1), dtype=torch.float32),
                    delay_min_lag=1,
                    delay_max_lag=0,
                ),
            }
        )
    }

    with pytest.raises(ValueError, match="invalid delay range"):
        ObservationManager(cfg, env)

    assert len(created) == 1
    assert created[0].closed == 1


def test_environment_constructor_cleanup_closes_unregistered_tactile_runtime() -> None:
    class _Closable:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    env = object.__new__(ManagerBasedRlEnv)
    runtime = _Closable()
    read_plan = _Closable()
    manager = _Closable()
    env._tactile_scan_runtimes = {"sensor": runtime}
    env.observation_manager = manager
    env.scene = SimpleNamespace(read_plan=read_plan)

    ManagerBasedRlEnv._cleanup_failed_initialization(env, RuntimeError("construction failed"))

    assert runtime.closed and manager.closed and read_plan.closed
    assert env.scene.read_plan is None


def test_tactile_scan_accepts_declarative_mapping_config(monkeypatch) -> None:
    env, created = _tactile_env(monkeypatch)
    manager = ObservationManager(
        {
            "policy": ObservationGroupCfg(
                terms={
                    "image": ObservationTermCfg(
                        func=TactileScan,
                        params={
                            "tactile_sensor": {
                                "sensor_type": "fake",
                                "entity_name": "robot",
                                "attachment_sites": ["finger_pad"],
                                "outputs": ["image", "depth"],
                            },
                            "field": "image",
                        },
                    )
                }
            )
        },
        env,
    )
    manager.bind_read_phase()
    image = manager.compute(update_history=True)["policy"]
    assert image.shape == (env.num_envs, 1, 2, 3)
    assert len(created) == 1
    manager.close()


@pytest.mark.parametrize(
    ("concatenate_terms", "flatten_history_dim", "flattened"),
    [(False, False, False), (True, False, False), (True, True, True)],
    ids=("dict-unflattened", "concat-unflattened", "concat-flattened"),
)
def test_tactile_deferred_shape_preserves_image_history_layout(
    monkeypatch, concatenate_terms: bool, flatten_history_dim: bool, flattened: bool
) -> None:
    env, created = _tactile_env(monkeypatch)
    sensor_cfg = _cfg()
    manager = ObservationManager(
        {
            "policy": ObservationGroupCfg(
                terms={
                    "image": ObservationTermCfg(
                        func=TactileScan,
                        params={"tactile_sensor": sensor_cfg, "field": "image"},
                        noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
                        clip=(-10.0, 10.0),
                        scale=0.5,
                        delay_min_lag=1,
                        delay_max_lag=1,
                        history_length=2,
                        flatten_history_dim=flatten_history_dim,
                    )
                },
                concatenate_terms=concatenate_terms,
                enable_corruption=True,
            )
        },
        env,
    )
    manager.bind_read_phase()

    policy_output = manager.compute(update_history=True)["policy"]
    output = policy_output if concatenate_terms else policy_output["image"]

    if flattened:
        assert manager.group_obs_term_dim["policy"] == [(12,)]
        assert output.shape == (env.num_envs, 12)
    else:
        assert manager.group_obs_term_dim["policy"] == [(2, 1, 2, 3)]
        assert output.shape == (env.num_envs, 2, 1, 2, 3)
    assert created[0].advance_calls == [None]

    reset_rows = torch.tensor((1,), dtype=torch.int64)
    manager.reset(reset_rows)
    reset_output = manager.compute(update_history=True, env_ids=reset_rows)["policy"]
    reset_image = reset_output if concatenate_terms else reset_output["image"]
    assert reset_image.shape == output.shape
    assert torch.equal(created[0].advance_calls[-1], reset_rows)
    manager.close()
