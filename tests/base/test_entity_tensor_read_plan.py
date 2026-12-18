"""Focused tests for the scene-owned packed tensor read boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType, MethodType, SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from unisim.backend.base import (
    BodyPairContactBatch,
    HostBridgeTransferPlan,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    TrackedBodyStateViews,
)
from unisim.backend.graph_capture import ExternalGraphCapture, GraphCaptureError

from unilab.base.entity import (
    EntityCfg,
    EntityScene,
    EntitySiteFrames,
    SceneBodyPairContactReadSpec,
    SceneTensorReadPlan,
    SceneTensorReadSpec,
)


class _SceneTensorBackend:
    """Public-contract fake with a minimal packed host-bridge plan."""

    backend_type = "fake-scene-tensor"
    num_envs = 2
    num_actuators = 1

    def __init__(self, *, device_resident: bool = False) -> None:
        self.device_resident = device_resident
        self.full_reads = 0
        self.selected_reads = 0
        self.sensor_view_calls = 0
        self.aggregate_body_view_calls = 0
        self.body_pair_binds: list[tuple[tuple[str, ...], torch.device]] = []
        self.body_pair_refreshes = 0
        self.body_pair_refresh_names: list[tuple[str, ...]] = []
        self.body_pair_capability = False
        self.body_pair_step = 0
        self.closes = 0
        self.io_specs: list[TensorIOSpec] = []
        self.qpos = torch.tensor([[0.1], [0.3]], dtype=torch.float32)
        self.qvel = torch.tensor([[10.0], [20.0]], dtype=torch.float32)
        self.sensors = {
            "imu_gyro": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32),
            "track_pos_w_hip": torch.tensor(
                [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.float32
            ),
            "track_quat_w_hip": torch.tensor(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32
            ),
            "track_linvel_w_hip": torch.zeros((2, 3), dtype=torch.float32),
            "track_angvel_w_hip": torch.ones((2, 3), dtype=torch.float32),
        }
        self.body_blocks = {
            "body_pos_w": self.sensors["track_pos_w_hip"].reshape(2, 3).contiguous(),
            "body_quat_w": self.sensors["track_quat_w_hip"].reshape(2, 4).contiguous(),
            "body_lin_vel_w": self.sensors["track_linvel_w_hip"].reshape(2, 3).contiguous(),
            "body_ang_vel_w": self.sensors["track_angvel_w_hip"].reshape(2, 3).contiguous(),
        }
        self.tracked_body_sources: dict[str, torch.Tensor] | None = None
        self.tracked_body_names: tuple[str, ...] = ("hip",)
        self._selected_rows = torch.empty((0,), dtype=torch.int64)

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        if self.device_resident:
            return TensorLifecycleCapabilities(
                execution=TensorExecution.DEVICE_RESIDENT,
                state_views=True,
                state_fields=frozenset(("qpos", "qvel")),
                sensor_views=True,
                selected_reset=True,
                tracked_body_views=True,
                stepping=self.body_pair_capability,
                batched_body_pair_contacts=self.body_pair_capability,
                process_topology=TensorProcessTopology.IN_PROCESS,
                data_plane=TensorDataPlane.DIRECT,
                stream_event_ownership="caller owns the Torch stream",
                torch_devices=("cpu",),
            )
        return TensorLifecycleCapabilities(
            execution=TensorExecution.HOST_BRIDGE,
            state_views=True,
            state_fields=frozenset(("qpos", "qvel")),
            sensor_views=True,
            packed_host_bridge=True,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.HOST_BRIDGE,
            stream_event_ownership="backend synchronizes at the packed host boundary",
            torch_devices=("cpu",),
        )

    def set_body_pair_capability(self, enabled: bool) -> None:
        self.body_pair_capability = enabled

    def get_tensor_execution(self) -> TensorExecution:
        return (
            TensorExecution.DEVICE_RESIDENT if self.device_resident else TensorExecution.HOST_BRIDGE
        )

    def get_state_views(self, names, device=None) -> dict[str, torch.Tensor]:
        assert set(names) <= {"qpos", "qvel"}
        target = torch.device(device) if device is not None else torch.device("cpu")
        return {
            "qpos": self.qpos.to(target),
            "qvel": self.qvel.to(target),
        }

    def get_sensor_view(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        self.sensor_view_calls += 1
        return self.sensors[name].to(torch.device(device))

    def get_tracked_body_views(self, body_names=None, device=None) -> TrackedBodyStateViews:
        self.aggregate_body_view_calls += 1
        names = self.tracked_body_names if body_names is None else tuple(body_names)
        names = tuple(name.rsplit("/", 1)[-1] for name in names)
        target = torch.device(device) if device is not None else torch.device("cpu")
        if self.tracked_body_sources is not None:
            return TrackedBodyStateViews(
                body_names=names,
                pos_w=self.tracked_body_sources["pos_w"].to(target),
                quat_w=self.tracked_body_sources["quat_w"].to(target),
                lin_vel_w=self.tracked_body_sources["lin_vel_w"].to(target),
                ang_vel_w=self.tracked_body_sources["ang_vel_w"].to(target),
            )
        if names != ("hip",):
            raise ValueError(f"unknown tracked bodies: {names}")
        return TrackedBodyStateViews(
            body_names=names,
            pos_w=self.sensors["track_pos_w_hip"].unsqueeze(1).to(target),
            quat_w=self.sensors["track_quat_w_hip"].unsqueeze(1).to(target),
            lin_vel_w=self.sensors["track_linvel_w_hip"].unsqueeze(1).to(target),
            ang_vel_w=self.sensors["track_angvel_w_hip"].unsqueeze(1).to(target),
        )

    def bind_body_pair_contact_views(self, names, device=None) -> BodyPairContactBatch:
        requested = tuple(names)
        target = torch.device("cpu" if device is None else device)
        self.body_pair_binds.append((requested, target))
        if not self.body_pair_capability:
            raise NotImplementedError(
                "fake-scene-tensor does not support batched body-pair contacts"
            )
        slots = len(requested)
        return BodyPairContactBatch(
            sensor_names=requested,
            active=torch.full((self.num_envs, slots), self.body_pair_step > 0, device=target),
            count=torch.full(
                (self.num_envs, slots), self.body_pair_step, dtype=torch.int32, device=target
            ),
            position_w=torch.full(
                (self.num_envs, slots, 3), float(self.body_pair_step), device=target
            ),
            force_w=torch.full(
                (self.num_envs, slots, 3), -float(self.body_pair_step), device=target
            ),
        )

    def refresh_body_pair_contact_views(self, names=None) -> None:
        self.body_pair_refreshes += 1
        self.body_pair_refresh_names.append(tuple(names or ()))
        self.body_pair_step += 1

    def get_actuator_names(self) -> tuple[str, ...]:
        return ("hip_motor", "knee_motor")[: self.num_actuators]

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return ("hip", "knee")[: self.num_actuators]

    def get_actuator_ctrl_range(self):
        ctrl_range = torch.tensor([[-1.0, 1.0]], dtype=torch.float32)
        return torch.tile(ctrl_range, (self.num_actuators, 1)).numpy()

    def get_joint_range(self, names=None):
        count = len(names) if names is not None else 1
        return torch.tile(torch.tensor([[-1.0, 1.0]], dtype=torch.float32), (count, 1)).numpy()

    def get_default_dof_pos(self, names=None):
        return torch.zeros(len(names) if names is not None else 1, dtype=torch.float32).numpy()

    def get_dof_pos(self):
        return self.qpos.numpy()

    def get_dof_vel(self):
        return self.qvel.numpy()

    def get_body_pos_w(self, body_ids):
        return torch.tile(
            self.sensors["track_pos_w_hip"].unsqueeze(1), (1, len(body_ids), 1)
        ).numpy()

    def get_body_quat_w(self, body_ids):
        return torch.tile(
            self.sensors["track_quat_w_hip"].unsqueeze(1), (1, len(body_ids), 1)
        ).numpy()

    def get_body_lin_vel_w(self, body_ids):
        return torch.tile(
            self.sensors["track_linvel_w_hip"].unsqueeze(1), (1, len(body_ids), 1)
        ).numpy()

    def get_body_ang_vel_w(self, body_ids):
        return torch.tile(
            self.sensors["track_angvel_w_hip"].unsqueeze(1), (1, len(body_ids), 1)
        ).numpy()

    def get_body_lin_vel_b(self, body_ids):
        return self.get_body_lin_vel_w(body_ids)

    def get_body_ang_vel_b(self, body_ids):
        return self.get_body_ang_vel_w(body_ids)

    def get_joint_state_qpos_indices(self, names) -> np.ndarray:
        import numpy as np

        return np.zeros(len(names), dtype=np.int32)

    def get_joint_state_qvel_indices(self, names) -> np.ndarray:
        import numpy as np

        return np.zeros(len(names), dtype=np.int32)

    def get_body_ids(self, names) -> np.ndarray:
        import numpy as np

        return np.arange(len(names), dtype=np.int32)

    def get_joint_dof_pos_indices(self, names) -> np.ndarray:
        import numpy as np

        return np.zeros(len(names), dtype=np.int32)

    def get_joint_dof_vel_indices(self, names) -> np.ndarray:
        import numpy as np

        return np.zeros(len(names), dtype=np.int32)

    def bind_host_bridge_io(self, spec: TensorIOSpec):
        backend = self
        if getattr(spec, "body_names", ()):
            backend.io_specs.append(spec)

        class _Plan(HostBridgeTransferPlan):
            def __init__(self, plan_spec: TensorIOSpec) -> None:
                self._spec = plan_spec
                self.last_timing: dict[str, float] = {}
                self._published_packet: dict[str, torch.Tensor] | None = None

            @property
            def spec(self) -> TensorIOSpec:
                return self._spec

            @property
            def transfer_stats(self) -> dict[str, int]:
                return {
                    "state_sensor_h2d": backend.full_reads + backend.selected_reads,
                    "selected_post_reset_h2d": backend.selected_reads,
                }

            def read_state_sensors(self):
                backend.full_reads += 1
                self._published_packet = backend._packet()
                return self._published_packet

            def read_selected_state_sensors(self):
                backend.selected_reads += 1
                source = backend._packet()
                if self._published_packet is None:
                    self._published_packet = source
                else:
                    packet = {name: value.clone() for name, value in self._published_packet.items()}
                    for name, value in source.items():
                        packet[name][backend._selected_rows] = value[backend._selected_rows]
                    self._published_packet = packet
                return self._published_packet

            def get_body_pose_views(self):
                return SimpleNamespace(
                    body_names=("robot/hip",),
                    pos_w=backend.body_blocks["body_pos_w"],
                    quat_w=backend.body_blocks["body_quat_w"],
                )

            def write_control(self, ctrl) -> None:
                return None

            def step(self, nsteps: int = 1):
                return None

            def apply_reset(self, env_indices, qpos, qvel, randomization=None):
                backend._selected_rows = env_indices
                return None

            def close(self) -> None:
                backend.closes += 1

        return _Plan(spec)

    def _packet(self) -> dict[str, torch.Tensor]:
        packet = self.get_state_views(("qpos", "qvel"), device="cpu")
        packet.update(self.sensors)
        if self.device_resident:
            return packet
        return packet


def _scene(backend: _SceneTensorBackend) -> EntityScene:
    return EntityScene(
        {
            "robot": EntityCfg(
                joint_names=("hip",),
                body_names=("hip",),
                actuator_names=("hip_motor",),
            )
        },
        cast(SimBackend, backend),
    )


def _use_body_capable_tensor_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose a UniSim-2.2-shaped public TensorIOSpec for packed-block tests."""

    @dataclass(frozen=True)
    class _BodyCapableTensorIOSpec(TensorIOSpec):
        body_names: tuple[str, ...] = ()
        body_fields: tuple[str, ...] = ()
        device: object | None = field(default=None)

    monkeypatch.setattr("unilab.base.entity.TensorIOSpec", _BodyCapableTensorIOSpec)


def _use_legacy_tensor_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose a pre-2.2 TensorIOSpec without packed body-block parameters."""

    @dataclass(frozen=True)
    class _LegacyTensorIOSpec:
        state_fields: tuple[str, ...]
        sensor_names: tuple[str, ...]
        device: object | None = None

    monkeypatch.setattr("unilab.base.entity.TensorIOSpec", _LegacyTensorIOSpec)


def _specs() -> tuple[SceneTensorReadSpec, ...]:
    return (
        SceneTensorReadSpec(entity="robot", sensor_names=("imu_gyro",)),
        SceneTensorReadSpec(entity="robot", body_names=("hip",)),
    )


def test_scene_plan_cold_binds_and_explicitly_refreshes_body_pair_contacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _SceneTensorBackend(device_resident=True)
    backend.set_body_pair_capability(True)
    scene = _scene(backend)
    names = ("right_gripper_object", "left_gripper_object")
    plan = scene.compile_tensor_reads(
        "cpu",
        _specs(),
        (SceneBodyPairContactReadSpec(entity="robot", sensor_names=names),),
    )

    assert backend.body_pair_binds == [(names, torch.device("cpu"))]
    assert backend.body_pair_refreshes == 0
    assert plan.body_pair_contact_device("robot") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="body-pair contact reads must be refreshed"):
        plan.body_pair_contact_view("robot", names)
    with pytest.raises(RuntimeError, match="body-pair contact reads must be refreshed"):
        plan.body_pair_contact_view("robot", names[::-1])

    plan.refresh()
    view = plan.body_pair_contact_view("robot", names)
    assert view.sensor_names == names
    assert view.active.shape == view.count.shape == (2, 2)
    assert view.position_w.shape == view.force_w.shape == (2, 2, 3)
    assert view.active.dtype == torch.bool
    assert view.count.dtype == torch.int32
    assert view.position_w.dtype == view.force_w.dtype == torch.float32
    assert view.active.device == view.count.device == plan.device
    assert backend.body_pair_refreshes == 1
    assert backend.body_pair_refresh_names == [names]
    assert backend.sensor_view_calls == 1  # one compiled ordinary sensor, once

    reordered = plan.body_pair_contact_view("robot", names[::-1])
    assert reordered.sensor_names == names[::-1]
    torch.testing.assert_close(reordered.active, view.active.flip(1))
    torch.testing.assert_close(reordered.count, view.count.flip(1))

    plan.refresh_selected()
    assert backend.body_pair_refreshes == 2
    plan.invalidate()
    with pytest.raises(RuntimeError, match="body-pair contact reads must be refreshed"):
        plan.body_pair_contact_view("robot", names)


def test_scene_plan_merges_entity_contact_requests_in_first_seen_order() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    backend.set_body_pair_capability(True)
    scene = _scene(backend)
    first = SceneBodyPairContactReadSpec(entity="robot", sensor_names=("a_pair", "b_pair"))
    second = SceneBodyPairContactReadSpec(entity="robot", sensor_names=("b_pair", "a_pair"))
    disjoint = SceneBodyPairContactReadSpec(entity="robot", sensor_names=("c_pair",))

    plan = scene.compile_tensor_reads("cpu", _specs()[:1], (first, second, disjoint))
    expected = ("a_pair", "b_pair", "c_pair")
    assert backend.body_pair_binds == [(expected, torch.device("cpu"))]
    assert plan.body_pair_contact_names["robot"] == expected


def test_scene_plan_body_pair_contacts_fail_closed_and_validate_contract() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    scene = _scene(backend)
    names = ("right_gripper_object",)
    request = (SceneBodyPairContactReadSpec(entity="robot", sensor_names=names),)
    with pytest.raises(NotImplementedError, match="batched_body_pair_contacts capability"):
        scene.compile_tensor_reads("cpu", _specs()[:1], request)

    with pytest.raises(ValueError, match="sensor_names cannot be empty"):
        SceneBodyPairContactReadSpec(entity="robot", sensor_names=())
    with pytest.raises(ValueError, match="sensor_names must be unique"):
        SceneBodyPairContactReadSpec(entity="robot", sensor_names=("pair", "pair"))
    with pytest.raises(KeyError, match="'missing' not found"):
        scene.compile_tensor_reads(
            "cpu",
            _specs()[:1],
            (SceneBodyPairContactReadSpec(entity="missing", sensor_names=names),),
        )


def test_host_bridge_scene_plan_packs_all_reads_into_one_phase_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _SceneTensorBackend()
    _use_body_capable_tensor_spec(monkeypatch)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads("cpu", _specs())

    assert backend.full_reads == 0
    plan.refresh()
    assert backend.full_reads == 1

    joints = plan.joint_tensor_view("robot")
    sensors = plan.sensor_tensor_views("robot", ("imu_gyro",))
    body = plan.body_tensor_view("robot")
    assert plan.transfer_stats["state_sensor_h2d"] == 1
    assert joints.joint_pos.shape == (2, 1)
    torch.testing.assert_close(joints.joint_pos[:, 0], backend.qpos[:, 0])
    torch.testing.assert_close(sensors.values["imu_gyro"], backend.sensors["imu_gyro"])
    torch.testing.assert_close(body.pos_w[:, 0], backend.sensors["track_pos_w_hip"])
    assert body.body_names == ("hip",)

    plan.refresh_selected()
    assert backend.selected_reads == 1
    assert plan.transfer_stats == {
        "state_sensor_h2d": 2,
        "selected_post_reset_h2d": 1,
    }

    plan.close()


def test_scene_plan_packs_actuator_force_sensors_in_request_order() -> None:
    backend = _SceneTensorBackend()
    backend.num_actuators = 2
    force_names = ("force_knee", "force_hip")
    backend.sensors.update(
        {
            "force_hip": torch.tensor([[1.0], [2.0]], dtype=torch.float32),
            "force_knee": torch.tensor([[10.0], [20.0]], dtype=torch.float32),
        }
    )
    plan = _scene(backend).compile_tensor_reads(
        "cpu", (SceneTensorReadSpec(entity="robot", sensor_names=force_names),)
    )
    assert plan.host_plan is not None
    assert plan.host_plan.spec.sensor_names == force_names

    def force_tensor() -> torch.Tensor:
        views = plan.sensor_tensor_views("robot", force_names).values
        return torch.cat([views[name] for name in force_names], dim=1)

    plan.refresh()
    initial_force = force_tensor()
    assert initial_force.shape == (backend.num_envs, backend.num_actuators)
    torch.testing.assert_close(initial_force, torch.tensor([[10.0, 1.0], [20.0, 2.0]]))
    assert backend.sensor_view_calls == 0

    backend.sensors["force_hip"] = torch.tensor([[101.0], [102.0]])
    backend.sensors["force_knee"] = torch.tensor([[110.0], [120.0]])
    rows = torch.tensor([1], dtype=torch.int64)
    plan.host_plan.apply_reset(
        rows,
        torch.zeros((1, backend.qpos.shape[1]), dtype=torch.float32),
        torch.zeros((1, backend.qvel.shape[1]), dtype=torch.float32),
    )
    plan.refresh_selected()
    selected_force = force_tensor()

    torch.testing.assert_close(selected_force[0], initial_force[0])
    torch.testing.assert_close(selected_force[1], torch.tensor([120.0, 102.0]))
    assert backend.full_reads == 1
    assert backend.selected_reads == 1
    assert backend.sensor_view_calls == 0
    assert plan.transfer_stats == {
        "state_sensor_h2d": 2,
        "selected_post_reset_h2d": 1,
    }
    plan.close()


def test_scene_plan_pose_reads_fall_back_to_canonical_sensors_on_older_host_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _SceneTensorBackend()
    scene = _scene(backend)
    _use_legacy_tensor_spec(monkeypatch)
    plan = scene.compile_tensor_reads(
        "cpu",
        (
            SceneTensorReadSpec(
                entity="robot", body_names=("hip",), body_fields=("pos_w", "quat_w")
            ),
        ),
    )

    assert plan.packet_body_blocks is False
    assert plan.packet_names == ("track_pos_w_hip", "track_quat_w_hip")
    assert backend.io_specs == []
    plan.refresh()
    pose = plan.ray_pose_view("robot")
    assert pose.body_names == ("hip",)
    torch.testing.assert_close(pose.pos_w[:, 0], backend.sensors["track_pos_w_hip"])
    torch.testing.assert_close(pose.quat_w[:, 0], backend.sensors["track_quat_w_hip"])
    plan.close()
    assert backend.closes == 1


def test_device_resident_scene_plan_refreshes_stable_public_views() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads("cpu", _specs())

    assert plan.host_plan is None
    plan.refresh()
    body = plan.body_tensor_view("robot")
    torch.testing.assert_close(body.ang_vel_w[:, 0], backend.sensors["track_angvel_w_hip"])


def test_device_resident_body_packets_keep_fixed_addresses_across_refreshes() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    sensor_prefixes = {
        "pos_w": "track_pos_w_hip",
        "quat_w": "track_quat_w_hip",
        "lin_vel_w": "track_linvel_w_hip",
        "ang_vel_w": "track_angvel_w_hip",
    }

    plan.refresh()
    captured = plan.body_tensor_view("robot")
    for iteration, refresh in enumerate((plan.refresh, plan.refresh_selected), start=1):
        for offset, sensor_name in enumerate(sensor_prefixes.values()):
            backend.sensors[sensor_name] = torch.full_like(
                backend.sensors[sensor_name], iteration * 10 + offset
            )
        refresh()
        latest = plan.body_tensor_view("robot")
        for body_field, sensor_name in sensor_prefixes.items():
            captured_value = getattr(captured, body_field)
            latest_value = getattr(latest, body_field)
            assert captured_value.data_ptr() == latest_value.data_ptr()
            torch.testing.assert_close(captured_value, latest_value)
            torch.testing.assert_close(latest_value[:, 0], backend.sensors[sensor_name])
        captured = latest

    plan.close()


def test_capture_sensor_probe_rejects_storage_that_changes_on_refresh() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    get_sensor_view = backend.get_sensor_view

    def unstable_sensor_view(name: str, device="cpu") -> torch.Tensor:
        return get_sensor_view(name, device).clone()

    backend.get_sensor_view = unstable_sensor_view  # type: ignore[method-assign]
    with pytest.raises(GraphCaptureError, match=r"sensor 'imu_gyro'.*stable tensor storage"):
        plan.validate_capture_read_addresses()
    assert not plan.ready


def test_capture_guard_covers_body_sensor_and_direct_packet_reads() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    capture = ExternalGraphCapture(torch_stream=None)
    plan.bind_graph_capture(capture)
    try:
        plan.refresh()
        plan.body_tensor_view("robot")
        plan.sensor_tensor_views("robot", ("imu_gyro",))
        custom = plan._packet["qpos"]
        assert custom.data_ptr() == backend.qpos.data_ptr()
        assert {
            "packet:body_pos_w",
            "packet:imu_gyro",
            "packet:qpos",
        } <= set(plan._capture_read_addresses)
        capture.check_replay_guards()

        backend.qpos = backend.qpos.clone()
        plan.refresh()
        with pytest.raises(GraphCaptureError, match=r"packet:qpos.*changed tensor storage"):
            capture.check_replay_guards()
    finally:
        plan.bind_graph_capture(None)


@pytest.mark.parametrize(
    ("source_field", "packet_name"),
    (
        ("pos_w", "body_pos_w"),
        ("quat_w", "body_quat_w"),
        ("lin_vel_w", "body_lin_vel_w"),
        ("ang_vel_w", "body_ang_vel_w"),
    ),
)
def test_capture_guard_covers_rebound_body_sources_and_narrow_projections(
    source_field: str, packet_name: str
) -> None:
    backend = _SceneTensorBackend(device_resident=True)
    quat = torch.zeros((2, 2, 4), dtype=torch.float32)
    quat[..., 0] = 1.0
    backend.tracked_body_sources = {
        "pos_w": torch.zeros((2, 2, 3), dtype=torch.float32),
        "quat_w": quat,
        "lin_vel_w": torch.zeros((2, 2, 3), dtype=torch.float32),
        "ang_vel_w": torch.zeros((2, 2, 3), dtype=torch.float32),
    }
    backend.tracked_body_names = ("hip", "floor")
    scene = EntityScene(
        {
            "robot": EntityCfg(
                joint_names=("hip",), body_names=("hip",), actuator_names=("hip_motor",)
            ),
            "floor": EntityCfg(body_names=("floor",)),
        },
        cast(SimBackend, backend),
    )
    plan = scene.compile_tensor_reads(
        "cpu",
        (
            SceneTensorReadSpec(entity="robot", body_names=("hip",)),
            SceneTensorReadSpec(
                entity="floor", body_names=("floor",), body_fields=("pos_w", "quat_w")
            ),
        ),
    )
    plan.validate_capture_read_addresses()
    capture = ExternalGraphCapture(torch_stream=None)
    plan.bind_graph_capture(capture)
    try:
        plan.refresh()
        carrier = plan._packet[packet_name]
        if packet_name in ("body_pos_w", "body_quat_w"):
            assert plan._packet_body_axes[packet_name] == ("robot/hip", "floor/floor")
        assert {
            "body-source:body_pos_w",
            "body-source:body_quat_w",
            "body-source:body_lin_vel_w",
            "body-source:body_ang_vel_w",
        } <= set(plan._capture_read_addresses)

        plan.refresh()
        capture.check_replay_guards()
        assert plan._packet[packet_name].data_ptr() == carrier.data_ptr()
        plan.bind_graph_capture(None)

        assert backend.tracked_body_sources is not None
        backend.tracked_body_sources[source_field] = backend.tracked_body_sources[
            source_field
        ].clone()
        plan.refresh()
        assert plan._packet[packet_name].data_ptr() == carrier.data_ptr()
        with pytest.raises(
            GraphCaptureError, match=rf"body-source:{packet_name}.*changed tensor storage"
        ):
            capture.check_replay_guards()
    finally:
        plan.bind_graph_capture(None)


def test_capture_probe_rejects_transient_body_projections() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    get_tracked_body_views = backend.get_tracked_body_views

    def transient_body_views(body_names=None, device=None) -> TrackedBodyStateViews:
        views = get_tracked_body_views(body_names, device)
        return TrackedBodyStateViews(
            body_names=views.body_names,
            pos_w=torch.cat((views.pos_w,), dim=1),
            quat_w=views.quat_w,
            lin_vel_w=views.lin_vel_w,
            ang_vel_w=views.ang_vel_w,
        )

    backend.get_tracked_body_views = transient_body_views  # type: ignore[method-assign]
    with pytest.raises(GraphCaptureError, match=r"body source 'body_pos_w'.*stable tensor storage"):
        plan.validate_capture_read_addresses()
    assert not plan.ready


def test_capture_probe_rejects_cloned_body_output_with_stable_source() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    get_tracked_body_views = backend.get_tracked_body_views
    stable_source = backend.sensors["track_pos_w_hip"]

    def cloned_body_views(body_names=None, device=None) -> TrackedBodyStateViews:
        views = get_tracked_body_views(body_names, device)
        return TrackedBodyStateViews(
            body_names=views.body_names,
            pos_w=views.pos_w.clone(),
            quat_w=views.quat_w,
            lin_vel_w=views.lin_vel_w,
            ang_vel_w=views.ang_vel_w,
        )

    backend.get_tracked_body_views = cloned_body_views  # type: ignore[method-assign]
    with pytest.raises(
        GraphCaptureError, match=r"body source 'body_pos_w'.*captured inputs are stable"
    ):
        plan.validate_capture_read_addresses()
    assert backend.sensors["track_pos_w_hip"] is stable_source
    assert not plan.ready


def test_capture_bound_plan_reads_the_declared_body_block_and_selects_its_rows() -> None:
    """mjwarp serves stable storage only for the declared order and gathers otherwise."""

    class _GatherOnRequestBackend(_SceneTensorBackend):
        def __init__(self) -> None:
            super().__init__(device_resident=True)
            self.tracked_body_names = ("floor", "hip")
            self.body_requests: list[tuple[str, ...]] = []
            rows = torch.arange(4, dtype=torch.float32).reshape(2, 2, 1)
            self.declared = {
                "pos_w": torch.cat((rows, rows + 10, rows + 20), dim=2),
                "quat_w": torch.zeros((2, 2, 4), dtype=torch.float32),
                "lin_vel_w": torch.cat((rows + 30, rows + 40, rows + 50), dim=2),
                "ang_vel_w": torch.cat((rows + 60, rows + 70, rows + 80), dim=2),
            }

        def get_tracked_body_views(self, body_names=None, device=None) -> TrackedBodyStateViews:
            self.aggregate_body_view_calls += 1
            names = self.tracked_body_names if body_names is None else tuple(body_names)
            self.body_requests.append(names)
            target = torch.device(device) if device is not None else torch.device("cpu")
            if names == self.tracked_body_names:
                return TrackedBodyStateViews(
                    body_names=names, **{f: v.to(target) for f, v in self.declared.items()}
                )
            columns = torch.tensor([self.tracked_body_names.index(name) for name in names])
            return TrackedBodyStateViews(
                body_names=names,
                **{f: v.index_select(1, columns) for f, v in self.declared.items()},
            )

    backend = _GatherOnRequestBackend()
    scene = EntityScene(
        {
            "robot": EntityCfg(
                joint_names=("hip",), body_names=("hip",), actuator_names=("hip_motor",)
            ),
            "floor": EntityCfg(body_names=("floor",)),
        },
        cast(SimBackend, backend),
    )
    specs = (
        SceneTensorReadSpec(entity="robot", body_names=("hip",)),
        SceneTensorReadSpec(entity="floor", body_names=("floor",), body_fields=("pos_w", "quat_w")),
    )
    eager = scene.compile_tensor_reads("cpu", specs)
    assert eager._packet_body_axes["body_pos_w"] == ("robot/hip", "floor/floor")
    # An eager plan asks for its own order and receives a fresh gather each time.
    eager.refresh()
    eager.refresh()
    assert backend.body_requests[-2:] == [("hip", "floor"), ("hip", "floor")]
    first = eager._body_packet_sources["body_pos_w"].data_ptr()
    eager.refresh()
    assert eager._body_packet_sources["body_pos_w"].data_ptr() != first
    eager.close()

    plan = scene.compile_tensor_reads("cpu", specs)
    try:
        # The capture probe switches the plan to the declared block. A fresh plan
        # stays unread; a plan the step already read stays readable, and a second
        # probe is a no-op.
        plan.validate_capture_read_addresses()
        assert not plan.ready
        plan.refresh()
        calls = backend.aggregate_body_view_calls
        plan.validate_capture_read_addresses()
        assert plan.ready
        assert backend.aggregate_body_view_calls == calls

        plan.refresh()
        plan.refresh()
        assert backend.body_requests[-2:] == [("floor", "hip"), ("floor", "hip")]
        sources = {name: value.data_ptr() for name, value in plan._body_packet_sources.items()}
        plan.refresh()
        assert {name: value.data_ptr() for name, value in plan._body_packet_sources.items()} == (
            sources
        )
        assert sources["body_pos_w"] == backend.declared["pos_w"].data_ptr()
        assert sources["body_lin_vel_w"] == backend.declared["lin_vel_w"].data_ptr()
        pos = plan._packet["body_pos_w"].unflatten(1, (2, 3))
        torch.testing.assert_close(pos[:, 0], backend.declared["pos_w"][:, 1])
        torch.testing.assert_close(pos[:, 1], backend.declared["pos_w"][:, 0])
        assert plan._packet_body_axes["body_lin_vel_w"] == ("robot/hip",)
        velocity = plan._packet["body_lin_vel_w"].unflatten(1, (1, 3))
        torch.testing.assert_close(velocity[:, 0], backend.declared["lin_vel_w"][:, 1])
    finally:
        plan.close()


def test_capture_guard_rechecks_sensor_addresses_after_every_refresh() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    capture = ExternalGraphCapture(torch_stream=None)
    plan.bind_graph_capture(capture)
    try:
        plan.refresh()
        plan.sensor_tensor_views("robot", ("imu_gyro",))
        for _ in range(16):
            capture.check_replay_guards()

        backend.sensors["imu_gyro"] = backend.sensors["imu_gyro"].clone()
        plan.refresh()
        with pytest.raises(GraphCaptureError, match=r"packet:imu_gyro.*changed tensor storage"):
            capture.check_replay_guards()
    finally:
        plan.bind_graph_capture(None)


def test_capture_rejects_a_sensor_rebound_between_captured_reads() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())
    capture = ExternalGraphCapture(torch_stream=None)
    plan.bind_graph_capture(capture)
    try:
        plan.refresh()
        plan.sensor_tensor_views("robot", ("imu_gyro",))
        backend.sensors["imu_gyro"] = backend.sensors["imu_gyro"].clone()
        plan.refresh()
        with pytest.raises(GraphCaptureError, match=r"packet:imu_gyro.*during capture"):
            plan.sensor_tensor_views("robot", ("imu_gyro",))
    finally:
        plan.bind_graph_capture(None)


def test_device_resident_scene_plan_reuses_aggregate_body_views() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads("cpu", _specs())

    plan.refresh()
    first = plan.body_tensor_view("robot")
    second = plan.body_tensor_view("robot")

    assert first is second
    assert backend.aggregate_body_view_calls == 1
    assert first.body_names == ("hip",)
    torch.testing.assert_close(first.pos_w[:, 0], backend.sensors["track_pos_w_hip"])

    plan.refresh()
    third = plan.body_tensor_view("robot")

    assert third is not first
    assert backend.aggregate_body_view_calls == 2


def test_device_resident_scene_plan_refreshes_every_sensor_boundary() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads("cpu", _specs())

    plan.refresh()
    calls_after_first_refresh = backend.sensor_view_calls
    first = plan.sensor_tensor_views("robot", ("imu_gyro",)).values["imu_gyro"]

    # Model adapter-owned derived-sensor semantics: a later public boundary call
    # returns a newly materialized projection rather than mutating the old one.
    backend.sensors["imu_gyro"] = torch.full((2, 3), 7.0, dtype=torch.float32)
    plan.refresh()
    second = plan.sensor_tensor_views("robot", ("imu_gyro",)).values["imu_gyro"]

    assert first is not second
    torch.testing.assert_close(first, torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    torch.testing.assert_close(second, torch.full((2, 3), 7.0))
    # Every compiled sensor crosses its public backend boundary on every phase.
    # Genesis/Newton derived sensors are stable outputs, not native-live arrays.
    assert backend.sensor_view_calls == calls_after_first_refresh + len(plan.sensor_names["robot"])
    assert plan.transfer_stats == {}
    assert plan.last_timing == {}
    plan.close()


def test_device_resident_selected_reset_refreshes_body_sensor_boundary() -> None:
    backend = _SceneTensorBackend(device_resident=True)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads("cpu", _specs())

    plan.refresh_selected()
    calls_after_selected_refresh = backend.sensor_view_calls

    backend.sensors["track_pos_w_hip"] = torch.full((2, 3), 9.0, dtype=torch.float32)
    plan.refresh_selected()
    body = plan.body_tensor_view("robot")

    torch.testing.assert_close(body.pos_w[:, 0], backend.sensors["track_pos_w_hip"])
    assert backend.sensor_view_calls == calls_after_selected_refresh + len(
        plan.sensor_names["robot"]
    )
    plan.close()


def test_scene_plan_packed_joint_layout_is_cached_and_finite_checks_are_deferred() -> None:
    backend = _SceneTensorBackend()
    backend.layout_reads = 0
    original_qpos_indices = backend.get_joint_state_qpos_indices

    def counting_qpos_indices(names):
        backend.layout_reads += 1
        return original_qpos_indices(names)

    backend.get_joint_state_qpos_indices = counting_qpos_indices
    scene = _scene(backend)
    plan = scene.compile_tensor_reads("cpu", _specs())
    plan.refresh()

    first = plan.joint_tensor_view("robot")
    second = plan.joint_tensor_view("robot")

    assert first.joint_pos.shape == (2, 1)
    torch.testing.assert_close(first.joint_pos, second.joint_pos)
    assert backend.layout_reads == 1
    # Packed packets still enforce carrier shape/dtype/device. Finiteness is
    # deferred to the Manager term/result boundary instead of every packet read.
    packet = dict(plan._packet)
    packet["qpos"] = torch.tensor([[torch.nan], [torch.nan]], dtype=torch.float32)
    plan._packet = type(plan._packet)(packet)
    nonfinite = plan.joint_tensor_view("robot")
    assert bool(torch.isnan(nonfinite.joint_pos).all())

    plan.close()


def test_scene_plan_pose_reads_use_packed_pose_blocks_without_velocities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _SceneTensorBackend()
    _use_body_capable_tensor_spec(monkeypatch)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads(
        "cpu",
        (
            SceneTensorReadSpec(
                entity="robot", body_names=("hip",), body_fields=("pos_w", "quat_w")
            ),
        ),
    )

    assert plan.body_fields == {"robot": ("pos_w", "quat_w")}
    assert plan.packet_names == ("body_pos_w", "body_quat_w")
    if backend.io_specs:
        assert backend.io_specs[0].body_names == ("hip",)
        assert backend.io_specs[0].body_fields == ("pos_w", "quat_w")
    assert plan.packet_body_axis("body_pos_w") == ("hip",)
    plan.refresh()

    pose = plan.ray_pose_view("robot")
    assert pose.body_names == ("hip",)
    assert pose.pos_w.shape == (2, 1, 3)
    assert pose.quat_w.shape == (2, 1, 4)
    torch.testing.assert_close(pose.pos_w[:, 0], backend.sensors["track_pos_w_hip"])
    torch.testing.assert_close(pose.quat_w[:, 0], backend.sensors["track_quat_w_hip"])
    body = plan.body_tensor_view("robot")
    assert body.pos_w is not None and body.quat_w is not None
    assert body.lin_vel_w is None and body.ang_vel_w is None
    plan.close()


def test_scene_plan_ray_pose_view_preserves_row_strided_packet_slices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _SceneTensorBackend()
    _use_body_capable_tensor_spec(monkeypatch)
    scene = _scene(backend)
    plan = scene.compile_tensor_reads(
        "cpu",
        (
            SceneTensorReadSpec(
                entity="robot", body_names=("hip",), body_fields=("pos_w", "quat_w")
            ),
        ),
    )

    storage = torch.zeros((2, 12), dtype=torch.float32)
    pos = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    quat = torch.tensor(((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), dtype=torch.float32)
    storage[:, 3:6] = pos
    storage[:, 7:11] = quat
    backend.body_blocks["body_pos_w"] = storage[:, 3:6]
    backend.body_blocks["body_quat_w"] = storage[:, 7:11]
    plan.refresh()
    pose = plan.ray_pose_view("robot")

    assert not pose.pos_w.is_contiguous()
    assert not pose.quat_w.is_contiguous()
    assert pose.pos_w.data_ptr() == storage[:, 3:6].data_ptr()
    assert pose.quat_w.data_ptr() == storage[:, 7:11].data_ptr()
    assert pose.pos_w.stride() == (12, 3, 1)
    assert pose.quat_w.stride() == (12, 4, 1)
    storage[0, 3] = 42.0
    storage[1, 7] = -1.0
    assert pose.pos_w[0, 0, 0].item() == 42.0
    assert pose.quat_w[1, 0, 0].item() == -1.0
    plan.close()


def test_scene_plan_validates_body_field_requests_and_pose_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _SceneTensorBackend()
    _use_body_capable_tensor_spec(monkeypatch)
    scene = _scene(backend)

    with pytest.raises(ValueError, match="body_fields are unknown"):
        SceneTensorReadSpec(entity="robot", body_names=("hip",), body_fields=("pos_w", "bogus"))
    with pytest.raises(ValueError, match="body_fields must be unique"):
        SceneTensorReadSpec(entity="robot", body_names=("hip",), body_fields=("pos_w", "pos_w"))
    with pytest.raises(ValueError, match="body_fields cannot be empty"):
        SceneTensorReadSpec(entity="robot", body_names=("hip",), body_fields=())

    plan = scene.compile_tensor_reads(
        "cpu",
        (SceneTensorReadSpec(entity="robot", body_names=("hip",), body_fields=("pos_w",)),),
    )
    with pytest.raises(RuntimeError, match="must be refreshed"):
        plan.ray_pose_view("robot")
    plan.refresh()
    with pytest.raises(ValueError, match=r"fields \['quat_w'\] were not compiled"):
        plan.ray_pose_view("robot")
    plan.close()


def test_scene_plan_rejects_reads_before_refresh_and_after_close() -> None:
    backend = _SceneTensorBackend()
    plan = _scene(backend).compile_tensor_reads("cpu", _specs())

    with pytest.raises(RuntimeError, match="must be refreshed"):
        plan.joint_tensor_view("robot")
    with pytest.raises(RuntimeError, match="must be refreshed"):
        plan.transfer_stats

    plan.refresh()
    plan.invalidate()
    with pytest.raises(RuntimeError, match="must be refreshed"):
        plan.sensor_tensor_views("robot", ("imu_gyro",))

    plan.refresh()
    plan.close()
    with pytest.raises(RuntimeError, match="closed"):
        plan.joint_tensor_view("robot")
    with pytest.raises(RuntimeError, match="closed"):
        plan.refresh()


def test_scene_plan_fails_closed_on_missing_entities_names_and_capabilities() -> None:
    backend = _SceneTensorBackend()
    scene = _scene(backend)

    with pytest.raises(TypeError, match="sequence of SceneTensorReadSpec"):
        scene.compile_tensor_reads("cpu", _specs()[0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="request is empty"):
        scene.compile_tensor_reads("cpu", ())
    with pytest.raises(KeyError, match="'missing' not found"):
        scene.compile_tensor_reads(
            "cpu", (SceneTensorReadSpec(entity="missing", sensor_names=("imu_gyro",)),)
        )

    plan = scene.compile_tensor_reads("cpu", _specs())
    plan.refresh()
    with pytest.raises(ValueError, match="were not compiled"):
        plan.sensor_tensor_views("robot", ("missing",))
    with pytest.raises(KeyError, match="was not compiled"):
        plan.joint_tensor_view("other")
    plan.close()

    unsupported = _SceneTensorBackend()
    unsupported.get_tensor_capabilities = MethodType(  # type: ignore[method-assign]
        lambda self: TensorLifecycleCapabilities(execution=TensorExecution.UNSUPPORTED),
        unsupported,
    )
    with pytest.raises(NotImplementedError, match="tensor execution is TensorExecution"):
        _scene(unsupported).compile_tensor_reads("cpu", _specs())

    scattered = _SceneTensorBackend()
    original = scattered.get_tensor_capabilities()
    scattered.get_tensor_capabilities = MethodType(  # type: ignore[method-assign]
        lambda self: TensorLifecycleCapabilities(
            execution=original.execution,
            state_views=True,
            state_fields=original.state_fields,
            sensor_views=True,
            process_topology=original.process_topology,
            data_plane=original.data_plane,
            stream_event_ownership=original.stream_event_ownership,
            torch_devices=original.torch_devices,
        ),
        scattered,
    )
    with pytest.raises(NotImplementedError, match="in-process packed host bridge"):
        _scene(scattered).compile_tensor_reads("cpu", _specs())


def test_site_state_reads_owning_bodies_from_each_packet_fields_own_axis() -> None:
    """A pose-only body request keeps an entity out of the narrower velocity axes.

    Camera images declare ``(pos_w, quat_w)`` only for every entity with bodies,
    so ``robot/hand`` sits at a different row (or none) in the velocity packets
    than in the pose packets. The site state must select each field's rows on
    that field's axis instead of reusing the pose rows everywhere.
    """
    frames = EntitySiteFrames(
        site_names=("gripper",),
        body_names=("hand",),
        pos=torch.tensor([[0.0, 0.0, 0.1]]),
        quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        static=torch.tensor([False]),
    )
    owner = SimpleNamespace(
        data=SimpleNamespace(site_frames=lambda device: frames, _arm_site_state=lambda: None)
    )
    plan = SceneTensorReadPlan.__new__(SceneTensorReadPlan)
    plan._entities = {"robot": owner}
    plan._device = torch.device("cpu")
    plan._packet_body_blocks = True
    plan._packet_body_axes = MappingProxyType(
        {
            "body_pos_w": ("box/box", "robot/link1", "robot/hand"),
            "body_quat_w": ("box/box", "robot/link1", "robot/hand"),
            "body_lin_vel_w": ("box/box", "robot/hand"),
            "body_ang_vel_w": ("box/box", "robot/hand"),
        }
    )
    layout = plan._compile_site_layout("robot", ("gripper",), packet_body_blocks=True)
    assert layout.parents == ("hand",)

    def block(rows: int, width: int, values: tuple[float, ...]) -> torch.Tensor:
        """Return one packed packet field of ``(num_envs, rows * width)``."""
        return torch.tensor([values] * 2, dtype=torch.float32).reshape(2, rows * width)

    plan._packet = MappingProxyType(
        {
            "body_pos_w": block(3, 3, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)),
            "body_quat_w": block(3, 4, tuple(float(value) for value in range(12))),
            "body_lin_vel_w": block(2, 3, (10.0, 11.0, 12.0, 13.0, 14.0, 15.0)),
            "body_ang_vel_w": block(2, 3, (20.0, 21.0, 22.0, 23.0, 24.0, 25.0)),
        }
    )
    fields = plan._site_parent_fields(layout)

    torch.testing.assert_close(fields["pos_w"], torch.tensor([[[7.0, 8.0, 9.0]]] * 2))
    torch.testing.assert_close(fields["quat_w"], torch.tensor([[[8.0, 9.0, 10.0, 11.0]]] * 2))
    torch.testing.assert_close(fields["lin_vel_w"], torch.tensor([[[13.0, 14.0, 15.0]]] * 2))
    torch.testing.assert_close(fields["ang_vel_w"], torch.tensor([[[23.0, 24.0, 25.0]]] * 2))


def test_site_layout_refuses_owning_bodies_missing_from_a_packet_field() -> None:
    frames = EntitySiteFrames(
        site_names=("gripper",),
        body_names=("hand",),
        pos=torch.zeros((1, 3)),
        quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        static=torch.tensor([False]),
    )
    owner = SimpleNamespace(
        data=SimpleNamespace(site_frames=lambda device: frames, _arm_site_state=lambda: None)
    )
    plan = SceneTensorReadPlan.__new__(SceneTensorReadPlan)
    plan._entities = {"robot": owner}
    plan._device = torch.device("cpu")
    plan._packet_body_axes = MappingProxyType(
        {
            "body_pos_w": ("robot/hand",),
            "body_quat_w": ("robot/hand",),
            "body_lin_vel_w": ("box/box",),
            "body_ang_vel_w": ("robot/hand",),
        }
    )

    with pytest.raises(ValueError, match="'body_lin_vel_w'"):
        plan._compile_site_layout("robot", ("gripper",), packet_body_blocks=True)
