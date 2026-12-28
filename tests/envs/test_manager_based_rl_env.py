"""Focused contract tests for the NumPy Manager-Based environment lifecycle."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from unisim.backend.base import (
    COMPLETION_CONTRACT_VERSION,
    BodyPairContactBatch,
    CompletionToken,
    DebugPrimitive,
    HostBridgeTransferPlan,
    SelectedResetPublication,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    TrackedBodyStateViews,
)
from unisim.dr.types import DomainRandomizationCapabilities
from unisim.errors import OptionalDependencyError

import unilab.envs.manager_based_rl_env as manager_env_module
from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.backend_timing import UPDATE_STATE_DETAIL_TIMING_KEYS
from unilab.base.base import EnvPlayCapabilities
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.base.contracts.env import (
    EnvAlgoCapabilities,
    EnvPlayCapabilitiesProtocol,
    EnvProtocol,
    EnvStateProtocol,
)
from unilab.base.contracts.observations import ImageTermLayout
from unilab.base.entity import EntityCfg, SceneTensorReadSpec
from unilab.base.scene import SceneCfg
from unilab.base.torch_env import TorchEnv, TorchEnvState
from unilab.envs import (
    ManagerBasedRLEnv,
    ManagerBasedRlEnv,
    ManagerBasedRLEnvCfg,
    ManagerBasedRlEnvCfg,
    make_manager_based_rl_env,
    mdp,
)
from unilab.managers import (
    ActionTerm,
    ActionTermCfg,
    CommandTerm,
    CommandTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    NullCommandManager,
    ObservationGroupCfg,
    ObservationTermCfg,
    RecorderTerm,
    RecorderTermCfg,
    ResetOwner,
    ResetOwnerCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from unilab.managers._noise import ConstantNoiseCfg
from unilab.managers.rng import ManagerRng
from unilab.managers.scene_entity_config import SceneEntityCfg


class _ImmediateCompletion(CompletionToken):
    def wait_before_read(self, stream: object | None = None) -> None:
        del stream


class _FakeBackend:
    backend_type = "fake"

    def __init__(
        self,
        num_envs: int,
        *,
        reject_pre_step: bool = False,
        reject_materialize: bool = False,
        packed_reset: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.num_actuators = 1
        self.reject_pre_step = reject_pre_step
        self.reject_materialize = reject_materialize
        self.packed_reset = packed_reset
        self.pre_step_control = None
        self.applied_controls: list[np.ndarray] = []
        self.tensor_controls: list[torch.Tensor] = []
        self.step_nsteps: list[int] = []
        self.cleanup_calls = 0
        self.materialize_calls = 0
        self.lifecycle: list[str] = []
        self.sensors: dict[str, torch.Tensor] = {}
        self.set_state_calls: list[tuple[Any, Any, Any]] = []
        self.completions: list[Any] = []
        self.fail_next_step_tensor = False
        self.qpos = torch.zeros((num_envs, 4), dtype=torch.float32)
        self.qvel = torch.zeros((num_envs, 3), dtype=torch.float32)

    def materialize(self) -> None:
        if self.reject_materialize:
            raise RuntimeError("pool construction failed")
        self.materialize_calls += 1
        self.lifecycle.append("materialize")

    def get_actuator_names(self) -> tuple[str, ...]:
        return ("motor",)

    def get_geom_names(self) -> tuple[str, ...]:
        return ("base_geom",)

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray([20.0]), np.asarray([2.0])

    def get_body_ids(self, names) -> np.ndarray:
        available = ("base",)
        return np.asarray([available.index(name) for name in names], dtype=np.int32)

    def get_sensor_view(self, name: str, device=None) -> torch.Tensor:
        target = torch.device(device) if device is not None else torch.device("cpu")
        prefixes = ("track_pos_w_", "track_quat_w_", "track_linvel_w_", "track_angvel_w_")
        if name.startswith(prefixes):
            prefix = next(item for item in prefixes if name.startswith(item))
            body_name = name[len(prefix) :]
            field = {
                "track_pos_w_": "pos_w",
                "track_quat_w_": "quat_w",
                "track_linvel_w_": "lin_vel_w",
                "track_angvel_w_": "ang_vel_w",
            }[prefix]
            views = self.get_tracked_body_views((body_name,), device=target)
            return getattr(views, field)[:, 0]
        raise KeyError(name)

    def get_dr_capabilities(self):
        return DomainRandomizationCapabilities(
            supported_reset_terms=frozenset(("body_mass", "body_ipos", "geom_friction", "kp", "kd"))
        )

    def get_default_qpos(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float64)

    def get_init_qvel(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def get_reset_term_default(self, term: str) -> np.ndarray:
        defaults = {
            "body_mass": np.asarray([10.0]),
            "body_ipos": np.asarray([[0.0, 0.0, 0.0]]),
            "geom_friction": np.asarray([[0.5, 0.02, 0.002]]),
            "kp": np.asarray([20.0]),
            "kd": np.asarray([2.0]),
        }
        if term not in defaults:
            raise NotImplementedError(term)
        return np.array(defaults[term], copy=True)

    def get_tracked_body_views(self, body_names, device=None) -> TrackedBodyStateViews:
        names = tuple(body_names)
        count = self.num_envs
        target = torch.device(device) if device is not None else torch.device("cpu")
        quat = torch.zeros((count, len(names), 4), dtype=torch.float32, device=target)
        quat[..., 0] = 1.0
        return TrackedBodyStateViews(
            body_names=names,
            pos_w=torch.zeros((count, len(names), 3), dtype=torch.float32, device=target),
            quat_w=quat,
            lin_vel_w=torch.zeros((count, len(names), 3), dtype=torch.float32, device=target),
            ang_vel_w=torch.zeros((count, len(names), 3), dtype=torch.float32, device=target),
        )

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return np.array([[-2.0, 2.0]], dtype=np.float32)

    def set_pre_step_control(self, fn) -> None:
        if fn is not None and self.reject_pre_step:
            raise NotImplementedError("host callback disabled")
        self.pre_step_control = fn

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.DEVICE_RESIDENT if self.packed_reset else TensorExecution.HOST_BRIDGE

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        return TensorLifecycleCapabilities(
            execution=self.get_tensor_execution(),
            state_views=self.packed_reset,
            state_fields=frozenset({"qpos", "qvel"}),
            stepping=True,
            selected_reset=True,
            packed_host_bridge=not self.packed_reset,
            packed_reset=self.packed_reset,
            device_reset_randomization=self.packed_reset,
            packed_reset_fields=(
                frozenset(("body_mass", "body_ipos", "geom_friction", "kp", "kd"))
                if self.packed_reset
                else frozenset()
            ),
            selected_reset_publication=(
                SelectedResetPublication.AUTHORITATIVE_VIEWS if self.packed_reset else None
            ),
            data_plane=(
                TensorDataPlane.DIRECT if self.packed_reset else TensorDataPlane.HOST_BRIDGE
            ),
            stream_event_ownership="test",
            torch_devices=("cpu",),
            reset_randomization=True,
        )

    def bind_packed_reset(self, *, device=None):
        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    def set_state_tensor(self, env_indices, qpos, qvel, randomization=None) -> None:
        self.set_state_calls.append(
            (
                env_indices.detach().clone(),
                qpos.detach().clone(),
                qvel.detach().clone(),
            )
        )

    def set_state_tensor_mask(self, reset_mask, qpos, qvel, randomization=None, **_kwargs):
        rows = torch.nonzero(reset_mask, as_tuple=False).flatten()
        self.set_state_tensor(
            rows, qpos.index_select(0, rows), qvel.index_select(0, rows), randomization
        )
        if randomization is not None:
            full_width = {
                name: value for name, value in vars(randomization).items() if value is not None
            }
            self.randomization_calls[-1] = type(randomization)(
                **{
                    name: (
                        torch.where(
                            reset_mask.reshape((-1,) + (1,) * (value.ndim - 1)),
                            value,
                            value,
                        ).index_select(0, rows)
                    )
                    for name, value in full_width.items()
                }
            )
        return {"timing": {}}

    def get_public_state_widths(self):
        from unisim.backend.base import PublicStateWidths

        return PublicStateWidths(nq=4, nv=3)

    def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
        target = torch.device(device) if device is not None else torch.device("cpu")
        return {
            "qpos": self.qpos.to(device=target),
            "qvel": self.qvel.to(device=target),
        }

    def get_sensor_data(self, name: str) -> np.ndarray:
        try:
            return self.sensors[name].numpy()
        except KeyError as exc:
            raise KeyError(
                f"Unknown test sensor(s) ({name!r}); "
                f"available sensors: {', '.join(sorted(self.sensors))}"
            ) from exc

    def step_tensor(self, ctrl: torch.Tensor, nsteps: int = 1) -> None:
        if self.fail_next_step_tensor:
            self.fail_next_step_tensor = False
            raise RuntimeError("simulated graph replay failed before publication")
        self.tensor_controls.append(ctrl.detach().clone())
        self.step(ctrl.detach().cpu().numpy(), nsteps)
        if self.completions and self.completions[-1] == "not-a-token":
            return {"timing": {}, "completion": "not-a-token"}
        return {"timing": {}, "completion": self.record_step_completion()}

    def _step_completion(self):
        return _ImmediateCompletion(
            contract_version=COMPLETION_CONTRACT_VERSION,
            operation="step",
            sequence=len(self.tensor_controls),
            producer_id="test-producer",
        )

    def record_step_completion(self):
        completion = self._step_completion()
        self.completions.append(completion)
        return completion

    def step(self, ctrl: np.ndarray, nsteps: int = 1) -> None:
        assert self.materialize_calls == 1
        self.step_nsteps.append(nsteps)
        native = ctrl
        for _ in range(nsteps):
            if self.pre_step_control is not None:
                native = self.pre_step_control(self, ctrl)
            self.applied_controls.append(native.copy())

    def cleanup_scene_assets(self) -> None:
        self.cleanup_calls += 1


class _ResetBackend(_FakeBackend):
    def __init__(self, num_envs: int) -> None:
        super().__init__(num_envs)
        self.default_qpos_calls = 0
        self.init_qvel_calls = 0
        self.joint_layout_calls = 0
        self.set_state_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.randomization_calls: list[Any] = []
        self.qpos = torch.zeros((num_envs, 4), dtype=torch.float32)
        self.qvel = torch.zeros((num_envs, 3), dtype=torch.float32)
        self.state_view_calls = 0

    def get_default_qpos(self) -> np.ndarray:
        self.default_qpos_calls += 1
        return np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float64)

    def get_init_qvel(self) -> np.ndarray:
        self.init_qvel_calls += 1
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return ("joint",)

    def get_joint_dof_pos_indices(self, names) -> np.ndarray:
        assert tuple(names) == ("joint",)
        return np.array([0], dtype=np.int32)

    def get_joint_dof_vel_indices(self, names) -> np.ndarray:
        assert tuple(names) == ("joint",)
        return np.array([0], dtype=np.int32)

    def get_joint_state_qpos_indices(self, names) -> np.ndarray:
        assert tuple(names) == ("joint",)
        self.joint_layout_calls += 1
        return np.array([3], dtype=np.int32)

    def get_joint_state_qvel_indices(self, names) -> np.ndarray:
        assert tuple(names) == ("joint",)
        self.joint_layout_calls += 1
        return np.array([2], dtype=np.int32)

    def get_default_dof_pos(self) -> np.ndarray:
        return np.zeros((1,), dtype=np.float32)

    def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
        self.state_view_calls += 1
        target = torch.device(device) if device is not None else torch.device("cpu")
        views: dict[str, torch.Tensor] = {}
        if "qpos" in fields:
            views["qpos"] = self.qpos.detach().clone().to(target)
        if "qvel" in fields:
            views["qvel"] = self.qvel.detach().clone().to(target)
        return views

    def get_joint_range(self, *, names=None) -> np.ndarray:
        count = len(names) if names is not None else 1
        return np.tile(np.asarray([[-1.0, 1.0]], dtype=np.float32), (count, 1))

    def set_state_tensor(self, env_indices, qpos, qvel, randomization=None) -> None:
        assert self.materialize_calls == 1
        rows = env_indices.detach().cpu().numpy().copy()
        host_qpos = qpos.detach().cpu().numpy().copy()
        host_qvel = qvel.detach().cpu().numpy().copy()
        self.set_state_calls.append((rows, host_qpos, host_qvel))
        self.randomization_calls.append(randomization)
        self.qpos[rows] = torch.as_tensor(host_qpos, device=self.qpos.device)
        self.qvel[rows] = torch.as_tensor(host_qvel, device=self.qvel.device)


class _StateBackend(_ResetBackend):
    def __init__(self, num_envs: int) -> None:
        super().__init__(num_envs)
        self.dof_pos = np.zeros((num_envs, 1), dtype=np.float32)
        self.dof_pos_calls = 0

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        return TensorLifecycleCapabilities(
            execution=TensorExecution.DEVICE_RESIDENT,
            state_views=True,
            state_fields=frozenset({"qpos", "qvel"}),
            sensor_views=True,
            stepping=True,
            selected_reset=True,
            packed_reset=True,
            device_reset_randomization=True,
            packed_reset_fields=frozenset(("body_mass", "body_ipos", "geom_friction", "kp", "kd")),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
            data_plane=TensorDataPlane.DIRECT,
            stream_event_ownership="test",
            torch_devices=("cpu",),
            reset_randomization=True,
        )

    def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
        self.dof_pos_calls += 1
        return super().get_state_views(fields, device=device)

    def step(self, ctrl: np.ndarray, nsteps: int = 1) -> None:
        super().step(ctrl, nsteps)
        self.dof_pos += 1.0
        self.qpos[:, 3] = torch.from_numpy(self.dof_pos[:, 0].copy()).to(self.qpos.device)

    def set_state_tensor(self, env_indices, qpos, qvel, randomization=None) -> None:
        super().set_state_tensor(env_indices, qpos, qvel, randomization=randomization)
        rows = env_indices.detach().cpu().numpy()
        self.dof_pos[rows, 0] = qpos.detach().cpu().numpy()[:, 3]


class _KeyframeBackend(_ResetBackend):
    def __init__(
        self,
        num_envs: int,
        *,
        keyframe_qpos: Any = None,
        keyframe_error: Exception | None = None,
    ) -> None:
        super().__init__(num_envs)
        self.keyframe_qpos = (
            np.array([0.0, 0.0, 0.3, 0.75], dtype=np.float64)
            if keyframe_qpos is None
            else keyframe_qpos
        )
        self.keyframe_error = keyframe_error
        self.keyframe_qpos_calls = 0

    def get_keyframe_qpos(self, name: str) -> Any:
        self.keyframe_qpos_calls += 1
        if self.keyframe_error is not None:
            raise self.keyframe_error
        if name != "home":
            raise ValueError(f"unknown keyframe {name!r}")
        return self.keyframe_qpos


class _DeferredTensorBackend(_FakeBackend):
    """External worker whose capabilities only become known after materialize."""

    def __init__(
        self,
        num_envs: int,
        *,
        post_capabilities: TensorLifecycleCapabilities | None = None,
    ) -> None:
        super().__init__(num_envs)
        self.post_capabilities = post_capabilities

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        if self.materialize_calls == 0:
            return TensorLifecycleCapabilities(execution=TensorExecution.UNSUPPORTED)
        return (
            self.post_capabilities
            if self.post_capabilities is not None
            else TensorLifecycleCapabilities(
                execution=TensorExecution.HOST_BRIDGE,
                state_fields=frozenset({"qpos", "qvel"}),
                stepping=True,
                selected_reset=True,
                packed_host_bridge=True,
                data_plane=TensorDataPlane.HOST_BRIDGE,
                stream_event_ownership="test",
                torch_devices=("cpu", "cuda"),
            )
        )

    def get_tensor_execution(self) -> TensorExecution:
        capabilities = self.get_tensor_capabilities()
        return (
            TensorExecution.HOST_BRIDGE
            if capabilities.execution is not TensorExecution.UNSUPPORTED
            else TensorExecution.UNSUPPORTED
        )


class _ScenePlanBackend(_StateBackend):
    """State backend with the public packed scene-read contract."""

    nq = 4
    nv = 3

    def __init__(self, num_envs: int) -> None:
        super().__init__(num_envs)
        self.full_reads = 0
        self.selected_reads = 0
        self.plan_closes = 0
        self.reset_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.reset_randomization_calls: list[Any] = []
        self.body_pair_batches: dict[tuple[str, ...], BodyPairContactBatch] = {}
        self.body_pair_binds: list[tuple[tuple[str, ...], torch.device | None]] = []
        self.body_pair_refreshes: int = 0
        self.body_pair_refresh_names: list[tuple[str, ...]] = []
        self.body_pair_version = 0
        self.sensors = {
            "track_pos_w_platform": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_quat_w_platform": torch.tile(
                torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32), (num_envs, 1)
            ),
            "track_linvel_w_platform": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_angvel_w_platform": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_pos_w_base": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_quat_w_base": torch.tile(
                torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32), (num_envs, 1)
            ),
            "track_linvel_w_base": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_angvel_w_base": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_pos_w_ball": torch.tensor(
                [[0.1, 0.2, 1.2], [0.3, 0.4, 1.2]], dtype=torch.float32
            ),
            "track_quat_w_ball": torch.tile(
                torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32), (num_envs, 1)
            ),
            "track_linvel_w_ball": torch.zeros((num_envs, 3), dtype=torch.float32),
            "track_angvel_w_ball": torch.zeros((num_envs, 3), dtype=torch.float32),
        }

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        return TensorLifecycleCapabilities(
            execution=self.get_tensor_execution(),
            state_views=True,
            state_fields=frozenset({"qpos", "qvel"}),
            sensor_views=True,
            stepping=True,
            selected_reset=True,
            batched_body_pair_contacts=True,
            packed_host_bridge=not self.packed_reset,
            packed_reset=self.packed_reset,
            device_reset_randomization=self.packed_reset,
            packed_reset_fields=(
                frozenset(("body_mass", "body_ipos", "geom_friction", "kp", "kd"))
                if self.packed_reset
                else frozenset()
            ),
            selected_reset_publication=(
                SelectedResetPublication.AUTHORITATIVE_VIEWS if self.packed_reset else None
            ),
            data_plane=(
                TensorDataPlane.DIRECT if self.packed_reset else TensorDataPlane.HOST_BRIDGE
            ),
            stream_event_ownership="test",
            torch_devices=("cpu",),
            reset_randomization=True,
        )

    def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
        assert set(fields) <= {"qpos", "qvel"}
        target = torch.device(device) if device is not None else torch.device("cpu")
        return super().get_state_views(fields, device=target)

    def bind_sensor_data(self, names):
        from unisim.backend.base import SensorView

        sensor_names = tuple(names)
        values = [self.sensors[name] for name in sensor_names]
        return SensorView(
            self.backend_type,
            sensor_names,
            tuple(value.shape[1] for value in values),
            self.num_envs,
            lambda: torch.cat(
                [value.reshape(self.num_envs, -1) for value in values], dim=1
            ).numpy(),
        )

    def bind_body_pair_contact_views(self, names, device=None) -> BodyPairContactBatch:
        requested = tuple(names)
        self.body_pair_binds.append((requested, torch.device(device) if device else None))
        cached = self.body_pair_batches.get(requested)
        if cached is not None:
            return cached
        target = torch.device(device) if device is not None else torch.device("cpu")
        slots = len(requested)
        batch = BodyPairContactBatch(
            sensor_names=requested,
            active=torch.zeros((self.num_envs, slots), dtype=torch.bool, device=target),
            count=torch.zeros((self.num_envs, slots), dtype=torch.int32, device=target),
            position_w=torch.zeros((self.num_envs, slots, 3), dtype=torch.float32, device=target),
            force_w=torch.zeros((self.num_envs, slots, 3), dtype=torch.float32, device=target),
        )
        self.body_pair_batches[requested] = batch
        return batch

    def refresh_body_pair_contact_views(self, names=None) -> None:
        self.body_pair_refreshes += 1
        self.body_pair_refresh_names.append(tuple(names or ()))
        self.body_pair_version += 1
        for batch in self.body_pair_batches.values():
            active = self.body_pair_version > 1
            batch.active.fill_(active)
            batch.count.fill_(self.body_pair_version if active else 0)
            batch.position_w.fill_(float(self.body_pair_version) if active else 0.0)
            batch.force_w.fill_(-float(self.body_pair_version) if active else 0.0)

    def get_body_ids(self, names) -> np.ndarray:
        available = ("base", "platform", "ball")
        return np.asarray([available.index(name) for name in names], dtype=np.int32)

    def get_tracked_body_views(self, body_names, device=None) -> TrackedBodyStateViews:
        names = tuple(body_names)
        target = torch.device(device) if device is not None else torch.device("cpu")

        def field(prefix: str, width: int) -> torch.Tensor:
            return torch.cat(
                [self.sensors[prefix + name].reshape(self.num_envs, 1, width) for name in names],
                dim=1,
            ).to(target)

        return TrackedBodyStateViews(
            body_names=names,
            pos_w=field("track_pos_w_", 3),
            quat_w=field("track_quat_w_", 4),
            lin_vel_w=field("track_linvel_w_", 3),
            ang_vel_w=field("track_angvel_w_", 3),
        )

    def bind_host_bridge_io(self, spec: TensorIOSpec):
        backend = self

        class _Plan(HostBridgeTransferPlan):
            def __init__(self, plan_spec: TensorIOSpec) -> None:
                self._spec = plan_spec
                self.last_timing: dict[str, float] = {}

            @property
            def spec(self) -> TensorIOSpec:
                return self._spec

            @property
            def transfer_stats(self) -> dict[str, int]:
                return {
                    "state_sensor_h2d": backend.full_reads + backend.selected_reads,
                    "selected_post_reset_h2d": backend.selected_reads,
                }

            def _packet(self) -> dict[str, torch.Tensor]:
                packet: dict[str, torch.Tensor] = backend.get_state_views(("qpos", "qvel"))
                packet.update(backend.sensors)
                return packet

            def read_state_sensors(self):
                backend.full_reads += 1
                return self._packet()

            def read_selected_state_sensors(self):
                backend.selected_reads += 1
                return self._packet()

            def write_control(self, ctrl) -> None:
                return None

            def step(self, nsteps: int = 1):
                return None

            def apply_reset(self, env_indices, qpos, qvel, randomization=None):
                backend.reset_calls.append(
                    (
                        env_indices.detach().clone(),
                        qpos.detach().clone(),
                        qvel.detach().clone(),
                    )
                )
                backend.reset_randomization_calls.append(randomization)
                return None

            def close(self) -> None:
                backend.plan_closes += 1

        return _Plan(spec)


class _DeviceResidentScenePlanBackend(_ScenePlanBackend):
    """A CUDA-only device-resident scene plan with selected tensor reset."""

    nq = 4
    nv = 3

    def __init__(self, num_envs: int) -> None:
        super().__init__(num_envs)
        self.tensor_reset_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.tensor_steps = 0
        self.topology = TensorProcessTopology.IN_PROCESS
        self.data_plane = TensorDataPlane.DIRECT
        self.sensors = {name: value.cuda() for name, value in self.sensors.items()}
        self.qpos = self.qpos.cuda()
        self.qvel = self.qvel.cuda()

    def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
        if self.qpos.shape[1] != type(self).nq:
            self.qpos = torch.zeros((self.num_envs, type(self).nq), device=self.qpos.device)
        if self.qvel.shape[1] != type(self).nv:
            self.qvel = torch.zeros((self.num_envs, type(self).nv), device=self.qvel.device)
        target = torch.device(device) if device is not None else self.qpos.device
        return {"qpos": self.qpos.to(device=target), "qvel": self.qvel.to(device=target)}

    def get_public_state_widths(self):
        from unisim.backend.base import PublicStateWidths

        return PublicStateWidths(nq=type(self).nq, nv=type(self).nv)

    def get_sensor_view(self, name: str, device=None) -> torch.Tensor:
        return self.sensors[name].to(
            device=torch.device(device) if device else torch.device("cuda")
        )

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        return TensorLifecycleCapabilities(
            execution=TensorExecution.DEVICE_RESIDENT,
            state_views=True,
            state_fields=frozenset({"qpos", "qvel"}),
            sensor_views=True,
            stepping=True,
            selected_reset=True,
            batched_body_pair_contacts=True,
            reset_randomization=True,
            packed_reset=True,
            device_reset_randomization=True,
            packed_reset_fields=frozenset(("body_mass", "body_ipos", "geom_friction", "kp", "kd")),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.DIRECT,
            stream_event_ownership="test",
            torch_devices=("cuda",),
        )

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.DEVICE_RESIDENT

    def bind_host_bridge_io(self, spec: TensorIOSpec):
        raise AssertionError("DEVICE_RESIDENT reset must not compile a host bridge plan")

    def set_state_tensor(self, env_indices, qpos, qvel, randomization=None) -> None:
        if self.qpos.shape[1] != qpos.shape[1]:
            self.qpos = torch.zeros(
                (self.num_envs, qpos.shape[1]), dtype=qpos.dtype, device=self.qpos.device
            )
        if self.qvel.shape[1] != qvel.shape[1]:
            self.qvel = torch.zeros(
                (self.num_envs, qvel.shape[1]), dtype=qvel.dtype, device=self.qvel.device
            )
        rows = env_indices
        self.tensor_reset_calls.append(
            (
                rows.detach().clone(),
                qpos.detach().clone(),
                qvel.detach().clone(),
            )
        )
        self.qpos[rows] = qpos
        self.qvel[rows] = qvel

    def step_tensor(self, ctrl: torch.Tensor, nsteps: int = 1) -> None:
        self.tensor_steps += 1


@dataclass(kw_only=True)
class _DriveCfg(ActionTermCfg):
    gain: float = 1.0

    def build(self, env) -> ActionTerm:
        return _DriveAction(self, env)


class _DriveAction(ActionTerm):
    def __init__(self, cfg: _DriveCfg, env) -> None:
        super().__init__(cfg, env)
        self._processed = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=env.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self._processed

    def process_actions(self, actions: torch.Tensor) -> None:
        self._env.action_input_types.append(type(actions))
        self._processed.copy_(actions * cast(_DriveCfg, self.cfg).gain)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._processed.zero_()
            return
        self._processed[env_ids] = 0.0

    def apply_actions(self) -> None:
        self._env.trace.append("action_apply")
        self._env.action_sim_steps.append(self._env._sim_step_counter)
        self._entity.data.write_ctrl(self._processed)


class _FeedbackDriveAction(_DriveAction):
    requires_substep_state_feedback = True
    uses_tensor_state_packet = True


@dataclass(kw_only=True)
class _FeedbackDriveCfg(_DriveCfg):
    def build(self, env) -> ActionTerm:
        return _FeedbackDriveAction(self, env)


@dataclass(kw_only=True)
class _TensorBodyActionCfg(ActionTermCfg):
    top_body_name: str
    ball_body_name: str

    def build(self, env) -> _TensorBodyAction:
        return _TensorBodyAction(self, env)


class _TensorBodyAction(ActionTerm):
    uses_tensor_state_packet = True

    def __init__(self, cfg: _TensorBodyActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._processed = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=env.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self._processed

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        cfg = cast(_TensorBodyActionCfg, self.cfg)
        return (cfg.top_body_name, cfg.ball_body_name)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._processed.copy_(actions)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._processed.zero_()
            return
        self._processed[env_ids] = 0.0

    def apply_actions(self) -> None:
        state = self._env.scene.read_plan
        if state is None:
            self._processed.zero_()
        else:
            view = state.body_tensor_view(self._entity)
            self._processed.copy_(view.pos_w[:, 1, 2:3])
        self._entity.data.write_ctrl(self._processed)


class _FeedbackTensorBodyAction(_TensorBodyAction):
    requires_substep_state_feedback = True

    def apply_actions(self) -> None:
        self._env.trace.append("action_apply")
        self._env.action_sim_steps.append(self._env._sim_step_counter)
        super().apply_actions()


@dataclass(kw_only=True)
class _FeedbackTensorBodyActionCfg(_TensorBodyActionCfg):
    def build(self, env) -> ActionTerm:
        return _FeedbackTensorBodyAction(self, env)


@dataclass(kw_only=True)
class _CommandCfg(CommandTermCfg):
    def build(self, env) -> CommandTerm:
        return _Command(self, env)


class _Command(CommandTerm):
    body_names = ("platform", "ball")
    entity_name = "robot"

    def __init__(self, cfg: _CommandCfg, env) -> None:
        super().__init__(cfg, env)
        self._command = torch.zeros((self.num_envs, 1), dtype=torch.float32)
        self.reset_masks: list[torch.Tensor] = []

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        return None

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        rng = self._env.rng
        assert rng is not None
        self.reset_masks.append(reset_mask.clone())
        samples = rng.uniform(0.0, 1.0, self._command.shape, dtype=torch.float32)
        self._command.copy_(torch.where(reset_mask[:, None], samples, self._command))

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        self.reset(torch.nonzero(reset_mask, as_tuple=False).flatten())

    def post_compute_reset(self) -> None:
        return None

    def _update_command(self) -> None:
        self._env.command_update_ids.append(None)


class _TensorBodyCommandCfg(_CommandCfg):
    def build(self, env) -> CommandTerm:
        return _TensorBodyCommand(self, env)


class _TensorBodyCommand(_Command):
    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return self.body_names


class _CommandBodyObservation:
    def __init__(self, cfg: ObservationTermCfg, env: _TestEnv) -> None:
        command = env.command_manager.get_term(cfg.params["command_name"])
        self.tensor_body_names = tuple(command.body_names)
        self.entity_name = command.entity_name

    def __call__(self, env: _TestEnv, **params: Any) -> torch.Tensor:
        del params
        plan = env.scene.read_plan
        if plan is None:
            return torch.zeros((env.num_envs, 1), dtype=torch.float32)
        view = plan.body_tensor_view(self.entity_name, self.tensor_body_names)
        return view.pos_w[:, 0, 0:1]


@dataclass(kw_only=True)
class _StateWritingCommandCfg(CommandTermCfg):
    def build(self, env) -> CommandTerm:
        return _StateWritingCommand(self, env)


class _StateWritingCommand(_Command):
    def reset(
        self, env_ids: torch.Tensor | None = None, *, publish_metrics: bool = True
    ) -> dict[str, float]:
        del publish_metrics
        reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self._device)
        if env_ids is None:
            reset_mask[:] = True
        else:
            reset_mask[env_ids] = True
        self._command.copy_(
            torch.where(
                reset_mask.reshape(-1, 1), torch.full_like(self._command, 0.75), self._command
            )
        )
        self._env.scene["robot"].write_joint_state_to_sim_mask(
            torch.full((self.num_envs, 1), 0.75, dtype=torch.float32),
            torch.full((self.num_envs, 1), -0.75, dtype=torch.float32),
            reset_mask=reset_mask,
        )
        return {}

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        self._command.copy_(
            torch.where(
                reset_mask.reshape(-1, 1),
                torch.full_like(self._command, 0.75),
                self._command,
            )
        )

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        self._env.scene["robot"].write_joint_state_to_sim_mask(
            torch.full((self.num_envs, 1), 0.75, dtype=torch.float32),
            torch.full((self.num_envs, 1), -0.75, dtype=torch.float32),
            reset_mask=reset_mask,
        )


class _TensorStateWritingCommandCfg(CommandTermCfg):
    def build(self, env) -> CommandTerm:
        return _TensorStateWritingCommand(self, env)


class _TensorStateWritingCommand(_Command):
    def reset(
        self, env_ids: torch.Tensor | None = None, *, publish_metrics: bool = True
    ) -> dict[str, float]:
        del publish_metrics
        reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self._device)
        if env_ids is None:
            reset_mask[:] = True
        else:
            reset_mask[env_ids] = True
        self._command.copy_(
            torch.where(
                reset_mask.reshape(-1, 1), torch.full_like(self._command, 0.75), self._command
            )
        )
        self._env.scene["robot"].write_joint_state_to_sim_mask(
            torch.full((self.num_envs, 1), 0.75, dtype=torch.float32, device=self._device),
            torch.full((self.num_envs, 1), -0.75, dtype=torch.float32, device=self._device),
            reset_mask=reset_mask,
        )
        return {}

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        self._command.copy_(
            torch.where(
                reset_mask.reshape(-1, 1),
                torch.full_like(self._command, 0.75),
                self._command,
            )
        )

    def __init__(self, cfg: _TensorStateWritingCommandCfg, env) -> None:
        super().__init__(cfg, env)
        self._command = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self._device)

    @property
    def command(self) -> torch.Tensor:
        if not isinstance(self._command, torch.Tensor):
            self._command = torch.zeros(
                (self.num_envs, 1), dtype=torch.float32, device=self._device
            )
        return self._command

    def _update_metrics(self, env_ids: torch.Tensor | None = None) -> None:
        return None

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._command[env_ids, 0] = 0.75
        reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self._device)
        reset_mask[env_ids] = True
        self._env.scene["robot"].write_joint_state_to_sim_mask(
            torch.full((self.num_envs, 1), 0.75, dtype=torch.float32, device=self._device),
            torch.full((self.num_envs, 1), -0.75, dtype=torch.float32, device=self._device),
            reset_mask=reset_mask,
        )

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        return None


class _AliasedSensorCommandCfg(CommandTermCfg):
    def build(self, env) -> CommandTerm:
        return _AliasedSensorCommand(self, env)


class _AliasedSensorCommand(CommandTerm):
    tensor_sensor_names = ("pelvis_local_linvel", "torso_gyro")
    packed_sensor_aliases = {
        "pelvis_local_linvel": ("pelvis_local_linvel", "local_linvel"),
        "torso_gyro": ("torso_gyro", "gyro"),
    }

    def __init__(self, cfg: CommandTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._command = torch.zeros((self.num_envs, 2), dtype=torch.float32)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        return None

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        samples = torch.zeros_like(self._command)
        samples[:, 0] = 0.5
        samples[:, 1] = -0.25
        self._command.copy_(torch.where(reset_mask[:, None], samples, self._command))

    def _update_command(self) -> None:
        return None

    def _metric_velocities(self) -> tuple[torch.Tensor, torch.Tensor]:
        read_plan = self._env.scene.read_plan
        packed = read_plan.sensor_names.get("robot", ()) if read_plan else ()
        if len(packed) == 2:
            entity = self._env.scene["robot"]
            views = read_plan.sensor_tensor_views(entity, packed).values
            return views[packed[0]], views[packed[1]]
        return torch.zeros(self.num_envs, 3), torch.zeros(self.num_envs, 3)


class _Recorder(RecorderTerm):
    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        self._env.trace.append(("pre_reset", env_ids.detach().cpu().tolist()))

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        self._env.trace.append(("post_reset", env_ids.detach().cpu().tolist()))

    def record_post_step(self) -> None:
        self._env.trace.append("post_step")

    def close(self) -> None:
        self._env.trace.append("recorder_close")


class _TestEnv(ManagerBasedRlEnv):
    def __init__(self, cfg: ManagerBasedRlEnvCfg, backend: SimBackend, num_envs: int) -> None:
        self.trace: list[Any] = []
        self.command_update_ids: list[np.ndarray | None] = []
        self.action_sim_steps: list[int] = []
        self.action_input_types: list[type] = []
        super().__init__(cfg, backend, num_envs)


class _NamedSensorTensorObservation:
    tensor_sensor_names = ("track_pos_w_ball",)

    def __init__(self, cfg: ObservationTermCfg, env: _TestEnv) -> None:
        del cfg
        self._env = env

    def __call__(self, env: _TestEnv) -> torch.Tensor:
        assert env is self._env
        plan = env.scene.read_plan
        if plan is None:
            # Manager construction probes the term shape before the cold-path
            # read plan exists. The cold probe mirrors one packed sensor row;
            # all hot-path calls below require the compiled plan.
            backend = cast(_ScenePlanBackend, env._backend)
            return backend.sensors["track_pos_w_ball"].clone()
        entity = env.scene["robot"]
        return plan.sensor_tensor_views(entity, self.tensor_sensor_names).values[
            self.tensor_sensor_names[0]
        ]


def _policy_obs(env: _TestEnv) -> np.ndarray:
    return torch.stack(
        (
            env.episode_length_buf.to(torch.float32),
            env.action_manager.action[:, 0],
        ),
        dim=1,
    )


def _critic_obs(env: _TestEnv) -> torch.Tensor:
    return env.episode_length_buf[:, None].to(torch.float32)


def _tensor_runtime_policy_obs(env: _TestEnv) -> torch.Tensor:
    return torch.column_stack(
        (
            env.episode_length_buf.to(dtype=torch.float32, device=env.device),
            env.action_manager.action[:, 0],
        )
    )


def _tensor_runtime_critic_obs(env: _TestEnv) -> torch.Tensor:
    return env.episode_length_buf[:, None].to(dtype=torch.float32, device=env.device)


def _reset_joint_state_tensor(
    env: _TestEnv, env_ids: torch.Tensor, position: float, velocity: float
) -> None:
    count = env_ids.numel()
    env.scene["robot"].write_joint_state_tensor_to_sim(
        torch.full((count, 1), position, dtype=torch.float32, device=env.device),
        torch.full((count, 1), velocity, dtype=torch.float32, device=env.device),
        env_ids=env_ids,
    )


def _reset_joint_state_full_mask_write(
    env: _TestEnv, env_ids: torch.Tensor, position: float, velocity: float
) -> None:
    env.scene["robot"].write_joint_state_to_sim_mask(
        torch.full((env.num_envs, 1), position, dtype=torch.float32, device=env.device),
        torch.full((env.num_envs, 1), velocity, dtype=torch.float32, device=env.device),
        reset_mask=env.event_term_mask_buffer.scatter(env_ids),
    )


def _episode_step_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.episode_length_buf[:, None].to(torch.float32)


def _reward(env: _TestEnv) -> np.ndarray:
    return env.action_manager.action[:, 0].clone()


_BODY_PAIR_CONTACT_NAMES = ("gripper_object", "wrist_object")


def _body_pair_contact_reward(env: _TestEnv) -> torch.Tensor:
    plan = env.scene.read_plan
    assert plan is not None
    view = plan.body_pair_contact_view("robot", _BODY_PAIR_CONTACT_NAMES)
    return view.force_w[:, :, 2].sum(dim=1)


def _body_pair_contact_term_reward(
    env: _TestEnv,
    entity_name: str = "robot",
) -> torch.Tensor:
    del entity_name
    return _body_pair_contact_reward(env)


_body_pair_contact_term_reward.tensor_body_pair_contact_names = _BODY_PAIR_CONTACT_NAMES


def _body_pair_contact_observation(env: _TestEnv, entity_name: str = "robot") -> torch.Tensor:
    del entity_name
    if env.scene.read_plan is None:
        return torch.zeros((env.num_envs, 1), dtype=torch.float32, device=env.device)
    return _body_pair_contact_reward(env)[:, None]


_body_pair_contact_observation.tensor_body_pair_contact_names = _BODY_PAIR_CONTACT_NAMES


def _joint_state_obs(env: _TestEnv) -> torch.Tensor:
    read_plan = env.scene.read_plan
    if read_plan is not None and read_plan.ready:
        return read_plan.joint_tensor_view("robot").joint_pos
    return env.scene["robot"].data.default_joint_pos(env.device).expand(env.num_envs, -1)


_joint_state_obs.tensor_sensor_names = ()


def _joint_state_reward(env: _TestEnv) -> torch.Tensor:
    return _joint_state_obs(env)[:, 0]


def _joint_state_termination(env: _TestEnv) -> torch.Tensor:
    return _joint_state_obs(env)[:, 0] > 100.0


def _mutate_joint_state_step_event(env: _TestEnv, env_ids: np.ndarray | None) -> None:
    assert env_ids is None
    backend = cast(_StateBackend, env._backend)
    backend.dof_pos += 10.0
    backend.qpos[:, 3] = torch.from_numpy(backend.dof_pos[:, 0].copy()).to(backend.qpos.device)


def _mutate_backend_tensor_state(env: _TestEnv, env_ids: np.ndarray | None) -> None:
    assert env_ids is None
    backend = cast(_ScenePlanBackend, env._backend)
    backend.sensors["track_pos_w_ball"].add_(10.0)


def _failure(env: _TestEnv) -> np.ndarray:
    return env.action_manager.action[:, 0] > 0.8


def _time_out(env: _TestEnv) -> np.ndarray:
    return env.episode_length_buf >= 2


def _metric(env: _TestEnv) -> np.ndarray:
    return env.episode_length_buf.to(torch.float32)


def _curriculum(env: _TestEnv, env_ids: np.ndarray | slice) -> float:
    del env
    return float(len(env_ids)) if isinstance(env_ids, np.ndarray) else 0.0


def _curriculum_scoped(env: _TestEnv, env_ids: torch.Tensor) -> float:
    del env
    return float(env_ids.numel())


setattr(_curriculum, "reset_scoped", _curriculum_scoped)


def _event(env: _TestEnv, env_ids: np.ndarray | None) -> None:
    rendered_ids = None if env_ids is None else env_ids.tolist()
    env.trace.append(("event", rendered_ids))


def _startup_event(env: _TestEnv, env_ids: np.ndarray | None) -> None:
    assert env_ids is None
    backend = cast(_FakeBackend, env._backend)
    backend.lifecycle.append("startup")


def _observe_uncommitted_reset(env: _TestEnv, env_ids: torch.Tensor) -> None:
    del env_ids
    backend = cast(_ResetBackend, env._backend)
    env.trace.append(("commit_count_during_event", len(backend.set_state_calls)))


def _write_reset_joint_state(env: _TestEnv, env_ids: torch.Tensor) -> None:
    env.scene["robot"].write_joint_state_to_sim_mask(
        torch.full((env.num_envs, 1), 0.25, dtype=torch.float32),
        torch.full((env.num_envs, 1), -0.5, dtype=torch.float32),
        reset_mask=env.event_term_mask_buffer.scatter(env_ids),
    )


def _make_cfg(
    *,
    sim_substeps: int = 2,
    finite_horizon: bool = False,
    auto_reset: bool = True,
    metrics: dict[str, MetricsTermCfg | None] | None = None,
    observations: dict[str, ObservationGroupCfg | None] | None = None,
    actions: dict[str, ActionTermCfg | None] | None = None,
    include_optional_managers: bool = True,
    rewards: dict[str, RewardTermCfg | None] | None = None,
) -> ManagerBasedRlEnvCfg:
    if observations is None:
        observations = {
            "actor": ObservationGroupCfg(terms={"policy": ObservationTermCfg(func=_policy_obs)}),
            "value": ObservationGroupCfg(terms={"critic": ObservationTermCfg(func=_critic_obs)}),
        }
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            model_file="fake.xml",
            entities={"robot": EntityCfg(actuator_names=("motor",))},
        ),
        sim_dt=0.01,
        ctrl_dt=0.01 * sim_substeps,
        max_episode_seconds=1.0,
        seed=7,
        # This file exercises the eager selected-row lifecycle on a fake
        # CPU backend; pin the opt-in public graph switch off.
        autoreset_cuda_graph=False,
        observations=observations,
        actions={"drive": _DriveCfg(entity_name="robot")} if actions is None else actions,
        rewards={"track": RewardTermCfg(func=_reward, weight=1.0)} if rewards is None else rewards,
        terminations={
            "failure": TerminationTermCfg(func=_failure),
            "time_out": TerminationTermCfg(func=_time_out, time_out=True),
        },
        events={"reset": EventTermCfg(func=_event, mode="reset")},
        metrics={} if metrics is None else metrics,
        policy_observation_group="actor",
        critic_observation_group="value",
        is_finite_horizon=finite_horizon,
        auto_reset=auto_reset,
    )
    if include_optional_managers:
        cfg.commands = {"target": _CommandCfg(resampling_time_range=(1.0, 1.0))}
        cfg.curriculum = {"difficulty": CurriculumTermCfg(func=_curriculum)}
        cfg.recorders = {"trace": RecorderTermCfg(func=_Recorder)}
    return cfg


def _make_env(
    cfg: ManagerBasedRlEnvCfg | None = None,
    *,
    num_envs: int = 2,
    reject_pre_step: bool = False,
    reject_materialize: bool = False,
) -> tuple[_TestEnv, _FakeBackend]:
    backend = _FakeBackend(
        num_envs,
        reject_pre_step=reject_pre_step,
        reject_materialize=reject_materialize,
    )
    env = _TestEnv(
        cfg or _make_cfg(),
        cast(SimBackend, backend),
        num_envs,
    )
    return env, backend


def _make_tensor_runtime_env(
    backend: _FakeBackend,
) -> _TestEnv:
    cfg = _make_cfg()
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    return _TestEnv(cfg, cast(SimBackend, backend), 2)


def test_training_progress_restore_survives_next_step_and_rejects_invalid_state():
    env, _ = _make_env()
    env.reset()
    env.import_training_state({"version": 1, "step_counter": 700})
    assert env.common_step_counter == 700
    assert env._sim_step_counter == 700 * env.cfg.sim_substeps
    env.step(torch.zeros((env.num_envs, 1), dtype=torch.float32))
    assert env.step_counter == 701
    assert env.common_step_counter == 701
    assert env.export_training_state() == {"version": 1, "step_counter": 701}
    for invalid in (
        {"version": 1, "step_counter": -1},
        {"version": True, "step_counter": 4},
        {"version": 1, "step_counter": True},
        {"version": 2, "step_counter": 4},
        {"version": 1, "step_counter": 4, "extra": 0},
    ):
        with pytest.raises(ValueError):
            env.import_training_state(invalid)
        assert env.step_counter == env.common_step_counter == 701
    env.close()


def test_step_publishes_fixed_width_reward_components_for_tensor_collectors() -> None:
    env, _backend = _make_env()
    env.reset()
    state = env.step(torch.tensor([[0.25], [0.75]], dtype=torch.float32))

    assert env.algo_capabilities.reward_component_names == ("track",)
    assert "reward_components" in state.info
    assert "reward/track" not in state.info["log"]
    torch.testing.assert_close(
        state.info["reward_components"],
        torch.tensor([[0.25], [0.75]], dtype=torch.float32),
    )
    env.close()


@pytest.mark.parametrize("mode", ["strict", "deferred"])
def test_recovered_simulation_failure_resets_manager_and_reward_components(
    monkeypatch, mode
) -> None:
    monkeypatch.setattr(_FakeBackend, "publishes_simulation_errors", True, raising=False)

    def reward(env):
        value = _reward(env).clone()
        value[0] = float("nan")
        return value

    cfg = _make_cfg(
        metrics={"length": MetricsTermCfg(func=_metric, reduce="last")},
        rewards={"track": RewardTermCfg(func=reward, weight=1.0)},
    )
    cfg.finite_validation_mode = mode
    cfg.terminations["time_out"] = TerminationTermCfg(func=mdp.time_out, time_out=True)
    env, backend = _make_env(cfg)
    env.reset()
    env.set_episode_length_buf(torch.tensor([env.max_episode_length - 1, 0]))
    step = backend.step_tensor

    def recover(ctrl, nsteps):
        step(ctrl, nsteps)
        return {
            "simulation_error": torch.tensor([32, 0], dtype=torch.int32),
            "failed_frame": torch.tensor([1, 0], dtype=torch.int32),
        }

    monkeypatch.setattr(backend, "step_tensor", recover)
    state = env.step(torch.tensor([[0.25], [0.75]]))
    assert state.terminated.tolist() == [True, False]
    assert state.info["steps"].tolist() == [0, 1]
    assert state.reward[0] == 0 and state.reward[1] > 0
    assert state.info["reward_components"].tolist() == [[0.0], [0.75]]
    assert state.info["simulation_error"].tolist() == [32, 0]
    assert not state.truncated.any()
    assert not env.termination_manager.time_outs.any()
    assert state.info["log"]["Episode_Termination/time_out"] == 0
    assert state.info["log"]["Episode_Termination/simulation_error"] == 1
    assert env.metrics_manager.step_values("length").tolist() == [0.0, 1.0]
    assert state.info["log"]["Episode_Metrics/length"] == 0.0
    codes = state.info["simulation_error"]
    env.reset(env_ids=torch.tensor([1]))
    assert env.state.info["simulation_error"].tolist() == [32, 0]
    _, reset_info = env.reset()
    assert not reset_info["log"].get("Episode_Termination/simulation_error", 0)
    assert not env.state.info["simulation_error"].any()
    assert not env.state.info["failed_frame"].any()
    assert codes.tolist() == [32, 0]
    env.close()


def test_recoverable_physics_rejects_incompatible_compiler(monkeypatch) -> None:
    monkeypatch.setattr(_FakeBackend, "publishes_simulation_errors", True, raising=False)
    cfg = _make_cfg()
    cfg.compile.mode = "inductor"
    with pytest.raises(NotImplementedError, match="env.compile.mode=eager"):
        _make_env(cfg)


def test_deferred_episode_metrics_flush_at_fixed_step_without_reset() -> None:
    cfg = _make_cfg(
        include_optional_managers=False,
        metrics={"length": MetricsTermCfg(func=_metric, reduce="mean")},
    )
    cfg.terminations = {"failure": TerminationTermCfg(func=_failure)}
    cfg.finite_validation_interval = 4
    env, _ = _make_env(cfg)
    env.reset()
    env.set_episode_length_buf(torch.zeros(env.num_envs, dtype=torch.int64))
    fail = torch.full((env.num_envs, 1), 0.9, dtype=torch.float32)
    continue_episode = torch.zeros_like(fail)
    try:
        first = env.step(fail)
        assert "Episode_Metrics/length" not in first.info["log"]
        for _ in range(3):
            at_boundary = env.step(continue_episode)
        assert at_boundary.info["log"]["Episode_Metrics/length"] == pytest.approx(1.0)

        after_reset = env.step(fail)
        assert "Episode_Metrics/length" not in after_reset.info["log"]
        for _ in range(3):
            at_boundary = env.step(continue_episode)
        assert at_boundary.info["log"]["Episode_Metrics/length"] == pytest.approx(2.5)
    finally:
        env.close()


def test_packed_reset_validation_mode_follows_defer_finite_validation() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    env, _backend = _make_env(cfg)
    try:
        env._reset_state.declare_packed_reset_device(env.device)
        transaction = env._reset_state.packed_reset_transaction
        assert transaction is not None
        assert transaction.validation == "deferred"
        env._reset_state.set_finite_verdict_sink(None)
        assert transaction.validation == "strict"
    finally:
        env.close()

    eager_cfg = _make_cfg(include_optional_managers=False)
    eager_cfg.finite_validation_mode = "strict"
    eager_env, _ = _make_env(eager_cfg)
    try:
        eager_env._reset_state.declare_packed_reset_device(eager_env.device)
        transaction = eager_env._reset_state.packed_reset_transaction
        assert transaction is not None
        assert transaction.validation == "strict"
    finally:
        eager_env.close()


def test_packed_reset_deferred_verdict_raises_at_poll_boundary() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.finite_validation_interval = 4
    env, _backend = _make_env(cfg)
    try:
        env.reset()
        env.step(torch.tensor([[0.25], [0.75]], dtype=torch.float32))
        env._reset_state.declare_packed_reset_device(env.device)
        transaction = env._reset_state.packed_reset_transaction
        assert transaction is not None
        transaction.device_verdict[0] = True
        assert transaction.has_pending_verdict()
        with pytest.raises(ValueError, match="Packed reset validation failed"):
            env.poll_finite_validation(force=True)
        assert not transaction.has_pending_verdict()
        assert env.poll_finite_validation(force=True)
    finally:
        env.close()


def test_manager_env_satisfies_rl_runtime_contract() -> None:
    env, _backend = _make_env()
    _backend.get_play_capabilities = lambda: EnvPlayCapabilities(
        supports_physics_state_playback=False
    )
    try:
        env.init_state()
        assert isinstance(env, EnvProtocol)
        assert isinstance(env.algo_capabilities, EnvAlgoCapabilities)
        assert isinstance(env.play_capabilities, EnvPlayCapabilitiesProtocol)
        assert isinstance(env.state, EnvStateProtocol)
        assert set(env.state.obs) == set(env.obs_groups_spec)
        assert all(value.device == env.device for value in env.state.obs.values())
        assert isinstance(env.play_capabilities.supports_physics_state_playback, bool)
        assert env.cfg.max_episode_seconds > 0
        assert env.cfg.ctrl_dt > 0

        values = torch.tensor([1, 2], dtype=torch.int64, device=env.device)
        env.set_episode_length_buf(values)
        torch.testing.assert_close(env.episode_length_buf, values)
        torch.testing.assert_close(env.state.info["steps"], values)
    finally:
        env.close()


def test_step_publishes_backend_completion_for_transition_consumers() -> None:
    env, _backend = _make_env()
    env.reset()
    state = env.step(torch.tensor([[0.25], [0.75]], dtype=torch.float32))

    assert state.info["completion"].operation == "step"
    env.close()


def test_step_replaces_previous_backend_completion() -> None:
    env, backend = _make_env()
    env.reset()
    first = env.step(torch.zeros((2, 1), dtype=torch.float32))
    second = env.step(torch.zeros((2, 1), dtype=torch.float32))

    assert first.info["completion"] is backend.completions[-1]
    assert second.info["completion"] is backend.completions[-1]
    env.close()


def test_terminal_step_keeps_the_step_completion_receipt() -> None:
    cfg = _make_cfg()
    cfg.scene.entities["robot"] = replace(cfg.scene.entities["robot"], joint_names=("joint",))
    cfg.events = {"reset": EventTermCfg(func=_write_reset_joint_state, mode="reset")}
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    env.init_state()
    env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))

    state = env.step(torch.tensor([[1.0], [0.0]], dtype=torch.float32))

    assert bool(state.terminated[0])
    # Reset operations emit no receipt; the transition receipt stays the
    # step-only async completion published by the backend for this step.
    assert state.info["completion"] is backend.completions[-1]
    assert state.info["completion"].operation == "step"
    env.close()


def test_backend_step_receipt_is_available_before_update_state() -> None:
    env, backend = _make_env(_make_cfg(include_optional_managers=False))
    env.init_state()
    observed: list[object] = []
    original_update_state = env.update_state

    def update_state_with_pending_receipt(state):
        observed.append(env._pending_backend_step_completion)
        return original_update_state(state)

    env.update_state = update_state_with_pending_receipt
    state = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))

    assert observed == [backend.completions[-1]]
    assert env._pending_backend_step_completion is None
    assert state.info["completion"] is backend.completions[-1]
    env.close()


def test_invalid_backend_step_receipt_fails_before_update_state() -> None:
    env, backend = _make_env(_make_cfg(include_optional_managers=False))
    backend.completions.append("not-a-token")
    env.init_state()

    with pytest.raises(TypeError, match="backend completion"):
        env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
    assert env._pending_backend_step_completion is None
    assert "completion" not in env._state.info
    env.close()


def test_backend_reset_commit_publishes_no_completion_receipt() -> None:
    env, backend = _make_env()
    env.reset()

    result = backend.set_state_tensor_mask(torch.tensor([False, True]), backend.qpos, backend.qvel)
    assert result is not None
    assert result.get("completion") is None
    assert backend.completions == []
    env.close()


def test_step_publishes_non_aliased_public_output_carriers() -> None:
    env, _backend = _make_env()
    env.init_state()
    first = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
    terminated_ptr = first.terminated.data_ptr()
    truncated_ptr = first.truncated.data_ptr()

    second = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))

    assert second.terminated.data_ptr() != terminated_ptr
    assert second.truncated.data_ptr() != truncated_ptr
    env.close()


def test_no_done_explicit_reset_skips_pre_reset_recorder_in_eager_mode() -> None:
    cfg = _make_cfg(auto_reset=True)
    cfg.max_episode_seconds = 10.0
    cfg.terminations["time_out"] = None
    cfg.recorders = {"trace": RecorderTermCfg(func=_Recorder)}
    env, _backend = _make_env(cfg)
    env.init_state()
    env._has_transition = True
    obs, _info = env.reset(torch.empty(0, dtype=torch.int64, device=env.device))

    assert obs["obs"].shape == (2, 2)
    assert env.reset_buf.tolist() == [False, False]
    assert ("pre_reset", []) not in env.trace
    env.close()


def test_manager_public_inputs_and_episode_counters_are_tensor_first() -> None:
    env, _ = _make_env()
    env.reset()
    assert env.state is not None

    with pytest.raises(TypeError, match="torch.Tensor"):
        env.step(np.zeros((env.num_envs, 1), dtype=np.float32))
    with pytest.raises(TypeError, match="env_ids"):
        env.reset(env_ids=np.array([0], dtype=np.int32))  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="env_ids"):
        env.reset(torch.tensor([0, env.num_envs], dtype=torch.int64))

    values = torch.tensor([2, 3], dtype=torch.int64)
    env.set_episode_length_buf(values)
    torch.testing.assert_close(env.state.info["steps"], values)
    torch.testing.assert_close(env.episode_length_buf, values)
    env.close()


@pytest.mark.parametrize(
    ("collector_tensor_device", "expected_device"),
    [
        (None, torch.device("cpu")),
        ("cpu", torch.device("cpu")),
    ],
)
def test_backend_capability_defaults_host_bridge_manager_carriers_to_cpu(
    collector_tensor_device: str | None,
    expected_device: torch.device,
) -> None:
    cfg = _make_cfg()
    cfg.collector_tensor_device = collector_tensor_device

    env, backend = _make_env(cfg)

    assert env.device == torch.device("cpu")
    assert backend.lifecycle[-1] == "materialize"
    assert env._tensor_runtime_bound is True
    env.reset()
    assert all(value.device == env.device for value in env.obs_buf.values())
    env.close()


def test_host_bridge_ignores_accelerator_availability_without_explicit_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not bool(torch.cuda._is_compiled()):
        pytest.skip("fake CUDA visibility requires a Torch CUDA/ROCm build")
    original_is_available = torch.cuda.is_available
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    try:
        cfg = _make_cfg()
        env, _ = _make_env(cfg)
    finally:
        monkeypatch.setattr(torch.cuda, "is_available", original_is_available)
        env.close()

    assert env.device == torch.device("cpu")


def test_collector_tensor_device_rejects_non_tensor_device_and_invalid_syntax() -> None:
    for value, error in (("mps", ValueError), (12, TypeError), ("", TypeError)):
        cfg = _make_cfg()
        cfg.collector_tensor_device = value
        with pytest.raises(error):
            cfg.validate()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mujoco_host_bridge_packed_reset_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    pytest.importorskip("unisim.backend.mujoco.backend")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU host bridge requires CUDA or ROCm PyTorch")
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = tmp_path / "model.xml"
    model.write_text(
        "<mujoco><option gravity='0 0 0'/><worldbody><body name='base'>"
        "<freejoint/><geom type='box' size='0.1 0.1 0.1' contype='0' conaffinity='0'/>"
        "<body name='arm' pos='0 0 0.2'><joint name='joint' axis='0 0 1'/>"
        "<geom type='box' size='0.1 0.1 0.1' contype='0' conaffinity='0'/>"
        "</body></body></worldbody><actuator><motor name='motor' joint='joint' "
        "ctrlrange='-1 1'/></actuator></mujoco>"
    )
    scene = SceneCfg(
        model_file=str(model),
        entities={
            "robot": EntityCfg(
                root_body_name="base", joint_names=("joint",), actuator_names=("motor",)
            )
        },
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        max_episode_seconds=0.04,
        # Host-bridge MuJoCo observation test on the eager selected-row path.
        autoreset_cuda_graph=False,
        observations={
            "actor": ObservationGroupCfg(
                terms={"joint": ObservationTermCfg(func=mdp.joint_pos_rel)}
            )
        },
        actions={"effort": mdp.JointEffortActionCfg(entity_name="robot", actuator_names=(".*",))},
        events={"default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="actor",
    )
    if device == "cuda":
        cfg.collector_tensor_device = device
    backend = create_backend(
        "mujoco", scene, 2, cfg.sim_dt, base_name="base", add_body_sensors=True
    )
    try:
        capabilities = backend.get_tensor_capabilities()
        assert capabilities.execution is TensorExecution.HOST_BRIDGE
        assert capabilities.packed_reset
        env = ManagerBasedRlEnv(cfg, backend, 2)
        state = env.init_state()
        assert state.obs["obs"].shape == (2, 1)
        assert state.obs["obs"].device == env.device
        assert all(torch.isfinite(values).all() for values in state.obs.values())
        env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
        obs, _ = env.reset(torch.tensor([1], dtype=torch.int64, device=env.device))
        assert obs["obs"].shape == (2, 1)
        assert all(torch.isfinite(values).all() for values in obs.values())
        env.close()
    finally:
        if "env" in locals():
            env.close()
        backend.close()


def test_mujoco_tensor_ray_observation_uses_public_rich_query_contract(
    tmp_path: Path,
) -> None:
    """Exercise the real MuJoCo/UniSim/uniray perception path end to end."""

    pytest.importorskip("uniray", reason="local uniray is required")
    pytest.importorskip("warp", reason="warp-lang is required by uniray")

    def build(pattern: mdp.RayPatternCfg):
        model = tmp_path / "ray-rich-query.xml"
        model.write_text(
            "<mujoco><worldbody><geom name='ground' type='plane' size='0 0 0.1'/>"
            "<body name='base' pos='0 0 1'><joint name='joint' axis='0 1 0'/>"
            "<geom name='robot_sphere' type='sphere' size='0.1'/>"
            "<site name='sensor' pos='0 0 0.2'/></body>"
            "</worldbody><actuator><motor name='motor' joint='joint' "
            "ctrlrange='-1 1'/></actuator></mujoco>"
        )
        scene = SceneCfg(
            model_file=str(model),
            entities={
                "robot": EntityCfg(
                    root_body_name="base",
                    body_names=("base",),
                    joint_names=("joint",),
                    actuator_names=("motor",),
                )
            },
        )
        cfg = ManagerBasedRlEnvCfg(
            scene=scene,
            sim_dt=0.01,
            ctrl_dt=0.02,
            max_episode_seconds=0.04,
            # Host-bridge ray-observation test on the eager selected-row path.
            autoreset_cuda_graph=False,
            observations={
                "actor": ObservationGroupCfg(
                    terms={
                        "rays": ObservationTermCfg(
                            func=mdp.RayScan, params={"ray_pattern": pattern}
                        )
                    }
                )
            },
            actions={
                "effort": mdp.JointEffortActionCfg(entity_name="robot", actuator_names=(".*",))
            },
            events={"default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
            rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
            terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
            policy_observation_group="actor",
        )
        backend = create_backend(
            "mujoco", scene, 2, cfg.sim_dt, base_name="base", add_body_sensors=True
        )
        return ManagerBasedRlEnv(cfg, backend, 2), backend

    def ray_pattern(**kwargs):
        values = {
            "entity_name": "robot",
            "attachment_body_name": "base",
            "pattern": mdp.RayRingPatternCfg(
                num_rays=2,
                start=0.0,
                stop=0.0,
                pitch=-0.5 * 3.141592653589793,
            ),
            "max_distance": 3.0,
            "sensor_offset": (0.0, 0.0, 0.2),
            "include_normal": True,
            "sync_geometry": True,
        }
        values.update(kwargs)
        return mdp.RayPatternCfg(**values)

    near_env, near_backend = build(ray_pattern())
    valid_env, valid_backend = build(ray_pattern(min_distance=0.15, excluded_body_names=("base",)))
    try:
        near = near_env.init_state().obs["obs"].reshape(2, -1, 4)
        valid = valid_env.init_state().obs["obs"].reshape(2, -1, 4)
        torch.testing.assert_close(near[..., 0], torch.full((2, 2), 0.1), atol=2e-5, rtol=0.0)
        expected_normal = torch.tensor([0.0, 0.0, 1.0]).repeat(2, 2, 1)
        torch.testing.assert_close(near[..., 1:4], expected_normal, atol=2e-5, rtol=0.0)
        torch.testing.assert_close(valid[..., 0], torch.full((2, 2), 1.2), atol=2e-5, rtol=0.0)
        torch.testing.assert_close(valid[..., 1:4], expected_normal, atol=2e-5, rtol=0.0)

        site_env, site_backend = build(
            ray_pattern(
                attachment_body_name=None,
                attachment_site_name="sensor",
                sensor_offset=(0.0, 0.0, 0.0),
                sync_geometry=False,
            )
        )
        site = site_env.init_state().obs["obs"].reshape(2, -1, 4)
        torch.testing.assert_close(site[..., 0], torch.full((2, 2), 0.1), atol=2e-5, rtol=0.0)
    finally:
        site_env.close()
        site_backend.close()
        near_env.close()
        valid_env.close()
        near_backend.close()
        valid_backend.close()


# --------------------------------------------------------------------------
# Batch camera image observation (UniSim batch-render contract)
# --------------------------------------------------------------------------

_CAMERA_SIZE = (8, 6)  # width, height of the test camera

# A sphere on a high-gear slide joint under a fixed top-down camera.
_CAMERA_SCENE_XML = (
    "<mujoco><worldbody><geom name='ground' type='plane' size='0 0 0.1'/>"
    "<camera name='top' pos='0 0 2'/>"
    "<body name='base' pos='0 0 1'><joint name='joint' type='slide' axis='1 0 0'/>"
    "<geom name='robot_sphere' type='sphere' size='0.1'/></body>"
    "</worldbody><actuator><motor name='motor' joint='joint' gear='50' "
    "ctrlrange='-1 1'/></actuator></mujoco>"
)

# The same scene with a textured floor.
_TEXTURED_CAMERA_SCENE_XML = _CAMERA_SCENE_XML.replace(
    "<worldbody>",
    "<worldbody><geom name='floor' type='plane' size='1 1 0.1' pos='0 0 0.01' "
    "material='grid' contype='0' conaffinity='0'/>",
).replace(
    "<mujoco>",
    "<mujoco><asset><texture name='grid' type='2d' builtin='checker' "
    "rgb1='0.9 0.1 0.1' rgb2='0.1 0.9 0.1' width='64' height='64'/>"
    "<material name='grid' texture='grid' texrepeat='4 4'/></asset>",
)


def _camera_term(*, params: dict[str, Any] | None = None, **cfg_fields: Any) -> ObservationTermCfg:
    values: dict[str, Any] = {
        "camera": "top",
        "renderer": "fake",
        "width": _CAMERA_SIZE[0],
        "height": _CAMERA_SIZE[1],
    }
    values.update(params or {})
    return ObservationTermCfg(func=mdp.CameraImage, params=values, **cfg_fields)


def _build_camera_env(
    tmp_path: Path,
    *,
    policy_terms: dict[str, ObservationTermCfg],
    critic_terms: dict[str, ObservationTermCfg] | None = None,
    scene_xml: str = _CAMERA_SCENE_XML,
) -> tuple[ManagerBasedRlEnv, SimBackend]:
    """A sphere on a high-gear slide joint under a fixed top-down camera."""
    model = tmp_path / "camera-image.xml"
    model.write_text(scene_xml)
    scene = SceneCfg(
        model_file=str(model),
        entities={
            "robot": EntityCfg(
                root_body_name="base",
                body_names=("base",),
                joint_names=("joint",),
                actuator_names=("motor",),
            )
        },
    )
    groups = {"policy": ObservationGroupCfg(terms=policy_terms)}
    if critic_terms is not None:
        groups["critic"] = ObservationGroupCfg(terms=critic_terms)
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        # Long episodes: the random initial episode stagger must not time a
        # row out while a test follows its frames across steps.
        max_episode_seconds=60.0,
        # Host-bridge camera test on the eager selected-row path.
        autoreset_cuda_graph=False,
        observations=groups,
        actions={"effort": mdp.JointEffortActionCfg(entity_name="robot", actuator_names=(".*",))},
        events={"default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="policy",
        critic_observation_group="critic" if critic_terms is not None else None,
    )
    backend = create_backend(
        "mujoco", scene, 2, cfg.sim_dt, base_name="base", add_body_sensors=True
    )
    try:
        return ManagerBasedRlEnv(cfg, backend, 2), backend
    except BaseException:
        backend.close()
        raise


def _stacked_frames(frames: list[torch.Tensor]) -> torch.Tensor:
    """Stack flattened frames oldest first into ``(batch, frames, 6, 8, 3)``."""
    return torch.stack([frame.reshape(2, 6, 8, 3) for frame in frames], dim=1)


def _reference_frames(env: ManagerBasedRlEnv, backend: SimBackend, *, depth: bool) -> torch.Tensor:
    """Render the current read-plan pose with a fresh reference renderer."""
    import unisim

    scene = backend.get_render_scene_description()
    (camera,) = backend.get_render_cameras(("top",), width=_CAMERA_SIZE[0], height=_CAMERA_SIZE[1])
    renderer = unisim.create_batch_renderer(
        "fake",
        num_envs=env.num_envs,
        num_cameras=1,
        width=_CAMERA_SIZE[0],
        height=_CAMERA_SIZE[1],
    )
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((camera,))
    pose = env.scene.read_plan.ray_pose_view("robot", ("base",))
    renderer.update_pose_tensor(unisim.PoseTensorView(scene.body_names, pose.pos_w, pose.quat_w))
    try:
        rgbd = renderer.render_tensor().rgbd.float()
    finally:
        renderer.close()
    return rgbd[:, 0, :, :, : 4 if depth else 3]


def test_mujoco_camera_image_observation_publishes_flat_images(tmp_path: Path) -> None:
    env, backend = _build_camera_env(
        tmp_path,
        policy_terms={
            "joints": ObservationTermCfg(func=mdp.joint_pos_rel),
            "rgb": _camera_term(params={"depth": True}),
        },
    )
    try:
        assert env.obs_groups_spec == {"obs": 1 + 6 * 8 * 4}
        assert env.obs_image_spec == {
            "obs": (ImageTermLayout(name="rgb", offset=1, shape=(4, 6, 8)),)
        }
        assert env.observation_manager.group_image_layouts["policy"] == env.obs_image_spec["obs"]
        obs = env.init_state().obs["obs"]

        assert obs.shape == (2, 1 + 6 * 8 * 4)
        assert obs.dtype == torch.float32
        assert obs.device == env.device
        assert bool(torch.isfinite(obs).all())
        image = obs[:, 1:].reshape(2, 6, 8, 4)
        assert float(image[..., :3].min()) >= 0.0
        assert float(image[..., :3].max()) <= 1.0
        # The sphere top hangs 0.9 metres below the camera and the ground 2 metres.
        assert float(image[:, 3, 3:5, 3].max()) < 1.0
        torch.testing.assert_close(image[:, 0, 0, 3], torch.full((2,), 2.0), atol=2e-3, rtol=0.0)
        # The term publishes exactly the read-plan pose and copies the renderer output.
        torch.testing.assert_close(
            image, _reference_frames(env, backend, depth=True), atol=0, rtol=0
        )
    finally:
        env.close()
        backend.close()


@pytest.mark.parametrize("reset_render_max_envs", [None, 1], ids=["full-render", "reset-renderer"])
def test_mujoco_camera_image_observation_tracks_steps_and_partial_reset(
    tmp_path: Path, reset_render_max_envs: int | None
) -> None:
    """The autoreset re-renders its rows, through the whole batch or the reset renderer."""
    env, backend = _build_camera_env(
        tmp_path,
        policy_terms={"rgb": _camera_term(params={"reset_render_max_envs": reset_render_max_envs})},
    )
    try:
        if reset_render_max_envs is not None:
            assert (
                env.observation_manager.get_term_cfg("policy", "rgb").func._reset_renderer
                is not None
            )
        first = env.init_state().obs["obs"].clone()
        last = first
        for _ in range(12):
            last = env.step(torch.ones((2, 1), dtype=torch.float32)).obs["obs"]
            torch.testing.assert_close(
                last.reshape(2, 6, 8, 3),
                _reference_frames(env, backend, depth=False),
                atol=0,
                rtol=0,
            )
        # The slide moved the sphere: the image follows the pose across steps.
        assert not torch.equal(first, last)

        obs, _ = env.reset(torch.tensor([1], dtype=torch.int64))
        torch.testing.assert_close(
            obs["obs"].reshape(2, 6, 8, 3),
            _reference_frames(env, backend, depth=False),
            atol=0,
            rtol=0,
        )
        assert torch.equal(obs["obs"][0], last[0])
        torch.testing.assert_close(obs["obs"][1], first[1], atol=2e-3, rtol=0.0)
    finally:
        env.close()
        backend.close()


def test_mujoco_camera_image_history_stacks_frames_oldest_first(tmp_path: Path) -> None:
    env, backend = _build_camera_env(
        tmp_path,
        policy_terms={"stack": _camera_term(history_length=3)},
        critic_terms={"rgb": _camera_term()},
    )
    try:
        assert env.obs_groups_spec == {"obs": 3 * 6 * 8 * 3, "critic": 6 * 8 * 3}
        assert env.obs_image_spec == {
            "obs": (ImageTermLayout(name="stack", offset=0, shape=(3, 6, 8), history_length=3),),
            "critic": (ImageTermLayout(name="rgb", offset=0, shape=(3, 6, 8)),),
        }
        state = env.init_state()
        frames = [state.obs["critic"]]
        # A new row backfills its whole history with the first frame.
        history = [frames[0]] * 3
        torch.testing.assert_close(
            state.obs["obs"].reshape(2, 3, 6, 8, 3),
            _stacked_frames(history),
            atol=0,
            rtol=0,
        )
        for _ in range(4):
            state = env.step(torch.ones((2, 1), dtype=torch.float32))
            frames.append(state.obs["critic"])
            history = [*history[1:], frames[-1]]
            torch.testing.assert_close(
                state.obs["obs"].reshape(2, 3, 6, 8, 3),
                _stacked_frames(history),
                atol=0,
                rtol=0,
            )
        assert not torch.equal(frames[0], frames[-1])

        # A selected-row reset backfills the reset rows and keeps the others.
        before = state.obs["obs"].clone()
        obs, _ = env.reset(torch.tensor([1], dtype=torch.int64))
        stacked = obs["obs"].reshape(2, 3, 6, 8, 3)
        torch.testing.assert_close(
            stacked[1], obs["critic"][1].reshape(1, 6, 8, 3).expand(3, 6, 8, 3), atol=0, rtol=0
        )
        assert torch.equal(obs["obs"][0], before[0])
        assert torch.equal(obs["critic"][0], frames[-1][0])
    finally:
        env.close()
        backend.close()


def test_camera_image_term_materializes_from_owner_yaml_references(tmp_path: Path) -> None:
    """A task owner YAML declares the camera term by dotted name like any other term."""
    model = tmp_path / "camera-owner.xml"
    model.write_text(_CAMERA_SCENE_XML)
    override: dict[str, Any] = {
        "scene": {
            "model_file": str(model),
            "entities": {
                "robot": {
                    "root_body_name": "base",
                    "body_names": ["base"],
                    "joint_names": ["joint"],
                    "actuator_names": ["motor"],
                }
            },
        },
        "sim_dt": 0.01,
        "ctrl_dt": 0.02,
        "max_episode_seconds": 60.0,
        "autoreset_cuda_graph": False,
        "observations": {
            "policy": {
                "terms": {
                    "joints": {"func": "unilab.envs.mdp.joint_pos_rel"},
                    "rgb": {
                        "func": "unilab.envs.mdp.CameraImage",
                        "params": {
                            "camera": "top",
                            "renderer": "fake",
                            "width": _CAMERA_SIZE[0],
                            "height": _CAMERA_SIZE[1],
                            "depth": True,
                        },
                        "history_length": 2,
                    },
                }
            }
        },
        "actions": {
            "effort": {
                "_target_": "unilab.envs.mdp.JointEffortActionCfg",
                "entity_name": "robot",
                "actuator_names": [".*"],
            }
        },
        "events": {"default": {"func": "unilab.envs.mdp.reset_scene_to_default", "mode": "reset"}},
        "rewards": {"alive": {"func": "unilab.envs.mdp.is_alive", "weight": 1.0}},
        "terminations": {"time_out": {"func": "unilab.envs.mdp.time_out", "time_out": True}},
        "policy_observation_group": "policy",
    }
    cfg = ManagerBasedRlEnvCfg()
    apply_cfg_overrides(cfg, override)
    term_cfg = cfg.observations["policy"].terms["rgb"]
    assert isinstance(term_cfg.func, type(mdp.CameraImage))
    assert term_cfg.history_length == 2

    backend = create_backend(
        "mujoco", cfg.scene, 2, cfg.sim_dt, base_name="base", add_body_sensors=True
    )
    try:
        env = ManagerBasedRlEnv(cfg, backend, 2)
    except BaseException:
        backend.close()
        raise
    try:
        assert env.obs_groups_spec == {"obs": 1 + 2 * 6 * 8 * 4}
        assert env.obs_image_spec == {
            "obs": (ImageTermLayout(name="rgb", offset=1, shape=(4, 6, 8), history_length=2),)
        }
        obs = env.init_state().obs["obs"]
        assert obs.shape == (2, 1 + 2 * 6 * 8 * 4)
        assert float(obs[:, 1:].min()) >= 0.0
        assert float(obs[:, 1:].max()) <= 2.0
    finally:
        env.close()
        backend.close()


def test_mujoco_camera_image_fails_closed_on_textures_unless_flattened(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="textures='base_color'"):
        _build_camera_env(
            tmp_path,
            policy_terms={"rgb": _camera_term()},
            scene_xml=_TEXTURED_CAMERA_SCENE_XML,
        )

    env, backend = _build_camera_env(
        tmp_path,
        policy_terms={"rgb": _camera_term(params={"textures": "base_color"})},
        scene_xml=_TEXTURED_CAMERA_SCENE_XML,
    )
    try:
        image = env.init_state().obs["obs"].reshape(2, 6, 8, 3)
        assert float(image.min()) >= 0.0
        assert float(image.max()) <= 1.0
        # The texture is flattened to the material colour: the floor renders
        # white, brighter than the gray sphere at the centre of the view.
        assert float(image[:, 0, 0].min()) > float(image[:, 3, 3:5].max())
    finally:
        env.close()
        backend.close()


def test_mujoco_camera_image_observation_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="read-phase binding failed"):
        _build_camera_env(
            tmp_path, policy_terms={"rgb": _camera_term(params={"camera": "missing"})}
        )

    plugin = importlib.util.find_spec("uniraster")
    expected = NotImplementedError if plugin is not None else OptionalDependencyError
    with pytest.raises(expected, match="uniraster"):
        _build_camera_env(
            tmp_path, policy_terms={"rgb": _camera_term(params={"renderer": "uniraster"})}
        )


def test_full_scene_pose_terms_request_pose_only_entity_reads() -> None:
    class _Plain:
        pass

    class _PoseConsumer:
        reads_full_scene_pose = True

    class _NoBodies:
        @property
        def body_names(self) -> tuple[str, ...]:
            raise NotImplementedError

    terms = {
        "policy": ["plain", "ray", "camera", "consumer"],
        "critic": ["plain_critic"],
    }
    cfgs = {
        ("policy", "plain"): SimpleNamespace(func=_Plain()),
        ("policy", "ray"): SimpleNamespace(func=mdp.RayScan),
        ("policy", "camera"): SimpleNamespace(func=mdp.CameraImage),
        ("policy", "consumer"): SimpleNamespace(func=_PoseConsumer()),
        ("critic", "plain_critic"): SimpleNamespace(func=_Plain()),
    }
    env = SimpleNamespace(
        observation_manager=SimpleNamespace(
            active_terms=terms, get_term_cfg=lambda group, name: cfgs[(group, name)]
        ),
        scene=SimpleNamespace(
            entities={
                "ball": SimpleNamespace(body_names=()),
                "lid": _NoBodies(),
                "robot": SimpleNamespace(body_names=("base", "wrist")),
            }
        ),
    )

    specs = ManagerBasedRlEnv._observation_pose_read_specs(env)

    # Every perception term shares one pose-only request per entity with bodies.
    assert specs == [
        SceneTensorReadSpec(
            entity="robot", body_names=("base", "wrist"), body_fields=("pos_w", "quat_w")
        )
    ]


def _make_state_env(
    *,
    commands: dict[str, CommandTermCfg | None] | None = None,
    events: dict[str, EventTermCfg | None] | None = None,
    terminations: dict[str, TerminationTermCfg | None] | None = None,
) -> tuple[_TestEnv, _StateBackend]:
    cfg = _make_cfg(
        sim_substeps=1,
        observations={
            "actor": ObservationGroupCfg(
                terms={"joint": ObservationTermCfg(func=_joint_state_obs)}
            ),
            "value": ObservationGroupCfg(
                terms={"joint": ObservationTermCfg(func=_joint_state_obs)}
            ),
        },
        include_optional_managers=False,
    )
    cfg.scene.entities["robot"] = EntityCfg(
        joint_names=("joint",),
        actuator_names=("motor",),
    )
    cfg.scale_rewards_by_dt = False
    cfg.rewards = {"joint": RewardTermCfg(func=_joint_state_reward, weight=1.0)}
    cfg.terminations = (
        {"joint": TerminationTermCfg(func=_joint_state_termination)}
        if terminations is None
        else terminations
    )
    cfg.commands = {} if commands is None else commands
    cfg.events = {} if events is None else events
    backend = _StateBackend(2)
    return _TestEnv(cfg, cast(SimBackend, backend), 2), backend


def test_public_names_are_spelling_only_aliases() -> None:
    assert ManagerBasedRLEnv is ManagerBasedRlEnv
    assert ManagerBasedRLEnvCfg is ManagerBasedRlEnvCfg
    assert make_manager_based_rl_env is manager_env_module.make_manager_based_rl_env


@pytest.mark.parametrize("backend_type", ["mujoco", "mjwarp"])
def test_generic_factory_routes_only_public_backend_contract(
    monkeypatch: pytest.MonkeyPatch,
    backend_type: str,
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        actuator_names=("motor",),
    )
    cfg.scene.entities["payload"] = EntityCfg(root_body_name="box")
    backend = _FakeBackend(3)
    constructed: dict[str, Any] = {}

    def fake_create_backend(
        requested_backend: str,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        **kwargs: Any,
    ) -> SimBackend:
        constructed.update(
            backend_type=requested_backend,
            scene=scene,
            num_envs=num_envs,
            sim_dt=sim_dt,
            kwargs=kwargs,
        )
        return cast(SimBackend, backend)

    sentinel = object()

    def fake_make_env(
        received_cfg: ManagerBasedRlEnvCfg,
        received_backend: SimBackend,
        received_num_envs: int,
    ) -> Any:
        assert received_cfg is cfg
        assert received_backend is backend
        assert received_num_envs == 3
        return sentinel

    monkeypatch.setattr(manager_env_module, "create_backend", fake_create_backend)
    monkeypatch.setattr(manager_env_module, "ManagerBasedRlEnv", fake_make_env)

    result = make_manager_based_rl_env(cfg, num_envs=3, backend_type=backend_type)

    assert result is sentinel
    assert constructed["backend_type"] == backend_type
    assert constructed["scene"] is cfg.scene
    assert constructed["num_envs"] == 3
    assert constructed["sim_dt"] == cfg.sim_dt
    kwargs = constructed["kwargs"]
    assert kwargs["base_name"] == "base"
    assert kwargs["body_state_required"] is True
    assert kwargs["tracked_body_names"] == ("base", "box")
    assert "add_body_sensors" not in kwargs
    for key, value in env_backend_kwargs(cfg, backend_type).items():
        assert kwargs[key] == value


def test_selective_tracked_body_contract_preserves_order_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import unilab.base.backend_factory as backend_factory_module

    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        body_names=("wrist", "keypoint"),
        actuator_names=("motor",),
    )
    cfg.scene.entities["payload"] = EntityCfg(root_body_name="box", body_names=("box",))
    constructed: list[dict[str, Any]] = []

    def fake_create_backend(*args: Any, **kwargs: Any) -> SimBackend:
        constructed.append({"args": args, "kwargs": kwargs})
        return cast(SimBackend, _FakeBackend(1))

    monkeypatch.setattr(manager_env_module, "create_backend", fake_create_backend)
    monkeypatch.setattr(manager_env_module, "ManagerBasedRlEnv", lambda *_: object())
    # The selective-support contract is platform-independent; keep the genesis
    # request off the CUDA-only platform gate so CPU runners exercise it.
    monkeypatch.setattr(
        backend_factory_module,
        "_validate_cuda_only_backend_platform",
        lambda *_args: None,
    )

    make_manager_based_rl_env(cfg, num_envs=1, backend_type="mjwarp")
    assert constructed[-1]["kwargs"]["tracked_body_names"] == (
        "base",
        "wrist",
        "keypoint",
        "box",
    )

    cfg.scene.tracked_body_names = ("object", "base")
    make_manager_based_rl_env(cfg, num_envs=1, backend_type="mujoco")
    assert constructed[-1]["kwargs"]["tracked_body_names"] == ("object", "base")

    # EntityCfg-derived requests preserve the legacy full body-state behavior on
    # non-selective backends. Explicit SceneCfg selections remain fail-closed.
    explicit_selection = cfg.scene.tracked_body_names
    cfg.scene.tracked_body_names = None
    make_manager_based_rl_env(cfg, num_envs=1, backend_type="motrix")
    assert constructed[-1]["kwargs"]["tracked_body_names"] is None

    cfg.scene.tracked_body_names = explicit_selection
    with pytest.raises(TypeError, match="does not support selective tracked_body_names"):
        create_backend(
            "motrix",
            cfg.scene,
            1,
            cfg.sim_dt,
            cpu_ids=None,
            body_state_required=True,
            tracked_body_names=explicit_selection,
        )


def test_scene_tracked_body_names_are_validated_and_patterns_fall_back() -> None:
    with pytest.raises(TypeError, match="sequence of body names"):
        SceneCfg(model_file="scene.xml", tracked_body_names="base")
    with pytest.raises(ValueError, match="non-empty body names"):
        SceneCfg(model_file="scene.xml", tracked_body_names=())
    with pytest.raises(ValueError, match="unique"):
        SceneCfg(model_file="scene.xml", tracked_body_names=("base", "base"))

    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        body_names=(".*_link", "wrist"),
        actuator_names=("motor",),
    )
    assert manager_env_module._resolve_backend_entity_contract(cfg)[2] is None


@pytest.mark.parametrize(
    ("entities", "match"),
    [
        (
            {"robot": EntityCfg(actuator_names=("motor",))},
            "at least one scene entity with an explicit root_body_name",
        ),
        (
            {
                "payload": EntityCfg(root_body_name="box"),
                "tool": EntityCfg(root_body_name="tool"),
            },
            "conventional 'robot' root entity.*payload.*tool",
        ),
    ],
)
def test_generic_factory_rejects_missing_or_ambiguous_root_entity(
    monkeypatch: pytest.MonkeyPatch,
    entities: dict[str, EntityCfg],
    match: str,
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities = entities
    backend_constructed = False

    def reject_backend_construction(*args: Any, **kwargs: Any) -> SimBackend:
        nonlocal backend_constructed
        backend_constructed = True
        raise AssertionError("backend construction must not run")

    monkeypatch.setattr(manager_env_module, "create_backend", reject_backend_construction)

    with pytest.raises(ValueError, match=match):
        make_manager_based_rl_env(cfg, num_envs=2, backend_type="mujoco")
    assert not backend_constructed


@pytest.mark.parametrize(
    ("cfg_value", "num_envs", "backend_type", "error", "match"),
    [
        (object(), 2, "mujoco", TypeError, "expected ManagerBasedRlEnvCfg"),
        (None, 0, "mujoco", ValueError, "num_envs must be a positive integer"),
        (None, True, "mujoco", ValueError, "num_envs must be a positive integer"),
        (None, 2, "", ValueError, "backend_type must be a non-empty string"),
    ],
)
def test_generic_factory_rejects_invalid_public_arguments_before_backend(
    monkeypatch: pytest.MonkeyPatch,
    cfg_value: object | None,
    num_envs: int,
    backend_type: str,
    error: type[Exception],
    match: str,
) -> None:
    cfg = _make_cfg(include_optional_managers=False) if cfg_value is None else cfg_value
    backend_constructed = False

    def reject_backend_construction(*args: Any, **kwargs: Any) -> SimBackend:
        nonlocal backend_constructed
        backend_constructed = True
        raise AssertionError("backend construction must not run")

    monkeypatch.setattr(manager_env_module, "create_backend", reject_backend_construction)

    with pytest.raises(error, match=match):
        make_manager_based_rl_env(
            cast(ManagerBasedRlEnvCfg, cfg),
            num_envs=num_envs,
            backend_type=backend_type,
        )
    assert not backend_constructed


@pytest.mark.parametrize(
    ("entities", "error", "match"),
    [
        (
            cast(dict[str, EntityCfg], {1: EntityCfg(root_body_name="base")}),
            TypeError,
            "entity names must be non-empty strings",
        ),
        (
            cast(dict[str, EntityCfg], {"robot": object()}),
            TypeError,
            "scene entity 'robot' must be EntityCfg",
        ),
        (
            {"robot": EntityCfg(root_body_name="")},
            TypeError,
            "root_body_name must be a non-empty string",
        ),
    ],
)
def test_generic_factory_rejects_invalid_entity_contract_before_backend(
    monkeypatch: pytest.MonkeyPatch,
    entities: dict[str, EntityCfg],
    error: type[Exception],
    match: str,
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities = entities
    backend_constructed = False

    def reject_backend_construction(*args: Any, **kwargs: Any) -> SimBackend:
        nonlocal backend_constructed
        backend_constructed = True
        raise AssertionError("backend construction must not run")

    monkeypatch.setattr(manager_env_module, "create_backend", reject_backend_construction)

    with pytest.raises(error, match=match):
        make_manager_based_rl_env(cfg, num_envs=2, backend_type="mujoco")
    assert not backend_constructed


def test_generic_factory_preserves_backend_construction_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        actuator_names=("motor",),
    )

    def fail_backend_construction(*args: Any, **kwargs: Any) -> SimBackend:
        raise NotImplementedError("body-state capability is unavailable")

    monkeypatch.setattr(manager_env_module, "create_backend", fail_backend_construction)

    with pytest.raises(NotImplementedError, match="body-state capability is unavailable"):
        make_manager_based_rl_env(cfg, num_envs=2, backend_type="mjwarp")


@pytest.mark.parametrize("g1", [False, True])
def test_generic_factory_cleans_backend_when_env_construction_fails(
    monkeypatch: pytest.MonkeyPatch, g1: bool
) -> None:
    from unilab.tasks.locomotion.g1 import manager_terms

    module = manager_terms if g1 else manager_env_module
    factory = manager_terms.make_g1_walk_env if g1 else make_manager_based_rl_env
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        actuator_names=("motor",),
    )
    backend = _FakeBackend(2)
    closed = []
    monkeypatch.setattr(
        backend, "close", lambda: closed.append(backend.cleanup_calls), raising=False
    )

    monkeypatch.setattr(
        module,
        "create_backend",
        lambda *args, **kwargs: cast(SimBackend, backend),
    )

    def fail_env_construction(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("manager initialization failed")

    monkeypatch.setattr(
        module, "G1WalkManagerBasedEnv" if g1 else "ManagerBasedRlEnv", fail_env_construction
    )

    with pytest.raises(RuntimeError, match="manager initialization failed"):
        factory(cfg, num_envs=2, backend_type="mujoco")
    assert closed == [0]
    assert backend.cleanup_calls == 1


@pytest.mark.parametrize(
    ("mutate", "error", "match"),
    [
        (lambda cfg: setattr(cfg, "sim_dt", True), TypeError, "sim_dt must be a real"),
        (
            lambda cfg: setattr(cfg, "ctrl_dt", 0.015),
            ValueError,
            "integer multiple",
        ),
        (
            lambda cfg: setattr(cfg, "max_episode_seconds", None),
            ValueError,
            "max_episode_seconds",
        ),
        (lambda cfg: setattr(cfg, "scene", None), TypeError, "scene must be a SceneCfg"),
    ],
)
def test_manager_based_config_rejects_invalid_contracts(mutate, error, match: str) -> None:
    cfg = _make_cfg()
    mutate(cfg)
    with pytest.raises(error, match=match):
        cfg.validate()


def test_manager_construction_uses_pinned_order(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    names = (
        "EventManager",
        "CommandManager",
        "ActionManager",
        "ObservationManager",
        "TerminationManager",
        "RewardManager",
        "CurriculumManager",
        "MetricsManager",
        "RecorderManager",
    )
    cfg = _make_cfg(metrics={"progress": MetricsTermCfg(func=_metric)})
    for name in names:
        original = getattr(manager_env_module, name)

        def wrapped(*args, _name=name, _original=original, **kwargs):
            order.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(manager_env_module, name, wrapped)

    _make_env(cfg)
    assert order == list(names)


def test_backend_materializes_once_before_startup_and_runtime() -> None:
    cfg = _make_cfg()
    cfg.events = {
        "startup": EventTermCfg(func=_startup_event, mode="startup"),
        "reset": EventTermCfg(func=_event, mode="reset"),
    }
    env, backend = _make_env(cfg)

    assert backend.lifecycle == ["materialize", "startup"]
    assert backend.materialize_calls == 1


def test_startup_model_field_dr_commits_after_backend_materialization() -> None:
    cfg = _make_cfg()
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        body_names=("base",),
        joint_names=("joint",),
        actuator_names=("motor",),
    )
    cfg.observations = {
        "actor": ObservationGroupCfg(terms={"policy": ObservationTermCfg(func=_policy_obs)}),
        "value": ObservationGroupCfg(terms={"critic": ObservationTermCfg(func=_critic_obs)}),
    }
    cfg.events = {
        "reset_scene": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
        "body_mass": EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "mass_distribution_params": (1.5, 1.5),
                "operation": "scale",
                "recompute_inertia": False,
            },
        ),
        "body_com": EventTermCfg(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "com_range": {"x": (0.1, 0.1), "z": (-0.2, -0.2)},
            },
        ),
    }
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)

    assert backend.lifecycle == ["materialize"]
    assert len(backend.set_state_calls) == 1
    np.testing.assert_array_equal(backend.set_state_calls[0][0], np.arange(2))
    payload = backend.randomization_calls[0]
    assert payload is not None
    assert payload.body_mass is not None
    assert payload.body_ipos is not None
    np.testing.assert_allclose(payload.body_mass, [[15.0], [15.0]])
    np.testing.assert_allclose(payload.body_ipos, [[[0.1, 0.0, -0.2]]] * 2)

    env.init_state()
    assert backend.lifecycle == ["materialize"]
    assert len(backend.set_state_calls) == 2
    assert len(backend.randomization_calls) == 2
    assert backend.randomization_calls[-1] is None

    env.reset(torch.tensor([0], dtype=torch.int64))
    env.step(torch.zeros((2, 1), dtype=torch.float32))
    env.reset()

    assert backend.materialize_calls == 1


def test_backend_materialization_failure_has_lifecycle_context() -> None:
    with pytest.raises(
        RuntimeError,
        match="ManagerBasedRlEnv failed to materialize backend 'fake'.*pool construction failed",
    ):
        _make_env(reject_materialize=True)


@pytest.mark.parametrize(
    ("selector", "error"),
    [
        (1, TypeError),
        ("", ValueError),
    ],
)
def test_default_keyframe_selector_fails_at_env_initialization(
    selector: Any,
    error: type[Exception],
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.default_keyframe_name = selector
    backend = _KeyframeBackend(2)

    with pytest.raises(error, match="default_keyframe_name.*non-empty string or None"):
        _TestEnv(cfg, cast(SimBackend, backend), 2)

    assert backend.keyframe_qpos_calls == 0


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([0.0], TypeError, "must return np.ndarray"),
        (np.zeros((1, 1), dtype=np.float32), ValueError, "expected 1-D"),
        (np.zeros(1, dtype=np.int32), TypeError, "must be floating"),
        (np.array([np.nan], dtype=np.float32), ValueError, "NaN or Inf"),
    ],
)
def test_default_keyframe_qpos_contract_fails_at_env_initialization(
    value: Any,
    error: type[Exception],
    match: str,
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.default_keyframe_name = "home"
    backend = _KeyframeBackend(2, keyframe_qpos=value)

    with pytest.raises(error, match=f"default keyframe 'home'.*backend 'fake'.*{match}"):
        _TestEnv(cfg, cast(SimBackend, backend), 2)

    assert backend.keyframe_qpos_calls == 1


@pytest.mark.parametrize(
    ("failure", "error", "match"),
    [
        (
            NotImplementedError("named keyframes disabled"),
            NotImplementedError,
            "default keyframe 'home'.*backend 'fake'.*named keyframes disabled",
        ),
        (
            ValueError("keyframe missing"),
            ValueError,
            "resolve default keyframe 'home'.*backend 'fake'.*keyframe missing",
        ),
    ],
)
def test_default_keyframe_resolution_names_backend_and_keyframe(
    failure: Exception,
    error: type[Exception],
    match: str,
) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.default_keyframe_name = "home"
    backend = _KeyframeBackend(2, keyframe_error=failure)

    with pytest.raises(error, match=match):
        _TestEnv(cfg, cast(SimBackend, backend), 2)

    assert backend.keyframe_qpos_calls == 1


def test_named_keyframe_snapshot_is_shared_by_entity_and_reset_cold_path() -> None:
    source_qpos = np.array([0.0, 0.0, 0.3, 0.75], dtype=np.float64)
    backend = _KeyframeBackend(2, keyframe_qpos=source_qpos)
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.default_keyframe_name = "home"
    cfg.scene.entities["robot"] = EntityCfg(
        joint_names=("joint",),
        actuator_names=("motor",),
    )
    cfg.events = {
        "reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
    }

    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    selected_qpos = env._reset_state._selected_default_qpos

    assert backend.keyframe_qpos_calls == 1
    assert backend.default_qpos_calls == 0
    assert backend.joint_layout_calls == 1
    assert selected_qpos is not source_qpos
    assert selected_qpos is not None
    assert not selected_qpos.flags.writeable
    torch.testing.assert_close(
        env.scene["robot"].data.default_joint_pos(env.device), torch.full((2, 1), 0.75)
    )

    source_qpos[:] = 9.0
    env.reset()
    env.reset(torch.tensor([1], dtype=torch.int64))

    assert backend.keyframe_qpos_calls == 1
    assert backend.default_qpos_calls == 0
    assert backend.joint_layout_calls == 1
    assert len(backend.set_state_calls) == 2
    np.testing.assert_allclose(
        backend.set_state_calls[0][1],
        [[0.0, 0.0, 0.3, 0.75], [0.0, 0.0, 0.3, 0.75]],
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        backend.set_state_calls[1][1],
        [[0.0, 0.0, 0.3, 0.75]],
        rtol=0,
        atol=1e-7,
    )


def test_real_mujoco_backend_runs_packed_reset_lifecycle() -> None:
    pytest.importorskip(
        "unisim.backend.mujoco.backend",
        reason="unisim-core MuJoCo adapter (mjbatch build) not available",
    )
    scene = SceneCfg(
        model_file=str(ASSETS_ROOT_PATH / "robots" / "go2" / "scene_flat.xml"),
        entities={"robot": EntityCfg(root_body_name="base")},
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        max_episode_seconds=1.0,
        # Real-backend packed-reset test on the eager selected-row path.
        autoreset_cuda_graph=False,
        observations={
            "actor": ObservationGroupCfg(
                terms={"state": ObservationTermCfg(func=_episode_step_observation)}
            )
        },
        actions={},
        events={"reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="actor",
    )
    env = make_manager_based_rl_env(cfg, num_envs=2, backend_type="mujoco")
    try:
        state = env.init_state()
        assert state.obs["obs"].shape == (2, 1)
        assert torch.isfinite(state.obs["obs"]).all()
        stepped = env.step(torch.empty((2, 0), dtype=torch.float32, device=env.device))
        assert torch.isfinite(stepped.obs["obs"]).all()
        assert torch.isfinite(stepped.reward).all()
        obs, _ = env.reset(torch.tensor([0], dtype=torch.int64))
        assert obs["obs"].shape == (2, 1)
        assert torch.isfinite(obs["obs"]).all()
    finally:
        env.close()


@pytest.mark.parametrize(
    ("default_keyframe_name", "expected_root_z", "expected_joint_pos"),
    [
        (None, 0.445, np.zeros(12, dtype=np.float32)),
        (
            "home",
            0.3,
            np.array(
                [0.0, 0.8, -1.5, 0.0, 0.8, -1.5, 0.0, 1.0, -1.5, 0.0, 1.0, -1.5],
                dtype=np.float32,
            ),
        ),
    ],
)
def test_real_mujoco_default_state_applies_keyframe_baseline(
    default_keyframe_name: str | None,
    expected_root_z: float,
    expected_joint_pos: np.ndarray,
) -> None:
    pytest.importorskip(
        "unisim.backend.mujoco.backend",
        reason="unisim-core MuJoCo adapter (mjbatch build) not available",
    )
    joint_names = (
        "FL_hip_joint",
        "FL_thigh_joint",
        "FL_calf_joint",
        "FR_hip_joint",
        "FR_thigh_joint",
        "FR_calf_joint",
        "RL_hip_joint",
        "RL_thigh_joint",
        "RL_calf_joint",
        "RR_hip_joint",
        "RR_thigh_joint",
        "RR_calf_joint",
    )
    scene = SceneCfg(
        model_file=str(ASSETS_ROOT_PATH / "robots" / "go2" / "scene_flat.xml"),
        entities={
            "robot": EntityCfg(
                root_body_name="base",
                joint_names=joint_names,
            )
        },
        default_keyframe_name=default_keyframe_name,
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        max_episode_seconds=1.0,
        # Host-state playback test on the eager selected-row path.
        autoreset_cuda_graph=False,
        observations={
            "actor": ObservationGroupCfg(
                terms={"state": ObservationTermCfg(func=_episode_step_observation)}
            )
        },
        actions={},
        events={"reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="actor",
    )
    backend = create_backend(
        "mujoco",
        scene,
        2,
        cfg.sim_dt,
        base_name="base",
        add_body_sensors=True,
        **env_backend_kwargs(cfg),
    )
    try:
        env = ManagerBasedRlEnv(cfg, backend, 2)
        robot = env.scene["robot"]
        torch.testing.assert_close(
            robot.data.default_root_state(env.device)[:, 2],
            torch.full((2,), expected_root_z, dtype=torch.float32),
        )
        expected_batch = np.broadcast_to(expected_joint_pos, (2, expected_joint_pos.size))
        torch.testing.assert_close(
            robot.data.default_joint_pos(env.device),
            torch.as_tensor(expected_batch),
        )

        env.init_state()
        env.reset()
        qpos = backend.get_state_views(("qpos",))["qpos"]
        joint_indices = backend.get_joint_state_qpos_indices(joint_names)
        np.testing.assert_allclose(
            qpos[:, 2].cpu().numpy(),
            np.full(2, expected_root_z),
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            qpos[:, joint_indices].cpu().numpy(),
            np.tile(expected_joint_pos, (2, 1)),
            rtol=0,
            atol=1e-6,
        )
        env.close()
    finally:
        env.close()
        backend.close()


def test_torch_env_owns_substeps_autoreset_and_final_observation() -> None:
    env, backend = _make_env()
    assert isinstance(env, TorchEnv)
    initial_obs, initial_info = env.reset()
    assert env.state is not None
    assert isinstance(env.state, TorchEnvState)
    initial = env.state
    assert all(isinstance(value, torch.Tensor) for value in initial.obs.values())

    assert initial_obs["obs"].shape == (2, 2)
    assert initial_obs["critic"].shape == (2, 1)
    assert "log" in initial_info
    initial_steps = initial.info["steps"]
    assert initial_steps.dtype == torch.int64
    assert int(initial_steps.min()) >= 0
    assert int(initial_steps.max()) < 50
    assert torch.any(initial_steps != 0)
    torch.testing.assert_close(env.episode_length_buf, initial_steps)
    assert not hasattr(env, "_dr_manager")

    # A production initial state is staggered; align this deterministic
    # step-by-step lifecycle test with all rows at the beginning of an episode.
    env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))

    state = env.step(torch.tensor([[0.25], [0.5]], dtype=torch.float32))
    assert env.action_input_types and env.action_input_types[0] is torch.Tensor
    assert isinstance(env.action_manager.action, torch.Tensor)
    assert env.action_manager.action.dtype == torch.float32
    assert all(isinstance(value, torch.Tensor) for value in env.obs_buf.values())
    assert all(value.device == env.device for value in env.obs_buf.values())
    assert backend.tensor_controls[0].dtype == torch.float32
    assert backend.tensor_controls[0].device == env.device
    assert backend.pre_step_control is None
    assert backend.step_nsteps == [2]
    assert len(backend.applied_controls) == 2
    assert env.action_sim_steps == [2]
    np.testing.assert_allclose(backend.applied_controls[0][:, 0], [0.25, 0.5])
    np.testing.assert_allclose(backend.applied_controls[1][:, 0], [0.25, 0.5])
    torch.testing.assert_close(state.reward, torch.tensor([0.005, 0.01]))
    torch.testing.assert_close(state.terminated, torch.tensor([False, False]))
    torch.testing.assert_close(state.truncated, torch.tensor([False, False]))
    torch.testing.assert_close(state.info["steps"], torch.ones(2, dtype=torch.int64))

    state = env.step(torch.tensor([[0.25], [0.5]], dtype=torch.float32))
    torch.testing.assert_close(state.truncated, torch.tensor([True, True]))
    torch.testing.assert_close(state.terminated, torch.tensor([False, False]))
    torch.testing.assert_close(state.info["steps"], torch.zeros(2, dtype=torch.int64))
    torch.testing.assert_close(state.obs["obs"][:, 0], torch.zeros(2))
    assert state.final_observation is not None
    torch.testing.assert_close(state.final_observation["obs"][:, 0], torch.full((2,), 2.0))
    assert "final_observation" not in state.info
    assert "_final_observation" not in state.info
    assert state.info["log"]["Episode_Termination/time_out"] == 2
    assert not any(key.startswith("mba_") for key in state.info["timing"])

    pre_index = env.trace.index(("pre_reset", [0, 1]))
    post_reset_index = env.trace.index(("post_reset", [0, 1]), pre_index)
    post_step_index = len(env.trace) - 1
    assert env.trace[post_step_index] == "post_step"
    assert pre_index < post_reset_index < post_step_index


def test_update_state_publishes_drain_vs_host_termination_attribution() -> None:
    env, _backend = _make_env()
    env.reset()

    state = env.step(torch.tensor([[0.25], [0.5]], dtype=torch.float32))
    timing = state.info["timing"]

    assert timing["update_state_termination_ms"] >= 0.0
    assert timing["update_state_queue_drain_ms"] >= 0.0
    assert timing["update_state_termination_host_ms"] >= 0.0
    # The first reduction can drain queued backend work before the measured
    # termination call, so total wall attribution is never assumed to be host
    # term work.
    assert (
        timing["update_state_termination_host_ms"] <= timing["update_state_termination_ms"] + 1.0e-9
    )
    assert timing["update_state_reset_flags_ms"] >= 0.0
    assert timing["update_state_events_ms"] >= 0.0
    assert timing["update_state_read_boundary_ms"] >= 0.0
    assert timing["update_state_prelude_ms"] >= 0.0
    assert timing["update_state_timing_epilogue_ms"] >= 0.0
    assert timing["update_state_command_compute_ms"] >= 0.0
    assert timing["update_state_command_epilogue_ms"] >= 0.0
    assert timing["update_state_command_read_refresh_ms"] >= 0.0
    assert timing["update_state_command_post_compute_ms"] >= 0.0
    assert timing["update_state_publication_ms"] >= 0.0
    assert timing["update_state_state_replace_ms"] >= 0.0
    assert timing["update_state_child_sum_ms"] >= 0.0
    assert timing["update_state_command_preflight_ms"] >= 0.0
    assert env._collect_step_core_drain_ms(state) == pytest.approx(
        timing["update_state_queue_drain_ms"]
    )
    observation_timing = {
        key: state.info["update_state_timing"][key]
        for key in (
            "update_state_observation_term_dispatch_ms",
            "update_state_observation_validation_ms",
            "update_state_observation_noise_ms",
            "update_state_observation_transform_ms",
            "update_state_observation_temporal_ms",
            "update_state_observation_concatenation_ms",
            "update_state_observation_boundary_ms",
            "update_state_observation_manager_residual_ms",
        )
    }
    assert all(value >= 0.0 for value in observation_timing.values())
    assert all(timing[key] == value for key, value in observation_timing.items())
    update_state_timing = state.info["update_state_timing"]
    if update_state_timing:
        assert set(update_state_timing) <= set(UPDATE_STATE_DETAIL_TIMING_KEYS)
        assert all(value >= 0.0 for value in update_state_timing.values())
    env.close()


def test_initial_episode_steps_are_seeded_and_staggered() -> None:
    first, _ = _make_env()
    second, _ = _make_env()
    try:
        for env in (first, second):
            initial_draws = [env._initial_episode_steps() for _ in range(2)]
            assert all(int(draw.min()) >= 0 and int(draw.max()) < 50 for draw in initial_draws)
            assert not torch.equal(initial_draws[0], initial_draws[1])
            initial = env.init_state()
            steps = initial.info["steps"]
            assert steps.dtype == torch.int64
            assert int(steps.min()) >= 0 and int(steps.max()) < 50
            torch.testing.assert_close(env.episode_length_buf, steps)
            assert torch.any(steps != 0)
        torch.testing.assert_close(first._initial_episode_steps(), second._initial_episode_steps())
        assert bool(torch.any(first._initial_episode_steps() != 0))
    finally:
        first.close()
        second.close()


def test_initial_episode_steps_fail_closed_without_a_staggering_range() -> None:
    cfg = _make_cfg()
    cfg.max_episode_seconds = cfg.ctrl_dt
    env, _ = _make_env(cfg)
    with pytest.raises(ValueError, match="max_episode_steps > 1"):
        env.init_state()


def test_reset_events_compose_then_commit_default_state_once() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.events = {
        "default_first": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
        "joint_state": EventTermCfg(func=_write_reset_joint_state, mode="reset"),
        "observe_uncommitted": EventTermCfg(func=_observe_uncommitted_reset, mode="reset"),
    }
    cfg.scene.entities["robot"] = EntityCfg(
        joint_names=("joint",),
        actuator_names=("motor",),
    )
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)

    assert backend.default_qpos_calls == 0
    assert backend.init_qvel_calls == 0
    assert backend.joint_layout_calls == 1
    env.reset()

    assert env.trace[-1] == ("commit_count_during_event", 0)
    assert backend.default_qpos_calls == 1
    assert backend.init_qvel_calls == 1
    assert len(backend.set_state_calls) == 1
    committed_rows, qpos, qvel = backend.set_state_calls[0]
    np.testing.assert_array_equal(committed_rows, [0, 1])
    np.testing.assert_array_equal(
        qpos,
        [[0.0, 0.0, 0.5, 0.25], [0.0, 0.0, 0.5, 0.25]],
    )
    np.testing.assert_array_equal(qvel, [[0.0, 0.0, -0.5], [0.0, 0.0, -0.5]])
    assert backend.joint_layout_calls == 2

    env.reset(torch.tensor([1], dtype=torch.int64))
    assert ("commit_count_during_event", 1) in env.trace
    assert len(backend.set_state_calls) == 2
    np.testing.assert_array_equal(backend.set_state_calls[1][0], [1])
    assert backend.default_qpos_calls == 1
    assert backend.init_qvel_calls == 1
    assert backend.joint_layout_calls == 2


def test_reset_event_and_command_state_writes_share_one_commit() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.events = {
        "default_first": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
        "joint_state": EventTermCfg(func=_write_reset_joint_state, mode="reset"),
    }
    cfg.commands = {"state_writer": _StateWritingCommandCfg(resampling_time_range=(1.0, 1.0))}
    cfg.scene.entities["robot"] = EntityCfg(
        joint_names=("joint",),
        actuator_names=("motor",),
    )
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)

    env.reset()

    assert len(backend.set_state_calls) == 1
    committed_rows, qpos, qvel = backend.set_state_calls[0]
    np.testing.assert_array_equal(committed_rows, [0, 1])
    np.testing.assert_array_equal(
        qpos,
        [[0.0, 0.0, 0.5, 0.75], [0.0, 0.0, 0.5, 0.75]],
    )
    np.testing.assert_array_equal(qvel, [[0.0, 0.0, -0.75], [0.0, 0.0, -0.75]])


def test_pure_reset_event_does_not_request_backend_state_capability() -> None:
    env, backend = _make_env()
    env.reset()
    env.reset(torch.tensor([0], dtype=torch.int64))

    assert isinstance(backend, _FakeBackend)
    assert backend.set_state_calls == []


def test_update_state_reuses_backend_state_once_and_refreshes_after_physics() -> None:
    env, backend = _make_state_env()
    env.init_state()

    before = backend.dof_pos_calls
    state = env.step(torch.zeros((2, 1), dtype=torch.float32))
    assert backend.dof_pos_calls == before + 1
    torch.testing.assert_close(state.reward, torch.ones(2))
    torch.testing.assert_close(state.obs["obs"], torch.ones((2, 1)))
    torch.testing.assert_close(state.obs["critic"], torch.ones((2, 1)))

    before = backend.dof_pos_calls
    state = env.step(torch.zeros((2, 1), dtype=torch.float32))
    assert backend.dof_pos_calls == before + 1
    torch.testing.assert_close(state.reward, torch.full((2,), 2.0))
    torch.testing.assert_close(state.obs["obs"], torch.full((2, 1), 2.0))


def test_update_state_invalidates_cache_after_command_set_state() -> None:
    env, backend = _make_state_env(
        commands={
            "writer": _StateWritingCommandCfg(resampling_time_range=(0.01, 0.01)),
        }
    )
    env.init_state()

    before = backend.dof_pos_calls
    state = env.step(torch.zeros((2, 1), dtype=torch.float32))

    # Physics advances the pre-command state to 1.75. The command then commits
    # 0.75 through set_state, so post-command observations must not reuse the
    # termination/reward snapshot.
    assert backend.dof_pos_calls == before + 2
    torch.testing.assert_close(state.reward, torch.full((2,), 1.75))
    torch.testing.assert_close(state.obs["obs"], torch.full((2, 1), 0.75))
    torch.testing.assert_close(state.obs["critic"], torch.full((2, 1), 0.75))


def test_update_state_invalidates_cache_after_runtime_event() -> None:
    env, backend = _make_state_env(
        events={
            "mutate": EventTermCfg(func=_mutate_joint_state_step_event, mode="step"),
        }
    )
    env.init_state()

    before = backend.dof_pos_calls
    state = env.step(torch.zeros((2, 1), dtype=torch.float32))

    assert backend.dof_pos_calls == before + 2
    torch.testing.assert_close(state.reward, torch.ones(2))
    torch.testing.assert_close(state.obs["obs"], torch.full((2, 1), 11.0))
    torch.testing.assert_close(state.obs["critic"], torch.full((2, 1), 11.0))


def test_partial_reset_observation_reads_post_set_state_rows() -> None:
    env, backend = _make_state_env(
        events={
            "joint_state": EventTermCfg(func=_write_reset_joint_state, mode="reset"),
        },
        terminations={"failure": TerminationTermCfg(func=_failure)},
    )
    env.init_state()

    state = env.step(torch.tensor([[1.0], [0.0]], dtype=torch.float32))

    torch.testing.assert_close(state.reward, torch.full((2,), 1.25))
    torch.testing.assert_close(state.terminated, torch.tensor([True, False]))
    torch.testing.assert_close(state.obs["obs"], torch.tensor([[0.25], [1.25]]))
    torch.testing.assert_close(state.obs["critic"], torch.tensor([[0.25], [1.25]]))
    assert state.final_observation is not None
    torch.testing.assert_close(state.final_observation["obs"][0], torch.tensor([1.25]))
    np.testing.assert_array_equal(backend.dof_pos[:, 0], [0.25, 1.25])


def test_scene_read_plan_refreshes_once_per_phase_and_after_mutations() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None

        obs, _ = env.reset()
        assert backend.full_reads == 0
        assert backend.selected_reads == 0
        assert obs["obs"].shape == (2, 2)

        state = env.step(torch.zeros((2, 1), dtype=torch.float32))
        # This action term declares state feedback, so the action phase packs
        # body reads once. update_state then drops that stale packet and
        # republishes one post-physics packet shared by all Manager terms.
        assert backend.full_reads == 0
        assert state.obs["obs"].shape == (2, 2)

        cfg_events = env.cfg.events
        assert isinstance(cfg_events, dict)
        cfg_events["mutate"] = EventTermCfg(func=_mutate_backend_tensor_state, mode="step")
        state = env.step(torch.zeros((2, 1), dtype=torch.float32))
        # Each control step owns two phases: pre-action and post-physics. The
        # bounded mutation adds one refresh before the post-physics read phase.
        assert backend.full_reads == 0
        assert state.obs["obs"].shape == (2, 2)

        plan.close()
        env.scene.read_plan = None
        state = env.step(torch.zeros((2, 1), dtype=torch.float32))
        assert state.obs["obs"].shape == (2, 2)
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_reward_tensor_read_uses_configured_entity() -> None:
    env = object.__new__(_TestEnv)
    term = RewardTermCfg(
        func=SimpleNamespace(tensor_sensor_names=("tip",)),
        weight=1.0,
        params={"entity_name": "arm"},
    )
    (spec,) = env._term_tensor_read_specs("reward", "reach", term)
    assert spec.entity == "arm"
    assert spec.sensor_names == ("tip",)


def test_scene_read_plan_compiles_named_sensor_observation_requests() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={
                "sensor": ObservationTermCfg(func=_NamedSensorTensorObservation),
            }
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_episode_step_observation)}
        ),
    }
    cfg.critic_observation_group = "value"
    backend = _ScenePlanBackend(2)
    backend.sensors["track_pos_w_ball"].add_(5.0)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.host_plan is None
        assert "track_pos_w_ball" in plan.sensor_names["robot"]
        assert set(plan.sensor_names["robot"]) == {"track_pos_w_ball"}

        obs, _ = env.reset()
        torch.testing.assert_close(
            obs["obs"],
            torch.tensor([[5.1, 5.2, 6.2], [5.3, 5.4, 6.2]], dtype=torch.float32),
        )
        assert backend.selected_reads == 0
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_mtxwarp_preserves_shared_motrix_iterations() -> None:
    cfg = _make_cfg()
    cfg.motrix_max_iterations = 10
    for backend in ("motrix", "mtxwarp"):
        assert env_backend_kwargs(cfg, backend)["motrix_max_iterations"] == 10
    assert "motrix_max_iterations" not in env_backend_kwargs(cfg, "newton")


def test_scene_read_plan_compiles_nodal_term_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    def observe(env: ManagerBasedRlEnv, mesh_name: str) -> torch.Tensor:
        return env.scene.deformable_views(mesh_name)["positions"][:, 0]

    cfg = _make_cfg(include_optional_managers=False)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={
                "nodes": ObservationTermCfg(
                    func=observe, params={"mesh_name": "sheet"}, tensor_deformable_names=("sheet",)
                )
            }
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_episode_step_observation)}
        ),
    }
    cfg.critic_observation_group = "value"
    backend = _ScenePlanBackend(2)
    positions = torch.zeros(2, 4, 3)

    def views(name: str, device: torch.device) -> dict[str, torch.Tensor]:
        assert name == "sheet" and device == positions.device
        return {"positions": positions, "velocities": torch.zeros_like(positions)}

    monkeypatch.setattr(backend, "get_deformable_views", views, raising=False)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        positions[1, 0, 2] = 0.5
        obs, _ = env.reset()
        torch.testing.assert_close(obs["obs"], positions[:, 0])
    finally:
        env.close()


def test_mesh_name_parameter_alone_does_not_bind_nodes() -> None:
    def observe(env: ManagerBasedRlEnv, mesh_name: str) -> torch.Tensor:
        return _episode_step_observation(env)

    env = object.__new__(ManagerBasedRlEnv)
    term = ObservationTermCfg(func=observe, params={"mesh_name": "visual"})
    assert env._term_tensor_read_specs("observation", "visual", term) == []


def test_event_and_metric_compile_their_own_nodal_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    positions = {"a": torch.zeros(2, 4, 3), "b": torch.ones(2, 4, 3)}
    reads = []

    def read_before_reset(env, env_ids):
        nodes = env.scene.deformable_views("b")["positions"]
        reads.append(nodes[env_ids, 0, 2].tolist())

    def height(env):
        return env.scene.deformable_views("a")["positions"][:, 0, 2]

    cfg = _make_cfg(metrics={"height": MetricsTermCfg(func=height, tensor_deformable_names=("a",))})
    cfg.events = {
        "reset": EventTermCfg(func=read_before_reset, mode="reset", tensor_deformable_names=("b",))
    }
    backend = _ScenePlanBackend(2)

    def views(name: str, device: torch.device) -> dict[str, torch.Tensor]:
        return {"positions": positions[name], "velocities": torch.zeros_like(positions[name])}

    monkeypatch.setattr(backend, "get_deformable_views", views, raising=False)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.reset()
        positions["b"][1, 0, 2] = 3.0
        env.reset(torch.tensor([1]))
        assert reads == [[1.0, 1.0], [3.0]]
        positions["a"][:, 0, 2] = 2.0
        env.step(torch.zeros(2, 1))
        torch.testing.assert_close(env.metrics_manager.step_values("height"), torch.full((2,), 2.0))
    finally:
        env.close()


def test_reset_event_reads_initial_rigid_sensor_packet() -> None:
    reads = []

    def read_before_reset(env, env_ids):
        plan = env.scene.read_plan
        sensor = plan.sensor_tensor_views("robot", ("track_pos_w_ball",))
        reads.append(sensor.values["track_pos_w_ball"].clone())

    read_before_reset.tensor_sensor_names = ("track_pos_w_ball",)
    cfg = _make_cfg(include_optional_managers=False)
    cfg.events = {"reset": EventTermCfg(func=read_before_reset, mode="reset")}
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.reset()
        assert len(reads) == 1
        torch.testing.assert_close(reads[0], backend.sensors["track_pos_w_ball"])
    finally:
        env.close()


def test_generic_root_and_joint_terms_compile_packed_views() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("base",),
        actuator_names=("motor",),
    )
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={
                "gravity": ObservationTermCfg(
                    func=mdp.projected_gravity_from_sensor,
                    params={"sensor_name": "track_pos_w_base", "entity_name": "robot"},
                ),
                "joint": ObservationTermCfg(func=_episode_step_observation),
            }
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_episode_step_observation)}
        ),
    }
    cfg.rewards = {
        "height": RewardTermCfg(func=mdp.root_height, weight=1.0),
        "velocity": RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.1),
    }
    cfg.terminations = {"low": TerminationTermCfg(func=mdp.root_height_below_minimum, params={})}
    cfg.critic_observation_group = "value"
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.body_names["robot"] == ("base",)
        assert "robot" in plan.entities
        plan.refresh()
        view = plan.body_tensor_view("robot", ("base",))
        assert view.pos_w.shape == (2, 1, 3)
        joints = plan.joint_tensor_view("robot")
        assert joints.joint_pos.shape == (2, 1)
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_generic_root_term_requires_declared_root_and_body_namespace() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        actuator_names=("motor",),
    )
    cfg.terminations = {
        "low": TerminationTermCfg(
            func=mdp.root_height_below_minimum, params={"minimum_height": 0.1}
        )
    }

    with pytest.raises(NotImplementedError, match="capability 'body'.*not declared"):
        _TestEnv(cfg, cast(SimBackend, _ScenePlanBackend(2)), 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA packed MDP placement test")
def test_device_resident_generic_packed_terms_keep_carriers_on_device() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("base",),
        actuator_names=("motor",),
    )
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    cfg.critic_observation_group = "value"
    cfg.rewards = {
        "height": RewardTermCfg(func=mdp.root_height, weight=1.0),
        "velocity": RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.1),
    }
    cfg.terminations = {
        "low": TerminationTermCfg(
            func=mdp.root_height_below_minimum, params={"minimum_height": -1.0}
        )
    }
    env = _TestEnv(cfg, cast(SimBackend, _DeviceResidentScenePlanBackend(2)), 2)
    try:
        assert env.device.type == "cuda"
        assert env.scene.read_plan is not None
        assert env.scene.read_plan.device == env.device
        state = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
        assert state.obs["obs"].device == env.device
        assert state.obs["critic"].device == env.device
        assert state.reward.device == env.device
        assert state.terminated.device == env.device
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_scene_read_plan_compiles_class_observation_body_requests() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.commands = {"target": _CommandCfg(resampling_time_range=(1.0, 1.0))}
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={
                "body": ObservationTermCfg(
                    func=_CommandBodyObservation, params={"command_name": "target"}
                )
            }
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_episode_step_observation)}
        ),
    }
    cfg.critic_observation_group = "value"
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.host_plan is None
        assert plan.body_names["robot"] == ("platform", "ball")
        assert plan.sensor_names["robot"] == ()

        obs, _ = env.reset()

        term = env.observation_manager.get_term_cfg("actor", "body").func
        assert isinstance(term, _CommandBodyObservation)
        assert term.entity_name == "robot"
        assert term.tensor_body_names == ("platform", "ball")
        assert obs["obs"].shape == (2, 1)
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_scene_read_plan_compiles_command_body_requests() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.commands = {"target": _TensorBodyCommandCfg(resampling_time_range=(1.0, 1.0))}
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={
                "body": ObservationTermCfg(
                    func=_CommandBodyObservation, params={"command_name": "target"}
                )
            }
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_episode_step_observation)}
        ),
    }
    cfg.critic_observation_group = "value"
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.host_plan is None
        assert plan.body_names["robot"] == ("platform", "ball")
        assert plan.sensor_names["robot"] == ()

        command = env.command_manager.get_term("target")
        assert command.tensor_body_names == ("platform", "ball")
        plan.refresh()
        view = plan.body_tensor_view("robot", command.tensor_body_names)
        assert view.pos_w.shape == (2, 2, 3)
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_command_packed_sensor_read_negotiates_backend_local_alias() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.commands = {"twist": _AliasedSensorCommandCfg(resampling_time_range=(1.0, 1.0))}
    backend = _ScenePlanBackend(2)
    backend.packed_reset = False
    backend.sensors.update(
        {
            "local_linvel": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.float32),
            "gyro": torch.tensor([[-0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]], dtype=torch.float32),
        }
    )
    with pytest.raises(NotImplementedError, match="packed_reset capability"):
        _TestEnv(cfg, cast(SimBackend, backend), 2)


def test_host_bridge_sensor_negotiation_handles_missing_sensor_runtime_error() -> None:
    class Backend:
        backend_type = "test"

        def bind_sensor_data(self, names):
            name = tuple(names)[0]
            if name == "local_linvel":
                return object()
            raise RuntimeError(f"sensor '{name}' not found")

    env = object.__new__(ManagerBasedRlEnv)
    env._backend = cast(SimBackend, Backend())

    available = env._available_entity_sensors(("pelvis_local_linvel", "local_linvel"))

    assert available == {"local_linvel"}


def test_scene_read_plan_pairs_reset_with_selected_packed_transfer() -> None:
    from unittest.mock import patch

    cfg = _make_cfg(include_optional_managers=False)
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.events = {"joint_state": EventTermCfg(func=_write_reset_joint_state, mode="reset")}
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.host_plan is None

        # This reset only writes state. Only the post-commit refresh is needed.
        with patch.object(plan, "refresh", wraps=plan.refresh) as refresh:
            env.reset()
            refresh.assert_called_once_with()

        assert len(backend.set_state_calls) == 1
        committed_rows, qpos, qvel = backend.set_state_calls[0]
        np.testing.assert_array_equal(committed_rows, [0, 1])
        torch.testing.assert_close(
            torch.as_tensor(qpos),
            torch.tensor([[0.0, 0.0, 0.5, 0.25], [0.0, 0.0, 0.5, 0.25]], dtype=torch.float32),
        )
        torch.testing.assert_close(
            torch.as_tensor(qvel),
            torch.tensor(
                [[0.0, 0.0, -0.5], [0.0, 0.0, -0.5]], dtype=torch.float32, device=env.device
            ),
        )
        assert backend.full_reads == 0
        assert backend.selected_reads == 0

        env.reset(torch.tensor([1], dtype=torch.int64))
        assert len(backend.set_state_calls) == 2
        np.testing.assert_array_equal(backend.set_state_calls[1][0], [1])
        assert backend.full_reads == 0
        assert backend.selected_reads == 0
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_reset_randomization_commits_through_packed_boundary() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("base", "platform"),
        geom_names=("base_geom",),
        actuator_names=("motor",),
    )
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="base",
        )
    }
    cfg.commands = {"target": _TensorStateWritingCommandCfg(resampling_time_range=(1.0, 1.0))}
    cfg.events = {
        "body_mass": EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "mass_distribution_params": (1.5, 1.5),
                "operation": "scale",
                "recompute_inertia": False,
            },
        ),
        "body_com": EventTermCfg(
            func=mdp.randomize_rigid_body_com,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "com_range": {"x": (0.1, 0.1), "z": (-0.2, -0.2)},
            },
        ),
        "foot_friction": EventTermCfg(
            func=mdp.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=("base_geom",)),
                "ranges": (0.75, 0.75),
                "operation": "abs",
            },
        ),
        "pd_gains": EventTermCfg(
            func=mdp.pd_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=("motor",)),
                "kp_range": (30.0, 30.0),
                "kd_range": (3.0, 3.0),
                "operation": "abs",
            },
        ),
    }
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.reset()

        assert len(backend.set_state_calls) == 1
        committed_rows, _, _ = backend.set_state_calls[0]
        np.testing.assert_array_equal(committed_rows, [0, 1])
        payload = backend.randomization_calls[0]
        assert payload is not None
        np.testing.assert_allclose(payload.body_mass.numpy(), [[15.0], [15.0]], rtol=1e-6)
        np.testing.assert_allclose(payload.body_ipos.numpy(), [[[0.1, 0.0, -0.2]]] * 2, atol=1e-7)
        np.testing.assert_allclose(
            payload.geom_friction.numpy(), [[[0.75, 0.02, 0.002]]] * 2, rtol=1e-6
        )
        np.testing.assert_allclose(payload.kp.numpy(), [[30.0], [30.0]], rtol=1e-6)
        np.testing.assert_allclose(payload.kd.numpy(), [[3.0], [3.0]], rtol=1e-6)

        # A partial mask reset recomposes only the selected rows in one commit.
        env.reset(torch.tensor([1], dtype=torch.int64))
        assert len(backend.set_state_calls) == 2
        np.testing.assert_array_equal(backend.set_state_calls[1][0], [1])
        replay = backend.randomization_calls[1]
        assert replay is not None
        np.testing.assert_allclose(replay.body_mass.numpy(), [[15.0]], rtol=1e-6)
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a local CUDA device")
def test_device_resident_reset_dispatches_selected_tensor_commit() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.events = {"joint_state": EventTermCfg(func=_write_reset_joint_state, mode="reset")}
    backend = _DeviceResidentScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.host_plan is None

        env.reset()

        assert backend.set_state_calls == []
        assert backend.reset_calls == []
        assert len(backend.tensor_reset_calls) == 1
        committed_rows, qpos, qvel = backend.tensor_reset_calls[0]
        torch.testing.assert_close(
            committed_rows, torch.tensor([0, 1], dtype=torch.int64, device=env.device)
        )
        torch.testing.assert_close(
            qpos,
            torch.tensor(
                [[0.0, 0.0, 0.5, 0.25], [0.0, 0.0, 0.5, 0.25]],
                dtype=torch.float32,
                device=env.device,
            ),
        )
        torch.testing.assert_close(
            qvel,
            torch.tensor(
                [[0.0, 0.0, -0.5], [0.0, 0.0, -0.5]], dtype=torch.float32, device=env.device
            ),
        )

        # Production initial counters are staggered; this deterministic
        # device-resident reset sequence intentionally starts both rows at the
        # beginning of an episode so exactly one autoreset precedes the partial
        # reset below.
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64, device=env.device))

        env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
        env.reset(torch.tensor([1], dtype=torch.int64, device=env.device))
        assert len(backend.tensor_reset_calls) == 2
        torch.testing.assert_close(
            backend.tensor_reset_calls[1][0],
            torch.tensor([1], dtype=torch.int64, device=env.device),
        )
        assert backend.set_state_calls == []
        assert backend.reset_calls == []
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device reset test")
def test_device_resident_tensor_root_event_commits_selected_rows_once() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.events = {
        "reset_root_state_uniform": EventTermCfg(
            func=mdp.reset_root_state_uniform_fused,
            mode="reset",
            params={
                "pose_range": {
                    "x": (0.1, 0.1),
                    "y": (0.0, 0.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
                "velocity_range": {
                    "x": (0.2, 0.2),
                    "y": (0.0, 0.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
            },
        )
    }

    class _TensorRootBackend(_DeviceResidentScenePlanBackend):
        nq = 10
        nv = 9

        def get_default_qpos(self) -> np.ndarray:
            return np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0], dtype=np.float32)

        def get_init_qvel(self) -> np.ndarray:
            return np.zeros(9, dtype=np.float32)

        def get_root_state_layout(self, root_body_name: str) -> Any:
            from unisim.backend.base import RootStateLayout

            assert root_body_name == "base"
            return RootStateLayout(
                qpos_indices=(0, 1, 2, 3, 4, 5, 6), qvel_indices=(0, 1, 2, 3, 4, 5)
            )

        def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
            if self.qpos.shape[1] != self.nq:
                self.qpos = torch.zeros((self.num_envs, self.nq), device=self.qpos.device)
            if self.qvel.shape[1] != self.nv:
                self.qvel = torch.zeros((self.num_envs, self.nv), device=self.qvel.device)
            target = torch.device(device) if device is not None else self.qpos.device
            return {
                "qpos": self.qpos.to(device=target),
                "qvel": self.qvel.to(device=target),
            }

    backend = _TensorRootBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        assert env.scene.read_plan is not None
        env.reset()
        assert len(backend.tensor_reset_calls) == 1
        committed_rows, qpos, qvel = backend.tensor_reset_calls[0]
        torch.testing.assert_close(
            committed_rows, torch.tensor([0, 1], dtype=torch.int64, device=env.device)
        )
        torch.testing.assert_close(
            qpos[:, 0], torch.full((2,), 0.1, device=env.device), rtol=0, atol=1e-6
        )
        torch.testing.assert_close(
            qvel[:, 0], torch.full((2,), 0.2, device=env.device), rtol=0, atol=1e-6
        )
        # Unselected joint/default columns stay at their canonical reset values.
        torch.testing.assert_close(
            qpos[:, 2:8],
            torch.tensor([[0.5, 1.0, 0.0, 0.0, 0.0, 0.25]] * 2, device=env.device),
        )
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device reset test")
def test_device_resident_tensor_joint_event_commits_selected_columns_once() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.events = {
        "reset_joint_state": EventTermCfg(
            func=_reset_joint_state_full_mask_write,
            mode="reset",
            params={"position": 0.25, "velocity": -0.5},
        )
    }

    class _TensorJointBackend(_DeviceResidentScenePlanBackend):
        nq = 10
        nv = 9

        def get_default_qpos(self) -> np.ndarray:
            return np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0], dtype=np.float32)

        def get_init_qvel(self) -> np.ndarray:
            return np.zeros(9, dtype=np.float32)

        def get_joint_state_qpos_indices(self, joint_names):
            assert joint_names == ("joint",)
            return np.array([7], dtype=np.int32)

        def get_joint_state_qvel_indices(self, joint_names):
            assert joint_names == ("joint",)
            return np.array([6], dtype=np.int32)

        def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
            target = torch.device(device) if device is not None else torch.device("cuda")
            return {
                "qpos": torch.zeros((self.num_envs, self.nq), dtype=torch.float32, device=target),
                "qvel": torch.zeros((self.num_envs, self.nv), dtype=torch.float32, device=target),
            }

    backend = _TensorJointBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        assert env.scene.read_plan is not None
        env.reset()
        assert len(backend.tensor_reset_calls) == 1
        committed_rows, qpos, qvel = backend.tensor_reset_calls[0]
        torch.testing.assert_close(
            committed_rows, torch.tensor([0, 1], dtype=torch.int64, device=env.device)
        )
        torch.testing.assert_close(
            qpos[:, 7], torch.full((2,), 0.25, device=env.device), rtol=0, atol=1e-6
        )
        torch.testing.assert_close(
            qvel[:, 6], torch.full((2,), -0.5, device=env.device), rtol=0, atol=1e-6
        )
        # Unselected root/default columns stay at their canonical reset values.
        torch.testing.assert_close(
            qpos[:, :7],
            torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]] * 2, device=env.device),
        )
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device reset test")
def test_device_resident_tensor_command_reset_commits_selected_rows_once() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=_tensor_runtime_policy_obs)}
        ),
        "value": ObservationGroupCfg(
            terms={"critic": ObservationTermCfg(func=_tensor_runtime_critic_obs)}
        ),
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    cfg.actions = {
        "tilt": _TensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.commands = {"target": _TensorStateWritingCommandCfg(resampling_time_range=(1.0, 1.0))}

    class _TensorCommandBackend(_DeviceResidentScenePlanBackend):
        nq = 5
        nv = 4

        def get_default_qpos(self) -> np.ndarray:
            return np.array([0.0, 0.0, 0.5, 1.0, 0.25], dtype=np.float32)

        def get_init_qvel(self) -> np.ndarray:
            return np.zeros(4, dtype=np.float32)

        def get_joint_state_qpos_indices(self, joint_names):
            assert joint_names == ("joint",)
            return np.array([4], dtype=np.int32)

        def get_joint_state_qvel_indices(self, joint_names):
            assert joint_names == ("joint",)
            return np.array([3], dtype=np.int32)

        def get_state_views(self, fields, device=None) -> dict[str, torch.Tensor]:
            target = torch.device(device) if device is not None else torch.device("cuda")
            return {
                "qpos": torch.zeros((self.num_envs, self.nq), dtype=torch.float32, device=target),
                "qvel": torch.zeros((self.num_envs, self.nv), dtype=torch.float32, device=target),
            }

    backend = _TensorCommandBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        assert env.scene.read_plan is not None
        env.reset()
        assert len(backend.tensor_reset_calls) == 1
        committed_rows, qpos, qvel = backend.tensor_reset_calls[0]
        torch.testing.assert_close(
            committed_rows, torch.tensor([0, 1], dtype=torch.int64, device=env.device)
        )
        torch.testing.assert_close(qpos[:, 4], torch.full((2,), 0.75, device=env.device))
        torch.testing.assert_close(qvel[:, 3], torch.full((2,), -0.75, device=env.device))
        torch.testing.assert_close(
            qpos[:, :4],
            torch.tensor([[0.0, 0.0, 0.5, 1.0]] * 2, device=env.device),
        )
        command = env.command_manager.get_command("target")
        torch.testing.assert_close(command, torch.full((2, 1), 0.75, device=env.device))
    finally:
        if env.scene.read_plan is not None:
            env.scene.read_plan.close()
            env.scene.read_plan = None
        env.close()


def test_partial_reset_preserves_other_env_counter_and_terminal_obs() -> None:
    env, _ = _make_env()
    env.init_state()
    env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))

    state = env.step(torch.tensor([[1.0], [0.0]], dtype=torch.float32))

    torch.testing.assert_close(state.terminated, torch.tensor([True, False]))
    torch.testing.assert_close(state.truncated, torch.tensor([False, False]))
    torch.testing.assert_close(state.info["steps"], torch.tensor([0, 1], dtype=torch.int64))
    torch.testing.assert_close(state.obs["obs"][:, 0], torch.tensor([0.0, 1.0]))
    assert state.final_observation is not None
    torch.testing.assert_close(state.final_observation["obs"][0], torch.tensor([1.0, 1.0]))
    assert "_final_observation" not in state.info
    assert ("event", [0]) in env.trace


def test_finite_horizon_maps_time_out_to_terminated() -> None:
    env, _ = _make_env(_make_cfg(finite_horizon=True))
    env.init_state()
    env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))
    env.step(torch.zeros((2, 1), dtype=torch.float32))
    state = env.step(torch.zeros((2, 1), dtype=torch.float32))
    torch.testing.assert_close(state.terminated, torch.tensor([True, True]))
    torch.testing.assert_close(state.truncated, torch.tensor([False, False]))


def test_manual_reset_is_required_when_autoreset_is_disabled() -> None:
    env, _ = _make_env(_make_cfg(auto_reset=False))
    env.init_state()
    env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))
    state = env.step(torch.tensor([[1.0], [0.0]], dtype=torch.float32))
    torch.testing.assert_close(state.info["steps"], torch.ones(2, dtype=torch.int64))
    with pytest.raises(RuntimeError, match="must be reset"):
        env.step(torch.zeros((2, 1), dtype=torch.float32))

    reset_obs, info = env.reset(torch.tensor([0], dtype=torch.int64))
    assert reset_obs["obs"].shape == (2, 2)
    assert "log" in info
    assert state.terminated[0]
    latest = env.state
    assert latest is not None and latest is not state
    assert not latest.terminated[0]
    env.step(torch.zeros((2, 1), dtype=torch.float32))


def test_cold_reset_applies_seed_before_initialization() -> None:
    first, _ = _make_env()
    second, _ = _make_env()
    different, _ = _make_env()
    try:
        first_obs, _ = first.reset(seed=123)
        second_obs, _ = second.reset(seed=123)
        different_obs, _ = different.reset(seed=124)

        assert first.state is not None
        assert second.state is not None
        assert different.state is not None
        for group in first_obs:
            torch.testing.assert_close(first_obs[group], second_obs[group])
        torch.testing.assert_close(first.state.info["steps"], second.state.info["steps"])
        assert torch.any(first.state.info["steps"] != different.state.info["steps"])
        assert set(different_obs) == set(first_obs)
    finally:
        first.close()
        second.close()
        different.close()


def test_reset_seed_updates_the_shared_generator_in_place() -> None:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.events = {}
    env, _ = _make_env(cfg)
    env.init_state()
    generator = env.rng

    env.reset(seed=123, env_ids=torch.tensor([0], dtype=torch.int64))

    assert env.rng is generator
    expected = ManagerRng.seeded(123).random(1)
    torch.testing.assert_close(env.rng.random(1), expected)


def test_per_substep_metrics_fail_without_post_substep_backend_hook() -> None:
    cfg = _make_cfg(
        sim_substeps=2,
        metrics={"energy": MetricsTermCfg(func=_metric, per_substep=True)},
    )
    with pytest.raises(NotImplementedError, match="post-physics per-substep metrics.*fake"):
        _make_env(cfg)


def test_multisubstep_state_independent_action_keeps_batched_step() -> None:
    env, backend = _make_env(reject_pre_step=True)
    try:
        env.init_state()
        env.step(torch.zeros((2, 1), dtype=torch.float32))

        assert backend.pre_step_control is None
        assert not env.action_manager.requires_substep_state_feedback
        assert backend.step_nsteps == [2]
        assert len(backend.tensor_controls) == 1
        assert env.action_sim_steps == [2]
    finally:
        env.close()


def test_multisubstep_joint_position_without_delay_keeps_batched_step() -> None:
    cfg = _make_cfg(
        sim_substeps=3,
        actions={
            "joint": mdp.JointPositionActionCfg(
                entity_name="robot",
                actuator_names=("joint",),
                use_default_offset=False,
            )
        },
    )
    cfg.scene.entities["robot"] = EntityCfg(joint_names=("joint",), actuator_names=("motor",))
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.init_state()
        env.step(torch.ones((2, 1), dtype=torch.float32))

        assert not env.action_manager.requires_substep_state_feedback
        assert backend.step_nsteps == [3]
        assert len(backend.tensor_controls) == 1
        torch.testing.assert_close(
            backend.tensor_controls[0], torch.ones((2, 1), dtype=torch.float32)
        )
    finally:
        env.close()


def test_multisubstep_joint_position_delay_advances_each_physics_substep() -> None:
    cfg = _make_cfg(
        sim_substeps=3,
        actions={
            "joint": mdp.JointPositionActionCfg(
                entity_name="robot",
                actuator_names=("joint",),
                use_default_offset=False,
                delay_min_lag=1,
                delay_max_lag=1,
            )
        },
    )
    cfg.scene.entities["robot"] = EntityCfg(joint_names=("joint",), actuator_names=("motor",))
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.init_state()
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))
        env.step(torch.full((2, 1), 0.1, dtype=torch.float32))
        env.step(torch.full((2, 1), 0.2, dtype=torch.float32))

        assert env.action_manager.requires_substep_state_feedback
        assert backend.step_nsteps == [1] * 6
        controls = torch.stack(backend.tensor_controls).squeeze(-1)
        expected = torch.tensor(
            [
                [0.1, 0.1],
                [0.1, 0.1],
                [0.1, 0.1],
                [0.1, 0.1],
                [0.2, 0.2],
                [0.2, 0.2],
            ]
        )
        torch.testing.assert_close(controls, expected)
    finally:
        env.close()


def test_multisubstep_motion_joint_position_delay_and_selected_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unilab.tasks.motion_tracking.common import manager_terms as motion_terms

    command = motion_terms.MotionCommand.__new__(motion_terms.MotionCommand)
    command.joint_default_bias = torch.tensor([[0.05], [-0.05]], dtype=torch.float32)
    monkeypatch.setattr(motion_terms, "_command", lambda env, name: command)
    cfg = _make_cfg(
        sim_substeps=2,
        include_optional_managers=False,
        actions={
            "joint": motion_terms.MotionJointPositionActionCfg(
                entity_name="robot",
                actuator_names=("joint",),
                use_default_offset=False,
                delay_min_lag=1,
                delay_max_lag=1,
            )
        },
    )
    cfg.scene.entities["robot"] = EntityCfg(joint_names=("joint",), actuator_names=("motor",))
    cfg.terminations = {}
    backend = _ResetBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.init_state()
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.int64))
        action = env.action_manager.get_term("joint")
        assert isinstance(action, motion_terms.MotionJointPositionAction)
        assert env.action_manager.requires_substep_state_feedback

        env.step(torch.full((2, 1), 0.1, dtype=torch.float32))
        torch.testing.assert_close(action.tensor_target, backend.tensor_controls[-1])
        env.step(torch.full((2, 1), 0.2, dtype=torch.float32))
        torch.testing.assert_close(action.tensor_target, backend.tensor_controls[-1])

        env.reset(env_ids=torch.tensor([1], dtype=torch.int64))
        env.step(torch.full((2, 1), 0.3, dtype=torch.float32))
        torch.testing.assert_close(action.tensor_target, backend.tensor_controls[-1])

        assert backend.step_nsteps == [1] * 6
        controls = torch.stack(backend.tensor_controls).squeeze(-1)
        expected = torch.tensor(
            [
                [0.15, 0.05],
                [0.15, 0.05],
                [0.15, 0.05],
                [0.25, 0.15],
                [0.25, 0.25],
                [0.35, 0.25],
            ]
        )
        torch.testing.assert_close(controls, expected)
    finally:
        env.close()


def test_multisubstep_state_feedback_action_steps_without_host_callback() -> None:
    cfg = _make_cfg(
        sim_substeps=5,
        actions={"drive": _FeedbackDriveCfg(entity_name="robot")},
    )
    env, backend = _make_env(cfg, reject_pre_step=True)
    try:
        env.init_state()
        state = env.step(torch.zeros((2, 1), dtype=torch.float32))

        assert backend.pre_step_control is None
        assert backend.step_nsteps == [1] * 5
        assert len(backend.tensor_controls) == 5
        assert env.action_sim_steps == [1, 2, 3, 4, 5]
        assert state.info["completion"] is backend.completions[-1]
    finally:
        env.close()


def test_multisubstep_state_feedback_refreshes_public_state_and_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(sim_substeps=5, include_optional_managers=False)
    cfg.actions = {
        "tilt": _FeedbackTensorBodyActionCfg(
            entity_name="robot",
            top_body_name="platform",
            ball_body_name="ball",
        )
    }
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )

    class _AdvancingBackend(_ScenePlanBackend):
        def step(self, ctrl: np.ndarray, nsteps: int = 1) -> None:
            super().step(ctrl, nsteps)
            self.sensors["track_pos_w_ball"][:, 2] += 1.0
            self.trace.append("physics")

    backend = _AdvancingBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    backend.trace = env.trace
    try:
        env.init_state()
        env.trace.clear()
        plan = env.scene.read_plan
        assert plan is not None
        original_refresh = plan.refresh

        def refresh() -> None:
            env.trace.append("read")
            original_refresh()

        monkeypatch.setattr(plan, "refresh", refresh)
        state = env.step(torch.zeros((2, 1), dtype=torch.float32))

        assert env.trace[:15] == ["read", "action_apply", "physics"] * 5
        assert backend.step_nsteps == [1] * 5
        controls = torch.stack([control[:, 0] for control in backend.tensor_controls])
        expected = torch.tensor([1.2, 2.2, 3.2, 4.2, 5.2])[:, None].expand(5, 2)
        torch.testing.assert_close(controls, expected)
        assert env.action_sim_steps == [1, 2, 3, 4, 5]
        assert state.info["completion"] is backend.completions[-1]

        state = env.step(torch.tensor([[1.0], [0.0]], dtype=torch.float32))
        assert state.final_observation is not None
        torch.testing.assert_close(state.obs["obs"][0], torch.zeros(2))
        torch.testing.assert_close(state.info["steps"], torch.tensor([0, 1]))
        assert state.info["completion"] is backend.completions[-1]
    finally:
        env.close()


def test_multisubstep_state_feedback_gates_async_completions_at_manager_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(
        sim_substeps=3,
        include_optional_managers=False,
        actions={
            "tilt": _FeedbackTensorBodyActionCfg(
                entity_name="robot",
                top_body_name="platform",
                ball_body_name="ball",
            )
        },
    )
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )

    class _TracedCompletion(CompletionToken):
        def __init__(self, sequence: int, trace: list[str]) -> None:
            object.__setattr__(self, "contract_version", COMPLETION_CONTRACT_VERSION)
            object.__setattr__(self, "operation", "step")
            object.__setattr__(self, "sequence", sequence)
            object.__setattr__(self, "producer_id", "test-producer")
            self.trace = trace

        def wait_before_read(self, stream: object | None = None) -> None:
            del stream
            self.trace.append(f"gate:{self.sequence}")

    class _TracedBackend(_ScenePlanBackend):
        def __init__(self, num_envs: int) -> None:
            super().__init__(num_envs)
            self.async_trace: list[str] = []

        def _step_completion(self):
            completion = _TracedCompletion(len(self.tensor_controls), self.async_trace)
            self.completions.append(completion)
            return completion

        def step_tensor(self, ctrl: torch.Tensor, nsteps: int = 1) -> dict[str, object]:
            self.async_trace.append(f"step:{len(self.tensor_controls)}")
            return cast(dict[str, object], super().step_tensor(ctrl, nsteps))

    backend = _TracedBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        env.init_state()
        env.set_episode_length_buf(torch.full((2,), 1000, dtype=torch.int64))
        backend.async_trace.clear()
        plan = env.scene.read_plan
        assert plan is not None
        original_refresh = plan.refresh

        def refresh() -> None:
            backend.async_trace.append("read")
            original_refresh()

        monkeypatch.setattr(plan, "refresh", refresh)
        original_apply_substep_action = env.apply_substep_action

        def apply_substep_action() -> torch.Tensor:
            control = original_apply_substep_action()
            backend.async_trace.append("action")
            return control

        monkeypatch.setattr(env, "apply_substep_action", apply_substep_action)
        original_update_state = env.update_state

        def update_state(state: TorchEnvState) -> TorchEnvState:
            backend.async_trace.append("update")
            return original_update_state(state)

        monkeypatch.setattr(env, "update_state", update_state)
        state = env.step(torch.zeros((2, 1), dtype=torch.float32))

        assert backend.async_trace[:13] == [
            "read",
            "step:0",
            "gate:1",
            "read",
            "action",
            "step:1",
            "gate:2",
            "read",
            "action",
            "step:2",
            "gate:3",
            "update",
            "read",
        ]
        assert backend.step_nsteps == [1, 1, 1]
        assert state.info["completion"] is backend.completions[-1]
        assert env._pending_backend_step_completion is None
    finally:
        env.close()


def test_single_substep_feedback_action_does_not_require_callback() -> None:
    cfg = _make_cfg(
        sim_substeps=1,
        actions={"drive": _FeedbackDriveCfg(entity_name="robot")},
    )
    env, backend = _make_env(cfg, reject_pre_step=True)
    try:
        env.init_state()
        env.step(torch.tensor([[0.25], [0.5]], dtype=torch.float32))

        assert backend.pre_step_control is None
        assert backend.step_nsteps == [1]
        assert isinstance(backend.tensor_controls[0], torch.Tensor)
        assert env.action_sim_steps == [1]
    finally:
        env.close()


def test_body_pair_contacts_refresh_at_reset_update_and_substep_boundaries() -> None:
    cfg = _make_cfg(
        sim_substeps=3,
        include_optional_managers=False,
        observations={
            "actor": ObservationGroupCfg(
                terms={
                    "contacts": ObservationTermCfg(
                        func=_body_pair_contact_observation,
                        params={"entity_name": "robot"},
                    )
                }
            ),
            "value": ObservationGroupCfg(
                terms={
                    "contacts": ObservationTermCfg(
                        func=_body_pair_contact_observation,
                        params={"entity_name": "robot"},
                    )
                }
            ),
        },
        actions={
            "tilt": _FeedbackTensorBodyActionCfg(
                entity_name="robot",
                top_body_name="platform",
                ball_body_name="ball",
            )
        },
        rewards={
            "contacts": RewardTermCfg(
                func=_body_pair_contact_term_reward,
                weight=0.0,
                params={"entity_name": "robot"},
            )
        },
    )
    cfg.scene.entities["robot"] = EntityCfg(
        root_body_name="base",
        joint_names=("joint",),
        body_names=("platform", "ball"),
        actuator_names=("motor",),
    )
    backend = _ScenePlanBackend(2)
    env = _TestEnv(cfg, cast(SimBackend, backend), 2)
    try:
        plan = env.scene.read_plan
        assert plan is not None
        assert plan.body_pair_contact_names == {"robot": _BODY_PAIR_CONTACT_NAMES}
        assert backend.body_pair_binds == [(_BODY_PAIR_CONTACT_NAMES, None)]
        assert backend.body_pair_refreshes == 0

        env.init_state()
        reset_refreshes = backend.body_pair_refreshes
        assert reset_refreshes > 0
        view = plan.body_pair_contact_view("robot", _BODY_PAIR_CONTACT_NAMES)
        assert view.active.device == env.device
        assert view.position_w.device == env.device
        assert view.force_w.device == env.device

        env.step(torch.zeros((2, 1), dtype=torch.float32))
        # Initial action read, two substep reads, command mutation repacking,
        # and one post-physics update read: five explicit whole-batch
        # publications after reset.
        assert backend.body_pair_refreshes == reset_refreshes + 5
        assert set(backend.body_pair_refresh_names) == {_BODY_PAIR_CONTACT_NAMES}
        assert backend.body_pair_binds == [(_BODY_PAIR_CONTACT_NAMES, None)]
    finally:
        env.close()


def test_empty_action_manager_does_not_require_callback() -> None:
    observations = {
        "actor": ObservationGroupCfg(
            terms={"episode_step": ObservationTermCfg(func=_episode_step_observation)}
        ),
        "value": ObservationGroupCfg(
            terms={"episode_step": ObservationTermCfg(func=_episode_step_observation)}
        ),
    }
    env, backend = _make_env(
        _make_cfg(actions={}, observations=observations),
        reject_pre_step=True,
    )
    try:
        assert env.action_manager.active_terms == []
        assert not env.action_manager.requires_substep_state_feedback
        assert backend.pre_step_control is None
    finally:
        env.close()


def test_state_feedback_action_error_propagates_from_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(
        sim_substeps=1,
        actions={"drive": _FeedbackDriveCfg(entity_name="robot")},
    )
    env, _ = _make_env(cfg)
    env.init_state()
    term = env.action_manager.get_term("drive")

    def fail() -> None:
        raise ValueError("feedback failed")

    monkeypatch.setattr(term, "apply_actions", fail)
    try:
        with pytest.raises(ValueError, match="ActionManager term 'drive'.*feedback failed"):
            env.step(torch.zeros((2, 1), dtype=torch.float32))
    finally:
        env.close()


@pytest.mark.parametrize(
    ("mutate", "error", "match"),
    [
        (
            lambda cfg: setattr(cfg, "policy_observation_group", "missing"),
            KeyError,
            "requests group 'missing'",
        ),
        (
            lambda cfg: setattr(
                cfg.observations["actor"],
                "concatenate_terms",
                False,  # type: ignore[union-attr]
            ),
            ValueError,
            "must concatenate terms",
        ),
        (
            lambda cfg: setattr(cfg, "critic_observation_group", "actor"),
            ValueError,
            "must be different",
        ),
    ],
)
def test_observation_mapping_fails_closed(mutate, error, match: str) -> None:
    cfg = _make_cfg()
    mutate(cfg)
    with pytest.raises(error, match=match):
        _make_env(cfg)


def test_close_closes_owned_resources_without_host_callback() -> None:
    cfg = _make_cfg()
    env, backend = _make_env(cfg)
    assert backend.pre_step_control is None
    env.close()
    assert backend.pre_step_control is None
    assert backend.cleanup_calls == 1
    assert env.trace[-1] == "recorder_close"


# ---------------------------------------------------------------------------
# get_playback_debug_overlays — task-owned overlay discovery (wuji_unilab#21)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class _OverlayCommandCfg(CommandTermCfg):
    def build(self, env) -> CommandTerm:
        return _OverlayCommand(self, env)


class _OverlayCommand(_Command):
    def playback_debug_overlay_getter(self):
        def _get_overlay():
            return [
                [
                    DebugPrimitive(
                        kind="sphere",
                        pos=(float(env_idx), 0.0, 0.0),
                        size=(0.1,),
                    )
                ]
                for env_idx in range(self.num_envs)
            ]

        return _get_overlay


@dataclass(kw_only=True)
class _NoneOverlayCommandCfg(CommandTermCfg):
    def build(self, env) -> CommandTerm:
        return _NoneOverlayCommand(self, env)


class _NoneOverlayCommand(_Command):
    def playback_debug_overlay_getter(self):
        return lambda: None


def _make_overlay_cfg(commands: dict[str, CommandTermCfg]) -> ManagerBasedRlEnvCfg:
    cfg = _make_cfg(include_optional_managers=False)
    cfg.commands = commands
    return cfg


def test_get_playback_debug_overlays_aggregates_term_primitives_per_env() -> None:
    env, _ = _make_env(
        _make_overlay_cfg({"goal": _OverlayCommandCfg(resampling_time_range=(1.0, 1.0))})
    )

    getter = env.get_playback_debug_overlays()

    assert getter is not None
    overlays = getter()
    assert overlays is not None
    assert len(overlays) == env.num_envs
    assert overlays[0][0].kind == "sphere"
    assert overlays[0][0].pos == (0.0, 0.0, 0.0)
    assert overlays[1][0].pos == (1.0, 0.0, 0.0)


def test_get_playback_debug_overlays_merges_multiple_terms_per_env() -> None:
    cfg = _make_overlay_cfg(
        {
            "goal": _OverlayCommandCfg(resampling_time_range=(1.0, 1.0)),
            "extra": _OverlayCommandCfg(resampling_time_range=(1.0, 1.0)),
        }
    )
    env, _ = _make_env(cfg)

    getter = env.get_playback_debug_overlays()

    assert getter is not None
    overlays = getter()
    assert overlays is not None
    assert [primitive.kind for primitive in overlays[0]] == ["sphere", "sphere"]


def test_get_playback_debug_overlays_skips_terms_without_provider() -> None:
    cfg = _make_overlay_cfg(
        {
            "plain": _CommandCfg(resampling_time_range=(1.0, 1.0)),
            "goal": _OverlayCommandCfg(resampling_time_range=(1.0, 1.0)),
        }
    )
    env, _ = _make_env(cfg)

    getter = env.get_playback_debug_overlays()

    assert getter is not None
    overlays = getter()
    assert overlays is not None
    assert len(overlays[0]) == 1


def test_get_playback_debug_overlays_returns_none_without_providers() -> None:
    env, _ = _make_env()

    assert env.get_playback_debug_overlays() is None


def test_get_playback_debug_overlays_returns_none_with_null_command_manager() -> None:
    env, _ = _make_env(_make_cfg(include_optional_managers=False))

    assert isinstance(env.command_manager, NullCommandManager)
    assert env.get_playback_debug_overlays() is None


def test_get_playback_debug_overlays_frame_is_none_when_all_terms_return_none() -> None:
    env, _ = _make_env(
        _make_overlay_cfg({"idle": _NoneOverlayCommandCfg(resampling_time_range=(1.0, 1.0))})
    )

    getter = env.get_playback_debug_overlays()

    assert getter is not None
    assert getter() is None


def test_manager_tensor_runtime_switch_is_removed() -> None:
    assert not hasattr(ManagerBasedRlEnvCfg(), "tensor_runtime")
    assert not hasattr(ManagerBasedRlEnvCfg(), "tensor_runtime_device")
    assert not hasattr(ManagerBasedRlEnvCfg(), "manager_torch_device")


def test_manager_publication_rejects_numpy_results() -> None:
    env = object.__new__(ManagerBasedRlEnv)
    device = torch.device("cpu")
    object.__setattr__(env, "_device", device)

    with pytest.raises(TypeError, match="public results must be torch.Tensor"):
        env._manager_tensor(np.ones((2, 1), dtype=np.float32), dtype=torch.float32)

    values = torch.ones((2, 1), dtype=torch.float64)
    published = env._manager_tensor(values, dtype=torch.float32)
    assert published.dtype == torch.float32
    assert published.data_ptr() != values.data_ptr()


def test_manager_public_outputs_do_not_alias_reset_flags() -> None:
    env = object.__new__(ManagerBasedRlEnv)
    object.__setattr__(env, "_device", torch.device("cpu"))
    env._all_env_reset_mask = torch.ones(3, dtype=torch.bool)
    env.reset_terminated = torch.tensor((True, False, True))
    env.reset_time_outs = torch.tensor((False, True, False))
    terminated = env._manager_tensor(env.reset_terminated, dtype=torch.bool)
    truncated = env._manager_tensor(env.reset_time_outs, dtype=torch.bool)
    if terminated is env.reset_terminated:
        terminated = terminated.clone()
    if truncated is env.reset_time_outs:
        truncated = truncated.clone()

    assert terminated.data_ptr() != env.reset_terminated.data_ptr()
    assert truncated.data_ptr() != env.reset_time_outs.data_ptr()
    torch.testing.assert_close(terminated, env.reset_terminated)
    torch.testing.assert_close(truncated, env.reset_time_outs)


def test_manager_tensor_preserves_compatible_result_storage() -> None:
    env = object.__new__(ManagerBasedRlEnv)
    object.__setattr__(env, "_device", torch.device("cpu"))
    values = {"obs": torch.ones((2, 3), dtype=torch.float32), "critic": torch.ones((2, 1))}

    # The conversion helper preserves compatible results; the eager publication
    # boundary separately clones any result that still aliases its source.
    assert env._manager_tensor(values["obs"], dtype=torch.float32) is values["obs"]


@pytest.mark.parametrize("noise", [None, ConstantNoiseCfg(bias=0.0)])
def test_eager_public_step_outputs_survive_later_steps(noise: ConstantNoiseCfg | None) -> None:
    def episode_observation(env: _TestEnv) -> torch.Tensor:
        return env.episode_length_buf[:, None].to(dtype=torch.float32)

    def critic_action_observation(env: _TestEnv) -> torch.Tensor:
        return env.action_manager.action.to(dtype=torch.float32)

    cfg = _make_cfg(
        observations={
            "actor": ObservationGroupCfg(
                terms={"action": ObservationTermCfg(func=mdp.last_action, noise=noise)}
            ),
            "value": ObservationGroupCfg(
                terms={
                    "episode": ObservationTermCfg(func=episode_observation),
                    "action": ObservationTermCfg(func=critic_action_observation),
                }
            ),
        }
    )
    # Keep all five rows on one episode so the first observation remains
    # semantically distinct from later publications.
    cfg.max_episode_seconds = 100.0
    env, _backend = _make_env(cfg)
    try:
        env.reset()
        actions = [
            torch.tensor([[0.25], [0.5]]),
            torch.tensor([[0.5], [0.25]]),
            torch.tensor([[-0.25], [-0.5]]),
            torch.tensor([[-0.5], [-1.0]]),
            torch.tensor([[1.0], [0.0]]),
        ]
        published: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
        for action in actions:
            state = env.step(action)
            current = {
                **state.obs,
                "reward": state.reward,
                "terminated": state.terminated,
                "truncated": state.truncated,
            }
            published.append((current, {name: value.clone() for name, value in current.items()}))
            assert state.obs["obs"].data_ptr() != env.action_manager.action.data_ptr()
            assert state.reward.data_ptr() != env.reward_buf.data_ptr()
            assert state.terminated.data_ptr() != env.reset_terminated.data_ptr()
            assert state.truncated.data_ptr() != env.reset_time_outs.data_ptr()

        for group in ("obs", "critic"):
            pointers = [current[group].data_ptr() for current, _ in published]
            assert len(set(pointers)) == len(pointers)
        for index, (current, snapshot) in enumerate(published):
            for name, value in current.items():
                torch.testing.assert_close(value, snapshot[name], msg=f"step {index} {name}")
        env.reset()
        for name, value in published[0][0].items():
            torch.testing.assert_close(value, published[0][1][name], msg=f"reset {name}")
        manager_action = env.action_manager.action.clone()
        published[0][0]["obs"].fill_(-100.0)
        torch.testing.assert_close(env.action_manager.action, manager_action)
    finally:
        env.close()


class _RecordingResetOwner(ResetOwner):
    def __init__(self, cfg: ResetOwnerCfg, env) -> None:
        super().__init__(cfg, env)
        self.transaction_ids: list[torch.Tensor] = []
        self.committed_ids: list[torch.Tensor] = []

    def reset_transaction(self, env_ids: torch.Tensor) -> dict[str, float]:
        self.transaction_ids.append(env_ids.clone())
        return {}

    def reset_committed(self, env_ids: torch.Tensor) -> dict[str, float]:
        self.committed_ids.append(env_ids.clone())
        self._env.action_manager.clear_action_state(env_ids)
        return {}


@dataclass(kw_only=True)
class _RecordingResetOwnerCfg(ResetOwnerCfg):
    def build(self, env) -> _RecordingResetOwner:
        return _RecordingResetOwner(self, env)


def test_reset_owner_replaces_command_and_post_commit_state_passes() -> None:
    cfg = _make_cfg()
    cfg.reset_owners = {
        "motion": _RecordingResetOwnerCfg(
            func=_RecordingResetOwner,
            command_name="target",
            owns_observation_reset=False,
        )
    }
    env, _backend = _make_env(cfg)
    env.reset()
    owner = env.reset_owner_manager.owner
    assert isinstance(owner, _RecordingResetOwner)

    original_command_reset = env.command_manager.reset
    original_action_reset = env.action_manager.reset
    original_metric_reset = env.metrics_manager.reset
    command_resets = 0
    action_resets = 0
    metric_resets = 0
    initial_owner_transactions = len(owner.transaction_ids)
    initial_owner_commits = len(owner.committed_ids)

    def count_command_reset(env_ids):
        nonlocal command_resets
        command_resets += 1
        return original_command_reset(env_ids)

    def count_action_reset(env_ids):
        nonlocal action_resets
        action_resets += 1
        return original_action_reset(env_ids)

    def count_metric_reset(env_ids):
        nonlocal metric_resets
        metric_resets += 1
        return original_metric_reset(env_ids)

    env.command_manager.reset = count_command_reset  # type: ignore[method-assign]
    env.action_manager.reset = count_action_reset  # type: ignore[method-assign]
    env.metrics_manager.reset = count_metric_reset  # type: ignore[method-assign]
    env_ids = torch.tensor([1], dtype=torch.int64)
    env.reset(env_ids)

    assert command_resets == 0
    assert action_resets == 0
    assert metric_resets == 0
    assert len(owner.transaction_ids) == initial_owner_transactions + 1
    torch.testing.assert_close(owner.transaction_ids[-1], env_ids)
    assert len(owner.committed_ids) == initial_owner_commits + 1
    torch.testing.assert_close(owner.committed_ids[-1], env_ids)
    timing = env.state.info["timing"]
    assert timing["reset_done_command_term_count"] == 1.0
    assert timing["reset_done_manager_reset_count"] == 5.0
    env.close()


def test_selected_reset_publishes_cleared_action_observation() -> None:
    """Post-reset observations must not expose a terminated episode's action."""
    env, _backend = _make_env(_make_cfg(auto_reset=False))
    try:
        env.reset()
        env.step(torch.tensor([[0.25], [0.75]], dtype=torch.float32))

        reset_obs, _info = env.reset(env_ids=torch.tensor([1], dtype=torch.int64))

        torch.testing.assert_close(reset_obs["obs"][0, 1], torch.tensor(0.25))
        torch.testing.assert_close(reset_obs["obs"][1, 1], torch.tensor(0.0))
    finally:
        env.close()


def test_autoreset_empty_partial_and_full_masks_share_one_fixed_width_lifecycle() -> None:
    """Eager autoreset invokes the lifecycle only for a non-empty done mask."""
    cfg = _make_cfg()
    cfg.terminations = {
        "selective": TerminationTermCfg(
            func=lambda env: torch.full((env.num_envs,), env.step_counter == 2, dtype=torch.bool),
        ),
        "time_out": None,
    }
    cfg.max_episode_seconds = 10.0
    env, _backend = _make_env(cfg)
    env.init_state()
    command = env.command_manager.get_term("target")
    assert isinstance(command, _Command)
    command.reset_masks.clear()
    recorder_traces_before = len(env.trace)

    first = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
    second = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))
    third = env.step(torch.zeros((2, 1), dtype=torch.float32, device=env.device))

    observed = [mask.tolist() for mask in command.reset_masks]
    # The term's construction/reset lifecycle may append its bootstrap mask;
    # after clearing, only the third step consumes reset RNG.
    assert [mask for mask in observed if any(mask)] == [[True, True], [True, True]]
    assert first.final_observation is None
    assert second.final_observation is None
    assert third.final_observation is not None
    trace = env.trace[recorder_traces_before:]
    assert trace.count(("pre_reset", [])) == 0
    assert trace.count(("post_reset", [])) == 0
    assert ("pre_reset", [0, 1]) in trace
    assert ("post_reset", [0, 1]) in trace
    assert trace.count("post_step") == 3
    env.close()


def test_autoreset_mask_widths_match_termination_masks() -> None:
    cfg = _make_cfg()
    cfg.terminations = {"selective": TerminationTermCfg(func=_selective_failure)}
    env, _backend = _make_env(cfg)
    env.init_state()
    command = env.command_manager.get_term("target")
    assert isinstance(command, _Command)
    command.reset_masks.clear()

    for step in range(3):
        actions = torch.tensor(
            [[0.9 if (step + row) % 3 == 0 else 0.0] for row in range(2)],
            dtype=torch.float32,
            device=env.device,
        )
        env.step(actions)

    observed = [mask.tolist() for mask in command.reset_masks]
    assert observed[:4] == [
        [False, False],
        [True, False],
        [True, False],
        [False, False],
    ]
    assert observed[4:]
    env.close()


def _selective_failure(env: _TestEnv) -> torch.Tensor:
    return env.action_manager.action[:, 0] > 0.8


def test_reward_log_publication_is_interval_boundary_only() -> None:
    env, _backend = _make_env(_make_cfg(include_optional_managers=False))
    env.reset()
    env.step(torch.tensor([[0.25], [0.75]], dtype=torch.float32))

    assert env._reward_log_names == ("track",)
    assert isinstance(env._reward_log_means, torch.Tensor)
    assert env._reward_log_means.shape == (1,)
    assert "reward/track" not in env.state.info["log"]

    published = env.publish_reward_log()

    assert published["reward/track"] == pytest.approx(0.5)
    assert "reward/track" not in env.state.info["log"]
    env.close()


def test_manager_action_verdict_is_recorded_once_by_owner() -> None:
    env, _backend = _make_env(_make_cfg(include_optional_managers=False))
    env.init_state()
    original_record = env.action_manager.record_public_action_finite
    calls: list[torch.Tensor] = []

    def record(actions: torch.Tensor) -> None:
        calls.append(actions)
        original_record(actions)

    env.action_manager.record_public_action_finite = record  # type: ignore[method-assign]
    actions = torch.zeros((2, 1), dtype=torch.float32, device=env.device)
    env.step(actions)

    assert len(calls) == 1
    assert calls[0] is actions
    assert env.action_manager._action_finite_valid.item() is True
    env.close()


def test_manager_public_action_verdict_reuses_owner_record() -> None:
    env, _backend = _make_env(_make_cfg(include_optional_managers=False))
    env.init_state()
    calls: list[torch.Tensor] = []
    original_process = env.action_manager.process_action

    def record_calls(actions: torch.Tensor, *, reuse_recorded_verdict: bool = False) -> None:
        calls.append(actions)
        original_process(actions, reuse_recorded_verdict=reuse_recorded_verdict)

    env.action_manager.process_action = record_calls  # type: ignore[method-assign]
    actions = torch.zeros((2, 1), dtype=torch.float32, device=env.device)
    env._action_finite_valid.fill_(False)
    env.step(actions)

    assert len(calls) == 1
    assert calls[0] is actions
    assert env.action_manager._action_finite_valid.item() is True
    env.close()


def test_extracted_state_update_body_preserves_eager_owner_order() -> None:
    """The no-reset state body exposes the exact eager owner execution order."""
    cfg = _make_cfg(
        include_optional_managers=False, metrics={"progress": MetricsTermCfg(func=_metric)}
    )
    cfg.events = {}
    env, _backend = _make_env(cfg)
    env.init_state()
    actions = torch.zeros((2, 1), dtype=torch.float32, device=env.device)
    env.step(actions)

    calls: list[str] = []
    originals = {
        "episode_steps": env._advance_episode_steps,
        "termination": env._compute_termination_and_reset_flags,
        "reward": env._compute_rewards,
        "metrics": env._compute_metrics,
        "events": env._apply_runtime_events,
        "command": env._compute_commands,
        "command_post": env._post_compute_commands,
        "observations": env._compute_observations,
    }

    def bind(name: str, owner):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return owner(*args, **kwargs)

        return wrapper

    for name, owner in originals.items():
        setattr(env, _method_name(name), bind(name, owner))

    state = env.step(actions)

    assert calls == [
        "episode_steps",
        "termination",
        "reward",
        "metrics",
        "events",
        "command",
        "command_post",
        "observations",
    ]
    assert state.terminated.shape == (2,)
    assert state.truncated.shape == (2,)
    assert state.reward.shape == (2,)
    assert set(state.obs) == set(env.obs_groups_spec)
    env.close()


def _method_name(name: str) -> str:
    return {
        "episode_steps": "_advance_episode_steps",
        "termination": "_compute_termination_and_reset_flags",
        "reward": "_compute_rewards",
        "metrics": "_compute_metrics",
        "events": "_apply_runtime_events",
        "command": "_compute_commands",
        "command_post": "_post_compute_commands",
        "observations": "_compute_observations",
    }[name]


def test_env_reset_backfills_history_terms_without_touching_other_rows() -> None:
    """End-to-end: partial env reset backfills temporal terms for reset rows only."""
    cfg = _make_cfg(
        observations={
            "actor": ObservationGroupCfg(
                terms={"policy": ObservationTermCfg(func=_policy_obs, history_length=3)}
            ),
            "value": ObservationGroupCfg(terms={"critic": ObservationTermCfg(func=_critic_obs)}),
        },
    )
    cfg.terminations = {"failure": TerminationTermCfg(func=_failure)}
    env, _backend = _make_env(cfg, num_envs=4)
    obs, _ = env.reset()
    assert obs["obs"].shape == (4, 6)
    assert env.obs_groups_spec == {"obs": 6, "critic": 1}

    actions = torch.zeros((4, 1), dtype=torch.float32)
    for _ in range(3):
        env.step(actions)
    history_buffer = env.observation_manager._group_obs_term_history_buffer["actor"]["policy"]
    history_before = history_buffer.buffer.clone()

    ids = torch.tensor([1], dtype=torch.int64, device=env.device)
    obs, _ = env.reset(ids)

    keep = torch.tensor([0, 2, 3])
    history_after = history_buffer.buffer
    torch.testing.assert_close(history_after[keep], history_before[keep])
    reset_slots = history_after[1]
    torch.testing.assert_close(reset_slots, reset_slots[-1].expand_as(reset_slots))
    # The public reset observation publishes the backfilled history for the
    # reset row (episode length zeroed by the reset, action still zero).
    torch.testing.assert_close(obs["obs"][1].reshape(3, 2), reset_slots)
    torch.testing.assert_close(reset_slots[-1], torch.zeros(2))
    env.close()


def test_factory_accepts_explicit_task_subclass(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(root_body_name="base", actuator_names=("motor",))
    backend = _FakeBackend(2)
    monkeypatch.setattr(manager_env_module, "create_backend", lambda *a, **k: backend)

    class TaskEnv(ManagerBasedRlEnv):
        def __init__(self, received_cfg, received_backend, received_num_envs):
            self.received = (received_cfg, received_backend, received_num_envs)

    result = make_manager_based_rl_env(cfg, num_envs=2, env_cls=TaskEnv)
    assert type(result) is TaskEnv
    assert result.received == (cfg, backend, 2)
    assert backend.cleanup_calls == 0


@pytest.mark.parametrize("env_cls", [object, lambda *a: None, 42])
def test_factory_rejects_invalid_task_class_before_allocation(monkeypatch, env_cls) -> None:
    def reject_backend(*args, **kwargs):
        raise AssertionError("invalid owner must not allocate a backend")

    monkeypatch.setattr(manager_env_module, "create_backend", reject_backend)
    with pytest.raises(TypeError, match="env_cls"):
        make_manager_based_rl_env(_make_cfg(include_optional_managers=False), env_cls=env_cls)


def test_factory_cleans_backend_when_task_subclass_fails(monkeypatch) -> None:
    cfg = _make_cfg(include_optional_managers=False)
    assert cfg.scene is not None
    cfg.scene.entities["robot"] = EntityCfg(root_body_name="base", actuator_names=("motor",))
    backend = _FakeBackend(2)
    monkeypatch.setattr(manager_env_module, "create_backend", lambda *a, **k: backend)

    class FailingTaskEnv(ManagerBasedRlEnv):
        def __init__(self, cfg, backend, num_envs):
            raise RuntimeError("task construction failed")

    with pytest.raises(RuntimeError, match="task construction failed"):
        make_manager_based_rl_env(cfg, num_envs=2, env_cls=FailingTaskEnv)
    assert backend.cleanup_calls == 1
