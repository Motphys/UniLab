"""Tests for low-overhead live Viser visualization during RL training."""

from __future__ import annotations

import pickle
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import pytest
from omegaconf import OmegaConf

from unilab.base.base import EnvPlayCapabilities
from unilab.visualization.live_viser import (
    LiveViserCfg,
    LiveViserEnvProxy,
    LiveViserViewer,
    normalize_live_render_mode,
    resolve_live_viser_cfg,
    wrap_env_factory_with_live_viser,
)

_SIMPLE_BOX_XML = """
<mujoco model="live_box">
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1" rgba="0.4 0.4 0.4 1"/>
    <body name="box" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom name="box_geom" type="box" size="0.1 0.1 0.1" rgba="0.2 0.6 0.9 1"/>
    </body>
  </worldbody>
</mujoco>
"""

_MOCAP_XML = """
<mujoco model="live_mocap">
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1"/>
    <body name="target" mocap="true" pos="0 0 0.5">
      <geom type="sphere" size="0.05"/>
    </body>
    <body name="box" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


@dataclass
class _StateParts:
    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray


class _FakeLayout:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.nq = int(model.nq)
        self.nv = int(model.nv)
        self.nmocap = int(model.nmocap)

    def split_state(self, state: np.ndarray) -> _StateParts:
        arr = np.asarray(state, dtype=np.float64)
        idx = 1
        qpos = arr[idx : idx + self.nq]
        idx += self.nq
        qvel = arr[idx : idx + self.nv]
        idx += self.nv
        mocap_pos = (
            arr[idx : idx + 3 * self.nmocap].reshape(self.nmocap, 3)
            if self.nmocap
            else np.empty((0, 3), dtype=np.float64)
        )
        idx += 3 * self.nmocap
        mocap_quat = (
            arr[idx : idx + 4 * self.nmocap].reshape(self.nmocap, 4)
            if self.nmocap
            else np.empty((0, 4), dtype=np.float64)
        )
        return _StateParts(
            time=float(arr[0]),
            qpos=qpos,
            qvel=qvel,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
        )


class _FakeEnv:
    def __init__(
        self,
        xml: str = _SIMPLE_BOX_XML,
        *,
        num_envs: int = 8,
        supports_playback: bool = True,
        supports_mocap: bool = False,
    ) -> None:
        self._model = mujoco.MjModel.from_xml_string(xml)
        self.num_envs = num_envs
        self.play_capabilities = EnvPlayCapabilities(
            supports_physics_state_playback=supports_playback,
            supports_mocap_playback=supports_mocap,
        )
        self._layout = _FakeLayout(self._model)
        self.snapshot_calls = 0
        self.mocap_calls = 0
        self._step = 0

    def get_playback_model(self, env_index: int | None = None) -> mujoco.MjModel:
        del env_index
        return self._model

    def get_physics_state_layout(self) -> _FakeLayout:
        return self._layout

    def get_physics_state_snapshot(self) -> np.ndarray:
        self.snapshot_calls += 1
        self._step += 1
        width = 1 + self._layout.nq + self._layout.nv + 7 * self._layout.nmocap
        batch = np.zeros((self.num_envs, width), dtype=np.float32)
        for env_i in range(self.num_envs):
            batch[env_i, 0] = float(self._step) * 0.02
            batch[env_i, 1] = float(env_i) * 0.1
            batch[env_i, 2] = 0.0
            batch[env_i, 3] = 0.5 + float(self._step) * 0.01
            batch[env_i, 4] = 1.0  # qw
            if self._layout.nmocap:
                base = 1 + self._layout.nq + self._layout.nv
                batch[env_i, base + 2] = 0.75
                batch[env_i, base + 3 * self._layout.nmocap] = 1.0
        return batch

    def get_playback_mocap_state(self, env_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        self.mocap_calls += 1
        pos = np.array([[float(env_index), 0.0, 1.25]], dtype=np.float64)
        quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        return pos, quat


class _FakeControl:
    def __init__(self, initial_value: Any) -> None:
        self.value = initial_value
        self.disabled = False
        self._callbacks: list[Any] = []

    def on_update(self, fn: Any) -> Any:
        self._callbacks.append(fn)
        return fn

    def trigger(self, value: Any) -> None:
        self.value = value
        for cb in list(self._callbacks):
            cb(None)


class _FakeGui:
    def __init__(self) -> None:
        self.controls: dict[str, _FakeControl] = {}

    def add_folder(self, _name: str) -> Any:
        return nullcontext()

    def add_checkbox(self, name: str, initial_value: bool = False) -> _FakeControl:
        ctrl = _FakeControl(initial_value)
        self.controls[name] = ctrl
        return ctrl

    def add_dropdown(self, name: str, options: tuple[str, ...], initial_value: str) -> _FakeControl:
        del options
        ctrl = _FakeControl(initial_value)
        self.controls[name] = ctrl
        return ctrl

    def add_slider(
        self,
        name: str,
        min: float,
        max: float,
        step: float,
        initial_value: float,
    ) -> _FakeControl:
        del min, max, step
        ctrl = _FakeControl(initial_value)
        self.controls[name] = ctrl
        return ctrl


class _FakeHandle:
    def __init__(self, name: str, on_update: Any = None) -> None:
        self.name = name
        self._on_update = on_update
        self.position = (0.0, 0.0, 0.0)
        self.wxyz = (1.0, 0.0, 0.0, 0.0)
        self._batched_positions: np.ndarray | None = None
        self.batched_wxyzs: np.ndarray | None = None
        self.removed = False

    @property
    def batched_positions(self) -> np.ndarray | None:
        return self._batched_positions

    @batched_positions.setter
    def batched_positions(self, value: np.ndarray) -> None:
        self._batched_positions = value
        if self._on_update is not None:
            self._on_update(self)

    def remove(self) -> None:
        self.removed = True


class _FakeScene:
    def __init__(self, on_mesh_update: Any = None) -> None:
        self.handles: dict[str, _FakeHandle] = {}
        self._on_mesh_update = on_mesh_update

    def set_up_direction(self, _axis: str) -> None:
        return None

    def add_grid(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name)
        self.handles[name] = h
        return h

    def add_box(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name, on_update=self._on_mesh_update)
        self.handles[name] = h
        return h

    def add_icosphere(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name, on_update=self._on_mesh_update)
        self.handles[name] = h
        return h

    def add_cylinder(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name, on_update=self._on_mesh_update)
        self.handles[name] = h
        return h

    def add_mesh_trimesh(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name, on_update=self._on_mesh_update)
        self.handles[name] = h
        return h

    def add_mesh_simple(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name, on_update=self._on_mesh_update)
        self.handles[name] = h
        return h

    def add_batched_meshes_simple(self, name: str, **_kwargs: Any) -> _FakeHandle:
        h = _FakeHandle(name, on_update=self._on_mesh_update)
        self.handles[name] = h
        return h


class _FakeViserServer:
    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        on_mesh_update: Any = None,
    ) -> None:
        self.host = host
        self.port = port
        self.gui = _FakeGui()
        self.scene = _FakeScene(on_mesh_update=on_mesh_update)
        self._connect_cbs: list[Any] = []
        self._disconnect_cbs: list[Any] = []
        self._clients: dict[int, Any] = {}
        self._next_client_id = 0
        self.stopped = False

    def get_port(self) -> int:
        return self.port

    def get_clients(self) -> dict[int, Any]:
        return self._clients.copy()

    def atomic(self) -> Any:
        return nullcontext()

    def on_client_connect(self, fn: Any) -> Any:
        self._connect_cbs.append(fn)
        return fn

    def on_client_disconnect(self, fn: Any) -> Any:
        self._disconnect_cbs.append(fn)
        return fn

    def simulate_connect(self) -> None:
        client_id = self._next_client_id
        self._next_client_id += 1
        client = object()
        self._clients[client_id] = client
        for cb in list(self._connect_cbs):
            cb(client)

    def simulate_disconnect(self) -> None:
        if not self._clients:
            return
        client_id, client = next(iter(self._clients.items()))
        del self._clients[client_id]
        for cb in list(self._disconnect_cbs):
            cb(client)

    def stop(self) -> None:
        self.stopped = True


def _wait_for(predicate: Any, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


def test_resolve_live_viser_cfg_defaults_validation_and_pickle() -> None:
    assert normalize_live_render_mode(None) == "none"
    assert normalize_live_render_mode("none") == "none"
    assert normalize_live_render_mode(" Viser ") == "viser"
    with pytest.raises(ValueError, match="Unsupported training.live_render_mode"):
        normalize_live_render_mode("invalid")

    disabled = OmegaConf.create({"training": {"live_render_mode": "none"}})
    assert resolve_live_viser_cfg(disabled) is None

    enabled = OmegaConf.create(
        {
            "training": {"live_render_mode": "viser", "render_spacing": 2.5},
            "viser": {
                "port": 8123,
                "host": "127.0.0.1",
                "max_envs": 8,
                "env_idx": 2,
                "display_mode": "single",
                "fps": 15.0,
            },
        }
    )
    cfg = resolve_live_viser_cfg(enabled, entrypoint="train_rsl_rl")
    assert cfg == LiveViserCfg(
        port=8123,
        host="127.0.0.1",
        max_envs=8,
        env_idx=2,
        display_mode="single",
        fps=15.0,
        render_spacing=2.5,
        entrypoint="train_rsl_rl",
    )
    # Must remain picklable for multiprocessing spawn collectors (APPO/SAC/FlashSAC).
    assert pickle.loads(pickle.dumps(cfg)) == cfg

    # Ephemeral port=0 must be preserved (not coerced to 8080).
    ephemeral = OmegaConf.create({"training": {"live_render_mode": "viser"}, "viser": {"port": 0}})
    resolved_ephemeral = resolve_live_viser_cfg(ephemeral)
    assert resolved_ephemeral is not None and resolved_ephemeral.port == 0

    with pytest.raises(ValueError, match="viser.fps"):
        LiveViserCfg(fps=0.0)
    with pytest.raises(ValueError, match="viser.max_envs"):
        LiveViserCfg(max_envs=0)


def test_live_viser_fails_closed_when_backend_lacks_physics_state_playback() -> None:
    env = _FakeEnv(supports_playback=False)
    with pytest.raises(NotImplementedError, match=r"train_rsl_rl"):
        LiveViserViewer(
            env,
            LiveViserCfg(entrypoint="train_rsl_rl"),
            server_factory=_FakeViserServer,
            log=lambda _msg: None,
        )


def test_live_viser_skips_snapshots_with_no_clients_and_throttles_when_connected() -> None:
    env = _FakeEnv(num_envs=8)
    updates = 0
    update_event = threading.Event()

    def _on_update(_handle: _FakeHandle) -> None:
        nonlocal updates
        updates += 1
        update_event.set()

    servers: list[_FakeViserServer] = []

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port, on_mesh_update=_on_update)
        servers.append(srv)
        return srv

    viewer = LiveViserViewer(
        env,
        LiveViserCfg(max_envs=4, fps=10.0),
        server_factory=_make_server,
        log=lambda _msg: None,
    )
    try:
        server = servers[0]
        # Zero clients: hot path must skip all snapshots.
        for _ in range(200):
            viewer.on_step()
        assert env.snapshot_calls == 0

        # Connecting a browser triggers immediate publish on the next step.
        server.simulate_connect()
        viewer.on_step()
        assert env.snapshot_calls == 1
        assert update_event.wait(timeout=2.0)
        assert updates == 1

        # Rapid steps inside the 1/10s window are throttled.
        for _ in range(50):
            viewer.on_step()
        assert env.snapshot_calls == 1

        # Pausing rendering in UI suppresses snapshots even after interval elapses.
        server.gui.controls["Pause Rendering"].trigger(True)
        time.sleep(0.12)
        viewer.on_step()
        assert env.snapshot_calls == 1

        # Resuming publishes the next frame.
        update_event.clear()
        server.gui.controls["Pause Rendering"].trigger(False)
        viewer.on_step()
        assert env.snapshot_calls == 2
        assert update_event.wait(timeout=2.0)

        # Disconnecting returns immediately to zero-snapshot idle mode.
        server.simulate_disconnect()
        time.sleep(0.12)
        viewer.on_step()
        assert env.snapshot_calls == 2
    finally:
        viewer.close()
        assert servers[0].stopped


def test_live_viser_ignores_stale_connect_callback_after_disconnect() -> None:
    env = _FakeEnv(num_envs=2)
    servers: list[_FakeViserServer] = []

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port)
        servers.append(srv)
        return srv

    viewer = LiveViserViewer(
        env,
        LiveViserCfg(max_envs=2),
        server_factory=_make_server,
        log=lambda _msg: None,
    )
    try:
        server = servers[0]
        server.simulate_connect()
        server.simulate_disconnect()
        for callback in server._connect_cbs:
            callback(object())

        assert viewer._client_count == 0
        viewer.on_step()
        assert env.snapshot_calls == 0
    finally:
        viewer.close()


def test_live_viser_drops_frames_without_blocking_when_publisher_is_busy() -> None:
    env = _FakeEnv(num_envs=4)
    entered_update = threading.Event()
    release_update = threading.Event()
    updates = 0

    def _slow_update(_handle: _FakeHandle) -> None:
        nonlocal updates
        entered_update.set()
        release_update.wait(timeout=2.0)
        updates += 1

    servers: list[_FakeViserServer] = []

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port, on_mesh_update=_slow_update)
        servers.append(srv)
        return srv

    viewer = LiveViserViewer(
        env,
        LiveViserCfg(max_envs=2, fps=1000.0),
        server_factory=_make_server,
        log=lambda _msg: None,
    )
    try:
        servers[0].simulate_connect()
        viewer.on_step()
        assert entered_update.wait(timeout=2.0)

        # While the background thread is blocked in _slow_update, on_step() must
        # drop frames immediately without blocking or taking new snapshots.
        t0 = time.monotonic()
        for _ in range(25):
            viewer.on_step()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1
        assert env.snapshot_calls == 1

        release_update.set()
        _wait_for(lambda: updates == 1 and not viewer._pub_busy)
    finally:
        release_update.set()
        viewer.close()


def test_live_viser_mode_switch_and_mocap_snapshot_on_caller_thread() -> None:
    env = _FakeEnv(xml=_MOCAP_XML, num_envs=4, supports_mocap=True)
    servers: list[_FakeViserServer] = []

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port)
        servers.append(srv)
        return srv

    viewer = LiveViserViewer(
        env,
        LiveViserCfg(max_envs=4, fps=100.0),
        server_factory=_make_server,
        log=lambda _msg: None,
    )
    try:
        server = servers[0]
        server.simulate_connect()
        viewer.on_step()
        # All 4 visible envs fetch mocap state synchronously on caller thread.
        assert env.mocap_calls == 4

        # Switch to single-env mode; next publish only snapshots 1 env.
        server.gui.controls["Display"].trigger("single")
        _wait_for(lambda: "/mujoco/live/single/geom/2" in server.scene.handles)
        time.sleep(0.02)
        viewer.on_step()
        assert env.mocap_calls == 5
    finally:
        viewer.close()


def test_live_viser_gui_callbacks_converge_to_latest_control_value() -> None:
    env = _FakeEnv(num_envs=2)
    servers: list[_FakeViserServer] = []

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port)
        servers.append(srv)
        return srv

    viewer = LiveViserViewer(
        env,
        LiveViserCfg(),
        server_factory=_make_server,
        log=lambda _msg: None,
    )
    original_lock = viewer._gui_lock
    callback_entered = threading.Event()
    release_callback = threading.Event()
    callback_thread_local = threading.local()

    class _GatedLock:
        def __enter__(self) -> Any:
            if getattr(callback_thread_local, "gate", False):
                callback_entered.set()
                release_callback.wait(timeout=2.0)
            return original_lock.__enter__()

        def __exit__(self, *args: Any) -> Any:
            return original_lock.__exit__(*args)

    control = servers[0].gui.controls["Display"]
    callback = control._callbacks[0]

    def _run_first_callback() -> None:
        callback_thread_local.gate = True
        callback(None)

    viewer._gui_lock = _GatedLock()  # type: ignore[assignment]
    first_callback = threading.Thread(target=_run_first_callback)
    try:
        control.value = "single"
        first_callback.start()
        assert callback_entered.wait(timeout=2.0)

        control.value = "all"
        callback(None)
        release_callback.set()
        first_callback.join(timeout=2.0)

        assert not first_callback.is_alive()
        assert control.value == "all"
        assert viewer._display_mode == "all"
    finally:
        release_callback.set()
        first_callback.join(timeout=2.0)
        viewer.close()


def test_live_viser_close_does_not_tear_down_busy_publisher_resources() -> None:
    env = _FakeEnv(num_envs=2)
    entered_update = threading.Event()
    release_update = threading.Event()
    servers: list[_FakeViserServer] = []

    def _slow_update(_handle: _FakeHandle) -> None:
        entered_update.set()
        release_update.wait(timeout=5.0)

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port, on_mesh_update=_slow_update)
        servers.append(srv)
        return srv

    viewer = LiveViserViewer(
        env,
        LiveViserCfg(max_envs=1),
        server_factory=_make_server,
        log=lambda _msg: None,
    )
    close_done = threading.Event()

    def _close_viewer() -> None:
        viewer.close()
        close_done.set()

    closer = threading.Thread(target=_close_viewer)
    try:
        server = servers[0]
        server.simulate_connect()
        viewer.on_step()
        assert entered_update.wait(timeout=2.0)

        closer.start()
        assert close_done.wait(timeout=3.0)
        assert viewer._pub_thread.is_alive()
        assert server.scene.handles
        assert not server.stopped

        release_update.set()
        _wait_for(lambda: not viewer._pub_thread.is_alive() and server.stopped)
        closer.join(timeout=2.0)
        assert not closer.is_alive()
    finally:
        release_update.set()
        closer.join(timeout=3.0)
        viewer.close()


def test_live_viser_initialization_failure_stops_server() -> None:
    servers: list[_FakeViserServer] = []

    def _make_server(host: str, port: int) -> _FakeViserServer:
        srv = _FakeViserServer(host=host, port=port)
        servers.append(srv)
        return srv

    class _FailingViewer(LiveViserViewer):
        def _build_scene_entries(self, mode: str, selected_slot: int) -> list[dict[str, Any]]:
            raise RuntimeError("injected scene failure")

    with pytest.raises(RuntimeError, match="injected scene failure"):
        _FailingViewer(
            _FakeEnv(num_envs=2),
            LiveViserCfg(),
            server_factory=_make_server,
            log=lambda _msg: None,
        )

    assert servers[0].stopped


def test_live_viser_real_server_clean_shutdown() -> None:
    env = _FakeEnv(num_envs=2)
    viewer = LiveViserViewer(
        env,
        LiveViserCfg(host="127.0.0.1", port=0, max_envs=2, fps=20.0),
        log=lambda _msg: None,
    )
    try:
        viewer.on_step()
        assert env.snapshot_calls == 0
    finally:
        viewer.close()
        viewer.close()  # idempotent
        assert not viewer._pub_thread.is_alive()


def _dummy_base_factory(num_envs: int, env_cfg_override: Any = None) -> _FakeEnv:
    del env_cfg_override
    return _FakeEnv(num_envs=num_envs)


def test_live_viser_env_proxy_lazy_starts_on_step_and_factory_is_picklable(monkeypatch) -> None:
    started: list[Any] = []
    closed: list[bool] = []

    class FakeViewer:
        def __init__(self, env: Any, cfg: LiveViserCfg) -> None:
            started.append((env, cfg))
            self.steps = 0

        def on_step(self) -> None:
            self.steps += 1

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr("unilab.visualization.live_viser.LiveViserViewer", FakeViewer)
    env = _FakeEnv(num_envs=4)
    env.step = lambda _a: "stepped"  # type: ignore[attr-defined]
    env.close = lambda: None  # type: ignore[attr-defined]

    # Probe pattern: construct + close without calling step() -> never starts viewer.
    probe_proxy = LiveViserEnvProxy(env, LiveViserCfg(port=0))
    assert started == []
    probe_proxy.close()
    assert started == []

    # Training pattern: first step() starts viewer lazily, close() shuts it down.
    train_proxy = LiveViserEnvProxy(env, LiveViserCfg(port=0))
    assert train_proxy.step(None) == "stepped"
    assert len(started) == 1
    train_proxy.close()
    assert closed == [True]

    # Picklable EnvFactory wrapper survives spawn pickling.
    wrapped = wrap_env_factory_with_live_viser(_dummy_base_factory, LiveViserCfg(port=0))
    restored = pickle.loads(pickle.dumps(wrapped))
    assert isinstance(restored(2, None), LiveViserEnvProxy)
