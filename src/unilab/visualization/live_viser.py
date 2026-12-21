# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false
"""Low-overhead live Viser visualization during RL training.

Streams a bounded subset of training environments to a browser ``viser`` server
without stalling training:

- Zero-overhead fast path when no browser clients are connected or rendering is
  paused in the UI (no physics snapshot, ``mj_kinematics``, or WebSocket send).
- Wall-clock FPS throttling decoupled from simulation step rate.
- Non-blocking single-slot background thread for ``mj_kinematics`` and Viser
  scene updates, dropping intermediate frames when busy.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import mujoco
import numpy as np
import viser
from omegaconf import DictConfig, OmegaConf
from unisim.visualization.render_many import get_grid_offsets

from unilab.visualization.playback_state import assert_physics_state_playback_supported
from unilab.visualization.viser_playback import _load_env_playback_model
from unilab.visualization.viser_scene import (
    MujocoViserBatchScene,
    MujocoViserScene,
    build_visible_env_indices,
)

SUPPORTED_LIVE_RENDER_MODES: tuple[str, ...] = ("none", "viser")


@dataclass(frozen=True)
class LiveViserCfg:
    """Picklable configuration for live Viser visualization during training."""

    port: int = 8080
    host: str = "0.0.0.0"
    max_envs: int = 16
    env_idx: int = 0
    display_mode: str = "all"
    fps: float = 20.0
    render_spacing: float = 1.0
    entrypoint: str = "live viser"

    def __post_init__(self) -> None:
        if int(self.port) < 0:
            raise ValueError(f"viser.port must be >= 0, got {self.port!r}")
        if int(self.max_envs) < 1:
            raise ValueError(f"viser.max_envs must be >= 1, got {self.max_envs!r}")
        if int(self.env_idx) < 0:
            raise ValueError(f"viser.env_idx must be >= 0, got {self.env_idx!r}")
        if str(self.display_mode) not in {"all", "single"}:
            raise ValueError(
                f"viser.display_mode must be 'all' or 'single', got {self.display_mode!r}"
            )
        if float(self.fps) <= 0.0:
            raise ValueError(f"viser.fps must be > 0, got {self.fps!r}")


def normalize_live_render_mode(live_render_mode: str | None) -> str:
    """Normalize and validate ``training.live_render_mode`` (fail closed)."""
    if live_render_mode is None or str(live_render_mode).strip() == "":
        return "none"
    normalized = str(live_render_mode).strip().lower()
    if normalized not in SUPPORTED_LIVE_RENDER_MODES:
        raise ValueError(
            f"Unsupported training.live_render_mode={live_render_mode!r}; "
            f"expected one of {', '.join(SUPPORTED_LIVE_RENDER_MODES)}"
        )
    return normalized


def resolve_live_viser_cfg(
    cfg: DictConfig, *, entrypoint: str = "live viser"
) -> LiveViserCfg | None:
    """Resolve :class:`LiveViserCfg` from Hydra config, or ``None`` when disabled."""
    if (
        normalize_live_render_mode(
            OmegaConf.select(cfg, "training.live_render_mode", default="none")
        )
        != "viser"
    ):
        return None
    raw_port = OmegaConf.select(cfg, "viser.port", default=8080)
    raw_host = OmegaConf.select(cfg, "viser.host", default="0.0.0.0")
    raw_max_envs = OmegaConf.select(cfg, "viser.max_envs", default=16)
    raw_env_idx = OmegaConf.select(cfg, "viser.env_idx", default=0)
    raw_mode = OmegaConf.select(cfg, "viser.display_mode", default="all")
    raw_fps = OmegaConf.select(cfg, "viser.fps", default=20.0)
    raw_spacing = OmegaConf.select(cfg, "training.render_spacing", default=1.0)
    return LiveViserCfg(
        port=8080 if raw_port is None else int(raw_port),
        host="0.0.0.0" if not raw_host else str(raw_host),
        max_envs=16 if raw_max_envs is None else int(raw_max_envs),
        env_idx=0 if raw_env_idx is None else int(raw_env_idx),
        display_mode="all" if raw_mode is None else str(raw_mode),
        fps=20.0 if raw_fps is None else float(raw_fps),
        render_spacing=1.0 if raw_spacing is None else float(raw_spacing),
        entrypoint=entrypoint,
    )


def _apply_state_row(
    layout: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state_row: np.ndarray,
    mocap_row: tuple[np.ndarray, np.ndarray] | None,
) -> None:
    """Apply one detached physics-state row to ``data`` and run ``mj_kinematics``."""
    parts = layout.split_state(state_row)
    data.time = float(parts.time)
    data.qpos[:] = parts.qpos
    if model.nmocap:
        data.mocap_pos[:] = mocap_row[0] if mocap_row is not None else parts.mocap_pos
        data.mocap_quat[:] = mocap_row[1] if mocap_row is not None else parts.mocap_quat
    mujoco.mj_kinematics(model, data)


class LiveViserViewer:
    """Non-blocking browser Viser viewer attached to a live training environment."""

    def __init__(
        self,
        env: Any,
        cfg: LiveViserCfg,
        *,
        server_factory: Callable[..., Any] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        assert_physics_state_playback_supported(env, entrypoint=cfg.entrypoint)
        self._env = env
        self._cfg = cfg
        self._log = log
        self._closed = False
        self._paused_rendering = False
        self._min_interval = 1.0 / float(cfg.fps)
        self._last_publish_t = 0.0

        num_envs = int(env.num_envs)
        max_visible = min(int(cfg.max_envs), num_envs)
        self._visible_env_indices = build_visible_env_indices(num_envs, max_visible)
        self._selected_slot = min(int(cfg.env_idx), max_visible - 1)
        self._display_mode = cfg.display_mode

        self._layout = env.get_physics_state_layout()
        self._models = [_load_env_playback_model(env, int(i)) for i in self._visible_env_indices]
        self._data = [mujoco.MjData(m) for m in self._models]
        caps = env.play_capabilities
        self._mocap_via_contract = False
        for m in self._models:
            if m.nq != self._layout.nq or m.nv != self._layout.nv:
                raise ValueError(
                    f"Playback model dimensions (nq={m.nq}, nv={m.nv}) do not match "
                    f"physics-state layout (nq={self._layout.nq}, nv={self._layout.nv})"
                )
            if m.nmocap:
                if caps.supports_mocap_playback:
                    self._mocap_via_contract = True
                elif self._layout.nmocap != m.nmocap:
                    raise NotImplementedError(
                        f"Snapshots do not carry {m.nmocap} mocap bodies and backend "
                        "does not declare supports_mocap_playback"
                    )

        offsets_xy = np.asarray(
            get_grid_offsets(len(self._visible_env_indices), spacing=cfg.render_spacing),
            dtype=np.float64,
        )
        self._offsets = np.column_stack((offsets_xy, np.zeros(len(offsets_xy), dtype=np.float64)))
        first = self._models[0]
        self._matching_models = all(
            m.ngeom == first.ngeom
            and np.array_equal(m.geom_type, first.geom_type)
            and np.array_equal(m.geom_size, first.geom_size)
            and np.array_equal(m.geom_dataid, first.geom_dataid)
            and np.array_equal(m.geom_rgba, first.geom_rgba)
            and np.array_equal(m.geom_group, first.geom_group)
            for m in self._models[1:]
        )

        factory = server_factory if server_factory is not None else viser.ViserServer
        self._server = factory(host=cfg.host, port=int(cfg.port))

        self._client_lock = threading.Lock()
        self._client_count = 0
        self._connect_seq = 0
        self._last_connect_seq = 0
        self._gui_lock = threading.Lock()
        self._supports_client_hooks = hasattr(self._server, "on_client_connect") and hasattr(
            self._server, "on_client_disconnect"
        )
        self._pub_cond = threading.Condition()
        self._pub_stop = False
        self._pub_busy = False
        self._scene_rebuild_requested = False
        self._pub_pending: tuple[str, int, np.ndarray, tuple[Any, ...] | None] | None = None
        self._scene_entries: list[dict[str, Any]] = []

        try:
            if self._supports_client_hooks:

                @self._server.on_client_connect
                def _on_connect(_client: Any) -> None:
                    with self._client_lock:
                        get_clients = getattr(self._server, "get_clients", None)
                        self._client_count = (
                            len(get_clients()) if callable(get_clients) else self._client_count + 1
                        )
                        self._connect_seq += 1

                @self._server.on_client_disconnect
                def _on_disconnect(_client: Any) -> None:
                    with self._client_lock:
                        get_clients = getattr(self._server, "get_clients", None)
                        self._client_count = (
                            len(get_clients())
                            if callable(get_clients)
                            else max(0, self._client_count - 1)
                        )

            self._setup_gui()
            self._scene_entries = self._build_scene_entries(self._display_mode, self._selected_slot)
            bound_port = (
                int(self._server.get_port()) if hasattr(self._server, "get_port") else int(cfg.port)
            )
            self._log(
                f"[live_viser] Live viewer at http://localhost:{bound_port} "
                f"({len(self._visible_env_indices)}/{num_envs} envs, max {cfg.fps:.0f} Hz; "
                "idle until browser connects)"
            )
        except Exception:
            self._close_resources()
            raise

        self._pub_thread = threading.Thread(
            target=self._publish_loop, name="unilab-live-viser", daemon=True
        )
        try:
            self._pub_thread.start()
        except Exception:
            self._close_resources()
            raise

    def _setup_gui(self) -> None:
        """Register pause, display mode, env selector, and FPS controls."""
        gui = getattr(self._server, "gui", None)
        if gui is None:
            return
        env_options = tuple(f"env_{i}" for i in range(len(self._visible_env_indices)))
        with gui.add_folder("Live Training"):
            pause_cb = gui.add_checkbox("Pause Rendering", initial_value=False)
            display_dd = gui.add_dropdown(
                "Display", options=("all", "single"), initial_value=self._display_mode
            )
            env_dd = gui.add_dropdown(
                "Environment", options=env_options, initial_value=env_options[self._selected_slot]
            )
            fps_slider = gui.add_slider(
                "Max FPS",
                min=1.0,
                max=60.0,
                step=1.0,
                initial_value=float(np.clip(self._cfg.fps, 1.0, 60.0)),
            )
        env_dd.disabled = self._display_mode == "all"

        @pause_cb.on_update
        def _on_pause(_event: Any) -> None:
            with self._gui_lock:
                self._paused_rendering = bool(pause_cb.value)

        @fps_slider.on_update
        def _on_fps(_event: Any) -> None:
            with self._gui_lock:
                self._min_interval = 1.0 / max(1.0, float(fps_slider.value))

        @display_dd.on_update
        def _on_display(_event: Any) -> None:
            with self._gui_lock:
                mode = str(display_dd.value)
                env_dd.disabled = mode == "all"
                with self._pub_cond:
                    self._display_mode = mode
                    self._scene_rebuild_requested = True
                    self._pub_cond.notify()

        @env_dd.on_update
        def _on_env(_event: Any) -> None:
            with self._gui_lock:
                slot = int(str(env_dd.value).split("_")[1])
                with self._pub_cond:
                    self._selected_slot = min(max(0, slot), len(self._visible_env_indices) - 1)
                    if self._display_mode == "single":
                        self._scene_rebuild_requested = True
                        self._pub_cond.notify()

    def _build_scene_entries(self, mode: str, selected_slot: int) -> list[dict[str, Any]]:
        """Build Viser scene handles for single-env or batched multi-env display."""
        if mode == "single":
            return [
                {
                    "batch": False,
                    "slot": selected_slot,
                    "scene": MujocoViserScene(
                        self._server,
                        self._models[selected_slot],
                        name_prefix="/mujoco/live/single",
                    ),
                }
            ]
        if self._matching_models:
            return [
                {
                    "batch": True,
                    "scene": MujocoViserBatchScene(
                        self._server,
                        self._models,
                        name_prefix="/mujoco/live/batch",
                        position_offsets=self._offsets,
                        render_plane=True,
                        cast_shadow=False,
                        receive_shadow=False,
                    ),
                }
            ]
        return [
            {
                "batch": False,
                "slot": slot,
                "scene": MujocoViserScene(
                    self._server,
                    model,
                    name_prefix=f"/mujoco/live/env_{slot}",
                    position_offset=(
                        float(self._offsets[slot, 0]),
                        float(self._offsets[slot, 1]),
                        float(self._offsets[slot, 2]),
                    ),
                    render_plane=(slot == 0),
                ),
            }
            for slot, model in enumerate(self._models)
        ]

    def _close_scene_entries(self) -> None:
        for entry in self._scene_entries:
            entry["scene"].close()
        self._scene_entries = []

    def _close_resources(self) -> None:
        try:
            self._close_scene_entries()
        finally:
            stop = getattr(self._server, "stop", None)
            if callable(stop):
                stop()

    def _has_clients(self) -> bool:
        if self._client_count > 0:
            return True
        if not self._supports_client_hooks and hasattr(self._server, "get_clients"):
            return bool(self._server.get_clients())
        return False

    def on_step(self) -> None:
        """Capture and enqueue a throttled snapshot without blocking training."""
        if self._closed or self._paused_rendering or not self._has_clients():
            return
        connect_seq = self._connect_seq
        new_client = connect_seq != self._last_connect_seq
        now = time.monotonic()
        if not new_client and ((now - self._last_publish_t) < self._min_interval or self._pub_busy):
            return
        self._last_publish_t = now
        self._last_connect_seq = connect_seq

        mode = self._display_mode
        slot = self._selected_slot
        active = (
            self._visible_env_indices[slot : slot + 1]
            if mode == "single"
            else self._visible_env_indices
        )
        rows = np.ascontiguousarray(
            self._env.get_physics_state_snapshot()[active], dtype=np.float64
        )
        mocap_rows = (
            tuple(self._env.get_playback_mocap_state(int(i)) for i in active)
            if self._mocap_via_contract
            else None
        )
        with self._pub_cond:
            if not self._pub_stop:
                self._pub_pending = (mode, slot, rows, mocap_rows)
                self._pub_cond.notify()

    def _publish_loop(self) -> None:
        """Apply queued snapshots with ``mj_kinematics`` and push transforms to Viser."""
        active_mode, active_slot = self._display_mode, self._selected_slot
        try:
            while True:
                with self._pub_cond:
                    while (
                        not self._pub_stop
                        and self._pub_pending is None
                        and not self._scene_rebuild_requested
                    ):
                        self._pub_cond.wait()
                    if self._pub_stop:
                        return
                    rebuild = self._scene_rebuild_requested
                    self._scene_rebuild_requested = False
                    target_mode, target_slot = self._display_mode, self._selected_slot
                    pending = self._pub_pending
                    self._pub_pending = None
                    self._pub_busy = True
                try:
                    if (
                        rebuild
                        or target_mode != active_mode
                        or (target_mode == "single" and target_slot != active_slot)
                    ):
                        self._close_scene_entries()
                        self._scene_entries = self._build_scene_entries(target_mode, target_slot)
                        active_mode, active_slot = target_mode, target_slot
                    if pending is None:
                        continue
                    snap_mode, snap_slot, rows, mocap_rows = pending
                    if snap_mode != active_mode or (
                        snap_mode == "single" and snap_slot != active_slot
                    ):
                        continue
                    if active_mode == "single":
                        data = self._data[active_slot]
                        _apply_state_row(
                            self._layout,
                            self._models[active_slot],
                            data,
                            rows[0],
                            mocap_rows[0] if mocap_rows is not None else None,
                        )
                        self._scene_entries[0]["scene"].update(data)
                    else:
                        for slot, (model, data) in enumerate(
                            zip(self._models, self._data, strict=True)
                        ):
                            _apply_state_row(
                                self._layout,
                                model,
                                data,
                                rows[slot],
                                mocap_rows[slot] if mocap_rows is not None else None,
                            )
                        if len(self._scene_entries) == 1 and self._scene_entries[0].get(
                            "batch", False
                        ):
                            self._scene_entries[0]["scene"].update(self._data)
                        else:
                            for entry in self._scene_entries:
                                entry["scene"].update(self._data[int(entry["slot"])])
                except Exception as exc:  # pragma: no cover - defensive viewer isolation
                    self._log(
                        f"[live_viser] Frame publish error (ignored): {type(exc).__name__}: {exc}"
                    )
                finally:
                    with self._pub_cond:
                        self._pub_busy = False
        finally:
            self._close_resources()

    def close(self) -> None:
        """Signal the publisher to stop and release scene handles and Viser."""
        if self._closed:
            return
        self._closed = True
        with self._pub_cond:
            self._pub_stop = True
            self._pub_pending = None
            self._pub_cond.notify_all()
        if self._pub_thread.is_alive():
            self._pub_thread.join(timeout=2.0)


class LiveViserEnvProxy:
    """Thin env proxy that lazily starts :class:`LiveViserViewer` on first ``step()``.

    Validates playback capability immediately (fail closed) while deferring
    Viser server startup until ``step()`` so 1-env contract probe envs never
    open a server or bind a port.
    """

    def __init__(self, env: Any, cfg: LiveViserCfg) -> None:
        assert_physics_state_playback_supported(env, entrypoint=cfg.entrypoint)
        self._env = env
        self._cfg = cfg
        self._viewer: LiveViserViewer | None = None

    def step(self, actions: Any) -> Any:
        """Step the wrapped env and publish a throttled live Viser frame."""
        state = self._env.step(actions)
        if self._viewer is None:
            self._viewer = LiveViserViewer(self._env, self._cfg)
        self._viewer.on_step()
        return state

    def close(self) -> None:
        """Close the live viewer (if started) and the wrapped env."""
        try:
            if self._viewer is not None:
                self._viewer.close()
                self._viewer = None
        finally:
            self._env.close()

    def cleanup(self) -> None:
        """Close the live viewer and delegate cleanup/close to the wrapped env."""
        try:
            if self._viewer is not None:
                self._viewer.close()
                self._viewer = None
        finally:
            fn = getattr(self._env, "cleanup", None)
            if callable(fn):
                fn()
            else:
                self._env.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


def _make_live_viser_env(
    base_factory: Callable[..., Any],
    viewer_cfg: LiveViserCfg,
    num_envs: int,
    env_cfg_override: Any = None,
) -> LiveViserEnvProxy:
    """Top-level picklable ``EnvFactory`` wrapper for spawn-based collectors."""
    return LiveViserEnvProxy(base_factory(num_envs, env_cfg_override), viewer_cfg)


def wrap_env_factory_with_live_viser(
    env_factory: Callable[..., Any], viewer_cfg: LiveViserCfg
) -> Callable[..., Any]:
    """Return a picklable ``EnvFactory`` whose envs stream to live Viser."""
    return partial(_make_live_viser_env, env_factory, viewer_cfg)


__all__ = [
    "SUPPORTED_LIVE_RENDER_MODES",
    "LiveViserCfg",
    "LiveViserEnvProxy",
    "LiveViserViewer",
    "normalize_live_render_mode",
    "resolve_live_viser_cfg",
    "wrap_env_factory_with_live_viser",
]
