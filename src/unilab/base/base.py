import abc
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from unisim.backend.base import (
    CameraCfg,
    DebugOverlayGetter,
    DebugPrimitive,
    PlayRenderPlan,
)

from .scene import SceneCfg
from .variants import FixedModelVariantCatalogCfg

PlaybackFrameCallback = Callable[[int, np.ndarray], "np.ndarray | None"]

MAX_RECORD_ENVS = 64
"""Environments the offline recorder may draw in one playback: an 8x8 grid of the 1280x720 frame."""


class RecordGridError(ValueError):
    """A recording asks the offline recorder for more environments than it can draw.

    The entry points let this error fail the command: the request cannot be
    recorded, so continuing would hide a configuration mistake behind a warning.
    """


def check_record_grid(num_envs: int) -> None:
    """Refuse a recorded env grid that is too large to draw and to read.

    The offline recorder draws every environment into one 1280x720 MuJoCo
    scene: one ``mj_forward`` and two scene additions per environment and
    frame in each of its worker processes. The scene holds 10,000 geoms (the
    MuJoCo offscreen renderer default), which a robot scene of about 80
    geoms fills at roughly 120 environments; whatever overflows is dropped
    from the video with a warning. Past :data:`MAX_RECORD_ENVS` an
    environment also keeps less than 160x90 pixels.

    Args:
        num_envs: Environments the recording shows.

    Raises:
        RecordGridError: When ``num_envs`` exceeds :data:`MAX_RECORD_ENVS`.
    """
    if num_envs > MAX_RECORD_ENVS:
        raise RecordGridError(
            f"A recorded playback may show at most {MAX_RECORD_ENVS} environments, got "
            f"{num_envs}: the recorder draws every environment into one 1280x720 frame. "
            "Lower training.play_env_num, or set training.play_render_mode=none and "
            "evaluate without a video."
        )


@dataclass(frozen=True)
class EnvPlayCapabilities:
    """Env-facing play/render capabilities consumed by training entrypoints."""

    supports_native_interactive_renderer: bool = False
    supports_physics_state_playback: bool = False
    supports_native_video_capture: bool = False
    supports_debug_overlay: bool = False
    supports_interactive_debug_overlay: bool = False
    supports_mocap_playback: bool = False


@dataclass
class EnvCfg:
    """
    Config for the environment

    """

    scene: SceneCfg | None = None
    # Task-owned identity selected once during backend construction.  The
    # descriptor remains engine-neutral; UniLab never compiles or opens it.
    fixed_model_variants: FixedModelVariantCatalogCfg | None = None
    sim_dt: float = 0.01
    max_episode_seconds: Optional[float] = None
    ctrl_dt: float = 0.01
    render_spacing: float = 1.0
    render_offset_mode: str = "grid"
    # Gate per-step host PhaseTimer and device ResetDoneDiagnostics off by
    # default to eliminate os.times() syscalls and 33+ GPU clock kernels/step.
    enable_diagnostics: bool = False
    # MotrixSim constraint-solver iterations per step.
    motrix_max_iterations: Optional[int] = 3
    # Explicit CPU block owned by this env's process (Linux affinity only).
    cpu_ids: Optional[list[int]] = None
    # ``mjwarp`` contact/constraint storage capacities.
    mjwarp_nconmax: Optional[int] = None
    mjwarp_njmax: Optional[int] = None
    # Check MJWarp contact/constraint capacity every N physics steps.
    mjwarp_overflow_check_interval: int = 0
    # ``mtxwarp`` uses the rank-local CUDA device and owns its per-world
    # contact and constraint-row storage.
    mtxwarp_device: Optional[str] = None
    mtxwarp_max_contacts: Optional[int] = None
    mtxwarp_max_contact_constraints: Optional[int] = None
    mtxwarp_max_convexhull_pairs: Optional[int] = None

    @property
    def max_episode_steps(self) -> Optional[int]:
        """
        return the max episode steps
        """
        if self.max_episode_seconds is None:
            return None
        return int(self.max_episode_seconds / self.ctrl_dt)

    @property
    def sim_substeps(self) -> int:
        """
        return the number of simulation steps per control step
        """
        return int(round(self.ctrl_dt / self.sim_dt))

    def validate(self):
        """
        validate the config
        """
        if self.sim_dt > self.ctrl_dt:
            raise ValueError("sim_dt must be less than or equal to ctrl_dt")
        if not isinstance(self.enable_diagnostics, bool):
            raise TypeError(
                f"enable_diagnostics must be bool, got {type(self.enable_diagnostics).__name__}"
            )
        if self.fixed_model_variants is not None and not isinstance(
            self.fixed_model_variants, FixedModelVariantCatalogCfg
        ):
            raise TypeError(
                "fixed_model_variants must be FixedModelVariantCatalogCfg or None, "
                f"got {type(self.fixed_model_variants).__name__}"
            )
        for name, value in (
            ("mjwarp_nconmax", self.mjwarp_nconmax),
            ("mjwarp_njmax", self.mjwarp_njmax),
            ("mtxwarp_max_contacts", self.mtxwarp_max_contacts),
            ("mtxwarp_max_contact_constraints", self.mtxwarp_max_contact_constraints),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
        max_convexhull_pairs = self.mtxwarp_max_convexhull_pairs
        if max_convexhull_pairs is not None and (
            isinstance(max_convexhull_pairs, bool)
            or not isinstance(max_convexhull_pairs, int)
            or max_convexhull_pairs < 0
        ):
            raise ValueError(
                "mtxwarp_max_convexhull_pairs must be a non-negative integer "
                f"or None, got {max_convexhull_pairs!r}"
            )
        if self.mtxwarp_device is not None and (
            not isinstance(self.mtxwarp_device, str) or not self.mtxwarp_device.strip()
        ):
            raise ValueError(
                "mtxwarp_device must be a non-empty CUDA device string or None, "
                f"got {self.mtxwarp_device!r}"
            )
        if (
            isinstance(self.mjwarp_overflow_check_interval, bool)
            or not isinstance(self.mjwarp_overflow_check_interval, int)
            or self.mjwarp_overflow_check_interval < 0
        ):
            raise ValueError(
                "mjwarp_overflow_check_interval must be a non-negative integer, "
                f"got {self.mjwarp_overflow_check_interval!r}"
            )
        if self.cpu_ids is not None:
            ids = list(self.cpu_ids)
            if not ids:
                raise ValueError("cpu_ids must be a non-empty sequence of CPU ids or None")
            for cpu_id in ids:
                if isinstance(cpu_id, bool) or not isinstance(cpu_id, int) or cpu_id < 0:
                    raise ValueError(
                        f"cpu_ids entries must be non-negative integers, got {cpu_id!r}"
                    )
            if len(set(ids)) != len(ids):
                raise ValueError(f"cpu_ids entries must be unique, got {ids!r}")


class ABEnv(abc.ABC):
    @property
    def play_capabilities(self) -> EnvPlayCapabilities:
        """Return env-facing play/render capabilities."""
        return EnvPlayCapabilities()

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | PathLike[str] | None,
    ) -> PlayRenderPlan:
        """Resolve high-level playback mode through the backend contract."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not define playback render mode semantics"
        )

    def run_playback(
        self,
        *,
        initialize: Callable[[], Any],
        step: Callable[[Any], Any],
        num_steps: int | None,
        output_video: str | PathLike[str] | None = None,
        render_spacing: float | None = None,
        render_offset_mode: str | None = None,
        headless: bool | None = None,
        record_video: bool | None = None,
        frame_state_getter: Callable[[], np.ndarray] | None = None,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
        debug_overlay_getter: DebugOverlayGetter | None = None,
        on_frame: PlaybackFrameCallback | None = None,
    ) -> str | None:
        """Execute playback through the backend contract.

        ``debug_overlay_getter`` returns per-env sequences of
        :class:`unisim.backend.base.DebugPrimitive` with env-local poses
        (``None`` disables overlays for the frame).  ``on_frame`` is an
        optional ``(frame_index, frame) -> frame | None`` callback applied to
        each recorded frame before it is written to the video.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support playback execution")

    def run_playback_mode(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | PathLike[str] | None,
        initialize: Callable[[], Any],
        step: Callable[[Any], Any],
        render_spacing: float | None = None,
        render_offset_mode: str | None = None,
        frame_state_getter: Callable[[], np.ndarray] | None = None,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
        debug_overlay_getter: DebugOverlayGetter | None = None,
        on_frame: PlaybackFrameCallback | None = None,
        on_plan: Callable[[PlayRenderPlan], None] | None = None,
    ) -> str | None:
        """Resolve configured playback mode and execute it through the backend contract.

        Overlay gating follows the resolved plan mode: ``record`` playback
        requires ``play_capabilities.supports_debug_overlay`` (backends fail
        closed otherwise); ``interactive`` playback requires
        ``supports_interactive_debug_overlay`` — when the backend lacks it the
        getter is dropped with a warning so interactive playback still runs
        without overlays.

        ``camera_kwargs`` is a record/offline camera profile.  Some native
        interactive viewers (for example the Isaac family) fail closed when
        they receive one because the user owns the camera in the window; in
        that case the profile is dropped with a warning and playback retried
        without it, so interactive playback still runs.
        """
        plan = self.resolve_play_render_plan(
            play_render_mode=play_render_mode,
            play_steps=play_steps,
            output_video=output_video,
        )
        if plan.record_video and not self.play_capabilities.supports_native_video_capture:
            # Only the offline recorder draws every environment into one frame; a
            # backend with a native video capture records its own view of the scene.
            check_record_grid(self._recorded_envs(camera_kwargs))
        if on_plan is not None:
            on_plan(plan)
        if plan.mode == "none":
            return None
        if plan.mode == "interactive" and debug_overlay_getter is not None:
            if not self.play_capabilities.supports_interactive_debug_overlay:
                warnings.warn(
                    f"{self.__class__.__name__} backend does not support interactive debug "
                    "overlays; dropping debug_overlay_getter for this interactive playback",
                    stacklevel=2,
                )
                debug_overlay_getter = None
        playback_kwargs: dict[str, Any] = dict(
            initialize=initialize,
            step=step,
            num_steps=plan.num_steps,
            output_video=plan.output_video,
            render_spacing=render_spacing,
            render_offset_mode=render_offset_mode,
            headless=plan.headless,
            record_video=plan.record_video,
            frame_state_getter=frame_state_getter,
            debug_overlay_getter=debug_overlay_getter,
            on_frame=on_frame,
        )
        try:
            return self.run_playback(camera_kwargs=camera_kwargs, **playback_kwargs)
        except NotImplementedError as exc:
            if (
                plan.mode != "interactive"
                or camera_kwargs is None
                or "camera_kwargs" not in str(exc)
            ):
                raise
            warnings.warn(
                f"{self.__class__.__name__} backend does not apply camera_kwargs to its "
                "native interactive viewer; dropping the camera profile for this "
                "interactive playback (adjust the view in the viewer window)",
                stacklevel=2,
            )
            return self.run_playback(camera_kwargs=None, **playback_kwargs)

    def _recorded_envs(self, camera_kwargs: CameraCfg | Mapping[str, Any] | None) -> int:
        """Count the environments a recording draws: all, or a tracked env with its neighbours."""
        camera = CameraCfg.from_kwargs(camera_kwargs)
        if camera.cam_tracking:
            return 1 + max(0, int(camera.cam_tracking_extra_envs))
        return int(self.num_envs)

    @property
    @abc.abstractmethod
    def num_envs(self) -> int:
        """
        return the size of the env if it is vectorized
        """

    @property
    @abc.abstractmethod
    def cfg(self) -> EnvCfg:
        """
        The configuration of the environment
        """

    @property
    @abc.abstractmethod
    def observation_space(self) -> gym.Space:
        """Observation space"""

    @property
    @abc.abstractmethod
    def action_space(self) -> gym.Space:
        """Action space"""

    @property
    @abc.abstractmethod
    def obs_groups_spec(self) -> dict[str, int]:
        """Map from observation group name to its dimension."""

    @property
    @abc.abstractmethod
    def state(self) -> Any:
        """Current environment state (None before first reset)"""

    @abc.abstractmethod
    def init_state(self) -> Any:
        """Initialize environment and return initial state"""

    @abc.abstractmethod
    def step(self, actions: Any) -> Any:
        """Step the environment with owner-declared action carrier.

        The abstract base stays runtime-neutral. Concrete owners validate the
        declared carrier; the Torch lifecycle accepts Torch tensors.
        """

    @abc.abstractmethod
    def close(self) -> None:
        """Clean up environment resources"""

    def init_play_renderer(
        self,
        render_spacing: float | None = None,
        render_offset_mode: str | None = None,
        *,
        headless: bool = False,
        capture: bool = False,
        width: int = 1280,
        height: int = 720,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize env-facing playback rendering when supported."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support native playback rendering"
        )

    def render(self, mode: str = "rgb_array") -> np.ndarray:
        """Render the current state; ``mode="rgb_array"`` returns an RGB frame.

        Convenience wrapper over :meth:`init_play_renderer` and
        :meth:`capture_play_video_frame`, gated on
        ``play_capabilities.supports_native_video_capture``.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support render(mode={mode!r})"
        )

    def capture_play_video_frame(self) -> np.ndarray:
        """Capture one RGB frame through the env-facing video contract."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support native video capture"
        )

    def get_physics_state_snapshot(self) -> np.ndarray:
        """Return a physics snapshot for offline playback/video export."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support physics-state playback"
        )

    def get_playback_model(self, env_index: int | None = None) -> Any:
        """Return a model object suitable for backend-specific playback tooling.

        Args:
            env_index: Optional vectorized environment index whose playback model
                should be returned when backend model variants differ across envs.

        Returns:
            A backend-specific playback model object.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not expose a playback model")
