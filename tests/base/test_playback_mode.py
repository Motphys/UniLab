"""Playback-mode camera degradation tests for the ABEnv playback seam."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import pytest
from unisim.backend.base import CameraCfg, PlayRenderPlan

from unilab.base.base import MAX_RECORD_ENVS, ABEnv, EnvCfg, EnvPlayCapabilities, RecordGridError


class _StubPlaybackEnv(ABEnv):
    """Minimal ABEnv driving run_playback_mode with a scripted run_playback."""

    def __init__(self, plan: PlayRenderPlan, num_envs: int = 1, reject_camera: bool = True):
        self._plan = plan
        self._num_envs = num_envs
        self._reject_camera = reject_camera
        self.calls: list[dict[str, Any]] = []

    def resolve_play_render_plan(self, **kwargs: Any) -> PlayRenderPlan:
        return self._plan

    def run_playback(self, **kwargs: Any) -> str | None:
        self.calls.append(kwargs)
        camera_kwargs = kwargs.get("camera_kwargs")
        if camera_kwargs is not None and self._reject_camera:
            raise NotImplementedError(
                "Isaac native interactive viewers do not apply camera_kwargs; "
                "configure the view through the native viewer."
            )
        return None

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def cfg(self) -> EnvCfg:
        return EnvCfg()

    @property
    def observation_space(self) -> gym.Space:
        return gym.spaces.Dict()

    @property
    def action_space(self) -> gym.Space:
        return gym.spaces.Dict()

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return {}

    @property
    def state(self) -> Any:
        return None

    def init_state(self) -> Any:
        return None

    def step(self, actions: Any) -> Any:
        return None

    def close(self) -> None:
        pass


def _interactive_plan() -> PlayRenderPlan:
    return PlayRenderPlan(
        mode="interactive",
        num_steps=None,
        output_video=None,
        headless=False,
        record_video=False,
    )


def test_interactive_playback_drops_rejected_camera_kwargs() -> None:
    env = _StubPlaybackEnv(_interactive_plan())
    camera = CameraCfg.from_kwargs({"cam_distance": 6.0})

    with pytest.warns(UserWarning, match="camera_kwargs"):
        result = env.run_playback_mode(
            play_render_mode="interactive",
            play_steps=None,
            output_video=None,
            initialize=lambda: "obs_0",
            step=lambda obs: obs,
            camera_kwargs=camera,
        )

    assert result is None
    assert len(env.calls) == 2
    assert env.calls[0]["camera_kwargs"] == camera
    assert env.calls[1]["camera_kwargs"] is None


def test_interactive_playback_without_camera_kwargs_runs_directly() -> None:
    env = _StubPlaybackEnv(_interactive_plan())

    result = env.run_playback_mode(
        play_render_mode="interactive",
        play_steps=None,
        output_video=None,
        initialize=lambda: "obs_0",
        step=lambda obs: obs,
    )

    assert result is None
    assert len(env.calls) == 1
    assert env.calls[0]["camera_kwargs"] is None


def _record_plan() -> PlayRenderPlan:
    return PlayRenderPlan(
        mode="record",
        num_steps=4,
        output_video="play_video.mp4",
        headless=True,
        record_video=True,
    )


def _record(env: _StubPlaybackEnv, **kwargs: Any) -> str | None:
    return env.run_playback_mode(
        play_render_mode="record",
        play_steps=4,
        output_video="play_video.mp4",
        initialize=lambda: "obs_0",
        step=lambda obs: obs,
        **kwargs,
    )


def test_record_playback_refuses_a_grid_beyond_the_record_budget() -> None:
    env = _StubPlaybackEnv(_record_plan(), num_envs=MAX_RECORD_ENVS + 1)
    announced: list[PlayRenderPlan] = []

    with pytest.raises(RecordGridError, match="training.play_env_num"):
        _record(env, on_plan=announced.append)

    # Refused before the plan is announced and before any playback work.
    assert announced == []
    assert env.calls == []


def test_record_playback_keeps_the_budget_grid_and_a_tracking_camera() -> None:
    env = _StubPlaybackEnv(_record_plan(), num_envs=MAX_RECORD_ENVS)
    assert _record(env) is None
    assert len(env.calls) == 1

    # A tracking camera shows one env and its neighbours, whatever the env count.
    tracked = _StubPlaybackEnv(_record_plan(), num_envs=4 * MAX_RECORD_ENVS, reject_camera=False)
    assert _record(tracked, camera_kwargs=CameraCfg(cam_tracking=True)) is None
    assert len(tracked.calls) == 1

    with pytest.raises(RecordGridError, match="at most"):
        _record(
            tracked,
            camera_kwargs=CameraCfg(cam_tracking=True, cam_tracking_extra_envs=MAX_RECORD_ENVS),
        )


def test_record_playback_of_a_backend_with_native_video_capture_is_not_bounded() -> None:
    """Only the offline recorder draws every environment into one frame."""

    class _NativeCaptureEnv(_StubPlaybackEnv):
        @property
        def play_capabilities(self) -> EnvPlayCapabilities:
            return EnvPlayCapabilities(supports_native_video_capture=True)

    env = _NativeCaptureEnv(_record_plan(), num_envs=16 * MAX_RECORD_ENVS)
    assert _record(env) is None
    assert len(env.calls) == 1


def test_playback_without_a_video_is_not_bounded() -> None:
    env = _StubPlaybackEnv(_interactive_plan(), num_envs=4096)

    assert (
        env.run_playback_mode(
            play_render_mode="interactive",
            play_steps=None,
            output_video=None,
            initialize=lambda: "obs_0",
            step=lambda obs: obs,
        )
        is None
    )
    assert len(env.calls) == 1


def test_record_playback_camera_rejection_still_fails_closed() -> None:
    plan = PlayRenderPlan(
        mode="record",
        num_steps=4,
        output_video="play_video.mp4",
        headless=True,
        record_video=True,
    )
    env = _StubPlaybackEnv(plan)

    with pytest.raises(NotImplementedError, match="camera_kwargs"):
        env.run_playback_mode(
            play_render_mode="record",
            play_steps=4,
            output_video="play_video.mp4",
            initialize=lambda: "obs_0",
            step=lambda obs: obs,
            camera_kwargs=CameraCfg.from_kwargs({"cam_distance": 6.0}),
        )

    assert len(env.calls) == 1
