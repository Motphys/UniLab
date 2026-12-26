"""Routing helpers shared by the training entries: env device overrides and viser playback."""

from __future__ import annotations

from typing import Any

import pytest
from omegaconf import OmegaConf

import unilab.training.tensor_runtime as tensor_runtime_module
from unilab.training.run import (
    maybe_wrap_live_viser_env,
    maybe_wrap_live_viser_env_factory,
    run_viser_playback_if_selected,
    should_run_playback,
)
from unilab.training.tensor_runtime import apply_env_device_overrides


def _training_cfg(sim_backend: str, collector_tensor_device: str) -> Any:
    return OmegaConf.create(
        {
            "training": {
                "sim_backend": sim_backend,
                "collector_tensor_device": collector_tensor_device,
            }
        }
    )


def test_env_device_overrides_route_the_backend_and_the_collector_tensor() -> None:
    cfg = _training_cfg("mtxwarp", "auto")

    routed = apply_env_device_overrides(cfg, {"keep": 1}, learner_device="cuda:1")

    assert routed == {"keep": 1, "mtxwarp_device": "cuda:1"}


def test_env_device_overrides_read_the_collector_tensor_request_from_the_config() -> None:
    assert apply_env_device_overrides(_training_cfg("mujoco", "cpu"), {}, learner_device="cpu") == {
        "collector_tensor_device": "cpu"
    }
    assert apply_env_device_overrides(
        _training_cfg("mujoco", "cuda"), {}, learner_device="cuda:0"
    ) == {"collector_tensor_device": "cuda"}


def test_env_device_overrides_keep_the_fail_closed_carrier_rule_and_the_input() -> None:
    base = {"keep": 1}

    with pytest.raises(ValueError, match="with CUDA learner 'cuda:0' is not supported"):
        apply_env_device_overrides(_training_cfg("mujoco", "cpu"), base, learner_device="cuda:0")

    assert base == {"keep": 1}


def test_env_device_overrides_give_both_steps_the_same_learner_device(monkeypatch) -> None:
    calls: list[tuple[str, str | None, str | None]] = []

    def backend_override(env_cfg_override, backend_type, *, learner_device=None):
        calls.append(("backend", backend_type, learner_device))
        return {**dict(env_cfg_override or {}), "backend_routed": True}

    def collector_tensor_override(
        env_cfg_override, backend_type, *, collector_tensor_device=None, learner_device=None
    ):
        calls.append(("collector_tensor", backend_type, learner_device))
        assert "backend_routed" in env_cfg_override
        return {**dict(env_cfg_override), "collector_tensor_routed": collector_tensor_device}

    monkeypatch.setattr(
        tensor_runtime_module, "apply_backend_env_device_override", backend_override
    )
    monkeypatch.setattr(
        tensor_runtime_module, "apply_collector_tensor_device_override", collector_tensor_override
    )

    routed = apply_env_device_overrides(_training_cfg("mujoco", "cpu"), {}, learner_device="cuda:1")

    assert calls == [("backend", "mujoco", "cuda:1"), ("collector_tensor", "mujoco", "cuda:1")]
    assert routed == {"backend_routed": True, "collector_tensor_routed": "cpu"}


@pytest.mark.parametrize("play_render_mode", ["viser", "Viser ", "auto", "interactive", "record"])
def test_viser_playback_runs_only_for_the_viser_render_mode(monkeypatch, play_render_mode) -> None:
    calls: list[tuple[Any, Any, str]] = []

    def fake_run_viser_playback(session, cfg, *, entrypoint) -> None:
        calls.append((session, cfg, entrypoint))

    monkeypatch.setattr(
        "unilab.visualization.viser_playback.run_viser_playback_from_cfg", fake_run_viser_playback
    )
    cfg = OmegaConf.create({"training": {"play_render_mode": play_render_mode}})

    ran = run_viser_playback_if_selected(object(), cfg, entrypoint="train test play")

    assert ran is (play_render_mode.strip().lower() == "viser")
    assert [entrypoint for _, _, entrypoint in calls] == (["train test play"] if ran else [])
    assert all(cfg is seen_cfg for _, seen_cfg, _ in calls)


@pytest.mark.parametrize("live_render_mode", ["none", " None ", None, "viser", " Viser "])
def test_live_viewer_routing_only_wraps_for_viser(monkeypatch, live_render_mode) -> None:
    wrapped_envs: list[tuple[Any, Any]] = []
    wrapped_factories: list[tuple[Any, Any]] = []

    def fake_proxy(env: Any, viewer_cfg: Any) -> Any:
        wrapped_envs.append((env, viewer_cfg))
        return ("proxy", env)

    def fake_wrap_factory(factory: Any, viewer_cfg: Any) -> Any:
        wrapped_factories.append((factory, viewer_cfg))
        return ("wrapped_factory", factory)

    monkeypatch.setattr("unilab.visualization.live_viser.LiveViserEnvProxy", fake_proxy)
    monkeypatch.setattr(
        "unilab.visualization.live_viser.wrap_env_factory_with_live_viser", fake_wrap_factory
    )
    cfg = OmegaConf.create(
        {
            "training": {"live_render_mode": live_render_mode, "render_spacing": 1.5},
            "viser": {"port": 8081, "host": "127.0.0.1", "max_envs": 4, "fps": 15.0},
        }
    )
    sentinel_env, sentinel_factory = object(), object()

    out_env = maybe_wrap_live_viser_env(sentinel_env, cfg, entrypoint="train_rsl_rl")
    out_factory = maybe_wrap_live_viser_env_factory(sentinel_factory, cfg, entrypoint="train_appo")

    expected = live_render_mode is not None and live_render_mode.strip().lower() == "viser"
    assert (out_env is not sentinel_env) is expected
    assert (out_factory is not sentinel_factory) is expected
    assert len(wrapped_envs) == (1 if expected else 0)
    assert len(wrapped_factories) == (1 if expected else 0)


@pytest.mark.parametrize(
    ("play_render_mode", "play_only", "no_play", "render_free_eval", "expected"),
    [
        # `eval --render-mode none`: the render-free rollout is the evaluation.
        ("none", True, False, True, True),
        (" None ", True, False, True, True),
        # An entry point without a render-free rollout has nothing to do.
        ("none", True, False, False, False),
        # After training, `none` skips playback as before.
        ("none", False, False, True, False),
        ("none", False, True, True, False),
        ("auto", True, False, True, True),
        ("record", False, False, True, True),
        ("interactive", False, True, True, False),
        (None, False, False, True, True),
    ],
)
def test_should_run_playback_enters_a_render_free_mode_only_for_eval(
    play_render_mode, play_only, no_play, render_free_eval, expected
) -> None:
    assert (
        should_run_playback(
            play_only=play_only,
            no_play=no_play,
            play_render_mode=play_render_mode,
            render_free_eval=render_free_eval,
        )
        is expected
    )


def test_nonfatal_play_step_fails_the_command_only_for_the_fatal_types(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A request the record path refuses must not end as a warning with exit status 0."""
    from unilab.base.base import RecordGridError
    from unilab.training.run import nonfatal_play_step

    with (
        pytest.raises(RecordGridError, match="at most 64"),
        nonfatal_play_step("video rendering", fatal=RecordGridError),
    ):
        raise RecordGridError("A recorded playback may show at most 64 environments")
    assert capsys.readouterr().out == ""

    # Any other failure of the same step stays a warning, and the remaining steps run.
    with nonfatal_play_step("video rendering", fatal=RecordGridError):
        raise RuntimeError("renderer crashed")
    assert "WARNING: video rendering failed; continuing with the remaining play steps." in (
        capsys.readouterr().out
    )
