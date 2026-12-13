from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from unilab.rl.adapters.rsl_rl.vec_env import ImageObsModels
from unilab.visualization.interactive_playback import (
    EpisodeReport,
    KeyboardCommander,
    OffPolicyPlaybackSession,
    PlaybackConfig,
    PlaybackControls,
    RslRlPlaybackSession,
    create_appo_playback_session,
    create_rsl_rl_playback_session,
    create_sac_playback_session,
    make_sim2sim_preflight,
    policy_playback_config,
    prepare_motion_overlay_selection,
)

_VEL_LIMIT = [[-0.6, -0.4, -0.8], [1.0, 0.4, 0.8]]


class _FakeWrappedEnv:
    def __init__(self, env: Any):
        self.env = env
        self.reset_calls = 0
        self.step_calls = 0
        self.last_actions = None

    def reset(self):
        self.reset_calls += 1
        return "obs", {}

    def step(self, actions):
        self.step_calls += 1
        self.last_actions = actions
        return f"obs_{self.step_calls}", 0.0, False, {}


def _fake_env(num_envs: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        action_space=SimpleNamespace(
            shape=(2,),
            low=np.full((2,), -1.0),
            high=np.full((2,), 1.0),
        ),
        get_physics_state_snapshot=lambda: np.zeros((num_envs, 4), dtype=np.float32),
        state=SimpleNamespace(info={"motion_data": object()}),
    )


def test_playback_controls_gate_single_step_and_speed() -> None:
    controls = PlaybackControls(paused=True, speed=2.0)

    assert controls.consume_step_permission() is False
    controls.request_single_step()
    assert controls.consume_step_permission() is True
    assert controls.consume_step_permission() is False

    controls.resume()
    assert controls.consume_step_permission() is True

    controls.set_speed(0.0)
    assert controls.speed > 0.0
    controls.set_speed(4.0)
    assert controls.target_dt(0.02) == pytest.approx(0.005)


class _EpisodeLogEnv:
    """Env that publishes completed-episode logs like a Manager-Based env.

    Every step installs a fresh log. A forced poll drains the deferred episode
    counter and merges the publication that is still pending into the current
    log, in place, exactly as ``ManagerBasedRlEnv.poll_finite_validation`` does.
    """

    def __init__(self, step_logs: list[dict[str, Any]], final_log: dict[str, Any]) -> None:
        self.action_space = SimpleNamespace(
            shape=(2,), low=np.full((2,), -1.0), high=np.full((2,), 1.0)
        )
        self.state = SimpleNamespace(info={})
        self.step_logs = step_logs
        self.final_log = final_log
        self.forced_polls = 0
        # The runtime allocates the counter during a rollout step, which runs
        # under inference mode, and drains it in place.
        with torch.inference_mode():
            self.pending_counts = torch.ones((), dtype=torch.int64)

    def poll_finite_validation(self, *, force: bool = False) -> bool:
        if force:
            self.forced_polls += 1
            if self.final_log:
                self.pending_counts.zero_()
            self.state.info.setdefault("log", {}).update(self.final_log)
        return True


class _EpisodeLogWrappedEnv(_FakeWrappedEnv):
    def step(self, actions):
        result = super().step(actions)
        self.env.state.info["log"] = dict(self.env.step_logs[self.step_calls - 1])
        return result


def test_playback_session_accumulates_completed_episode_logs() -> None:
    # The runtime publishes per-term episode counts and episode metric means
    # together, at its host boundary; a step without a publication carries no
    # episode log. The last window is still pending when the playback ends.
    env = _EpisodeLogEnv(
        [
            {
                "Episode_Termination/success": 7,
                "Episode_Termination/time_out": 1,
                "Episode_Metrics/bootstrapped": 0.25,
                "Episode_Metrics/floor_start_success": 0.5,
            },
            {},
            {"Episode_Termination/success": 40, "Episode_Metrics/bootstrapped": 0.1},
            {},
        ],
        final_log={"Episode_Termination/out_of_bounds": 2, "Episode_Metrics/bootstrapped": 0.5},
    )
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=_EpisodeLogWrappedEnv(env),
        device="cpu",
        action_mode="zero",
        policy=None,
        num_envs=1,
    )

    session.reset()
    assert session.episode_report() == EpisodeReport(steps=0)
    for _ in env.step_logs:
        session.step_once()

    report = session.episode_report()
    assert report.episodes == 48
    assert report.outcomes == {"success": 47, "time_out": 1}
    assert report.steps == 4
    # Means are weighted by the episodes of each publication.
    assert report.metric_means == {
        "bootstrapped": pytest.approx((0.25 * 8 + 0.1 * 40) / 48),
        "floor_start_success": pytest.approx(0.5 * 8 / 48),
    }

    finished = session.finish_episode_report()
    assert env.forced_polls == 1
    assert finished.outcomes == {"success": 47, "time_out": 1, "out_of_bounds": 2}
    assert finished.episodes == 50
    assert finished.steps == 4
    assert finished.metric_means["bootstrapped"] == pytest.approx(
        (0.25 * 8 + 0.1 * 40 + 0.5 * 2) / 50
    )
    # Finishing again does not count the last publication twice.
    assert session.finish_episode_report() == finished


class _ResetRowsWrappedEnv(_EpisodeLogWrappedEnv):
    """Episode-log env whose step reports which environment rows reset."""

    def __init__(self, env: Any, dones_per_step: list[list[bool]]) -> None:
        super().__init__(env)
        self.dones_per_step = dones_per_step

    def step(self, actions):
        result = super().step(actions)
        dones = torch.tensor(self.dones_per_step[self.step_calls - 1])
        return result[0], result[1], dones, result[3]


def test_playback_session_counts_an_episode_ended_by_two_terms_once() -> None:
    # One row reaches the target on the step it times out: both terms count it,
    # six rows reset, so six episodes ended and every rate is over six.
    env = _EpisodeLogEnv(
        [
            {
                "Episode_Termination/success": 6,
                "Episode_Termination/time_out": 1,
                "Episode_Metrics/floor_start_success": 1.0,
            }
        ],
        final_log={},
    )
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=_ResetRowsWrappedEnv(env, [[True] * 6 + [False]]),
        device="cpu",
        action_mode="zero",
        policy=None,
        num_envs=7,
    )
    session.reset()
    session.step_once()

    report = session.finish_episode_report()
    assert report.outcomes == {"success": 6, "time_out": 1}
    assert report.episodes == 6
    assert report.metric_means == {"floor_start_success": 1.0}
    assert report.as_dict()["outcomes"] == {
        "success": {"count": 6, "rate": 1.0},
        "time_out": {"count": 1, "rate": pytest.approx(1 / 6)},
    }


def test_playback_session_weights_a_deferred_publication_by_its_reset_rows() -> None:
    # The host boundary publishes every third step; the rows of all three steps
    # are the episodes of that one publication.
    env = _EpisodeLogEnv(
        [{}, {}, {"Episode_Termination/success": 4, "Episode_Termination/time_out": 1}],
        final_log={},
    )
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=_ResetRowsWrappedEnv(
            env, [[True, True, False], [True, False, False], [True, False, False]]
        ),
        device="cpu",
        action_mode="zero",
        policy=None,
        num_envs=3,
    )
    session.reset()
    for _ in range(3):
        session.step_once()

    report = session.episode_report()
    assert report.outcomes == {"success": 4, "time_out": 1}
    assert report.episodes == 4
    assert report.steps == 3
    # The last publication was consumed inside its step: finishing adds nothing.
    assert session.finish_episode_report() == report


def test_playback_session_does_not_repeat_a_final_boundary_publication() -> None:
    # The last step is a host boundary: it published inside the step and left
    # nothing pending, so the forced poll leaves that log as it is.
    publication = {"Episode_Termination/success": 5, "Episode_Metrics/bootstrapped": 0.2}
    env = _EpisodeLogEnv([{}, publication], final_log={})
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=_EpisodeLogWrappedEnv(env),
        device="cpu",
        action_mode="zero",
        policy=None,
        num_envs=1,
    )
    session.reset()
    session.step_once()
    session.step_once()
    before = session.episode_report()

    assert before.outcomes == {"success": 5}
    assert session.finish_episode_report() == before
    assert env.forced_polls == 1


def test_playback_session_skips_metric_publications_without_episodes() -> None:
    env = _EpisodeLogEnv(
        [{"Episode_Metrics/success": 1.0}, {"Episode_Termination/success": 4}],
        final_log={},
    )
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=_EpisodeLogWrappedEnv(env),
        device="cpu",
        action_mode="zero",
        policy=None,
        num_envs=1,
    )
    session.reset()
    session.step_once()
    session.step_once()

    report = session.finish_episode_report()
    assert report.outcomes == {"success": 4}
    assert report.metric_means == {}


def test_episode_report_serializes_and_formats() -> None:
    empty = EpisodeReport()
    assert empty.episodes == 0
    assert empty.as_dict() == {"episodes": 0, "steps": 0, "outcomes": {}, "metric_means": {}}
    assert empty.format() == "Episode report: 0 episode terminations in 0 steps"

    report = EpisodeReport(
        outcomes={"time_out": 1, "success": 9}, metric_means={"bootstrapped": 0.1}, steps=120
    )
    assert report.as_dict() == {
        "episodes": 10,
        "steps": 120,
        "outcomes": {
            "success": {"count": 9, "rate": 0.9},
            "time_out": {"count": 1, "rate": 0.1},
        },
        "metric_means": {"bootstrapped": 0.1},
    }
    assert report.format().splitlines() == [
        "Episode report: 10 episode terminations in 120 steps",
        "  success: 9 (90.0%)",
        "  time_out: 1 (10.0%)",
        "  mean Episode_Metrics/bootstrapped: 0.1000",
    ]


def test_playback_session_advance_respects_pause_and_single_step() -> None:
    env = _fake_env()
    wrapped = _FakeWrappedEnv(env)
    session = RslRlPlaybackSession(
        env=env,
        wrapped_env=wrapped,
        device="cpu",
        action_mode="zero",
        policy=None,
        num_envs=1,
    )
    controls = PlaybackControls(paused=True)

    session.reset()
    assert session.advance(controls) is False
    assert wrapped.step_calls == 0

    controls.request_single_step()
    assert session.advance(controls) is True
    assert wrapped.step_calls == 1
    assert torch.equal(wrapped.last_actions, torch.zeros((1, 2)))
    assert session.advance(controls) is False


def test_create_rsl_rl_playback_session_loads_checkpoint_and_runner_log_dir() -> None:
    env = SimpleNamespace(
        obs_groups_spec={"obs": 5},
        action_space=SimpleNamespace(
            shape=(2,),
            low=np.full((2,), -1.0),
            high=np.full((2,), 1.0),
        ),
        get_physics_state_snapshot=lambda: np.zeros((1, 4), dtype=np.float32),
    )
    captured: dict[str, Any] = {}

    class Wrapper:
        def __init__(self, wrapped_env, *, device, policy_obs_mode):
            captured["wrapper_env"] = wrapped_env
            captured["device"] = device
            captured["policy_obs_mode"] = policy_obs_mode

        def reset(self):
            return "obs", {}

        def step(self, actions):
            return "obs", 0.0, False, {}

    class Runner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            captured["runner_log_dir"] = log_dir
            captured["train_cfg"] = train_cfg
            captured["runner_device"] = device

        def load(self, checkpoint, load_cfg, map_location):
            captured["checkpoint"] = checkpoint
            captured["load_cfg"] = load_cfg
            captured["map_location"] = map_location

        def get_inference_policy(self, *, device):
            captured["policy_device"] = device
            return lambda obs: torch.ones((1, 2))

    session, policy_obs_mode, checkpoint = create_rsl_rl_playback_session(
        playback_cfg=PlaybackConfig(
            task="MyTask",
            load_run="-1",
            checkpoint=None,
            action_mode="policy",
            policy_obs_mode="auto",
            algo_log_name="custom_ppo",
            log_root=None,
            num_envs=1,
        ),
        env_factory=lambda num_envs: env,
        algo_config={"runner": {"logger": "tensorboard"}},
        root_dir=Path("/repo"),
        device="cpu",
        checkpoint_resolver=lambda *args: "/tmp/model_10.pt",
        checkpoint_input_dim_reader=lambda path: 5,
        entrypoint_log_root=lambda root_dir, *, algo_log_name, log_root=None: (
            Path("/tmp") / algo_log_name
        ),
        wrapper_cls=Wrapper,
        runner_cls=Runner,
        policy_obs_dims_getter=lambda spec: (5, 7),
        log=lambda message: None,
    )

    assert session.env is env
    assert policy_obs_mode == "actor"
    assert checkpoint == "/tmp/model_10.pt"
    assert captured["runner_log_dir"].replace("\\", "/") == "/tmp/custom_ppo/MyTask/play_temp"
    assert captured["checkpoint"] == "/tmp/model_10.pt"
    assert captured["map_location"] == "cpu"
    assert captured["train_cfg"]["runner"]["logger"] == "none"


def test_create_rsl_rl_playback_session_hands_image_models_to_the_wrapper() -> None:
    env = SimpleNamespace(
        obs_groups_spec={"obs": 5},
        action_space=SimpleNamespace(
            shape=(2,),
            low=np.full((2,), -1.0),
            high=np.full((2,), 1.0),
        ),
        get_physics_state_snapshot=lambda: np.zeros((1, 4), dtype=np.float32),
    )
    captured: dict[str, Any] = {}

    class Wrapper:
        def __init__(self, wrapped_env, **kwargs):
            captured["wrapper_kwargs"] = kwargs

        def reset(self):
            return "obs", {}

        def step(self, actions):
            return "obs", 0.0, False, {}

    class Runner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            del train_cfg

        def load(self, checkpoint, load_cfg, map_location):
            del checkpoint, load_cfg, map_location

        def get_inference_policy(self, *, device):
            return lambda obs: torch.ones((1, 2))

    def image_actor_width(path: str) -> int:
        raise AssertionError("an image-consuming actor has no MLP-width observation dim")

    common: dict[str, Any] = dict(
        playback_cfg=PlaybackConfig(
            task="MyTask",
            load_run="-1",
            checkpoint=None,
            action_mode="policy",
            policy_obs_mode="auto",
            algo_log_name="custom_ppo",
            log_root=None,
            num_envs=1,
        ),
        env_factory=lambda num_envs: env,
        root_dir=Path("/repo"),
        device="cpu",
        checkpoint_resolver=lambda *args: "/tmp/model_10.pt",
        entrypoint_log_root=lambda root_dir, *, algo_log_name, log_root=None: Path("/tmp"),
        wrapper_cls=Wrapper,
        runner_cls=Runner,
        policy_obs_dims_getter=lambda spec: (5, 7),
        log=lambda message: None,
    )

    # A CNN actor splits the image groups and skips the MLP-width mode inference.
    _, policy_obs_mode, _ = create_rsl_rl_playback_session(
        algo_config={
            "actor": {"class_name": "rsl_rl.models.CNNModel", "cnn_cfg": {}},
            "critic": {"class_name": "rsl_rl.models.MLPModel"},
        },
        checkpoint_input_dim_reader=image_actor_width,
        **common,
    )

    assert policy_obs_mode == "flat"
    assert captured["wrapper_kwargs"] == {
        "device": "cpu",
        "policy_obs_mode": "flat",
        "image_obs_models": ImageObsModels(actor=True),
    }

    # MLP models keep the two-argument wrapper construction and the inference.
    _, policy_obs_mode, _ = create_rsl_rl_playback_session(
        algo_config={
            "actor": {"class_name": "rsl_rl.models.MLPModel"},
            "critic": {"class_name": "rsl_rl.models.CNNModel"},
        },
        checkpoint_input_dim_reader=lambda path: 5,
        **common,
    )

    assert policy_obs_mode == "actor"
    assert captured["wrapper_kwargs"] == {
        "device": "cpu",
        "policy_obs_mode": "actor",
        "image_obs_models": ImageObsModels(critic=True),
    }

    _, policy_obs_mode, _ = create_rsl_rl_playback_session(
        algo_config={"actor": {"class_name": "rsl_rl.models.MLPModel"}},
        checkpoint_input_dim_reader=lambda path: 7,
        **common,
    )

    assert policy_obs_mode == "flat"
    assert captured["wrapper_kwargs"] == {"device": "cpu", "policy_obs_mode": "flat"}


def test_create_rsl_rl_playback_session_rejects_missing_env() -> None:
    with pytest.raises(RuntimeError, match="Playback env factory"):
        create_rsl_rl_playback_session(
            playback_cfg=PlaybackConfig(
                task="MyTask",
                load_run="-1",
                checkpoint=None,
                action_mode="zero",
                policy_obs_mode="auto",
                algo_log_name="custom_ppo",
                log_root=None,
                num_envs=1,
            ),
            env_factory=lambda num_envs: None,
            algo_config={},
            root_dir=Path("/repo"),
            device="cpu",
            checkpoint_resolver=lambda *args: None,
            checkpoint_input_dim_reader=lambda path: None,
            entrypoint_log_root=lambda root_dir, *, algo_log_name, log_root=None: Path("/tmp"),
            wrapper_cls=object,
            runner_cls=object,
            policy_obs_dims_getter=lambda spec: (0, 0),
            log=lambda message: None,
        )


def _rsl_rl_session_test_env() -> SimpleNamespace:
    return SimpleNamespace(
        obs_groups_spec={"obs": 5},
        action_space=SimpleNamespace(
            shape=(2,),
            low=np.full((2,), -1.0),
            high=np.full((2,), 1.0),
        ),
        get_physics_state_snapshot=lambda: np.zeros((1, 4), dtype=np.float32),
    )


class _RslRlTestWrapper:
    def __init__(self, wrapped_env, *, device, policy_obs_mode):
        self.env = wrapped_env

    def reset(self):
        return "obs", {}

    def step(self, actions):
        return "obs", 0.0, False, {}


class _StrictTensorPlaybackEnv:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.num_envs = 2
        self.obs_groups_spec = {"obs": 3, "critic": 5}
        self.action_space = SimpleNamespace(
            shape=(4,),
            low=torch.full((4,), -1.0),
            high=torch.full((4,), 2.0),
        )
        self.state = SimpleNamespace(info={"timing": {}})
        self.reset_masks: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []

    def init_state(self):
        self.state = SimpleNamespace(info={"timing": {}})

    def reset(self, reset_mask: torch.Tensor | None = None):
        mask = (
            torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            if reset_mask is None
            else reset_mask
        )
        self.reset_masks.append(mask)
        return {
            "obs": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "critic": torch.zeros((2, 5), dtype=torch.float32),
        }, {"reset": True}

    def step(self, actions):
        self.actions.append(actions)
        return SimpleNamespace(
            obs={
                "obs": torch.arange(6, dtype=torch.float32).reshape(2, 3) + 1,
                "critic": torch.zeros((2, 5), dtype=torch.float32),
            },
            info={"timing": {}},
        )

    def get_physics_state_snapshot(self):
        return torch.zeros((2, 7), dtype=torch.float64)


class _ConstantActor:
    def __init__(self, value: float = 0.5) -> None:
        self.value = value
        self.observations: list[torch.Tensor] = []

    def explore(self, obs, deterministic=False):
        assert deterministic is True
        self.observations.append(obs)
        return torch.full_like(obs[:, :1], self.value).expand(-1, 4).contiguous()


def _rsl_rl_session_kwargs(tmp_path: Path) -> dict[str, Any]:
    return dict(
        playback_cfg=PlaybackConfig(
            task="MyTask",
            load_run="-1",
            checkpoint=None,
            action_mode="policy",
            policy_obs_mode="actor",
            algo_log_name="rsl_rl_ppo",
            log_root=None,
            num_envs=1,
        ),
        env_factory=lambda num_envs: _rsl_rl_session_test_env(),
        algo_config={},
        root_dir=tmp_path,
        device="cpu",
        checkpoint_resolver=lambda *args: None,
        checkpoint_input_dim_reader=lambda path: 5,
        entrypoint_log_root=lambda root_dir, *, algo_log_name, log_root=None: (
            tmp_path / algo_log_name
        ),
        wrapper_cls=_RslRlTestWrapper,
        policy_obs_dims_getter=lambda spec: (5, 7),
        log=lambda message: None,
    )


def test_make_sim2sim_preflight_requires_hydra_config() -> None:
    with pytest.raises(ValueError, match="composed Hydra config"):
        make_sim2sim_preflight(None, algo_name="ppo")
    with pytest.raises(ValueError, match="composed Hydra config"):
        make_sim2sim_preflight({"training": {}}, algo_name="ppo")


def test_make_sim2sim_preflight_builds_closure_for_dictconfig() -> None:
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"training": {"sim2sim_strict": False}})

    preflight = make_sim2sim_preflight(cfg, algo_name="ppo")

    assert callable(preflight)
    # No source run dir -> the sim2sim contract check is skipped by design.
    assert preflight(None) is None


@pytest.mark.parametrize(
    ("standalone", "has_snapshot", "expects_source_run"),
    [
        pytest.param(False, False, True, id="training-run"),
        pytest.param(True, True, True, id="standalone-with-snapshot"),
        pytest.param(True, False, False, id="standalone-without-snapshot"),
    ],
)
def test_create_rsl_rl_playback_session_runs_sim2sim_preflight(
    tmp_path: Path, *, standalone: bool, has_snapshot: bool, expects_source_run: bool
) -> None:
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    checkpoint = run_dir / "model_10.pt"
    torch.save({"actor": {}}, checkpoint)
    if has_snapshot:
        (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    calls: list[str] = []

    class Runner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            pass

        def load(self, checkpoint, load_cfg, map_location):
            pass

        def get_inference_policy(self, *, device):
            return lambda obs: torch.ones((1, 2))

    def env_factory(num_envs: int) -> SimpleNamespace:
        calls.append("env")
        return _rsl_rl_session_test_env()

    expected_source_run = str(run_dir) if expects_source_run else None

    def preflight(source_run_dir: str | None) -> None:
        assert source_run_dir == expected_source_run
        calls.append("preflight")

    kwargs = _rsl_rl_session_kwargs(tmp_path)
    if standalone:
        kwargs["playback_cfg"] = replace(kwargs["playback_cfg"], load_run=str(checkpoint))
    kwargs["checkpoint_resolver"] = lambda *args: str(checkpoint)
    kwargs["runner_cls"] = Runner
    kwargs["env_factory"] = env_factory
    kwargs["sim2sim_preflight"] = preflight

    _session, _mode, resolved = create_rsl_rl_playback_session(**kwargs)

    assert resolved == str(checkpoint)
    assert calls == ["preflight", "env"]


def test_rsl_rl_sim2sim_failure_prevents_env_construction(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model_10.pt"
    checkpoint.touch()
    env_calls: list[int] = []
    kwargs = _rsl_rl_session_kwargs(tmp_path)
    kwargs["checkpoint_resolver"] = lambda *args: str(checkpoint)
    kwargs["env_factory"] = lambda num_envs: env_calls.append(num_envs)

    def reject_checkpoint(source_run_dir: str | None) -> None:
        raise RuntimeError("incompatible checkpoint")

    kwargs["sim2sim_preflight"] = reject_checkpoint
    with pytest.raises(RuntimeError, match="incompatible checkpoint"):
        create_rsl_rl_playback_session(**kwargs)

    assert env_calls == []


def test_create_rsl_rl_playback_session_wraps_load_with_dim_guard(tmp_path: Path) -> None:
    from unilab.utils.sim2sim import CrossBackendIncompatibleError

    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    checkpoint = run_dir / "model_10.pt"
    torch.save({"actor": {}}, checkpoint)

    class MismatchRunner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            pass

        def load(self, checkpoint, load_cfg, map_location):
            raise RuntimeError("size mismatch for actor.mlp.0.weight: ...")

        def get_inference_policy(self, *, device):
            raise AssertionError("unreachable")

    kwargs = _rsl_rl_session_kwargs(tmp_path)
    kwargs["checkpoint_resolver"] = lambda *args: str(checkpoint)
    kwargs["runner_cls"] = MismatchRunner

    with pytest.raises(CrossBackendIncompatibleError):
        create_rsl_rl_playback_session(**kwargs)


def test_appo_sim2sim_failure_prevents_env_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import unilab.visualization.interactive_playback as interactive_playback

    checkpoint = tmp_path / "model_10.pt"
    checkpoint.touch()
    env_calls: list[int] = []
    monkeypatch.setattr(
        interactive_playback,
        "_resolve_appo_checkpoint_from_cfg",
        lambda cfg, *, root_dir: (str(checkpoint), str(tmp_path)),
    )

    def reject_checkpoint(source_run_dir, target_cfg, *, algo_name, strict):
        raise RuntimeError("incompatible checkpoint")

    monkeypatch.setattr(interactive_playback, "resolve_sim2sim_config", reject_checkpoint)

    def env_factory(num_envs: int) -> SimpleNamespace:
        env_calls.append(num_envs)
        return _rsl_rl_session_test_env()

    with pytest.raises(RuntimeError, match="incompatible checkpoint"):
        create_appo_playback_session(
            playback_cfg=PlaybackConfig(
                task="Task",
                load_run="run",
                checkpoint=None,
                action_mode="policy",
                policy_obs_mode="actor",
                algo_log_name="appo",
                log_root=None,
            ),
            cfg=SimpleNamespace(training=SimpleNamespace(sim2sim_strict=True)),
            rl_cfg={},
            env_factory=env_factory,
            root_dir=tmp_path,
            device="cpu",
            wrapper_cls=_RslRlTestWrapper,
        )

    assert env_calls == []


def test_sac_playback_session_runs_sim2sim_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from omegaconf import OmegaConf

    import unilab.rl.algos.common.actor_factory as actor_factory
    import unilab.utils.checkpoint as checkpoint_utils
    import unilab.visualization.interactive_playback as interactive_playback
    import unilab.visualization.interactive_playback as offpolicy_play

    checkpoint = tmp_path / "model_10.pt"
    torch.save({"actor": {}}, checkpoint)
    preflight_calls: list[tuple[Any, str]] = []
    resolved_runs: list[object] = []

    class FakeActor:
        def eval(self):
            return self

        def load_state_dict(self, state_dict):
            pass

    class FakeEnv:
        num_envs = 1
        device = torch.device("cpu")
        obs_groups_spec = {"obs": 3, "critic": 5}
        action_space = SimpleNamespace(
            shape=(2,),
            low=np.full((2,), -1.0),
            high=np.full((2,), 1.0),
        )
        state = SimpleNamespace(info={})

        def get_physics_state_snapshot(self):
            return np.zeros((1, 4), dtype=np.float32)

    cfg = OmegaConf.create(
        {
            "training": {"task_name": "Task", "device": None},
            "algo": {
                "algo_log_name": "sac",
                "load_run": "stale_algo_run",
                "actor_hidden_dim": 16,
                "use_layer_norm": False,
            },
        }
    )

    def fake_preflight(source_run_dir, target_cfg, *, algo_name, strict):
        preflight_calls.append((source_run_dir, algo_name))
        return target_cfg

    monkeypatch.setattr(interactive_playback, "resolve_sim2sim_config", fake_preflight)
    monkeypatch.setattr(
        offpolicy_play,
        "default_device",
        lambda torch_module, preferred=None: "cpu",
    )
    monkeypatch.setattr(offpolicy_play, "resolve_play_obs_dims", lambda spec: (3, 5))
    monkeypatch.setattr(
        offpolicy_play,
        "resolve_play_actor_spec",
        lambda algo_name, cfg, *, obs_dim, critic_obs_dim: ("sac", {}),
    )
    resolved_checkpoint = (str(checkpoint), str(tmp_path))
    monkeypatch.setattr(
        checkpoint_utils,
        "resolve_checkpoint_path",
        lambda task_log_root, load_run, *, checkpoint=None, suffix=".pt": (
            resolved_runs.append(load_run),
            resolved_checkpoint,
        )[1],
    )
    monkeypatch.setattr(actor_factory, "build_actor", lambda *args, **kwargs: FakeActor())

    _session, _mode, resolved = create_sac_playback_session(
        playback_cfg=PlaybackConfig(
            task="Task",
            load_run="run",
            checkpoint=None,
            action_mode="policy",
            policy_obs_mode="actor",
            algo_log_name="sac",
            log_root=None,
        ),
        cfg=cfg,
        env_factory=lambda num_envs: FakeEnv(),
        root_dir=tmp_path,
        device="cpu",
        log=lambda message: None,
    )

    assert resolved == str(checkpoint)
    assert resolved_runs == ["run"]
    assert preflight_calls == [(str(tmp_path), "sac")]


@pytest.mark.parametrize("algo_name", ["sac", "flashsac"])
def test_offpolicy_sim2sim_failure_prevents_env_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    algo_name: str,
) -> None:
    from omegaconf import OmegaConf

    import unilab.utils.checkpoint as checkpoint_utils
    import unilab.visualization.interactive_playback as interactive_playback

    checkpoint = tmp_path / "model_10.pt"
    checkpoint.touch()
    resolved_checkpoint = (str(checkpoint), str(tmp_path))
    env_calls: list[int] = []
    monkeypatch.setattr(
        checkpoint_utils,
        "resolve_checkpoint_path",
        lambda task_log_root, load_run, *, checkpoint=None, suffix=".pt": resolved_checkpoint,
    )

    def reject_checkpoint(source_run_dir, target_cfg, *, algo_name, strict):
        raise RuntimeError("incompatible checkpoint")

    monkeypatch.setattr(interactive_playback, "resolve_sim2sim_config", reject_checkpoint)

    def env_factory(num_envs: int) -> None:
        env_calls.append(num_envs)

    with pytest.raises(RuntimeError, match="incompatible checkpoint"):
        create_sac_playback_session(
            playback_cfg=PlaybackConfig(
                task="Task",
                load_run="run",
                checkpoint=None,
                action_mode="policy",
                policy_obs_mode="actor",
                algo_log_name=algo_name,
                log_root=None,
            ),
            cfg=OmegaConf.create(
                {
                    "training": {"sim2sim_strict": True},
                    "algo": {"algo_log_name": algo_name},
                }
            ),
            env_factory=env_factory,
            root_dir=tmp_path,
            device="cpu",
            algo_name=algo_name,
        )

    assert env_calls == []


def test_offpolicy_playback_keeps_policy_io_on_env_device() -> None:
    env = _StrictTensorPlaybackEnv()
    actor = _ConstantActor(0.5)
    session = OffPolicyPlaybackSession(
        env=env,
        device="cpu",
        action_mode="policy",
        actor=actor,
        actor_algo_type="sac",
        normalizer=None,
        num_envs=2,
        obs_extractor=lambda obs: obs["obs"],
    )

    obs = session.reset()

    assert torch.equal(obs, torch.arange(6, dtype=torch.float32).reshape(2, 3))
    assert obs.device == env.device
    assert len(env.reset_masks) == 1
    assert torch.equal(env.reset_masks[0], torch.ones(2, dtype=torch.bool, device=env.device))

    next_obs = session.step_once()

    assert torch.equal(next_obs, obs + 1)
    assert len(actor.observations) == 1
    assert actor.observations[0].device == session.policy_device
    assert env.actions[0].shape == (2, 4)
    assert env.actions[0].device == env.device
    assert env.actions[0].dtype == torch.float32
    assert torch.allclose(env.actions[0], torch.full((2, 4), 0.5))


def test_offpolicy_playback_random_and_zero_actions_use_tensors() -> None:
    for mode, expected in (("random", None), ("zero", 0.0)):
        env = _StrictTensorPlaybackEnv()
        session = OffPolicyPlaybackSession(
            env=env,
            device="cpu",
            action_mode=mode,
            actor=None,
            actor_algo_type="sac",
            normalizer=None,
            num_envs=2,
            obs_extractor=lambda obs: obs["obs"],
        )
        session.reset()
        session.step_once()

        action = env.actions[0]
        assert isinstance(action, torch.Tensor)
        assert action.shape == (2, 4)
        assert action.device == env.device
        assert action.dtype == torch.float32
        if expected is None:
            assert torch.all(action >= -1.0) and torch.all(action <= 2.0)
        else:
            assert torch.count_nonzero(action) == 0


def test_offpolicy_playback_rejects_numpy_observation_boundary() -> None:
    env = _StrictTensorPlaybackEnv()
    session = OffPolicyPlaybackSession(
        env=env,
        device="cpu",
        action_mode="zero",
        actor=None,
        actor_algo_type="sac",
        normalizer=None,
        num_envs=2,
        obs_extractor=lambda obs: np.ones((2, 3), dtype=np.float32),
    )

    with pytest.raises(TypeError, match="must be torch tensors"):
        session.reset()


def test_keyboard_commander_nudges_stack_and_clamp_to_vel_limit() -> None:
    commander = KeyboardCommander.from_vel_limit(_VEL_LIMIT, step_lin=0.1, step_ang=0.2)
    assert commander.command.tolist() == [0.0, 0.0, 0.0]

    # Linear and angular axes stack independently.
    commander.nudge(KeyboardCommander.AXIS_VX, +1.0)
    commander.nudge(KeyboardCommander.AXIS_VYAW, +1.0)
    assert commander.command == pytest.approx([0.1, 0.0, 0.2])

    # Repeated nudges saturate at the configured velocity limits.
    for _ in range(50):
        commander.nudge(KeyboardCommander.AXIS_VX, +1.0)
        commander.nudge(KeyboardCommander.AXIS_VY, -1.0)
    assert commander.command[0] == pytest.approx(1.0)
    assert commander.command[1] == pytest.approx(-0.4)

    commander.zero()
    assert commander.command.tolist() == [0.0, 0.0, 0.0]


def test_keyboard_commander_rejects_bad_vel_limit_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(2, 3\)"):
        KeyboardCommander.from_vel_limit([[0.0, 0.0], [1.0, 1.0]])


def test_prepare_motion_overlay_selection_filters_body_names() -> None:
    env = SimpleNamespace(
        motion_loader=object(),
        motion_sampler=object(),
        cfg=SimpleNamespace(body_names=("base", "left_foot", "right_foot")),
    )
    messages: list[str] = []

    selection = prepare_motion_overlay_selection(
        env,
        show_target_bodies=True,
        show_reward_debug=False,
        target_body_names="right_foot,missing,base",
        target_max_bodies=1,
        log=messages.append,
    )

    assert selection.enabled is True
    assert selection.selected_indices.tolist() == [2]
    assert messages == ["WARNING: body name not found in task body list: missing"]


def test_infer_checkpoint_actor_input_dim_mlp_key(tmp_path: Path) -> None:
    from unilab.visualization.interactive_playback import infer_checkpoint_actor_input_dim

    checkpoint = tmp_path / "model_10.pt"
    torch.save({"actor_state_dict": {"mlp.0.weight": torch.zeros((8, 42))}}, checkpoint)

    assert infer_checkpoint_actor_input_dim(str(checkpoint)) == 42


def test_infer_checkpoint_actor_input_dim_actor_prefixed_key(tmp_path: Path) -> None:
    from unilab.visualization.interactive_playback import infer_checkpoint_actor_input_dim

    checkpoint = tmp_path / "model_10.pt"
    torch.save(
        {"actor_state_dict": {"actor.mlp.0.weight": torch.zeros((8, 17))}},
        checkpoint,
    )

    assert infer_checkpoint_actor_input_dim(str(checkpoint)) == 17


def test_infer_checkpoint_actor_input_dim_generic_first_layer_key(tmp_path: Path) -> None:
    from unilab.visualization.interactive_playback import infer_checkpoint_actor_input_dim

    checkpoint = tmp_path / "model_10.pt"
    torch.save(
        {"actor_state_dict": {"encoder.0.weight": torch.zeros((4, 23))}},
        checkpoint,
    )

    assert infer_checkpoint_actor_input_dim(str(checkpoint)) == 23


def test_infer_checkpoint_actor_input_dim_returns_none_when_undetectable(
    tmp_path: Path,
) -> None:
    from unilab.visualization.interactive_playback import infer_checkpoint_actor_input_dim

    not_a_dict = tmp_path / "model_list.pt"
    torch.save({"actor_state_dict": ["not", "a", "dict"]}, not_a_dict)
    missing = tmp_path / "model_missing.pt"
    torch.save({"model_state_dict": {}}, missing)
    no_matching_key = tmp_path / "model_other.pt"
    torch.save(
        {"actor_state_dict": {"mlp.2.weight": torch.zeros((8, 8))}},
        no_matching_key,
    )

    assert infer_checkpoint_actor_input_dim(str(not_a_dict)) is None
    assert infer_checkpoint_actor_input_dim(str(missing)) is None
    assert infer_checkpoint_actor_input_dim(str(no_matching_key)) is None


@pytest.mark.parametrize("value", [None, "", "-1", "None", "null"])
def test_normalize_checkpoint_value_maps_sentinels_to_none(value: object) -> None:
    from unilab.visualization.interactive_playback import normalize_checkpoint_value

    assert normalize_checkpoint_value(value) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("12", "12"), (12, "12"), ("run_2024", "run_2024"), ("/abs/model_5.pt", "/abs/model_5.pt")],
)
def test_normalize_checkpoint_value_keeps_real_values(value: object, expected: str) -> None:
    from unilab.visualization.interactive_playback import normalize_checkpoint_value

    assert normalize_checkpoint_value(value) == expected


def _play_interactive_args(**overrides: Any) -> Any:
    from unilab.visualization.interactive_playback import PlayInteractiveArgs

    defaults: dict[str, Any] = {
        "task": "MyTask",
        "load_run": "-1",
        "checkpoint": None,
        "action_mode": "policy",
        "policy_obs_mode": "auto",
        "algo_log_name": "rsl_rl_ppo",
        "log_root": None,
        "show_target_bodies": False,
        "show_reward_debug": False,
        "target_show_axes": False,
        "target_body_names": "",
        "target_max_bodies": 32,
        "target_marker_radius": 0.05,
        "target_axis_length": 0.2,
        "target_marker_alpha": 0.7,
        "reward_debug_show_velocity": False,
        "reward_debug_lin_vel_scale": 1.0,
        "reward_debug_ang_vel_scale": 1.0,
        "reward_debug_show_connectors": False,
        "reward_debug_show_global_anchor": False,
        "camera_follow_body": False,
        "camera_focus_body_name": "",
        "camera_height_offset": 0.0,
        "camera_distance": None,
        "camera_elevation": None,
        "camera_azimuth": None,
        "use_env_visual_model": False,
        "speed": 1.0,
        "start_paused": False,
    }
    defaults.update(overrides)
    return PlayInteractiveArgs(**defaults)


def test_build_playback_config_maps_play_interactive_args() -> None:
    from unilab.visualization.interactive_playback import build_playback_config

    args = _play_interactive_args(
        task="OtherTask",
        load_run="run_1",
        checkpoint="12",
        action_mode="random",
        policy_obs_mode="flat",
        algo_log_name="custom_ppo",
        log_root="/tmp/logs",
        speed=2.5,
        start_paused=True,
    )

    playback_cfg = build_playback_config(args, num_envs=3)

    assert playback_cfg == PlaybackConfig(
        task="OtherTask",
        load_run="run_1",
        checkpoint="12",
        action_mode="random",
        policy_obs_mode="flat",
        algo_log_name="custom_ppo",
        log_root="/tmp/logs",
        num_envs=3,
        speed=2.5,
        start_paused=True,
    )


def test_available_backends_for_task_reads_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from unilab.base import registry
    from unilab.visualization.interactive_playback import available_backends_for_task

    monkeypatch.setattr(
        registry,
        "list_registered_envs",
        lambda: {
            "KnownTask": {"available_backends": ["mujoco", "motrix"]},
            "BadTask": {"available_backends": "mujoco"},
        },
    )

    assert available_backends_for_task("KnownTask") == ("mujoco", "motrix")
    assert available_backends_for_task("UnknownTask") == ()
    assert available_backends_for_task("BadTask") == ()


def test_build_play_backend_adapter_injects_root_dir_and_materializer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import unilab.base.config_adapter as config_adapter
    from unilab.visualization.interactive_playback import build_play_backend_adapter

    captured: dict[str, Any] = {}
    sentinel_materializer = object()

    class FakeEnvConfigAdapter:
        def __init__(self, cfg: Any, **kwargs: Any) -> None:
            captured["cfg"] = cfg
            captured.update(kwargs)

    monkeypatch.setattr(config_adapter, "EnvConfigAdapter", FakeEnvConfigAdapter)
    monkeypatch.setattr(config_adapter, "materialize_scene_visual_override", sentinel_materializer)

    cfg = SimpleNamespace(training=SimpleNamespace(task_name="Task"))
    adapter = build_play_backend_adapter(cfg, root_dir="/repo")

    assert isinstance(adapter, FakeEnvConfigAdapter)
    assert captured == {
        "cfg": cfg,
        "root_dir": "/repo",
        "scene_materializer": sentinel_materializer,
    }


def test_playback_loads_actor_weights_only(tmp_path):
    captured = {}

    class Runner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            pass

        def load(self, path, **kwargs):
            captured.update(kwargs)

        def get_inference_policy(self, **kwargs):
            return lambda obs: torch.ones((1, 2))

    kwargs = _rsl_rl_session_kwargs(tmp_path)
    kwargs["runner_cls"] = Runner
    kwargs["checkpoint_resolver"] = lambda *args: str(tmp_path / "model.pt")
    create_rsl_rl_playback_session(**kwargs)
    assert "restore_training_state" not in captured
    assert captured["load_cfg"]["actor"] is True
    assert not any(value for key, value in captured["load_cfg"].items() if key != "actor")


def test_create_rsl_rl_playback_session_uses_runner_loader_and_exposes_runner(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    checkpoint = run_dir / "model_10.pt"
    torch.save({"actor_state_dict": {}}, checkpoint)
    captured: dict[str, Any] = {}

    class Runner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            pass

        def load(self, checkpoint, load_cfg, map_location):
            raise AssertionError("runner.load must be bypassed when runner_loader is injected")

        def get_inference_policy(self, *, device):
            return lambda obs: torch.ones((1, 2))

    def runner_loader(runner, path):
        captured["loader_runner"] = runner
        captured["loader_path"] = path

    kwargs = _rsl_rl_session_kwargs(tmp_path)
    kwargs["checkpoint_resolver"] = lambda *args: str(checkpoint)
    kwargs["runner_cls"] = Runner
    kwargs["runner_loader"] = runner_loader

    session, _mode, resolved = create_rsl_rl_playback_session(**kwargs)

    assert resolved == str(checkpoint)
    assert isinstance(captured["loader_runner"], Runner)
    assert captured["loader_path"] == str(checkpoint)
    assert session.runner is captured["loader_runner"]


def test_create_rsl_rl_playback_session_forwards_guard_algo_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import unilab.visualization.interactive_playback as interactive_playback

    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    checkpoint = run_dir / "model_10.pt"
    torch.save({"actor_state_dict": {}}, checkpoint)
    captured: dict[str, Any] = {}

    class Runner:
        def __init__(self, wrapped_env, train_cfg, log_dir, device):
            pass

        def load(self, checkpoint, load_cfg, map_location):
            pass

        def get_inference_policy(self, *, device):
            return lambda obs: torch.ones((1, 2))

    import contextlib

    @contextlib.contextmanager
    def fake_dim_guard(**kwargs):
        captured["dim_guard"] = kwargs
        yield

    monkeypatch.setattr(interactive_playback, "policy_load_dim_guard", fake_dim_guard)

    kwargs = _rsl_rl_session_kwargs(tmp_path)
    kwargs["checkpoint_resolver"] = lambda *args: str(checkpoint)
    kwargs["runner_cls"] = Runner
    kwargs["guard_algo_name"] = "custom_algo"

    create_rsl_rl_playback_session(**kwargs)

    assert captured["dim_guard"] == {
        "env_obs_dim": 5,
        "env_action_dim": 2,
        "algo_name": "custom_algo",
    }


def test_policy_playback_config_reads_the_run_selection_and_play_env_count():
    cfg = OmegaConf.create(
        {
            "training": {"task_name": "G1WalkFlat", "play_env_num": 7},
            "algo": {"load_run": "run-a", "checkpoint": "model_3.pt", "algo_log_name": "ppo"},
        }
    )

    assert policy_playback_config(cfg) == PlaybackConfig(
        task="G1WalkFlat",
        load_run="run-a",
        checkpoint="model_3.pt",
        action_mode="policy",
        policy_obs_mode="flat",
        algo_log_name="ppo",
        log_root=None,
        num_envs=7,
    )


def test_policy_playback_config_leaves_the_checkpoint_unselected_by_default():
    cfg = OmegaConf.create(
        {
            "training": {"task_name": "t", "play_env_num": 1},
            "algo": {"load_run": "-1", "algo_log_name": "ppo"},
        }
    )

    assert policy_playback_config(cfg).checkpoint is None
