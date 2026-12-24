from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from unisim.backend.base import CameraCfg

# CPU-bound on the single-core CI runner; kept in the slow lane (make test-slow).
pytestmark = pytest.mark.slow

_SCRIPTS_DIR = Path(__file__).parent.parent.parent / "scripts"
_PACKAGE_SCRIPTS_DIR = Path(__file__).parent.parent.parent / "src" / "unilab" / "scripts"


def _load_script(name: str) -> Any:
    for base in (_PACKAGE_SCRIPTS_DIR, _SCRIPTS_DIR):
        path = base / f"{name}.py"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"No script named {name}.py in packaged or top-level scripts")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_visualize_task_env_keeps_canonical_defaults():
    mod = _load_script("visualize_task_env")

    args = mod._parse_args([])

    assert args.task == "Go2JoystickFlat"
    assert args.backend == "mujoco"
    assert args.num_envs == 4


def test_visualize_task_env_parses_explicit_args():
    mod = _load_script("visualize_task_env")

    args = mod._parse_args(
        [
            "--task",
            "G1WalkFlat",
            "--backend",
            "motrix",
            "--num_envs",
            "8",
        ]
    )

    assert args.task == "G1WalkFlat"
    assert args.backend == "motrix"
    assert args.num_envs == 8


def test_motrix_camera_kwargs_focuses_single_terrain_spawn():
    mod = _load_script("visualize_task_env")

    class FakeSpawn:
        def origins_for(self, env_ids):
            assert env_ids.tolist() == [0]
            return np.asarray([[10.0, 20.0, 0.25]], dtype=np.float64)

    class FakeEnv:
        _spawn = FakeSpawn()

    camera_cfg = mod._motrix_camera_kwargs(FakeEnv(), 1)

    assert isinstance(camera_cfg, CameraCfg)
    assert list(camera_cfg.cam_lookat) == [10.0, 20.0, 0.75]
    assert camera_cfg.cam_distance == 4.0
    assert camera_cfg.cam_elevation == -25.0
    assert camera_cfg.cam_azimuth == 135.0


def test_motrix_camera_kwargs_frames_multiple_terrain_spawns():
    mod = _load_script("visualize_task_env")

    class FakeSpawn:
        def origins_for(self, env_ids):
            assert env_ids.tolist() == [0, 1, 2, 3]
            return np.asarray(
                [
                    [-36.0, 36.0, 0.0],
                    [36.0, -12.0, 0.0],
                    [-4.0, -44.0, 0.0],
                    [-12.0, -44.0, 0.0],
                ],
                dtype=np.float64,
            )

    class FakeEnv:
        _spawn = FakeSpawn()

    camera_cfg = mod._motrix_camera_kwargs(FakeEnv(), 4)

    assert isinstance(camera_cfg, CameraCfg)
    assert list(camera_cfg.cam_lookat) == [0.0, -4.0, 0.5]
    assert camera_cfg.cam_distance > 4.0
    assert camera_cfg.cam_elevation == -25.0
    assert camera_cfg.cam_azimuth == 135.0


def test_mujoco_visual_xml_paths_prefer_backend_visual_scene(tmp_path: Path):
    mod = _load_script("visualize_task_env")
    robot_xml = tmp_path / "robot.xml"
    visual_xml = tmp_path / "scene.xml"

    class FakeScene:
        model_file = str(robot_xml)

    class FakeBackend:
        scene_visual_model_file = str(visual_xml)

    class FakeEnv:
        _backend = FakeBackend()
        cfg = type("Cfg", (), {"scene": FakeScene()})()

    parent, robot = mod._mujoco_visual_xml_paths(FakeEnv())

    assert parent == visual_xml
    assert robot == robot_xml


def _keyboard_env(
    with_commands: bool = True,
    *,
    env_cls_name: str = "Env",
    cfg_cls_name: str = "Cfg",
    module: str = "tests.fake_env",
    obs_contains_command: bool = False,
) -> Any:
    info: dict[str, Any] = (
        {"commands": torch.tensor([[0.37, -0.23, 0.19]], dtype=torch.float32)}
        if with_commands
        else {"steps": 0}
    )
    if obs_contains_command:
        info["commands"] = torch.tensor([[0.37, -0.23, 0.19]], dtype=torch.float32)
    commands_cfg = (
        type(
            "Cmds",
            (),
            {
                "vel_limit": [[-0.6, -0.4, -0.8], [1.0, 0.4, 0.8]],
                "heading_command": True,
                "resampling_time": 10.0,
            },
        )()
        if with_commands
        else None
    )
    cfg_type = type(cfg_cls_name, (), {"__module__": module})
    cfg = cfg_type()
    cfg.commands = commands_cfg
    obs = (
        {"obs": torch.tensor([[1.0, 0.37, -0.23, 0.19, 2.0]], dtype=torch.float32)}
        if obs_contains_command
        else {"obs": torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)}
    )
    state = type("State", (), {"info": info, "obs": obs})()
    env_type = type(env_cls_name, (), {"__module__": module})
    env = env_type()
    env.state = state
    env.cfg = cfg
    return env


def test_build_keyboard_commander_disabled_when_flag_off():
    mod = _load_script("play_interactive")
    args = type("Args", (), {"keyboard": False})()
    assert mod._build_keyboard_commander(_keyboard_env(), args) is None


def test_build_keyboard_commander_ignored_without_commands(capsys):
    mod = _load_script("play_interactive")
    args = type("Args", (), {"keyboard": True})()
    assert mod._build_keyboard_commander(_keyboard_env(with_commands=False), args) is None
    assert "no velocity 'commands'" in capsys.readouterr().out


def test_build_keyboard_commander_makes_keyboard_authoritative():
    mod = _load_script("play_interactive")
    env = _keyboard_env()
    args = type(
        "Args", (), {"keyboard": True, "keyboard_step_lin": 0.15, "keyboard_step_ang": 0.25}
    )()

    commander = mod._build_keyboard_commander(env, args)

    assert commander is not None
    assert commander.step_lin == 0.15
    assert commander.step_ang == 0.25
    # Heading P-control and resampling are turned off so they cannot fight the keyboard.
    assert env.cfg.commands.heading_command is False
    assert env.cfg.commands.resampling_time == 0.0
    assert env.state.info["commands"].tolist() == [[0.0, 0.0, 0.0]]


def test_velocity_arrows_require_velocity_command_task_and_policy_obs():
    mod = _load_script("play_interactive")

    joystick_env = _keyboard_env(
        env_cls_name="Go2WalkTask",
        cfg_cls_name="Go2JoystickCfg",
        module="unilab.tasks.locomotion.go2.joystick",
        obs_contains_command=True,
    )
    custom_env = _keyboard_env(
        env_cls_name="CustomTaskEnv",
        cfg_cls_name="CustomTaskCfg",
        module="custom_tasks.example",
        obs_contains_command=True,
    )
    missing_obs_command_env = _keyboard_env(
        env_cls_name="Go2WalkTask",
        cfg_cls_name="Go2JoystickCfg",
        module="unilab.tasks.locomotion.go2.joystick",
        obs_contains_command=False,
    )

    assert mod._should_render_velocity_arrows(joystick_env) is True
    assert mod._should_render_velocity_arrows(custom_env) is False
    assert mod._should_render_velocity_arrows(missing_obs_command_env) is False


def test_handle_command_key_maps_drive_style_keys():
    mod = _load_script("play_interactive")
    commander = mod.KeyboardCommander.from_vel_limit([[-0.6, -0.4, -0.8], [1.0, 0.4, 0.8]])

    mod._handle_command_key(commander, mod._KEY_UP)  # forward (vx +)
    mod._handle_command_key(commander, mod._KEY_LEFT)  # turn left (vyaw +)
    assert commander.command == pytest.approx([0.1, 0.0, 0.2])

    mod._handle_command_key(commander, mod._KEY_RIGHT)  # turn right cancels yaw
    assert commander.command[2] == pytest.approx(0.0)

    before = commander.command.copy()
    mod._handle_command_key(commander, ord("q"))  # unmapped key is a no-op
    assert commander.command.tolist() == before.tolist()

    mod._handle_command_key(commander, mod._KEY_ENTER)  # full stop
    assert commander.command.tolist() == [0.0, 0.0, 0.0]


def test_play_interactive_viewer_model_uses_shared_render_playback_resolver(
    tmp_path: Path, monkeypatch
):
    mod = _load_script("play_interactive")
    visual_xml = tmp_path / "scene.xml"
    visual_xml.write_text("<mujoco/>", encoding="utf-8")

    import mujoco

    loaded_binary: list[str] = []
    resolved: dict[str, object] = {}
    viewer_model = object()

    def fake_from_binary_path(path: str):
        loaded_binary.append(path)
        return viewer_model

    def fake_resolve_render_play_model_files(env, *, num_envs: int, tmp_dir: str | Path):
        resolved["env"] = env
        resolved["num_envs"] = num_envs
        resolved["tmp_dir"] = tmp_dir
        output_path = Path(tmp_dir) / "model_0.mjb"
        output_path.write_bytes(b"fake-mjb")
        return str(output_path)

    monkeypatch.setattr(mujoco.MjModel, "from_binary_path", fake_from_binary_path)
    monkeypatch.setattr(
        mod,
        "resolve_render_play_model_files",
        fake_resolve_render_play_model_files,
    )

    class FakeEnv:
        def get_scene_visual_model_file(self) -> str:
            return str(visual_xml)

    env = FakeEnv()
    model = mod._load_viewer_model(env, use_env_visual_model=False)

    assert model is viewer_model
    assert len(loaded_binary) == 1
    assert Path(loaded_binary[0]).name == "model_0.mjb"
    assert resolved["env"] is env
    assert resolved["num_envs"] == 1
    assert Path(resolved["tmp_dir"]).name.startswith("unilab-interactive-viewer-")


def test_play_interactive_debug_overlays_bind_shared_unisim_conversion():
    """The interactive viewer injects overlays through unisim's shared conversion."""
    mod = _load_script("play_interactive")
    shared = importlib.import_module("unisim.visualization.debug_primitives")

    assert mod.append_debug_primitives is shared.append_debug_primitives
    assert mod.segment_arrow is shared.segment_arrow
    # The transitional UniLab injector is gone: no re-export, shim, or alias.
    assert importlib.util.find_spec("unilab.visualization.debug_primitives") is None
    assert not hasattr(mod, "append_debug_primitives_to_scene")


def _minimal_playback_cfg() -> Any:
    return OmegaConf.create({"training": {"device": "cpu"}, "algo": {"algo": "ppo"}})


def test_play_interactive_requires_composed_hydra_config():
    mod = _load_script("play_interactive")
    args = SimpleNamespace(
        algo="ppo",
        task="g1_walk_flat",
        sim="mujoco",
        load_run="-1",
        checkpoint=None,
        action_mode="policy",
        policy_obs_mode="actor",
    )

    for bad_cfg in (None, {"training": {}, "algo": {}}):
        with pytest.raises(ValueError, match="composed Hydra config"):
            mod.play_interactive(args, bad_cfg)


def test_create_playback_session_requires_composed_hydra_config():
    mod = _load_script("play_interactive")
    args = SimpleNamespace(task="g1_walk_flat", sim="mujoco")

    with pytest.raises(ValueError, match="composed Hydra config"):
        mod.create_playback_session(args, None, algo="ppo")


def test_play_interactive_binds_mjwarp_process_device_before_session(monkeypatch):
    mod = _load_script("play_interactive")
    bound: list[tuple[str, str]] = []
    monkeypatch.setattr(
        mod,
        "configure_backend_process_device",
        lambda backend_type, device: bound.append((backend_type, device)),
    )
    monkeypatch.setattr(mod, "_select_playback_device", lambda cfg: "cuda:0")
    monkeypatch.setattr(mod, "available_backends_for_task", lambda task: ["mjwarp"])

    def _stop_before_session(**kwargs):
        raise RuntimeError("stop-before-session")

    monkeypatch.setattr(mod, "create_rsl_rl_playback_session", _stop_before_session)

    args = SimpleNamespace(
        algo="ppo",
        task="g1_walk_flat",
        sim="mjwarp",
        load_run="-1",
        checkpoint=None,
        action_mode="policy",
        policy_obs_mode="actor",
    )
    with pytest.raises(RuntimeError, match="stop-before-session"):
        mod.play_interactive(args, _minimal_playback_cfg())

    assert bound == [("mjwarp", "cuda:0")]


def test_play_interactive_device_binding_is_noop_for_mujoco(monkeypatch):
    mod = _load_script("play_interactive")
    bound: list[tuple[str, str]] = []
    monkeypatch.setattr(
        mod,
        "configure_backend_process_device",
        lambda backend_type, device: bound.append((backend_type, device)),
    )
    monkeypatch.setattr(mod, "_select_playback_device", lambda cfg: "cuda:0")
    monkeypatch.setattr(mod, "available_backends_for_task", lambda task: ["mujoco"])

    def _stop_before_session(**kwargs):
        raise RuntimeError("stop-before-session")

    monkeypatch.setattr(mod, "create_rsl_rl_playback_session", _stop_before_session)

    args = SimpleNamespace(
        algo="ppo",
        task="g1_walk_flat",
        sim="mujoco",
        load_run="-1",
        checkpoint=None,
        action_mode="policy",
        policy_obs_mode="actor",
    )
    with pytest.raises(RuntimeError, match="stop-before-session"):
        mod.play_interactive(args, _minimal_playback_cfg())

    assert bound == [("mujoco", "cuda:0")]


def test_play_interactive_disables_env_compile_override(monkeypatch):
    import unilab.base.config_adapter as config_adapter_mod

    mod = _load_script("play_interactive")
    captured_overrides: list[dict[str, object] | None] = []

    monkeypatch.setattr(mod, "configure_backend_process_device", lambda backend_type, device: None)
    monkeypatch.setattr(mod, "_select_playback_device", lambda cfg: "cuda:0")
    monkeypatch.setattr(mod, "available_backends_for_task", lambda task: ["mjwarp"])
    monkeypatch.setattr(
        mod,
        "build_offpolicy_env_cfg_override",
        lambda algo, cfg, root_dir: {
            "compile": {"mode": "agent_cuda", "whole_step_cuda_graph": True}
        },
    )
    monkeypatch.setattr(
        config_adapter_mod,
        "create_env",
        lambda cfg, **kwargs: captured_overrides.append(kwargs["env_cfg_override"]),
    )

    def _invoke_factory(*, env_factory, **kwargs):
        env_factory(1)
        raise RuntimeError("stop-after-env-factory")

    monkeypatch.setattr(mod, "create_sac_playback_session", _invoke_factory)

    args = SimpleNamespace(
        algo="flashsac",
        task="g1_motion_tracking",
        sim="mjwarp",
        load_run="-1",
        checkpoint=None,
        action_mode="policy",
        policy_obs_mode="actor",
    )
    with pytest.raises(RuntimeError, match="stop-after-env-factory"):
        mod.create_playback_session(args, _minimal_playback_cfg(), algo="flashsac", num_envs=1)

    assert len(captured_overrides) == 1
    override = captured_overrides[0]
    assert isinstance(override, dict)
    assert override["compile"] == {"mode": "eager", "whole_step_cuda_graph": False}
