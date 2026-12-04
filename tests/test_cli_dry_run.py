from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from unilab import cli


def _route_args(mode: str) -> list[str]:
    args = ["--algo", "sac", "--task", "g1_walk_flat", "--sim", "mujoco"]
    if mode == "eval":
        args.extend(["--load-run", "missing-run", "--render-mode", "record"])
    return args


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_dry_run_json_is_static_and_does_not_execute(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("dry-run invoked a runtime check or child process")

    monkeypatch.setattr(cli, "_check_runtime_requirements", fail_if_called)
    monkeypatch.setattr(cli, "run_process_with_graceful_interrupt", fail_if_called)
    monkeypatch.setattr(cli, "find_spec", fail_if_called)

    rc = getattr(cli, f"{mode}_main")([*_route_args(mode), "--dry-run", "--json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    data = payload["data"]
    assert rc == 0
    assert captured.err == ""
    assert payload["schema_version"] == 1
    assert payload["command"] == mode
    assert payload["status"] == "ok"
    assert payload["errors"] == []
    assert data["owner"] == "mujoco"
    assert data["runtime_checks_executed"] is False
    assert data["argv"][1].endswith("train_sac.py")
    assert "task=g1_walk_flat/mujoco" in data["overrides"]
    assert data["cwd"] == str(Path.cwd())
    assert data["warnings"] == ["Runtime dependency checks were not executed during dry-run."]
    if mode == "train":
        assert "<run_dir>/model_*.pt" in data["expected_outputs"]
    else:
        assert data["expected_outputs"] == ["<run_dir>/play_video.mp4"]
        assert "algo.load_run=missing-run" in data["overrides"]


def test_train_record_dry_run_includes_video_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.train_main([*_route_args("train"), "--render-mode", "record", "--dry-run", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["data"]["expected_outputs"] == [
        "<run_dir>/run_config.json",
        "<run_dir>/run_summary.json",
        "<run_dir>/model_*.pt",
        "<run_dir>/play_video.mp4",
    ]

    rc = cli.train_main(
        [
            *_route_args("train"),
            "--render-mode",
            "record",
            "training.no_play=true",
            "--dry-run",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert "<run_dir>/play_video.mp4" not in payload["data"]["expected_outputs"]


def test_json_requires_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.train_main([*_route_args("train"), "--json"])

    assert exc_info.value.code == 2
    assert "--json requires --dry-run" in capsys.readouterr().err


def test_dry_run_json_rejects_help_without_human_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.train_main([*_route_args("train"), "--dry-run", "--json", "--help"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == 2
    assert captured.err == ""
    assert payload["status"] == "error"
    assert "--help is not available" in payload["errors"][0]["message"]


def test_long_option_abbreviations_are_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.train_main([*_route_args("train"), "--dry", "--json"])

    assert exc_info.value.code == 2
    assert "--json requires --dry-run" in capsys.readouterr().err


def test_dry_run_json_reports_argparse_errors(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.train_main(
        ["--algo", "sac", "--task", "g1_walk_flat", "--sim", "invalid", "--dry-run", "--json"]
    )

    payload = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert payload["status"] == "error"
    assert payload["data"] is None
    assert "invalid choice" in payload["errors"][0]["message"]


def test_dry_run_json_reports_route_errors(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.train_main(
        [*_route_args("train"), "training.sim_backend=mujoco", "--dry-run", "--json"]
    )

    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["status"] == "error"
    assert "Route-defining Hydra overrides" in payload["errors"][0]["message"]


def test_eval_fallback_plan_matches_command_and_preserves_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "train_rsl_rl.py").write_text("", encoding="utf-8")
    owner_dir = tmp_path / "conf" / "ppo" / "task" / "go2_joystick_flat"
    owner_dir.mkdir(parents=True)
    (owner_dir / "mjwarp.yaml").write_text("training:\n  sim_backend: mjwarp\n", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "find_spec",
        lambda name: object() if name in {"mujoco", "mjbatch"} else None,
    )
    kwargs = {
        "mode": "eval",
        "algo": "ppo",
        "task": "go2_joystick_flat",
        "sim": "mujoco",
        "overrides": [],
        "load_run": "run_1",
        "render_mode": "record",
        "root": tmp_path,
    }

    plan = cli._build_plan(**kwargs, check_runtime=False)
    command = cli.build_command(**kwargs)

    assert list(plan.argv) == command
    assert plan.owner == "mjwarp"
    assert "training.sim_backend=mujoco" in plan.overrides
    assert plan.warnings[0].startswith("[eval] no owner config for sim=mujoco")
    assert capsys.readouterr().err == plan.warnings[0] + "\n"

    with pytest.raises(SystemExit, match="--load-run"):
        cli.build_command(**{**kwargs, "load_run": "../invalid"})
    assert capsys.readouterr().err == plan.warnings[0] + "\n"


def test_macos_dry_run_does_not_resolve_launcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "play_interactive.py").write_text("", encoding="utf-8")
    owner_dir = tmp_path / "conf" / "ppo" / "task" / "go2_joystick_flat"
    owner_dir.mkdir(parents=True)
    (owner_dir / "mujoco.yaml").write_text("training:\n  sim_backend: mujoco\n", encoding="utf-8")
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")

    def fail_if_called():
        raise AssertionError("dry-run resolved the macOS launcher")

    monkeypatch.setattr(cli, "_interactive_mujoco_executable", fail_if_called)
    plan = cli._build_plan(
        mode="eval",
        algo="ppo",
        task="go2_joystick_flat",
        sim="mujoco",
        overrides=[],
        load_run="run_1",
        render_mode="interactive",
        root=tmp_path,
        check_runtime=False,
    )

    assert plan.argv[0] == sys.executable
    assert "The macOS mjpython launcher was not resolved during dry-run." in plan.warnings


def test_dry_run_subprocess_has_no_heavy_imports_network_or_filesystem_writes(
    tmp_path: Path,
) -> None:
    code = """
import json
import socket
import sys

def blocked(*args, **kwargs):
    raise AssertionError("dry-run attempted network access")

socket.create_connection = blocked
socket.socket.connect = blocked
import huggingface_hub
huggingface_hub.hf_hub_download = blocked
from unilab import cli
rc = cli.eval_main([
    "--algo", "sac", "--task", "g1_walk_flat", "--sim", "mujoco",
    "--load-run", "missing-run", "--dry-run", "--json",
])
assert rc == 0
forbidden = (
    "torch", "tensordict", "unisim", "mujoco", "unilab.base", "unilab.envs",
    "unilab.tasks", "unilab.managers", "unilab.training", "unilab.visualization",
)
loaded = [
    name for name in sys.modules
    if any(name == root or name.startswith(root + ".") for root in forbidden)
]
assert not loaded, f"dry-run imported heavy modules: {loaded}"
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "ok"
    assert list(tmp_path.iterdir()) == []


def test_codex_skill_stays_scoped_to_the_canonical_smoke_workflow() -> None:
    skill = (
        Path(__file__).resolve().parents[1]
        / ".agents"
        / "skills"
        / "unilab-smoke-train-eval"
        / "SKILL.md"
    )
    text = skill.read_text(encoding="utf-8")

    assert text.startswith("---\nname: unilab-smoke-train-eval\n")
    assert "sac/g1_walk_flat/mujoco" in text
    assert "training.log_root" in text
    assert "--dry-run --json" in text
    assert "--render-mode record" in text
    assert "--render-mode none" not in text
    assert "model_3.pt" in text
    assert "update_count=3" in text
    assert "ffprobe" in text
    assert "src/unilab/scripts/train_" not in text
