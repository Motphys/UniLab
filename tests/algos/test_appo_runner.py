"""Slow integration tests for APPORunner.

Requires MuJoCo to be installed. Run with:
    uv run pytest -m slow -v           # init + close + full training iteration
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

pytest.importorskip("mujoco")
pytest.importorskip(
    "unisim.backend.mujoco.backend",
    reason="unisim-core MuJoCo adapter (mjbatch build) not available",
)

from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.env_factory import registry_env_factory
from unilab.rl.algos.appo.runner import APPORunner


def _small_runner_cfg(**algorithm):
    """Runner input with a small MLP actor and critic.

    ``schedule`` is spelled out because the runner falls back to ``fixed``
    while training uses the adaptive schedule.
    """
    return {
        "actor": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": [64, 64],
            "distribution_cfg": {"class_name": "rsl_rl.modules.distribution.GaussianDistribution"},
        },
        "critic": {"class_name": "rsl_rl.models.MLPModel", "hidden_dims": [64, 64]},
        "algorithm": {"schedule": "adaptive", **algorithm},
    }


@pytest.mark.slow
@pytest.mark.parametrize("env_name", ["Go2JoystickFlat"])
def test_appo_runner_learn_two_iterations(env_name):
    """APPO learn test must use a real env — DummyFlatTest is not registered in
    the collector subprocess (mp.spawn) so registry.make() would fail there."""
    cfg = _small_runner_cfg(num_learning_epochs=1, num_mini_batches=2)

    root_dir = Path(__file__).parents[2]
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(root_dir / "src" / "unilab" / "conf" / "appo"), version_base="1.3"
    ):
        hydra_cfg = compose("config", overrides=["task=go2_joystick_flat/mujoco"])
    env_cfg_overrides = EnvConfigAdapter(hydra_cfg, root_dir=root_dir).build_task_env_cfg_override()

    runner = APPORunner(
        env_name=env_name,
        env_factory=registry_env_factory(env_name, "mujoco"),
        env_cfg_overrides=env_cfg_overrides,
        rl_cfg=cfg,
        device="cpu",
        num_envs=128,
        steps_per_env=8,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        runner.learn(max_iterations=2, save_interval=0, log_dir=tmpdir)

    runner.close()


@pytest.mark.slow
def test_appo_runner_close_is_idempotent(mock_env_name):
    runner = APPORunner(
        env_name=mock_env_name,
        env_factory=registry_env_factory(mock_env_name, "mujoco"),
        env_cfg_overrides={},
        rl_cfg=_small_runner_cfg(),
        num_envs=4,
        steps_per_env=4,
    )
    runner.close()
    runner.close()  # must not raise
