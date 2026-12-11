"""Tests for Hydra owner YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest

# CPU-bound on the single-core CI runner; kept in the slow lane (make test-slow).
pytestmark = pytest.mark.slow

CONF_DIR = Path(__file__).parent.parent.parent / "src" / "unilab" / "conf"

X2_ACTION_SCALE = [0.25] * 29


# ---------------------------------------------------------------------------
# Hydra YAML loading — offpolicy
# ---------------------------------------------------------------------------


def test_offpolicy_sac_defaults():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "sac"), version_base="1.3"):
        cfg = compose("config")
    assert cfg.algo.algo == "sac"
    assert cfg.algo.num_envs == 2048


def test_offpolicy_sac_g1_task_overrides():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "sac"), version_base="1.3"):
        cfg = compose("config", overrides=["task=g1_walk_flat/mujoco"])
    assert cfg.algo.num_envs == 2048
    assert cfg.algo.max_iterations == 5000
    assert cfg.algo.algo_params.target_entropy_ratio == pytest.approx(0.0)
    assert cfg.algo.algo_params.use_compile is True
    assert cfg.training.task_name == "G1WalkFlat"

    assert cfg.env.actions.joint_pos.scale == pytest.approx(1.0)
    assert cfg.env.observations.policy.terms.gait_phase.params.init_mode == "offset_phase"
    assert cfg.env.events.reset_root_state_uniform.params.velocity_range.x == [-0.5, 0.5]


def test_offpolicy_flashsac_g1_task_overrides():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "flashsac"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=["task=g1_walk_flat/mujoco"],
        )
    assert cfg.algo.algo == "flashsac"
    assert cfg.algo.algo_params.use_compile is True
    assert cfg.algo.algo_params.compile_full_objectives is True
    assert cfg.algo.algo_params.use_whole_cycle_cuda_graph is True


def test_offpolicy_flashsac_go2_task_overrides():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "flashsac"), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=["task=go2_joystick_flat/mujoco"],
        )
    assert cfg.algo.algo == "flashsac"
    assert cfg.training.task_name == "Go2JoystickFlat"
    assert cfg.training.sim_backend == "mujoco"
    assert cfg.algo.num_envs == 1024
    assert cfg.algo.max_iterations == 4000
    assert cfg.algo.tau == pytest.approx(0.05)
    assert cfg.algo.replay_buffer_n == 4096
    assert cfg.algo.updates_per_step == 2
    assert cfg.reward.swing_feet_z.weight == pytest.approx(4.0)
    assert cfg.env.actions.joint_pos.scale == pytest.approx(0.4)


def test_g1_task_owner_yamls_preserve_legacy_and_walk_observation_profiles():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    def uses_walk_profile(config_group: str, overrides: list[str]) -> bool:
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(CONF_DIR / config_group), version_base="1.3"):
            cfg = compose("config", overrides=overrides)
        gyro_scale = cfg.env.observations.policy.terms.base_ang_vel.get("scale")
        if gyro_scale is None:
            return False
        assert gyro_scale == pytest.approx(0.25)
        assert cfg.env.observations.policy.terms.joint_vel.scale == pytest.approx(0.05)
        assert cfg.env.observations.critic.terms.base_lin_vel.scale == pytest.approx(2.0)
        return True

    assert uses_walk_profile("ppo", ["task=g1_walk_flat/mujoco"]) is False
    assert uses_walk_profile("appo", ["task=g1_walk_flat/mujoco"]) is False
    assert uses_walk_profile("sac", ["task=g1_walk_flat/mujoco"]) is True
    assert uses_walk_profile("flashsac", ["task=g1_walk_flat/mujoco"]) is True


# ---------------------------------------------------------------------------
# Hydra YAML loading — appo
# ---------------------------------------------------------------------------


def test_appo_defaults():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "appo"), version_base="1.3"):
        cfg = compose("config")
    assert cfg.algo.algo == "appo"
    assert cfg.algo.max_iterations == 150
    assert cfg.algo.algorithm.enable_compile is False


def test_appo_g1_task_overrides():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "appo"), version_base="1.3"):
        cfg = compose("config", overrides=["task=g1_walk_flat/mujoco"])
    assert cfg.algo.max_iterations == 500
    assert cfg.algo.save_interval == 100
    assert cfg.training.task_name == "G1WalkFlat"
    assert "curriculum" not in cfg.env


# ---------------------------------------------------------------------------
# Hydra YAML loading — ppo
# ---------------------------------------------------------------------------


def test_ppo_go2_max_iterations():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose("config", overrides=["task=go2_joystick_flat/mujoco"])
    assert cfg.algo.max_iterations == 151
    assert "actor" in cfg.algo.obs_groups


def test_ppo_g1_num_envs():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose("config", overrides=["task=g1_walk_flat/mujoco"])
    assert cfg.algo.num_envs == 2048
    assert cfg.algo.max_iterations == 2200
    assert cfg.training.task_name == "G1WalkFlat"
    assert "curriculum" not in cfg.env


def test_ppo_go2_num_envs():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose("config", overrides=["task=go2_joystick_flat/mujoco"])
    assert cfg.algo.num_envs == 1024
    assert cfg.algo.max_iterations == 151


def test_ppo_g1_motion_tracking():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        cfg = compose("config", overrides=["task=g1_motion_tracking/mujoco"])
    assert cfg.training.task_name == "G1MotionTracking"
    assert cfg.algo.max_iterations == 15000
    assert cfg.algo.algorithm.entropy_coef == pytest.approx(0.005)

    assert cfg.interactive.action_mode == "zero"
    assert cfg.env.commands.motion.params.sampling_mode == "adaptive"
    assert cfg.env.commands.motion.params.truncate_on_clip_end is False
    assert cfg.env.sim_dt == pytest.approx(1.0 / 150.0)
    assert cfg.env.actions.joint_pos.scale == pytest.approx(X2_ACTION_SCALE[0])
    assert cfg.env.terminations.anchor_pos.params.threshold == pytest.approx(0.25)
    assert cfg.env.terminations.ee_body_pos.params.threshold == pytest.approx(0.25)
    assert "undesired_contacts" not in cfg.env.terminations
    assert cfg.reward.motion_joint_pos.weight == pytest.approx(0.0)
    assert cfg.reward.motion_joint_vel.weight == pytest.approx(0.0)
    assert cfg.reward.motion_body_pos.weight == pytest.approx(1.0)
    assert cfg.reward.motion_body_ori.weight == pytest.approx(1.0)
    assert "motion_ee_body_pos_z" not in cfg.reward
    assert cfg.reward.action_rate_l2.weight == pytest.approx(-0.1)
    assert "undesired_contacts" not in cfg.reward
