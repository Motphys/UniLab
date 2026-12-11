"""Hydra owner contract of the Franka pick-cube task.

The task ports MuJoCo Playground's ``PandaPickCubeCartesian`` (``vision=True``).
These tests pin the owner YAMLs to that upstream contract and check that the
scene declares everything the owner names. They need no simulator runtime.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).parents[2]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
FRANKA_DIR = ROOT_DIR / "src" / "unilab" / "assets" / "robots" / "franka"
TASK = "franka_pick_cube_vision"
TERMS = "unilab.tasks.manipulation.franka.manager_terms"
ARM_JOINTS = [f"joint{index}" for index in range(1, 8)]
FLOOR_SENSORS = [
    "left_finger_pad_floor_found",
    "right_finger_pad_floor_found",
    "hand_capsule_floor_found",
]


def _compose_ppo(task: str) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=[f"task={task}"])


def _plain(value: Any) -> Any:
    return OmegaConf.to_container(value, resolve=True)


def test_base_owner_pins_the_upstream_task_contract() -> None:
    cfg = _compose_ppo(f"{TASK}/base")
    env = cfg.env

    assert env.scene.model_file == "src/unilab/assets/robots/franka/scene_pick_cube.xml"
    assert env.scene.default_keyframe_name == "low_home"
    # 50 ms control period over ten 5 ms substeps, 200 steps per episode.
    assert env.sim_dt == pytest.approx(0.005)
    assert env.ctrl_dt == pytest.approx(0.05)
    assert env.max_episode_seconds == pytest.approx(10.0)
    assert env.scale_rewards_by_dt is False

    robot = env.scene.entities.robot
    assert robot.root_body_name == "link0"
    assert list(robot.joint_names) == [*ARM_JOINTS, "finger_joint1", "finger_joint2"]
    assert list(robot.actuator_names) == [f"actuator{index}" for index in range(1, 9)]
    assert list(robot.site_names) == ["gripper"]
    assert env.scene.entities.box.root_body_name == "box"
    assert list(env.scene.entities.box.body_names) == ["box"]


def test_policy_observation_excludes_the_privileged_box_state() -> None:
    """The policy group is proprioceptive only; the box state is critic-only."""
    cfg = _compose_ppo(f"{TASK}/base")
    observations = cfg.env.observations

    assert list(observations.policy.terms) == ["joint_pos", "joint_vel", "actions"]
    assert observations.policy.terms.actions.params == {"action_name": "arm"}
    assert list(observations.critic.terms) == ["joint_pos", "joint_vel", "actions", "box_state"]
    assert _plain(observations.critic.terms.joint_pos) == _plain(
        observations.policy.terms.joint_pos
    )
    assert _plain(observations.critic.terms.joint_vel) == _plain(
        observations.policy.terms.joint_vel
    )
    assert observations.critic.terms.box_state.func == f"{TERMS}.BoxState"
    assert _plain(observations.critic.terms.box_state.params) == {
        "gripper_site": "gripper",
        "arm_joint_names": ARM_JOINTS,
        "box_init_x_offset": -0.03,
        "target_height": 0.20,
    }
    assert cfg.env.policy_observation_group == "policy"
    assert cfg.env.critic_observation_group == "critic"
    # 9 joint positions + 9 joint velocities + 3 actions.
    assert list(cfg.algo.obs_groups.actor) == ["actor"]
    assert list(cfg.algo.obs_groups.critic) == ["critic"]


def test_action_event_reward_and_terminations_match_upstream() -> None:
    cfg = _compose_ppo(f"{TASK}/base")
    env = cfg.env

    action = env.actions.arm
    assert action._target_ == f"{TERMS}.CartesianIncrementActionCfg"
    assert action.entity_name == "robot"
    assert list(action.arm_joint_names) == ARM_JOINTS
    assert action.gripper_joint_name == "finger_joint1"
    assert list(action.actuator_names) == [f"actuator{index}" for index in range(1, 9)]
    assert (action.action_scale, action.gripper_rate) == (0.005, 0.02)
    assert list(action.tip_position_min) == [0.25, -0.32, 0.02]
    assert list(action.tip_position_max) == [0.77, 0.32, 0.5]

    assert list(env.events) == ["reset_scene"]
    reset = env.events.reset_scene
    assert reset.func == f"{TERMS}.PickSceneReset"
    assert reset.mode == "reset"
    assert reset.params.robot_entity == action.entity_name
    assert reset.params.box_entity == "box"
    assert list(reset.params.arm_joint_names) == list(action.arm_joint_names)
    assert reset.params.bootstrap_keyframe == action.bootstrap_keyframe == "picked"
    assert action.reset_term == "reset_scene"
    assert reset.params.box_init_x_offset == pytest.approx(-0.03)
    assert list(reset.params.y_range) == [-0.05, 0.05]
    assert reset.params.height == pytest.approx(0.0)
    assert reset.params.bootstrap_probability == pytest.approx(0.05)

    assert list(env.terminations) == ["time_out", "success", "out_of_bounds"]
    assert env.terminations.time_out.time_out is True
    assert env.terminations.success.func == f"{TERMS}.BoxAtTarget"
    assert env.terminations.success.params == {"target_height": 0.20, "success_threshold": 0.05}
    assert env.terminations.out_of_bounds.func == f"{TERMS}.BoxOutOfBounds"
    assert env.terminations.out_of_bounds.params == {"limit": 1.0}

    assert list(cfg.reward) == ["pick_progress"]
    reward = cfg.reward.pick_progress
    assert reward.func == f"{TERMS}.PickProgressReward"
    assert reward.weight == pytest.approx(1.0)
    assert reward.params.gripper_site == "gripper"
    assert list(reward.params.floor_contact_sensors) == FLOOR_SENSORS
    assert reward.params.gripper_box_weight == pytest.approx(4.0)
    assert reward.params.box_target_weight == pytest.approx(8.0)
    assert reward.params.no_floor_collision_weight == pytest.approx(0.25)
    assert reward.params.reach_distance == pytest.approx(0.012)
    assert reward.params.lifted_height == pytest.approx(0.05)
    assert reward.params.lifted_reward == pytest.approx(0.5)
    assert reward.params.target_height == env.terminations.success.params.target_height
    assert reward.params.success_threshold == env.terminations.success.params.success_threshold
    assert reward.params.success_reward == pytest.approx(2.0)
    # The fixed target sits above the box init line: reward and observation
    # derive it from the same joint names and offset as the reset.
    box_state = env.observations.critic.terms.box_state.params
    for target_params in (reward.params, box_state):
        assert list(target_params.arm_joint_names) == list(reset.params.arm_joint_names)
        assert target_params.box_init_x_offset == reset.params.box_init_x_offset
        assert target_params.target_height == env.terminations.success.params.target_height


def test_mjwarp_leaf_only_selects_the_backend() -> None:
    base = _compose_ppo(f"{TASK}/base")
    cfg = _compose_ppo(f"{TASK}/mjwarp")

    assert cfg.training.task_name == "FrankaPickCubeVision"
    assert cfg.training.sim_backend == "mjwarp"
    # mjwarp has no online renderer; rollouts are rendered offline from the record.
    assert cfg.training.play_render_mode == "record"
    assert cfg.algo == base.algo
    assert cfg.reward == base.reward
    assert (cfg.env.mjwarp_nconmax, cfg.env.mjwarp_njmax) == (128, 256)
    leaf_env = _plain(cfg.env)
    base_env = _plain(base.env)
    assert isinstance(leaf_env, dict) and isinstance(base_env, dict)
    del leaf_env["mjwarp_nconmax"], leaf_env["mjwarp_njmax"]
    assert leaf_env == base_env


def test_algo_follows_the_upstream_vision_recipe() -> None:
    algo = _compose_ppo(f"{TASK}/base").algo

    assert algo.num_envs == 1024
    assert algo.num_steps_per_env == 10
    # 10M env steps / (1024 envs x 10 steps).
    assert algo.max_iterations * algo.num_envs * algo.num_steps_per_env >= 10_000_000
    assert algo.max_iterations * algo.num_envs * algo.num_steps_per_env < 10_100_000
    algorithm = algo.algorithm
    assert algorithm.learning_rate == pytest.approx(1.0e-3)
    assert algorithm.schedule == "fixed"
    assert algorithm.entropy_coef == pytest.approx(0.01)
    assert algorithm.clip_param == pytest.approx(0.3)
    assert algorithm.gamma == pytest.approx(0.97)
    assert algorithm.lam == pytest.approx(0.95)
    assert (algorithm.num_learning_epochs, algorithm.num_mini_batches) == (8, 8)
    assert algorithm.max_grad_norm == pytest.approx(1.0)


def test_owner_materializes_into_the_manager_cfg() -> None:
    """The owner YAMLs resolve to the concrete task term classes."""
    pytest.importorskip("rsl_rl", reason="the PPO owner resolves the rsl-rl runner")
    from unilab.base import registry
    from unilab.base.config_adapter import EnvConfigAdapter
    from unilab.base.config_materialization import apply_cfg_overrides
    from unilab.envs import ManagerBasedRlEnvCfg
    from unilab.tasks.manipulation.franka import manager_terms as terms

    registry.ensure_registries()
    hydra_cfg = _compose_ppo(f"{TASK}/mjwarp")
    env_override = EnvConfigAdapter(hydra_cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env_cfg = registry.materialize_env_config("FrankaPickCubeVision")

    assert isinstance(env_cfg, ManagerBasedRlEnvCfg)
    apply_cfg_overrides(env_cfg, env_override)
    env_cfg.validate()

    action = env_cfg.actions["arm"]
    assert isinstance(action, terms.CartesianIncrementActionCfg)
    reset = env_cfg.events["reset_scene"]
    assert reset.func is terms.PickSceneReset and reset.mode == "reset"
    assert env_cfg.rewards["pick_progress"].func is terms.PickProgressReward
    assert env_cfg.rewards["pick_progress"].weight == pytest.approx(1.0)
    assert env_cfg.terminations["success"].func is terms.BoxAtTarget
    assert env_cfg.terminations["out_of_bounds"].func is terms.BoxOutOfBounds
    assert "box_state" not in env_cfg.observations["policy"].terms
    assert env_cfg.observations["critic"].terms["box_state"].func is terms.BoxState
    assert list(action.arm_joint_names) == list(reset.params["arm_joint_names"])
    assert action.bootstrap_keyframe == reset.params["bootstrap_keyframe"]
    reward = env_cfg.rewards["pick_progress"]
    assert list(reward.params["arm_joint_names"]) == list(reset.params["arm_joint_names"])
    assert reward.params["box_init_x_offset"] == reset.params["box_init_x_offset"]


def test_scene_declares_everything_the_owner_names() -> None:
    """Names in the owner YAMLs exist in the scene and robot MJCF fragments."""
    scene = ET.parse(FRANKA_DIR / "scene_pick_cube.xml").getroot()
    robot = ET.parse(FRANKA_DIR / "franka.xml").getroot()
    cfg = _compose_ppo(f"{TASK}/base").env

    def names(element: ET.Element, tag: str) -> set[str]:
        return {node.get("name") for node in element.iter(tag)}

    assert {include.get("file") for include in scene.iter("include")} == {"franka.xml"}
    assert names(scene, "body") >= {"box", "target"}
    assert names(scene, "freejoint") == {"box_joint"}
    assert names(scene, "camera") == {"front"}
    assert names(scene, "geom") >= {"floor", "box"}
    assert names(scene, "key") >= {"low_home", "picked"}
    assert cfg.scene.default_keyframe_name in names(scene, "key")
    assert names(scene, "contact") >= set(FLOOR_SENSORS)
    assert {contact.get("geom2") for contact in scene.iter("contact") if contact.get("name")} == {
        "floor"
    }
    assert names(robot, "joint") >= {*ARM_JOINTS, "finger_joint1", "finger_joint2"}
    actuators = {child.get("name") for section in robot.iter("actuator") for child in section}
    assert actuators == {f"actuator{index}" for index in range(1, 9)}
    assert names(robot, "site") >= {"gripper"}
    assert names(robot, "geom") >= {"left_finger_pad", "right_finger_pad", "hand_capsule"}
    # The light belongs to the scene, and the scene stays free of mocap bodies
    # so mjwarp tensor resets remain available.
    assert names(scene, "light") >= {"top"}
    assert not list(robot.iter("light"))
    assert not [body for body in (*scene.iter("body"), *robot.iter("body")) if body.get("mocap")]


@pytest.mark.parametrize("key", ["low_home", "picked"])
def test_scene_keyframes_address_every_joint_and_actuator(key: str) -> None:
    scene = ET.parse(FRANKA_DIR / "scene_pick_cube.xml").getroot()
    frame = next(node for node in scene.iter("key") if node.get("name") == key)

    # Seven arm joints, two fingers and the free box (position + quaternion).
    assert len(frame.get("qpos").split()) == 16
    assert len(frame.get("ctrl").split()) == 8
