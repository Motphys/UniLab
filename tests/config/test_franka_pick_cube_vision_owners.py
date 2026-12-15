"""Hydra owner contracts of the Franka pick-cube tasks.

The tasks port MuJoCo Playground's ``PandaPickCubeCartesian`` (``vision=True``).
Three owner sets share one scene and one set of task terms:

* ``franka_pick_cube_vision``: pixels-only policy and value function (upstream
  vision recipe);
* ``franka_pick_cube_vision_privileged_critic``: the same pixels-only policy
  with an MLP value function over privileged state;
* ``franka_pick_cube_state``: the state-based baseline.

These tests pin the owner YAMLs to that upstream contract and check that the
scene declares everything the owners name. They need no simulator runtime; the
geometry of the scene is read through MuJoCo when it is installed.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).parents[2]
CONF_DIR = ROOT_DIR / "src" / "unilab" / "conf"
FRANKA_DIR = ROOT_DIR / "src" / "unilab" / "assets" / "robots" / "franka"
TERMS = "unilab.tasks.manipulation.franka.manager_terms"
PIXEL_MODEL = "unilab.tasks.manipulation.franka.pixel_models.PixelModel"
ARM_JOINTS = [f"joint{index}" for index in range(1, 8)]
ROBOT_BODY_NAMES = [
    "link0",
    *[f"link{index}" for index in range(1, 8)],
    "hand",
    "left_finger",
    "right_finger",
]
FLOOR_SENSORS = [
    "left_finger_pad_floor_found",
    "right_finger_pad_floor_found",
    "hand_capsule_floor_found",
]
OWNER_TASKS = {
    "franka_pick_cube_vision": "FrankaPickCubeVision",
    "franka_pick_cube_vision_privileged_critic": "FrankaPickCubeVision",
    "franka_pick_cube_state": "FrankaPickCubeState",
}
PIXEL_ONLY_ACTOR_OWNERS = tuple(list(OWNER_TASKS)[:2])
SHOWCASE_BODY = "showcase"
SHOWCASE_CAMERA = "front"
# Share of the half-width of the camera view by which every showcase geom
# clears the view.
SHOWCASE_CLEARANCE = 0.04


def _compose_ppo(task: str, *overrides: str) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF_DIR / "ppo"), version_base="1.3"):
        return compose("config", overrides=[f"task={task}", *overrides])


def _plain(value: Any) -> Any:
    return OmegaConf.to_container(value, resolve=True)


def _actor_terms(cfg: DictConfig) -> dict[str, Any]:
    """Return the observation terms the actor reads, by ``algo.obs_groups.actor``.

    ``actor`` is the whole policy group vector; ``actor/<term>`` is one image
    term of that group. Both name terms of ``env.policy_observation_group``.
    """
    group = cfg.env.observations[cfg.env.policy_observation_group].terms
    terms: dict[str, Any] = {}
    for entry in cfg.algo.obs_groups.actor:
        if entry == "actor":
            terms.update({name: _plain(term) for name, term in group.items()})
        elif entry.startswith("actor/"):
            name = entry.removeprefix("actor/")
            assert name in group, f"actor image entry '{entry}' is not a policy term"
            terms[name] = _plain(group[name])
        else:
            raise AssertionError(f"unexpected actor observation entry '{entry}'")
    return terms


@pytest.mark.parametrize("owner", tuple(OWNER_TASKS))
def test_box_state_reaches_only_a_privileged_critic_group(owner: str) -> None:
    """No observation the policy reads may carry the box state."""
    cfg = _compose_ppo(f"{owner}/mjwarp")

    for name, term in _actor_terms(cfg).items():
        assert not term["func"].endswith("BoxState"), f"{owner}: policy term '{name}' is box state"

    critic_group = OmegaConf.select(cfg.env, "critic_observation_group")
    box_state_groups = {
        group_name
        for group_name, group in cfg.env.observations.items()
        if any(term.func.endswith("BoxState") for term in group.terms.values())
    }
    assert box_state_groups <= ({critic_group} if critic_group is not None else set())
    assert "critic" not in cfg.algo.obs_groups.actor


@pytest.mark.parametrize("owner", PIXEL_ONLY_ACTOR_OWNERS)
def test_policy_observation_is_the_camera_image_only(owner: str) -> None:
    cfg = _compose_ppo(f"{owner}/mjwarp")
    observations = cfg.env.observations

    assert cfg.env.policy_observation_group == "policy"
    assert list(observations.policy.terms) == ["rgb"]
    assert observations.policy.terms.rgb.func == "unilab.envs.mdp.CameraImage"
    assert _plain(observations.policy.terms.rgb.params) == {
        "camera": "front",
        "width": 64,
        "height": 64,
        # The reset boundary re-renders the reset rows through a small renderer.
        "reset_render_max_envs": 128,
    }
    assert _actor_terms(cfg) == _plain(observations.policy.terms)
    assert list(cfg.algo.obs_groups.actor) == ["actor/rgb"]
    # No proprioception reaches the policy: no vector entry is listed.
    assert "actor" not in cfg.algo.obs_groups.actor


@pytest.mark.parametrize("owner", PIXEL_ONLY_ACTOR_OWNERS)
def test_camera_backend_switches_through_an_append_override(owner: str) -> None:
    """uniraster's OptiX backend is one Hydra append away.

    The owner carries no `renderer_options`: `env.observations` belongs to the
    sim2sim contract, so an explicit default here would refuse every run trained
    before the backend existed.
    """
    key = "env.observations.policy.terms.rgb.params.renderer_options"
    assert OmegaConf.select(_compose_ppo(f"{owner}/mjwarp"), key) is None

    cfg = _compose_ppo(f"{owner}/mjwarp", f"+{key}={{backend: optix}}")

    assert _plain(OmegaConf.select(cfg, key)) == {"backend": "optix"}
    assert list(cfg.algo.obs_groups.actor) == ["actor/rgb"]


def test_vision_models_match_the_upstream_network_recipe() -> None:
    algo = _compose_ppo("franka_pick_cube_vision/mjwarp").algo

    # The value function reads the same pixels as the policy, through its own
    # encoder: upstream passes no value state key.
    assert list(algo.obs_groups.critic) == ["policy/rgb"]
    for model in (algo.actor, algo.critic):
        assert model.class_name == PIXEL_MODEL
        assert list(model.hidden_dims) == [128, 128, 128]
        assert model.activation == "swish"
        assert model.obs_normalization is False
    assert algo.actor.output_init_gain == pytest.approx(0.2)
    assert "output_init_gain" not in algo.critic
    assert algo.actor.distribution_cfg.class_name.endswith("GaussianDistribution")


@pytest.mark.parametrize("owner", PIXEL_ONLY_ACTOR_OWNERS)
def test_vision_owners_declare_every_moving_body_for_the_camera_pose_read(owner: str) -> None:
    """The camera image refreshes render-scene bodies from the packed read plan."""
    cfg = _compose_ppo(f"{owner}/mjwarp")
    declared: set[str] = set()
    for entity in cfg.env.scene.entities.values():
        declared.update(entity.body_names)

    for body in ROBOT_BODY_NAMES[1:]:
        assert body in declared, f"{owner}: robot body '{body}' is not declared"
    assert "box" in declared


def test_privileged_critic_variant_keeps_the_pixels_only_policy() -> None:
    cfg = _compose_ppo("franka_pick_cube_vision_privileged_critic/mjwarp")
    vision = _compose_ppo("franka_pick_cube_vision/mjwarp")
    observations = cfg.env.observations

    assert cfg.algo.actor == vision.algo.actor
    assert cfg.algo.obs_groups.actor == vision.algo.obs_groups.actor
    assert observations.policy == vision.env.observations.policy
    assert cfg.env.critic_observation_group == "critic"
    assert list(observations.critic.terms) == ["joint_pos", "joint_vel", "actions", "box_state"]
    assert observations.critic.terms.box_state.func == f"{TERMS}.BoxState"
    assert _plain(observations.critic.terms.box_state.params) == {
        "gripper_site": "gripper",
        "arm_joint_names": ARM_JOINTS,
        "box_init_x_offset": -0.03,
        "target_height": 0.20,
    }
    assert list(cfg.algo.obs_groups.critic) == ["critic"]
    assert cfg.algo.critic.class_name == "rsl_rl.models.MLPModel"
    assert list(cfg.algo.critic.hidden_dims) == [128, 128, 128]
    assert cfg.algo.critic.obs_normalization is True


def test_state_baseline_observes_proprioception_with_a_privileged_critic() -> None:
    cfg = _compose_ppo("franka_pick_cube_state/mjwarp")
    observations = cfg.env.observations

    assert list(observations.policy.terms) == ["joint_pos", "joint_vel", "actions"]
    assert observations.policy.terms.actions.params == {"action_name": "arm"}
    assert list(observations.critic.terms) == ["joint_pos", "joint_vel", "actions", "box_state"]
    for term in ("joint_pos", "joint_vel", "actions"):
        assert _plain(observations.critic.terms[term]) == _plain(observations.policy.terms[term])
    assert observations.critic.terms.box_state.func == f"{TERMS}.BoxState"
    assert _plain(observations.critic.terms.box_state.params) == {
        "gripper_site": "gripper",
        "arm_joint_names": ARM_JOINTS,
        "box_init_x_offset": -0.03,
        "target_height": 0.20,
    }
    assert cfg.env.policy_observation_group == "policy"
    assert cfg.env.critic_observation_group == "critic"
    assert list(cfg.algo.obs_groups.actor) == ["actor"]
    assert list(cfg.algo.obs_groups.critic) == ["critic"]
    assert cfg.algo.actor.class_name == "rsl_rl.models.MLPModel"
    assert cfg.algo.actor.obs_normalization is True


@pytest.mark.parametrize("owner", tuple(OWNER_TASKS))
def test_action_event_reward_and_terminations_match_upstream(owner: str) -> None:
    cfg = _compose_ppo(f"{owner}/base")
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
    # The fixed target sits above the box init line: reward and the privileged
    # observation derive it from the same joint names and offset as the reset.
    target_params = [reward.params]
    for group in env.observations.values():
        if "box_state" in group.terms:
            target_params.append(group.terms.box_state.params)
    for params in target_params:
        assert list(params.arm_joint_names) == list(reset.params.arm_joint_names)
        assert params.box_init_x_offset == reset.params.box_init_x_offset
        assert params.target_height == env.terminations.success.params.target_height


def test_scene_entities_match_upstream() -> None:
    cfg = _compose_ppo("franka_pick_cube_vision/base")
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
    assert list(robot.body_names) == ROBOT_BODY_NAMES
    assert env.scene.entities.box.root_body_name == "box"
    assert list(env.scene.entities.box.body_names) == ["box"]


def test_all_owners_share_one_scene_and_task_terms() -> None:
    """Only the observations, the models, the epochs, the task name and the rendered meshes may differ."""
    owners = {owner: _compose_ppo(f"{owner}/mjwarp") for owner in OWNER_TASKS}

    def shared(cfg: DictConfig) -> dict[str, Any]:
        env = _plain(cfg.env)
        for key in ("observations", "critic_observation_group"):
            env.pop(key, None)
        # The pixels-only owners render the decimated visual twin; physics is the same scene.
        env["scene"].pop("visual_model_file", None)
        # Only the pixels-only owners need the robot bodies on the read plan.
        for entity in env["scene"]["entities"].values():
            if entity.get("root_body_name") == "link0":
                entity.pop("body_names", None)
        # Only the privileged-critic variant trains on four epochs per batch.
        algorithm = _plain(cfg.algo.algorithm)
        algorithm.pop("num_learning_epochs")
        return {"env": env, "reward": _plain(cfg.reward), "algorithm": algorithm}

    reference = shared(owners["franka_pick_cube_vision"])
    for owner, cfg in owners.items():
        assert shared(cfg) == reference, owner
    assert {owner: cfg.algo.algorithm.num_learning_epochs for owner, cfg in owners.items()} == {
        "franka_pick_cube_vision": 8,
        "franka_pick_cube_vision_privileged_critic": 4,
        "franka_pick_cube_state": 8,
    }
    assert {cfg.training.task_name for cfg in owners.values()} == set(OWNER_TASKS.values())


@pytest.mark.parametrize(("owner", "task_name"), tuple(OWNER_TASKS.items()))
def test_mjwarp_leaf_only_selects_the_backend(owner: str, task_name: str) -> None:
    base = _compose_ppo(f"{owner}/base")
    cfg = _compose_ppo(f"{owner}/mjwarp")

    assert cfg.training.task_name == task_name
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
    # The batched camera of both pixels-only owners renders the decimated
    # visual twin; the Menagerie meshes triple the collection time.
    twin = leaf_env["scene"].pop("visual_model_file", None)
    expected = "src/unilab/assets/robots/franka/scene_pick_cube_visual.xml"
    assert twin == (expected if owner in PIXEL_ONLY_ACTOR_OWNERS else None)
    assert leaf_env == base_env


@pytest.mark.parametrize("owner", tuple(OWNER_TASKS))
def test_algo_follows_the_upstream_vision_recipe(owner: str) -> None:
    algo = _compose_ppo(f"{owner}/base").algo

    assert algo.num_envs == 1024
    assert algo.num_steps_per_env == 10
    # The default budget is 147 iterations: 1,505,280 env steps (1.5M).
    assert algo.max_iterations == 147
    assert algo.max_iterations * algo.num_envs * algo.num_steps_per_env == 1_505_280
    algorithm = algo.algorithm
    assert algorithm.learning_rate == pytest.approx(1.0e-3)
    assert algorithm.schedule == "fixed"
    assert algorithm.entropy_coef == pytest.approx(0.01)
    assert algorithm.clip_param == pytest.approx(0.3)
    assert algorithm.gamma == pytest.approx(0.97)
    assert algorithm.lam == pytest.approx(0.95)
    # Eight epochs over eight minibatches upstream and in the pixels-only
    # owner; the state value function of the privileged-critic variant needs
    # four passes over each batch only.
    epochs = 4 if owner == "franka_pick_cube_vision_privileged_critic" else 8
    assert (algorithm.num_learning_epochs, algorithm.num_mini_batches) == (epochs, 8)
    assert algorithm.max_grad_norm == pytest.approx(1.0)


@pytest.mark.parametrize(("owner", "task_name"), tuple(OWNER_TASKS.items()))
def test_owner_materializes_into_the_manager_cfg(owner: str, task_name: str) -> None:
    """The owner YAMLs resolve to the concrete task term classes."""
    pytest.importorskip("rsl_rl", reason="the PPO owner resolves the rsl-rl runner")
    from unilab.base import registry
    from unilab.base.config_adapter import EnvConfigAdapter
    from unilab.base.config_materialization import apply_cfg_overrides
    from unilab.envs import ManagerBasedRlEnvCfg
    from unilab.tasks.manipulation.franka import manager_terms as terms

    registry.ensure_registries()
    hydra_cfg = _compose_ppo(f"{owner}/mjwarp")
    env_override = EnvConfigAdapter(hydra_cfg, root_dir=ROOT_DIR).build_task_env_cfg_override()
    env_cfg = registry.materialize_env_config(task_name)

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
    assert list(action.arm_joint_names) == list(reset.params["arm_joint_names"])
    assert action.bootstrap_keyframe == reset.params["bootstrap_keyframe"]
    reward = env_cfg.rewards["pick_progress"]
    assert list(reward.params["arm_joint_names"]) == list(reset.params["arm_joint_names"])
    assert reward.params["box_init_x_offset"] == reset.params["box_init_x_offset"]
    for term in env_cfg.observations["policy"].terms.values():
        assert term.func is not terms.BoxState
    if env_cfg.critic_observation_group is None:
        assert "critic" not in env_cfg.observations
    else:
        assert env_cfg.observations["critic"].terms["box_state"].func is terms.BoxState
    metrics = env_cfg.metrics
    assert metrics["bootstrapped"].func is terms.BootstrappedEpisode
    assert metrics["floor_start_success"].func is terms.EpisodeSuccess
    assert metrics["bootstrapped_success"].func is terms.EpisodeSuccess
    assert all(term.reduce == "last" for term in metrics.values())


@pytest.mark.parametrize("owner", tuple(OWNER_TASKS))
def test_owners_declare_the_evaluation_metrics(owner: str) -> None:
    """`eval` reports the success rate of floor-start and bootstrapped episodes."""
    cfg = _compose_ppo(f"{owner}/mjwarp")
    metrics = cfg.env.metrics

    assert list(metrics) == ["bootstrapped", "floor_start_success", "bootstrapped_success"]
    assert metrics.bootstrapped.func == f"{TERMS}.BootstrappedEpisode"
    assert _plain(metrics.bootstrapped.params) == {"reset_term": "reset_scene"}
    success = cfg.env.terminations.success.params
    for name, start in (("floor_start_success", "floor"), ("bootstrapped_success", "bootstrapped")):
        assert metrics[name].func == f"{TERMS}.EpisodeSuccess"
        assert _plain(metrics[name].params) == {
            "reset_term": cfg.env.actions.arm.reset_term,
            "target_height": success["target_height"],
            "success_threshold": success["success_threshold"],
            "episode_start": start,
        }
    # The verdict of an episode's final step, never a per-step average.
    assert all(term.reduce == "last" for term in metrics.values())


@pytest.mark.parametrize("owner", PIXEL_ONLY_ACTOR_OWNERS)
def test_vision_owners_end_the_run_at_the_success_criterion(owner: str) -> None:
    """The vision recipes stop once the floor-start success rate passes 99 %."""
    cfg = _compose_ppo(f"{owner}/mjwarp")
    stop = cfg.training.stop_on_success

    assert _plain(stop) == {
        "success_metric": "floor_start_success",
        "cohort_metric": "bootstrapped",
        "threshold": 0.99,
        "warmup_iterations": 50,
        "interval": 25,
        "steps": 40,
        "confirm_steps": 210,
        "confirm_rate": 0.9,
    }
    # Both names are `reduce: last` metrics of the owner, and the step budget
    # the stop rule cuts short stays the cap.
    for name in (stop.success_metric, stop.cohort_metric):
        assert cfg.env.metrics[name].reduce == "last"
    assert cfg.algo.max_iterations == 147


def test_registry_lists_the_pick_cube_tasks() -> None:
    from unilab.base import registry
    from unilab.tasks import PRODUCTION_TASK_NAMES

    registry.ensure_registries()
    assert set(OWNER_TASKS.values()) <= PRODUCTION_TASK_NAMES
    for task_name in OWNER_TASKS.values():
        assert registry.contains(task_name)


def _movable_bodies(root: ET.Element) -> set[str]:
    """Return bodies that move with a joint of their own or of an ancestor."""
    movable: set[str] = set()

    def visit(body: ET.Element, ancestor_moves: bool) -> None:
        moves = ancestor_moves or any(child.tag in ("joint", "freejoint") for child in body)
        if moves and body.get("name"):
            movable.add(body.get("name", ""))
        for child in body.findall("body"):
            visit(child, moves)

    visit(root.find("worldbody"), False)
    return movable


def test_scene_declares_everything_the_owner_names() -> None:
    """Names in the owner YAMLs exist in the scene and robot MJCF fragments."""
    scene = ET.parse(FRANKA_DIR / "scene_pick_cube.xml").getroot()
    robot = ET.parse(FRANKA_DIR / "franka.xml").getroot()
    cfg = _compose_ppo("franka_pick_cube_vision/base").env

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


def test_scene_bodies_the_owners_declare_cover_every_movable_body() -> None:
    """The camera image fails closed when a render-scene body is on no entity."""
    cfg = _compose_ppo("franka_pick_cube_vision/base")
    declared: set[str] = set()
    for entity in cfg.env.scene.entities.values():
        declared.update(entity.body_names)

    for fragment in ("scene_pick_cube.xml", "franka.xml"):
        movable = _movable_bodies(ET.parse(FRANKA_DIR / fragment).getroot())
        assert movable <= declared, f"{fragment}: undeclared movable bodies {movable - declared}"
    assert _movable_bodies(ET.parse(FRANKA_DIR / "franka.xml").getroot()) == set(
        ROBOT_BODY_NAMES[1:]
    )


def test_camera_view_needs_no_texture_and_hides_the_target_marker() -> None:
    """Upstream renders without textures from geom groups 0-2 only."""
    scene = ET.parse(FRANKA_DIR / "scene_pick_cube.xml").getroot()

    textures = [node for node in scene.iter("texture")]
    assert [node.get("type") for node in textures] == ["skybox"]
    for material in scene.iter("material"):
        assert material.get("texture") is None, "the camera image rejects textured materials"
    target = next(geom for geom in scene.iter("geom") if geom.get("name") == "target")
    assert int(target.get("group")) > 2


def _mujoco() -> Any:
    """Return MuJoCo, or skip the test: the scene geometry is read through it."""
    return pytest.importorskip("mujoco", reason="the scene geometry is read through MuJoCo")


def _scene_without_robot() -> Any:
    """Compile the scene without its robot include, so no hub mesh is needed."""
    mujoco = _mujoco()
    root = ET.parse(FRANKA_DIR / "scene_pick_cube.xml").getroot()
    for section in ("include", "sensor", "keyframe"):
        for node in root.findall(section):
            root.remove(node)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _view_clearance(model: Any, geom_id: int, image: tuple[int, int]) -> float:
    """Return how far a geom clears the camera view, in shares of its half-width.

    A point clears the view when it lies beside or above it by that share of
    the half-width of the view at the point's depth, or behind the camera; the
    geom's clearance is the smallest one over a lattice on its bounding box
    with a 1 cm pitch. ``image`` is the camera image in pixels; a square one
    subtends the camera's field of view in both directions.
    """
    mujoco = _mujoco()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    camera = model.camera(SHOWCASE_CAMERA).id
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.cam_quat[camera])
    rotation = rotation.reshape(3, 3)
    # A MuJoCo camera looks along -Z with +Y up and +X right.
    right, up, forward = rotation[:, 0], rotation[:, 1], -rotation[:, 2]
    tan_half = np.tan(np.deg2rad(float(model.cam_fovy[camera])) / 2)
    tan_half *= max(image) / min(image)

    center, half = model.geom_aabb[geom_id, :3], model.geom_aabb[geom_id, 3:]
    counts = np.maximum(2, np.ceil(2 * half / 0.01).astype(int) + 1)
    spans = [(center[axis] - half[axis], center[axis] + half[axis]) for axis in range(3)]
    axes = [np.linspace(low, high, n) for (low, high), n in zip(spans, counts, strict=True)]
    local = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points = data.geom_xpos[geom_id] + local @ data.geom_xmat[geom_id].reshape(3, 3).T
    offset = points - model.cam_pos[camera]
    depth = offset @ forward
    with np.errstate(divide="ignore", invalid="ignore"):
        sideways = np.abs(offset @ right) - depth * tan_half
        vertical = np.abs(offset @ up) - depth * tan_half
        clearance = np.maximum(sideways, vertical) / (depth * tan_half)
    return float(np.min(np.where(depth <= 0, np.inf, clearance)))


@pytest.mark.parametrize("owner", PIXEL_ONLY_ACTOR_OWNERS)
def test_showcase_decoration_stays_outside_the_camera_view(owner: str) -> None:
    """The decoration of the third-person view never enters the policy image."""
    model = _scene_without_robot()
    image = _compose_ppo(f"{owner}/base").env.observations.policy.terms.rgb.params
    body = model.body(SHOWCASE_BODY).id
    geom_ids = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body]

    assert geom_ids, f"the scene has no geom in body {SHOWCASE_BODY!r}"
    # Static under the world: the camera image bakes it into the env frame.
    assert int(model.body_parentid[body]) == 0 and int(model.body_jntnum[body]) == 0
    for geom_id in geom_ids:
        name = model.geom(geom_id).name
        assert 0 <= int(model.geom_group[geom_id]) <= 2, (
            f"{name}: the MuJoCo render shows groups 0-2"
        )
        assert int(model.geom_contype[geom_id]) == 0, f"{name}: the decoration never collides"
        assert int(model.geom_conaffinity[geom_id]) == 0, f"{name}: the decoration never collides"
        clearance = _view_clearance(model, geom_id, (int(image.width), int(image.height)))
        assert clearance >= SHOWCASE_CLEARANCE, (
            f"{name} clears the camera view by {clearance:.3f} only"
        )


@pytest.mark.parametrize("owner", tuple(OWNER_TASKS))
def test_recording_tiles_its_grid_like_the_showcase_decoration(owner: str) -> None:
    """The env grid of an offline recording has the pitch of the decoration tiles.

    The tiles are squares centred on the robot base with the grid lines on
    their borders; another pitch would stack one env's decoration on the next
    env's pick bay.
    """
    model = _scene_without_robot()
    border = model.geom("showcase_grid_x")
    assert float(border.pos[0]) == pytest.approx(-float(border.size[1])), (
        "the tile is centred on the base"
    )

    pitch = 2.0 * float(border.size[1])
    assert _compose_ppo(f"{owner}/mjwarp").training.render_spacing == pytest.approx(pitch)
