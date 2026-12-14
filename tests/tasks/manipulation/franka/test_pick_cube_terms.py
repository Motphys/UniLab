"""CPU tests for the Franka pick-cube Manager-Based terms.

The terms run against a fake scene that exposes the same packed tensor read
plan, cold-path backend metadata and masked reset writes as the real runtime.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from unilab.base.reset_selection import ResetSelection
from unilab.base.reset_selectors import ResetMaskBuffer
from unilab.managers.manager_base import ManagerTermBaseCfg
from unilab.tasks.manipulation.franka import manager_terms as terms
from unilab.tasks.manipulation.franka.kinematics import forward_kinematics

ARM_JOINTS = tuple(f"joint{index}" for index in range(1, 8))
ALL_JOINTS = (*ARM_JOINTS, "finger_joint1", "finger_joint2")
ACTUATORS = tuple(f"actuator{index}" for index in range(1, 9))
SENSORS = (
    "left_finger_pad_floor_found",
    "right_finger_pad_floor_found",
    "hand_capsule_floor_found",
)
# ``low_home`` and ``picked`` keyframes of the Menagerie ``mjx_panda`` scene.
HOME_Q = torch.tensor([-2e-05, 0.47804, -0.00055, -1.81309, -0.00161, 2.34597, 0.78501])
PICKED_Q = torch.tensor([0.0481, 0.5604, -0.0417, -1.8459, 0.0342, 2.3654, 0.7852])
PICKED_FINGERS = torch.tensor([0.0198, 0.02])
PICKED_BOX_POS = torch.tensor([0.6368, 0.0064, 0.1179])
# Deliberately not unit length: the scene compiler normalizes keyframe quaternions.
PICKED_BOX_QUAT = torch.tensor([0.99998, 0.0001, -0.001, -0.0063])
# Home hand x (0.66105...) minus the upstream offset: the box init line.
BOX_LINE_X = 0.63105318
# The fixed target sits above the middle of the box init line.
TARGET = (BOX_LINE_X, 0.0, 0.20)
CTRL_RANGE = torch.tensor(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
        [0.0, 0.04],
    ]
)
# qpos layout of the fake scene: nine joints, box position, box quaternion.
_BOX_QPOS = tuple(range(9, 16))


class _Recorder:
    """Collect masked write calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> None:
        self.calls.append(args)


class _Plan:
    """Packed read plan holding the latest physics state."""

    def __init__(self, num_envs: int) -> None:
        self.box_pos = torch.zeros((num_envs, 1, 3))
        self.box_quat = torch.zeros((num_envs, 1, 4))
        self.box_quat[..., 0] = 1.0
        self.box_lin_vel = torch.zeros((num_envs, 1, 3))
        self.sensors = {name: torch.zeros((num_envs, 1)) for name in SENSORS}

    def body_tensor_view(self, entity_name: str, names: tuple[str, ...]) -> SimpleNamespace:
        assert (entity_name, names) == ("box", ("box",))
        return SimpleNamespace(pos_w=self.box_pos, quat_w=self.box_quat, lin_vel_w=self.box_lin_vel)

    def sensor_tensor_views(self, entity_name: str, names: tuple[str, ...]) -> SimpleNamespace:
        assert entity_name == "robot"
        return SimpleNamespace(values={name: self.sensors[name] for name in names})


class _Scene(dict):  # type: ignore[type-arg]
    """Entities by name plus the read plan."""

    def __init__(self, plan: _Plan, *entities: SimpleNamespace) -> None:
        super().__init__({entity.name: entity for entity in entities})
        self.read_plan = plan
        self.default_resets: list[tuple[torch.Tensor, str]] = []

    def bind_sensor_data(self, names: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(names)

    def reset_to_default(self, mask: torch.Tensor, term_name: str) -> None:
        self.default_resets.append((mask.clone(), term_name))


def _make_env(
    num_envs: int = 3,
    *,
    unit: torch.Tensor | None = None,
) -> SimpleNamespace:
    """Build a fake Manager-Based env with a built reset term and read plan."""
    plan = _Plan(num_envs)
    default_joints = torch.cat((HOME_Q, torch.tensor([0.04, 0.04])))
    robot = SimpleNamespace(
        name="robot",
        root_body_name="link0",
        joint_names=ALL_JOINTS,
        actuator_names=ACTUATORS,
        site_names=("gripper",),
        data=SimpleNamespace(
            default_joint_pos=lambda device: default_joints.repeat(num_envs, 1),
            site_pos_w=torch.zeros((num_envs, 1, 3)),
            write_ctrl=_Recorder(),
        ),
        write_joint_state_to_sim_mask=_Recorder(),
    )
    box = SimpleNamespace(
        name="box", root_body_name="box", write_root_state_tensor_to_sim=_Recorder()
    )
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0])
    keyframes = {
        "low_home": torch.cat((default_joints, torch.tensor([0.7, 0.0, 0.03]), identity)),
        "picked": torch.cat((PICKED_Q, PICKED_FINGERS, PICKED_BOX_POS, PICKED_BOX_QUAT)),
    }
    backend = SimpleNamespace(
        backend_type="fake",
        get_keyframe_qpos=lambda name: keyframes[name],
        get_joint_state_qpos_indices=lambda names: [ALL_JOINTS.index(name) for name in names],
        get_root_state_layout=lambda body: SimpleNamespace(qpos_indices=_BOX_QPOS),
        get_actuator_names=lambda: ACTUATORS,
        get_actuator_joint_names=lambda: ALL_JOINTS[:8],
        get_actuator_ctrl_range=lambda: CTRL_RANGE,
    )
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        backend=backend,
        rng=SimpleNamespace(
            random=lambda size: unit.clone() if unit is not None else torch.zeros(size)
        ),
        scene=_Scene(plan, robot, box),
        event_term_mask_buffer=ResetMaskBuffer(num_envs, torch.device("cpu")),
    )
    env.reset_term = terms.PickSceneReset(
        ManagerTermBaseCfg(
            func=terms.PickSceneReset,
            params={
                "robot_entity": "robot",
                "box_entity": "box",
                "arm_joint_names": list(ARM_JOINTS),
                "box_init_x_offset": -0.03,
                "y_range": [-0.05, 0.05],
                "height": 0.0,
                "bootstrap_probability": 0.05,
                "bootstrap_keyframe": "picked",
            },
        ),
        env,
    )
    env.event_manager = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(func=env.reset_term)
    )
    return env


def _action_cfg(**overrides: Any) -> terms.CartesianIncrementActionCfg:
    fields: dict[str, Any] = {
        "entity_name": "robot",
        "arm_joint_names": list(ARM_JOINTS),
        "gripper_joint_name": "finger_joint1",
        "actuator_names": list(ACTUATORS),
        "reset_term": "reset_scene",
        "bootstrap_keyframe": "picked",
    }
    fields.update(overrides)
    return terms.CartesianIncrementActionCfg(**fields)


def _reward_cfg(**overrides: Any) -> ManagerTermBaseCfg:
    params: dict[str, Any] = {
        "gripper_site": "gripper",
        "arm_joint_names": list(ARM_JOINTS),
        "box_init_x_offset": -0.03,
        "floor_contact_sensors": list(SENSORS),
        "gripper_box_weight": 4.0,
        "box_target_weight": 8.0,
        "no_floor_collision_weight": 0.25,
        "reach_distance": 0.012,
        "lifted_height": 0.05,
        "lifted_reward": 0.5,
        "target_height": 0.20,
        "success_threshold": 0.05,
        "success_reward": 2.0,
    }
    params.update(overrides)
    return ManagerTermBaseCfg(func=terms.PickProgressReward, params=params)


def _set_state(env: SimpleNamespace, box_pos: list[float], gripper: list[float]) -> None:
    """Publish one identical state on every row."""
    rows = env.num_envs
    env.scene.read_plan.box_pos[:, 0, :] = torch.tensor(box_pos).repeat(rows, 1)
    env.scene["robot"].data.site_pos_w[:, 0, :] = torch.tensor(gripper).repeat(rows, 1)


def _set_floor_contact(env: SimpleNamespace, active: bool) -> None:
    env.scene.read_plan.sensors["hand_capsule_floor_found"][:] = float(active)


def _upstream_potential(
    box: tuple[float, float, float],
    gripper: tuple[float, float, float],
    *,
    reached: bool,
    contact: bool,
) -> float:
    """Reward potential re-derived from MuJoCo Playground ``pick.py``.

    ``box_target`` is the 3-D distance of the box to the fixed target, while
    lifted and success only look at the height (vision mode). The box keeps
    its identity orientation, so the rotation term is zero.
    """
    distance = math.dist(box, gripper)
    position_error = math.dist(TARGET, box)
    box_target = (1.0 - math.tanh(5.0 * 0.9 * position_error)) * float(reached)
    return (
        4.0 * (1.0 - math.tanh(5.0 * distance))
        + 8.0 * box_target
        + 0.25 * float(not contact)
        + 0.5 * float(box[2] > 0.05)
        + 2.0 * float(abs(box[2] - 0.20) < 0.05)
    )


# ---------------------------------------------------------------------------
# PickSceneReset
# ---------------------------------------------------------------------------


def test_pick_scene_reset_writes_only_the_reset_rows() -> None:
    """Box lands on its init line and the joints on the keyframe under the mask."""
    num_envs = 5
    unit = torch.zeros((num_envs, 2))
    unit[:, 0] = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    unit[:, 1] = 0.5
    unit[2, 1] = 0.04  # below the bootstrap probability
    env = _make_env(num_envs, unit=unit)
    robot, box = env.scene["robot"], env.scene["box"]

    env.reset_term(env, torch.tensor([1, 2, 4]))

    mask = torch.tensor([False, True, True, False, True])
    [(reset_mask, reset_term_name)] = env.scene.default_resets
    assert torch.equal(reset_mask, mask) and reset_term_name == "PickSceneReset"
    start_tip = forward_kinematics(HOME_Q.unsqueeze(0))[0][:3, 3]

    root_state, root_mask = box.write_root_state_tensor_to_sim.calls[0]
    assert root_state.shape == (num_envs, 13) and torch.equal(root_mask, mask)
    expected_y = -0.05 + 0.1 * unit[:, 0]
    for row in (1, 4):
        expected = torch.tensor([start_tip[0] - 0.03, expected_y[row], 0.0])
        torch.testing.assert_close(root_state[row, :3], expected, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(root_state[row, 3:7], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(root_state[row, 7:], torch.zeros(6), atol=0.0, rtol=0.0)
    torch.testing.assert_close(root_state[2, :3], PICKED_BOX_POS)
    torch.testing.assert_close(root_state[2, 3:7], PICKED_BOX_QUAT / PICKED_BOX_QUAT.norm())

    joint_pos, joint_vel, joint_mask = robot.write_joint_state_to_sim_mask.calls[0]
    assert torch.equal(joint_mask, mask)
    torch.testing.assert_close(joint_vel, torch.zeros((num_envs, 9)), atol=0.0, rtol=0.0)
    home = torch.cat((HOME_Q, torch.tensor([0.04, 0.04])))
    torch.testing.assert_close(joint_pos[1], home)
    torch.testing.assert_close(joint_pos[4], home)
    torch.testing.assert_close(joint_pos[2], torch.cat((PICKED_Q, PICKED_FINGERS)))
    # Rows outside the transaction keep their previous bootstrapped flag.
    assert env.reset_term.bootstrapped.tolist() == [False, False, True, False, False]


def test_pick_scene_reset_accepts_a_full_width_selection() -> None:
    """A mask-driven reset scatters into the transaction without row indices."""
    env = _make_env(4, unit=torch.full((4, 2), 0.9))
    selection = ResetSelection.allocate(4, "cpu")
    selection.mask[3] = True
    env.reset_term._bootstrapped[0] = True

    env.reset_term(env, selection)

    root_state, root_mask = env.scene["box"].write_root_state_tensor_to_sim.calls[0]
    assert torch.equal(root_mask, selection.mask)
    assert bool(torch.isfinite(root_state).all())
    assert env.reset_term.bootstrapped.tolist() == [True, False, False, False]


def test_pick_scene_reset_rejects_unknown_parameters() -> None:
    env = _make_env(2)
    cfg = ManagerTermBaseCfg(
        func=terms.PickSceneReset, params={"bootstrap_probability": 0.05, "typo": 1}
    )

    with pytest.raises(TypeError, match="unsupported parameters"):
        terms.PickSceneReset(cfg, env)


# ---------------------------------------------------------------------------
# CartesianIncrementAction
# ---------------------------------------------------------------------------


def test_action_moves_the_hand_in_y_z_only_and_publishes_ik_joint_targets() -> None:
    env = _make_env(3)
    term = _action_cfg().build(env)
    assert terms.CartesianIncrementAction.supports_reset_selection
    assert term.action_dim == 3
    start = forward_kinematics(HOME_Q.unsqueeze(0))[0][:3, 3]

    term.process_actions(torch.tensor([[1.0, -2.0, -1.0]]).repeat(3, 1))
    term.apply_actions()

    torch.testing.assert_close(term.tip_position[:, 0], start[0].expand(3))
    torch.testing.assert_close(term.tip_position[:, 1], start[1].expand(3) + 0.005)
    torch.testing.assert_close(term.tip_position[:, 2], start[2].expand(3) - 0.010)
    # The published arm command reaches the integrated tip.
    torch.testing.assert_close(
        forward_kinematics(term.command[:, :7])[:, :3, 3], term.tip_position, atol=1e-5, rtol=0.0
    )
    # A negative gripper action closes by one rate.
    torch.testing.assert_close(term.command[:, 7], torch.full((3,), 0.02))
    control, control_mask = env.scene["robot"].data.write_ctrl.calls[-1]
    torch.testing.assert_close(control, term.command)
    assert control_mask is None
    torch.testing.assert_close(term.raw_action, torch.tensor([[1.0, -2.0, -1.0]]).repeat(3, 1))


def test_action_opens_and_saturates_the_gripper() -> None:
    env = _make_env(2)
    term = _action_cfg().build(env)

    for _ in range(5):
        term.process_actions(torch.tensor([[0.0, 0.0, -1.0]]).repeat(2, 1))
        term.apply_actions()
    torch.testing.assert_close(term.command[:, 7], torch.zeros(2))
    for _ in range(5):
        term.process_actions(torch.tensor([[0.0, 0.0, 1.0]]).repeat(2, 1))
        term.apply_actions()
    torch.testing.assert_close(term.command[:, 7], torch.full((2,), 0.04))


def test_action_clamps_the_hand_command_to_its_bounds() -> None:
    env = _make_env(2)
    term = _action_cfg(tip_position_min=(0.25, -0.32, 0.05), tip_position_max=(0.77, 0.32, 0.30))
    action = term.build(env)
    start = forward_kinematics(HOME_Q.unsqueeze(0))[0][:3, 3]

    action.process_actions(torch.tensor([[500.0, 500.0, 0.0]]).repeat(2, 1))
    action.apply_actions()
    torch.testing.assert_close(
        action.tip_position,
        torch.tensor([[start[0], 0.32, 0.30]]).repeat(2, 1),
        atol=1e-5,
        rtol=0.0,
    )

    action.process_actions(torch.tensor([[-500.0, -500.0, 0.0]]).repeat(2, 1))
    action.apply_actions()
    torch.testing.assert_close(
        action.tip_position,
        torch.tensor([[start[0], -0.32, 0.05]]).repeat(2, 1),
        atol=1e-5,
        rtol=0.0,
    )


def test_action_clamps_the_tip_actions_to_tip_action_limit() -> None:
    """A limit bounds ``dy`` and ``dz`` before the scale; the gripper is not clamped."""
    env = _make_env(3)
    term = _action_cfg(tip_action_limit=1.0)
    action = term.build(env)
    start = forward_kinematics(HOME_Q.unsqueeze(0))[0][:3, 3]
    raw = torch.tensor([[15.6, -43.5, -5.0], [0.25, 1.0, 0.5], [-15.6, 43.5, -0.5]])
    step = 0.005 * torch.tensor([[1.0, -1.0], [0.25, 1.0], [-1.0, 1.0]])

    action.process_actions(raw)
    action.apply_actions()

    torch.testing.assert_close(
        action.tip_position,
        torch.cat((start[0].expand(3, 1), start[1:] + step), dim=1),
        atol=1e-5,
        rtol=0.0,
    )
    # The published arm command reaches the integrated tip.
    torch.testing.assert_close(
        forward_kinematics(action.command[:, :7])[:, :3, 3],
        action.tip_position,
        atol=1e-5,
        rtol=0.0,
    )
    # The gripper keeps the sign of its raw entry: one rate per row, inside its range.
    torch.testing.assert_close(action.command[:, 7], torch.tensor([0.02, 0.04, 0.02]))
    # The stored raw action is the policy's output, not the clamped one.
    torch.testing.assert_close(action.raw_action, raw)


def test_action_leaves_the_tip_actions_unbounded_without_a_limit() -> None:
    """The default ``None`` keeps the raw action as the step, above 1 included."""
    env = _make_env(2)
    assert _action_cfg().tip_action_limit is None
    term = _action_cfg(tip_action_limit=None).build(env)
    start = forward_kinematics(HOME_Q.unsqueeze(0))[0][:3, 3]

    term.process_actions(torch.tensor([[4.6, -15.6, 1.0]]).repeat(2, 1))
    term.apply_actions()

    torch.testing.assert_close(
        term.tip_position,
        torch.tensor([[start[0], start[1] + 0.023, start[2] - 0.078]]).repeat(2, 1),
        atol=1e-5,
        rtol=0.0,
    )
    torch.testing.assert_close(
        forward_kinematics(term.command[:, :7])[:, :3, 3], term.tip_position, atol=1e-5, rtol=0.0
    )


def test_action_rejects_a_negative_tip_action_limit() -> None:
    env = _make_env(2)

    with pytest.raises(ValueError, match="tip_action_limit must be at least 0.0"):
        _action_cfg(tip_action_limit=-1.0).build(env)


def test_action_keeps_the_previous_command_when_the_tip_is_unreachable() -> None:
    """The clamp box has an unreachable corner (high and far to the side)."""
    env = _make_env(2)
    term = _action_cfg().build(env)
    command, tip = term.command.clone(), term.tip_position.clone()

    term.process_actions(torch.tensor([[500.0, 500.0, -1.0]]).repeat(2, 1))
    term.apply_actions()

    torch.testing.assert_close(term.command[:, :7], command[:, :7])
    torch.testing.assert_close(term.tip_position, tip)
    # The gripper still integrates.
    torch.testing.assert_close(term.command[:, 7], command[:, 7] - 0.02)


def test_action_reset_restores_home_or_the_picked_keyframe_per_row() -> None:
    """A bootstrapped row is commanded to the home tip, seeded by the keyframe."""
    env = _make_env(3)
    term = _action_cfg().build(env)
    env.reset_term._bootstrapped = torch.tensor([True, False, False])
    term.process_actions(torch.ones((3, 3)))
    term.apply_actions()
    changed = term.command.clone()

    term.reset(torch.tensor([0, 1]))

    home = torch.cat((HOME_Q, torch.tensor([0.04])))
    start = forward_kinematics(HOME_Q.unsqueeze(0))[0]
    torch.testing.assert_close(
        forward_kinematics(term.command[0, :7].unsqueeze(0))[0], start, atol=1e-4, rtol=0.0
    )
    torch.testing.assert_close(term.command[0, 6], PICKED_Q[6])
    torch.testing.assert_close(term.command[0, 7], CTRL_RANGE[7, 0])
    torch.testing.assert_close(term.command[1], home)
    torch.testing.assert_close(term.command[2], changed[2])
    start_tip = start[:3, 3]
    torch.testing.assert_close(term.tip_position[0], start_tip)
    torch.testing.assert_close(term.tip_position[1], start_tip)
    torch.testing.assert_close(term.raw_action[0], torch.zeros(3))
    torch.testing.assert_close(term.raw_action[2], torch.ones(3))


def test_action_reset_without_rows_restores_every_row() -> None:
    env = _make_env(2)
    term = _action_cfg().build(env)
    env.reset_term._bootstrapped = torch.tensor([True, False])

    term.reset()

    torch.testing.assert_close(term.command[0, 6], PICKED_Q[6])
    torch.testing.assert_close(term.command[0, 7], CTRL_RANGE[7, 0])
    torch.testing.assert_close(term.command[1], torch.cat((HOME_Q, torch.tensor([0.04]))))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"actuator_names": list(ACTUATORS[:7])}, "must have 8 values"),
        ({"arm_joint_names": [f"joint{index}" for index in (1, 2, 3, 4, 5, 7, 6)]}, "must drive"),
        (
            {"arm_joint_names": [f"joint{index}" for index in range(1, 7)] + ["elbow"]},
            "not declared",
        ),
    ],
    ids=["partial-actuators", "wiring-order", "unknown-joint"],
)
def test_action_fails_closed_on_inconsistent_wiring(overrides: dict[str, Any], match: str) -> None:
    env = _make_env(2)

    with pytest.raises(ValueError, match=match):
        _action_cfg(**overrides).build(env)


def test_action_rejects_a_reset_term_without_a_bootstrap_mask() -> None:
    env = _make_env(2)
    env.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=object()))

    with pytest.raises(TypeError, match="bootstrapped"):
        _action_cfg().build(env)


def test_action_rejects_malformed_raw_actions() -> None:
    term = _action_cfg().build(_make_env(2))

    with pytest.raises(ValueError, match="expected action shape"):
        term.process_actions(torch.zeros((2, 4)))
    with pytest.raises(TypeError, match="float32"):
        term.process_actions(torch.zeros((2, 3), dtype=torch.float64))


# ---------------------------------------------------------------------------
# PickProgressReward
# ---------------------------------------------------------------------------

# (box position, gripper position, floor contact) of one pick episode.
_PICK_EPISODE = (
    ((BOX_LINE_X, 0.0, 0.03), (0.66, 0.0, 0.18), False),  # first step seeds the potential
    ((BOX_LINE_X, 0.0, 0.03), (0.66, 0.0, 0.18), False),  # nothing changes
    ((BOX_LINE_X, 0.0, 0.03), (BOX_LINE_X, 0.0, 0.05), False),  # approach, 2 cm away
    ((BOX_LINE_X, 0.0, 0.03), (BOX_LINE_X, 0.0, 0.035), False),  # reach the box
    ((BOX_LINE_X, 0.0, 0.10), (BOX_LINE_X, 0.0, 0.10), False),  # lift
    ((BOX_LINE_X, 0.0, 0.20), (BOX_LINE_X, 0.0, 0.20), False),  # success height
    ((BOX_LINE_X, 0.0, 0.03), (0.66, 0.0, 0.18), False),  # regress
    ((BOX_LINE_X, 0.0, 0.03), (0.66, 0.0, 0.18), True),  # touch the floor
    ((BOX_LINE_X, 0.0, 0.03), (0.66, 0.0, 0.18), False),  # leave the floor
)
_REACH_STEP = 3


def test_reward_pays_only_forward_progress_of_the_upstream_potential() -> None:
    env = _make_env(1)
    term = terms.PickProgressReward(_reward_cfg(), env)

    rewards = []
    for box, gripper, contact in _PICK_EPISODE:
        _set_state(env, list(box), list(gripper))
        _set_floor_contact(env, contact)
        rewards.append(float(term(env)[0]))

    previous = 0.0
    expected = []
    for step, (box, gripper, contact) in enumerate(_PICK_EPISODE):
        potential = _upstream_potential(box, gripper, reached=step >= _REACH_STEP, contact=contact)
        expected.append(0.0 if step == 0 else max(potential - previous, 0.0))
        previous = max(potential, previous)

    torch.testing.assert_close(torch.tensor(rewards), torch.tensor(expected), atol=1e-5, rtol=0.0)
    # The scenario is non-trivial: approach, lift and success each pay.
    assert expected[2] > 2.0 and expected[4] > 2.0 and expected[5] > 5.0
    assert expected[6:] == [0.0, 0.0, 0.0]
    # The terminal potential is the full upstream reward.
    assert previous == pytest.approx(4.0 + 8.0 + 0.25 + 0.5 + 2.0)


def test_reward_measures_box_target_against_the_fixed_3d_target() -> None:
    """An off-centre lift keeps the success bonus but earns little box_target."""
    env = _make_env(1)
    term = terms.PickProgressReward(_reward_cfg(), env)
    rest = (BOX_LINE_X, 0.0, 0.03)
    held = (BOX_LINE_X, 0.0, 0.035)
    off_centre = (BOX_LINE_X, 0.05, 0.20)

    for state in (rest, held):
        _set_state(env, list(state), list(state))
        term(env)
    reached_potential = _upstream_potential(held, held, reached=True, contact=False)

    _set_state(env, list(off_centre), list(off_centre))
    reward = term(env)

    assert reached_potential + float(reward[0]) == pytest.approx(
        _upstream_potential(off_centre, off_centre, reached=True, contact=False), abs=1e-5
    )
    # Tracking the height alone would ignore the 5 cm lateral offset and pay
    # about 1.77 more for the same lift.
    centred = (BOX_LINE_X, 0.0, 0.20)
    height_only = (
        _upstream_potential(centred, centred, reached=True, contact=False) - reached_potential
    )
    assert float(reward[0]) == pytest.approx(5.775, abs=1e-3)
    assert height_only - float(reward[0]) == pytest.approx(1.770, abs=1e-3)


def test_reward_resets_the_selected_rows_only() -> None:
    env = _make_env(3)
    term = terms.PickProgressReward(_reward_cfg(), env)
    _set_state(env, [0.63, 0.0, 0.03], [0.63, 0.0, 0.03])
    term(env)
    assert term._reached.tolist() == [True, True, True]
    term.reset(torch.tensor([1]))
    assert term._reached.tolist() == [True, False, True]
    assert term._potential.tolist() == pytest.approx([term._potential[0], 0.0, term._potential[0]])

    rewards = term(env)

    # Row 1 is on its first step again and earns nothing.
    assert rewards[1].item() == 0.0
    assert term._first_step.tolist() == [False, False, False]


def test_reward_pays_the_floor_term_when_an_episode_starts_in_contact() -> None:
    env = _make_env(1)
    term = terms.PickProgressReward(_reward_cfg(), env)
    far = [0.63, 0.0, 0.03], [0.66, 0.0, 0.18]
    _set_state(env, *far)
    contact_free = 4.0 * (1.0 - math.tanh(5.0 * math.dist(*far)))

    _set_floor_contact(env, True)
    torch.testing.assert_close(term(env), torch.zeros(1), atol=0.0, rtol=0.0)
    torch.testing.assert_close(term._potential, torch.tensor([contact_free]), atol=1e-5, rtol=0.0)

    _set_floor_contact(env, False)
    torch.testing.assert_close(term(env), torch.tensor([0.25]), atol=1e-6, rtol=0.0)
    _set_floor_contact(env, True)
    torch.testing.assert_close(term(env), torch.zeros(1), atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# Terminations and the privileged observation
# ---------------------------------------------------------------------------


def test_box_terminations_follow_the_vision_rule() -> None:
    env = _make_env(4)
    at_target = terms.BoxAtTarget(
        ManagerTermBaseCfg(
            func=terms.BoxAtTarget, params={"target_height": 0.2, "success_threshold": 0.05}
        ),
        env,
    )
    out_of_bounds = terms.BoxOutOfBounds(
        ManagerTermBaseCfg(func=terms.BoxOutOfBounds, params={"limit": 1.0}), env
    )
    plan = env.scene.read_plan
    plan.box_pos[:, 0, :] = torch.tensor(
        [[0.63, 0.05, 0.20], [0.63, 0.0, 0.149], [1.2, 0.0, 0.03], [0.63, 0.0, -0.01]]
    )

    # Vision-mode success ignores the lateral offset.
    assert at_target(env).tolist() == [True, False, False, False]
    assert out_of_bounds(env).tolist() == [False, False, True, True]
    assert at_target.tensor_body_names == ("box",)


# ---------------------------------------------------------------------------
# Completed-episode metrics
# ---------------------------------------------------------------------------

_SUCCESS_PARAMS = {"reset_term": "reset_scene", "target_height": 0.20, "success_threshold": 0.05}


def test_episode_metrics_split_success_by_episode_start() -> None:
    env = _make_env(4)
    env.reset_term.bootstrapped.copy_(torch.tensor([True, True, False, False]))

    def success_term(**extra: Any) -> terms.EpisodeSuccess:
        return terms.EpisodeSuccess(
            ManagerTermBaseCfg(func=terms.EpisodeSuccess, params={**_SUCCESS_PARAMS, **extra}),
            env,
        )

    any_start = success_term()
    floor_start = success_term(episode_start="floor")
    bootstrapped_start = success_term(episode_start="bootstrapped")
    bootstrapped = terms.BootstrappedEpisode(
        ManagerTermBaseCfg(func=terms.BootstrappedEpisode, params={"reset_term": "reset_scene"}),
        env,
    )
    env.scene.read_plan.box_pos[:, 0, :] = torch.tensor(
        [[0.63, 0.0, 0.20], [0.63, 0.0, 0.03], [0.63, 0.0, 0.20], [0.63, 0.0, 0.03]]
    )

    torch.testing.assert_close(any_start(env), torch.tensor([1.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(floor_start(env), torch.tensor([0.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(bootstrapped_start(env), torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(bootstrapped(env), torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert any_start(env).dtype == torch.float32
    # The flag is read live, so the next reset changes the running episode's start.
    env.reset_term.bootstrapped.copy_(torch.zeros(4, dtype=torch.bool))
    torch.testing.assert_close(bootstrapped(env), torch.zeros(4))


def test_episode_metrics_rejects_unknown_inputs() -> None:
    env = _make_env(2)
    with pytest.raises(ValueError, match="episode_start"):
        terms.EpisodeSuccess(
            ManagerTermBaseCfg(
                func=terms.EpisodeSuccess,
                params={**_SUCCESS_PARAMS, "episode_start": "picked"},
            ),
            env,
        )
    env.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=object()))
    with pytest.raises(TypeError, match="must be PickSceneReset"):
        terms.BootstrappedEpisode(
            ManagerTermBaseCfg(
                func=terms.BootstrappedEpisode, params={"reset_term": "reset_scene"}
            ),
            env,
        )


def _box_state_cfg() -> ManagerTermBaseCfg:
    return ManagerTermBaseCfg(
        func=terms.BoxState,
        params={
            "gripper_site": "gripper",
            "arm_joint_names": list(ARM_JOINTS),
            "box_init_x_offset": -0.03,
            "target_height": 0.20,
        },
    )


def test_box_state_observation_layout() -> None:
    env = _make_env(3)
    obs = terms.BoxState(_box_state_cfg(), env)
    assert obs.observation_width == 12
    obs.bind_read_phase()
    box, gripper = [0.63, 0.01, 0.03], [0.66, 0.0, 0.18]
    _set_state(env, box, gripper)
    env.scene.read_plan.box_lin_vel[:, 0, :] = torch.tensor([0.1, 0.2, 0.3]).repeat(3, 1)

    values = obs(env)

    assert values.shape == (3, 12)
    torch.testing.assert_close(values[0, :3], torch.tensor(box))
    torch.testing.assert_close(values[0, 3:6], torch.tensor(box) - torch.tensor(gripper))
    torch.testing.assert_close(
        values[0, 6:9], torch.tensor(TARGET) - torch.tensor(box), atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(values[0, 9:], torch.tensor([0.1, 0.2, 0.3]))


def test_terms_declare_the_packed_reads_they_need() -> None:
    env = _make_env(2)
    reward = terms.PickProgressReward(_reward_cfg(), env)
    obs = terms.BoxState(_box_state_cfg(), env)

    assert reward.tensor_body_names == ("box",)
    assert reward.tensor_sensor_names == SENSORS
    assert obs.tensor_body_names == ("box",)
    assert reward.entity_name == obs.entity_name == "box"
    for term in (reward, obs, env.reset_term):
        assert term.supports_reset_selection
