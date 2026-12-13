# Derived from google-deepmind/mujoco_playground @ 6f0fd18,
# rss2025/mujoco_playground/_src/manipulation/franka_emika_panda/pick_cartesian.py
# and pick.py. Copyright 2026 Google LLC.
# Modified by UniLab: Manager-Based terms (reset event, action, reward,
# terminations and privileged observation) over the packed Torch read plan;
# Apache-2.0.
"""Manager-Based terms of the Franka pick-cube task.

The terms port the MuJoCo Playground ``PandaPickCubeCartesian`` task
(``vision=True``) to the Manager-Based runtime:

* :class:`PickSceneReset` restores the default keyframe, places the box on its
  init line with a uniformly sampled lateral offset, and with a small
  probability starts the episode from the ``picked`` keyframe (exploration
  bootstrap).
* :class:`CartesianIncrementAction` maps ``[dy, dz, gripper]`` increments to
  joint position targets through the closed-form IK of the Panda arm.
* :class:`PickProgressReward` is the upstream dense reward with
  progress-only credit.
* :class:`BoxAtTarget` and :class:`BoxOutOfBounds` are the success and the
  failure termination.
* :class:`BoxState` is the privileged box observation of the value function.
* :class:`EpisodeSuccess` and :class:`BootstrappedEpisode` are the
  completed-episode metrics that evaluation reports: the success rate of
  floor-start and of bootstrapped episodes.

Every term reads state through the scene's packed tensor read plan and never
touches a simulator object. Asset metadata (keyframes, control ranges, joint
layout) is resolved once during construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from unilab.base.entity import Entity
from unilab.base.reset_selection import ResetSelection, assign_rows_, fill_rows_
from unilab.base.torch_env import TorchEnv
from unilab.managers.action_manager import ActionTerm, ActionTermCfg
from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg
from unilab.utils.math import matrix_from_quat

from .kinematics import forward_kinematics, inverse_kinematics

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv

_ARM_JOINTS = 7
_ROBOT_ENTITY = "robot"
_BOX_ENTITY = "box"
# [box_pos(3), box_pos - gripper_pos(3), target_position - box_pos(3), box_lin_vel(3)]
_BOX_STATE_WIDTH = 12


def _require_real(term: str, name: str, value: Any, *, minimum: float | None = None) -> float:
    """Return ``value`` as a finite float, optionally bounded from below."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{term} {name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{term} {name} must be finite, got {result}")
    if minimum is not None and result < minimum:
        raise ValueError(f"{term} {name} must be at least {minimum}, got {result}")
    return result


def _require_pair(term: str, name: str, value: Any) -> tuple[float, float]:
    """Return ``value`` as an ordered finite ``(low, high)`` pair."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise TypeError(f"{term} {name} must be a (low, high) pair")
    if len(value) != 2:
        raise ValueError(f"{term} {name} must have two values, got {len(value)}")
    low = _require_real(term, f"{name}[0]", value[0])
    high = _require_real(term, f"{name}[1]", value[1])
    if low > high:
        raise ValueError(f"{term} {name} low {low} exceeds high {high}")
    return low, high


def _require_names(
    term: str, name: str, value: Any, *, count: int | None = None
) -> tuple[str, ...]:
    """Return ``value`` as unique non-empty strings, optionally of a fixed count."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise TypeError(f"{term} {name} must be a sequence of strings")
    names = tuple(str(item) for item in value)
    if not names or (count is not None and len(names) != count):
        raise ValueError(
            f"{term} {name} must have {count or 'at least one'} values, got {len(names)}"
        )
    if any(not item for item in names) or len(set(names)) != len(names):
        raise ValueError(f"{term} {name} must be unique non-empty strings: {names}")
    return names


def _require_vector(term: str, name: str, value: Any, device: torch.device) -> torch.Tensor:
    """Return ``value`` as a finite float32 vector on ``device``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise TypeError(f"{term} {name} must be a sequence of real numbers")
    tensor = torch.tensor(
        [_require_real(term, f"{name}[{index}]", item) for index, item in enumerate(value)],
        dtype=torch.float32,
        device=device,
    )
    return tensor


def _index_of(term: str, label: str, name: str, available: tuple[str, ...]) -> int:
    """Return the position of ``name`` in ``available``."""
    try:
        return available.index(name)
    except ValueError as exc:
        raise ValueError(
            f"{term} {label} '{name}' is not declared; available={list(available)}"
        ) from exc


def _keyframe_qpos(env: ManagerBasedRlEnv, term: str, name: str) -> torch.Tensor:
    """Return one named scene keyframe's full qpos as a float32 tensor."""
    try:
        qpos = env.backend.get_keyframe_qpos(name)
    except (AttributeError, KeyError, NotImplementedError, ValueError) as exc:
        raise ValueError(
            f"{term} could not resolve keyframe '{name}' on backend "
            f"'{env.backend.backend_type}': {exc}"
        ) from exc
    return torch.as_tensor(qpos).to(device=torch.device(env.device), dtype=torch.float32)


def _require_plan(env: ManagerBasedRlEnv, term: str) -> Any:
    """Return the scene's packed Torch read plan or fail closed for ``term``."""
    read_plan = getattr(env.scene, "read_plan", None)
    if read_plan is None:
        raise NotImplementedError(f"{term} requires the Manager packed Torch read plan")
    return read_plan


def _box_view(env: ManagerBasedRlEnv, entity: Entity, term: str) -> Any:
    """Return the packed world-frame state view of a floating entity's root body."""
    plan = _require_plan(env, term)
    assert entity.root_body_name is not None
    return plan.body_tensor_view(entity.name, (entity.root_body_name,))


def _floating_entity(env: ManagerBasedRlEnv, term: str, name: str) -> Entity:
    """Return scene entity ``name`` and require that it declares a root body."""
    entity = cast("Entity", env.scene[name])
    if not entity.root_body_name:
        raise ValueError(f"{term} requires entity '{name}' to declare root_body_name")
    return entity


def _site_index(
    env: ManagerBasedRlEnv, term: str, entity_name: str, site: str
) -> tuple[Entity, int]:
    """Return the robot entity and the declared index of its ``site``."""
    robot = cast("Entity", env.scene[entity_name])
    sites = tuple(robot.site_names or ())
    return robot, _index_of(term, "gripper site", site, sites)


def _box_line_x(
    term: str,
    robot: Entity,
    arm_names: tuple[str, ...],
    x_offset: float,
    device: torch.device,
) -> torch.Tensor:
    """Return the x coordinate of the box init line as a ``(1,)`` tensor.

    The line sits ``x_offset`` ahead of the hand's home position. The offset
    accounts for the hand landing slightly off its command because of the
    finite control gain.
    """
    joint_names = tuple(robot.joint_names or ())
    arm_ids = [_index_of(term, "arm joint", name, joint_names) for name in arm_names]
    home_arm = robot.data.default_joint_pos(device)[0, arm_ids]
    start_tip = forward_kinematics(home_arm.unsqueeze(0))[0, :3, 3]
    return (start_tip[0] + x_offset).reshape(1)


def _target_position(
    env: ManagerBasedRlEnv, term: str, params: dict[str, Any], device: torch.device
) -> torch.Tensor:
    """Return the fixed target position ``(box line x, 0, target height)``.

    Upstream places the target above the middle of the box init line.
    """
    robot_entity = str(params.get("robot_entity", _ROBOT_ENTITY))
    robot = cast("Entity", env.scene[robot_entity])
    arm_names = _require_names(
        term, "arm_joint_names", params["arm_joint_names"], count=_ARM_JOINTS
    )
    x_offset = _require_real(term, "box_init_x_offset", params["box_init_x_offset"])
    height = _require_real(term, "target_height", params["target_height"])
    box_x = _box_line_x(term, robot, arm_names, x_offset, device)
    return torch.stack(
        (box_x[0], torch.zeros((), device=device), torch.full((), height, device=device))
    )


class _BoxReadTerm(ManagerTermBase):
    """Base of the box-reading terms: binds the root body on the cold path."""

    supports_reset_selection = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        self._box_entity = str(cfg.params.get("box_entity", _BOX_ENTITY))
        self._robot_entity = str(cfg.params.get("robot_entity", _ROBOT_ENTITY))
        self._box = _floating_entity(env, self.name, self._box_entity)
        # ``_floating_entity`` failed closed on a missing root body.
        self._box_root_body = cast(str, self._box.root_body_name)

    @property
    def entity_name(self) -> str:
        """Scene entity whose body state this term reads."""
        return self._box_entity

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        """Bodies this term needs in the packed read plan."""
        return (self._box_root_body,)

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        """Row boundary for the stateless box reads."""
        del env_ids

    def _box_position(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """Return the box world position of the latest physics state."""
        return _box_view(env, self._box, self.name).pos_w[:, 0, :]


class PickSceneReset(ManagerTermBase):
    """Reset the pick scene and bootstrap some episodes from the picked keyframe.

    The reset restores the backend default state (the task's default keyframe)
    and places the box on its init line with a uniformly sampled lateral
    offset. With ``bootstrap_probability`` an episode instead starts from
    ``bootstrap_keyframe``: the upstream ``picked`` keyframe, which holds the
    box between the fingers. :attr:`bootstrapped` publishes the rows of the
    latest reset that started from the keyframe.
    """

    supports_reset_selection = True
    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {
            "robot_entity",
            "box_entity",
            "arm_joint_names",
            "box_init_x_offset",
            "y_range",
            "height",
            "bootstrap_probability",
            "bootstrap_keyframe",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        params = cfg.params
        device = torch.device(env.device)
        self._robot_entity = str(params.get("robot_entity", _ROBOT_ENTITY))
        box_entity = str(params.get("box_entity", _BOX_ENTITY))
        self._robot = cast("Entity", env.scene[self._robot_entity])
        self._box = _floating_entity(env, self.name, box_entity)
        self._y_range = _require_pair(self.name, "y_range", params["y_range"])
        self._height = _require_real(self.name, "height", params["height"])
        x_offset = _require_real(self.name, "box_init_x_offset", params["box_init_x_offset"])
        probability = _require_real(
            self.name, "bootstrap_probability", params["bootstrap_probability"], minimum=0.0
        )
        if probability > 1.0:
            raise ValueError(f"{self.name} bootstrap_probability must be at most 1.0")
        arm_names = _require_names(
            self.name, "arm_joint_names", params["arm_joint_names"], count=_ARM_JOINTS
        )
        keyframe_name = str(params["bootstrap_keyframe"])
        joint_names = tuple(self._robot.joint_names or ())

        self._box_x = _box_line_x(self.name, self._robot, arm_names, x_offset, device)
        self._box_height = torch.full((1,), self._height, dtype=torch.float32, device=device)

        # Cold-path layout of the bootstrap keyframe inside the full state vector.
        backend = env.backend
        keyframe = _keyframe_qpos(env, self.name, keyframe_name)
        joint_columns = torch.as_tensor(backend.get_joint_state_qpos_indices(joint_names)).to(
            device=device, dtype=torch.int64
        )
        # ``_floating_entity`` failed closed on a missing root body.
        box_root_body = cast(str, self._box.root_body_name)
        box_columns = torch.as_tensor(backend.get_root_state_layout(box_root_body).qpos_indices).to(
            device=device, dtype=torch.int64
        )
        self._picked_joint_pos = keyframe.index_select(0, joint_columns)
        self._picked_box_pos = keyframe.index_select(0, box_columns[:3])
        picked_quat = keyframe.index_select(0, box_columns[3:7])
        # The compiler normalizes keyframe quaternions; mirror that here.
        self._picked_box_quat = picked_quat / torch.linalg.vector_norm(picked_quat)
        self._rest_box_quat = torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=torch.float32, device=device)
        self._probability = probability

        num_envs = env.num_envs
        self._bootstrapped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._zero_root_velocity = torch.zeros((num_envs, 6), dtype=torch.float32, device=device)
        self._zero_joint_velocity = torch.zeros(
            (num_envs, len(joint_names)), dtype=torch.float32, device=device
        )

    @property
    def bootstrapped(self) -> torch.Tensor:
        """Rows of the latest reset that started from the bootstrap keyframe."""
        return self._bootstrapped

    def __call__(
        self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | ResetSelection, **params: Any
    ) -> None:
        """Restore the default state and randomize the scene for ``env_ids``."""
        del params
        reset_mask = env.event_term_mask_buffer.scatter(env_ids)
        env.scene.reset_to_default(reset_mask, term_name=self.name)

        num_envs = self.num_envs
        unit = env.rng.random((num_envs, 2))
        low, high = self._y_range
        offset = low + (high - low) * unit[:, 0]
        bootstrapped = unit[:, 1] < self._probability
        picked = bootstrapped.unsqueeze(1)

        box_position = torch.where(
            picked,
            self._picked_box_pos,
            torch.stack(
                (self._box_x.expand(num_envs), offset, self._box_height.expand(num_envs)),
                dim=1,
            ),
        )
        box_quat = torch.where(picked, self._picked_box_quat, self._rest_box_quat)
        self._box.write_root_state_tensor_to_sim(
            torch.cat((box_position, box_quat, self._zero_root_velocity), dim=1), reset_mask
        )

        home_joint_pos = self._robot.data.default_joint_pos(unit.device)
        self._robot.write_joint_state_to_sim_mask(
            torch.where(picked, self._picked_joint_pos, home_joint_pos),
            self._zero_joint_velocity,
            reset_mask,
        )
        # Rows outside the reset transaction keep the flag of their own reset.
        self._bootstrapped.copy_(torch.where(reset_mask, bootstrapped, self._bootstrapped))


@dataclass(kw_only=True)
class CartesianIncrementActionCfg(ActionTermCfg):
    """Configuration of the Cartesian hand-increment action."""

    arm_joint_names: tuple[str, ...] | list[str]
    """Seven arm joints in inverse-kinematics order, base to wrist."""
    gripper_joint_name: str
    """Joint driven by the gripper actuator; its default position is the open command."""
    actuator_names: tuple[str, ...] | list[str]
    """Every actuator of the entity in command order: the seven arm actuators in
    ``arm_joint_names`` order followed by the gripper actuator."""
    action_scale: float = 0.005
    """Hand displacement per unit action, in metres."""
    tip_action_limit: float | None = None
    """Range of the two tip actions, from minus the limit to plus the limit,
    applied before ``action_scale``; ``None`` leaves them unbounded. ``1.0`` is
    the range of the upstream tanh-normal policy. A clamp holds this owner's
    Gaussian inside that range but is not the same distribution."""
    gripper_rate: float = 0.02
    """Gripper command change per step, in metres."""
    tip_position_min: tuple[float, float, float] | list[float] = (0.25, -0.32, 0.02)
    """Lower bound of the commanded hand position, in metres."""
    tip_position_max: tuple[float, float, float] | list[float] = (0.77, 0.32, 0.5)
    """Upper bound of the commanded hand position, in metres."""
    reset_term: str = "reset_scene"
    """Reset event term that publishes the bootstrapped rows."""
    bootstrap_keyframe: str = "picked"
    """Keyframe bootstrapped rows start from: its joints seed their first IK and
    its gripper control range sets their initial gripper command."""

    def build(self, env: ManagerBasedRlEnv) -> CartesianIncrementAction:
        """Instantiate the action term for ``env``."""
        return CartesianIncrementAction(self, env)


class CartesianIncrementAction(ActionTerm):
    """Move the hand in the y-z plane through closed-form IK, and the gripper.

    The raw action is ``[dy, dz, gripper]``. The first two entries displace an
    integrated hand position (clamped to a box). The hand orientation of the
    default pose and the previous joint-7 command turn that position into joint
    position targets for the seven arm joints. The third entry is a discrete
    gripper: negative closes, otherwise open. A requested pose without an IK
    solution keeps the previous joint command and hand position.

    ``tip_action_limit`` clamps ``dy`` and ``dz`` to the range from minus the
    limit to plus the limit before the displacement is taken; the gripper entry
    is not clamped. ``1.0`` is the range of the upstream tanh-normal policy,
    whose action is a tanh of a Gaussian sample. A clamp on this owner's
    Gaussian bounds the hand the same way, but it is not the same distribution.
    """

    supports_reset_selection = True

    def __init__(self, cfg: CartesianIncrementActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg=cfg, env=env)
        term = type(self).__name__
        self._device = torch.device(env.device)
        self._action_scale = _require_real(term, "action_scale", cfg.action_scale, minimum=0.0)
        self._tip_action_limit = (
            None
            if cfg.tip_action_limit is None
            else _require_real(term, "tip_action_limit", cfg.tip_action_limit, minimum=0.0)
        )
        self._gripper_rate = _require_real(term, "gripper_rate", cfg.gripper_rate, minimum=0.0)
        self._tip_min = _require_vector(
            term, "tip_position_min", cfg.tip_position_min, self._device
        )
        self._tip_max = _require_vector(
            term, "tip_position_max", cfg.tip_position_max, self._device
        )
        if bool((self._tip_min > self._tip_max).any()):
            raise ValueError(f"{term} tip_position_min exceeds tip_position_max")

        joint_names = tuple(self._entity.joint_names or ())
        arm_names = _require_names(term, "arm_joint_names", cfg.arm_joint_names, count=_ARM_JOINTS)
        arm_ids = [_index_of(term, "arm joint", name, joint_names) for name in arm_names]
        gripper_id = _index_of(term, "gripper joint", cfg.gripper_joint_name, joint_names)
        actuator_names = _require_names(
            term, "actuator_names", cfg.actuator_names, count=_ARM_JOINTS + 1
        )
        entity_actuators = tuple(self._entity.actuator_names or ())
        actuator_columns = [
            _index_of(term, "actuator", name, entity_actuators) for name in actuator_names
        ]
        if sorted(actuator_columns) != list(range(len(entity_actuators))):
            raise ValueError(
                f"{term} actuator_names must cover every actuator of entity "
                f"'{cfg.entity_name}': {entity_actuators}"
            )
        backend = env.backend
        backend_actuators = tuple(backend.get_actuator_names())
        # Fail closed unless each commanded actuator drives the joint it commands.
        command_rows = [
            _index_of(term, "actuator", name, backend_actuators) for name in actuator_names
        ]
        driven_joints = tuple(backend.get_actuator_joint_names())
        commanded_joints = [joint_names[i] for i in (*arm_ids, gripper_id)]
        if [driven_joints[row] for row in command_rows] != commanded_joints:
            raise ValueError(
                f"{term} actuator_names {actuator_names} must drive the joints "
                f"{commanded_joints} in that order"
            )
        ctrl_range = torch.as_tensor(backend.get_actuator_ctrl_range()).to(
            device=self._device, dtype=torch.float32
        )
        command_range = ctrl_range[command_rows]
        self._ctrl_min = command_range[:, 0].contiguous()
        self._ctrl_max = command_range[:, 1].contiguous()

        home = self._entity.data.default_joint_pos(self._device)
        home_arm = home[0, arm_ids]
        start = forward_kinematics(home_arm.unsqueeze(0))[0]
        self._start_tip = start[:3, 3].clone()
        self._home_command = torch.cat((home_arm, home[0, gripper_id : gripper_id + 1]))
        keyframe = _keyframe_qpos(env, term, str(cfg.bootstrap_keyframe))
        keyframe_arm_columns = torch.as_tensor(backend.get_joint_state_qpos_indices(arm_names)).to(
            device=self._device, dtype=torch.int64
        )
        keyframe_arm = keyframe.index_select(0, keyframe_arm_columns)
        # A bootstrapped row starts from the keyframe pose, but its tip command
        # begins at home like every other row. Upstream seeds that first IK
        # with the keyframe joints, so the hand rises to home right away with
        # the gripper held closed (the keyframe's gripper control).
        start_from_keyframe = inverse_kinematics(
            start.unsqueeze(0), keyframe_arm[6:7], keyframe_arm.unsqueeze(0)
        )[0]
        if not bool(torch.isfinite(start_from_keyframe).all()):
            raise ValueError(
                f"{term} bootstrap_keyframe '{cfg.bootstrap_keyframe}' cannot reach the home tip"
            )
        self._bootstrap_command = torch.cat((start_from_keyframe, self._ctrl_min[_ARM_JOINTS:]))

        reset_term = env.event_manager.get_term_cfg(str(cfg.reset_term)).func
        if not isinstance(getattr(reset_term, "bootstrapped", None), torch.Tensor):
            raise TypeError(
                f"{term} reset_term '{cfg.reset_term}' must publish a 'bootstrapped' row mask"
            )
        self._reset_term = reset_term

        num_envs = env.num_envs
        self._command = torch.empty((num_envs, len(actuator_names)), device=self._device)
        self._tip_position = torch.empty((num_envs, 3), device=self._device)
        self._tip_transform = torch.eye(4, device=self._device).repeat(num_envs, 1, 1)
        self._tip_transform[:, :3, :3] = start[:3, :3]
        self._raw_actions = torch.zeros((num_envs, 3), dtype=torch.float32, device=self._device)
        self._control_finite_valid = torch.ones((), dtype=torch.bool, device=self._device)
        # Terms are constructed before the first reset; start from a valid state.
        self.reset()

    @property
    def action_dim(self) -> int:
        """Three: hand ``dy``, hand ``dz`` and the gripper."""
        return 3

    @property
    def raw_action(self) -> torch.Tensor:
        """Latest raw action tensor of shape ``(num_envs, 3)``."""
        return self._raw_actions

    @property
    def tip_position(self) -> torch.Tensor:
        """Integrated hand command in the base frame, shape ``(num_envs, 3)``."""
        return self._tip_position

    @property
    def command(self) -> torch.Tensor:
        """Latest joint position command in ``actuator_names`` order."""
        return self._command

    def process_actions(self, actions: torch.Tensor) -> None:
        """Validate and store one batch of raw ``[dy, dz, gripper]`` actions."""
        if not isinstance(actions, torch.Tensor):
            raise TypeError(
                f"{type(self).__name__} expected torch.Tensor, got {type(actions).__name__}"
            )
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"{type(self).__name__} expected action shape "
                f"{tuple(self._raw_actions.shape)}, got {tuple(actions.shape)}"
            )
        if actions.dtype != torch.float32:
            raise TypeError(f"{type(self).__name__} expected float32 actions")
        if actions.device != self._device:
            raise ValueError(
                f"{type(self).__name__} expected device {self._device}, got {actions.device}"
            )
        self._action_finite_valid.copy_(torch.isfinite(actions).all())
        self._raw_actions.copy_(actions)

    def apply_actions(self) -> None:
        """Integrate the hand command, solve the IK and publish the control."""
        raw = self._raw_actions
        command = self._command
        # The hand only moves in the y-z plane: the x command stays where it is.
        tip_actions = raw[:, :2]
        if self._tip_action_limit is not None:
            tip_actions = tip_actions.clamp(-self._tip_action_limit, self._tip_action_limit)
        tip = torch.cat(
            (
                self._tip_position[:, :1],
                self._tip_position[:, 1:] + tip_actions * self._action_scale,
            ),
            dim=1,
        )
        tip = torch.minimum(torch.maximum(tip, self._tip_min), self._tip_max)

        transform = self._tip_transform
        transform[:, :3, 3] = tip
        joints = inverse_kinematics(transform, command[:, 6], command[:, :_ARM_JOINTS])
        unreachable = torch.isnan(joints).any(dim=-1, keepdim=True)
        arm = torch.where(unreachable, command[:, :_ARM_JOINTS], joints)
        command[:, _ARM_JOINTS:] += torch.where(
            (raw[:, 2] < 0.0).unsqueeze(1), -self._gripper_rate, self._gripper_rate
        )
        command[:, :_ARM_JOINTS] = arm
        command.clamp_(min=self._ctrl_min, max=self._ctrl_max)
        self._tip_position.copy_(torch.where(unreachable, self._tip_position, tip))
        self._control_finite_valid.copy_(torch.isfinite(command).all())
        self._entity.data.write_ctrl(command, None)
        if isinstance(self._env, TorchEnv):
            self._env.record_control_finite_verdict(self._control_finite_valid)

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        """Restart the hand at its home position for the selected rows."""
        command = torch.where(
            self._reset_term.bootstrapped.unsqueeze(1),
            self._bootstrap_command,
            self._home_command,
        )
        assign_rows_(self._command, env_ids, command)
        assign_rows_(self._tip_position, env_ids, self._start_tip.expand(self.num_envs, -1))
        fill_rows_(self._raw_actions, env_ids, 0.0)


class PickProgressReward(_BoxReadTerm):
    """Dense pick reward with progress-only credit.

    The step reward is the positive increase of a potential: the weighted sum
    of ``gripper_box``, ``box_target`` (gated by having reached the box) and
    ``no_floor_collision``, plus the one-off ``lifted_reward`` and
    ``success_reward``. ``box_target`` measures the distance of the box to the
    fixed target position; success only checks the height, as upstream does
    in vision mode. Because the potential never decreases, the return does
    not depend on the path to the goal. The first step of an episode earns
    zero and only seeds the potential.
    """

    returns_transient_tensor = True
    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {
            "box_entity",
            "robot_entity",
            "arm_joint_names",
            "gripper_site",
            "floor_contact_sensors",
            "gripper_box_weight",
            "box_target_weight",
            "no_floor_collision_weight",
            "reach_distance",
            "lifted_height",
            "lifted_reward",
            "box_init_x_offset",
            "target_height",
            "success_threshold",
            "success_reward",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        params = cfg.params
        self._device = torch.device(env.device)
        robot, self._gripper_index = _site_index(
            env, self.name, self._robot_entity, str(params["gripper_site"])
        )
        self._robot = robot
        self._sensor_names = _require_names(
            self.name, "floor_contact_sensors", params["floor_contact_sensors"]
        )
        try:
            self._sensor_view = env.scene.bind_sensor_data(self._sensor_names)
        except (KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise type(exc)(
                f"{self.name} named-sensor capability could not be materialized for "
                f"{self._sensor_names}: {exc}"
            ) from exc

        self._gripper_box_weight = _require_real(
            self.name, "gripper_box_weight", params["gripper_box_weight"]
        )
        self._box_target_weight = _require_real(
            self.name, "box_target_weight", params["box_target_weight"]
        )
        self._no_floor_collision_weight = _require_real(
            self.name, "no_floor_collision_weight", params["no_floor_collision_weight"]
        )
        self._reach_distance = _require_real(
            self.name, "reach_distance", params["reach_distance"], minimum=0.0
        )
        self._lifted_height = _require_real(self.name, "lifted_height", params["lifted_height"])
        self._lifted_reward = _require_real(self.name, "lifted_reward", params["lifted_reward"])
        self._target_position = _target_position(env, self.name, params, self._device)
        self._target_height = self._target_position[2]
        self._success_threshold = _require_real(
            self.name, "success_threshold", params["success_threshold"], minimum=0.0
        )
        self._success_reward = _require_real(self.name, "success_reward", params["success_reward"])

        num_envs = env.num_envs
        self._reached = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
        self._potential = torch.zeros(num_envs, dtype=torch.float32, device=self._device)
        # Terms are built before the first reset; the first step only seeds.
        self._first_step = torch.ones(num_envs, dtype=torch.bool, device=self._device)
        self._identity_rows = torch.eye(2, 3, dtype=torch.float32, device=self._device)

    @property
    def tensor_sensor_names(self) -> tuple[str, ...]:
        """Contact sensors this term needs in the packed read plan."""
        return self._sensor_names

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        """Clear the reach latch and the potential of the selected rows."""
        fill_rows_(self._reached, env_ids, False)
        fill_rows_(self._potential, env_ids, 0.0)
        fill_rows_(self._first_step, env_ids, True)

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        """Return the per-row positive potential increase since the last step."""
        del params
        box = _box_view(env, self._box, self.name)
        box_pos = box.pos_w[:, 0, :]
        gripper_pos = self._robot.data.site_pos_w[:, self._gripper_index]

        plan = _require_plan(env, self.name)
        sensors = plan.sensor_tensor_views(self._robot_entity, self._sensor_names).values
        floor_collision = torch.cat([sensors[name] for name in self._sensor_names], dim=1).gt(0.0)
        no_floor_collision = ~floor_collision.any(dim=1)

        gripper_distance = torch.linalg.vector_norm(box_pos - gripper_pos, dim=1)
        gripper_box = 1.0 - torch.tanh(5.0 * gripper_distance)
        reached = self._reached | (gripper_distance < self._reach_distance)
        self._reached.copy_(reached)
        position_error = torch.linalg.vector_norm(self._target_position - box_pos, dim=1)
        rotation = matrix_from_quat(box.quat_w[:, 0, :])
        rotation_error = (rotation[:, :2, :] - self._identity_rows).flatten(1).norm(dim=1)
        box_target = (
            1.0 - torch.tanh(5.0 * (0.9 * position_error + 0.1 * rotation_error))
        ) * reached
        at_target_height = torch.abs(box_pos[:, 2] - self._target_height) < self._success_threshold
        potential = (
            self._gripper_box_weight * gripper_box
            + self._box_target_weight * box_target
            + self._no_floor_collision_weight * no_floor_collision
            + self._lifted_reward * (box_pos[:, 2] > self._lifted_height)
            + self._success_reward * at_target_height
        )
        reward = (potential - self._potential).clamp_min(0.0)
        self._potential.copy_(torch.maximum(potential, self._potential))
        reward = torch.where(self._first_step, torch.zeros_like(reward), reward)
        self._first_step.fill_(False)
        return reward.to(dtype=torch.float32)


class BoxAtTarget(_BoxReadTerm):
    """Success termination: the box height is within a threshold of the target."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self._target_height = _require_real(self.name, "target_height", cfg.params["target_height"])
        self._threshold = _require_real(
            self.name, "success_threshold", cfg.params["success_threshold"], minimum=0.0
        )

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        """Return the per-row success verdict of the latest physics state."""
        del params
        box_z = self._box_position(env)[:, 2]
        return torch.abs(box_z - self._target_height) < self._threshold


class BoxOutOfBounds(_BoxReadTerm):
    """Failure termination: the box left the work area or sank below the floor."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self._limit = _require_real(self.name, "limit", cfg.params["limit"], minimum=0.0)

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        """Return the per-row out-of-bounds verdict of the latest physics state."""
        del params
        box_pos = self._box_position(env)
        return (box_pos.abs() > self._limit).any(dim=1) | (box_pos[:, 2] < 0.0)


def _bootstrap_rows(env: ManagerBasedRlEnv, term: ManagerTermBase, reset_term: str) -> torch.Tensor:
    """Return the bootstrap row mask that the reset event ``reset_term`` publishes."""
    reset = env.event_manager.get_term_cfg(reset_term).func
    if not isinstance(reset, PickSceneReset):
        raise TypeError(
            f"{term.name} reset_term '{reset_term}' must be {PickSceneReset.__name__}, "
            f"got {reset!r}"
        )
    return reset.bootstrapped


class BootstrappedEpisode(ManagerTermBase):
    """Episode-start metric: 1.0 while the running episode started from the bootstrap keyframe.

    Declared with ``reduce: last``, its mean over completed episodes is the
    share of bootstrapped episodes.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        self._bootstrapped = _bootstrap_rows(env, self, str(cfg.params["reset_term"]))

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        """Return the bootstrap flag of the running episode as float32."""
        del env, params
        return self._bootstrapped.to(torch.float32)


class EpisodeSuccess(ManagerTermBase):
    """Success metric: 1.0 while the box is at the target height.

    Declared with ``reduce: last``, the episode value is the verdict of the
    episode's final step, so its mean over completed episodes is a success
    rate. ``episode_start`` keeps only the episodes that started on the floor
    (``floor``) or from the bootstrap keyframe (``bootstrapped``); ``any``
    counts every episode.
    """

    _starts: ClassVar[tuple[str, ...]] = ("any", "floor", "bootstrapped")

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        self._at_target = BoxAtTarget(cfg, env)
        start = str(cfg.params.get("episode_start", "any"))
        if start not in self._starts:
            raise ValueError(
                f"{self.name} episode_start must be one of {self._starts}, got {start!r}"
            )
        self._start = start
        self._bootstrapped = _bootstrap_rows(env, self, str(cfg.params["reset_term"]))

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        """Return the success verdict of the latest physics state as float32."""
        del params
        success = self._at_target(env)
        if self._start == "floor":
            success = success & ~self._bootstrapped
        elif self._start == "bootstrapped":
            success = success & self._bootstrapped
        return success.to(torch.float32)


class BoxState(_BoxReadTerm):
    """Privileged box observation: the box relative to the gripper and the target.

    Returns ``[box_pos, box_pos - gripper_pos, target_position - box_pos,
    box_lin_vel]``. Only the value function consumes it.
    """

    observation_width: ClassVar[int] = _BOX_STATE_WIDTH
    _allowed_params: ClassVar[frozenset[str]] = frozenset(
        {
            "box_entity",
            "robot_entity",
            "arm_joint_names",
            "gripper_site",
            "box_init_x_offset",
            "target_height",
        }
    )

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        unexpected = set(cfg.params) - self._allowed_params
        if unexpected:
            raise TypeError(f"{self.name} received unsupported parameters: {sorted(unexpected)}")
        self._device = torch.device(env.device)
        robot, self._gripper_index = _site_index(
            env, self.name, self._robot_entity, str(cfg.params["gripper_site"])
        )
        self._robot = robot
        self._target_position = _target_position(env, self.name, cfg.params, self._device)

    def bind_read_phase(self) -> None:
        """Accept the compiled packed read plan; state is read per call."""

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        """Return the ``(num_envs, 12)`` privileged box observation."""
        del params
        box = _box_view(env, self._box, self.name)
        box_pos = box.pos_w[:, 0, :]
        gripper_pos = self._robot.data.site_pos_w[:, self._gripper_index]
        return torch.cat(
            (
                box_pos,
                box_pos - gripper_pos,
                self._target_position - box_pos,
                box.lin_vel_w[:, 0, :],
            ),
            dim=1,
        )


__all__ = [
    "BootstrappedEpisode",
    "BoxAtTarget",
    "BoxOutOfBounds",
    "BoxState",
    "CartesianIncrementAction",
    "CartesianIncrementActionCfg",
    "EpisodeSuccess",
    "PickProgressReward",
    "PickSceneReset",
]
