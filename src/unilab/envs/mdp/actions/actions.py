# Derived from mujocolab/mjlab v1.6.0 (0fb8a681),
# src/mjlab/envs/mdp/actions/actions.py.
# Copyright 2025, The mjlab Developers.
# Modified by UniLab for the Manager-Based and entity contracts; MITNC-1.0.
"""Joint transmission actions for the Manager-Based runtime."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from unilab.base.reset_selection import ResetSelection, fill_rows_
from unilab.base.torch_env import TorchEnv
from unilab.managers._buffers.delay_buffer import DelayBuffer
from unilab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers.types import ManagerBasedRlEnv


def _real(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {result}")
    return result


def _resolve_named_values(
    values: dict[str, Any], names: list[str], *, label: str
) -> tuple[list[int], list[Any]]:
    """Resolve regex-keyed values once, preserving target-name order."""
    if not isinstance(values, dict):
        raise TypeError(f"{label} must be a dict")
    patterns = list(values)
    matched_by_pattern = [False] * len(patterns)
    indices: list[int] = []
    resolved: list[Any] = []
    for index, name in enumerate(names):
        matches: list[int] = []
        for pattern_index, pattern in enumerate(patterns):
            try:
                matches_pattern = re.fullmatch(pattern, name) is not None
            except re.error as exc:
                raise ValueError(f"{label} contains invalid regex {pattern!r}: {exc}") from exc
            if matches_pattern:
                matches.append(pattern_index)
        if len(matches) > 1:
            rendered = [patterns[pattern_index] for pattern_index in matches]
            raise ValueError(f"{label} patterns {rendered} both match target '{name}'")
        if matches:
            pattern_index = matches[0]
            matched_by_pattern[pattern_index] = True
            indices.append(index)
            resolved.append(values[patterns[pattern_index]])
    missing = [pattern for pattern, matched in zip(patterns, matched_by_pattern) if not matched]
    if missing:
        raise ValueError(f"{label} patterns {missing} match no targets; available={names}")
    return indices, resolved


@dataclass(kw_only=True)
class BaseActionCfg(ActionTermCfg):
    """Configuration shared by entity joint actions."""

    actuator_names: tuple[str, ...] | list[str]
    scale: float | dict[str, float] = 1.0
    offset: float | dict[str, float] = 0.0
    preserve_order: bool = False
    """Whether to preserve the order of actuator names."""


class BaseAction(ActionTerm):
    """Apply a cold-path-resolved affine transform to raw policy actions."""

    cfg: BaseActionCfg
    _entity: Entity

    # Raw-action clearing and the optional delay buffer are fixed-shape masked
    # writes under a ResetSelection; subclasses that add reset state must
    # re-declare support.
    supports_reset_selection: ClassVar[bool] = True

    def __init__(self, cfg: BaseActionCfg, env: ManagerBasedRlEnv):
        """Resolve target joints and allocate the raw/processed action carriers."""
        super().__init__(cfg=cfg, env=env)
        if not isinstance(cfg.preserve_order, bool):
            raise TypeError(f"{type(cfg).__name__} preserve_order must be bool")
        target_ids, target_names = self._entity.find_joints_by_actuator_names(
            cfg.actuator_names, preserve_order=cfg.preserve_order
        )
        self._target_ids = tuple(target_ids)
        self._device = env.device
        self._target_index = torch.tensor(self._target_ids, dtype=torch.int64, device=self._device)
        self._target_names = list(target_names)
        self._action_dim = len(target_ids)
        self._raw_actions = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self._device
        )
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._affine_shape = (self.num_envs, self.action_dim)
        self._processed_actions_finite_valid = torch.ones((), dtype=torch.bool, device=self._device)
        self._scale = self._cold_affine(self._resolve_affine(cfg.scale, default=1.0, label="scale"))
        self._offset = self._cold_affine(
            self._resolve_affine(cfg.offset, default=0.0, label="offset")
        )
        self._clip = self._cold_clip(self._resolve_clip(cfg.clip))

    def _resolve_affine(
        self, value: float | dict[str, float], *, default: float, label: str
    ) -> float | torch.Tensor:
        if isinstance(value, dict):
            indices, resolved = _resolve_named_values(
                value, self._target_names, label=f"{type(self).__name__} {label}"
            )
            result = torch.full(
                self._affine_shape,
                default,
                dtype=torch.float32,
                device=self._device,
            )
            values = [_real(item, label=f"{type(self).__name__} {label}") for item in resolved]
            result[:, torch.tensor(indices, device=self._device)] = torch.tensor(
                values, dtype=torch.float32, device=self._device
            )
            return result
        return _real(value, label=f"{type(self).__name__} {label}")

    def _resolve_clip(self, value: dict[str, tuple] | None) -> torch.Tensor | None:
        if value is None:
            return None
        result = torch.empty((*self._affine_shape, 2), dtype=torch.float32, device=self._device)
        result[..., 0] = -torch.inf
        result[..., 1] = torch.inf
        indices, bounds = _resolve_named_values(
            value, self._target_names, label=f"{type(self).__name__} clip"
        )
        for index, raw_bounds in zip(indices, bounds, strict=True):
            if not isinstance(raw_bounds, (tuple, list)) or len(raw_bounds) != 2:
                raise TypeError(
                    f"{type(self).__name__} clip for '{self._target_names[index]}' "
                    "must be a (min, max) pair"
                )
            lower = _real(raw_bounds[0], label=f"{type(self).__name__} clip lower")
            upper = _real(raw_bounds[1], label=f"{type(self).__name__} clip upper")
            if lower > upper:
                raise ValueError(
                    f"{type(self).__name__} clip lower {lower} exceeds upper {upper} "
                    f"for '{self._target_names[index]}'"
                )
            result[:, index, 0] = lower
            result[:, index, 1] = upper
        return result

    def _cold_affine(self, value: float | torch.Tensor) -> float | torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(dtype=torch.float32, device=self._device, copy=True)
        return value

    def _cold_clip(self, value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        return value.to(dtype=torch.float32, device=self._device, copy=True)

    @property
    def scale(self) -> float | torch.Tensor:
        """Action scaling factor."""
        return self._scale

    @property
    def offset(self) -> float | torch.Tensor:
        """Action offset."""
        return self._offset

    @property
    def raw_action(self) -> torch.Tensor:
        """Latest raw action tensor."""
        return self._raw_actions

    @property
    def processed_action(self) -> torch.Tensor:
        """Latest affine-transformed action tensor."""
        return self._processed_actions

    @property
    def action_dim(self) -> int:
        """Number of controlled joints."""
        return self._action_dim

    @property
    def target_ids(self) -> tuple[int, ...]:
        """Controlled joint indices."""
        return self._target_ids

    @property
    def target_names(self) -> list[str]:
        """Controlled joint names."""
        return list(self._target_names)

    def process_actions(self, actions: torch.Tensor) -> None:
        """Validate, store, and affine-transform one batch of raw actions."""
        if not isinstance(actions, torch.Tensor):
            raise TypeError(
                f"{type(self).__name__} expected torch.Tensor, got {type(actions).__name__}"
            )
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"{type(self).__name__} expected action shape {self._raw_actions.shape}, "
                f"got {actions.shape}"
            )
        if actions.dtype != torch.float32:
            raise TypeError(f"{type(self).__name__} expected float32 actions")
        if actions.device != self._device:
            raise ValueError(
                f"{type(self).__name__} expected device {self._device}, got {actions.device}"
            )
        self._action_finite_valid.copy_(torch.isfinite(actions).all())
        self._raw_actions.copy_(actions)
        self._apply_affine(self._raw_actions, self._processed_actions)

    def validate_actions(self) -> None:
        """Publish the manager-owned raw-action finite verdict."""
        if not getattr(self._env, "_defer_finite_validation", False):
            self.publish_validation_verdict()

    def _apply_affine(self, source: torch.Tensor, destination: torch.Tensor) -> None:
        destination.copy_(source)
        destination.mul_(self._scale).add_(self._offset)
        if self._clip is not None:
            destination.clamp_(
                min=self._clip[..., 0],
                max=self._clip[..., 1],
            )
        self._processed_actions_finite_valid.copy_(torch.isfinite(destination).all())

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        """Zero the raw actions of the selected envs."""
        fill_rows_(self._raw_actions, env_ids, 0.0)

    def _entity_values(self, values: torch.Tensor) -> torch.Tensor:
        """Publish processed controls on the public Torch control boundary."""
        return values


@dataclass(kw_only=True)
class JointPositionActionCfg(BaseActionCfg):
    """Configuration for joint-position control."""

    use_default_offset: bool = True
    delay_min_lag: int = 0
    """Minimum position-target delay in physical substeps (inclusive)."""
    delay_max_lag: int = 0
    """Maximum position-target delay in physical substeps (inclusive)."""

    def __post_init__(self) -> None:
        """Validate the delay-lag fields."""
        for name, value in (
            ("delay_min_lag", self.delay_min_lag),
            ("delay_max_lag", self.delay_max_lag),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"JointPositionActionCfg {name} must be an int")
            if value < 0:
                raise ValueError(f"JointPositionActionCfg {name} must be >= 0")
        if self.delay_max_lag < self.delay_min_lag:
            raise ValueError("JointPositionActionCfg delay_max_lag must be >= delay_min_lag")

    def build(self, env: ManagerBasedRlEnv) -> JointPositionAction:
        """Instantiate the action term for ``env``."""
        return JointPositionAction(self, env)


class JointPositionAction(BaseAction):
    """Convert policy actions into entity joint-position targets."""

    cfg: JointPositionActionCfg
    # reset() forwards the selection to BaseAction and the (masked) DelayBuffer.
    supports_reset_selection: ClassVar[bool] = True

    def __init__(self, cfg: JointPositionActionCfg, env: ManagerBasedRlEnv):
        """Bind the default-position offset and the optional delay buffer."""
        if not isinstance(cfg.use_default_offset, bool):
            raise TypeError("JointPositionActionCfg use_default_offset must be bool")
        super().__init__(cfg=cfg, env=env)
        if cfg.use_default_offset:
            self._offset = self._cold_affine(
                self._entity.data.default_joint_pos(self._device)[:, self._target_index]
            )
        self._tensor_target = torch.empty_like(self._processed_actions)
        self._full_width_natural_target = len(
            self._target_ids
        ) == self._entity.num_joints and tuple(self._target_ids) == tuple(
            range(self._entity.num_joints)
        )
        self._delay_buffer: DelayBuffer | None = None
        self._requires_substep_state_feedback = cfg.delay_max_lag > 0
        if cfg.delay_max_lag > 0:
            self._delay_buffer = DelayBuffer(
                min_lag=cfg.delay_min_lag,
                max_lag=cfg.delay_max_lag,
                batch_size=self.num_envs,
                torch_generator=env.rng.generator,
                device=self._device,
            )

    @property
    def requires_substep_state_feedback(self) -> bool:
        """Whether the term recomputes controls between physics substeps."""
        return self._requires_substep_state_feedback

    @requires_substep_state_feedback.setter
    def requires_substep_state_feedback(self, value: bool) -> None:
        """Set the substep state-feedback requirement."""
        self._requires_substep_state_feedback = value

    def reset(self, env_ids: torch.Tensor | ResetSelection | None = None) -> None:
        """Zero raw actions and reset the delay buffer for the selected envs."""
        super().reset(env_ids)
        if self._delay_buffer is not None:
            self._delay_buffer.reset(env_ids)

    def _delay_target(self, target: torch.Tensor) -> torch.Tensor:
        if self._delay_buffer is None:
            return target
        self._delay_buffer.append(target)
        return self._delay_buffer.compute()

    def apply_actions(self) -> None:
        """Publish joint position targets through the entity control boundary."""
        control = self._entity.data.control_buffer
        if isinstance(control, torch.Tensor):
            # Stay on the control plane for tensor-native joint transmissions.
            # EntityData.write_ctrl owns all layout/range/finite checks; this
            # only removes the full-batch D2H and H2D scatter otherwise created
            # by the temporary NumPy entity boundary.
            encoder_bias = self._entity.data.encoder_bias_tensor.to(
                device=self._device, non_blocking=True
            )
            torch.sub(
                self._processed_actions,
                encoder_bias.index_select(1, self._target_index),
                out=self._tensor_target,
            )
            target = self._delay_target(self._tensor_target)
            if self._full_width_natural_target:
                self._entity.set_full_width_joint_position_target(target)
            else:
                self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
            if isinstance(self._env, TorchEnv):
                # Accumulate every term's processed-action verdict on device.
                # TorchEnv also checks the final control after this adjustment.
                self._env.record_control_finite_verdict(self._processed_actions_finite_valid)
            return
        processed = self._entity_values(self._processed_actions)
        encoder_bias = self._entity.data.encoder_bias_tensor.to(
            device=self._device, non_blocking=True
        ).index_select(1, self._target_index)
        target = self._delay_target(processed - encoder_bias)
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


@dataclass(kw_only=True)
class RelativeJointPositionActionCfg(BaseActionCfg):
    """Joint position targets relative to the current measured position.

    ``target = current_joint_pos + action * scale``.  A fixed offset has no
    useful meaning for this transmission and is rejected during construction.
    """

    def __post_init__(self) -> None:
        """Reject a non-zero offset, which is meaningless for relative control."""
        if isinstance(self.offset, dict):
            resolved = [
                _real(value, label="RelativeJointPositionActionCfg offset")
                for value in self.offset.values()
            ]
            nonzero = [value for value in resolved if value != 0.0]
        else:
            value = _real(self.offset, label="RelativeJointPositionActionCfg offset")
            nonzero = [value] if value != 0.0 else []
        if nonzero:
            raise ValueError("RelativeJointPositionActionCfg does not support a non-zero offset")

    def build(self, env: ManagerBasedRlEnv) -> RelativeJointPositionAction:
        """Instantiate the action term for ``env``."""
        return RelativeJointPositionAction(self, env)


class RelativeJointPositionAction(BaseAction):
    """Control joints via position targets relative to current positions."""

    def _joint_state(self):
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is None:
            raise NotImplementedError(
                "RelativeJointPositionAction requires the Manager packed joint-state read plan"
            )
        return read_plan.joint_tensor_view(self._entity)

    def apply_actions(self) -> None:
        """Publish position targets relative to the current joint positions."""
        joint_state = self._joint_state()
        target = joint_state.joint_pos.index_select(1, self._target_index) + (
            self._processed_actions
        )
        self._entity.set_joint_position_target(
            self._entity_values(target), joint_ids=self._target_ids
        )


@dataclass(kw_only=True)
class JointVelocityActionCfg(BaseActionCfg):
    """Configuration for joint velocity control."""

    use_default_offset: bool = True

    def build(self, env: ManagerBasedRlEnv) -> JointVelocityAction:
        """Instantiate the action term for ``env``."""
        return JointVelocityAction(self, env)


class JointVelocityAction(BaseAction):
    """Control joints via velocity targets."""

    def __init__(self, cfg: JointVelocityActionCfg, env: ManagerBasedRlEnv):
        """Bind the default velocity offset when configured."""
        super().__init__(cfg=cfg, env=env)
        if not isinstance(cfg.use_default_offset, bool):
            raise TypeError("JointVelocityActionCfg use_default_offset must be bool")
        if cfg.use_default_offset:
            self._offset = self._cold_affine(
                self._entity.data.default_joint_vel(self._device)[:, self._target_index]
            )

    def apply_actions(self) -> None:
        """Publish joint velocity targets through the entity boundary."""
        self._entity.set_joint_velocity_target(
            self._entity_values(self._processed_actions),
            joint_ids=self._target_ids,
        )


@dataclass(kw_only=True)
class JointEffortActionCfg(BaseActionCfg):
    """Configuration for joint effort (torque) control."""

    def build(self, env: ManagerBasedRlEnv) -> JointEffortAction:
        """Instantiate the action term for ``env``."""
        return JointEffortAction(self, env)


class JointEffortAction(BaseAction):
    """Control joints via effort targets."""

    def apply_actions(self) -> None:
        """Publish joint effort targets through the entity boundary."""
        self._entity.set_joint_effort_target(
            self._entity_values(self._processed_actions),
            joint_ids=self._target_ids,
        )


__all__ = [
    "JointEffortAction",
    "JointEffortActionCfg",
    "JointPositionAction",
    "JointPositionActionCfg",
    "JointVelocityAction",
    "JointVelocityActionCfg",
    "RelativeJointPositionAction",
    "RelativeJointPositionActionCfg",
]
