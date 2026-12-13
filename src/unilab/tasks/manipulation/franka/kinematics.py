# Derived from google-deepmind/mujoco_playground @ 6f0fd18,
# rss2025/mujoco_playground/_src/manipulation/franka_emika_panda/panda_kinematics.py.
# Copyright 2026 Google LLC.
# The analytical inverse kinematics was adapted upstream from
# https://github.com/ffall007/franka_analytical_ik/blob/main/franka_ik_He.hpp.
# Modified by UniLab: batched Torch port on ``(..., 7)`` joint and ``(..., 4, 4)``
# pose axes for the Manager-Based runtime; Apache-2.0.
"""Closed-form kinematics of the Franka Emika Panda arm.

Both operators are the Panda-specific port of the MuJoCo Playground
``PandaPickCubeCartesian`` controller. They act on a leading batch axis,
keep the upstream float32 numerics, and reproduce the upstream IK branch
selection:

* :func:`forward_kinematics` returns the hand (gripper-site) transform in the
  robot base frame for seven joint angles.
* :func:`inverse_kinematics` returns the seven joint angles that place the hand
  at a requested transform, given the joint-7 angle to hold and the current
  configuration that selects the IK branch. Poses out of reach produce NaN
  entries; callers decide the fallback (the upstream controller keeps its
  previous joint command).

The link transforms are built here and not with the rotation primitives of
``unisim.utils.math`` (ADR-0022): a Denavit-Hartenberg link transform mixes
the joint angle and the twist angle of one link in a single 4x4 matrix, which
is neither the quaternion nor the Euler form those primitives take, and
routing the closed form through them would change the float32 numbers the
tests pin to the upstream port.
"""

from __future__ import annotations

import math

import torch

_HALF_PI = math.pi / 2.0
_QUARTER_PI = math.pi / 4.0
_TWO_PI = 2.0 * math.pi

# Franka Emika Panda nominal link parameters (metres) of the upstream IK.
_D1 = 0.3330
_D3 = 0.3160
_D5 = 0.3840
_A4 = 0.0825
_A7 = 0.0880
# Distance from the joint-7 origin to the gripper site along the hand axis.
_D7E = 0.2104

_LL24 = 0.10666225
_LL46 = 0.15426225
_L24 = 0.326591870689
_L46 = 0.392762332715

_THETA_H46 = 1.35916951803
_THETA_342 = 1.31542071191
_THETA_46H = 0.211626808766

_Q6_MIN = -0.0175
_Q6_MAX = 3.7525

_ARM_JOINTS = 7


def _dh_revolute(theta: torch.Tensor, alpha: float, a: float, d: float) -> torch.Tensor:
    """Build the ``(..., 4, 4)`` transform of one revolute DH link."""
    cos_alpha = math.cos(alpha)
    sin_alpha = math.sin(alpha)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    zeros = torch.zeros_like(cos_t)
    ones = torch.ones_like(cos_t)
    return torch.stack(
        (
            cos_t,
            -sin_t,
            zeros,
            ones * a,
            sin_t * cos_alpha,
            cos_t * cos_alpha,
            ones * (-sin_alpha),
            ones * (-d * sin_alpha),
            sin_t * sin_alpha,
            cos_t * sin_alpha,
            ones * cos_alpha,
            ones * (d * cos_alpha),
            zeros,
            zeros,
            zeros,
            ones,
        ),
        dim=-1,
    ).reshape(*theta.shape, 4, 4)


def forward_kinematics(joint_pos: torch.Tensor) -> torch.Tensor:
    """Return the hand transform in the base frame for seven joint angles.

    Args:
        joint_pos: Arm joint angles with shape ``(..., 7)``.

    Returns:
        Homogeneous ``(..., 4, 4)`` hand transforms. The hand frame is the
        frame of the MuJoCo ``gripper`` site: its third column is the hand
        ``z`` axis in the base frame and its last column is the hand position.
    """
    if joint_pos.shape[-1:] != (_ARM_JOINTS,):
        raise ValueError(
            f"forward_kinematics joint_pos must end in {_ARM_JOINTS} columns; "
            f"got shape {tuple(joint_pos.shape)}"
        )
    q = joint_pos.to(dtype=torch.float32)
    flange = (
        _dh_revolute(q[..., 0], 0.0, 0.0, _D1)
        @ _dh_revolute(q[..., 1], -_HALF_PI, 0.0, 0.0)
        @ _dh_revolute(q[..., 2], _HALF_PI, 0.0, _D3)
        @ _dh_revolute(q[..., 3], _HALF_PI, _A4, 0.0)
        @ _dh_revolute(q[..., 4], -_HALF_PI, -_A4, _D5)
        @ _dh_revolute(q[..., 5], _HALF_PI, 0.0, 0.0)
        @ _dh_revolute(q[..., 6], _HALF_PI, _A7, 0.0)
    )
    # The hand is mounted 45 degrees rotated about the flange axis.
    return flange @ _dh_revolute(torch.full_like(q[..., 6], -_QUARTER_PI), 0.0, 0.0, _D7E)


def _link_transforms(q_actual: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return the cumulative transforms of the first seven links of a configuration."""

    def matrix(rows: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Stack four homogeneous row vectors into a batch of 4x4 transforms."""
        return torch.stack(rows, dim=-1).reshape(*q_actual.shape[:-1], 4, 4)

    cos = torch.cos(q_actual[..., :6])
    sin = torch.sin(q_actual[..., :6])
    zeros = torch.zeros_like(q_actual[..., 0])
    ones = torch.ones_like(zeros)
    last_row = (zeros, zeros, zeros, ones)

    links = (
        matrix(
            (
                cos[..., 0],
                -sin[..., 0],
                zeros,
                zeros,
                sin[..., 0],
                cos[..., 0],
                zeros,
                zeros,
                zeros,
                zeros,
                ones,
                ones * _D1,
                *last_row,
            )
        ),
        matrix(
            (
                cos[..., 1],
                -sin[..., 1],
                zeros,
                zeros,
                zeros,
                zeros,
                ones,
                zeros,
                -sin[..., 1],
                -cos[..., 1],
                zeros,
                zeros,
                *last_row,
            )
        ),
        matrix(
            (
                cos[..., 2],
                -sin[..., 2],
                zeros,
                zeros,
                zeros,
                zeros,
                -ones,
                -ones * _D3,
                sin[..., 2],
                cos[..., 2],
                zeros,
                zeros,
                *last_row,
            )
        ),
        matrix(
            (
                cos[..., 3],
                -sin[..., 3],
                zeros,
                ones * _A4,
                zeros,
                zeros,
                -ones,
                zeros,
                sin[..., 3],
                cos[..., 3],
                zeros,
                zeros,
                *last_row,
            )
        ),
        matrix(
            (
                ones,
                zeros,
                zeros,
                -ones * _A4,
                zeros,
                ones,
                zeros,
                zeros,
                zeros,
                zeros,
                ones,
                zeros,
                *last_row,
            )
        ),
        matrix(
            (
                cos[..., 4],
                -sin[..., 4],
                zeros,
                zeros,
                zeros,
                zeros,
                ones,
                ones * _D5,
                -sin[..., 4],
                -cos[..., 4],
                zeros,
                zeros,
                *last_row,
            )
        ),
        matrix(
            (
                cos[..., 5],
                -sin[..., 5],
                zeros,
                zeros,
                zeros,
                zeros,
                -ones,
                zeros,
                sin[..., 5],
                cos[..., 5],
                zeros,
                zeros,
                *last_row,
            )
        ),
    )
    cumulative = [links[0]]
    for link in links[1:]:
        cumulative.append(cumulative[-1] @ link)
    return tuple(cumulative)


def _matvec(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Apply ``(..., n, n)`` matrices to ``(..., n)`` column vectors."""
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def _columns(*vectors: torch.Tensor) -> torch.Tensor:
    """Stack ``(..., 3)`` vectors as the columns of a ``(..., 3, 3)`` matrix."""
    return torch.stack(vectors, dim=-1)


def inverse_kinematics(
    tip_transform: torch.Tensor, q7: torch.Tensor, q_actual: torch.Tensor
) -> torch.Tensor:
    """Solve the seven Panda arm joint angles for a requested hand transform.

    Args:
        tip_transform: Requested hand transforms with shape ``(..., 4, 4)``.
        q7: Joint-7 angle to hold, with shape ``(...)``.
        q_actual: Current seven joint angles that select the IK branch, with
            shape ``(..., 7)``.

    Returns:
        Joint angles with shape ``(..., 7)``. Unreachable requests yield NaN
        entries; the caller chooses the fallback command.
    """
    if tip_transform.shape[-2:] != (4, 4):
        raise ValueError(
            "inverse_kinematics tip_transform must end in (4, 4); got shape "
            f"{tuple(tip_transform.shape)}"
        )
    if q_actual.shape[-1:] != (_ARM_JOINTS,):
        raise ValueError(
            f"inverse_kinematics q_actual must end in {_ARM_JOINTS} columns; "
            f"got shape {tuple(q_actual.shape)}"
        )
    tip_transform = tip_transform.to(dtype=torch.float32)
    q7 = q7.to(dtype=torch.float32)
    q_actual = q_actual.to(dtype=torch.float32)
    zeros = torch.zeros_like(q7)
    ones = torch.ones_like(q7)

    link = _link_transforms(q_actual)
    # Identify the joint-6 case from the current configuration.
    v62 = link[1][..., :3, 3] - link[6][..., :3, 3]
    v6h = link[4][..., :3, 3] - link[6][..., :3, 3]
    z6 = link[6][..., :3, 2]
    is_case6_0 = (torch.cross(v6h, v62, dim=-1) * z6).sum(dim=-1) <= 0.0
    # Identify the joint-1 case.
    is_case1_1 = q_actual[..., 1] < 0.0

    rotation = tip_transform[..., :3, :3]
    z_ee = tip_transform[..., :3, 2]
    p_ee = tip_transform[..., :3, 3]
    p_7 = p_ee - _D7E * z_ee

    x_ee_6 = torch.stack((torch.cos(q7 - _QUARTER_PI), -torch.sin(q7 - _QUARTER_PI), zeros), dim=-1)
    x_6 = _matvec(rotation, x_ee_6)
    x_6 = x_6 / torch.linalg.vector_norm(x_6, dim=-1, keepdim=True)
    p_6 = p_7 - _A7 * x_6

    # Joint 4 from the triangle p2-p6.
    p_2 = torch.stack((zeros, zeros, ones * _D1), dim=-1)
    v26 = p_6 - p_2
    ll26 = (v26 * v26).sum(dim=-1)
    l26 = torch.sqrt(ll26)
    theta246 = torch.acos((_LL24 + _LL46 - ll26) / 2.0 / _L24 / _L46)
    q4 = theta246 + _THETA_H46 + _THETA_342 - _TWO_PI

    # Joint 6.
    theta462 = torch.acos((ll26 + _LL46 - _LL24) / 2.0 / l26 / _L46)
    theta26h = _THETA_46H + theta462
    d26 = -l26 * torch.cos(theta26h)
    z_6 = torch.cross(z_ee, x_6, dim=-1)
    y_6 = torch.cross(z_6, x_6, dim=-1)
    r_6 = _columns(
        x_6,
        y_6 / torch.linalg.vector_norm(y_6, dim=-1, keepdim=True),
        z_6 / torch.linalg.vector_norm(z_6, dim=-1, keepdim=True),
    )
    v_6_62 = -_matvec(r_6.transpose(-1, -2), v26)
    phi6 = torch.atan2(v_6_62[..., 1], v_6_62[..., 0])
    theta6 = torch.asin(d26 / torch.sqrt(v_6_62[..., 0] ** 2 + v_6_62[..., 1] ** 2))
    q6 = torch.where(is_case6_0, math.pi - theta6 - phi6, theta6 - phi6)
    q6 = torch.where(q6 <= _Q6_MIN, q6 + _TWO_PI, q6)
    q6 = torch.where(q6 >= _Q6_MAX, q6 - _TWO_PI, q6)

    # Joints 1 and 2.
    theta_p26 = 3.0 * _HALF_PI - theta462 - theta246 - _THETA_342
    theta_p = math.pi - theta_p26 - theta26h
    l_p6 = l26 * torch.sin(theta_p26) / torch.sin(theta_p)
    z_6_5 = torch.stack((torch.sin(q6), torch.cos(q6), zeros), dim=-1)
    z_5 = _matvec(r_6, z_6_5)
    v2p = p_6 - l_p6.unsqueeze(-1) * z_5 - p_2
    l2p = torch.linalg.vector_norm(v2p, dim=-1)
    greater_than_1 = torch.abs(v2p[..., 2] / l2p) > 0.999

    q1 = torch.where(greater_than_1, q_actual[..., 0], torch.atan2(v2p[..., 1], v2p[..., 0]))
    q2 = torch.where(greater_than_1, zeros, torch.acos(v2p[..., 2] / l2p))
    q1 = torch.where(
        is_case1_1,
        torch.where(q1 < 0.0, q1 + math.pi, q1 - math.pi),
        q1,
    )
    q2 = torch.where(greater_than_1, q2, torch.where(is_case1_1, -q2, q2))

    # Joint 3.
    z_3 = v2p / l2p.unsqueeze(-1)
    y_3 = -torch.cross(v26, v2p, dim=-1)
    y_3 = y_3 / torch.linalg.vector_norm(y_3, dim=-1, keepdim=True)
    x_3 = torch.cross(y_3, z_3, dim=-1)
    cos1 = torch.cos(q1)
    sin1 = torch.sin(q1)
    r_1 = torch.stack((cos1, -sin1, zeros, sin1, cos1, zeros, zeros, zeros, ones), dim=-1).reshape(
        *q7.shape, 3, 3
    )
    cos2 = torch.cos(q2)
    sin2 = torch.sin(q2)
    r_1_2 = torch.stack(
        (cos2, -sin2, zeros, zeros, zeros, ones, -sin2, -cos2, zeros), dim=-1
    ).reshape(*q7.shape, 3, 3)
    x_2_3 = _matvec((r_1 @ r_1_2).transpose(-1, -2), x_3)
    q3 = torch.atan2(x_2_3[..., 2], x_2_3[..., 0])

    # Joint 5.
    vh4 = p_2 + _D3 * z_3 + _A4 * x_3 - p_6 + _D5 * z_5
    cos6 = torch.cos(q6)
    sin6 = torch.sin(q6)
    r_5_6 = torch.stack(
        (cos6, -sin6, zeros, zeros, zeros, -ones, sin6, cos6, zeros), dim=-1
    ).reshape(*q7.shape, 3, 3)
    v_5_h4 = _matvec((r_6 @ r_5_6.transpose(-1, -2)).transpose(-1, -2), vh4)
    q5 = -torch.atan2(v_5_h4[..., 1], v_5_h4[..., 0])

    return torch.stack((q1, q2, q3, q4, q5, q6, q7), dim=-1)


__all__ = ["forward_kinematics", "inverse_kinematics"]
