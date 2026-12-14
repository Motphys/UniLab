"""Tests for the batched Panda arm kinematics of the Franka pick-cube task.

Reference poses are the MuJoCo ``gripper`` site of the pinned Menagerie
``mjx_panda`` model, recorded once with MuJoCo 4.1.0 so the suite does not
need the mesh assets.
"""

from __future__ import annotations

import pytest
import torch

from unilab.tasks.manipulation.franka.kinematics import forward_kinematics, inverse_kinematics

_LOW_HOME_Q = torch.tensor([-2e-05, 0.47804, -0.00055, -1.81309, -0.00161, 2.34597, 0.78501])
_PICKED_Q = torch.tensor([0.0481, 0.5604, -0.0417, -1.8459, 0.0342, 2.3654, 0.7852])
# MuJoCo ``site_xpos`` and the rows of ``site_xmat`` of the ``gripper`` site.
_LOW_HOME_SITE = torch.tensor([[0.66086681, -0.00051294, 0.18246323]])
_LOW_HOME_ROT = torch.tensor(
    [
        [0.99849622, 0.00094121, 0.05481247],
        [0.00102116, -0.99999846, -0.00143053],
        [0.05481104, 0.00148435, -0.99849564],
    ]
)
_PICKED_SITE = torch.tensor([[0.63617252, 0.00615538, 0.11721524]])
_PICKED_ROT = torch.tensor(
    [
        [0.99911438, -0.01238187, -0.04021363],
        [-0.01233951, -0.99992302, 0.00130145],
        [-0.04022664, -0.00080408, -0.99919026],
    ]
)
# The upstream tip frame sits 3.4 mm beyond the site along the tool axis (the
# hand extends 0.1034 m to the tip, the site is at 0.1 m).
_TIP_OFFSET = 0.0034
# Control ranges of the Menagerie ``mjx_panda`` actuators.
_JOINT_LOW = torch.tensor([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
_JOINT_HIGH = torch.tensor([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def _tip_pose(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    frame = forward_kinematics(q.unsqueeze(0))[0]
    return frame[:3, 3], frame[:3, :3]


@pytest.mark.parametrize(
    ("joint_pos", "site_pos", "site_rot"),
    [
        (_LOW_HOME_Q, _LOW_HOME_SITE, _LOW_HOME_ROT),
        (_PICKED_Q, _PICKED_SITE, _PICKED_ROT),
    ],
    ids=["low_home", "picked"],
)
def test_forward_kinematics_matches_mujoco_gripper_site(
    joint_pos: torch.Tensor, site_pos: torch.Tensor, site_rot: torch.Tensor
) -> None:
    """FK reproduces the simulator site frame up to the upstream tip offset."""
    tip, rotation = _tip_pose(joint_pos)

    torch.testing.assert_close(rotation, site_rot, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(tip, site_pos[0] + _TIP_OFFSET * site_rot[:, 2], atol=1e-6, rtol=0.0)


def test_forward_kinematics_returns_rigid_transforms_for_any_batch_shape() -> None:
    """Output is a homogeneous rigid-body transform with the input batch shape."""
    generator = torch.Generator().manual_seed(0)
    joints = _JOINT_LOW + (_JOINT_HIGH - _JOINT_LOW) * torch.rand((3, 5, 7), generator=generator)

    frames = forward_kinematics(joints)
    single = forward_kinematics(joints[0, 0])

    assert frames.shape == (3, 5, 4, 4)
    assert single.shape == (4, 4)
    torch.testing.assert_close(single, frames[0, 0])
    rotation = frames[..., :3, :3]
    eye = torch.eye(3).expand((3, 5, 3, 3))
    torch.testing.assert_close(rotation @ rotation.transpose(-1, -2), eye, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones((3, 5)), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(
        frames[..., 3, :], torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand((3, 5, 4))
    )


def test_inverse_kinematics_inverts_forward_kinematics_in_the_task_workspace() -> None:
    """Hand-down tips in the y-z clamp box resolve back to their joint pose."""
    generator = torch.Generator().manual_seed(1)
    count = 256
    home_tip, home_rot = _tip_pose(_LOW_HOME_Q)
    target = torch.eye(4).repeat(count, 1, 1)
    target[:, :3, :3] = home_rot
    target[:, 0, 3] = home_tip[0]
    target[:, 1, 3] = -0.32 + 0.64 * torch.rand(count, generator=generator)
    target[:, 2, 3] = 0.02 + 0.30 * torch.rand(count, generator=generator)
    seed = _LOW_HOME_Q.unsqueeze(0).expand(count, -1)

    joints = inverse_kinematics(target, seed[:, 6], seed)
    reachable = ~torch.isnan(joints).any(dim=1)

    assert bool(reachable.all()), "every sampled tip of the task workspace must be reachable"
    torch.testing.assert_close(forward_kinematics(joints), target, atol=1e-5, rtol=0.0)


def test_inverse_kinematics_round_trip_keeps_task_poses() -> None:
    """Poses on the task path (home, picked, reaching down) map back to the same joints."""
    down = _LOW_HOME_Q.clone()
    down[1] += 0.25
    down[3] -= 0.35
    joints = torch.stack((_LOW_HOME_Q, _PICKED_Q, down))

    solved = inverse_kinematics(forward_kinematics(joints), joints[:, 6], joints + 0.05)

    torch.testing.assert_close(solved, joints, atol=1e-4, rtol=0.0)


def test_inverse_kinematics_reports_unreachable_targets_as_nan() -> None:
    """An out-of-reach pose yields NaN rows instead of a wrong joint command.

    The wrist joint is passed through from its seed, as upstream does; the
    action term detects the NaN in the first six entries.
    """
    joints = torch.stack((_LOW_HOME_Q, _PICKED_Q))
    target = forward_kinematics(joints)
    target[:, 0, 3] = 2.0

    solved = inverse_kinematics(target, joints[:, 6], joints)

    assert solved.shape == joints.shape
    assert bool(torch.isnan(solved[:, :6]).all())
    torch.testing.assert_close(solved[:, 6], joints[:, 6])
