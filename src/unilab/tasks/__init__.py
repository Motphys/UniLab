"""Production task registry bootstrap.

Concrete task implementations live in this package.  The registry imports the
explicit leaf-module list directly, so registration stays deterministic and
does not depend on package discovery or import order.

``PRODUCTION_TASK_NAMES`` lists the task names that list is expected to
register; it is the audit boundary for the production registry.
"""

__unilab_registry_modules__ = (
    "unilab.tasks.locomotion.go2",
    "unilab.tasks.locomotion.g1",
    "unilab.tasks.manipulation.franka",
    "unilab.tasks.manipulation.wuji",
    "unilab.tasks.manipulation.soft_gripper",
    "unilab.tasks.motion_tracking.g1",
)

PRODUCTION_TASK_NAMES = frozenset(
    {
        "Go2JoystickFlat",
        "G1WalkFlat",
        "G1MotionTracking",
        "FrankaPickCubeVision",
        "FrankaPickCubeState",
        "FrankaGraspCloth",
        "WujiGraspBall",
        "SoftGripperLift",
    }
)

__all__ = ["PRODUCTION_TASK_NAMES", "__unilab_registry_modules__"]
