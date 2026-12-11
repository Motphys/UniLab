"""Public capability matrix of the ``mjwarp`` profile as UniLab's factory exposes it.

Only the capability negotiation UniLab's managers consume is asserted here. How
the adapter implements the advertised terms is owned and tested by unisim.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from unisim.backend.mjwarp.dependencies import load_mjwarp_dependencies
from unisim.dr.types import (
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_PUSH,
    RESET_TERM_BASE_COM,
    RESET_TERM_BASE_MASS,
    RESET_TERM_BODY_INERTIA,
    RESET_TERM_BODY_IPOS,
    RESET_TERM_BODY_IQUAT,
    RESET_TERM_BODY_MASS,
    RESET_TERM_DOF_ARMATURE,
    RESET_TERM_DOF_DAMPING,
    RESET_TERM_DOF_FRICTIONLOSS,
    RESET_TERM_GEOM_FRICTION,
    RESET_TERM_GEOM_SIZE,
    RESET_TERM_GEOM_SOLIMP,
    RESET_TERM_GEOM_SOLREF,
    RESET_TERM_GRAVITY,
    RESET_TERM_KD,
    RESET_TERM_KP,
    IntervalRandomizationPlan,
    IntervalTermOp,
)

from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg

pytestmark = pytest.mark.slow

_SIM_DT = 0.02 / 3.0
_TRACKED_BODIES = ("pelvis", "left_hip_pitch_link", "left_knee_link")


def _require_cuda_mjwarp() -> None:
    if sys.platform == "darwin":
        pytest.skip("mjwarp is a CUDA-only backend; macOS has no supported CUDA runtime")
    dependencies = load_mjwarp_dependencies()
    if not bool(dependencies.warp.get_device().is_cuda):
        pytest.fail("mjwarp capability tests require an active CUDA Warp device")


def _backend(num_envs: int = 1, **kwargs: Any) -> Any:
    _require_cuda_mjwarp()

    from unilab.assets import ASSETS_ROOT_PATH

    scene = SceneCfg(model_file=str(ASSETS_ROOT_PATH / "robots" / "g1" / "scene_flat.xml"))
    return create_backend("mjwarp", scene, num_envs, _SIM_DT, base_name="pelvis", **kwargs)


def test_dr_capabilities_advertise_supported_terms() -> None:
    backend = _backend(num_envs=4)
    capabilities = backend.get_dr_capabilities()
    assert capabilities.supported_reset_terms == frozenset(
        {
            RESET_TERM_BASE_MASS,
            RESET_TERM_BASE_COM,
            RESET_TERM_BODY_IQUAT,
            RESET_TERM_BODY_INERTIA,
            RESET_TERM_BODY_IPOS,
            RESET_TERM_BODY_MASS,
            RESET_TERM_DOF_ARMATURE,
            RESET_TERM_DOF_DAMPING,
            RESET_TERM_DOF_FRICTIONLOSS,
            RESET_TERM_GEOM_FRICTION,
            RESET_TERM_GEOM_SIZE,
            RESET_TERM_GEOM_SOLIMP,
            RESET_TERM_GEOM_SOLREF,
            RESET_TERM_GRAVITY,
            RESET_TERM_KP,
            RESET_TERM_KD,
        }
    )
    assert capabilities.supports_interval_term(INTERVAL_TERM_PUSH)
    assert capabilities.supports_interval_term(INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA)
    assert capabilities.supports_interval_term(INTERVAL_TERM_BODY_FORCE)


def test_unsupported_matrix_fails_before_step() -> None:
    """Every currently unadvertised public path errors before a physics step."""
    backend = _backend()
    with pytest.raises(NotImplementedError, match="tracked-body views require"):
        backend.get_tracked_body_views(_TRACKED_BODIES)
    with pytest.raises(NotImplementedError, match="height-field scanners"):
        backend.bind_height_scanner(
            hfield_geom_id=0,
            offsets=np.zeros((1, 2), dtype=np.float32),
            frame_body_id=1,
        )
    assert backend.get_play_capabilities().supports_physics_state_playback
    assert not backend.get_play_capabilities().supports_native_interactive_renderer
    assert not backend.get_play_capabilities().supports_native_video_capture
    assert Path(backend.get_playback_model()).is_file()
    assert backend.get_dr_capabilities().supports_reset_term("gravity")


def test_body_state_required_negotiates_tracked_body_views() -> None:
    """The factory kwarg is what makes UniLab's G1 bodies readable on mjwarp."""
    backend = _backend(body_state_required=True)
    views = backend.get_tracked_body_views(_TRACKED_BODIES)
    assert views.body_names == _TRACKED_BODIES
    for field, width in (("pos_w", 3), ("quat_w", 4), ("lin_vel_w", 3), ("ang_vel_w", 3)):
        values = getattr(views, field).detach().cpu().numpy()
        assert values.shape == (1, len(_TRACKED_BODIES), width), field
        assert np.isfinite(values).all(), field
    with pytest.raises(ValueError, match="missing from the tracked namespace"):
        backend.get_tracked_body_views(("pelvis", "not_a_g1_body"))


def test_interval_push_and_velocity_require_named_bodies() -> None:
    """Without base/push body names the interval capabilities stay fail-closed."""
    _require_cuda_mjwarp()

    from unilab.assets import ASSETS_ROOT_PATH

    scene = SceneCfg(model_file=str(ASSETS_ROOT_PATH / "robots" / "g1" / "scene_flat.xml"))
    backend = create_backend("mjwarp", scene, 1, _SIM_DT)
    capabilities = backend.get_dr_capabilities()
    assert not capabilities.supports_interval_term(INTERVAL_TERM_PUSH)
    assert not capabilities.supports_interval_term(INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA)
    with pytest.raises(NotImplementedError, match="push target body"):
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(IntervalTermOp(INTERVAL_TERM_PUSH, torch.ones((1, 3), dtype=torch.float32)),)
            )
        )
    with pytest.raises(NotImplementedError, match="exactly one free joint"):
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        torch.zeros((1, 1, 3), dtype=torch.float32),
                        body_ids=torch.as_tensor([1], dtype=torch.int32),
                    ),
                )
            )
        )
    with pytest.raises(ValueError, match="Push body 'missing' not found"):
        create_backend("mjwarp", scene, 1, _SIM_DT, push_body_name="missing")
