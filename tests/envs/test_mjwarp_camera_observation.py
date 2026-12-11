"""Real-renderer integration: camera images from an mjwarp scene through uniraster.

Skips unless the ``uniraster`` renderer plugin, the ``mjwarp`` extra and a CUDA
device are all available.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from unilab.base.backend_factory import create_backend
from unilab.base.contracts.observations import ImageTermLayout
from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from unilab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

_SIZE = 8
_NUM_ENVS = 2
_FRAME = 4 * _SIZE * _SIZE


def _require_uniraster_mjwarp() -> None:
    pytest.importorskip("uniraster", reason="the uniraster renderer plugin is not installed")
    pytest.importorskip("warp", reason="the mjwarp backend requires warp-lang")
    if sys.platform == "darwin" or not torch.cuda.is_available():
        pytest.skip("uniraster renders on a CUDA device")


def _image(flat: torch.Tensor) -> torch.Tensor:
    """The RGB-D block of the flat ``obs`` group as ``(batch, 8, 8, 4)``."""
    return flat[:, 1 : 1 + _FRAME].reshape(_NUM_ENVS, _SIZE, _SIZE, 4)


def test_mjwarp_camera_image_observation_renders_through_uniraster(tmp_path: Path) -> None:
    _require_uniraster_mjwarp()
    # A named dynamic body on a slide joint under an environment-fixed camera.
    model = tmp_path / "camera-uniraster.xml"
    model.write_text(
        "<mujoco><worldbody><geom name='ground' type='plane' size='0 0 0.1'/>"
        "<camera name='top' pos='0 0 2'/>"
        "<body name='base' pos='0 0 1'><joint name='joint' type='slide' axis='1 0 0'/>"
        "<geom name='robot_sphere' type='sphere' size='0.1'/></body>"
        "</worldbody><actuator><motor name='motor' joint='joint' gear='20' "
        "ctrlrange='-1 1'/></actuator></mujoco>"
    )
    scene = SceneCfg(
        model_file=str(model),
        entities={
            "robot": EntityCfg(
                root_body_name="base",
                body_names=("base",),
                joint_names=("joint",),
                actuator_names=("motor",),
            )
        },
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.01,
        ctrl_dt=0.02,
        # Long episodes keep the random initial episode stagger from resetting
        # a row while the test follows its camera frames across steps.
        max_episode_seconds=60.0,
        observations={
            "policy": ObservationGroupCfg(
                terms={
                    "joints": ObservationTermCfg(func=mdp.joint_pos_rel),
                    "rgb": ObservationTermCfg(
                        func=mdp.CameraImage,
                        params={
                            "camera": "top",
                            "renderer": "uniraster",
                            "width": _SIZE,
                            "height": _SIZE,
                            "depth": True,
                        },
                    ),
                }
            )
        },
        actions={"effort": mdp.JointEffortActionCfg(entity_name="robot", actuator_names=(".*",))},
        rewards={"alive": RewardTermCfg(func=mdp.is_alive, weight=1.0)},
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        policy_observation_group="policy",
    )
    backend = create_backend(
        "mjwarp", scene, _NUM_ENVS, cfg.sim_dt, base_name="base", body_state_required=True
    )
    try:
        env = ManagerBasedRlEnv(cfg, backend, _NUM_ENVS)
    except BaseException:
        backend.close()
        raise
    try:
        assert env.device.type == "cuda"
        assert env.obs_groups_spec == {"obs": 1 + _FRAME}
        assert env.obs_image_spec == {
            "obs": (ImageTermLayout(name="rgb", offset=1, shape=(4, _SIZE, _SIZE)),)
        }
        term = env.observation_manager.get_term_cfg("policy", "rgb").func
        assert type(term._renderer).__module__.startswith("uniraster")

        first = _image(env.init_state().obs["obs"])
        assert first.device == env.device
        assert bool(torch.isfinite(first).all())
        assert float(first[..., :3].min()) >= 0.0
        assert float(first[..., :3].max()) <= 1.0
        assert float(first[..., 3].min()) > 0.0
        assert float(first[..., 3].max()) <= 50.0
        # The sphere top hangs about 0.9 metres below the camera, the ground 2.
        center = _SIZE // 2
        assert float(first[:, center, center, 3].max()) < 1.0
        ground = torch.full((_NUM_ENVS,), 2.0, device=first.device)
        torch.testing.assert_close(first[:, 0, 0, 3], ground, atol=1e-3, rtol=0.0)

        last = first
        for _ in range(12):
            last = _image(env.step(torch.ones((_NUM_ENVS, 1), device=env.device)).obs["obs"])
        # The slide moved the sphere: the rendered image follows the pose.
        assert not torch.equal(first, last)
        assert bool(torch.isfinite(last).all())
    finally:
        env.close()
        backend.close()
