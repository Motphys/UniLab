"""Real-CUDA MJWarp acceptance for ``EntityData.site_*_w`` (#2673).

The device-resident packet path must agree with raw CPU MuJoCo and with the
CPU MuJoCo backend, and its phase publish must not sync to the host.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
import torch
from unisim.backend.mujoco.backend import MuJoCoBackend
from unisim.dr.types import FixedVariantLayout, FixedVariantPlan, ModelSourceDescriptor

from unilab.base.backend_factory import create_backend
from unilab.base.entity import EntityCfg, EntityScene, SceneTensorReadSpec
from unilab.base.scene import SceneCfg
from unilab.envs import make_manager_based_rl_env

from .site_state_reference import (
    FIELDS,
    MODEL_FILE,
    NUM_ENVS,
    PARITY_ATOL,
    SITES,
    assert_env_site_state,
    assert_site_state_matches,
    random_state,
    reference_site_state,
    site_env_cfg,
    site_state,
)

pytestmark = pytest.mark.slow

_DEVICE = "cuda"


def _require_cuda_mjwarp() -> None:
    if sys.platform == "darwin":
        pytest.skip("mjwarp is a CUDA-only backend; macOS has no supported CUDA runtime")
    try:
        from unisim.backend.mjwarp.dependencies import (
            MjwarpDependencyError,
            load_mjwarp_dependencies,
        )
    except ImportError as exc:
        pytest.skip(f"mjwarp runtime is unavailable: {exc}")
    try:
        dependencies = load_mjwarp_dependencies()
    except MjwarpDependencyError as exc:
        pytest.skip(str(exc))
    if not bool(dependencies.warp.get_device().is_cuda):
        pytest.skip("MJWarp site state acceptance requires an active CUDA Warp device")


def _scene_cfg(site_names: tuple[str, ...]) -> SceneCfg:
    return SceneCfg(
        model_file=str(MODEL_FILE),
        entities={
            "robot": EntityCfg(root_body_name="base", body_names=("base",), site_names=site_names)
        },
    )


def _write_state(backend: Any, qpos: np.ndarray, qvel: np.ndarray, device: str) -> None:
    backend.set_state_tensor(
        torch.arange(qpos.shape[0], dtype=torch.int64, device=device),
        torch.as_tensor(qpos, dtype=torch.float32, device=device),
        torch.as_tensor(qvel, dtype=torch.float32, device=device),
    )


def test_mjwarp_site_state_matches_mujoco_and_cpu_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_cuda_mjwarp()
    model = mujoco.MjModel.from_xml_path(str(MODEL_FILE))
    qpos, qvel = random_state(model, NUM_ENVS, seed=17)
    reference = reference_site_state(model, qpos, qvel, SITES)
    spec = SceneTensorReadSpec(entity="robot", site_names=SITES)

    scene_cfg = _scene_cfg(SITES)
    backend = create_backend(
        "mjwarp",
        scene_cfg,
        NUM_ENVS,
        0.01,
        body_state_required=True,
        tracked_body_names=None,
        mjwarp_nconmax=32,
        mjwarp_njmax=64,
    )
    cpu_backend = MuJoCoBackend(
        scene_cfg, num_envs=NUM_ENVS, sim_dt=0.01, base_name="base", add_body_sensors=True
    )
    cpu_backend.materialize()
    try:
        scene = EntityScene.from_scene_cfg(scene_cfg, backend, device=_DEVICE)
        plan = scene.compile_tensor_reads(_DEVICE, (spec,))
        assert plan.packet_body_blocks
        data = scene["robot"].data
        assert data.site_frames(_DEVICE).pos.device.type == "cuda"
        _write_state(backend, qpos, qvel, _DEVICE)

        # The phase publish and the property reads stay on the device.
        with monkeypatch.context() as hot_path:

            def forbidden_host_read(self: torch.Tensor) -> torch.Tensor:
                raise AssertionError("unexpected host transfer in Manager site phase")

            hot_path.setattr(torch.Tensor, "cpu", forbidden_host_read)
            hot_path.setattr(torch.Tensor, "item", forbidden_host_read)
            plan.refresh()
            carrier = data.site_pos_w
            actual = site_state(data)
        torch.cuda.synchronize()
        assert carrier.device.type == "cuda"
        assert actual["pos_w"] is carrier
        assert_site_state_matches(actual, reference, atol=PARITY_ATOL, sites=SITES, device=_DEVICE)

        cpu_scene = EntityScene.from_scene_cfg(scene_cfg, cpu_backend)
        cpu_plan = cpu_scene.compile_tensor_reads("cpu", (spec,))
        _write_state(cpu_backend, qpos, qvel, "cpu")
        cpu_plan.refresh()
        cpu_state = site_state(cpu_scene["robot"].data)
        for field in FIELDS:
            gpu = actual[field].cpu()
            cpu = cpu_state[field]
            if field == "quat_w":
                gpu = gpu * torch.where((gpu * cpu).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
            torch.testing.assert_close(gpu, cpu, atol=PARITY_ATOL, rtol=0.0)

        plan.invalidate()
        with pytest.raises(RuntimeError, match="refreshed scene tensor read phase"):
            _ = data.site_lin_vel_w
        plan.refresh()
        assert data.site_pos_w is carrier
        assert_site_state_matches(
            site_state(data), reference, atol=PARITY_ATOL, sites=SITES, device=_DEVICE
        )
    finally:
        cpu_backend.close()
        backend.close()


def test_mjwarp_fixed_variant_static_site_mismatch_fails_closed(tmp_path: Path) -> None:
    _require_cuda_mjwarp()
    source = MODEL_FILE.read_text()
    canonical = tmp_path / "v0.xml"
    changed = tmp_path / "v1.xml"
    canonical.write_text(source)
    changed.write_text(
        source.replace(
            '<site name="marker" pos="0.3 -0.2 0.5"',
            '<site name="marker" pos="0.9 0.4 0.1"',
        ).replace('mass="2"', 'mass="3"')
    )
    scene_cfg = _scene_cfg(SITES)
    scene_cfg.model_file = str(canonical)
    scene_cfg.fixed_variant_plan = FixedVariantPlan(
        assignment=np.array([0, 0, 1, 1], dtype=np.int32),
        variants=(
            ModelSourceDescriptor(str(canonical)),
            ModelSourceDescriptor(str(changed)),
        ),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )

    with pytest.raises(ValueError, match=r"variant 1 .*static site 'marker'.*site_pos"):
        create_backend(
            "mjwarp",
            scene_cfg,
            NUM_ENVS,
            0.01,
            body_state_required=True,
            tracked_body_names=None,
            mjwarp_nconmax=32,
            mjwarp_njmax=64,
        )


def test_mjwarp_untracked_site_owning_body_fails_closed_at_compile() -> None:
    _require_cuda_mjwarp()
    scene_cfg = _scene_cfg(("tip", "palm"))
    backend = create_backend(
        "mjwarp",
        scene_cfg,
        NUM_ENVS,
        0.01,
        body_state_required=True,
        tracked_body_names=("base",),
        mjwarp_nconmax=32,
        mjwarp_njmax=64,
    )
    try:
        scene = EntityScene.from_scene_cfg(scene_cfg, backend, device=_DEVICE)
        with pytest.raises(NotImplementedError, match=r"owning bodies \['link2'\] are not tracked"):
            scene.compile_tensor_reads(
                _DEVICE, (SceneTensorReadSpec(entity="robot", site_names=("tip", "palm")),)
            )
    finally:
        backend.close()


def test_mjwarp_site_state_survives_autoreset_graph_replay() -> None:
    """The captured masked autoreset republishes site state at fixed carrier addresses."""
    _require_cuda_mjwarp()
    model = mujoco.MjModel.from_xml_path(str(MODEL_FILE))
    # ``reset_scene_to_default`` is not a ResetSelection participant; the graph
    # path needs every reset term masked, and this test only needs time-outs.
    cfg = site_env_cfg(autoreset_cuda_graph=True, max_episode_seconds=0.06, events={})
    env = make_manager_based_rl_env(cfg, num_envs=NUM_ENVS, backend_type="mjwarp")
    try:
        assert env.reset_selection_blockers() == []
        assert env.scene.read_plan is not None
        assert env.scene.read_plan.site_names["robot"] == SITES
        env.seed(3)
        env.init_state()
        generator = torch.Generator(device=env.device).manual_seed(0)
        zeros = torch.zeros((NUM_ENVS, 1), dtype=torch.float32, device=env.device)
        for _ in range(4):  # warmup + capture
            env.step(zeros)
        graph = env.autoreset_graph
        assert graph is not None and graph.captured
        carrier = env.scene["robot"].data.site_pos_w

        done_rows = 0
        for _ in range(30):
            state = env.step(torch.randn((NUM_ENVS, 1), generator=generator, device=env.device))
            done_rows += int((state.terminated | state.truncated).sum())
        assert graph.replays >= 30
        assert done_rows > 0, "the captured reset was not exercised"
        assert env.poll_finite_validation(force=True)
        # Replays wrote the same carrier the Manager terms read.
        assert env.scene["robot"].data.site_pos_w is carrier
        assert_env_site_state(env, model)
    finally:
        env.close()
