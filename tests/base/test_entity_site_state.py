"""``EntityData.site_*_w`` on the CPU MuJoCo backend (#2673).

Owning bodies are tracked through the public ``track_*`` sensors, site frames
come from ``SimBackend.get_ray_site_frames``, and the phase packet transfers
link state to each site origin. Raw CPU MuJoCo is the reference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np
import pytest
import torch
from unisim.backend.base import SimBackend
from unisim.backend.mujoco.backend import MuJoCoBackend
from unisim.dr.types import FixedVariantLayout, FixedVariantPlan, ModelSourceDescriptor
from unisim.scene.entities import EntityVariantBinding, SceneEntitySpec

import unilab.envs.manager_based_rl_env as manager_env_module
from unilab.base.backend_factory import create_backend
from unilab.base.entity import EntityCfg, EntityScene, SceneTensorReadSpec
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, make_manager_based_rl_env, mdp
from unilab.managers import ObservationGroupCfg, ObservationTermCfg

from .site_state_reference import (
    FIELDS,
    MODEL_FILE,
    NUM_ENVS,
    PARITY_ATOL,
    SITES,
    STATIC_SITES,
    assert_env_site_state,
    assert_site_state_matches,
    random_state,
    reference_site_state,
    site_env_cfg,
    site_state,
)

pytest.importorskip("mujoco", reason="mujoco is not installed")
pytest.importorskip(
    "unisim.backend.mujoco.backend",
    reason="unisim-core MuJoCo adapter (mjbatch build) not available",
)


def _scene_cfg(site_names: tuple[str, ...] | None) -> SceneCfg:
    # Only the root body is declared: site owning bodies must be tracked on
    # their own, without widening the entity's body namespace.
    return SceneCfg(
        model_file=str(MODEL_FILE),
        entities={
            "robot": EntityCfg(root_body_name="base", body_names=("base",), site_names=site_names)
        },
    )


def _make_scene(
    site_names: tuple[str, ...] | None, *, tracked_body_names: tuple[str, ...] | None = None
) -> tuple[MuJoCoBackend, EntityScene]:
    scene_cfg = _scene_cfg(site_names)
    backend = MuJoCoBackend(
        scene_cfg,
        num_envs=NUM_ENVS,
        sim_dt=0.01,
        base_name="base",
        add_body_sensors=True,
        tracked_body_names=tracked_body_names,
    )
    backend.materialize()
    return backend, EntityScene.from_scene_cfg(scene_cfg, backend)


def _write_state(backend: SimBackend, qpos: np.ndarray, qvel: np.ndarray) -> None:
    backend.set_state_tensor(
        torch.arange(qpos.shape[0], dtype=torch.int64),
        torch.as_tensor(qpos, dtype=torch.float32),
        torch.as_tensor(qvel, dtype=torch.float32),
    )


def _site_plan(scene: EntityScene, sites: tuple[str, ...] = SITES) -> Any:
    return scene.compile_tensor_reads(
        "cpu", (SceneTensorReadSpec(entity="robot", site_names=sites),)
    )


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MODEL_FILE))


@pytest.fixture(scope="module")
def state(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    return random_state(model, NUM_ENVS, seed=11)


@pytest.fixture
def robot(model: mujoco.MjModel, state: tuple[np.ndarray, np.ndarray]) -> tuple[Any, Any]:
    backend, scene = _make_scene(SITES)
    try:
        yield backend, scene
    finally:
        backend.close()


def test_site_state_matches_mujoco_kinematics_and_object_velocity(
    robot: tuple[Any, Any], model: mujoco.MjModel, state: tuple[np.ndarray, np.ndarray]
) -> None:
    backend, scene = robot
    qpos, qvel = state
    plan = _site_plan(scene)
    _write_state(backend, qpos, qvel)
    plan.refresh()

    assert scene["robot"].body_names == ("base",)
    frames = scene["robot"].data.site_frames("cpu")
    assert frames.site_names == SITES
    assert frames.body_names == ("link2", "world", "base", "link1", "world")
    assert frames.static.tolist() == [False, True, False, False, True]
    assert plan.site_names["robot"] == SITES
    assert_site_state_matches(
        site_state(scene["robot"].data),
        reference_site_state(model, qpos, qvel, SITES),
        atol=PARITY_ATOL,
        sites=SITES,
    )


def test_site_state_tracks_state_updates_in_stable_carriers(
    robot: tuple[Any, Any], model: mujoco.MjModel, state: tuple[np.ndarray, np.ndarray]
) -> None:
    backend, scene = robot
    plan = _site_plan(scene)
    _write_state(backend, *state)
    plan.refresh()
    carrier = scene["robot"].data.site_pos_w

    moved = random_state(model, NUM_ENVS, seed=23)
    _write_state(backend, *moved)
    plan.refresh()
    assert scene["robot"].data.site_pos_w is carrier
    assert_site_state_matches(
        site_state(scene["robot"].data),
        reference_site_state(model, *moved, SITES),
        atol=PARITY_ATOL,
        sites=SITES,
    )

    plan.invalidate()
    with pytest.raises(RuntimeError, match="refreshed scene tensor read phase"):
        _ = scene["robot"].data.site_lin_vel_w
    plan.refresh()
    assert_site_state_matches(
        site_state(scene["robot"].data),
        reference_site_state(model, *moved, SITES),
        atol=PARITY_ATOL,
        sites=SITES,
    )


def test_plan_site_tensor_view_selects_the_compiled_order(
    robot: tuple[Any, Any], state: tuple[np.ndarray, np.ndarray]
) -> None:
    backend, scene = robot
    plan = _site_plan(scene)
    _write_state(backend, *state)
    plan.refresh()
    data = scene["robot"].data

    full = plan.site_tensor_view("robot")
    assert full.site_names == SITES
    for field in FIELDS:
        assert getattr(full, field) is getattr(data, f"site_{field}")

    subset = plan.site_tensor_view(scene["robot"], ("elbow", "tip"))
    assert subset.site_names == ("elbow", "tip")
    torch.testing.assert_close(subset.pos_w, data.site_pos_w[:, [3, 0]])
    torch.testing.assert_close(subset.ang_vel_w, data.site_ang_vel_w[:, [3, 0]])

    with pytest.raises(ValueError, match=r"sites \['nope'\] were not compiled"):
        plan.site_tensor_view("robot", ("palm", "nope"))
    with pytest.raises(TypeError, match="sequence of strings"):
        plan.site_tensor_view("robot", "tip")
    with pytest.raises(ValueError, match="unique"):
        plan.site_tensor_view("robot", ("tip", "tip"))


def test_static_sites_need_no_tracked_owning_body(
    model: mujoco.MjModel, state: tuple[np.ndarray, np.ndarray]
) -> None:
    backend, scene = _make_scene(STATIC_SITES, tracked_body_names=("base",))
    try:
        plan = _site_plan(scene, STATIC_SITES)
        _write_state(backend, *state)
        plan.refresh()
        assert scene["robot"].data.site_frames("cpu").static.tolist() == [True, True]
        assert_site_state_matches(
            site_state(scene["robot"].data),
            reference_site_state(model, *state, STATIC_SITES),
            atol=PARITY_ATOL,
            sites=STATIC_SITES,
        )
        view = plan.site_tensor_view("robot")
        assert view.lin_vel_w.count_nonzero() == 0
        assert view.ang_vel_w.count_nonzero() == 0
    finally:
        backend.close()


@pytest.mark.parametrize("site_names", [None, ()])
def test_entity_without_sites_returns_empty_tensors(site_names: tuple[str, ...] | None) -> None:
    backend, scene = _make_scene(site_names)
    try:
        data = scene["robot"].data
        assert data.site_pos_w.shape == (NUM_ENVS, 0, 3)
        assert data.site_quat_w.shape == (NUM_ENVS, 0, 4)
        assert data.site_lin_vel_w.shape == (NUM_ENVS, 0, 3)
        assert data.site_ang_vel_w.shape == (NUM_ENVS, 0, 3)
        assert data.site_frames("cpu").site_names == ()

        plan = scene.compile_tensor_reads("cpu", (SceneTensorReadSpec(entity="robot"),))
        plan.refresh()
        assert dict(plan.site_names) == {}
        view = plan.site_tensor_view("robot")
        assert view.site_names == ()
        assert view.pos_w.shape == (NUM_ENVS, 0, 3)
        assert view.quat_w.shape == (NUM_ENVS, 0, 4)
    finally:
        backend.close()


def test_site_state_probes_cold_then_requires_a_refreshed_read_phase(
    robot: tuple[Any, Any],
) -> None:
    _backend, scene = robot
    data = scene["robot"].data
    # Manager construction probes term shapes before any plan exists; the cold
    # carrier is zero-valued but already has the published shape.
    cold = data.site_pos_w
    assert cold.shape == (NUM_ENVS, len(SITES), 3)
    assert cold.count_nonzero() == 0
    assert data.site_quat_w.shape == (NUM_ENVS, len(SITES), 4)

    plan = _site_plan(scene)
    with pytest.raises(RuntimeError, match="refreshed scene tensor read phase"):
        _ = data.site_quat_w
    plan.refresh()
    assert data.site_pos_w is cold
    assert cold.count_nonzero() > 0
    plan.invalidate()
    with pytest.raises(RuntimeError, match="refreshed scene tensor read phase"):
        _ = data.site_ang_vel_w


def test_untracked_site_owning_body_fails_closed_at_compile() -> None:
    backend, scene = _make_scene(("tip", "palm"), tracked_body_names=("base",))
    try:
        with pytest.raises(NotImplementedError, match=r"owning bodies \['link2'\] are not tracked"):
            _site_plan(scene, ("tip", "palm"))
    finally:
        backend.close()


def test_site_request_must_be_declared_on_the_entity(robot: tuple[Any, Any]) -> None:
    _backend, scene = robot
    with pytest.raises(ValueError, match=r"sites \['nope'\] are not declared"):
        _site_plan(scene, ("nope",))


@pytest.mark.parametrize(
    ("site_names", "error"),
    [
        (("tip", "tip"), "unique"),
        (("tip", ""), "non-empty strings"),
        ("tip", "sequence of strings"),
    ],
)
def test_site_read_spec_validates_names(site_names: Any, error: str) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        SceneTensorReadSpec(entity="robot", site_names=site_names)


class _NoSiteFramesBackend:
    """Public-backend proxy that withholds the optional site-frame capability."""

    def __init__(self, backend: SimBackend) -> None:
        self._wrapped = backend

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)

    def get_ray_site_frames(self, site_names: tuple[str, ...]) -> tuple[Any, ...]:
        raise NotImplementedError(f"{self.backend_type} does not expose ray site frames")


def test_backend_without_site_frames_fails_closed_on_access(robot: tuple[Any, Any]) -> None:
    backend, _scene = robot
    scene = EntityScene.from_scene_cfg(_scene_cfg(SITES), _proxy(backend))
    data = scene["robot"].data
    with pytest.raises(NotImplementedError, match="does not expose ray site frames"):
        _ = data.site_frames("cpu")
    with pytest.raises(NotImplementedError, match="capability 'site frames' is unavailable"):
        _ = data.site_pos_w
    with pytest.raises(NotImplementedError, match="capability 'site frames' is unavailable"):
        scene.compile_tensor_reads("cpu", (SceneTensorReadSpec(entity="robot", site_names=SITES),))


def _proxy(backend: SimBackend) -> SimBackend:
    return cast(SimBackend, _NoSiteFramesBackend(backend))


def test_declared_sites_track_only_their_dynamic_parent_bodies(tmp_path: Path) -> None:
    cfg = site_env_cfg()
    assert cfg.scene is not None
    model_file = tmp_path / "site_frames_with_unused_body.xml"
    model_file.write_text(
        MODEL_FILE.read_text().replace(
            "  </worldbody>", '    <body name="unused"/>\n  </worldbody>'
        )
    )
    cfg.scene.model_file = str(model_file)

    assert manager_env_module._resolve_backend_entity_contract(cfg)[2] == (
        "base",
        "link2",
        "link1",
    )
    cfg.scene.tracked_body_names = ("base", "link2")
    assert manager_env_module._resolve_backend_entity_contract(cfg)[2] == ("base", "link2")


def test_declared_sites_fall_back_when_authored_model_is_unavailable(tmp_path: Path) -> None:
    cfg = site_env_cfg()
    assert cfg.scene is not None
    cfg.scene.model_file = str(tmp_path / "missing.xml")

    assert manager_env_module._resolve_backend_entity_contract(cfg)[2] is None


@pytest.mark.parametrize(
    ("site_name", "authored", "changed"),
    [
        (
            "marker",
            '<site name="marker" pos="0.3 -0.2 0.5"',
            '<site name="marker" pos="0.9 0.4 0.1"',
        ),
        (
            "tip",
            '<site name="tip" pos="0.02 -0.03 0.2"',
            '<site name="tip" pos="-0.04 0.05 0.1"',
        ),
    ],
    ids=("static", "dynamic"),
)
def test_fixed_variant_site_frame_mismatch_fails_closed(
    tmp_path: Path, site_name: str, authored: str, changed: str
) -> None:
    source = MODEL_FILE.read_text()
    canonical = tmp_path / "v0.xml"
    variant = tmp_path / "v1.xml"
    canonical.write_text(source)
    variant.write_text(source.replace(authored, changed).replace('mass="2"', 'mass="3"'))
    scene_cfg = _scene_cfg(SITES)
    scene_cfg.model_file = str(canonical)
    scene_cfg.fixed_variant_plan = FixedVariantPlan(
        assignment=np.array([0, 0, 1, 1], dtype=np.int32),
        variants=(
            ModelSourceDescriptor(str(canonical)),
            ModelSourceDescriptor(str(variant)),
        ),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )

    with pytest.raises(ValueError, match=rf"variant 1 .*site '{site_name}'.*site_pos"):
        create_backend(
            "mujoco",
            scene_cfg,
            NUM_ENVS,
            0.01,
            body_state_required=True,
            tracked_body_names=None,
        )


def test_entity_variant_dynamic_site_mismatch_fails_closed(tmp_path: Path) -> None:
    source = MODEL_FILE.read_text()
    canonical = tmp_path / "v0.xml"
    variant = tmp_path / "v1.xml"
    canonical.write_text(source)
    variant.write_text(
        source.replace(
            '<site name="tip" pos="0.02 -0.03 0.2"',
            '<site name="tip" pos="-0.04 0.05 0.1"',
        )
    )
    plan = FixedVariantPlan(
        assignment=np.array([0, 0, 1, 1], dtype=np.int32),
        variants=(
            ModelSourceDescriptor(str(canonical)),
            ModelSourceDescriptor(str(variant)),
        ),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )
    scene_cfg = SceneCfg(
        entity_assets=(SceneEntitySpec("robot", ModelSourceDescriptor(str(canonical))),),
        entity_variant=EntityVariantBinding("robot", plan),
        entities={
            "robot": EntityCfg(
                root_body_name="robot/base",
                physical_entity="robot",
                site_names=("robot/tip",),
            )
        },
    )

    with pytest.raises(ValueError, match=r"variant 1 .*site 'tip'.*site_pos"):
        create_backend(
            "mujoco",
            scene_cfg,
            NUM_ENVS,
            0.01,
            body_state_required=True,
            tracked_body_names=None,
        )


def test_manager_env_publishes_site_state_through_the_read_phase(model: mujoco.MjModel) -> None:
    env = make_manager_based_rl_env(site_env_cfg(), num_envs=NUM_ENVS, backend_type="mujoco")
    try:
        assert env.scene.read_plan is not None
        assert env.scene.read_plan.site_names["robot"] == SITES
        state = env.init_state()
        assert state.obs["obs"].shape == (NUM_ENVS, 3)
        reference = assert_env_site_state(env, model)
        torch.testing.assert_close(
            state.obs["obs"],
            torch.as_tensor(reference["pos_w"][:, 0], dtype=torch.float32, device=env.device),
            atol=PARITY_ATOL,
            rtol=0.0,
        )

        stepped = env.step(torch.zeros((NUM_ENVS, 1), dtype=torch.float32, device=env.device))
        reference = assert_env_site_state(env, model)
        torch.testing.assert_close(
            stepped.obs["obs"],
            torch.as_tensor(reference["pos_w"][:, 0], dtype=torch.float32, device=env.device),
            atol=PARITY_ATOL,
            rtol=0.0,
        )

        obs, _ = env.reset()
        reference = assert_env_site_state(env, model)
        torch.testing.assert_close(
            obs["obs"],
            torch.as_tensor(reference["pos_w"][:, 0], dtype=torch.float32, device=env.device),
            atol=PARITY_ATOL,
            rtol=0.0,
        )
    finally:
        env.close()


def test_manager_env_without_site_frames_keeps_scene_construction() -> None:
    cfg = site_env_cfg()
    # Terms that never read sites keep working; only site reads fail closed.
    cfg.observations = {
        "actor": ObservationGroupCfg(terms={"joint": ObservationTermCfg(func=mdp.joint_pos_rel)})
    }
    scene_cfg = cfg.scene
    assert scene_cfg is not None
    backend = MuJoCoBackend(
        scene_cfg, num_envs=NUM_ENVS, sim_dt=0.01, base_name="base", add_body_sensors=True
    )
    env = ManagerBasedRlEnv(cfg, _proxy(backend), NUM_ENVS)
    try:
        state = env.init_state()
        assert state.obs["obs"].shape == (NUM_ENVS, 2)
        assert env.scene.read_plan is not None
        assert dict(env.scene.read_plan.site_names) == {}
        with pytest.raises(NotImplementedError, match="capability 'site frames' is unavailable"):
            _ = env.scene["robot"].data.site_pos_w
    finally:
        env.close()
        backend.close()


def test_manager_env_site_term_fails_closed_without_site_frames() -> None:
    cfg = site_env_cfg()
    scene_cfg = cfg.scene
    assert scene_cfg is not None
    backend = MuJoCoBackend(
        scene_cfg, num_envs=NUM_ENVS, sim_dt=0.01, base_name="base", add_body_sensors=True
    )
    env = ManagerBasedRlEnv(cfg, _proxy(backend), NUM_ENVS)
    try:
        with pytest.raises(NotImplementedError, match="capability 'site frames' is unavailable"):
            env.init_state()
    finally:
        env.close()
        backend.close()
