"""Focused tests for the batch camera image observation term."""

from __future__ import annotations

import importlib
import importlib.abc
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from unisim import GeomType, RenderSceneDescription
from unisim.errors import BackendError, OptionalDependencyError, UnsupportedCapabilityError
from unisim.perception import CameraSpec, RendererCapabilities, RenderTensorResult
from unisim.perception.fake_render import FakeBatchRenderer

from unilab.envs.mdp import CameraImage
from unilab.envs.mdp.camera_observation import _create_batch_renderer
from unilab.managers.manager_base import ManagerTermBaseCfg

_IDENTITY = [1.0, 0.0, 0.0, 0.0]
_NUM_ENVS = 2
_WIDTH = 4
_HEIGHT = 3
_RED = (1.0, 0.0, 0.0)
_BLUE = (0.0, 0.0, 1.0)
_TENSOR_PROFILE = RendererCapabilities(
    supports_dynamic_bodies=True,
    supports_primitives=True,
    supports_meshes=True,
    supports_plane=True,
    supports_camera_filter=True,
    supports_rebuild=True,
    supports_tensor_pose_sync=True,
    supports_tensor_render=True,
    supports_device_output=True,
    torch_devices=("cpu",),
    stream_event_ownership="caller",
)


def _slab_scene(*, alpha: float = 1.0, static: bool = False) -> RenderSceneDescription:
    """A wide thin slab over an infinite blue ground, optionally all static."""
    return RenderSceneDescription(
        body_names=() if static else ("slab",),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.1]]),
        geom_local_pos=np.zeros((2, 3)),
        geom_local_quat=np.tile(_IDENTITY, (2, 1)),
        geom_body_ids=np.array([-1, -1 if static else 0], dtype=np.intp),
        geom_colors=np.array([(0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 0.0, alpha)], dtype=np.float32),
        geom_names=("ground", "slab"),
        body_parent_ids=None if static else np.array([-1], dtype=np.intp),
    )


class _ReadPlan:
    """Packed read plan double exposing one entity-local pose view."""

    def __init__(self, pos: torch.Tensor, quat: torch.Tensor):
        self.ready = True
        self.pos_w = pos
        self.quat_w = quat
        self.requests: list[tuple[str, tuple[str, ...]]] = []

    def ray_pose_view(self, entity_name: str, body_names) -> Any:
        self.requests.append((entity_name, tuple(body_names)))
        return SimpleNamespace(pos_w=self.pos_w, quat_w=self.quat_w)


def _pose() -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.zeros((_NUM_ENVS, 1, 3), dtype=torch.float32)
    quat = torch.zeros((_NUM_ENVS, 1, 4), dtype=torch.float32)
    quat[..., 0] = 1.0
    return pos, quat


class _Backend:
    """Backend double exposing only the public render projection."""

    backend_type = "fake-render-backend"

    def __init__(self, scene: RenderSceneDescription, *, camera: str = "top"):
        self.scene = scene
        self.camera = camera
        self.camera_requests: list[tuple[tuple[str, ...], int, int, float]] = []
        self.scene_requests: list[str] = []

    def get_render_scene_description(self, *, textures: str = "reject") -> RenderSceneDescription:
        self.scene_requests.append(textures)
        return self.scene

    def get_render_cameras(self, camera_names, *, width: int, height: int, far: float = 50.0):
        names = tuple(camera_names)
        if names != (self.camera,):
            raise KeyError(f"camera {names} is not a camera of the model")
        self.camera_requests.append((names, width, height, far))
        return (
            CameraSpec(
                name=self.camera,
                width=width,
                height=height,
                fov_y=90.0,
                offset_pos=np.array([0.0, 0.0, 2.0]),
                offset_quat=np.array(_IDENTITY),
                far=far,
            ),
        )

    def get_body_ids(self, body_names) -> np.ndarray:
        names = tuple(self.scene.body_names)
        return np.asarray([names.index(name) for name in body_names], dtype=np.int64)


class _EnvWithoutProjection(_Backend):
    def get_render_cameras(self, camera_names, **kwargs):
        raise NotImplementedError(f"{self.backend_type} does not expose render cameras")


class _Env:
    num_envs = _NUM_ENVS
    device = torch.device("cpu")

    def __init__(
        self,
        backend: _Backend | None = None,
        read_plan: Any = None,
        *,
        zero_origins: bool = False,
    ):
        self.backend = backend if backend is not None else _Backend(_slab_scene())
        self.origins = torch.zeros((_NUM_ENVS, 3), dtype=torch.float32)
        if not zero_origins:
            self.origins[:, 1] = torch.tensor([0.0, 3.0])
        self.scene = SimpleNamespace(
            read_plan=read_plan,
            entities={"slab": SimpleNamespace(body_names=("slab",))},
            env_origins=lambda device: self.origins.to(device),
        )


class _SpyRenderer:
    """Renderer double recording the lifecycle the term drives."""

    renderer_type = "spy"

    def __init__(
        self,
        *,
        num_envs: int = _NUM_ENVS,
        num_cameras: int = 1,
        width: int = _WIDTH,
        height: int = _HEIGHT,
        capabilities: RendererCapabilities = _TENSOR_PROFILE,
        materialize_error: Exception | None = None,
    ) -> None:
        self._num_envs = num_envs
        self._num_cameras = num_cameras
        self._width = width
        self._height = height
        self._capabilities = capabilities
        self._materialize_error = materialize_error
        self.materialized: list[Any] = []
        self.layouts: list[tuple[str, ...]] = []
        self.cameras: list[tuple[CameraSpec, ...]] = []
        self.poses: list[Any] = []
        self.renders: list[tuple[Any, Any]] = []
        self.closed = 0

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def num_cameras(self) -> int:
        return self._num_cameras

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def get_render_capabilities(self) -> RendererCapabilities:
        return self._capabilities

    def materialize(self, scene: Any) -> None:
        self.materialized.append(scene)
        if self._materialize_error is not None:
            raise self._materialize_error

    def bind_pose_layout(self, body_names) -> None:
        self.layouts.append(tuple(body_names))

    def bind_cameras(self, cameras) -> None:
        self.cameras.append(tuple(cameras))

    def update_pose_tensor(self, pose: Any) -> None:
        self.poses.append(pose)

    def render_tensor(self, env_origins=None, env_ids=None) -> RenderTensorResult:
        self.renders.append((env_origins, env_ids))
        # RGB is constant; depth mirrors the slab height of each row.
        heights = self.poses[-1].pos_w[:, 0, 2] if self.poses else torch.zeros(self._num_envs)
        rgbd = torch.zeros(
            (self._num_envs, self._num_cameras, self._height, self._width, 4),
            dtype=torch.float16,
        )
        rgbd[..., :3] = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float16)
        rgbd[..., 3] = (2.0 - heights).to(torch.float16).reshape(-1, 1, 1, 1)
        return RenderTensorResult(rgbd=rgbd)

    def close(self) -> None:
        self.closed += 1


def _make(env: _Env, **params: Any) -> tuple[CameraImage, dict[str, Any]]:
    values: dict[str, Any] = {
        "camera": "top",
        "renderer": "fake",
        "width": _WIDTH,
        "height": _HEIGHT,
    }
    values.update(params)
    return CameraImage(ManagerTermBaseCfg(func=CameraImage, params=values), env), values


def _render(term: CameraImage, values: dict[str, Any]) -> torch.Tensor:
    """Call the term the way the ObservationManager does."""
    return term(term._env, **values)


def _require_missing_package(name: str) -> None:
    try:
        importlib.import_module(name)
    except ImportError:
        return
    pytest.skip(f"{name} is installed; this test covers the missing-plugin path")


def _pixels(flat: torch.Tensor, channels: int = 3) -> torch.Tensor:
    return flat.reshape(_NUM_ENVS, _HEIGHT, _WIDTH, channels)


# --------------------------------------------------------------------------
# Declaration
# --------------------------------------------------------------------------


def test_camera_image_declares_flat_image_layout_and_defaults() -> None:
    term = CameraImage(ManagerTermBaseCfg(func=CameraImage, params={"camera": "top"}), _Env())

    assert term.camera == "top"
    assert (term.width, term.height) == (64, 64)
    assert term.depth is False
    assert term.far == 50.0
    assert term.textures == "reject"
    assert term.renderer == "uniraster"
    assert term.renderer_options == {}
    assert term.reset_render_max_envs is None
    assert term.image_shape == (3, 64, 64)
    assert term.observation_width == 64 * 64 * 3
    assert CameraImage.reads_full_scene_pose is True


@pytest.mark.parametrize(
    "params",
    [
        {"camera": None},
        {"camera": ""},
        {"camera": 7},
        {"width": 0},
        {"width": 2.5},
        {"height": -1},
        {"depth": 1},
        {"far": 0.0},
        {"far": "far"},
        {"textures": "ignore"},
        {"textures": None},
        {"renderer": ""},
        {"renderer": None},
        {"renderer_options": []},
        {"renderer_options": {"num_envs": 4}},
        {"renderer_options": {"width": 8}},
        {"reset_render_max_envs": 0},
        {"reset_render_max_envs": -1},
        {"reset_render_max_envs": 2.5},
        {"reset_render_max_envs": True},
        {"depht": True},
    ],
)
def test_camera_image_rejects_invalid_parameters(params: dict[str, Any]) -> None:
    values: dict[str, Any] = {"camera": "top"}
    values.update(params)

    with pytest.raises((TypeError, ValueError)):
        CameraImage(ManagerTermBaseCfg(func=CameraImage, params=values), _Env())


# --------------------------------------------------------------------------
# Reference renderer (the real FakeBatchRenderer)
# --------------------------------------------------------------------------


def test_camera_image_binds_the_reference_renderer_without_importing_plugins() -> None:
    class _Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "uniraster" or fullname.startswith("uniraster."):
                raise AssertionError(f"renderer plugin was imported: {fullname}")
            return None

    backend = _Backend(_slab_scene())
    env = _Env(backend, _ReadPlan(*_pose()))
    sys.meta_path.insert(0, _Blocker())
    try:
        term, values = _make(env)
        term.bind_read_phase()
    finally:
        del sys.meta_path[0]

    assert isinstance(term._renderer, FakeBatchRenderer)
    assert backend.camera_requests == [(("top",), _WIDTH, _HEIGHT, 50.0)]
    flat = _render(term, values)

    assert isinstance(flat, torch.Tensor)
    assert flat.shape == (_NUM_ENVS, _HEIGHT * _WIDTH * 3)
    assert flat.dtype == torch.float32
    assert flat.device == torch.device("cpu")
    assert flat.is_contiguous()
    # The slab top hangs 1.9 metres below the camera and fills every pixel.
    torch.testing.assert_close(
        _pixels(flat), torch.tensor(_RED).expand(_NUM_ENVS, _HEIGHT, _WIDTH, 3)
    )
    term.close()


def test_camera_image_publishes_row_major_rgb_and_renders_at_env_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _Backend(_slab_scene())
    read_plan = _ReadPlan(*_pose())
    env = _Env(backend, read_plan)
    term, values = _make(env)
    renders: list[tuple[Any, Any]] = []
    original = FakeBatchRenderer.render_tensor

    def record(self, env_origins=None, env_ids=None):
        renders.append((env_origins, env_ids))
        return original(self, env_origins, env_ids)

    monkeypatch.setattr(FakeBatchRenderer, "render_tensor", record)
    term.bind_read_phase()
    # Shift the slab so that only the right half of the view (x > 0) sees it.
    read_plan.pos_w[..., 0] = 5.0
    image = _pixels(_render(term, values))

    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0
    torch.testing.assert_close(
        image[:, :, :2], torch.tensor(_BLUE).expand(_NUM_ENVS, _HEIGHT, 2, 3)
    )
    torch.testing.assert_close(image[:, :, 2:], torch.tensor(_RED).expand(_NUM_ENVS, _HEIGHT, 2, 3))
    # Every read renders the whole batch at the environment origins.
    assert len(renders) == 1
    assert renders[0][1] is None
    torch.testing.assert_close(renders[0][0], env.origins)
    assert renders[0][0].dtype == torch.float32 and renders[0][0].is_contiguous()
    term.close()


def test_camera_image_appends_depth_in_metres_as_last_channel() -> None:
    backend = _Backend(_slab_scene())
    env = _Env(backend, _ReadPlan(*_pose()), zero_origins=True)
    term, values = _make(env, depth=True)

    assert term.image_shape == (4, _HEIGHT, _WIDTH)
    assert term.observation_width == 4 * _HEIGHT * _WIDTH
    term.bind_read_phase()
    image = _pixels(_render(term, values), channels=4)

    torch.testing.assert_close(
        image[..., :3], torch.tensor(_RED).expand(_NUM_ENVS, _HEIGHT, _WIDTH, 3)
    )
    torch.testing.assert_close(
        image[..., 3], torch.full((_NUM_ENVS, _HEIGHT, _WIDTH), 1.9), atol=2e-3, rtol=0.0
    )
    term.close()


def test_camera_image_forwards_far_to_the_camera_projection() -> None:
    backend = _Backend(_slab_scene())
    term, _ = _make(_Env(backend, _ReadPlan(*_pose())), far=2.5)
    term.bind_read_phase()

    assert backend.camera_requests == [(("top",), _WIDTH, _HEIGHT, 2.5)]
    term.close()


@pytest.mark.parametrize("textures", ["reject", "base_color"])
def test_camera_image_forwards_textures_to_the_scene_projection(textures: str) -> None:
    backend = _Backend(_slab_scene())
    term, _ = _make(_Env(backend, _ReadPlan(*_pose())), textures=textures)
    term.bind_read_phase()

    assert backend.scene_requests == [textures]
    term.close()


def test_camera_image_projects_the_scene_once_at_binding() -> None:
    backend = _Backend(_slab_scene())
    env = _Env(backend, _ReadPlan(*_pose()))
    term, values = _make(env)
    term.bind_read_phase()
    for _ in range(3):
        _render(term, values)

    # The visual scene is cold-path work; reads only refresh poses.
    assert backend.scene_requests == ["reject"]
    term.close()


def test_camera_image_refreshes_poses_from_the_read_plan_on_every_read() -> None:
    read_plan = _ReadPlan(*_pose())
    env = _Env(_Backend(_slab_scene()), read_plan, zero_origins=True)
    term, values = _make(env, depth=True)
    term.bind_read_phase()

    first = _render(term, values)
    before = _pixels(first, channels=4).clone()
    # One step lifts the slab of environment 0 and moves environment 1's out of view.
    read_plan.pos_w[0, 0, 2] = 1.0
    read_plan.pos_w[1, 0, 0] = 7.0
    after = _pixels(_render(term, values), channels=4)

    assert read_plan.requests == [("slab", ("slab",)), ("slab", ("slab",))]
    torch.testing.assert_close(
        before[..., 3], torch.full((_NUM_ENVS, _HEIGHT, _WIDTH), 1.9), atol=2e-3, rtol=0.0
    )
    torch.testing.assert_close(
        after[0, ..., 3], torch.full((_HEIGHT, _WIDTH), 0.9), atol=2e-3, rtol=0.0
    )
    torch.testing.assert_close(
        after[1, ..., 3], torch.full((_HEIGHT, _WIDTH), 2.0), atol=2e-3, rtol=0.0
    )
    torch.testing.assert_close(after[1, ..., :3], torch.tensor(_BLUE).expand(_HEIGHT, _WIDTH, 3))
    # The carrier is term-owned and every read overwrites it in place.
    assert _render(term, values).data_ptr() == first.data_ptr()
    term.close()


def test_camera_image_renders_a_static_scene_without_pose_reads() -> None:
    env = _Env(_Backend(_slab_scene(static=True)), None, zero_origins=True)
    term, values = _make(env, depth=True)

    term.bind_read_phase()
    image = _pixels(_render(term, values), channels=4)

    torch.testing.assert_close(
        image[..., 3], torch.full((_NUM_ENVS, _HEIGHT, _WIDTH), 1.9), atol=2e-3, rtol=0.0
    )
    term.close()


def test_camera_image_closes_the_reference_renderer_when_materialize_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = 0
    original = FakeBatchRenderer.close

    def close(self) -> None:
        nonlocal closed
        closed += 1
        original(self)

    monkeypatch.setattr(FakeBatchRenderer, "close", close)
    env = _Env(_Backend(_slab_scene(alpha=0.4)), _ReadPlan(*_pose()))
    term, _ = _make(env)

    with pytest.raises(UnsupportedCapabilityError, match="transparency"):
        term.bind_read_phase()

    assert closed == 1
    assert term._renderer is None
    assert not term._bound


# --------------------------------------------------------------------------
# Renderer lifecycle (spy)
# --------------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _SpyRenderer:
    renderer = _SpyRenderer()
    monkeypatch.setattr(
        "unilab.envs.mdp.camera_observation._create_batch_renderer",
        lambda name, **options: renderer,
    )
    return renderer


def test_camera_image_drives_the_renderer_lifecycle_and_copies_the_result(spy) -> None:
    backend = _Backend(_slab_scene())
    read_plan = _ReadPlan(*_pose())
    read_plan.pos_w[0, 0, 2] = 1.0
    env = _Env(backend, read_plan)
    term, values = _make(env, depth=True)
    term.bind_read_phase()

    flat = _render(term, values)

    assert spy.materialized == [backend.scene]
    assert spy.layouts == [("slab",)]
    assert [camera.name for camera in spy.cameras[0]] == ["top"]
    assert (spy.cameras[0][0].width, spy.cameras[0][0].height) == (_WIDTH, _HEIGHT)
    assert spy.poses[-1].body_names == ("slab",)
    assert [pose.pos_w[0, 0, 2].item() for pose in spy.poses] == [1.0]
    assert spy.renders == [(env.origins, None)]
    image = _pixels(flat, channels=4)
    torch.testing.assert_close(
        image[..., :3], torch.tensor([0.25, 0.5, 0.75]).expand(_NUM_ENVS, _HEIGHT, _WIDTH, 3)
    )
    torch.testing.assert_close(image[0, ..., 3], torch.ones((_HEIGHT, _WIDTH)))
    torch.testing.assert_close(image[1, ..., 3], torch.full((_HEIGHT, _WIDTH), 2.0))
    term.close()


def test_camera_image_reset_retains_the_bound_renderer_and_close_is_idempotent(spy) -> None:
    term, values = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())))
    term.bind_read_phase()
    first = _render(term, values).clone()

    term.reset(torch.tensor([1], dtype=torch.int64))
    term.reset(None)
    torch.testing.assert_close(_render(term, values), first)

    term.close()
    term.close()
    term.bind_read_phase()

    assert spy.closed == 1
    with pytest.raises(NotImplementedError, match="must bind its read phase"):
        _render(term, values)


# --------------------------------------------------------------------------
# Reset boundary
# --------------------------------------------------------------------------

_ROWS = 4


class _FourEnvs(_Env):
    """Four environments whose origins spread along the second axis."""

    num_envs = _ROWS

    def __init__(self, backend: _Backend, read_plan: Any):
        super().__init__(backend, read_plan)
        self.origins = torch.zeros((_ROWS, 3), dtype=torch.float32)
        self.origins[:, 1] = torch.arange(_ROWS, dtype=torch.float32)


def _pose_four() -> tuple[torch.Tensor, torch.Tensor]:
    pos, quat = _pose()
    return pos.repeat(_ROWS // _NUM_ENVS, 1, 1), quat.repeat(_ROWS // _NUM_ENVS, 1, 1)


def _four_env(heights: list[float] | None = None) -> _FourEnvs:
    """Four environments over the slab scene, optionally with per-row slab heights."""
    read_plan = _ReadPlan(*_pose_four())
    if heights is not None:
        read_plan.pos_w[:, 0, 2] = torch.tensor(heights)
    return _FourEnvs(_Backend(_slab_scene()), read_plan)


def _frames(flat: torch.Tensor, channels: int = 3) -> torch.Tensor:
    return flat.reshape(_ROWS, _HEIGHT, _WIDTH, channels)


def _renderer_factory(monkeypatch: pytest.MonkeyPatch) -> list[_SpyRenderer]:
    """One fresh spy per created renderer, in creation order."""
    created: list[_SpyRenderer] = []

    def factory(name, **options):
        renderer = _SpyRenderer(
            num_envs=options["num_envs"],
            num_cameras=options["num_cameras"],
            width=options["width"],
            height=options["height"],
        )
        created.append(renderer)
        return renderer

    monkeypatch.setattr("unilab.envs.mdp.camera_observation._create_batch_renderer", factory)
    return created


def test_camera_image_reset_boundary_renders_only_the_selected_rows(monkeypatch) -> None:
    read_plan = _ReadPlan(*_pose_four())
    env = _FourEnvs(_Backend(_slab_scene()), read_plan)
    renders: list[int] = []
    original = FakeBatchRenderer.render_tensor

    def record(self, env_origins=None, env_ids=None):
        renders.append(self.num_envs)
        return original(self, env_origins, env_ids)

    monkeypatch.setattr(FakeBatchRenderer, "render_tensor", record)
    term, values = _make(env, reset_render_max_envs=2)
    term.bind_read_phase()

    assert (term._renderer.num_envs, term._reset_renderer.num_envs) == (_ROWS, 2)
    red = torch.tensor(_RED).expand(_ROWS, _HEIGHT, _WIDTH, 3)
    first = _frames(_render(term, values)).clone()
    torch.testing.assert_close(first, red)
    # Rows 1 and 3 move their slab out of view and then reset, in reverse order.
    read_plan.pos_w[[1, 3], 0, 0] = 7.0
    term.reset(torch.tensor([3, 1], dtype=torch.int64))
    at_boundary = _frames(_render(term, values))

    assert renders == [_ROWS, 2]
    blue = torch.tensor(_BLUE).expand(_ROWS, _HEIGHT, _WIDTH, 3)
    torch.testing.assert_close(at_boundary[[0, 2]], red[[0, 2]])
    torch.testing.assert_close(at_boundary[[1, 3]], blue[[1, 3]])
    # The next read is a per-step one and renders every row.
    read_plan.pos_w[2, 0, 0] = 7.0
    per_step = _frames(_render(term, values))

    assert renders == [_ROWS, 2, _ROWS]
    torch.testing.assert_close(per_step[0], red[0])
    torch.testing.assert_close(per_step[[1, 2, 3]], blue[[1, 2, 3]])
    term.close()


@pytest.mark.parametrize(
    "selector",
    [
        torch.tensor([0, 1, 2], dtype=torch.int64),
        None,
        torch.tensor([], dtype=torch.int64),
        slice(0, 1),
    ],
    ids=["more-rows-than-capacity", "full-reset", "empty", "slice"],
)
def test_camera_image_reset_boundary_falls_back_to_the_full_render(monkeypatch, selector) -> None:
    created = _renderer_factory(monkeypatch)
    term, values = _make(_four_env(), reset_render_max_envs=2)
    term.bind_read_phase()
    _render(term, values)

    term.reset(selector)
    _render(term, values)

    assert [len(renderer.renders) for renderer in created] == [2, 0]
    term.close()


def test_camera_image_reset_boundary_needs_a_published_image_first(monkeypatch) -> None:
    created = _renderer_factory(monkeypatch)
    term, values = _make(_four_env(), reset_render_max_envs=2)
    term.bind_read_phase()

    term.reset(torch.tensor([1], dtype=torch.int64))
    _render(term, values)

    assert [len(renderer.renders) for renderer in created] == [1, 0]
    term.close()


def test_camera_image_cuts_the_reset_render_capacity_to_the_env_count(monkeypatch) -> None:
    """An owner's capacity carries over to a play run of fewer envs."""
    created = _renderer_factory(monkeypatch)
    term, values = _make(_four_env(), reset_render_max_envs=128)
    term.bind_read_phase()

    # The second renderer takes every row but one; the declared parameter stays,
    # so the call of the manager passes the term's immutability check.
    assert term.reset_render_max_envs == 128
    assert [renderer.num_envs for renderer in created] == [_ROWS, _ROWS - 1]
    _render(term, values)
    term.close()

    # One environment has no partial reset and gets no second renderer.
    one = CameraImage(
        ManagerTermBaseCfg(
            func=CameraImage, params={"camera": "top", "reset_render_max_envs": 128}
        ),
        SimpleNamespace(num_envs=1, device=torch.device("cpu")),
    )
    assert (one.reset_render_max_envs, one._reset_capacity) == (128, 0)


def test_camera_image_reset_boundary_drives_a_second_renderer_of_the_capacity(monkeypatch) -> None:
    created = _renderer_factory(monkeypatch)
    env = _four_env([0.0, 1.0, 2.0, 3.0])
    term, values = _make(env, depth=True, reset_render_max_envs=3)
    term.bind_read_phase()
    full, reset = created
    first = _frames(_render(term, values), channels=4)[..., 3].clone()

    # The depth channel mirrors the slab height of each row.
    torch.testing.assert_close(
        first,
        torch.tensor([2.0, 1.0, 0.0, -1.0]).reshape(_ROWS, 1, 1).expand(_ROWS, _HEIGHT, _WIDTH),
    )
    # Both renderers bind the same scene, pose layout, and camera.
    assert (full.num_envs, reset.num_envs) == (_ROWS, 3)
    assert reset.materialized == [env.backend.scene]
    assert reset.layouts == [("slab",)]
    assert [camera.name for camera in reset.cameras[0]] == ["top"]
    assert (len(full.renders), len(reset.renders)) == (1, 0)

    # Row 1 resets with its slab lifted to the height of row 3.
    env.scene.read_plan.pos_w[1, 0, 2] = 3.0
    term.reset(torch.tensor([1], dtype=torch.int64))
    at_boundary = _frames(_render(term, values), channels=4)[..., 3]

    assert (len(full.renders), len(reset.renders)) == (1, 1)
    assert reset.renders[0][1] is None
    # The fixed-size renderer takes the row and row-zero padding.
    torch.testing.assert_close(reset.renders[0][0], env.origins[[1, 0, 0]])
    assert reset.poses[-1].body_names == ("slab",)
    torch.testing.assert_close(reset.poses[-1].pos_w[:, 0, 2], torch.tensor([3.0, 0.0, 0.0]))
    torch.testing.assert_close(reset.poses[-1].quat_w[..., 0], torch.ones(3, 1))
    torch.testing.assert_close(at_boundary[1], torch.full((_HEIGHT, _WIDTH), -1.0))
    torch.testing.assert_close(at_boundary[[0, 2, 3]], first[[0, 2, 3]])

    term.close()
    term.close()

    assert [renderer.closed for renderer in created] == [1, 1]


def test_camera_image_forwards_renderer_options_to_every_renderer(monkeypatch) -> None:
    """``renderer_options`` reach the factory of the main and of the reset renderer."""
    calls: list[dict[str, Any]] = []

    def factory(name, **options):
        calls.append({"renderer": name, **options})
        return _SpyRenderer(
            num_envs=options["num_envs"],
            num_cameras=1,
            width=options["width"],
            height=options["height"],
        )

    monkeypatch.setattr("unilab.envs.mdp.camera_observation._create_batch_renderer", factory)
    term, _values = _make(
        _four_env(),
        renderer="uniraster",
        reset_render_max_envs=2,
        renderer_options={"backend": "optix"},
    )
    term.bind_read_phase()

    assert calls == [
        {
            "renderer": "uniraster",
            "num_envs": _ROWS,
            "num_cameras": 1,
            "width": _WIDTH,
            "height": _HEIGHT,
            "backend": "optix",
        },
        {
            "renderer": "uniraster",
            "num_envs": 2,
            "num_cameras": 1,
            "width": _WIDTH,
            "height": _HEIGHT,
            "backend": "optix",
        },
    ]
    term.close()


def test_camera_image_rejects_a_changed_reset_render_capacity(monkeypatch) -> None:
    _renderer_factory(monkeypatch)
    term, values = _make(_four_env(), reset_render_max_envs=2)
    term.bind_read_phase()

    with pytest.raises(ValueError, match="'reset_render_max_envs'"):
        term(term._env, **{**values, "reset_render_max_envs": 3})
    term.close()


def test_camera_image_closes_both_renderers_when_the_reset_renderer_fails(monkeypatch) -> None:
    healthy: list[_SpyRenderer] = []
    broken = _SpyRenderer(
        num_envs=1,
        width=_WIDTH,
        height=_HEIGHT,
        materialize_error=BackendError("materialize exploded"),
    )

    def factory(name, **options):
        if options["num_envs"] == 1:
            return broken
        renderer = _SpyRenderer(
            num_envs=options["num_envs"],
            num_cameras=options["num_cameras"],
            width=options["width"],
            height=options["height"],
        )
        healthy.append(renderer)
        return renderer

    monkeypatch.setattr("unilab.envs.mdp.camera_observation._create_batch_renderer", factory)
    term, _ = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())), reset_render_max_envs=1)

    with pytest.raises(
        (NotImplementedError, BackendError),
        match="CameraImage renderer 'fake' read-phase binding failed",
    ):
        term.bind_read_phase()

    assert broken.closed == 1
    assert [renderer.closed for renderer in healthy] == [1]
    assert term._renderer is None
    assert term._reset_renderer is None
    assert not term._bound


def test_camera_image_requires_a_bound_read_phase() -> None:
    term, values = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())))

    with pytest.raises(NotImplementedError, match="must bind its read phase"):
        _render(term, values)


def test_camera_image_rejects_a_changed_call_parameter(spy) -> None:
    term, values = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())))
    term.bind_read_phase()

    with pytest.raises(ValueError, match="'camera'"):
        term(term._env, **{**values, "camera": "side"})
    term.close()


def test_camera_image_requires_a_refreshed_read_phase(spy) -> None:
    read_plan = _ReadPlan(*_pose())
    env = _Env(_Backend(_slab_scene()), read_plan)
    term, values = _make(env)
    term.bind_read_phase()
    read_plan.ready = False

    with pytest.raises(RuntimeError, match="refreshed packed read phase"):
        _render(term, values)

    env.scene.read_plan = None
    with pytest.raises(RuntimeError, match="refreshed packed read phase"):
        _render(term, values)
    term.close()


@pytest.mark.parametrize(
    "spy_options",
    [
        {"capabilities": RendererCapabilities()},
        {"width": _WIDTH + 1},
        {"materialize_error": BackendError("materialize exploded")},
    ],
    ids=["profile", "shape", "materialize"],
)
def test_camera_image_closes_the_renderer_when_binding_fails(
    monkeypatch: pytest.MonkeyPatch, spy_options: dict[str, Any]
) -> None:
    spy = _SpyRenderer(**spy_options)
    monkeypatch.setattr(
        "unilab.envs.mdp.camera_observation._create_batch_renderer",
        lambda name, **options: spy,
    )
    term, _ = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())))

    with pytest.raises(
        (NotImplementedError, BackendError),
        match="CameraImage renderer 'fake' read-phase binding failed",
    ):
        term.bind_read_phase()

    assert spy.closed == 1
    assert spy.layouts == []
    assert term._renderer is None
    assert not term._bound


# --------------------------------------------------------------------------
# Fail-closed negotiation
# --------------------------------------------------------------------------


def test_camera_image_fails_closed_without_a_read_plan_for_dynamic_bodies() -> None:
    term, _ = _make(_Env(_Backend(_slab_scene()), None))

    with pytest.raises(NotImplementedError, match="requires the Manager packed Torch read plan"):
        term.bind_read_phase()


def test_camera_image_fails_closed_on_an_uncovered_rendered_body() -> None:
    env = _Env(_Backend(_slab_scene()), _ReadPlan(*_pose()))
    env.scene.entities = {}
    term, _ = _make(env)

    with pytest.raises(NotImplementedError, match="Uncovered bodies: \\['slab'\\]"):
        term.bind_read_phase()


def test_camera_image_fails_closed_on_an_unknown_camera() -> None:
    term, _ = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())), camera="side")

    with pytest.raises(KeyError, match="read-phase binding failed") as error:
        term.bind_read_phase()

    assert "is not a camera of the model" in str(error.value)


def test_camera_image_fails_closed_on_a_backend_without_render_projection() -> None:
    env = _Env(_EnvWithoutProjection(_slab_scene()), _ReadPlan(*_pose()))
    term, _ = _make(env)

    with pytest.raises(NotImplementedError, match="does not expose render cameras"):
        term.bind_read_phase()


def test_camera_image_fails_closed_with_an_actionable_error_for_a_missing_plugin() -> None:
    _require_missing_package("uniraster")
    term, _ = _make(_Env(_Backend(_slab_scene()), _ReadPlan(*_pose())), renderer="uniraster")

    with pytest.raises(
        OptionalDependencyError,
        match="CameraImage renderer 'uniraster' read-phase binding failed: batch renderer "
        "'uniraster' requires the optional package 'uniraster'",
    ):
        term.bind_read_phase()


# --------------------------------------------------------------------------
# Renderer seam
# --------------------------------------------------------------------------


def test_renderer_seam_dispatches_the_reference_renderer_through_unisim() -> None:
    renderer = _create_batch_renderer("fake", num_envs=1, num_cameras=1, width=2, height=2)

    assert isinstance(renderer, FakeBatchRenderer)
    with pytest.raises(ValueError, match="unknown UniSim batch renderer"):
        _create_batch_renderer("no-such-renderer", num_envs=1)
    renderer.close()


def test_renderer_seam_dispatches_an_accepted_plugin_through_unisim(monkeypatch) -> None:
    import unisim

    spec = SimpleNamespace(package="accepted_renderer", status="available")
    calls: list[dict[str, Any]] = []
    sentinel = object()
    monkeypatch.setattr(unisim, "batch_renderer_spec", lambda name: spec)
    monkeypatch.setattr(
        unisim,
        "create_batch_renderer",
        lambda name, **options: calls.append({"name": name, **options}) or sentinel,
    )

    renderer = _create_batch_renderer("uniraster", num_envs=3, device="cuda:1")

    assert renderer is sentinel
    assert calls == [{"name": "uniraster", "num_envs": 3, "device": "cuda:1"}]


def test_renderer_seam_enters_a_declared_plugin_through_its_own_package(monkeypatch) -> None:
    import unisim

    spec = SimpleNamespace(package="declared_renderer", status="planned")
    dispatched: list[str] = []
    monkeypatch.setattr(unisim, "batch_renderer_spec", lambda name: spec)
    monkeypatch.setattr(
        unisim, "create_batch_renderer", lambda name, **options: dispatched.append(name)
    )
    package = ModuleType("declared_renderer")
    created: list[dict[str, Any]] = []
    sentinel = object()

    def create_batch_renderer(**options: Any) -> Any:
        created.append(options)
        return sentinel

    package.create_batch_renderer = create_batch_renderer
    monkeypatch.setitem(sys.modules, "declared_renderer", package)

    renderer = _create_batch_renderer(
        "uniraster", num_envs=2, num_cameras=1, width=4, height=3, device="cuda:0"
    )

    assert renderer is sentinel
    assert dispatched == []
    assert created == [
        {"num_envs": 2, "num_cameras": 1, "width": 4, "height": 3, "device": "cuda:0"}
    ]


def test_renderer_seam_fails_closed_when_a_declared_plugin_is_missing(monkeypatch) -> None:
    import unisim

    spec = SimpleNamespace(package="uninstalled_renderer", status="planned")
    monkeypatch.setattr(unisim, "batch_renderer_spec", lambda name: spec)
    monkeypatch.setitem(sys.modules, "uninstalled_renderer", None)

    with pytest.raises(OptionalDependencyError, match="requires the optional package"):
        _create_batch_renderer("uniraster", num_envs=1)


def test_renderer_seam_fails_closed_when_a_declared_plugin_has_no_entry_point(
    monkeypatch,
) -> None:
    import unisim

    spec = SimpleNamespace(package="entryless_renderer", status="planned")
    monkeypatch.setattr(unisim, "batch_renderer_spec", lambda name: spec)
    monkeypatch.setitem(sys.modules, "entryless_renderer", ModuleType("entryless_renderer"))

    with pytest.raises(OptionalDependencyError, match="create_batch_renderer entry point"):
        _create_batch_renderer("uniraster", num_envs=1)


def test_renderer_seam_fails_closed_without_the_unisim_factory(monkeypatch) -> None:
    import unisim

    monkeypatch.setattr(unisim, "batch_renderer_spec", None, raising=False)

    with pytest.raises(NotImplementedError, match="does not expose create_batch_renderer"):
        _create_batch_renderer("fake", num_envs=1)
