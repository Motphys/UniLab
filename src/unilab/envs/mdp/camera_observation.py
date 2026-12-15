"""Batch camera image observation term for the Manager runtime."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from unisim.backend.base import torch_device_matches
from unisim.errors import BackendError, OptionalDependencyError
from unisim.perception.descriptors import PoseTensorView

from unilab.envs.mdp.full_scene_pose import PoseSources, gather_pose, resolve_pose_sources
from unilab.managers.manager_base import ManagerTermBase, ManagerTermBaseCfg

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv

# Keyword arguments every batch renderer factory fixes itself; plugin options
# may not shadow them.
_RENDERER_SHAPE_OPTIONS = frozenset({"num_envs", "num_cameras", "width", "height"})
_CAMERA_IMAGE_PARAMS = frozenset(
    {
        "camera",
        "width",
        "height",
        "depth",
        "far",
        "textures",
        "renderer",
        "renderer_options",
        "reset_render_max_envs",
    }
)


def _positive_int(name: str, value: Any) -> int:
    """Validate one positive integer term parameter."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"CameraImage parameter '{name}' must be an integer; got {value!r}")
    if value <= 0:
        raise ValueError(f"CameraImage parameter '{name}' must be positive; got {value!r}")
    return int(value)


class CameraImage(ManagerTermBase):
    """Render one fixed camera for every environment and publish its flattened image.

    The term consumes the UniSim batch camera-render contract: the camera and
    the visual scene come from the public ``SimBackend`` projection, the
    renderer plugin is named by ``renderer``, and the dynamic body poses are
    refreshed from the packed read plan on every read. The observation is
    ``float32`` of shape ``(num_envs, height * width * channels)`` on the env
    device: a row-major ``(height, width, channels)`` image with RGB in
    ``[0, 1]``, plus z-depth in metres as the last channel when ``depth`` is
    set. ``image_shape`` publishes the channel-first layout of one frame.

    ``depth`` is a flag rather than a sibling term because the renderer returns
    depth alongside RGB; one term keeps one renderer per camera.

    Term parameters (all immutable after binding):

    - ``camera`` (required): name of a camera in the scene model.
    - ``width``, ``height`` (``64``): image size in pixels.
    - ``depth`` (``False``): append z-depth in metres as a fourth channel.
    - ``far`` (``50.0``): far plane of the projected camera, in metres.
    - ``textures`` (``"reject"``): ``"reject"`` fails closed when the scene
      references a texture; ``"base_color"`` flattens every texture to its
      material colour.
    - ``renderer`` (``"uniraster"``): UniSim batch renderer identity. The
      reference renderer ``"fake"`` runs on CPU backends without a plugin; a
      plugin that is not installed raises ``OptionalDependencyError``.
    - ``renderer_options`` (``{}``): extra keyword arguments of the renderer
      factory; ``num_envs``, ``num_cameras``, ``width`` and ``height`` are
      owned by the term. ``uniraster`` takes ``backend`` here: ``"splitspace"``,
      its CUDA rasterizer and the default, or ``"optix"``, which needs the
      ``optix`` extra of this package.
    - ``reset_render_max_envs`` (``None``): size of a second renderer that
      serves the reset boundary, with at most ``num_envs - 1`` rows. Every
      per-step read renders all rows. When ``reset`` selected at most that many
      rows and a full image is published, the next read renders only those rows
      and every other row keeps its published image; a larger reset, a full
      reset, or a ``ResetSelection`` renders all rows. The renderer must keep
      the image of a row independent of the batch it is rendered in, as
      ``uniraster`` does.
    """

    # Requests every entity's body pose in the packed read plan (pose only).
    reads_full_scene_pose = True

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        """Validate the term parameters and allocate the deferred binding state."""
        super().__init__(env)
        params = cfg.params
        unknown = set(params) - _CAMERA_IMAGE_PARAMS
        if unknown:
            raise TypeError(
                f"CameraImage received unknown parameter(s) {sorted(unknown)}; expected a "
                f"subset of {sorted(_CAMERA_IMAGE_PARAMS)}"
            )
        camera = params.get("camera")
        if not isinstance(camera, str) or not camera:
            raise TypeError(
                f"CameraImage parameter 'camera' must be a non-empty camera name; got {camera!r}"
            )
        renderer = params.get("renderer", "uniraster")
        if not isinstance(renderer, str) or not renderer:
            raise TypeError(
                f"CameraImage parameter 'renderer' must be a non-empty renderer name; "
                f"got {renderer!r}"
            )
        options = params.get("renderer_options", {})
        if not isinstance(options, Mapping):
            raise TypeError(
                f"CameraImage parameter 'renderer_options' must be a mapping; got {options!r}"
            )
        shadowed = _RENDERER_SHAPE_OPTIONS & set(options)
        if shadowed:
            raise ValueError(
                "CameraImage parameter 'renderer_options' cannot override the renderer "
                f"shape; got {sorted(shadowed)}"
            )
        depth = params.get("depth", False)
        if not isinstance(depth, bool):
            raise TypeError(f"CameraImage parameter 'depth' must be a boolean; got {depth!r}")
        far = params.get("far", 50.0)
        if isinstance(far, bool) or not isinstance(far, (int, float)):
            raise TypeError(f"CameraImage parameter 'far' must be a real number; got {far!r}")
        if not 0.0 < float(far):
            raise ValueError(f"CameraImage parameter 'far' must be positive; got {far!r}")
        textures = params.get("textures", "reject")
        if textures not in ("reject", "base_color"):
            raise ValueError(
                f"CameraImage parameter 'textures' must be 'reject' or 'base_color'; "
                f"got {textures!r}"
            )

        self.camera = camera
        self.width = _positive_int("width", params.get("width", 64))
        self.height = _positive_int("height", params.get("height", 64))
        self.depth = depth
        self.far = float(far)
        self.textures = textures
        self.renderer = renderer
        self.renderer_options = dict(options)
        reset_render_max_envs = params.get("reset_render_max_envs")
        if reset_render_max_envs is not None:
            reset_render_max_envs = _positive_int("reset_render_max_envs", reset_render_max_envs)
        self.reset_render_max_envs = reset_render_max_envs
        # A full reset renders every row through the main renderer, so the second
        # renderer never needs more than num_envs - 1 rows: an owner's value carries
        # over to a play run of fewer envs. One env has no partial reset.
        self._reset_capacity = (
            min(reset_render_max_envs, env.num_envs - 1) if reset_render_max_envs is not None else 0
        )
        self.channels = 3 + int(depth)
        self.image_shape = (self.channels, self.height, self.width)
        self.observation_width = self.channels * self.height * self.width
        self._device = torch.device(env.device)
        self._renderer: Any = None
        self._reset_renderer: Any = None
        self._reset_rows: torch.Tensor | None = None
        self._published = False
        self._bound = False
        self._closed = False
        self._observation: torch.Tensor | None = None
        self._pose_sources: PoseSources = {}
        self._pose_body_names: tuple[str, ...] = ()
        self._pose_pos: torch.Tensor | None = None
        self._pose_quat: torch.Tensor | None = None
        self._reset_index: torch.Tensor | None = None
        self._reset_pose_pos: torch.Tensor | None = None
        self._reset_pose_quat: torch.Tensor | None = None

    def bind_read_phase(self) -> None:
        """Materialize and bind the renderer after packed pose reads compile."""
        if self._bound or self._closed:
            return
        try:
            self._bind()
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            NotImplementedError,
            BackendError,
        ) as exc:
            raise type(exc)(
                f"CameraImage renderer '{self.renderer}' read-phase binding failed: {exc}"
            ) from exc
        self._observation = torch.empty(
            (self._env.num_envs, self.height, self.width, self.channels),
            dtype=torch.float32,
            device=self._device,
        )
        self._pose_pos = torch.zeros(
            (self._env.num_envs, len(self._pose_body_names), 3),
            dtype=torch.float32,
            device=self._device,
        )
        self._pose_quat = torch.zeros(
            (self._env.num_envs, len(self._pose_body_names), 4),
            dtype=torch.float32,
            device=self._device,
        )
        if self._reset_renderer is not None:
            assert self._reset_capacity
            self._reset_index = torch.zeros(
                (self._reset_capacity,), dtype=torch.int64, device=self._device
            )
            self._reset_pose_pos = torch.zeros(
                (self._reset_capacity, len(self._pose_body_names), 3),
                dtype=torch.float32,
                device=self._device,
            )
            self._reset_pose_quat = torch.zeros(
                (self._reset_capacity, len(self._pose_body_names), 4),
                dtype=torch.float32,
                device=self._device,
            )
        self._bound = True

    def _bind(self) -> None:
        """Project the scene and camera, then negotiate and bind one renderer."""
        read_plan = getattr(self._env.scene, "read_plan", None)
        scene = self._env.backend.get_render_scene_description(textures=self.textures)
        (camera_spec,) = self._env.backend.get_render_cameras(
            (self.camera,), width=self.width, height=self.height, far=self.far
        )
        self._pose_body_names = tuple(scene.body_names)
        if self._pose_body_names:
            if read_plan is None:
                raise NotImplementedError("CameraImage requires the Manager packed Torch read plan")
            self._pose_sources = resolve_pose_sources(
                self._env.backend,
                getattr(self._env.scene, "entities", {}),
                self._pose_body_names,
                self._device,
            )
            covered = {
                body_name
                for local_names, _ in self._pose_sources.values()
                for body_name in local_names
            }
            uncovered = set(self._pose_body_names) - covered
            if uncovered:
                raise NotImplementedError(
                    "CameraImage full-scene pose aggregation requires every dynamic body "
                    "of the render scene to belong to a scene entity with a packed body "
                    "read; list these bodies in the entity body_names. Uncovered bodies: "
                    f"{sorted(uncovered)}"
                )
        self._renderer = self._create_bound_renderer(scene, camera_spec, self._env.num_envs)
        if self._reset_capacity:
            try:
                self._reset_renderer = self._create_bound_renderer(
                    scene, camera_spec, self._reset_capacity
                )
            except Exception:
                renderer, self._renderer = self._renderer, None
                renderer.close()
                raise

    def _create_bound_renderer(self, scene: Any, camera_spec: Any, num_envs: int) -> Any:
        """Create one renderer of ``num_envs`` rows and negotiate, materialize, and bind it."""
        renderer = _create_batch_renderer(
            self.renderer,
            num_envs=num_envs,
            num_cameras=1,
            width=self.width,
            height=self.height,
            **self.renderer_options,
        )
        try:
            capabilities = renderer.get_render_capabilities()
            if not (
                capabilities.supports_tensor_pose_sync
                and capabilities.supports_tensor_render
                and capabilities.supports_device_output
                and capabilities.stream_event_ownership == "caller"
                and torch_device_matches(capabilities.torch_devices, self._device)
            ):
                raise NotImplementedError(
                    f"CameraImage renderer '{self.renderer}' does not support the tensor "
                    f"pose/render/output profile on {self._device}"
                )
            shape = (renderer.num_envs, renderer.num_cameras, renderer.width, renderer.height)
            if shape != (num_envs, 1, self.width, self.height):
                raise NotImplementedError(
                    f"CameraImage renderer '{self.renderer}' reports shape {shape}, but the "
                    f"term requested {(num_envs, 1, self.width, self.height)}"
                )
            renderer.materialize(scene)
            renderer.bind_pose_layout(self._pose_body_names)
            renderer.bind_cameras((camera_spec,))
        except Exception:
            renderer.close()
            raise
        return renderer

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        camera: str | None = None,
        width: int | None = None,
        height: int | None = None,
        depth: bool | None = None,
        far: float | None = None,
        textures: str | None = None,
        renderer: str | None = None,
        renderer_options: Mapping[str, Any] | None = None,
        reset_render_max_envs: int | None = None,
    ) -> torch.Tensor:
        """Render the camera and return the flattened image tensor.

        Refreshes the full-scene pose from the packed read plan, publishes it
        to the renderer with the environment origins, and copies the
        renderer-owned RGB-D views into the term-owned carrier. On the reset
        boundary only the selected rows are rendered when ``reset_render_max_envs``
        admits them.
        """
        for name, value in (
            ("camera", camera),
            ("width", width),
            ("height", height),
            ("depth", depth),
            ("far", far),
            ("textures", textures),
            ("renderer", renderer),
            ("renderer_options", renderer_options),
            ("reset_render_max_envs", reset_render_max_envs),
        ):
            if value is not None and value != getattr(self, name):
                raise ValueError(
                    f"CameraImage was bound to a different '{name}'; manager term "
                    "parameters must remain immutable"
                )
        if not self._bound or self._renderer is None or self._observation is None:
            raise NotImplementedError("CameraImage must bind its read phase before compute")
        assert self._pose_pos is not None
        assert self._pose_quat is not None
        rows, self._reset_rows = self._reset_rows, None
        try:
            pose = None
            if self._pose_body_names:
                read_plan = getattr(env.scene, "read_plan", None)
                if read_plan is None or not read_plan.ready:
                    raise RuntimeError("CameraImage requires a refreshed packed read phase")
                pose = gather_pose(
                    read_plan,
                    self._pose_sources,
                    self._pose_body_names,
                    self._pose_pos,
                    self._pose_quat,
                )
            if rows is not None and self._reset_renderer is not None:
                assert self._reset_index is not None
                self._render_rows(self._reset_renderer, self._reset_index, rows, pose)
            else:
                if pose is not None:
                    self._renderer.update_pose_tensor(pose)
                self._publish(self._renderer, self._env_origins())
                self._published = True
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            NotImplementedError,
            BackendError,
        ) as exc:
            raise type(exc)(f"CameraImage tensor render failed: {exc}") from exc
        return self._observation.reshape(self._env.num_envs, -1)

    def _publish(self, renderer: Any, env_origins: torch.Tensor) -> None:
        """Render every row and copy the renderer-owned RGB-D view into the carrier."""
        assert self._observation is not None
        result = renderer.render_tensor(env_origins, None)
        self._observation.copy_(result.rgbd[:, 0, :, :, : self.channels])

    def _render_rows(
        self, renderer: Any, index: torch.Tensor, rows: torch.Tensor, pose: Any
    ) -> None:
        """Render ``rows`` with a fixed-size renderer; every other row keeps its image.

        The renderer has a fixed row count, so the row index is padded with row
        zero up to that count and the padded image is never published. ``rows``
        may live on another device; the padded index carries it. ``pose`` is the
        refreshed full-width body pose, or ``None`` for a static scene.
        """
        assert self._observation is not None
        count = rows.numel()
        index[:count].copy_(rows)
        if count < index.numel():
            index[count:].fill_(0)
        if pose is not None:
            assert self._reset_pose_pos is not None
            assert self._reset_pose_quat is not None
            torch.index_select(pose.pos_w, 0, index, out=self._reset_pose_pos)
            torch.index_select(pose.quat_w, 0, index, out=self._reset_pose_quat)
            renderer.update_pose_tensor(
                PoseTensorView(
                    body_names=pose.body_names,
                    pos_w=self._reset_pose_pos,
                    quat_w=self._reset_pose_quat,
                )
            )
        result = renderer.render_tensor(self._env_origins().index_select(0, index), None)
        self._observation.index_copy_(
            0, index[:count], result.rgbd[:count, 0, :, :, : self.channels].to(torch.float32)
        )

    def _env_origins(self) -> torch.Tensor:
        """Return the per-environment frame origins as a contiguous float32 batch."""
        origins = self._env.scene.env_origins(self._device)
        if origins.dtype != torch.float32 or not origins.is_contiguous():
            origins = origins.to(dtype=torch.float32).contiguous()
        return origins

    def close(self) -> None:
        """Release renderer resources before the scene read plan closes."""
        self._closed = True
        renderer, self._renderer = self._renderer, None
        reset_renderer, self._reset_renderer = self._reset_renderer, None
        if renderer is not None:
            renderer.close()
        if reset_renderer is not None:
            reset_renderer.close()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Select the rows that the reset-boundary read re-renders.

        Without ``reset_render_max_envs`` the term retains its state and the
        next read renders every row.
        """
        self._reset_rows = None
        if (
            self._reset_renderer is None
            or not self._published
            or not isinstance(env_ids, torch.Tensor)
            or not 0 < env_ids.numel() <= self._reset_capacity
        ):
            return
        self._reset_rows = env_ids


def _create_batch_renderer(renderer: str, **options: Any) -> Any:
    """Lazily construct one UniSim batch renderer through its public plugin contract.

    The reference renderer ``"fake"`` and every plugin identity UniSim has
    accepted are dispatched by ``unisim.create_batch_renderer``. A plugin that
    UniSim only declares (manifest status ``planned``) is refused by that
    factory even when its package is installed, so it is entered through the
    contract entry point of its own package.
    """
    import unisim

    factory = getattr(unisim, "create_batch_renderer", None)
    spec_factory = getattr(unisim, "batch_renderer_spec", None)
    if not callable(factory) or not callable(spec_factory):
        raise NotImplementedError(
            "installed unisim-core does not expose create_batch_renderer; use the "
            "perception optional dependency profile"
        )
    try:
        spec = spec_factory(renderer)
    except KeyError:
        # The reference renderer or an undeclared identity: UniSim owns both
        # diagnostics.
        return factory(renderer, **options)
    if spec.status == "available":
        return factory(renderer, **options)
    try:
        package = importlib.import_module(spec.package)
    except ImportError as error:
        raise OptionalDependencyError(
            f"batch renderer '{renderer}' requires the optional package "
            f"'{spec.package}', which is not installed; install it to use this batch renderer"
        ) from error
    plugin_factory = getattr(package, "create_batch_renderer", None)
    if not callable(plugin_factory):
        raise OptionalDependencyError(
            f"batch renderer package '{spec.package}' does not expose a callable "
            "create_batch_renderer entry point; the plugin contract requires "
            "create_batch_renderer(num_envs=..., num_cameras=..., width=..., height=..., "
            "**kwargs) -> BatchRenderer"
        )
    return plugin_factory(**options)


__all__ = ["CameraImage"]
