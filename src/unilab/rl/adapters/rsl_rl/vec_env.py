"""Adapter from the UniLab TorchEnv contract to RSL-RL's VecEnv."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from tensordict import TensorDict

from unilab.base.contracts.env import SIMULATION_ERROR_FIELDS, get_obs_image_spec
from unilab.base.contracts.observations import ImageTermLayout, image_from_flat


def _to_policy_tensor(x: Any, device: str | torch.device) -> torch.Tensor:
    """Move a TorchEnv observation tensor onto the policy device."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"TorchEnv observation must be a torch.Tensor, got {type(x).__name__}")
    # UniLab policies use float32. Some backends publish float64 observations;
    # cast during transfer because MPS cannot first receive a float64 tensor.
    # Preserve integer/bool tensors.
    dtype = torch.float32 if x.is_floating_point() else x.dtype
    return x.to(device=device, dtype=dtype)


def get_policy_obs_dims(obs_groups_spec: dict[str, int]) -> tuple[int, int]:
    """Return ``(actor_obs_dim, flat_policy_obs_dim)`` for RSL-RL policies."""
    actor_obs_dim = int(obs_groups_spec.get("obs", 0))
    flat_policy_obs_dim = int(
        sum(dim for group_name, dim in obs_groups_spec.items() if group_name != "critic")
    )
    return actor_obs_dim, flat_policy_obs_dim or actor_obs_dim


@dataclass(frozen=True)
class ImageObsModels:
    """rsl-rl models that consume image-shaped observation groups.

    ``rsl_rl.models.CNNModel`` reads every image as a
    ``(batch, channels, height, width)`` entry, while ``MLPModel`` reads the
    flattened group. The adapter splits an entry only for the models marked
    here and publishes today's flat entries otherwise.
    """

    actor: bool = False
    """Whether the actor model consumes image-shaped groups."""
    critic: bool = False
    """Whether the critic model consumes image-shaped groups."""


def resolve_image_obs_models(algo_config: Mapping[str, Any]) -> ImageObsModels:
    """Return which rsl-rl models of ``algo_config`` consume image-shaped groups.

    Resolves ``actor.class_name`` and ``critic.class_name`` the way rsl-rl
    does and reports a model when its class derives from
    ``rsl_rl.models.CNNModel``. A class rsl-rl cannot resolve is reported as a
    plain model here; rsl-rl raises its own diagnostic when it constructs it.
    """
    from rsl_rl.models import CNNModel
    from rsl_rl.utils import resolve_callable

    def consumes_images(model_cfg: Any) -> bool:
        if not isinstance(model_cfg, Mapping):
            return False
        class_name = model_cfg.get("class_name")
        if class_name is None:
            return False
        try:
            model_class = resolve_callable(class_name)
        except (ImportError, AttributeError, TypeError, ValueError):
            return False
        return isinstance(model_class, type) and issubclass(model_class, CNNModel)

    return ImageObsModels(
        actor=consumes_images(algo_config.get("actor")),
        critic=consumes_images(algo_config.get("critic")),
    )


def _validated_image_layouts(
    obs_groups_spec: Mapping[str, int], image_spec: Mapping[str, tuple[ImageTermLayout, ...]]
) -> dict[str, tuple[ImageTermLayout, ...]]:
    """Check that every image term lies inside its group without overlapping another."""
    layouts_by_group = {name: layouts for name, layouts in image_spec.items() if layouts}
    for group_name, layouts in layouts_by_group.items():
        if group_name not in obs_groups_spec:
            raise KeyError(
                f"obs_image_spec declares image terms for unknown observation group "
                f"'{group_name}'; groups={dict(obs_groups_spec)}"
            )
        end = 0
        for layout in layouts:
            stop = layout.offset + layout.size
            if layout.offset < end or stop > obs_groups_spec[group_name]:
                raise ValueError(
                    f"image term '{group_name}/{layout.name}' occupies columns "
                    f"[{layout.offset}, {stop}), which overlaps the previous term or "
                    f"leaves the {obs_groups_spec[group_name]} group columns"
                )
            end = stop
    return layouts_by_group


class RslRlVecEnvAdapter:
    """Adapter from the UniLab TorchEnv contract to RSL-RL's VecEnv.

    Every observation group is published as a flat ``(num_envs, dim)`` entry
    (``actor``, ``policy`` and, when present, ``critic``). When
    ``image_obs_models`` marks a model as image-consuming, that model's entries
    are split instead: the entry keeps the vector remainder and every image
    term of its group is published as its own
    ``(batch, channels, height, width)`` entry named ``"<entry>/<term>"`` (for
    example ``policy/rgb``), for ``algo.obs_groups`` to select.
    """

    def __init__(
        self,
        env: Any,
        device: str = "cpu",
        policy_obs_mode: str = "flat",
        image_obs_models: ImageObsModels | None = None,
    ) -> None:
        if policy_obs_mode == "auto":
            policy_obs_mode = "flat"
        if policy_obs_mode not in {"actor", "flat"}:
            raise ValueError(
                f"Unsupported policy_obs_mode={policy_obs_mode!r}; expected 'actor' or 'flat'."
            )

        self.env = env
        self.cfg = env.cfg
        self.device = device
        self.policy_obs_mode = policy_obs_mode
        self.image_obs_models = image_obs_models or ImageObsModels()
        self.num_envs = env.num_envs
        self.observation_space = env.observation_space
        self.action_space = env.action_space

        self._actor_obs_dim, self._flat_obs_dim = get_policy_obs_dims(env.obs_groups_spec)
        self.num_obs = (
            self._actor_obs_dim if self.policy_obs_mode == "actor" else self._flat_obs_dim
        )
        self.num_privileged_obs = int(env.obs_groups_spec.get("critic", self.num_obs))
        action_shape = env.action_space.shape
        if action_shape is None:
            raise ValueError("env.action_space.shape must be defined")
        self.num_actions = int(action_shape[0])
        self._image_layouts = _validated_image_layouts(env.obs_groups_spec, get_obs_image_spec(env))

        self.episode_returns = torch.zeros(self.num_envs, device=device)
        self.episode_lengths = torch.zeros(self.num_envs, device=device)
        self.max_episode_length = math.ceil(env.cfg.max_episode_seconds / env.cfg.ctrl_dt)
        self.reset()

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """RSL-RL VecEnv contract view of the adapter's episode bookkeeping."""
        return self.episode_lengths

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        # RSL-RL's init_at_random_ep_len assigns a fresh tensor here at learn()
        # start. Propagate the staggered counters into the wrapped env so the
        # env's own timeout accounting (ManagerBasedRlEnv.episode_length_buf,
        # mirrored from state.info["steps"]) staggers too — otherwise only the
        # adapter's local bookkeeping would randomize. Cold path: the runner
        # calls this at most once per learn().
        value = value.to(device=self.device).clone()
        self.episode_lengths = value
        set_env_episode_lengths = getattr(self.env, "set_episode_length_buf", None)
        if callable(set_env_episode_lengths):
            set_env_episode_lengths(
                value.to(device=self.env.device, dtype=torch.int64).contiguous()
            )

    def _group_entry(
        self, prefix: str, group_name: str, value: Any, *, split: bool
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        """Return one group's vector entry and its ``(entry name, image)`` pairs."""
        flat = _to_policy_tensor(value, self.device)
        layouts = self._image_layouts.get(group_name, ()) if split else ()
        if not layouts:
            return flat, []
        parts: list[torch.Tensor] = []
        images: list[tuple[ImageTermLayout, torch.Tensor]] = []
        cursor = 0
        for layout in layouts:
            if layout.offset > cursor:
                parts.append(flat[:, cursor : layout.offset])
            images.append((layout, image_from_flat(flat, layout)))
            cursor = layout.offset + layout.size
        if cursor < flat.shape[-1]:
            parts.append(flat[:, cursor:])
        if len(parts) == 1:
            vector = parts[0]
        elif parts:
            vector = torch.cat(parts, dim=-1)
        else:
            vector = flat[:, :0]
        named_images = [(f"{prefix}/{layout.name}", image) for layout, image in images]
        return vector, named_images

    def _observation_entries(self, obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Build the rsl-rl observation entries of one env observation dict."""
        entries: dict[str, torch.Tensor] = {}

        def publish(name: str, tensor: torch.Tensor) -> None:
            if name in entries:
                raise ValueError(
                    f"rsl-rl observation entry '{name}' is published twice; image term "
                    "names must be unique across the policy observation groups"
                )
            entries[name] = tensor

        actor_images = self.image_obs_models.actor
        actor, images = self._group_entry("actor", "obs", obs["obs"], split=actor_images)
        publish("actor", actor)
        for name, image in images:
            publish(name, image)
        if self.policy_obs_mode == "actor":
            policy_groups: list[tuple[str, Any]] = [("obs", obs["obs"])]
        else:
            policy_groups = [
                (group_name, value) for group_name, value in obs.items() if group_name != "critic"
            ]
            if not policy_groups:
                raise KeyError("Observation dict must contain at least one non-critic group")
        vectors: list[torch.Tensor] = []
        images = []
        for group_name, value in policy_groups:
            vector, group_images = self._group_entry(
                "policy", group_name, value, split=actor_images
            )
            vectors.append(vector)
            images.extend(group_images)
        publish("policy", vectors[0] if len(vectors) == 1 else torch.cat(vectors, dim=-1))
        for name, image in images:
            publish(name, image)
        if "critic" in obs:
            critic, images = self._group_entry(
                "critic", "critic", obs["critic"], split=self.image_obs_models.critic
            )
            publish("critic", critic)
            for name, image in images:
                publish(name, image)
        return entries

    def _obs_to_tensordict(self, obs: dict[str, Any]) -> TensorDict:
        entries = self._observation_entries(obs)
        return TensorDict(entries, batch_size=self.num_envs, device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        env_device = self.env.device
        if not isinstance(actions, torch.Tensor):
            raise TypeError(
                f"RslRlVecEnvAdapter action must be a torch.Tensor, got {type(actions).__name__}"
            )
        action_tensor = actions.to(device=env_device, dtype=torch.float32).contiguous()
        state = self.env.step(action_tensor)
        rewards = _to_policy_tensor(state.reward, self.device)
        dones = _to_policy_tensor(state.terminated | state.truncated, self.device).bool()

        self.episode_returns += rewards
        self.episode_lengths += 1

        infos: dict[str, torch.Tensor | dict[str, Any]] = {}
        if bool(dones.any()):
            infos["time_outs"] = _to_policy_tensor(state.truncated, self.device).bool()
            self.episode_returns.masked_fill_(dones, 0.0)
            self.episode_lengths.masked_fill_(dones, 0)

        if "log" in state.info:
            infos["log"] = state.info["log"]
        for key in SIMULATION_ERROR_FIELDS:
            if key in state.info:
                infos[key] = _to_policy_tensor(state.info[key], self.device)

        return self._obs_to_tensordict(state.obs), rewards, dones, infos

    def reset(self) -> tuple[TensorDict, dict[str, Any]]:
        if self.env.state is None:
            self.env.init_state()

        obs_out, info = self.env.reset()
        self.episode_returns[:] = 0
        self.episode_lengths[:] = 0
        return self._obs_to_tensordict(obs_out), info

    def get_observations(self) -> TensorDict:
        assert self.env.state is not None
        return self._obs_to_tensordict(self.env.state.obs)

    def get_privileged_observations(self) -> torch.Tensor:
        assert self.env.state is not None
        obs = self.env.state.obs
        return _to_policy_tensor(obs.get("critic", obs["obs"]), self.device)

    def export_training_state(self) -> dict[str, Any] | None:
        """Export the wrapped environment's plain versioned training state."""
        export = getattr(self.env, "export_training_state", None)
        if not callable(export):
            return None
        state = export()
        if not isinstance(state, dict):
            raise TypeError("TorchEnv training state export must return a dictionary")
        return state

    def import_training_state(self, state: dict[str, Any]) -> None:
        """Restore the wrapped environment's plain versioned training state."""
        importer = getattr(self.env, "import_training_state", None)
        if not callable(importer):
            raise TypeError(
                "TorchEnv does not implement import_training_state; cannot restore "
                "checkpoint environment state"
            )
        importer(state)

    def close(self) -> None:
        self.env.close()
