"""Compiled task runtime and standalone whole-step CUDA graph runner.

:class:`CompiledTaskRuntime` binds fixed-address :class:`RolloutTensorBuffers`
to a :class:`~unilab.envs.manager_based_rl_env.ManagerBasedRlEnv`, traces and
optimizes its ``TaskIR``, lowers it to the configured backend (``inductor``,
``triton``, or ``warp``), and executes the entire environment step via
``step_in_place()`` with zero host synchronization, zero per-step allocations,
and full CUDA-graph capturability.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import torch
from unisim.backend.base import TensorExecution
from unisim.backend.graph_capture import ExternalGraphCapture, GraphCaptureError

from unilab.base.contracts.rollout import RolloutTensorBuffers
from unilab.base.reset_selection import ResetSelection
from unilab.compiler.backends import CompiledStageBackend
from unilab.compiler.backends.inductor_backend import InductorStageBackend
from unilab.compiler.backends.triton_emitter import TritonStageBackend
from unilab.compiler.backends.warp_emitter import WarpStageBackend
from unilab.compiler.config import CompileCfg
from unilab.compiler.ir import TaskIR
from unilab.compiler.passes import optimize_task_ir
from unilab.compiler.tracer import CompiledBindings, trace_task_ir

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


@contextmanager
def _suspend_gc() -> Iterator[None]:
    """Keep Python cyclic GC finalizers out of CUDA stream capture."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def allocate_rollout_buffers(env: ManagerBasedRlEnv) -> RolloutTensorBuffers:
    """Allocate persistent fixed-address ``RolloutTensorBuffers`` for ``env``.

    ``reward`` aliases ``env.reward_buf`` directly, while ``terminated``,
    ``truncated``, and ``done`` are dedicated fixed-address tensors distinct
    from ``env.{reset_terminated, reset_time_outs, reset_buf}`` so autoreset
    clearing pending-reset flags never overwrites the completed transition's
    done outputs.
    """
    device = env.device
    num_envs = env.num_envs
    act_dim = int(env.action_manager.total_action_dim)
    obs_spec = env.obs_groups_spec
    actor_dim = int(obs_spec["obs"])
    has_critic = "critic" in obs_spec
    critic_dim = int(obs_spec["critic"]) if has_critic else actor_dim

    action = torch.zeros((num_envs, act_dim), dtype=torch.float32, device=device)
    obs_actor = torch.zeros((num_envs, actor_dim), dtype=torch.float32, device=device)
    next_obs_actor = torch.zeros((num_envs, actor_dim), dtype=torch.float32, device=device)
    if has_critic:
        obs_critic = torch.zeros((num_envs, critic_dim), dtype=torch.float32, device=device)
        next_obs_critic = torch.zeros((num_envs, critic_dim), dtype=torch.float32, device=device)
    else:
        obs_critic = obs_actor
        next_obs_critic = next_obs_actor

    obs_groups: dict[str, torch.Tensor] = {"obs": obs_actor}
    next_obs_groups: dict[str, torch.Tensor] = {"obs": next_obs_actor}
    if has_critic:
        obs_groups["critic"] = obs_critic
        next_obs_groups["critic"] = next_obs_critic

    reward = env.reward_buf
    terminated = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    truncated = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    done = torch.zeros((num_envs,), dtype=torch.bool, device=device)

    finite_ok = torch.ones((1,), dtype=torch.bool, device=device)
    return RolloutTensorBuffers(
        action=action,
        obs_actor=obs_actor,
        obs_critic=obs_critic,
        next_obs_actor=next_obs_actor,
        next_obs_critic=next_obs_critic,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        done=done,
        finite_ok=finite_ok,
        obs_groups=obs_groups,
        next_obs_groups=next_obs_groups,
    )


class CompiledTaskRuntime:
    """Whole-step compiled runtime driving ``ManagerBasedRlEnv.step_in_place()``."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        cfg: CompileCfg,
        rollout_buffers: RolloutTensorBuffers,
    ) -> None:
        """Trace, optimize, and lower ``env`` into the configured backend."""
        cfg.validate()
        if cfg.mode not in ("inductor", "triton", "warp", "agent_cuda"):
            raise ValueError(
                "CompiledTaskRuntime supports built-in modes "
                "('inductor', 'triton', 'warp', 'agent_cuda'); "
                f"got {cfg.mode!r}. For mode='custom', override "
                "ManagerBasedRlEnv._build_compiled_runtime()."
            )
        self._env = env
        self._cfg = cfg
        self._buffers = rollout_buffers

        raw_ir, bindings = trace_task_ir(
            env,
            enable_noise=cfg.enable_noise,
            lazy_metrics=cfg.lazy_metrics,
        )
        self._ir: TaskIR = optimize_task_ir(raw_ir)
        self._bindings: CompiledBindings = bindings

        if cfg.mode == "inductor":
            self._backend: CompiledStageBackend = InductorStageBackend(self._ir, bindings, cfg)
        elif cfg.mode == "triton":
            self._backend = TritonStageBackend(self._ir, bindings, cfg)
        elif cfg.mode == "warp":
            self._backend = WarpStageBackend(self._ir, bindings, cfg)
        elif cfg.mode == "agent_cuda":
            from unilab.compiler.backends.agent_cuda_backend import AgentCudaStageBackend

            self._backend = AgentCudaStageBackend(self._ir, bindings, cfg)
        else:
            raise ValueError(f"CompiledTaskRuntime requires a compiled mode, got {cfg.mode!r}")

        # Persistent ResetSelection aliasing buffers.done directly (fixed address!)
        self._reset_selection = ResetSelection(
            mask=rollout_buffers.done,
            row_ids=env._all_env_rows,
        )
        # Ensure env._reset_selection matches when masked reset checks identity
        env._reset_selection = self._reset_selection
        env._masked_autoreset = True
        env._reset_state.set_deferred_mask_checks(env.require)

        self._supports_publish_tensor_views = callable(
            getattr(env._backend, "publish_tensor_views", None)
        )
        self._use_direct_kin = self._ir.sim_state.use_direct_kinematics
        self._has_reset_events = "reset" in env.event_manager.available_modes
        self._has_curriculum = bool(env.curriculum_manager.active_terms)
        self._has_gait_obs_reset = self._ir.gait_phase is not None
        self._has_separate_obs_reset = bool(
            env.observation_manager._group_obs_class_term_cfgs
        ) or bool(getattr(env.observation_manager, "_group_obs_class_instances", None))
        self._reset_owner = env.reset_owner_manager.owner
        self._has_recorder = bool(getattr(env.recorder_manager, "active_terms", ()))
        self._has_metrics = bool(getattr(env.metrics_manager, "active_terms", ()))
        self._has_stateful_events = any(
            mode != "reset" and any(callable(getattr(tcfg.func, "reset", None)) for tcfg in cfgs)
            for mode, cfgs in env.event_manager._mode_class_term_cfgs.items()
        ) or any(
            not tcfg.is_global_time
            for tcfg in env.event_manager._mode_term_cfgs.get("interval", ())
        )
        opaque_term_names = {t.name for t in self._ir.terminations if t.kind == "opaque"}
        self._stateful_termination_cfgs = tuple(
            env.termination_manager.get_term_cfg(tname)
            for tname in opaque_term_names
            if callable(getattr(env.termination_manager.get_term_cfg(tname).func, "reset", None))
        )
        self._has_stateful_terminations = bool(self._stateful_termination_cfgs)
        self._initial_control: torch.Tensor = (
            env._initial_backend_control().clone()
            if env._reset_state.scene_layout is not None
            else torch.zeros_like(env._control)
        )
        self._initial_control_is_zero: bool = bool((self._initial_control == 0).all().item())

        # Standalone whole-step CUDA graph state
        self._step_graph: torch.cuda.CUDAGraph | None = None
        self._step_capture: ExternalGraphCapture | None = None
        self._external_captures: list[ExternalGraphCapture] = []
        self._last_external_capture: ExternalGraphCapture | None = None
        self._warmup_count = 0
        self._graph_replays = 0
        self._capture_prepared = False
        self._capture_verified = False

    @property
    def ir(self) -> TaskIR:
        """Return the optimized ``TaskIR``."""
        return self._ir

    @property
    def bindings(self) -> CompiledBindings:
        """Return the cold-bound tensor bindings."""
        return self._bindings

    @property
    def stage_backend(self) -> CompiledStageBackend:
        """Return the active compiled stage backend (inductor/triton/warp)."""
        return self._backend

    @property
    def rollout_buffers(self) -> RolloutTensorBuffers:
        """Return the fixed-address ``RolloutTensorBuffers``."""
        return self._buffers

    @property
    def step_graph_captured(self) -> bool:
        """Whether the standalone whole-step CUDA graph has been captured."""
        return self._step_graph is not None

    @property
    def graph_replays(self) -> int:
        """Number of standalone whole-step CUDA graph replays executed."""
        return self._graph_replays

    @property
    def supports_device_graph_capture(self) -> bool:
        """Whether ``step_in_place()`` can be captured into a CUDA graph."""
        if self._env.device.type != "cuda":
            return False
        if self._has_recorder:
            return False
        if self._reset_owner is not None and not getattr(
            self._reset_owner, "supports_reset_selection", False
        ):
            return False
        caps = self._env._backend.get_tensor_capabilities()
        return (
            caps.execution is TensorExecution.DEVICE_RESIDENT
            and bool(getattr(caps, "external_graph_capture", False))
            and not self._ir.has_runtime_events
        )

    def _publish_reads(self) -> None:
        """Make backend state/sensor views authoritative in place."""
        if (
            self._use_direct_kin
            and self._supports_publish_tensor_views
            and not self._ir.opaque_nodes
        ):
            self._env._backend.publish_tensor_views()
            return
        if self._supports_publish_tensor_views:
            self._env._backend.publish_tensor_views()
        read_plan = self._env.scene.read_plan
        if read_plan is not None:
            read_plan.refresh()

    def prepare_capture(self) -> None:
        """Validate read addresses and warm up all compiled stages & reset caches once."""
        if self._capture_prepared:
            return
        env = self._env
        buf = self._buffers
        read_plan = env.scene.read_plan
        if read_plan is not None and (not self._use_direct_kin or bool(self._ir.opaque_nodes)):
            read_plan.validate_capture_read_addresses()

        # State-preserving warmup so TorchInductor/Triton/Warp JIT compilation
        # and reset-event device caches (e.g. randomize_rigid_body_com) execute
        # outside any CUDA graph capture — guaranteeing first-try capture for
        # both standalone env graphs and external RL whole-cycle rollout graphs.
        saved_tensors: list[tuple[torch.Tensor, torch.Tensor]] = [
            (buf.obs_actor, buf.obs_actor.clone()),
            (buf.next_obs_actor, buf.next_obs_actor.clone()),
            (buf.reward, buf.reward.clone()),
            (buf.terminated, buf.terminated.clone()),
            (buf.truncated, buf.truncated.clone()),
            (buf.done, buf.done.clone()),
            (buf.finite_ok, buf.finite_ok.clone()),
            (env._control, env._control.clone()),
            (env.episode_length_buf, env.episode_length_buf.clone()),
            (env.action_manager._action, env.action_manager._action.clone()),
            (env.action_manager._prev_action, env.action_manager._prev_action.clone()),
            (env.action_manager._prev_prev_action, env.action_manager._prev_prev_action.clone()),
        ]
        if self._ir.has_separate_critic:
            saved_tensors.append((buf.obs_critic, buf.obs_critic.clone()))
            saved_tensors.append((buf.next_obs_critic, buf.next_obs_critic.clone()))
        if env._state is not None:
            saved_tensors.append((env._state.info["steps"], env._state.info["steps"].clone()))
        if self._bindings.prng_step_counter is not None:
            saved_tensors.append(
                (self._bindings.prng_step_counter, self._bindings.prng_step_counter.clone())
            )
        mc = self._bindings.motion_cmd
        if mc is not None:
            saved_tensors.extend(
                [
                    (mc.time_steps, mc.time_steps.clone()),
                    (mc.current_clip_end_frames, mc.current_clip_end_frames.clone()),
                    (mc._command, mc._command.clone()),
                    (mc.body_pos_relative_w, mc.body_pos_relative_w.clone()),
                    (mc.body_quat_relative_w, mc.body_quat_relative_w.clone()),
                ]
            )
            for field_name in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ):
                v = getattr(mc._motion_data, field_name, None)
                if isinstance(v, torch.Tensor):
                    saved_tensors.append((v, v.clone()))
            if hasattr(mc, "tensor_sampler") and mc.tensor_sampler is not None:
                saved_tensors.append(
                    (mc.tensor_sampler.current_frames, mc.tensor_sampler.current_frames.clone())
                )
                saved_tensors.append(
                    (
                        mc.tensor_sampler.current_clip_end_frames,
                        mc.tensor_sampler.current_clip_end_frames.clone(),
                    )
                )
        vc = self._bindings.velocity_cmd
        if vc is not None:
            for attr in (
                "_tensor_command",
                "_world_command",
                "time_left",
                "_heading_target",
                "_is_heading_env",
                "_is_standing_env",
                "_is_world_env",
                "_is_forward_env",
            ):
                v = getattr(vc, attr, None)
                if isinstance(v, torch.Tensor):
                    saved_tensors.append((v, v.clone()))
        gait_ctx = self._bindings.gait_context
        saved_gait_counter = gait_ctx.last_counter if gait_ctx is not None else None
        if gait_ctx is not None:
            saved_tensors.append((gait_ctx.phase, gait_ctx.phase.clone()))
        for rcfg in env.reward_manager._term_cfgs:
            air_time = getattr(rcfg.func, "_air_time", None)
            if isinstance(air_time, torch.Tensor):
                saved_tensors.append((air_time, air_time.clone()))

        # Save physics qpos/qvel so we can also warm up backend.step_tensor once
        # eagerly (required by MJWarp before external graph capture!).
        saved_qpos = self._bindings.qpos_view.clone()
        saved_qvel = self._bindings.qvel_view.clone()

        try:
            self._publish_reads()
            self._backend.run_pre_step_action(buf)
            env._backend.step_tensor(env._control, self._ir.sim_substeps)
            self._publish_reads()
            self._backend.run_post_step_term_rew(buf)
            self._backend.run_post_step_cmd_obs(buf)
            if env.masked_autoreset:
                buf.done.fill_(False)
                self._run_masked_autoreset()
            else:
                self._backend.run_post_reset_refresh(buf, env._all_env_reset_mask)
        finally:
            env._backend.set_state_tensor_mask(
                env._all_env_reset_mask, qpos=saved_qpos, qvel=saved_qvel
            )
            self._publish_reads()
            for dst, src in saved_tensors:
                dst.copy_(src)
            if gait_ctx is not None:
                gait_ctx.last_counter = saved_gait_counter
            if env.device.type == "cuda":
                torch.cuda.synchronize(env.device)

        gc.collect()
        self._capture_prepared = True

    def graph_generators(self) -> tuple[torch.Generator, ...]:
        """Return CUDA random generators that must be registered before graph capture."""
        return tuple(self._env._graph_generators())

    def on_graph_replay(self, *, standalone: bool = False) -> None:
        """Replay host-side capture transitions and advance host counters (zero GPU sync)."""
        if standalone:
            if self._step_capture is not None:
                self._step_capture.replay_host_transitions()
        elif self._last_external_capture is not None:
            self._last_external_capture.replay_host_transitions()
        self._env.step_counter += 1
        self._env.common_step_counter += 1
        self._env._sim_step_counter += self._ir.sim_substeps

    @contextmanager
    def bind_step_capture(self, stream: torch.cuda.Stream) -> Iterator[None]:
        """Bind backend & scene stream state for external whole-step CUDA graph capture."""
        if not self.supports_device_graph_capture:
            raise NotImplementedError(
                f"Backend '{self._env._backend.backend_type}' on {self._env.device} "
                "does not support device CUDA graph capture"
            )
        if not self._capture_prepared and not torch.cuda.is_current_stream_capturing():
            self.prepare_capture()
        with _suspend_gc():
            with self._env._backend.torch_graph_capture_scope(
                stream, capture_error_mode="thread_local"
            ) as capture:
                self._external_captures.append(capture)
                self._last_external_capture = capture
                self._env._bind_graph_capture(capture)
                try:
                    yield
                finally:
                    self._env._bind_graph_capture(None)

    def reset_in_place(self) -> None:
        """Full initial reset populating ``rollout_buffers`` in place."""
        env = self._env
        buf = self._buffers
        if env._state is None:
            env.init_state()
        else:
            env.reset(None)
        self._publish_reads()
        buf.terminated.fill_(False)
        buf.truncated.fill_(False)
        buf.done.fill_(False)
        buf.reward.zero_()
        buf.finite_ok.fill_(True)
        # Populate obs_actor / obs_critic from the authoritative initial state
        self._backend.run_post_reset_refresh(buf, env._all_env_reset_mask)
        buf.next_obs_actor.copy_(buf.obs_actor)
        if self._ir.has_separate_critic:
            buf.next_obs_critic.copy_(buf.obs_critic)
        if env._state is not None:
            env._state.obs["obs"].copy_(buf.obs_actor)
            if self._ir.has_separate_critic and "critic" in env._state.obs:
                env._state.obs["critic"].copy_(buf.obs_critic)
            env._state.terminated.fill_(False)
            env._state.truncated.fill_(False)
            env._state.reward.zero_()
        # Warm up compiled stages & reset-event device caches outside any CUDA
        # graph capture so external rollout graph capture succeeds on first try.
        if self.supports_device_graph_capture and not self._capture_prepared:
            self.prepare_capture()

    def step_in_place(self) -> None:
        """Execute one full compiled environment step in place (100% CUDA-graph capturable).

        Reads ``rollout_buffers.action`` and writes ``next_obs_*``, ``obs_*``,
        ``reward``, ``terminated``, ``truncated``, ``done``, and ``finite_ok``
        in place with zero host syncs, zero dynamic allocations, and fixed
        tensor addresses.
        """
        env = self._env
        buf = self._buffers
        ir = self._ir

        # Stage 0: PRE_STEP_ACTION (fused)
        self._backend.run_pre_step_action(buf)

        # Stage 1: PHYSICS
        backend_result = env._backend.step_tensor(env._control, ir.sim_substeps)
        if isinstance(backend_result, dict):
            completion = backend_result.get("completion")
            if completion is not None:
                env._gate_backend_step_completion(completion)

        # Publish post-physics views in place
        self._publish_reads()

        # Advance host counters only outside CUDA graph capture (during capture
        # no step has executed yet; on_graph_replay() advances them per replay).
        capturing = env.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not capturing:
            env.common_step_counter += 1
            env._sim_step_counter += ir.sim_substeps

        # Stage 2a: POST_STEP_TERM_REW (fused)
        self._backend.run_post_step_term_rew(buf)

        # Optional runtime step/interval events (outside graph-capturable fast path)
        if ir.has_runtime_events:
            env._apply_runtime_events()

        # Stage 2b: POST_STEP_CMD_OBS (fused command advance + single-pass obs)
        self._backend.run_post_step_cmd_obs(buf)

        # Stage 3: MASKED AUTORESET + EARLY-EXIT POST_RESET_REFRESH
        if env._autoreset:
            self._run_masked_autoreset()

        if not capturing:
            env.step_counter += 1

    def _run_masked_autoreset(self) -> None:
        """Run fixed-shape masked autoreset + early-exit post-reset obs refresh.

        If the active stage backend declares ``supports_fused_autoreset = True``
        and implements ``run_fused_autoreset_prep(buffers, reset_mask) -> bool``
        (e.g. Route C ``AgentCudaStageBackend``), returning ``True`` replaces
        the reset-events + command-reset + sim-state-commit + counter/action
        clear block, after which runtime publishes views and runs
        ``run_post_reset_refresh``.
        """
        env = self._env
        buf = self._buffers
        selection = self._reset_selection
        reset_mask = buf.done
        mc = self._bindings.motion_cmd
        reset_owner = self._reset_owner

        recorder_ids: torch.Tensor | None = None
        if self._has_recorder:
            recorder_ids = reset_mask.nonzero(as_tuple=False).flatten()
            if recorder_ids.numel() > 0:
                env.recorder_manager.record_pre_reset(recorder_ids)

        if self._has_curriculum:
            env.curriculum_manager.compute(selection)

        fused_handled = False
        if (
            reset_owner is None
            and not self._has_stateful_events
            and not self._has_stateful_terminations
            and not self._has_metrics
            and self._initial_control_is_zero
            and getattr(self._backend, "supports_fused_autoreset", False)
        ):
            fused_fn = getattr(self._backend, "run_fused_autoreset_prep", None)
            if callable(fused_fn):
                fused_handled = bool(fused_fn(buf, reset_mask))

        if not fused_handled:
            owns_command_reset = bool(
                reset_owner is not None and reset_owner.cfg.owns_command_reset
            )
            with env._reset_state.scoped_device_event_tensor(reset_mask):
                if self._has_reset_events:
                    env.event_manager.apply(
                        mode="reset",
                        env_ids=selection,
                        global_env_step_count=env.step_counter,
                    )
                if owns_command_reset:
                    assert reset_owner is not None
                    cast(Any, reset_owner).reset_transaction(selection)
                elif mc is not None:
                    frames = mc.tensor_sampler.sample_frames(reset_mask, env.rng.generator)
                    handled = self._backend.run_masked_reset_prep(buf, reset_mask, frames=frames)
                    if handled:
                        mc.robot.write_motion_state_tensor_to_sim(
                            root_state=mc._reset_root_state_scratch,
                            position=mc._reset_joint_values_scratch,
                            velocity=mc._reset_packet_velocity,
                            reset_mask=reset_mask,
                        )
                    else:
                        mc.reset(selection)
                else:
                    env.command_manager.reset(selection)

            # Clear reset-row episode counters, controls, and manager state in place
            env.episode_length_buf.masked_fill_(reset_mask, 0)
            assert env._state is not None
            env._state.info["steps"].masked_fill_(reset_mask, 0)
            torch.where(reset_mask[:, None], self._initial_control, env._control, out=env._control)
            if reset_owner is None or not reset_owner.cfg.owns_action_reset:
                env.action_manager.clear_action_state(selection)
            if self._has_metrics and (reset_owner is None or not reset_owner.cfg.owns_metric_reset):
                cast(Any, env.metrics_manager).clear_episode_state(selection)
            if self._has_stateful_events:
                env.event_manager.reset(selection)
            if self._has_stateful_terminations:
                for tcfg in self._stateful_termination_cfgs:
                    tcfg.func.reset(selection)
            for rcfg in env.reward_manager._term_cfgs:
                if getattr(rcfg.func, "_air_time", None) is not None and callable(
                    getattr(rcfg.func, "reset", None)
                ):
                    rcfg.func.reset(selection)
            if (reset_owner is None or not reset_owner.cfg.owns_observation_reset) and (
                self._has_gait_obs_reset
                or self._has_separate_obs_reset
                or not self._ir.single_pass_masked_reset
            ):
                env.observation_manager.reset(selection)
            if reset_owner is not None:
                cast(Any, reset_owner).reset_committed(selection)

        # Clear pending-reset flags after curriculum/reset consumption while
        # preserving buf.{terminated, truncated, done} for the completed step.
        if env.reset_buf.data_ptr() != buf.done.data_ptr():
            env.reset_buf.masked_fill_(reset_mask, False)
        if env.reset_terminated.data_ptr() != buf.terminated.data_ptr():
            env.reset_terminated.masked_fill_(reset_mask, False)
        if env.reset_time_outs.data_ptr() != buf.truncated.data_ptr():
            env.reset_time_outs.masked_fill_(reset_mask, False)

        # Publish post-reset state views and run early-exit masked obs refresh (~95.5% skip!)
        self._publish_reads()
        vc = self._bindings.velocity_cmd
        if vc is not None:
            from unilab.compiler.backends.inductor_backend import (
                refresh_velocity_command_frame,
            )

            refresh_velocity_command_frame(vc, self._bindings, self._ir)
        self._backend.run_post_reset_refresh(buf, reset_mask)
        if self._has_recorder and recorder_ids is not None and recorder_ids.numel() > 0:
            env.recorder_manager.record_post_reset(recorder_ids)

    def step_with_standalone_graph(self) -> None:
        """Run ``step_in_place()`` via a standalone whole-step CUDA graph when enabled."""
        if not self._cfg.whole_step_cuda_graph or not self.supports_device_graph_capture:
            self.step_in_place()
            return
        if self._step_graph is not None:
            capture = self._step_capture
            assert capture is not None
            capture.check_replay_guards()
            self._step_graph.replay()
            self.on_graph_replay(standalone=True)
            self._graph_replays += 1
            return
        if self._warmup_count < self._cfg.cuda_graph_warmup:
            self._warmup_count += 1
            self.step_in_place()
            return
        self._capture_whole_step_graph()

    def _capture_whole_step_graph(self) -> None:
        """Capture the entire ``step_in_place()`` into one standalone CUDA graph."""
        self.prepare_capture()
        if self._cfg.verify_capture and not self._capture_verified:
            self._capture_verified = True
            from unilab.compiler.verifier import verify_capture

            verify_capture(self._env)
        gc.collect()
        with _suspend_gc():
            device = self._env.device
            current = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            for gen in self.graph_generators():
                graph.register_generator_state(gen)
            capture: ExternalGraphCapture | None = None
            try:
                with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                    with self._env._backend.torch_graph_capture_scope(
                        stream, capture_error_mode="thread_local"
                    ) as capture:
                        self._env._bind_graph_capture(capture)
                        try:
                            self.step_in_place()
                        finally:
                            self._env._bind_graph_capture(None)
            except GraphCaptureError:
                raise
            except Exception as exc:
                raise GraphCaptureError(f"whole-step CUDA graph capture failed: {exc}") from exc
            current.wait_stream(stream)
            assert capture is not None
            capture.check_replay_guards()
            self._step_graph = graph
            self._step_capture = capture
            graph.replay()
            self.on_graph_replay(standalone=True)
            self._graph_replays += 1

    def release_graphs(self) -> None:
        """Release any captured standalone CUDA graph and external capture handles."""
        self._step_graph = None
        self._step_capture = None
        self._last_external_capture = None
        self._external_captures.clear()


__all__ = ["CompiledTaskRuntime", "allocate_rollout_buffers"]
