"""Route C — AI-Agent Hardware-Specialized CUDA C++ (``sm_XX``) Megakernel Backend.

Target GPU architecture is detected dynamically via ``detect_sm_arch()``.

:class:`AgentCudaStageBackend` lowers eligible ``TaskIR`` + reset-event graphs
into four warp-cooperative (1 warp/env) CUDA C++ megakernels compiled cleanly
with ``nvcc`` (content-addressed disk cache + multi-rank atomic locking),
collapsing ~245 post-physics + autoreset GPU kernels into 4 custom megakernels:

1. ``cuda_action_process_kernel`` (Stage ``0_pre_action``)
2. ``cuda_post_step_mega_kernel`` + 1-warp epilogue (Fuses ``3_term_rew`` + ``4_cmd_obs``)
3. ``cuda_fused_autoreset_mega_kernel`` (Fuses ``5_ar_events`` + ``6_ar_cmd_reset`` + ``8_ar_clear``)
4. ``cuda_post_reset_obs_mega_kernel`` (Stage ``10_post_reset_obs``)

Any ineligible task or compilation failure fails closed with a clear warning
and delegates cleanly to :class:`~unilab.compiler.backends.triton_emitter.TritonStageBackend`
(or :class:`~unilab.compiler.backends.inductor_backend.InductorStageBackend` on CPU).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from unisim.dr.types import TensorResetRandomizationPayload

from unilab.compiler.backends.agent_cuda.codegen import synthesize_cuda_sources
from unilab.compiler.backends.agent_cuda.eligibility import (
    EligibilityResult,
    ResetPlan,
    check_eligibility,
)
from unilab.compiler.backends.agent_cuda.jit_cache import (
    KernelPtxasStats,
    compile_and_load_cuda_module,
    detect_sm_arch,
    inspect_ptxas_stats,
)
from unilab.compiler.backends.inductor_backend import InductorStageBackend
from unilab.compiler.backends.triton_emitter import TritonStageBackend
from unilab.compiler.config import CompileCfg
from unilab.compiler.ir import TaskIR
from unilab.compiler.tracer import CompiledBindings

if TYPE_CHECKING:
    from unilab.base.contracts.rollout import RolloutTensorBuffers

logger = logging.getLogger(__name__)


class AgentCudaStageBackend:
    """Route C hardware-specialized ``sm_XX`` CUDA C++ megakernel backend."""

    def __init__(
        self,
        ir: TaskIR,
        bindings: CompiledBindings,
        cfg: CompileCfg,
        *,
        use_fast_math: bool = True,
        warps_per_block: int = 4,
    ) -> None:
        """Analyze eligibility, synthesize CUDA C++ megakernels, and load cached extension.

        Args:
            ir: Optimized ``TaskIR`` for the environment.
            bindings: Fixed-address compiled tensor bindings.
            cfg: Compiler configuration (cache dir, RNG seed, etc.).
            use_fast_math: Enable ``--use_fast_math`` on ``nvcc`` (defaults to ``True``,
                consistent with ``jit_cache``). Enables fast FP32 transcendentals and
                ``rsqrtf`` while keeping NaN/Inf latching exact via the IEEE-754 bitwise
                exponent check ``_is_finite_f32``.
            warps_per_block: Number of 32-lane warps launched per CUDA threadblock.
        """
        self._ir = ir
        self._bindings = bindings
        self._cfg = cfg
        self._use_fast_math = bool(use_fast_math)
        self._warps_per_block = int(warps_per_block)
        self._seed = int(
            cfg.rng_seed
            if cfg.rng_seed is not None
            else (getattr(bindings.env.cfg, "seed", None) or 0)
        )

        # Fallback backend (Triton on CUDA, Inductor on CPU) — constructed lazily on demand
        # if agent_cuda is eligible, or immediately if ineligible.
        self._fallback: TritonStageBackend | InductorStageBackend | None = None
        self._mod: Any | None = None
        self._build_dir: Path | None = None
        self._generated_cuda_source: str = ""
        self._generated_cpp_source: str = ""
        self._sm_arch: str = ""

        # Persistent zero-allocation scratch & dummy buffers
        dev = bindings.device
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)

        # Sensor packing / zero-copy direct sensordata binding
        total_sw = sum(ir.sim_state.sensor_widths)
        self._packed_sensors = torch.zeros(
            (ir.num_envs, max(1, total_sw)), dtype=torch.float32, device=dev
        )
        self._sensor_slices: list[tuple[str, int, int]] = []
        off = 0
        for name, w in zip(ir.sim_state.sensor_names, ir.sim_state.sensor_widths, strict=True):
            self._sensor_slices.append((name, off, off + w))
            off += w

        self._direct_sensordata: torch.Tensor | None = None
        if self._sensor_slices:
            backend = bindings.env._backend
            caps = backend.get_tensor_capabilities()
            if "sensordata" in caps.state_fields:
                try:
                    sd = backend.get_state_views(("sensordata",), device=dev)["sensordata"]
                    if (
                        sd.ndim == 2
                        and sd.shape == (ir.num_envs, total_sw)
                        and sd.dtype == torch.float32
                        and sd.is_contiguous()
                    ):
                        base_ptr = sd.data_ptr()
                        elem_bytes = sd.element_size()
                        if all(
                            (sv := backend.get_sensor_view(name, device=dev)).dtype == torch.float32
                            and sv.shape == (ir.num_envs, s1 - s0)
                            and sv.stride() == (total_sw, 1)
                            and sv.data_ptr() == base_ptr + s0 * elem_bytes
                            for name, s0, s1 in self._sensor_slices
                        ):
                            self._direct_sensordata = sd
                except Exception:
                    self._direct_sensordata = None

        # Pre-resolve 1D contiguous constants once (zero per-step allocations!)
        self._def_jpos_1d = (
            bindings.default_joint_pos[0].contiguous()
            if bindings.default_joint_pos is not None
            else self._dummy_f32
        )
        self._def_jvel_1d = (
            bindings.default_joint_vel[0].contiguous()
            if bindings.default_joint_vel is not None
            else self._dummy_f32
        )
        self._soft_lim_contig = (
            bindings.soft_joint_limits.contiguous()
            if bindings.soft_joint_limits is not None
            else self._dummy_f32
        )
        self._pose_weights = next(
            (
                bindings.reward_aux_tensors[r.name].contiguous()
                for r in ir.active_rewards()
                if r.kind == "weighted_pose"
            ),
            self._dummy_f32,
        )
        if ir.actions and ir.actions[0].kind != "opaque":
            aname = ir.actions[0].name
            off_t = bindings.action_offset_tensors[aname]
            self._action_offset_1d = (
                off_t[0].contiguous() if off_t.ndim == 2 else off_t.contiguous()
            )
            sc_t = bindings.action_scale_tensors.get(aname)
            self._action_scale_1d = (
                (sc_t[0].contiguous() if sc_t.ndim == 2 else sc_t.contiguous())
                if sc_t is not None
                else self._dummy_f32
            )
            cl_t = bindings.action_clip_tensors.get(aname)
            self._action_clip_contig = (
                (cl_t[0].contiguous() if cl_t.ndim == 3 else cl_t.contiguous())
                if cl_t is not None
                else self._dummy_f32
            )
        else:
            self._action_offset_1d = self._dummy_f32
            self._action_scale_1d = self._dummy_f32
            self._action_clip_contig = self._dummy_f32

        # Adaptive failure histogram & CDF scratch (fixed address, zero alloc!)
        mc = bindings.motion_cmd
        ts = getattr(mc, "tensor_sampler", None) if mc is not None else None
        bin_count = int(ts.bin_count) if ts is not None else 1
        self._fail_counts = torch.zeros((max(1, bin_count),), dtype=torch.int32, device=dev)
        self._any_term_flag = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._adaptive_cdf_buf = torch.zeros((max(1, bin_count),), dtype=torch.float32, device=dev)

        # Fused autoreset persistent carriers (populated below if reset_plan.eligible)
        self._reset_qpos: torch.Tensor | None = None
        self._reset_qvel: torch.Tensor | None = None
        self._dr_body_ipos: torch.Tensor | None = None
        self._dr_geom_friction: torch.Tensor | None = None
        self._def_geom_friction_2d: torch.Tensor = self._dummy_f32
        self._dr_payload: TensorResetRandomizationPayload | None = None

        # Strict fail-closed eligibility analysis
        self._eligibility: EligibilityResult = check_eligibility(ir, bindings)
        self._reset_plan: ResetPlan = self._eligibility.reset_plan

        if not self._eligibility.eligible:
            logger.warning(
                "AgentCudaStageBackend falling back for %s: %s",
                ir.task_signature,
                self._eligibility.reason,
            )
            self._init_fallback()
            return

        # Synthesize & JIT-compile hardware-specialized CUDA C++ kernels
        try:
            self._sm_arch = detect_sm_arch(dev)
            root_ids_tuple: tuple[int, ...] = (
                tuple(int(x) for x in bindings.tracked_body_root_ids_tensor.detach().cpu().tolist())
                if bindings.tracked_body_root_ids_tensor is not None
                else ()
            )
            sources = synthesize_cuda_sources(
                ir,
                self._reset_plan,
                seed=self._seed,
                tracked_body_root_ids=root_ids_tuple,
                warps_per_block=self._warps_per_block,
            )
            self._generated_cuda_source = sources.cuda_source
            self._generated_cpp_source = sources.cpp_source

            # Fold reset_plan structure + seed into the content hash for disk caching
            combined_sig = json.dumps(
                {
                    "ir_hash": ir.content_hash(),
                    "seed": self._seed & 0x7FFFFFFF,
                    "warps_per_block": self._warps_per_block,
                    "lazy_metrics": bool(ir.lazy_metrics),
                    "reset_plan": self._reset_plan.signature_payload(),
                    "jdb_range": (
                        list(ir.motion_ref.joint_default_position_range)
                        if ir.motion_ref is not None
                        else [0.0, 0.0]
                    ),
                    "root_ids": root_ids_tuple,
                },
                sort_keys=True,
            ).encode("utf-8")
            full_ir_hash = hashlib.sha256(combined_sig).hexdigest()[:20]

            self._mod, self._build_dir = compile_and_load_cuda_module(
                cache_root=cfg.resolved_cache_dir() / "agent_cuda",
                ir_hash=full_ir_hash,
                sm_arch=self._sm_arch,
                cpp_source=sources.cpp_source,
                cuda_source=sources.cuda_source,
                use_fast_math=self._use_fast_math,
            )
            if self._reset_plan.eligible:
                self._init_fused_autoreset_buffers()
        except Exception as exc:
            logger.warning(
                "AgentCudaStageBackend CUDA C++ synthesis/compilation failed for %s (%s); "
                "falling back to Triton/Inductor backend",
                ir.task_signature,
                exc,
            )
            self._mod = None
            self._reset_plan = ResetPlan(eligible=False, reason=f"compilation failed: {exc}")
            self._init_fallback()

    def _init_fallback(self) -> None:
        if self._fallback is None:
            if self._bindings.device.type == "cuda":
                self._fallback = TritonStageBackend(self._ir, self._bindings, self._cfg)
            else:
                self._fallback = InductorStageBackend(self._ir, self._bindings, self._cfg)

    def _init_fused_autoreset_buffers(self) -> None:
        """Preallocate fixed-address reset_qpos, reset_qvel, and DR payload tables."""
        env = self._bindings.env
        dev = self._bindings.device
        n = self._ir.num_envs
        backend = env._backend
        rp = self._reset_plan

        def_qpos = torch.tensor(
            backend.get_default_qpos().tolist(), dtype=torch.float32, device=dev
        )
        def_qvel = torch.tensor(backend.get_init_qvel().tolist(), dtype=torch.float32, device=dev)
        self._reset_qpos = def_qpos.unsqueeze(0).expand(n, -1).clone().contiguous()
        self._reset_qvel = def_qvel.unsqueeze(0).expand(n, -1).clone().contiguous()

        payload_kwargs: dict[str, Any] = {}
        if rp.needs_body_ipos_dr:
            def_ipos = torch.tensor(
                backend.get_reset_term_default("body_ipos").tolist(),
                dtype=torch.float32,
                device=dev,
            )
            self._dr_body_ipos = def_ipos.unsqueeze(0).expand(n, -1, -1).clone().contiguous()
            payload_kwargs["body_ipos"] = self._dr_body_ipos

        if rp.needs_geom_friction_dr:
            def_fric = torch.tensor(
                backend.get_reset_term_default("geom_friction").tolist(),
                dtype=torch.float32,
                device=dev,
            )
            self._def_geom_friction_2d = def_fric.contiguous()
            self._dr_geom_friction = (
                self._def_geom_friction_2d.unsqueeze(0).expand(n, -1, -1).clone().contiguous()
            )
            payload_kwargs["geom_friction"] = self._dr_geom_friction

        self._dr_payload = (
            TensorResetRandomizationPayload(**payload_kwargs) if payload_kwargs else None
        )

    @property
    def backend_name(self) -> str:
        """Return ``'agent_cuda'``."""
        return "agent_cuda"

    @property
    def is_native_active(self) -> bool:
        """Whether custom synthesized CUDA C++ kernels are active (not fallen back)."""
        return self._mod is not None

    @property
    def eligibility(self) -> EligibilityResult:
        """Return the fail-closed eligibility analysis result."""
        return self._eligibility

    @property
    def reset_plan(self) -> ResetPlan:
        """Return the fused autoreset lowering plan."""
        return self._reset_plan

    @property
    def supports_fused_autoreset(self) -> bool:
        """Whether ``run_fused_autoreset_prep`` replaces Stages 5+6+7+8."""
        return self._mod is not None and self._reset_plan.eligible

    @property
    def generated_cuda_source(self) -> str:
        """Return the synthesized CUDA C++ kernel source code."""
        return self._generated_cuda_source

    @property
    def sm_arch(self) -> str:
        """Return the target CUDA SM architecture (e.g. ``'sm_89'``)."""
        return self._sm_arch

    def inspect_ptxas(self) -> list[KernelPtxasStats]:
        """Compile device kernels with ``nvcc --ptxas-options=-v`` and return stats."""
        if not self._generated_cuda_source:
            return []
        return inspect_ptxas_stats(
            self._generated_cuda_source,
            sm_arch=self._sm_arch or None,
            use_fast_math=self._use_fast_math,
        )

    def invalidate_buffers(self) -> None:
        """Re-seed persistent scratch buffers (e.g. after external reset baseline change)."""
        self._fail_counts.zero_()
        self._any_term_flag.zero_()
        if self._mod is not None and self._reset_plan.eligible:
            self._init_fused_autoreset_buffers()

    def _pack_sensors(self) -> torch.Tensor:
        if self._direct_sensordata is not None:
            return self._direct_sensordata
        if not self._sensor_slices:
            return self._packed_sensors
        read_plan = self._bindings.env.scene.read_plan
        assert read_plan is not None
        robot = self._bindings.env.scene["robot"]
        views = read_plan.sensor_tensor_views(robot, self._ir.sim_state.sensor_names).values
        for name, s0, s1 in self._sensor_slices:
            self._packed_sensors[:, s0:s1].copy_(views[name])
        return self._packed_sensors

    def _body_ptrs(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        ir = self._ir
        b = self._bindings
        if ir.sim_state.use_direct_kinematics:
            assert (
                b.xpos_view is not None
                and b.xquat_view is not None
                and b.cvel_view is not None
                and b.subtree_com_view is not None
                and b.tracked_body_ids_tensor is not None
                and b.tracked_body_root_ids_tensor is not None
            )
            return (
                b.xpos_view,
                b.xquat_view,
                b.cvel_view,
                b.subtree_com_view,
                b.tracked_body_ids_tensor,
                b.tracked_body_root_ids_tensor,
                self._dummy_f32,
                self._dummy_f32,
                self._dummy_f32,
                self._dummy_f32,
                int(b.xpos_view.shape[1]),
            )
        read_plan = b.env.scene.read_plan
        assert read_plan is not None
        robot = b.env.scene["robot"]
        view = read_plan.body_tensor_view(robot, ir.sim_state.tracked_body_names)
        assert view.pos_w is not None and view.quat_w is not None
        lin = view.lin_vel_w if view.lin_vel_w is not None else self._dummy_f32
        ang = view.ang_vel_w if view.ang_vel_w is not None else self._dummy_f32
        return (
            self._dummy_f32,
            self._dummy_f32,
            self._dummy_f32,
            self._dummy_f32,
            self._dummy_i64,
            self._dummy_i64,
            view.pos_w.contiguous(),
            view.quat_w.contiguous(),
            lin.contiguous(),
            ang.contiguous(),
            1,
        )

    def run_pre_step_action(self, buffers: RolloutTensorBuffers) -> None:
        """Launch Stage 0 ``cuda_action_process_kernel`` (1 warp/env)."""
        if self._mod is None:
            assert self._fallback is not None
            self._fallback.run_pre_step_action(buffers)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        am = env.action_manager
        act_ir = ir.actions[0]
        term: Any = am.get_term(act_ir.name)
        jdb = b.motion_cmd.joint_default_bias if b.motion_cmd is not None else self._dummy_f32
        prev_raw = getattr(term, "_previous_raw_actions", self._dummy_f32)
        assert b.encoder_bias is not None
        self._mod.launch_action_process(
            buffers.action,
            am._prev_prev_action,
            am._prev_action,
            am._action,
            term._raw_actions,
            prev_raw,
            term._processed_actions,
            self._action_offset_1d,
            self._action_scale_1d,
            self._action_clip_contig,
            b.encoder_bias,
            jdb,
            env._control,
            buffers.finite_ok.view(torch.uint8),
            ir.num_envs,
        )

    def run_post_step_term_rew(self, buffers: RolloutTensorBuffers) -> None:
        """Launch unified ``cuda_post_step_mega_kernel`` fusing Stages 3 + 4!"""
        if self._mod is None:
            assert self._fallback is not None
            self._fallback.run_post_step_term_rew(buffers)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None and env._state is not None
        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        (
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            nb_all,
        ) = self._body_ptrs()
        sensors = self._pack_sensors()
        mc = b.motion_cmd
        ts = getattr(mc, "tensor_sampler", None) if mc is not None else None
        vc = b.velocity_cmd
        gc = b.gait_context
        do_adaptive = int(ts is not None and ts.mode == "adaptive")
        num_frames = int(ts.num_frames) if ts is not None else 1
        bin_count = int(ts.bin_count) if ts is not None else 1
        adaptive_alpha = float(ts.adaptive_alpha) if ts is not None else 0.0
        if ir.has_dynamic_reward_weights and hasattr(
            env.reward_manager, "refresh_weight_tensor_from_cfg"
        ):
            env.reward_manager.refresh_weight_tensor_from_cfg()
        step_rew_t = env.reward_manager._step_reward if ir.rewards else self._dummy_f32
        assert (
            b.encoder_bias is not None
            and b.reward_weights_tensor is not None
            and b.env_origins is not None
            and b.prng_step_counter is not None
        )
        self._mod.launch_post_step_mega(
            qpos,
            qvel,
            int(qpos.stride(0)),
            int(qvel.stride(0)),
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            sensors,
            int(sensors.stride(0)),
            env.episode_length_buf,
            env._state.info["steps"],
            buffers.terminated.view(torch.uint8),
            buffers.truncated.view(torch.uint8),
            buffers.done.view(torch.uint8),
            buffers.reward,
            step_rew_t,
            buffers.finite_ok.view(torch.uint8),
            env.action_manager._action,
            env.action_manager._prev_action,
            env.action_manager._prev_prev_action,
            self._def_jpos_1d,
            self._def_jvel_1d,
            self._soft_lim_contig,
            b.encoder_bias,
            mc.joint_default_bias if mc is not None else self._dummy_f32,
            b.reward_weights_tensor,
            self._pose_weights,
            b.env_origins,
            b.prng_step_counter,
            buffers.next_obs_actor,
            buffers.next_obs_critic,
            buffers.obs_actor,
            buffers.obs_critic,
            mc._motion_features if mc is not None else self._dummy_f32,
            int(mc._motion_features.stride(0)) if mc is not None else 1,
            ts._frame_clip_ends if ts is not None else self._dummy_i32,
            mc.time_steps if mc is not None else self._dummy_i32,
            mc.current_clip_end_frames if mc is not None else self._dummy_i32,
            mc._motion_data.joint_pos if mc is not None else self._dummy_f32,
            mc._motion_data.joint_vel if mc is not None else self._dummy_f32,
            mc._motion_data.body_pos_w if mc is not None else self._dummy_f32,
            mc._body_pos_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_quat_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_ang_vel_w if mc is not None else self._dummy_f32,
            mc._command if mc is not None else self._dummy_f32,
            mc._robot_body_pos_w if mc is not None else self._dummy_f32,
            mc._robot_body_quat_w if mc is not None else self._dummy_f32,
            mc._robot_body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._robot_body_ang_vel_w if mc is not None else self._dummy_f32,
            mc.body_pos_relative_w if mc is not None else self._dummy_f32,
            mc.body_quat_relative_w if mc is not None else self._dummy_f32,
            mc.motion_anchor_pos_b if mc is not None else self._dummy_f32,
            mc.motion_anchor_ori_b if mc is not None else self._dummy_f32,
            mc.robot_body_pos_b if mc is not None else self._dummy_f32,
            mc.robot_body_ori_b if mc is not None else self._dummy_f32,
            self._fail_counts,
            self._any_term_flag,
            ts._bin_failed if ts is not None else self._dummy_f32,
            vc.command if vc is not None else self._dummy_f32,
            gc.phase if gc is not None else self._dummy_f32,
            ir.num_envs,
            nb_all,
            num_frames,
            bin_count,
            adaptive_alpha,
            do_adaptive,
        )
        if gc is not None:
            gc.last_counter = env.common_step_counter
        # Zero-cost pointer-identity mirror guard (0 ops when aliased!)
        if env.reset_terminated.data_ptr() != buffers.terminated.data_ptr():
            env.reset_terminated.copy_(buffers.terminated)
        if env.reset_time_outs.data_ptr() != buffers.truncated.data_ptr():
            env.reset_time_outs.copy_(buffers.truncated)
        if env.reset_buf.data_ptr() != buffers.done.data_ptr():
            env.reset_buf.copy_(buffers.done)
        if env.termination_manager._terminated_buf.data_ptr() != buffers.terminated.data_ptr():
            env.termination_manager._terminated_buf.copy_(buffers.terminated)
        if env.termination_manager._truncated_buf.data_ptr() != buffers.truncated.data_ptr():
            env.termination_manager._truncated_buf.copy_(buffers.truncated)
        if env.termination_manager._dones_buf.data_ptr() != buffers.done.data_ptr():
            env.termination_manager._dones_buf.copy_(buffers.done)
        if env.reward_buf.data_ptr() != buffers.reward.data_ptr():
            env.reward_buf.copy_(buffers.reward)

    def run_post_step_cmd_obs(self, buffers: RolloutTensorBuffers) -> None:
        """No-op when native CUDA megakernel is active (already fused into Stage 3+4!)."""
        if self._mod is None:
            assert self._fallback is not None
            self._fallback.run_post_step_cmd_obs(buffers)
            return

    def run_fused_autoreset_prep(
        self,
        buffers: RolloutTensorBuffers,
        reset_mask: torch.Tensor,
    ) -> bool:
        """Fuse Stages 5+6+8 into 1 early-exit CUDA C++ megakernel + direct sim commit."""
        del buffers
        if not self.supports_fused_autoreset:
            return False
        assert self._mod is not None
        assert self._reset_qpos is not None and self._reset_qvel is not None
        b = self._bindings
        env = b.env
        mc = b.motion_cmd
        assert mc is not None and env._state is not None
        ts = mc.tensor_sampler
        am = env.action_manager
        act_term: Any = am.get_term(self._ir.actions[0].name)
        prev_raw = getattr(act_term, "_previous_raw_actions", self._dummy_f32)
        assert (
            b.env_origins is not None
            and b.prng_step_counter is not None
            and b.encoder_bias is not None
        )
        self._mod.launch_fused_autoreset(
            reset_mask.contiguous().view(torch.uint8),
            mc._motion_features,
            int(mc._motion_features.stride(0)),
            ts._frame_clip_ends,
            ts._bin_failed,
            ts._adaptive_kernel,
            self._adaptive_cdf_buf,
            b.env_origins,
            self._soft_lim_contig,
            b.prng_step_counter,
            mc.time_steps,
            mc.current_clip_end_frames,
            mc._motion_data.joint_pos,
            mc._motion_data.joint_vel,
            mc._motion_data.body_pos_w,
            mc._body_pos_w,
            mc._motion_data.body_quat_w,
            mc._motion_data.body_lin_vel_w,
            mc._motion_data.body_ang_vel_w,
            mc._command,
            mc.joint_default_bias,
            self._reset_qpos,
            self._reset_qvel,
            b.encoder_bias,
            self._dr_body_ipos if self._dr_body_ipos is not None else self._dummy_f32,
            self._dr_geom_friction if self._dr_geom_friction is not None else self._dummy_f32,
            self._def_geom_friction_2d,
            env.episode_length_buf,
            env._state.info["steps"],
            env._control,
            am._action,
            am._prev_action,
            am._prev_prev_action,
            act_term._raw_actions,
            prev_raw,
            self._ir.num_envs,
        )
        # Single public SimBackend commit (skips PackedResetTransaction staging overhead!)
        env._backend.set_state_tensor_mask(
            reset_mask,
            self._reset_qpos,
            self._reset_qvel,
            self._dr_payload,
            full_refresh=False,
        )
        return True

    def run_masked_reset_prep(
        self,
        buffers: RolloutTensorBuffers,
        reset_mask: torch.Tensor,
        *,
        frames: torch.Tensor | None = None,
    ) -> bool:
        """Warp-cooperative masked MotionCommand reset-prep (fallback if DR isn't fused)."""
        if self._mod is None:
            assert self._fallback is not None
            return self._fallback.run_masked_reset_prep(buffers, reset_mask, frames=frames)
        mc = self._bindings.motion_cmd
        if mc is None or frames is None or not hasattr(self._mod, "launch_masked_reset_prep"):
            return False
        b = self._bindings
        assert b.env_origins is not None and b.prng_step_counter is not None
        jdb = (
            mc.joint_default_bias
            if getattr(mc, "joint_default_bias", None) is not None
            else self._dummy_f32
        )
        self._mod.launch_masked_reset_prep(
            reset_mask.contiguous().view(torch.uint8),
            frames.contiguous(),
            mc._motion_features,
            int(mc._motion_features.stride(0)),
            b.env_origins,
            self._soft_lim_contig,
            b.prng_step_counter,
            mc._reset_joint_values_scratch,
            mc._reset_packet_velocity,
            mc._reset_root_state_scratch,
            mc._motion_data.joint_pos,
            mc._motion_data.joint_vel,
            mc._motion_data.body_pos_w,
            mc._motion_data.body_quat_w,
            mc._motion_data.body_lin_vel_w,
            mc._motion_data.body_ang_vel_w,
            mc._body_pos_w,
            mc._command,
            jdb,
            self._ir.num_envs,
        )
        return True

    def run_post_reset_refresh(
        self, buffers: RolloutTensorBuffers, reset_mask: torch.Tensor
    ) -> None:
        """Launch Stage 10 early-exit warp-cooperative ``cuda_post_reset_obs_mega_kernel``."""
        if self._mod is None:
            assert self._fallback is not None
            self._fallback.run_post_reset_refresh(buffers, reset_mask)
            return
        ir = self._ir
        b = self._bindings
        env = b.env
        read_plan = env.scene.read_plan
        assert read_plan is not None
        qpos = b.qpos_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qpos"]
        qvel = b.qvel_view if ir.sim_state.use_direct_kinematics else read_plan._packet["qvel"]
        (
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            nb_all,
        ) = self._body_ptrs()
        sensors = self._pack_sensors()
        mc = b.motion_cmd
        vc = b.velocity_cmd
        gc = b.gait_context
        assert b.encoder_bias is not None and b.prng_step_counter is not None
        self._mod.launch_post_reset_obs(
            reset_mask.contiguous().view(torch.uint8),
            qpos,
            qvel,
            int(qpos.stride(0)),
            int(qvel.stride(0)),
            xpos,
            xquat,
            cvel,
            scom,
            bids,
            rids,
            in_bpos,
            in_bquat,
            in_blin,
            in_bang,
            sensors,
            int(sensors.stride(0)),
            env.action_manager._action,
            self._def_jpos_1d,
            self._def_jvel_1d,
            b.encoder_bias,
            mc.joint_default_bias if mc is not None else self._dummy_f32,
            b.prng_step_counter,
            buffers.obs_actor,
            buffers.obs_critic,
            buffers.finite_ok.view(torch.uint8),
            mc._motion_data.body_pos_w if mc is not None else self._dummy_f32,
            mc._body_pos_w if mc is not None else self._dummy_f32,
            mc._motion_data.body_quat_w if mc is not None else self._dummy_f32,
            mc._command if mc is not None else self._dummy_f32,
            mc._robot_body_pos_w if mc is not None else self._dummy_f32,
            mc._robot_body_quat_w if mc is not None else self._dummy_f32,
            mc._robot_body_lin_vel_w if mc is not None else self._dummy_f32,
            mc._robot_body_ang_vel_w if mc is not None else self._dummy_f32,
            mc.body_pos_relative_w if mc is not None else self._dummy_f32,
            mc.body_quat_relative_w if mc is not None else self._dummy_f32,
            mc.motion_anchor_pos_b if mc is not None else self._dummy_f32,
            mc.motion_anchor_ori_b if mc is not None else self._dummy_f32,
            mc.robot_body_pos_b if mc is not None else self._dummy_f32,
            mc.robot_body_ori_b if mc is not None else self._dummy_f32,
            vc.command if vc is not None else self._dummy_f32,
            gc.phase if gc is not None else self._dummy_f32,
            ir.num_envs,
            nb_all,
        )

    def run_copy_next_to_obs(self, buffers: RolloutTensorBuffers) -> None:
        """Vectorized ``float4`` copy from ``next_obs_*`` into ``obs_*``."""
        if self._mod is None:
            buffers.obs_actor.copy_(buffers.next_obs_actor)
            if self._ir.has_separate_critic:
                buffers.obs_critic.copy_(buffers.next_obs_critic)
            return
        self._mod.launch_copy_f32_vec4(buffers.next_obs_actor, buffers.obs_actor)
        if self._ir.has_separate_critic:
            self._mod.launch_copy_f32_vec4(buffers.next_obs_critic, buffers.obs_critic)


__all__ = ["AgentCudaStageBackend"]
