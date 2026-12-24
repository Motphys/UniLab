"""Tests for Route C: AI-Agent Hardware-Specialized CUDA C++ Megakernel Backend."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from unilab.base.contracts.rollout import CompiledRolloutEnv
from unilab.base.env_factory import make_registry_env
from unilab.compiler import (
    CompileCfg,
    optimize_task_ir,
    trace_task_ir,
    verify_capture,
    verify_compiled_vs_reference,
)
from unilab.compiler.backends.agent_cuda import (
    check_eligibility,
    compute_cache_key,
    parse_ptxas_output,
)
from unilab.compiler.backends.agent_cuda_backend import AgentCudaStageBackend
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv
from unilab.utils.math import quat_apply

CONF_ROOT = Path(__file__).parents[2] / "src" / "unilab" / "conf"


def _make_env(
    task: str, backend: str, num_envs: int, env_cfg_override: dict[str, Any]
) -> ManagerBasedRlEnv:
    return cast(
        ManagerBasedRlEnv,
        make_registry_env(task, backend, num_envs, env_cfg_override=env_cfg_override),
    )


@pytest.fixture(scope="module")
def agent_cuda_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Share one content-addressed JIT cache across all tests in this module."""
    return str(tmp_path_factory.mktemp("agent_cuda_cache"))


def _compose_env_cfg(algo: str, task: str, *, include_reward_block: bool = True) -> dict[str, Any]:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str((CONF_ROOT / algo).resolve()), version_base="1.3"):
        cfg = compose("config", overrides=[f"task={task}"])
    env_cfg = OmegaConf.to_container(cfg.env, resolve=True)
    assert isinstance(env_cfg, dict)
    if include_reward_block and "reward" in cfg and cfg.reward is not None:
        env_cfg["rewards"] = OmegaConf.to_container(cfg.reward, resolve=True)
    return cast(dict[str, Any], env_cfg)


def _disable_noise_and_dr(env_cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(env_cfg)
    for gcfg in (out.get("observations") or {}).values():
        if isinstance(gcfg, dict):
            gcfg["enable_corruption"] = False
    out["events"] = {}
    return out


# ---------------------------------------------------------------------------
# 1. Pure unit tests: ptxas parser, cache keys, fail-closed eligibility
# ---------------------------------------------------------------------------


def test_parse_ptxas_output_and_cache_key_determinism() -> None:
    sample = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z26cuda_post_step_mega_kernelPKf' for 'sm_89'
ptxas info    : Function properties for _Z26cuda_post_step_mega_kernelPKf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 56 registers, used 0 barriers, 896 bytes cmem[0]
ptxas info    : Compiling entry function '_Z26cuda_action_process_kernelPKf' for 'sm_89'
ptxas info    : Function properties for _Z26cuda_action_process_kernelPKf
    16 bytes stack frame, 4 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 32 registers, used 0 barriers, 128 bytes smem, 468 bytes cmem[0]
"""
    stats = parse_ptxas_output(sample)
    assert len(stats) == 2
    assert stats[0].kernel_name == "_Z26cuda_post_step_mega_kernelPKf"
    assert stats[0].registers == 56
    assert stats[0].stack_frame_bytes == 0
    assert stats[0].spill_stores_bytes == 0
    assert stats[0].spill_loads_bytes == 0
    assert stats[0].smem_bytes == 0
    assert stats[0].cmem_bytes == 896

    assert stats[1].registers == 32
    assert stats[1].stack_frame_bytes == 16
    assert stats[1].spill_stores_bytes == 4
    assert stats[1].spill_loads_bytes == 8
    assert stats[1].smem_bytes == 128

    k1 = compute_cache_key("abc1234567890", "sm_89", "cu_src", "cpp_src", ("-O3",))
    k2 = compute_cache_key("abc1234567890", "sm_89", "cu_src", "cpp_src", ("-O3",))
    k3 = compute_cache_key("abc1234567890", "sm_89", "cu_src_v2", "cpp_src", ("-O3",))
    k4 = compute_cache_key("abc1234567890", "sm_90", "cu_src", "cpp_src", ("-O3",))
    assert k1 == k2
    assert k1 != k3
    assert k1 != k4


def test_cpu_mujoco_fallback_with_warning_and_parity(
    caplog: pytest.LogCaptureFixture, agent_cuda_cache_dir: str
) -> None:
    """On CPU (MuJoCo), agent_cuda fails closed with a warning and matches eager."""
    base_cfg = _disable_noise_and_dr(_compose_env_cfg("flashsac", "g1_motion_tracking/mujoco"))
    ref_cfg = copy.deepcopy(base_cfg)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(base_cfg)
    cmp_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": False,
        "cache_dir": agent_cuda_cache_dir,
    }

    with caplog.at_level(logging.WARNING):
        cmp_env = _make_env("G1MotionTracking", "mujoco", 4, cmp_cfg)
    ref_env = _make_env("G1MotionTracking", "mujoco", 4, ref_cfg)
    try:
        assert isinstance(cmp_env, CompiledRolloutEnv)
        assert cmp_env.compiled_runtime is not None
        sb = cmp_env.compiled_runtime.stage_backend
        assert isinstance(sb, AgentCudaStageBackend)
        assert sb.backend_name == "agent_cuda"
        assert sb.is_native_active is False
        assert sb.supports_fused_autoreset is False
        assert any("falling back" in rec.message for rec in caplog.records)

        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=4, atol=1.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
    finally:
        cmp_env.close()
        ref_env.close()


# ---------------------------------------------------------------------------
# 2. CUDA (MJWarp): Strict differential parity, ptxas, NaN/Inf, capture
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for agent_cuda tests")
@pytest.mark.parametrize("lazy_metrics", [True, False])
def test_g1_motion_tracking_mjwarp_differential_parity_and_ptxas(
    lazy_metrics: bool, agent_cuda_cache_dir: str
) -> None:
    """Verify strict zero-noise parity vs Tier 0 eager (all 9 active rewards + _step_reward)."""
    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    nodr_cfg = _disable_noise_and_dr(full_cfg)

    ref_cfg = copy.deepcopy(nodr_cfg)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(nodr_cfg)
    cmp_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": True,
        "lazy_metrics": lazy_metrics,
        "cache_dir": agent_cuda_cache_dir,
    }

    ref_env = _make_env("G1MotionTracking", "mjwarp", 32, ref_cfg)
    cmp_env = _make_env("G1MotionTracking", "mjwarp", 32, cmp_cfg)
    try:
        assert cmp_env.compiled_runtime is not None
        sb = cmp_env.compiled_runtime.stage_backend
        assert isinstance(sb, AgentCudaStageBackend)
        assert sb.is_native_active is True
        assert sb.supports_fused_autoreset is True

        # Verify ptxas stats: zero spills, zero stack frame, <= 64 regs/thread!
        if lazy_metrics:
            ptxas = sb.inspect_ptxas()
            assert len(ptxas) >= 5
            for st in ptxas:
                assert st.spill_stores_bytes == 0, st
                assert st.spill_loads_bytes == 0, st
                assert st.stack_frame_bytes == 0, st
                assert st.registers <= 64, st

        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=8, atol=2.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
        assert rep.max_obs_actor_err <= 2.0e-4
        assert rep.max_obs_critic_err <= 2.0e-4
        assert rep.max_next_obs_actor_err <= 2.0e-4
        assert rep.max_next_obs_critic_err <= 2.0e-4
        assert rep.max_reward_err <= 1.0e-5
        assert rep.terminated_mismatches == 0
        assert rep.truncated_mismatches == 0
        assert rep.nan_detected_correctly is True

        # Verify live per-term reward_manager._step_reward parity!
        step_rew_err = float(
            (cmp_env.reward_manager._step_reward - ref_env.reward_manager._step_reward)
            .abs()
            .max()
            .item()
        )
        assert step_rew_err <= 1.0e-5, f"_step_reward mismatch: {step_rew_err}"

        # Also verify +Inf injection latches finite_ok=False (fast-math-safe IEEE bit check!)
        buf = cmp_env.rollout_buffers
        buf.finite_ok.fill_(True)
        inf_act = torch.zeros_like(buf.action)
        inf_act[3, 7] = float("inf")
        buf.action.copy_(inf_act)
        sb.run_pre_step_action(buf)
        assert bool(buf.finite_ok.item()) is False
        buf.finite_ok.fill_(True)
        buf.action.zero_()
        sb.run_pre_step_action(buf)
        assert bool(buf.finite_ok.item()) is True
    finally:
        cmp_env.close()
        ref_env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for agent_cuda tests")
def test_g1_motion_tracking_mjwarp_fused_autoreset_edge_fuzzing(
    agent_cuda_cache_dir: str,
) -> None:
    """Fuzz k_done in {0, 1, 92, 2048} checking DR ranges, qpos/qvel encoding & clearing."""
    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    full_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": True,
        "cache_dir": agent_cuda_cache_dir,
    }
    num_envs = 2048
    env = _make_env("G1MotionTracking", "mjwarp", num_envs, full_cfg)
    try:
        rt = env.compiled_runtime
        assert rt is not None
        sb = rt.stage_backend
        assert isinstance(sb, AgentCudaStageBackend)
        assert sb.supports_fused_autoreset is True

        env.seed(2026)
        env.reset_in_place()
        buf = env.rollout_buffers
        mc = rt.bindings.motion_cmd
        assert mc is not None and env._state is not None
        am = env.action_manager
        act_term: Any = am.get_term(rt.ir.actions[0].name)

        # Fetch canonical defaults & metadata from reset plan
        rp = sb.reset_plan
        assert rp.needs_body_ipos_dr and rp.needs_geom_friction_dr
        torso_bid = rp.base_com[0].backend_body_ids[0]
        def_torso_ipos = torch.tensor(
            rp.base_com[0].default_ipos[0], dtype=torch.float32, device=env.device
        )
        foot_gids = torch.tensor(
            rp.geom_friction[0].backend_geom_ids, dtype=torch.int64, device=env.device
        )
        soft_lim = rt.bindings.soft_joint_limits
        assert soft_lim is not None

        for k_done in (0, 1, 92, num_envs):
            # Populate non-zero sentinels on counters/controls/actions/encoder_bias
            env.episode_length_buf.fill_(17)
            env._state.info["steps"].fill_(17)
            env._control.fill_(1.25)
            am._action.fill_(0.5)
            am._prev_action.fill_(0.25)
            am._prev_prev_action.fill_(-0.25)
            act_term._raw_actions.fill_(0.5)
            act_term._previous_raw_actions.fill_(0.1)
            assert rt.bindings.encoder_bias is not None
            old_eb = rt.bindings.encoder_bias.clone()
            old_ts = mc.time_steps.clone()

            # Build exact k_done mask
            reset_mask = torch.zeros((num_envs,), dtype=torch.bool, device=env.device)
            if k_done > 0:
                perm = torch.randperm(num_envs, device=env.device)[:k_done]
                reset_mask[perm] = True
            keep_mask = ~reset_mask

            # Advance prng counter so each k_done draws independent streams
            assert rt.bindings.prng_step_counter is not None
            rt.bindings.prng_step_counter.add_(1)

            handled = sb.run_fused_autoreset_prep(buf, reset_mask)
            assert handled is True
            rt._publish_reads()
            sb.run_post_reset_refresh(buf, reset_mask)
            torch.cuda.synchronize()

            # 1. Verify untouched rows stayed 100% untouched!
            if bool(keep_mask.any()):
                assert bool((env.episode_length_buf[keep_mask] == 17).all())
                assert bool((env._state.info["steps"][keep_mask] == 17).all())
                assert bool((env._control[keep_mask] == 1.25).all())
                assert bool((am._action[keep_mask] == 0.5).all())
                assert bool((am._prev_action[keep_mask] == 0.25).all())
                assert bool((am._prev_prev_action[keep_mask] == -0.25).all())
                assert bool((act_term._raw_actions[keep_mask] == 0.5).all())
                assert bool((act_term._previous_raw_actions[keep_mask] == 0.1).all())
                torch.testing.assert_close(rt.bindings.encoder_bias[keep_mask], old_eb[keep_mask])
                torch.testing.assert_close(mc.time_steps[keep_mask], old_ts[keep_mask])

            # 2. Verify reset rows were cleared & randomized strictly within configured bounds!
            if k_done > 0:
                assert bool((env.episode_length_buf[reset_mask] == 0).all())
                assert bool((env._state.info["steps"][reset_mask] == 0).all())
                assert bool((env._control[reset_mask] == 0.0).all())
                assert bool((am._action[reset_mask] == 0.0).all())
                assert bool((am._prev_action[reset_mask] == 0.0).all())
                assert bool((am._prev_prev_action[reset_mask] == 0.0).all())
                assert bool((act_term._raw_actions[reset_mask] == 0.0).all())
                assert bool((act_term._previous_raw_actions[reset_mask] == 0.0).all())

                # Sampled frames strictly in [0, num_frames)
                frames = mc.time_steps[reset_mask]
                assert int(frames.min()) >= 0
                assert int(frames.max()) < rp.num_frames

                # Encoder bias strictly in [-0.01, 0.01]
                eb_r = rt.bindings.encoder_bias[reset_mask]
                assert float(eb_r.min()) >= -0.01 - 1e-6
                assert float(eb_r.max()) <= 0.01 + 1e-6

                # base_com offset strictly in [-0.025, 0.025] x [-0.05, 0.05] x [-0.05, 0.05]
                assert sb._dr_body_ipos is not None
                com_delta = sb._dr_body_ipos[reset_mask, torso_bid, :] - def_torso_ipos[None, :]
                assert float(com_delta[:, 0].min()) >= -0.025 - 1e-6
                assert float(com_delta[:, 0].max()) <= 0.025 + 1e-6
                assert float(com_delta[:, 1].min()) >= -0.05 - 1e-6
                assert float(com_delta[:, 1].max()) <= 0.05 + 1e-6
                assert float(com_delta[:, 2].min()) >= -0.05 - 1e-6
                assert float(com_delta[:, 2].max()) <= 0.05 + 1e-6

                # foot_friction strictly in [0.3, 1.2] and shared across all 14 foot geoms per env
                assert sb._dr_geom_friction is not None
                ff = sb._dr_geom_friction[reset_mask][:, foot_gids, 0]
                assert float(ff.min()) >= 0.3 - 1e-6
                assert float(ff.max()) <= 1.2 + 1e-6
                torch.testing.assert_close(ff, ff[:, :1].expand_as(ff))

                # reset_qpos / reset_qvel semantics
                assert sb._reset_qpos is not None and sb._reset_qvel is not None
                rqpos = sb._reset_qpos[reset_mask]
                rqvel = sb._reset_qvel[reset_mask]
                qnorm = torch.linalg.vector_norm(rqpos[:, 3:7], dim=-1)
                torch.testing.assert_close(qnorm, torch.ones_like(qnorm), rtol=1e-5, atol=1e-5)
                jpos_r = rqpos[:, 7 : 7 + 29]
                assert bool((jpos_r >= soft_lim[:, 0] - 1e-6).all())
                assert bool((jpos_r <= soft_lim[:, 1] + 1e-6).all())

                # Verify root angular vel in qvel[:, 3:6] rotates back to world ang vel + range!
                ang_w = quat_apply(rqpos[:, 3:7], rqvel[:, 3:6])
                motion_ang0 = mc._motion_data.body_ang_vel_w[reset_mask, 0, :]
                ang_diff = ang_w - motion_ang0
                assert float(ang_diff[:, 0].abs().max()) <= 0.52 + 1e-4
                assert float(ang_diff[:, 1].abs().max()) <= 0.52 + 1e-4
                assert float(ang_diff[:, 2].abs().max()) <= 0.78 + 1e-4

                # Statistical checks when k_done == 2048
                if k_done == num_envs:
                    assert abs(float(ff[:, 0].mean().item()) - 0.75) < 0.03
                    assert abs(float(eb_r.mean().item())) < 0.001
                    assert abs(float(com_delta[:, 1].mean().item())) < 0.005

            # Post-reset observations are strictly finite
            assert bool(torch.isfinite(buf.obs_actor).all())
            assert bool(torch.isfinite(buf.obs_critic).all())
            assert bool(buf.finite_ok.item())
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for agent_cuda tests")
def test_g1_motion_tracking_mjwarp_capture_and_noise_stats(agent_cuda_cache_dir: str) -> None:
    """Verify CUDA graph capture (zero-alloc + replay parity) and counter-PRNG noise stats."""
    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)

    # 1. Full DR + autoreset CUDA graph capture verification (with rewards active!)
    prod_cfg = copy.deepcopy(full_cfg)
    prod_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": True,
        "cache_dir": agent_cuda_cache_dir,
    }
    penv = _make_env("G1MotionTracking", "mjwarp", 64, prod_cfg)
    try:
        penv.reset_in_place()
        cap = verify_capture(penv, num_replays=5, atol=5.0e-4)
        assert cap.passed, cap
        assert cap.addresses_stable is True
        assert cap.replay_finite is True
        assert cap.max_obs_diff <= 1.0e-4

        # Verify standalone whole-step CUDA graph capture & replay via step_with_standalone_graph
        rt = penv.compiled_runtime
        assert rt is not None
        penv.rollout_buffers.action.zero_()
        for _ in range(5):
            rt.step_with_standalone_graph()
        assert rt.step_graph_captured is True
        assert rt.graph_replays >= 3
        assert bool(penv.rollout_buffers.finite_ok.item())
        assert bool(torch.isfinite(penv.rollout_buffers.obs_actor).all())
    finally:
        penv.close()

    # 2. Statistical noise parity (clean vs noisy under identical state)
    clean_cfg = _disable_noise_and_dr(full_cfg)
    clean_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": False,
        "cache_dir": agent_cuda_cache_dir,
    }
    noisy_cfg = copy.deepcopy(full_cfg)
    noisy_cfg["events"] = {}
    noisy_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": False,
        "cache_dir": agent_cuda_cache_dir,
    }
    clean_env = _make_env("G1MotionTracking", "mjwarp", 512, clean_cfg)
    noisy_env = _make_env("G1MotionTracking", "mjwarp", 512, noisy_cfg)
    try:
        from unilab.compiler.verifier import _sync_env_initial_state

        clean_env.seed(77)
        noisy_env.seed(77)
        clean_env.reset_in_place()
        noisy_env.reset_in_place()
        _sync_env_initial_state(noisy_env, clean_env)
        act = torch.zeros((512, 29), dtype=torch.float32, device=clean_env.device)
        clean_env.rollout_buffers.action.copy_(act)
        noisy_env.rollout_buffers.action.copy_(act)
        clean_env.step_in_place()
        noisy_env.step_in_place()

        assert noisy_env.compiled_runtime is not None
        actor_group = noisy_env.compiled_runtime.ir.obs_groups[0]
        diff = noisy_env.rollout_buffers.obs_actor - clean_env.rollout_buffers.obs_actor
        ang_term = next(t for t in actor_group.terms if t.term_name == "base_ang_vel")
        ang_noise = diff[:, ang_term.offset : ang_term.offset + ang_term.width]
        assert abs(float(ang_noise.mean().item())) < 0.03
        expected_std = 0.4 / (12.0**0.5)
        assert abs(float(ang_noise.std().item()) - expected_std) < 0.03
    finally:
        noisy_env.close()
        clean_env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for agent_cuda tests")
def test_g1_walk_flat_mjwarp_fail_closed_fallback(
    caplog: pytest.LogCaptureFixture, agent_cuda_cache_dir: str
) -> None:
    """Velocity-command task fails closed to Triton with warning and passes parity."""
    wf = _disable_noise_and_dr(
        _compose_env_cfg("ppo", "g1_walk_flat/mjwarp", include_reward_block=True)
    )
    wf["rewards"].pop("feet_air_time", None)

    ref_cfg = copy.deepcopy(wf)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(wf)
    cmp_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": True,
        "cache_dir": agent_cuda_cache_dir,
    }

    ref_env = _make_env("G1WalkFlat", "mjwarp", 16, ref_cfg)
    with caplog.at_level(logging.WARNING):
        cmp_env = _make_env("G1WalkFlat", "mjwarp", 16, cmp_cfg)
    try:
        assert cmp_env.compiled_runtime is not None
        sb = cmp_env.compiled_runtime.stage_backend
        assert isinstance(sb, AgentCudaStageBackend)
        assert sb.is_native_active is False
        assert "velocity_cmd" in sb.eligibility.reason or "opaque" in sb.eligibility.reason
        assert any("falling back" in rec.message for rec in caplog.records)
        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=4, atol=2.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
    finally:
        cmp_env.close()
        ref_env.close()


def test_compile_cfg_accepts_agent_cuda() -> None:
    cfg = CompileCfg(mode="agent_cuda", whole_step_cuda_graph=True)
    cfg.validate()
    assert cfg.mode == "agent_cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for eligibility test")
def test_eligibility_checks_p0_5_invalid_subsets() -> None:
    """Verify check_eligibility rejects out-of-range body_subset / joint_subset."""
    from dataclasses import replace

    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    full_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = _make_env("G1MotionTracking", "mjwarp", 4, full_cfg)
    try:
        raw_ir, bindings = trace_task_ir(env, enable_noise=False)
        ir = optimize_task_ir(raw_ir)
        assert check_eligibility(ir, bindings).eligible is True

        # Out-of-range body_subset must fail closed
        bad_rews = list(ir.rewards)
        bad_rews[0] = replace(bad_rews[0], body_subset=(0, 99))
        bad_ir = replace(ir, rewards=tuple(bad_rews))
        res_b = check_eligibility(bad_ir, bindings)
        assert res_b.eligible is False
        assert "body_subset" in res_b.reason

        # Duplicate joint_subset must fail closed
        bad_rews2 = list(ir.rewards)
        bad_rews2[0] = replace(bad_rews2[0], joint_subset=(1, 1))
        bad_ir2 = replace(ir, rewards=tuple(bad_rews2))
        res_j = check_eligibility(bad_ir2, bindings)
        assert res_j.eligible is False
        assert "joint_subset" in res_j.reason
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for eligibility test")
def test_eligibility_p0_a_clip_wrap_and_direct_vel_fail_closed() -> None:
    """P0-A: reject truncate_on_clip_end=False and direct_kinematics_has_direct_vel=True."""
    from dataclasses import replace

    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    full_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = _make_env("G1MotionTracking", "mjwarp", 4, full_cfg)
    try:
        raw_ir, bindings = trace_task_ir(env, enable_noise=False)
        ir = optimize_task_ir(raw_ir)
        assert check_eligibility(ir, bindings).eligible is True
        assert ir.motion_ref is not None

        # (a) Clip-wrap motion command (truncate_on_clip_end=False) must fail closed
        ir_wrap = replace(ir, motion_ref=replace(ir.motion_ref, truncate_on_clip_end=False))
        res_wrap = check_eligibility(ir_wrap, bindings)
        assert res_wrap.eligible is False
        assert "truncate_on_clip_end" in res_wrap.reason

        # (b) Direct-velocity direct kinematics (e.g. mtxwarp) must fail closed
        ir_dvel = replace(
            ir,
            sim_state=replace(
                ir.sim_state,
                use_direct_kinematics=True,
                direct_kinematics_has_direct_vel=True,
            ),
        )
        res_dvel = check_eligibility(ir_dvel, bindings)
        assert res_dvel.eligible is False
        assert "direct_kinematics_has_direct_vel" in res_dvel.reason

        # (c) Velocity-command tasks fail closed cleanly
        from unilab.compiler.ir import VelocityCommandRead

        ir_vcmd = replace(
            ir,
            velocity_cmd=VelocityCommandRead(
                command_name="base_velocity",
                entity_name="robot",
                planar_dead_zone=0.1,
            ),
        )
        res_vcmd = check_eligibility(ir_vcmd, bindings)
        assert res_vcmd.eligible is False
        assert "velocity_cmd" in res_vcmd.reason
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for codegen PRNG test")
def test_prng_p0_b_distinct_domain_tags_across_stages() -> None:
    """P0-B: reset prep/autoreset uses ^ 0xA5A5A5A5u distinct from post_step and post_reset_obs."""
    from unilab.compiler.backends.agent_cuda import synthesize_cuda_sources
    from unilab.compiler.rng import counter_uniform_torch

    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    full_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = _make_env("G1MotionTracking", "mjwarp", 4, full_cfg)
    try:
        raw_ir, bindings = trace_task_ir(env, enable_noise=True)
        ir = optimize_task_ir(raw_ir)
        elig = check_eligibility(ir, bindings)
        assert elig.eligible is True and elig.reset_plan.eligible is True

        sources = synthesize_cuda_sources(ir, elig.reset_plan, seed=1234)
        src = sources.cuda_source
        # Both reset kernels must XOR 0xA5A5A5A5u; post_reset_obs XORs 0x5A5A5A5Au
        assert src.count("static_cast<uint32_t>(*step_ctr_ptr) ^ 0xA5A5A5A5u;") == 2
        assert src.count("static_cast<uint32_t>(*step_ctr_ptr) ^ 0x5A5A5A5Au;") == 1
        assert src.count("const uint32_t step_u32 = static_cast<uint32_t>(*step_ctr_ptr);") == 1

        # Verify the three domain-tagged step counters draw pairwise distinct streams
        dev = torch.device("cpu")
        base_step = 42
        s_post = torch.tensor([base_step], dtype=torch.int64, device=dev)
        s_reset = torch.tensor([base_step ^ 0xA5A5A5A5], dtype=torch.int64, device=dev)
        s_post_reset = torch.tensor([base_step ^ 0x5A5A5A5A], dtype=torch.int64, device=dev)
        u_post = counter_uniform_torch(1234, s_post, 256, 8, 0, -1.0, 1.0, device=dev)
        u_reset = counter_uniform_torch(1234, s_reset, 256, 8, 0, -1.0, 1.0, device=dev)
        u_post_reset = counter_uniform_torch(1234, s_post_reset, 256, 8, 0, -1.0, 1.0, device=dev)
        assert not torch.allclose(u_post, u_reset)
        assert not torch.allclose(u_post, u_post_reset)
        assert not torch.allclose(u_reset, u_post_reset)
    finally:
        env.close()


def test_eligibility_rejects_rocm_hip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minor 1: ROCm/HIP builds fail closed before codegen/nvcc with a clear reason."""
    from dataclasses import replace

    base_cfg = _disable_noise_and_dr(_compose_env_cfg("flashsac", "g1_motion_tracking/mujoco"))
    base_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = _make_env("G1MotionTracking", "mujoco", 4, base_cfg)
    try:
        raw_ir, bindings = trace_task_ir(env, enable_noise=False)
        ir = optimize_task_ir(raw_ir)
        cuda_like_bindings = replace(bindings, device=torch.device("cuda"))

        monkeypatch.setattr(torch.version, "hip", "6.2.41133", raising=False)
        res = check_eligibility(ir, cuda_like_bindings)
        assert res.eligible is False
        assert "ROCm/HIP" in res.reason
    finally:
        env.close()


def test_eligibility_rejects_non_contiguous_bound_tensor() -> None:
    """Minor 2: non-contiguous bound tensors fail closed before kernel compilation."""
    from dataclasses import replace

    base_cfg = _disable_noise_and_dr(_compose_env_cfg("flashsac", "g1_motion_tracking/mujoco"))
    base_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = _make_env("G1MotionTracking", "mujoco", 4, base_cfg)
    try:
        raw_ir, bindings = trace_task_ir(env, enable_noise=False)
        ir = optimize_task_ir(raw_ir)
        cuda_like_bindings = replace(
            bindings,
            device=torch.device("cuda"),
            qpos_view=bindings.qpos_view.contiguous(),
            qvel_view=bindings.qvel_view.contiguous(),
        )
        assert check_eligibility(ir, cuda_like_bindings).eligible is True

        # Non-contiguous qpos_view (strided slice) must fail closed
        non_contig_qpos = torch.zeros((4, bindings.qpos_view.shape[1] * 2), dtype=torch.float32)[
            :, ::2
        ]
        assert not non_contig_qpos.is_contiguous()
        res_q = check_eligibility(ir, replace(cuda_like_bindings, qpos_view=non_contig_qpos))
        assert res_q.eligible is False
        assert "non-contiguous" in res_q.reason
        assert "qpos_view" in res_q.reason

        # Non-contiguous encoder_bias must also fail closed
        assert bindings.encoder_bias is not None
        non_contig_eb = torch.zeros((4, bindings.encoder_bias.shape[1] * 2), dtype=torch.float32)[
            :, ::2
        ]
        assert not non_contig_eb.is_contiguous()
        res_eb = check_eligibility(ir, replace(cuda_like_bindings, encoder_bias=non_contig_eb))
        assert res_eb.eligible is False
        assert "non-contiguous" in res_eb.reason
        assert "encoder_bias" in res_eb.reason
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for agent_cuda tests")
def test_masked_reset_prep_resamples_joint_default_bias_b3_3(
    monkeypatch: pytest.MonkeyPatch, agent_cuda_cache_dir: str
) -> None:
    """B3-3: cuda_masked_reset_prep_kernel resamples joint_default_bias when reset_plan is ineligible.

    Also verifies the 16-byte alignment fallback on cuda_copy_f32_vec4_kernel.
    """
    from unilab.compiler.backends.agent_cuda import eligibility as elig_mod
    from unilab.compiler.backends.agent_cuda.eligibility import ResetPlan

    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    full_cfg["commands"]["motion"]["params"]["joint_default_position_range"] = [-0.05, 0.05]
    full_cfg["compile"] = {
        "mode": "agent_cuda",
        "whole_step_cuda_graph": False,
        "cache_dir": agent_cuda_cache_dir,
    }

    # Force reset_plan.eligible=False so runtime uses cuda_masked_reset_prep_kernel path
    monkeypatch.setattr(
        elig_mod,
        "_analyze_reset_plan",
        lambda _ir, _b: ResetPlan(eligible=False, reason="forced masked_reset_prep test"),
    )

    num_envs = 32
    env = _make_env("G1MotionTracking", "mjwarp", num_envs, full_cfg)
    try:
        rt = env.compiled_runtime
        assert rt is not None
        sb = rt.stage_backend
        assert isinstance(sb, AgentCudaStageBackend)
        assert sb.is_native_active is True
        assert sb.supports_fused_autoreset is False
        assert rt.ir.motion_ref is not None
        assert rt.ir.motion_ref.has_joint_default_bias is True
        assert rt.ir.motion_ref.joint_default_position_range == (-0.05, 0.05)

        env.reset_in_place()
        mc = rt.bindings.motion_cmd
        assert mc is not None and rt.bindings.prng_step_counter is not None

        sentinel = 9.0
        mc.joint_default_bias.fill_(sentinel)
        reset_mask = torch.arange(num_envs, device=env.device) % 2 == 0
        keep_mask = ~reset_mask
        frames = torch.zeros((num_envs,), dtype=torch.int32, device=env.device)

        handled = sb.run_masked_reset_prep(env.rollout_buffers, reset_mask, frames=frames)
        assert handled is True
        torch.cuda.synchronize()

        jdb_reset = mc.joint_default_bias[reset_mask].clone()
        jdb_keep = mc.joint_default_bias[keep_mask]
        assert bool((jdb_keep == sentinel).all())
        assert float(jdb_reset.min().item()) >= -0.05 - 1e-6
        assert float(jdb_reset.max().item()) <= 0.05 + 1e-6
        assert float(jdb_reset.std().item()) > 0.01

        # Advance PRNG step counter and confirm fresh independent draw on reset rows
        rt.bindings.prng_step_counter.add_(1)
        handled2 = sb.run_masked_reset_prep(env.rollout_buffers, reset_mask, frames=frames)
        assert handled2 is True
        torch.cuda.synchronize()
        jdb_reset2 = mc.joint_default_bias[reset_mask]
        assert not torch.allclose(jdb_reset, jdb_reset2)
        assert bool((mc.joint_default_bias[keep_mask] == sentinel).all())

        # Minor 2: verify unaligned (4-byte offset) contiguous float copy uses scalar fallback safely
        assert sb._mod is not None
        base_src = torch.arange(1, 130, dtype=torch.float32, device=env.device)
        base_dst = torch.zeros_like(base_src)
        unaligned_src = base_src[1:128]  # data_ptr() % 16 == 4, contiguous
        unaligned_dst = base_dst[1:128]
        assert unaligned_src.is_contiguous() and (unaligned_src.data_ptr() % 16) != 0
        sb._mod.launch_copy_f32_vec4(unaligned_src, unaligned_dst)
        torch.cuda.synchronize()
        torch.testing.assert_close(unaligned_dst, unaligned_src)
    finally:
        env.close()
