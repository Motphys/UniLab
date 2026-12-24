"""Unit and integration tests for the UniLab MDP Compiler & CompiledTaskRuntime."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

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
    trace_custom_torch_term,
    trace_task_ir,
    verify_capture,
    verify_compiled_vs_reference,
)
from unilab.compiler.rng import counter_normal_torch, counter_uniform_torch

CONF_ROOT = Path(__file__).parents[2] / "src" / "unilab" / "conf"


def _compose_env_cfg(algo: str, task: str, *, include_reward_block: bool = False) -> dict[str, Any]:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str((CONF_ROOT / algo).resolve()), version_base="1.3"):
        cfg = compose("config", overrides=[f"task={task}"])
    env_cfg = OmegaConf.to_container(cfg.env, resolve=True)
    assert isinstance(env_cfg, dict)
    if include_reward_block and "reward" in cfg and cfg.reward is not None:
        env_cfg["rewards"] = OmegaConf.to_container(cfg.reward, resolve=True)
    return env_cfg


def _disable_noise_and_dr(env_cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(env_cfg)
    for gcfg in (out.get("observations") or {}).values():
        if isinstance(gcfg, dict):
            gcfg["enable_corruption"] = False
    out["events"] = {}
    return out


# ---------------------------------------------------------------------------
# 1. Pure unit tests: custom term tracing, counter PRNG, IR & passes
# ---------------------------------------------------------------------------


def test_trace_custom_torch_term_handles_functional_and_opaque() -> None:
    def pure_term(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x - y).square().sum(dim=-1)

    gm = trace_custom_torch_term(pure_term, (torch.zeros(4, 3), torch.ones(4, 3)))
    assert gm is not None
    x = torch.randn(4, 3)
    y = torch.randn(4, 3)
    torch.testing.assert_close(gm(x, y), pure_term(x, y))

    def opaque_term(x: torch.Tensor) -> torch.Tensor:
        # Data-dependent Python branch is not functionally traceable by make_fx
        if float(x.sum().item()) > 0.0:
            return x + 1.0
        return x - 1.0

    assert trace_custom_torch_term(opaque_term, (torch.zeros(4),)) is None


def test_counter_prng_statistics_and_independence() -> None:
    device = torch.device("cpu")
    step0 = torch.tensor([0], dtype=torch.int64, device=device)
    step1 = torch.tensor([1], dtype=torch.int64, device=device)

    u0 = counter_uniform_torch(42, step0, 4096, 8, 0, -0.5, 0.5, device=device)
    u1 = counter_uniform_torch(42, step1, 4096, 8, 0, -0.5, 0.5, device=device)
    assert u0.shape == (4096, 8)
    assert float(u0.min()) >= -0.5 and float(u0.max()) < 0.5
    assert abs(float(u0.mean())) < 0.02
    assert abs(float(u0.std()) - (1.0 / (12.0**0.5))) < 0.02
    assert not torch.allclose(u0, u1)

    g0 = counter_normal_torch(42, step0, 4096, 8, 16, 0.0, 2.0, device=device)
    assert abs(float(g0.mean())) < 0.05
    assert abs(float(g0.std()) - 2.0) < 0.05


def test_ir_passes_dce_cse_scratch_on_g1_motion_tracking_mujoco() -> None:
    env_cfg = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    env_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=env_cfg)
    try:
        raw_ir, _ = trace_task_ir(env, enable_noise=False)
        opt_ir = optimize_task_ir(raw_ir)

        # Contiguous joint slice fast-path extracted
        assert opt_ir.sim_state.qpos_start == 7
        assert opt_ir.sim_state.qvel_start == 6
        assert opt_ir.sim_state.num_joints == 29

        # DCE pruned zero-weight rewards (motion_joint_pos, motion_joint_vel)
        active_names = {r.name for r in opt_ir.active_rewards()}
        assert "motion_joint_pos" not in active_names
        assert "motion_joint_vel" not in active_names
        assert len(opt_ir.pruned_rewards) >= 2

        # DCE detected zero-range joint_default_bias
        assert opt_ir.motion_ref is not None
        assert opt_ir.motion_ref.has_joint_default_bias is False

        # CSE identified shared actor/critic observations & shared sensors
        assert opt_ir.cse_plan is not None
        assert len(opt_ir.cse_plan.shared_obs_keys) >= 1
        assert opt_ir.single_pass_masked_reset is True
        assert opt_ir.scratch_arena is not None
        assert len(opt_ir.opaque_nodes) == 0

        # Deterministic content hash for disk caching
        assert len(opt_ir.content_hash()) == 20
        assert opt_ir.content_hash() == optimize_task_ir(raw_ir).content_hash()
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 2. CPU HOST_BRIDGE (MuJoCo) parity & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["inductor", "triton", "warp"])
def test_g1_motion_tracking_mujoco_parity_and_rollout_contract(mode: str) -> None:
    base_cfg = _disable_noise_and_dr(_compose_env_cfg("flashsac", "g1_motion_tracking/mujoco"))
    ref_cfg = copy.deepcopy(base_cfg)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(base_cfg)
    cmp_cfg["compile"] = {"mode": mode, "whole_step_cuda_graph": False}

    ref_env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=cmp_cfg)
    try:
        assert isinstance(cmp_env, CompiledRolloutEnv)
        assert ref_env.supports_device_graph_capture is False
        assert cmp_env.supports_device_graph_capture is False

        ptrs_before = (
            cmp_env.rollout_buffers.action.data_ptr(),
            cmp_env.rollout_buffers.obs_actor.data_ptr(),
            cmp_env.rollout_buffers.obs_critic.data_ptr(),
            cmp_env.rollout_buffers.next_obs_actor.data_ptr(),
            cmp_env.rollout_buffers.next_obs_critic.data_ptr(),
            cmp_env.rollout_buffers.reward.data_ptr(),
            cmp_env.rollout_buffers.done.data_ptr(),
            cmp_env.rollout_buffers.finite_ok.data_ptr(),
        )
        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=4, atol=1.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
        assert rep.max_obs_actor_err <= 1.0e-5
        assert rep.max_obs_critic_err <= 1.0e-5
        assert rep.max_reward_err <= 1.0e-5
        assert rep.nan_detected_correctly is True

        ptrs_after = (
            cmp_env.rollout_buffers.action.data_ptr(),
            cmp_env.rollout_buffers.obs_actor.data_ptr(),
            cmp_env.rollout_buffers.obs_critic.data_ptr(),
            cmp_env.rollout_buffers.next_obs_actor.data_ptr(),
            cmp_env.rollout_buffers.next_obs_critic.data_ptr(),
            cmp_env.rollout_buffers.reward.data_ptr(),
            cmp_env.rollout_buffers.done.data_ptr(),
            cmp_env.rollout_buffers.finite_ok.data_ptr(),
        )
        assert ptrs_before == ptrs_after
    finally:
        cmp_env.close()
        ref_env.close()


@pytest.mark.parametrize("mode", ["inductor", "triton"])
def test_g1_walk_flat_mujoco_parity_with_opaque_fallback(mode: str) -> None:
    base_cfg = _disable_noise_and_dr(
        _compose_env_cfg("ppo", "g1_walk_flat/mujoco", include_reward_block=True)
    )
    ref_cfg = copy.deepcopy(base_cfg)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(base_cfg)
    cmp_cfg["compile"] = {"mode": mode, "whole_step_cuda_graph": False}

    ref_env = make_registry_env("G1WalkFlat", "mujoco", 4, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1WalkFlat", "mujoco", 4, env_cfg_override=cmp_cfg)
    try:
        assert cmp_env.compiled_runtime is not None
        # feet_air_time cleanly degrades to OpaqueFallbackNode while all other terms compile
        assert len(cmp_env.compiled_runtime.ir.opaque_nodes) == 1
        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=4, atol=1.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
    finally:
        cmp_env.close()
        ref_env.close()


# ---------------------------------------------------------------------------
# 3. CUDA DEVICE_RESIDENT (MJWarp) parity, noise stats & CUDA graph capture
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJWarp compiler tests")
@pytest.mark.parametrize("mode", ["inductor", "triton", "warp"])
def test_g1_motion_tracking_mjwarp_parity_and_capture(mode: str) -> None:
    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp")
    nodr_cfg = _disable_noise_and_dr(full_cfg)

    ref_cfg = copy.deepcopy(nodr_cfg)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(nodr_cfg)
    cmp_cfg["compile"] = {"mode": mode, "whole_step_cuda_graph": True}

    ref_env = make_registry_env("G1MotionTracking", "mjwarp", 32, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1MotionTracking", "mjwarp", 32, env_cfg_override=cmp_cfg)
    try:
        assert ref_env.supports_device_graph_capture is False
        assert cmp_env.supports_device_graph_capture is True
        assert cmp_env.compiled_runtime is not None
        assert cmp_env.compiled_runtime.ir.sim_state.use_direct_kinematics is True
        if mode in ("triton", "warp"):
            assert getattr(cmp_env.compiled_runtime.stage_backend, "_mod", None) is not None

        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=6, atol=2.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
        assert rep.max_reward_err == 0.0

        # Full DR + autoreset CUDA graph capture verification
        prod_cfg = copy.deepcopy(full_cfg)
        for gcfg in (prod_cfg.get("observations") or {}).values():
            if isinstance(gcfg, dict):
                gcfg["enable_corruption"] = False
        prod_cfg["compile"] = {"mode": mode, "whole_step_cuda_graph": True}
        penv = make_registry_env("G1MotionTracking", "mjwarp", 32, env_cfg_override=prod_cfg)
        try:
            penv.reset_in_place()
            cap = verify_capture(penv, num_replays=5, atol=1.0e-4)
            assert cap.passed, cap
            assert cap.addresses_stable is True
            assert cap.replay_finite is True
            assert cap.max_reward_diff == 0.0
        finally:
            penv.close()
    finally:
        cmp_env.close()
        ref_env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJWarp compiler tests")
def test_g1_motion_tracking_mjwarp_noise_statistical_parity() -> None:
    """Verify fused counter-PRNG observation noise matches eager noise statistics."""
    full_cfg = _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp")
    full_cfg["events"] = {}

    clean_cfg = _disable_noise_and_dr(full_cfg)
    clean_cfg["compile"] = {"mode": "triton", "whole_step_cuda_graph": False}

    noisy_cfg = copy.deepcopy(full_cfg)
    noisy_cfg["compile"] = {"mode": "triton", "whole_step_cuda_graph": False}

    clean_env = make_registry_env("G1MotionTracking", "mjwarp", 512, env_cfg_override=clean_cfg)
    noisy_env = make_registry_env("G1MotionTracking", "mjwarp", 512, env_cfg_override=noisy_cfg)
    try:
        clean_env.seed(77)
        noisy_env.seed(77)
        clean_env.reset_in_place()
        noisy_env.reset_in_place()
        # Synchronize state so difference is purely the fused observation noise
        from unilab.compiler.verifier import _sync_env_initial_state

        _sync_env_initial_state(noisy_env, clean_env)
        act = torch.zeros((512, 29), dtype=torch.float32, device=clean_env.device)
        clean_env.rollout_buffers.action.copy_(act)
        noisy_env.rollout_buffers.action.copy_(act)
        clean_env.step_in_place()
        noisy_env.step_in_place()

        # joint_pos term has uniform noise [-0.01, 0.01]; base_ang_vel has [-0.2, 0.2]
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJWarp compiler tests")
@pytest.mark.parametrize("mode", ["inductor", "triton", "warp"])
def test_g1_walk_flat_mjwarp_native_compilation_and_capture(mode: str) -> None:
    wf = _disable_noise_and_dr(
        _compose_env_cfg("ppo", "g1_walk_flat/mjwarp", include_reward_block=True)
    )
    wf["rewards"].pop("feet_air_time", None)

    ref_cfg = copy.deepcopy(wf)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(wf)
    cmp_cfg["compile"] = {"mode": mode, "whole_step_cuda_graph": True}

    ref_env = make_registry_env("G1WalkFlat", "mjwarp", 32, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1WalkFlat", "mjwarp", 32, env_cfg_override=cmp_cfg)
    try:
        assert cmp_env.compiled_runtime is not None
        assert len(cmp_env.compiled_runtime.ir.opaque_nodes) == 0
        if mode in ("triton", "warp"):
            assert getattr(cmp_env.compiled_runtime.stage_backend, "_mod", None) is not None
        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=4, atol=2.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
        cap = verify_capture(cmp_env, num_replays=5, atol=1.0e-4)
        assert cap.passed, cap
    finally:
        cmp_env.close()
        ref_env.close()


def test_compile_cfg_validation() -> None:
    for mode in ("eager", "inductor", "triton", "warp", "agent_cuda"):
        cfg = CompileCfg(mode=mode, whole_step_cuda_graph=True)  # type: ignore[arg-type]
        cfg.validate()
        assert cfg.mode == mode
    CompileCfg().validate()
    with pytest.raises(ValueError, match="CompileCfg mode"):
        CompileCfg(mode="invalid").validate()  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Wave 2 regression & completeness tests (P0-3..P0-7, Bug #1, Bug #2, Route C)
# ---------------------------------------------------------------------------


def test_p0_4_atomic_cached_module_load_concurrent(tmp_path: Path) -> None:
    """Concurrent module cache writes must use unique PID+UUID temp files and never race."""
    from concurrent.futures import ThreadPoolExecutor

    from unilab.compiler.backends.triton_emitter import _load_cached_module

    source = "VALUE = 12345\n"

    def _load(_: int) -> int:
        mod = _load_cached_module(tmp_path, "race_test", source)
        return int(mod.VALUE)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_load, range(16)))
    assert results == [12345] * 16
    assert list(tmp_path.glob("*.tmp")) == []


def test_p0_5_triton_and_warp_reject_unsupported_terms_and_subsets() -> None:
    """Triton/Warp support check must reject unsupported kinds & partial subsets (no silent drop)."""
    from unilab.compiler.backends.triton_emitter import _triton_unsupported_reason
    from unilab.compiler.ir import (
        ObsGroupIR,
        ObsTermIR,
        RewardTermIR,
        SimStateRead,
        TaskIR,
        TerminationTermIR,
    )

    sim = SimStateRead(
        entity_name="robot",
        num_joints=6,
        qpos_start=7,
        qpos_indices=tuple(range(7, 13)),
        qvel_start=6,
        qvel_indices=tuple(range(6, 12)),
        tracked_body_names=("b0", "b1", "b2"),
        tracked_body_ids=(1, 2, 3),
        sensor_names=(),
        sensor_widths=(),
    )
    base_ir = TaskIR(
        task_signature="test",
        num_envs=8,
        sim_dt=0.01,
        step_dt=0.02,
        sim_substeps=2,
        max_episode_length=100,
        is_finite_horizon=False,
        scale_rewards_by_dt=True,
        total_action_dim=6,
        num_actuators=6,
        actor_obs_dim=6,
        critic_obs_dim=6,
        has_separate_critic=False,
        has_dynamic_reward_weights=False,
        has_runtime_events=False,
        sim_state=sim,
        terminations=(TerminationTermIR(name="time_out", kind="time_out", is_timeout=True),),
        rewards=(RewardTermIR(name="alive", term_index=0, kind="alive", weight=1.0),),
        obs_groups=(
            ObsGroupIR(
                output_key="obs",
                group_name="policy",
                total_dim=6,
                enable_corruption=False,
                terms=(
                    ObsTermIR(
                        group_name="policy",
                        term_name="act",
                        kind="last_action",
                        offset=0,
                        width=6,
                        cse_key="last_action",
                    ),
                ),
            ),
        ),
    )
    cuda_dev = torch.device("cuda", 0)
    assert _triton_unsupported_reason(base_ir, cuda_dev) is None

    # Unsupported reward kind (joint_vel_l2 not emitted natively)
    bad_rew_ir = copy.deepcopy(base_ir)
    bad_rew_ir.rewards = (RewardTermIR(name="jv", term_index=0, kind="joint_vel_l2", weight=-0.1),)
    reason = _triton_unsupported_reason(bad_rew_ir, cuda_dev)
    assert reason is not None and "jv" in reason

    # Partial joint_subset must be rejected instead of silently ignored
    partial_j_ir = copy.deepcopy(base_ir)
    partial_j_ir.rewards = (
        RewardTermIR(
            name="lim",
            term_index=0,
            kind="motion_joint_pos_limits",
            weight=-1.0,
            joint_subset=(0, 1, 2),
        ),
    )
    reason_j = _triton_unsupported_reason(partial_j_ir, cuda_dev)
    assert reason_j is not None and "joint_subset" in reason_j

    # Partial body_subset on motion_rel_body_pos_exp must be rejected
    partial_b_ir = copy.deepcopy(base_ir)
    partial_b_ir.rewards = (
        RewardTermIR(
            name="bpos",
            term_index=0,
            kind="motion_rel_body_pos_exp",
            weight=1.0,
            params={"std": 0.3},
            body_subset=(0, 1),
        ),
    )
    reason_b = _triton_unsupported_reason(partial_b_ir, cuda_dev)
    assert reason_b is not None and "body_subset" in reason_b

    # Unsupported obs kind (base_lin_vel) must be rejected
    bad_obs_ir = copy.deepcopy(base_ir)
    bad_obs_ir.obs_groups = (
        ObsGroupIR(
            output_key="obs",
            group_name="policy",
            total_dim=3,
            enable_corruption=False,
            terms=(
                ObsTermIR(
                    group_name="policy",
                    term_name="blv",
                    kind="base_lin_vel",
                    offset=0,
                    width=3,
                    cse_key="base_lin_vel",
                ),
            ),
        ),
    )
    reason_o = _triton_unsupported_reason(bad_obs_ir, cuda_dev)
    assert reason_o is not None and "blv" in reason_o


def test_p0_6_active_sensor_discovery_commands_and_g1_feet_air_time() -> None:
    """Sensor discovery must cover commands, G1 feet_air_time, and Go2 without leakage."""
    from unilab.base.registry import apply_cfg_overrides, ensure_registries, materialize_env_config
    from unilab.envs.manager_based_rl_env import _resolve_active_sensor_names
    from unilab.managers.reward_manager import RewardTermCfg
    from unilab.tasks.locomotion.g1 import manager_terms as g1_terms

    ensure_registries()

    # 1. G1MotionTracking: only pelvis_local_linvel + torso_gyro (no unused foot contacts!)
    mt_cfg = materialize_env_config("G1MotionTracking")
    apply_cfg_overrides(
        mt_cfg, _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    mt_sensors = _resolve_active_sensor_names(mt_cfg)
    assert mt_sensors is not None
    assert set(mt_sensors) == {"pelvis_local_linvel", "torso_gyro"}

    # 2. G1WalkFlat with g1_terms.feet_air_time class: includes contact & command sensors
    wf_cfg = materialize_env_config("G1WalkFlat")
    apply_cfg_overrides(
        wf_cfg, _compose_env_cfg("flashsac", "g1_walk_flat/mujoco", include_reward_block=True)
    )
    wf_cfg.rewards["g1_air_time"] = RewardTermCfg(func=g1_terms.feet_air_time, weight=0.5)
    wf_sensors = _resolve_active_sensor_names(wf_cfg)
    assert wf_sensors is not None
    assert "pelvis_local_linvel" in wf_sensors
    assert "torso_gyro" in wf_sensors
    assert "left_foot_contact_0" in wf_sensors
    assert "right_foot_contact_3" in wf_sensors

    # 3. Go2JoystickFlat: preserves Go2 sensor names and never leaks G1 names
    go2_cfg = materialize_env_config("Go2JoystickFlat")
    apply_cfg_overrides(
        go2_cfg, _compose_env_cfg("ppo", "go2_joystick_flat/mujoco", include_reward_block=True)
    )
    go2_sensors = _resolve_active_sensor_names(go2_cfg)
    assert go2_sensors is not None
    assert "local_linvel" in go2_sensors and "gyro" in go2_sensors
    assert "pelvis_local_linvel" not in go2_sensors and "torso_gyro" not in go2_sensors

    # 4. Class with dynamic tensor_sensor_names property and no static mapping fails safe (None)
    class _DynamicSensorTerm:
        __module__ = "unilab.tasks.custom_test"

        @property
        def tensor_sensor_names(self) -> tuple[str, ...]:
            return ("mystery_sensor",)

    unknown_cfg = copy.deepcopy(mt_cfg)
    unknown_cfg.rewards["mystery"] = RewardTermCfg(func=_DynamicSensorTerm, weight=1.0)
    assert _resolve_active_sensor_names(unknown_cfg) is None


def test_bug1_compiled_step_publishes_reward_components_tensor() -> None:
    """env.step() in compiled mode must publish (N, K) reward_components matching eager."""
    base_cfg = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    ref_cfg = copy.deepcopy(base_cfg)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(base_cfg)
    cmp_cfg["compile"] = {"mode": "triton", "whole_step_cuda_graph": False}

    ref_env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=cmp_cfg)
    try:
        from unilab.compiler.verifier import _sync_env_initial_state

        ref_env.seed(11)
        cmp_env.seed(11)
        ref_env.init_state()
        cmp_env.reset_in_place()
        _sync_env_initial_state(cmp_env, ref_env)
        ref_env.set_autoreset(False)
        cmp_env.set_autoreset(False)

        act = torch.zeros((4, 29), dtype=torch.float32)
        ref_state = ref_env.step(act)
        cmp_state = cmp_env.step(act)

        assert "reward_components" in cmp_state.info
        assert cmp_state.info.get("completion") is None
        rc = cmp_state.info["reward_components"]
        assert isinstance(rc, torch.Tensor)
        names = cmp_env.algo_capabilities.reward_component_names
        assert tuple(rc.shape) == (4, len(names))
        torch.testing.assert_close(
            rc, ref_state.info["reward_components"], atol=1.0e-4, rtol=1.0e-4
        )
    finally:
        cmp_env.close()
        ref_env.close()


def test_p0_7_velocity_command_resampling_and_temporal_obs_mujoco() -> None:
    """UniformVelocityCommand resampling + heading/world/standing and temporal obs parity."""
    # 1. Temporal obs (history_length=2 -> single_pass_masked_reset=False)
    wf = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_walk_flat/mujoco", include_reward_block=True)
    )
    wf["observations"]["policy"]["terms"]["base_ang_vel"]["history_length"] = 2
    wf["observations"]["policy"]["terms"]["base_ang_vel"]["flatten_history_dim"] = True
    # Force frequent velocity command resampling & standing/world flags
    wf["commands"]["twist"]["resampling_time_range"] = [0.02, 0.02]
    wf["commands"]["twist"]["rel_standing_envs"] = 0.5
    wf["commands"]["twist"]["rel_world_envs"] = 0.5

    ref_cfg = copy.deepcopy(wf)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(wf)
    cmp_cfg["compile"] = {"mode": "inductor", "whole_step_cuda_graph": False}

    ref_env = make_registry_env("G1WalkFlat", "mujoco", 4, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1WalkFlat", "mujoco", 4, env_cfg_override=cmp_cfg)
    try:
        assert cmp_env.compiled_runtime is not None
        assert cmp_env.compiled_runtime.ir.single_pass_masked_reset is False
        cmp_env.reset_in_place()
        prev_obs = cmp_env.rollout_buffers.obs_actor.clone()
        cmp_env.rollout_buffers.action.fill_(0.15)
        cmp_env.step_in_place()
        # Continuing rows must update obs_actor to fresh t observations (not stale t-1)
        assert not torch.allclose(cmp_env.rollout_buffers.obs_actor, prev_obs)
        assert torch.isfinite(cmp_env.rollout_buffers.obs_actor).all()
        assert torch.isfinite(cmp_env.rollout_buffers.next_obs_actor).all()
        # Resample timer refreshed after expiring (time_left > 0)
        vc = cmp_env.compiled_runtime.bindings.velocity_cmd
        assert vc is not None
        assert bool((vc.time_left > 0.0).all())
    finally:
        cmp_env.close()
        ref_env.close()


def test_route_c_fused_autoreset_hook_invoked() -> None:
    """CompiledTaskRuntime must dispatch to run_fused_autoreset_prep when supported."""
    base_cfg = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base_cfg["compile"] = {"mode": "inductor", "whole_step_cuda_graph": False}
    env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=base_cfg)
    try:
        rt = env.compiled_runtime
        assert rt is not None
        env.reset_in_place()
        called: list[int] = []

        class _FusedBackendProxy:
            supports_fused_autoreset = True

            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def run_fused_autoreset_prep(self, buffers: Any, reset_mask: torch.Tensor) -> bool:
                called.append(int(reset_mask.shape[0]))
                return True

        rt._backend = _FusedBackendProxy(rt._backend)  # type: ignore[assignment]
        env.rollout_buffers.action.zero_()
        env.step_in_place()
        assert called == [4]
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJWarp tests")
def test_p0_3_and_bug2_stock_g1_walk_flat_with_penalty_curriculum_mjwarp() -> None:
    """Stock flashsac g1_walk_flat (WITH G1PenaltyCurriculum) compiles, steps, and captures cleanly."""
    wf = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_walk_flat/mjwarp", include_reward_block=True)
    )
    # Keep stock penalty_scaling curriculum intact!
    assert "penalty_scaling" in wf.get("curriculum", {})

    ref_cfg = copy.deepcopy(wf)
    ref_cfg["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    cmp_cfg = copy.deepcopy(wf)
    cmp_cfg["compile"] = {"mode": "triton", "whole_step_cuda_graph": True}

    ref_env = make_registry_env("G1WalkFlat", "mjwarp", 32, env_cfg_override=ref_cfg)
    cmp_env = make_registry_env("G1WalkFlat", "mjwarp", 32, env_cfg_override=cmp_cfg)
    try:
        # Stock G1PenaltyCurriculum must NOT block ResetSelection!
        assert cmp_env.reset_selection_blockers() == []
        assert cmp_env.compiled_runtime is not None
        assert cmp_env.compiled_runtime.ir.has_dynamic_reward_weights is True
        assert getattr(cmp_env.compiled_runtime.stage_backend, "_mod", None) is not None

        # P0-3: CUDA generator exposed & on_graph_replay advances host counters
        gens = cmp_env.graph_generators()
        assert len(gens) == 1 and gens[0] is cmp_env.rng.generator
        s0, c0, sim0 = cmp_env.step_counter, cmp_env.common_step_counter, cmp_env._sim_step_counter
        cmp_env.on_graph_replay()
        assert cmp_env.step_counter == s0 + 1
        assert cmp_env.common_step_counter == c0 + 1
        assert cmp_env._sim_step_counter == sim0 + cmp_env.cfg.sim_substeps

        # Numerical parity + CUDA graph capture with live penalty_scaling curriculum
        rep = verify_compiled_vs_reference(
            cmp_env, ref_env, num_steps=4, atol=2.0e-4, check_nan_latch=True
        )
        assert rep.passed, rep
        cap = verify_capture(cmp_env, num_replays=5, atol=1.0e-4)
        assert cap.passed, cap

        # Bug #1a & #1b: step() publishes live reward_components tensor AND a
        # monotonically increasing CUDA CompletionToken receipt for IPC ingress.
        from unisim.backend.base import CompletionToken

        zero_act = torch.zeros((32, 29), dtype=torch.float32, device=cmp_env.device)
        st = cmp_env.step(zero_act)
        assert "reward_components" in st.info
        rc = st.info["reward_components"]
        assert rc.shape == (32, len(cmp_env.algo_capabilities.reward_component_names))
        assert torch.isfinite(rc).all()
        assert float(rc.abs().sum().item()) > 0.0

        c1 = st.info.get("completion")
        assert isinstance(c1, CompletionToken)
        assert c1.operation == "step"
        assert c1.sequence >= 1
        consumer_stream = torch.cuda.Stream(device=cmp_env.device)
        c1.wait_before_read(consumer_stream)

        st2 = cmp_env.step(zero_act)
        c2 = st2.info.get("completion")
        assert isinstance(c2, CompletionToken)
        assert c2.producer_id == c1.producer_id
        assert c2.sequence == c1.sequence + 1
        c2.wait_before_read(None)
    finally:
        cmp_env.close()
        ref_env.close()
