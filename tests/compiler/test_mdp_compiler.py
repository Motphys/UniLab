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


# ---------------------------------------------------------------------------
# 5. PR #2767 Review Hardening Regression Tests (B3, M3, Minor)
# ---------------------------------------------------------------------------


def test_b3_vector_and_custom_noise_and_param_subsets_fall_back_to_opaque() -> None:
    """Non-scalar/custom noise, joint subsets, and action_name must become opaque (never dropped)."""
    from dataclasses import dataclass, replace
    from types import SimpleNamespace

    from unilab.compiler.tracer import _extract_noise_spec
    from unilab.managers._noise.noise_cfg import GaussianNoiseCfg, NoiseCfg, UniformNoiseCfg

    @dataclass
    class _CustomNoiseCfg(NoiseCfg):
        offset: float = 0.25

        def apply(self, data: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            del kwargs
            return data + self.offset

    # 1. Scalar uniform/gaussian accepted
    spec_u, ch_u, unsup_u = _extract_noise_spec(
        SimpleNamespace(noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1)),
        enable_corruption=True,
        enable_noise=True,
        width=3,
        next_channel=1024,
    )
    assert not unsup_u and spec_u.dist == "uniform" and ch_u == 1027

    spec_g, ch_g, unsup_g = _extract_noise_spec(
        SimpleNamespace(noise=GaussianNoiseCfg(mean=0.0, std=0.05)),
        enable_corruption=True,
        enable_noise=True,
        width=4,
        next_channel=1027,
    )
    assert not unsup_g and spec_g.dist == "gaussian" and ch_g == 1031

    # 2. Vector bounds & custom NoiseCfg flagged unsupported -> opaque
    _, _, unsup_vec = _extract_noise_spec(
        SimpleNamespace(
            noise=UniformNoiseCfg(n_min=[-0.1, -0.2, -0.3], n_max=[0.1, 0.2, 0.3])  # type: ignore[arg-type]
        ),
        enable_corruption=True,
        enable_noise=True,
        width=3,
        next_channel=1031,
    )
    assert unsup_vec is True

    _, _, unsup_custom = _extract_noise_spec(
        SimpleNamespace(noise=_CustomNoiseCfg()),
        enable_corruption=True,
        enable_noise=True,
        width=3,
        next_channel=1031,
    )
    assert unsup_custom is True

    # 3. Live MuJoCo env: custom noise on obs + joint_pos_rel subset + last_action(action_name)
    base = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base["compile"] = {"mode": "inductor", "whole_step_cuda_graph": False, "enable_noise": True}
    base["observations"]["actor"]["enable_corruption"] = True
    env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=base)
    try:
        # Inject custom noise on base_lin_vel, joint subset on joint_vel, and action_name on actions
        om = env.observation_manager
        om.get_term_cfg("actor", "base_lin_vel").noise = _CustomNoiseCfg(offset=10.0)
        om.get_term_cfg("actor", "joint_vel").params["asset_cfg"] = SimpleNamespace(
            name="robot", joint_ids=[0, 1, 2], joint_names=None
        )
        om.get_term_cfg("actor", "actions").params["action_name"] = "nonexistent_subset_action"

        raw_ir, _ = trace_task_ir(env, enable_noise=True)
        actor_group = next(g for g in raw_ir.obs_groups if g.group_name == "actor")
        by_name = {t.term_name: t for t in actor_group.terms}
        assert by_name["base_lin_vel"].kind == "opaque"
        assert by_name["joint_vel"].kind == "opaque"
        assert by_name["actions"].kind == "opaque"

        # Verify InductorStageBackend._apply_opaque_obs_terms applies custom noise AND latches finite_ok
        from unilab.compiler.backends.inductor_backend import InductorStageBackend

        # Restore joint_vel/actions params so term callables succeed, keep custom noise on base_lin_vel
        om.get_term_cfg("actor", "joint_vel").params.pop("asset_cfg", None)
        om.get_term_cfg("actor", "actions").params.pop("action_name", None)
        ir2, bindings2 = trace_task_ir(env, enable_noise=True)
        opt2 = optimize_task_ir(ir2)
        backend2 = InductorStageBackend(opt2, bindings2, CompileCfg(mode="inductor"))
        buf = env.rollout_buffers
        buf.finite_ok.fill_(True)
        buf.next_obs_actor.zero_()
        backend2._apply_opaque_obs_terms(
            buf.next_obs_actor, buf.next_obs_critic, reset_mask=None, finite_ok=buf.finite_ok
        )
        blv = next(
            t
            for g in opt2.obs_groups
            if g.group_name == "actor"
            for t in g.terms
            if t.term_name == "base_lin_vel"
        )
        assert float(buf.next_obs_actor[:, blv.offset : blv.offset + blv.width].mean().item()) > 5.0
        assert bool(buf.finite_ok.item()) is True

        # Non-finite opaque output must latch finite_ok=False
        om.get_term_cfg("actor", "base_lin_vel").noise = _CustomNoiseCfg(offset=float("nan"))
        backend2._apply_opaque_obs_terms(
            buf.next_obs_actor, buf.next_obs_critic, reset_mask=None, finite_ok=buf.finite_ok
        )
        assert bool(buf.finite_ok.item()) is False

        # M3: content_hash() invariant to num_envs, sensitive to semantic fields
        ir_n4 = replace(opt2, num_envs=4)
        ir_n2048 = replace(opt2, num_envs=2048)
        assert ir_n4.content_hash() == ir_n2048.content_hash()
        ir_diff_vel = replace(
            opt2,
            sim_state=replace(
                opt2.sim_state,
                direct_kinematics_has_direct_vel=not opt2.sim_state.direct_kinematics_has_direct_vel,
            ),
        )
        assert ir_n4.content_hash() != ir_diff_vel.content_hash()
        assert opt2.motion_ref is not None
        ir_diff_jdb = replace(
            opt2,
            motion_ref=replace(opt2.motion_ref, joint_default_position_range=(-0.05, 0.05)),
        )
        assert ir_n4.content_hash() != ir_diff_jdb.content_hash()
    finally:
        env.close()


def test_b3_multi_entity_scene_refuses_compilation_fail_closed() -> None:
    """Multi-entity scenes must fail closed rather than silently ignoring non-'robot' entities."""
    from types import MappingProxyType

    base = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base["compile"] = {"mode": "eager", "whole_step_cuda_graph": False}
    env = make_registry_env("G1MotionTracking", "mujoco", 2, env_cfg_override=base)
    orig_entities = env.scene._entities
    try:
        env.scene._entities = MappingProxyType({**orig_entities, "payload": env.scene["robot"]})
        with pytest.raises(NotImplementedError, match="single-entity 'robot'"):
            trace_task_ir(env, enable_noise=False)
    finally:
        env.scene._entities = orig_entities
        env.close()


def _first_robot_state_noisy_slice(ir: Any) -> slice:
    """Return the column slice of the first noisy pure-robot-state actor obs term."""
    robot_kinds = {
        "base_ang_vel",
        "base_lin_vel",
        "projected_gravity",
        "joint_pos_rel",
        "joint_vel_rel",
        "motion_joint_pos_rel",
        "motion_joint_pos_rel_biased",
        "builtin_sensor",
    }
    actor_group = next(g for g in ir.obs_groups if g.output_key == "obs")
    for term in actor_group.terms:
        if term.kind in robot_kinds and term.noise.dist != "none":
            return slice(term.offset, term.offset + term.width)
    raise AssertionError("Expected at least one noisy robot-state actor obs term")


def test_b3_prng_domain_separation_and_manual_reset_contract_mujoco() -> None:
    """Verify Route A/B1/B2 PRNG domain tag isolation & auto_reset=False manual reset enforcement."""
    from unilab.compiler.backends.triton_emitter import _emit_triton_module_source
    from unilab.compiler.backends.warp_emitter import _emit_warp_module_source
    from unilab.compiler.rng import POST_RESET_PRNG_DOMAIN_TAG

    # 1. Zero-noise control check: with buf.done=True (preventing mc.time_steps advance),
    # post_reset_refresh and post_step_cmd_obs MUST produce bit-identical obs (diff == 0.0).
    base_clean = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base_clean["compile"] = {
        "mode": "inductor",
        "whole_step_cuda_graph": False,
        "enable_noise": False,
    }
    env_clean = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=base_clean)
    try:
        assert env_clean.compiled_runtime is not None
        rt_clean = env_clean.compiled_runtime
        buf_clean = env_clean.rollout_buffers
        env_clean.reset_in_place()
        assert rt_clean.bindings.prng_step_counter is not None
        rt_clean.bindings.prng_step_counter.fill_(7)
        rt_clean.stage_backend.run_post_reset_refresh(buf_clean, env_clean._all_env_reset_mask)
        clean_pr = buf_clean.obs_actor.clone()

        rt_clean.bindings.prng_step_counter.fill_(7)
        buf_clean.done.fill_(True)
        rt_clean.stage_backend.run_post_step_cmd_obs(buf_clean)
        clean_ps = buf_clean.next_obs_actor.clone()
        assert float((clean_pr - clean_ps).abs().max().item()) == 0.0
    finally:
        env_clean.close()

    # 2. Noisy check: at the SAME prng_step_counter and identical frozen state (buf.done=True),
    # post_reset_refresh noise MUST differ from post_step_cmd_obs noise on robot-state slices!
    base = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base["observations"]["actor"]["enable_corruption"] = True
    base["compile"] = {"mode": "inductor", "whole_step_cuda_graph": False, "enable_noise": True}
    env = make_registry_env("G1MotionTracking", "mujoco", 4, env_cfg_override=base)
    try:
        assert env.compiled_runtime is not None
        ir = env.compiled_runtime.ir
        rt = env.compiled_runtime
        buf = env.rollout_buffers
        noisy_sl = _first_robot_state_noisy_slice(ir)

        # Codegen verification: both Triton and Warp post-reset kernels XOR POST_RESET_PRNG_DOMAIN_TAG
        triton_src = _emit_triton_module_source(ir, 0)
        warp_src = _emit_warp_module_source(ir, 0)
        assert f"tl.cast({POST_RESET_PRNG_DOMAIN_TAG}, tl.uint32)" in triton_src
        assert f"wp.uint32({POST_RESET_PRNG_DOMAIN_TAG})" in warp_src

        env.reset_in_place()
        assert rt.bindings.prng_step_counter is not None
        rt.bindings.prng_step_counter.fill_(7)
        rt.stage_backend.run_post_reset_refresh(buf, env._all_env_reset_mask)
        post_reset_obs = buf.obs_actor[:, noisy_sl].clone()

        rt.bindings.prng_step_counter.fill_(7)
        buf.done.fill_(True)
        rt.stage_backend.run_post_step_cmd_obs(buf)
        post_step_obs = buf.next_obs_actor[:, noisy_sl].clone()
        assert float((post_reset_obs - post_step_obs).abs().max().item()) > 1.0e-4

        # auto_reset=False manual reset enforcement + reset() rollout buffer sync
        env.set_autoreset(False)
        env.reset()
        env._manual_reset_pending.zero_()
        env._manual_reset_pending[0] = True
        with pytest.raises(RuntimeError, match="must be reset before step"):
            env.step(torch.zeros((4, 29), dtype=torch.float32))

        buf.obs_actor[0].fill_(12345.0)
        env.reset(torch.tensor([0], dtype=torch.int64))
        assert not bool(env._manual_reset_pending[0].item())
        assert float(buf.obs_actor[0].abs().max().item()) < 1000.0
    finally:
        env.close()


def test_tracer_base_height_requires_root_body0_and_no_motion_ref() -> None:
    """g1_base_height_below_minimum & base_height_l2 must degrade to opaque if motion_ref is present."""
    from unilab.compiler.tracer import trace_task_ir

    base = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base["terminations"]["low_root"] = {
        "func": "unilab.tasks.locomotion.g1.manager_terms.g1_base_height_below_minimum",
        "params": {"minimum_height": 0.2},
    }
    base["rewards"]["root_h_l2"] = {
        "func": "unilab.tasks.locomotion.common.manager_terms.base_height_l2",
        "weight": -1.0,
        "params": {"target_height": 0.75},
    }
    base["compile"] = {"mode": "eager"}
    env = make_registry_env("G1MotionTracking", "mujoco", 2, env_cfg_override=base)
    try:
        ir, _ = trace_task_ir(env, enable_noise=False)
        assert ir.motion_ref is not None
        term_map = {t.name: t for t in ir.terminations}
        rew_map = {r.name: r for r in ir.rewards}
        assert term_map["low_root"].kind == "opaque"
        assert rew_map["root_h_l2"].kind == "opaque"
    finally:
        env.close()


def test_runtime_fused_autoreset_gate_respects_metrics_and_initial_control() -> None:
    """Fused autoreset prep must stay fail-closed when metrics are active or initial control != 0."""
    base = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mujoco", include_reward_block=True)
    )
    base["compile"] = {"mode": "inductor", "whole_step_cuda_graph": False}
    env = make_registry_env("G1MotionTracking", "mujoco", 2, env_cfg_override=base)
    try:
        assert env.compiled_runtime is not None
        rt = env.compiled_runtime
        assert rt._initial_control_is_zero is True
        called = {"count": 0}

        def _fake_fused(_buf: Any, _mask: torch.Tensor) -> bool:
            called["count"] += 1
            return True

        rt._backend.supports_fused_autoreset = True  # type: ignore[attr-defined]
        rt._backend.run_fused_autoreset_prep = _fake_fused  # type: ignore[attr-defined]

        # Non-zero initial control blocks fused autoreset
        rt._initial_control_is_zero = False
        rt._has_metrics = False
        env.reset_in_place()
        rt._buffers.done.fill_(True)
        rt._run_masked_autoreset()
        assert called["count"] == 0

        # Active metrics_manager also blocks fused autoreset
        rt._initial_control_is_zero = True
        rt._has_metrics = True
        rt._buffers.done.fill_(True)
        rt._run_masked_autoreset()
        assert called["count"] == 0
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for standalone graph test")
def test_b3_standalone_capture_step_counter_and_prng_cuda() -> None:
    """Standalone first CUDA graph capture must advance step_counter by +1 (not +2), and Triton/Warp post-reset noise must not collide."""
    base = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    )
    base["observations"]["actor"]["enable_corruption"] = True
    base["compile"] = {
        "mode": "triton",
        "whole_step_cuda_graph": True,
        "cuda_graph_warmup": 1,
        "enable_noise": True,
    }
    env = make_registry_env("G1MotionTracking", "mjwarp", 16, env_cfg_override=base)
    try:
        env.reset_in_place()
        assert env.compiled_runtime is not None
        rt = env.compiled_runtime
        buf = env.rollout_buffers
        noisy_sl = _first_robot_state_noisy_slice(rt.ir)

        # Step 1 (warmup): +1
        s0, c0, sim0 = env.step_counter, env.common_step_counter, env._sim_step_counter
        env.step(torch.zeros((16, 29), dtype=torch.float32, device=env.device))
        assert env.step_counter == s0 + 1
        assert env.common_step_counter == c0 + 1
        assert env._sim_step_counter == sim0 + env.cfg.sim_substeps
        assert not rt.step_graph_captured

        # Step 2 (capture + first replay): MUST be +1 (NOT +2!)
        s1, c1, sim1 = env.step_counter, env.common_step_counter, env._sim_step_counter
        env.step(torch.zeros((16, 29), dtype=torch.float32, device=env.device))
        assert rt.step_graph_captured
        assert env.step_counter == s1 + 1
        assert env.common_step_counter == c1 + 1
        assert env._sim_step_counter == sim1 + env.cfg.sim_substeps

        # Step 3 (replay): +1
        s2, c2, sim2 = env.step_counter, env.common_step_counter, env._sim_step_counter
        env.step(torch.zeros((16, 29), dtype=torch.float32, device=env.device))
        assert env.step_counter == s2 + 1
        assert env.common_step_counter == c2 + 1
        assert env._sim_step_counter == sim2 + env.cfg.sim_substeps

        # Triton runtime PRNG non-collision on pure robot-state noisy slice with frozen state (buf.done=True)
        assert rt.bindings.prng_step_counter is not None
        rt.bindings.prng_step_counter.fill_(42)
        rt.stage_backend.run_post_reset_refresh(buf, env._all_env_reset_mask)
        pr_obs = buf.obs_actor[:, noisy_sl].clone()
        rt.bindings.prng_step_counter.fill_(42)
        buf.done.fill_(True)
        rt.stage_backend.run_post_step_cmd_obs(buf)
        ps_obs = buf.next_obs_actor[:, noisy_sl].clone()
        assert float((pr_obs - ps_obs).abs().max().item()) > 1.0e-4
    finally:
        env.close()

    # Warp runtime PRNG non-collision on pure robot-state noisy slice with frozen state (buf.done=True)
    base_warp = _disable_noise_and_dr(
        _compose_env_cfg("flashsac", "g1_motion_tracking/mjwarp", include_reward_block=True)
    )
    base_warp["observations"]["actor"]["enable_corruption"] = True
    base_warp["compile"] = {
        "mode": "warp",
        "whole_step_cuda_graph": False,
        "enable_noise": True,
    }
    env_w = make_registry_env("G1MotionTracking", "mjwarp", 16, env_cfg_override=base_warp)
    try:
        env_w.reset_in_place()
        assert env_w.compiled_runtime is not None
        rt_w = env_w.compiled_runtime
        buf_w = env_w.rollout_buffers
        noisy_sl_w = _first_robot_state_noisy_slice(rt_w.ir)
        assert rt_w.bindings.prng_step_counter is not None
        rt_w.bindings.prng_step_counter.fill_(42)
        rt_w.stage_backend.run_post_reset_refresh(buf_w, env_w._all_env_reset_mask)
        pr_w = buf_w.obs_actor[:, noisy_sl_w].clone()
        rt_w.bindings.prng_step_counter.fill_(42)
        buf_w.done.fill_(True)
        rt_w.stage_backend.run_post_step_cmd_obs(buf_w)
        ps_w = buf_w.next_obs_actor[:, noisy_sl_w].clone()
        assert float((pr_w - ps_w).abs().max().item()) > 1.0e-4
    finally:
        env_w.close()


def test_minor_eager_env_does_not_import_compiler_runtime_at_module_load() -> None:
    """Importing manager_based_rl_env in a fresh interpreter must not eagerly import compiler.runtime."""
    import subprocess
    import sys

    code = (
        "import sys, unilab.envs.manager_based_rl_env; "
        "assert 'unilab.compiler.runtime' not in sys.modules, 'compiler.runtime eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
