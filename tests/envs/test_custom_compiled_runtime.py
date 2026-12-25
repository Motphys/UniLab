"""Tests for custom compiled rollout runtimes plugged into ManagerBasedRlEnv (#2771)."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene.entities import EntityInitialState, SceneEntitySpec

from unilab.base.contracts import (
    CompiledRolloutEnv,
    CompiledStepRuntime,
    RolloutTensorBuffers,
)
from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg
from unilab.compiler.config import CompileCfg, CompileMode
from unilab.envs.manager_based_rl_env import (
    ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg,
    make_manager_based_rl_env,
)
from unilab.managers import (
    ActionTerm,
    ActionTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
)


def _write_multi_entity_sources(root: Path) -> tuple[Path, Path, Path]:
    robot = root / "robot.xml"
    robot.write_text(
        """<mujoco><compiler angle="radian"/><worldbody><body name="base">
      <geom name="base_geom" type="sphere" size=".1" mass="1"/><body name="finger" pos="0 0 .3">
      <joint name="hinge" axis="0 1 0" range="-1 1" damping="0.5"/><geom name="finger_geom" type="sphere" size=".05" mass=".5"/>
      </body></body></worldbody><actuator><position name="drive" joint="hinge" kp="5" kv="0.5"/>
      </actuator></mujoco>""",
        encoding="utf-8",
    )
    obj = root / "object.xml"
    obj.write_text(
        """<mujoco><compiler angle="radian"/><worldbody><body name="base">
      <freejoint/><geom name="object_geom" type="box" size=".1 .1 .1" mass="1"/>
      </body></worldbody></mujoco>""",
        encoding="utf-8",
    )
    table = root / "table.xml"
    table.write_text(
        """<mujoco><worldbody><body name="base"><geom name="table_geom" type="box" size="2 2 .1" mass="10"/>
      </body></worldbody></mujoco>""",
        encoding="utf-8",
    )
    return robot, obj, table


@dataclass(kw_only=True)
class _SimpleDriveActionCfg(ActionTermCfg):
    def build(self, env: ManagerBasedRlEnv) -> _SimpleDriveAction:
        return _SimpleDriveAction(self, env)


class _SimpleDriveAction(ActionTerm):
    def __init__(self, cfg: _SimpleDriveActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.values = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=env.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self.values

    def process_actions(self, actions: torch.Tensor) -> None:
        self.values.copy_(actions)

    def apply_actions(self) -> None:
        self._entity.data.write_ctrl(self.values)

    def reset(self, env_ids: Any = None) -> None:
        if env_ids is None:
            self.values.zero_()
        else:
            self.values[env_ids] = 0.0


def _multi_entity_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    read_plan = env.scene.read_plan
    if read_plan is not None and read_plan.ready:
        robot_jp = read_plan.joint_tensor_view("robot").joint_pos
        obj_pos = read_plan.body_tensor_view("object", ("base",)).pos_w[:, 0, :]
    else:
        robot_jp = env.scene["robot"].data.default_joint_pos(env.device).expand(env.num_envs, -1)
        obj_pos = (
            env.scene["object"].data.default_root_state(env.device)[:, :3].expand(env.num_envs, -1)
        )
    return torch.cat((robot_jp, obj_pos), dim=1).to(dtype=torch.float32, device=env.device)


def _noop_reset(env: ManagerBasedRlEnv, env_ids: Any) -> None:
    del env, env_ids


def _build_multi_entity_cfg(
    tmp_path: Path,
    *,
    compile_mode: CompileMode = "custom",
) -> ManagerBasedRlEnvCfg:
    robot, obj, table = _write_multi_entity_sources(tmp_path)
    scene = SceneCfg(
        entity_assets=(
            SceneEntitySpec(
                "robot",
                ModelSourceDescriptor(str(robot)),
                root_mode="fixed",
                initial_state=EntityInitialState(position=(-1.0, 0.0, 0.5)),
            ),
            SceneEntitySpec(
                "object",
                ModelSourceDescriptor(str(obj)),
                kind="rigid",
                initial_state=EntityInitialState(position=(0.0, 0.0, 0.8)),
            ),
            SceneEntitySpec(
                "table",
                ModelSourceDescriptor(str(table)),
                kind="rigid",
                root_mode="fixed",
            ),
        ),
        entities={
            "robot": EntityCfg(
                root_body_name="robot/base",
                physical_entity="robot",
                joint_names=("robot/hinge",),
                actuator_names=("robot/drive",),
            ),
            "object": EntityCfg(
                root_body_name="object/base",
                physical_entity="object",
                joint_names=(),
                actuator_names=(),
            ),
            "table": EntityCfg(
                root_body_name="table/base",
                physical_entity="table",
                joint_names=(),
                actuator_names=(),
            ),
        },
        primary_entity="robot",
    )
    return ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=0.001,
        ctrl_dt=0.002,
        max_episode_seconds=0.02,
        autoreset_cuda_graph=False,
        observations={
            "policy": ObservationGroupCfg(
                terms={"state": ObservationTermCfg(func=_multi_entity_obs)}
            )
        },
        actions={"drive": _SimpleDriveActionCfg(entity_name="robot")},
        events={"noop": EventTermCfg(func=_noop_reset, mode="reset")},
        compile=CompileCfg(mode=compile_mode),
        seed=7,
    )


class _MultiEntityCustomRuntime:
    """Task-owned CompiledStepRuntime for a 3-entity scene (no private monkeypatching)."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        compile_cfg: CompileCfg,
        rollout_buffers: RolloutTensorBuffers,
    ) -> None:
        self._env = env
        self._cfg = compile_cfg
        self._buffers = rollout_buffers
        self._device = env.device
        views = env.backend.get_state_views(("qpos", "qvel"), device=self._device)
        self._qpos_view = views["qpos"]
        self._qvel_view = views["qvel"]
        self._default_qpos = self._qpos_view.clone()
        self._default_qvel = torch.zeros_like(self._qvel_view)
        self._all_mask = torch.ones((env.num_envs,), dtype=torch.bool, device=self._device)
        self._step_idx = torch.zeros((env.num_envs,), dtype=torch.int64, device=self._device)
        self._ctrl = torch.zeros((env.num_envs, 1), dtype=torch.float32, device=self._device)
        self._rng = (
            torch.Generator(device=self._device).manual_seed(123)
            if self._device.type == "cuda"
            else None
        )
        self.reset_calls = 0
        self.step_calls = 0
        self.standalone_calls = 0
        self.replay_calls = 0
        self.host_transition_calls = 0
        self.released = False

    @property
    def rollout_buffers(self) -> RolloutTensorBuffers:
        return self._buffers

    @property
    def supports_device_graph_capture(self) -> bool:
        return self._env._supports_external_step_capture()

    def bind_step_capture(self, stream: torch.cuda.Stream) -> AbstractContextManager[None]:
        return self._env._bind_external_rollout_capture(stream)

    def graph_generators(self) -> tuple[torch.Generator, ...]:
        base_gens = tuple(self._env._graph_generators())
        return (*base_gens, self._rng) if self._rng is not None else base_gens

    def on_graph_replay(self) -> None:
        self.replay_calls += 1
        self._env._replay_external_rollout_capture()

    def _write_obs_from_views(self, dst: torch.Tensor) -> None:
        # 4-dim obs: [robot hinge qpos (1), object base xyz (3)] directly from state views.
        dst[:, 0].copy_(self._qpos_view[:, 0])
        dst[:, 1:4].copy_(self._qpos_view[:, 1:4])

    def reset_in_place(self) -> None:
        self.reset_calls += 1
        env = self._env
        buf = self._buffers
        if env.state is None:
            env.init_state()
        else:
            env.reset(None)
        views = env.backend.get_state_views(("qpos", "qvel"), device=self._device)
        self._default_qpos.copy_(views["qpos"])
        self._default_qvel.zero_()
        self._step_idx.zero_()
        self._write_obs_from_views(buf.obs_actor)
        buf.next_obs_actor.copy_(buf.obs_actor)
        buf.reward.zero_()
        buf.terminated.fill_(False)
        buf.truncated.fill_(False)
        buf.done.fill_(False)
        buf.finite_ok.fill_(True)

    def step_in_place(self) -> None:
        self.step_calls += 1
        env = self._env
        buf = self._buffers
        self._ctrl.copy_(buf.action.clamp(-1.0, 1.0))
        env.backend.step_tensor(self._ctrl, env.cfg.sim_substeps)
        if callable(getattr(env.backend, "publish_tensor_views", None)):
            env.backend.publish_tensor_views()

        env.record_host_transition("custom_runtime.tick", self._record_host_tick)
        self._write_obs_from_views(buf.next_obs_actor)
        if self._rng is not None:
            noise = torch.randn(
                (env.num_envs, 1), device=self._device, dtype=torch.float32, generator=self._rng
            )
            buf.next_obs_actor[:, :1].add_(noise * 1e-4)

        buf.reward.copy_(1.0 - buf.action.pow(2).squeeze(-1))
        self._step_idx.add_(1)
        torch.ge(self._step_idx, 4, out=buf.truncated)
        buf.terminated.fill_(False)
        buf.done.copy_(buf.truncated)

        # Fixed-shape masked autoreset across both robot and object entities.
        env.backend.set_state_tensor_mask(
            buf.done,
            qpos=self._default_qpos,
            qvel=self._default_qvel,
        )
        if callable(getattr(env.backend, "publish_tensor_views", None)):
            env.backend.publish_tensor_views()
        self._step_idx.masked_fill_(buf.done, 0)
        self._write_obs_from_views(buf.obs_actor)
        buf.finite_ok[0] = (
            torch.isfinite(buf.obs_actor).all()
            & torch.isfinite(buf.next_obs_actor).all()
            & torch.isfinite(buf.reward).all()
        )
        capturing = self._device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not capturing:
            env.step_counter += 1
            env.common_step_counter += 1
            env._sim_step_counter += env.cfg.sim_substeps
            env.step_counter_tensor.fill_(env.step_counter)

    def _record_host_tick(self) -> None:
        self.host_transition_calls += 1

    def step_with_standalone_graph(self) -> None:
        self.standalone_calls += 1
        self.step_in_place()

    def release_graphs(self) -> None:
        self.released = True
        self._env._release_external_rollout_captures()


class _MultiEntityCustomCompiledEnv(ManagerBasedRlEnv):
    """Multi-entity subclass supplying a custom CompiledStepRuntime via _build_compiled_runtime."""

    def _build_compiled_runtime(
        self,
        compile_cfg: CompileCfg,
        rollout_buffers: RolloutTensorBuffers,
    ) -> CompiledStepRuntime | None:
        if compile_cfg.mode == "custom":
            return _MultiEntityCustomRuntime(self, compile_cfg, rollout_buffers)
        return super()._build_compiled_runtime(compile_cfg, rollout_buffers)


def test_compile_cfg_custom_mode_and_stock_fail_closed(tmp_path: Path) -> None:
    cfg_custom = CompileCfg(mode="custom")
    cfg_custom.validate()
    assert cfg_custom.mode == "custom"

    # Stock ManagerBasedRlEnv fails closed immediately on mode="custom" before trace_task_ir.
    env_cfg = _build_multi_entity_cfg(tmp_path, compile_mode="custom")
    with pytest.raises(ValueError, match="_build_compiled_runtime"):
        make_manager_based_rl_env(env_cfg, num_envs=2, backend_type="mujoco")

    # Stock ManagerBasedRlEnv still refuses multi-entity scenes on built-in mode="inductor".
    env_cfg_inductor = _build_multi_entity_cfg(tmp_path, compile_mode="inductor")
    with pytest.raises(NotImplementedError, match="single-entity 'robot' scene"):
        make_manager_based_rl_env(env_cfg_inductor, num_envs=2, backend_type="mujoco")


def test_build_compiled_runtime_hook_validates_protocol_buffers_and_none(tmp_path: Path) -> None:
    class _BadProtocolEnv(ManagerBasedRlEnv):
        def _build_compiled_runtime(
            self, compile_cfg: CompileCfg, rollout_buffers: RolloutTensorBuffers
        ) -> Any:
            del compile_cfg, rollout_buffers
            return object()

    with pytest.raises(TypeError, match="CompiledStepRuntime or None"):
        make_manager_based_rl_env(
            _build_multi_entity_cfg(tmp_path, compile_mode="custom"),
            num_envs=2,
            backend_type="mujoco",
            env_cls=_BadProtocolEnv,
        )

    class _MismatchedBuffersEnv(ManagerBasedRlEnv):
        def _build_compiled_runtime(
            self, compile_cfg: CompileCfg, rollout_buffers: RolloutTensorBuffers
        ) -> CompiledStepRuntime | None:
            other_buffers = self._allocate_rollout_buffers()
            assert other_buffers is not rollout_buffers
            return _MultiEntityCustomRuntime(self, compile_cfg, other_buffers)

    with pytest.raises(ValueError, match="must bind the RolloutTensorBuffers"):
        make_manager_based_rl_env(
            _build_multi_entity_cfg(tmp_path, compile_mode="custom"),
            num_envs=2,
            backend_type="mujoco",
            env_cls=_MismatchedBuffersEnv,
        )

    class _OptOutRuntimeEnv(ManagerBasedRlEnv):
        def _build_compiled_runtime(
            self, compile_cfg: CompileCfg, rollout_buffers: RolloutTensorBuffers
        ) -> CompiledStepRuntime | None:
            del compile_cfg, rollout_buffers
            return None

    env = make_manager_based_rl_env(
        _build_multi_entity_cfg(tmp_path, compile_mode="custom"),
        num_envs=2,
        backend_type="mujoco",
        env_cls=_OptOutRuntimeEnv,
    )
    try:
        assert env.compiled_runtime is None
        assert env.supports_device_graph_capture is False
    finally:
        env.close()


def test_multi_entity_subclass_delegates_compiled_runtime_on_cpu(tmp_path: Path) -> None:
    env = make_manager_based_rl_env(
        _build_multi_entity_cfg(tmp_path, compile_mode="custom"),
        num_envs=4,
        backend_type="mujoco",
        env_cls=_MultiEntityCustomCompiledEnv,
    )
    runtime = env.compiled_runtime
    assert isinstance(env, CompiledRolloutEnv)
    assert isinstance(runtime, _MultiEntityCustomRuntime)
    assert isinstance(runtime, CompiledStepRuntime)
    assert runtime.rollout_buffers is env.rollout_buffers
    assert env.supports_device_graph_capture is False

    try:
        env.reset_in_place()
        assert runtime.reset_calls == 1
        env.rollout_buffers.action.fill_(0.25)
        env.step_in_place()
        assert runtime.step_calls == 1
        assert runtime.host_transition_calls == 1
        assert env.step_counter == 1
        assert int(env.step_counter_tensor.item()) == 1

        state = env.step(torch.full((4, 1), -0.25, dtype=torch.float32))
        assert runtime.standalone_calls == 1
        assert runtime.step_calls == 2
        assert state.obs["obs"].shape == (4, 4)
        assert torch.isfinite(state.obs["obs"]).all()
        assert torch.isfinite(state.reward).all()
    finally:
        env.close()

    assert runtime.released is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for mjwarp dual-stream")
def test_multi_entity_custom_runtime_colocated_dual_stream_mjwarp(tmp_path: Path) -> None:
    """Multi-entity subclass drives ColocatedOffPolicyRunner dual-stream graph capture on mjwarp."""
    from unilab.rl.algos.flash_sac.learner import FlashSACLearner
    from unilab.rl.runtime.offpolicy.colocated_runner import ColocatedOffPolicyRunner

    env = make_manager_based_rl_env(
        _build_multi_entity_cfg(tmp_path, compile_mode="custom"),
        num_envs=8,
        backend_type="mjwarp",
        env_cls=_MultiEntityCustomCompiledEnv,
    )
    runtime = env.compiled_runtime
    assert isinstance(runtime, _MultiEntityCustomRuntime)
    assert isinstance(runtime, CompiledStepRuntime)
    assert isinstance(env, CompiledRolloutEnv)
    assert env.device.type == "cuda"
    assert env.supports_device_graph_capture is True

    learner = FlashSACLearner(
        obs_dim=4,
        action_dim=1,
        critic_obs_dim=4,
        device=str(env.device),
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=11,
        use_amp=True,
        use_compile=True,
        compile_full_objectives=True,
        use_whole_cycle_cuda_graph=True,
        fuse_learner_steps=True,
    )
    runner = ColocatedOffPolicyRunner(
        learner=learner,
        env=env,
        env_name="MultiEntityCustomCompiled",
        algo_type="flashsac",
        num_envs=8,
        replay_buffer_n=16,
        batch_size=8,
        learning_starts=4,
        updates_per_step=2,
        policy_frequency=2,
        device=str(env.device),
        sim_backend="mjwarp",
        seed=11,
        collector_metrics_interval=3,
        replay_storage_dtype="float16",
    )
    assert runner.runtime_manifest["execution_mode"] == "single_process_dual_stream"
    assert runner.runtime_manifest["rollout_cuda_graph"] is True

    try:
        runner.learn(
            max_iterations=6,
            save_interval=0,
            log_dir=str(tmp_path / "run_multi_entity"),
            logger_type="none",
        )
        summary = runner.last_run_summary
        assert summary is not None
        assert summary["status"] == "completed"
        assert summary["completed_iterations"] == 6
        # 4 warmup chunks + 6 training iterations = 10 graph replays
        assert runtime.replay_calls == 10
        # 2 eager warmups + 1 capture pass + 10 graph replays = 13 host transitions
        assert runtime.host_transition_calls == 13
        # 2 eager warmups + 10 replays (capture pass does not advance host counters)
        assert env.step_counter == 12
        assert int(env.step_counter_tensor.item()) == env.step_counter
        assert bool(env.rollout_buffers.finite_ok.item()) is True
    finally:
        runner.close()

    assert runtime.released is True
