"""Validate the portable deformable declaration and native Manager rollout."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.backend_factory import env_backend_kwargs
from unilab.base.config_adapter import EnvConfigAdapter
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.base.entity import EntityScene, SceneTensorReadPlan
from unilab.envs import ManagerBasedRlEnvCfg

ROOT = Path(__file__).resolve().parents[3]


def _owner_config(backend: str):
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        return compose("config", overrides=[f"task=soft_gripper_lift/{backend}"])


@pytest.mark.parametrize("backend", ["enjade", "newton", "isaacsim", "libuipc"])
def test_deformable_meshes_materialize_from_hydra(backend: str) -> None:
    from unisim import scene as scene_api

    cfg = _owner_config(backend)
    env_cfg = ManagerBasedRlEnvCfg()
    overrides = EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override()
    if not hasattr(scene_api, "DeformableMesh"):
        with pytest.raises(RuntimeError, match="FEM meshes require a UniSim build"):
            apply_cfg_overrides(env_cfg, overrides)
        return
    from unisim.scene import DeformableMesh

    apply_cfg_overrides(env_cfg, overrides)
    env_cfg.validate()
    scene = env_cfg.scene
    assert scene is not None
    (mesh,) = scene.deformable_meshes
    assert isinstance(mesh, DeformableMesh)
    assert mesh.name == "object"
    assert tuple(env_cfg.observations["policy"].terms["nodes"].tensor_deformable_names) == (
        mesh.name,
    )
    assert tuple(env_cfg.rewards["lift"].tensor_deformable_names) == (mesh.name,)
    assert mesh.vertices.shape == (4, 3)
    assert mesh.elements.shape == (1, 4)
    assert not mesh.vertices.flags.writeable
    if backend == "libuipc":
        assert env_cfg.libuipc_device_id == 0
        assert not env_cfg.libuipc_device_io
        assert env_cfg.collector_tensor_device == "cuda:0"
        assert env_backend_kwargs(env_cfg)["libuipc_device_id"] == 0
        apply_cfg_overrides(env_cfg, {"libuipc_device_io": True})
        assert env_backend_kwargs(env_cfg)["libuipc_device_io"] is True
    apply_cfg_overrides(scene, {"deformable_meshes": []})
    assert scene.deformable_meshes == ()


def test_nodal_views_reject_misaligned_velocities():
    views = {"positions": torch.zeros(2, 4, 3), "velocities": torch.zeros(2, 3, 3)}
    scene = EntityScene(
        {}, SimpleNamespace(num_envs=2, get_deformable_views=Mock(return_value=views))
    )
    with pytest.raises(ValueError, match="velocities shape"):
        scene.deformable_views("part")


def test_nodal_views_are_shared_until_the_read_plan_closes():
    from unilab.tasks.manipulation.soft_gripper import lift_reward, node_state

    nodes = torch.zeros(2, 4, 3)
    read = Mock(return_value={"positions": nodes, "velocities": torch.ones_like(nodes)})
    backend = SimpleNamespace(
        num_envs=2,
        get_deformable_views=read,
        get_state_views=lambda names, device: {name: torch.zeros(2, 1) for name in names},
    )
    scene = EntityScene({}, backend)
    env = SimpleNamespace(scene=scene)
    assert node_state(env, "part").shape == (2, 24)
    read.reset_mock()
    plan = scene.read_plan = SceneTensorReadPlan(
        scene=scene,
        device=torch.device("cpu"),
        entities={},
        sensor_names={},
        body_names={},
        body_fields={},
        packet_names=(),
        packet_sensor_owners={},
        packet_body_axes={},
        packet_body_blocks=False,
        host_plan=None,
        body_pair_contact_names={},
        deformable_names=("part",),
    )
    with pytest.raises(RuntimeError, match="must be refreshed"):
        node_state(env, "part")
    read.assert_not_called()
    plan.refresh()
    read.assert_called_once()
    with pytest.raises(ValueError, match="not compiled"):
        node_state(env, "unknown")
    assert lift_reward(env, "part", 0.1).tolist() == [0.0, 0.0]
    nodes[0, :, 2] = 0.1
    plan.refresh()
    assert lift_reward(env, "part", 0.1).tolist() == [1.0, 0.0]
    torch.testing.assert_close(node_state(env, "part")[:, :12], nodes.flatten(1))
    read.assert_called_once_with("part", device=torch.device("cpu"))
    plan.close()
    assert not plan._deformable_views
    with pytest.raises(RuntimeError, match="closed"):
        node_state(env, "part")
    read.assert_called_once()
    scene.read_plan = None
    node_state(env, "part")
    assert read.call_count == 2


@pytest.mark.slow
@pytest.mark.parametrize(
    ("backend", "device_io"),
    [
        pytest.param("enjade", False, id="enjade"),
        pytest.param("newton", False, id="newton"),
        pytest.param("isaacsim", False, id="isaacsim"),
        pytest.param("libuipc", False, id="libuipc"),
        pytest.param("libuipc", True, id="libuipc_device_io"),
    ],
)
def test_soft_gripper_manager_rollout_and_selected_reset(backend: str, device_io: bool) -> None:
    from unisim.backend.base import TensorExecution
    from unisim.capabilities import SupportLevel

    if not torch.cuda.is_available():
        pytest.skip("Coupled simulation requires a CUDA GPU")
    if backend in {"newton", "enjade"}:
        pytest.importorskip(backend)
    elif backend == "isaacsim":
        from unisim.backend.isaacsim.dependencies import isaacsim_runtime_available

        if not isaacsim_runtime_available():
            pytest.skip("Isaac Sim external worker is unavailable")
    else:
        pytest.importorskip("uipc")
        if device_io:
            from uipc import core

            if not hasattr(core, "AffineBodyDeviceStateFeature"):
                pytest.importorskip("_uipc_training_device")
    registry.ensure_registries()
    cfg = _owner_config(backend)
    if device_io:
        cfg.env.libuipc_device_io = True
        cfg.env.collector_tensor_device = None
    env = registry.make(
        cfg.training.task_name,
        sim_backend=backend,
        env_cfg_override=EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override(),
        num_envs=2,
    )
    try:

        def node_snapshot():
            # Do not retain borrowed CUDA IPC view owners across env.close().
            state = env.backend.get_deformable_views("object", device=env.device)
            assert state["positions"].is_cuda and state["velocities"].is_cuda
            return state["positions"].clone(), {
                name: value.data_ptr() for name, value in state.items()
            }

        obs, _ = env.reset(seed=123)
        env.set_episode_length_buf(torch.zeros(2, dtype=torch.long, device=env.device))
        assert obs["obs"].shape == (2, 30)
        assert torch.isfinite(obs["obs"]).all()
        initial, addresses = node_snapshot()
        assert initial.shape == (2, 4, 3)
        rigid_initial = {
            name: value.clone()
            for name, value in env.backend.get_state_views(("qpos", "qvel")).items()
        }
        widths = env.backend.get_public_state_widths()
        assert rigid_initial["qpos"].shape == (2, widths.nq)
        assert rigid_initial["qvel"].shape == (2, widths.nv)

        capabilities = env.backend.get_capabilities()
        force_support = capabilities.get("deformable.force.tensor").support
        if backend in {"newton", "libuipc"}:
            assert force_support is SupportLevel.EXACT
        host_plan = None
        if backend == "libuipc":
            assert capabilities.get("deformable.state.alias").support is SupportLevel.UNSUPPORTED
            read_plan = env.scene.read_plan
            assert read_plan is not None
            host_plan = read_plan.host_plan
            if device_io:
                assert (
                    env.backend.get_tensor_capabilities().execution
                    is TensorExecution.DEVICE_RESIDENT
                )
                assert host_plan is None
                transfers_before = env.backend.get_tensor_transfer_stats()
            else:
                assert host_plan is not None
                transfers_before = host_plan.transfer_stats
        if force_support is SupportLevel.EXACT:
            forces = torch.zeros_like(initial)
            forces[1, :, 2] = 0.1
            env.backend.set_deformable_force_tensor("object", forces)
            if device_io:
                after_force = env.backend.get_tensor_transfer_stats()
                assert after_force["d2h_count"] == transfers_before["d2h_count"] + 1
                assert after_force["d2h_bytes"] == transfers_before["d2h_bytes"] + 1
        elif capabilities.get("deformable.state.write_tensor").support is SupportLevel.EXACT:
            # PhysX 5.1 supports nodal state commits but no tensor nodal loads.
            velocities = torch.zeros_like(initial[1:])
            velocities[..., 2] = 0.2
            env.backend.set_deformable_state_tensor(
                "object", torch.tensor([1], device=env.device), initial[1:], velocities
            )
        actions = torch.zeros((2, 3), device=env.device)
        actions[1] = 0.5
        # Exercise the landing for read-only meshes without external loads.
        writable = capabilities.get("deformable.state.write_tensor").support is SupportLevel.EXACT
        for _ in range(1 if writable else 16):
            result = env.step(actions)
            errors = result.info.get("simulation_error")
            if errors is not None:
                assert not errors.any(), (errors, result.info["failed_frame"])
            assert torch.isfinite(result.obs["obs"]).all()
            assert torch.isfinite(result.reward).all()
        if host_plan is not None:
            transfers_after = host_plan.transfer_stats
            assert transfers_after["d2h_count"] > transfers_before["d2h_count"]
            assert transfers_after["d2d_count"] > transfers_before["d2d_count"]
        elif device_io:
            transfers_after = env.backend.get_tensor_transfer_stats()
            # Exactly one validation byte per control batch, independent of
            # substep count. Force, control and state payloads stay on device.
            assert transfers_after["d2h_count"] == after_force["d2h_count"] + 1
            assert transfers_after["d2h_bytes"] == after_force["d2h_bytes"] + 1
            assert transfers_after["d2d_count"] > transfers_before["d2d_count"]
        before, updated_addresses = node_snapshot()
        assert updated_addresses == addresses
        if force_support is SupportLevel.EXACT or writable:
            assert not torch.equal(before[0], before[1])
        else:
            # Read-only nodes still advance under gravity in both worlds.
            assert not torch.equal(before, initial)
            assert before[..., 2].min() >= -1e-5
        rigid_before = {
            name: value.clone()
            for name, value in env.backend.get_state_views(("qpos", "qvel")).items()
        }
        assert not torch.equal(rigid_before["qpos"][1], rigid_initial["qpos"][1])

        env.reset(env_ids=torch.tensor([0], device=env.device))
        after, _ = node_snapshot()
        torch.testing.assert_close(after[0], initial[0])
        torch.testing.assert_close(after[1], before[1])
        rigid_after = {
            name: value.clone()
            for name, value in env.backend.get_state_views(("qpos", "qvel")).items()
        }
        for name, value in rigid_after.items():
            torch.testing.assert_close(value[0], rigid_initial[name][0])
            torch.testing.assert_close(value[1], rigid_before[name][1])
    finally:
        env.close()
