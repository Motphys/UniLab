from __future__ import annotations

from pathlib import Path

import pytest
from scripts.tools.support_matrix import (
    BACKENDS,
    BEGIN_MARKER,
    END_MARKER,
    SHELVED_BACKENDS,
    EntrypointSpec,
    EvidenceLevel,
    _configured_entries,
    _load_task_owner,
    build_support_rows,
)
from unisim.capabilities import SupportLevel
from unisim.capabilities.inventory import get_tensor_platform_profiles
from unisim.manifest import ADAPTER_SPECS

from unilab.base.process_device import unilab_backend_name, unisim_adapter_name

ROOT = Path(__file__).resolve().parents[2]


def test_support_matrix_exposes_only_supported_backends() -> None:
    """Retired UniSim adapters stay shelved out of UniLab's generated matrix."""
    assert SHELVED_BACKENDS == frozenset({"genesis", "drake", "superdex", "isaacgym"})
    for row in build_support_rows(ROOT):
        assert set(row.cells) == set(BACKENDS)


# CPU-bound on the single-core CI runner; kept in the slow lane (make test-slow).
pytestmark = pytest.mark.slow


def _row(entrypoint_label: str, task_slug: str):
    for row in build_support_rows(ROOT):
        if row.entrypoint_label == entrypoint_label and row.task_slug == task_slug:
            return row
    raise AssertionError(f"Missing support row: {entrypoint_label} / {task_slug}")


def _generated_block(language: str) -> str:
    language_dirs = {"en": "en", "zh": "zh_CN"}
    path = (
        ROOT
        / "docs"
        / "sphinx"
        / "source"
        / language_dirs[language]
        / "5-reference"
        / "5-support_matrix.md"
    )
    content = path.read_text(encoding="utf-8")
    begin = content.index(BEGIN_MARKER)
    end = content.index(END_MARKER)
    return content[begin : end + len(END_MARKER)]


def _section(block: str, title: str) -> list[str]:
    lines = block.splitlines()
    start = lines.index(f"### {title}")
    try:
        end = next(
            index
            for index, line in enumerate(lines[start + 1 :], start=start + 1)
            if line.startswith("### ")
        )
    except StopIteration:
        end = len(lines)
    return lines[start + 1 : end]


def _table_rows(section: list[str]) -> list[list[str]]:
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in section
        if line.lstrip().startswith("|")
    ]
    assert rows
    return rows


def test_support_matrix_marks_go2_ppo_backends_as_tested():
    row = _row("PPO (torch)", "go2_joystick_flat")

    assert row.cells["mujoco"].level == EvidenceLevel.TESTED
    assert row.cells["mjwarp"].level == EvidenceLevel.REGISTERED
    # Restoring the pre-shelving owner restores its prior generated grade:
    # generic config coverage promotes configured Motrix owners to Tested.
    assert row.cells["motrix"].level is EvidenceLevel.TESTED
    appo_row = _row("APPO (torch)", "go2_joystick_flat")
    assert appo_row.cells["motrix"].level is EvidenceLevel.TESTED


def test_support_matrix_marks_validated_g1_mjwarp_entrypoints_as_tested():
    torch_row = _row("PPO (torch)", "g1_walk_flat")
    sac_row = _row("SAC (torch)", "g1_walk_flat")

    assert torch_row.cells["mjwarp"].level == EvidenceLevel.TESTED
    assert sac_row.cells["mjwarp"].level == EvidenceLevel.TESTED


def test_backend_order_and_identity_follow_authoritative_unisim_profiles():
    """The matrix must not invent or reorder adapter identities."""
    declared = tuple(spec.name for spec in ADAPTER_SPECS)
    profiles = get_tensor_platform_profiles()

    assert declared == tuple(profiles)
    # BACKENDS carries UniLab names (mtxwarp); unisim profiles are keyed by
    # adapter name (motrix_gpu).
    assert BACKENDS == tuple(
        unilab_backend_name(backend) for backend in declared if backend not in SHELVED_BACKENDS
    )
    assert len(declared) == len(set(declared))
    assert all(profiles[backend].adapter == backend for backend in declared)
    assert all(
        isinstance(
            getattr(profiles[unisim_adapter_name(backend)], field),
            SupportLevel,
        )
        for backend in BACKENDS
        for field in (
            "reset_randomization",
            "fixed_variants",
            "host_pre_step_control",
            "packed_host_bridge",
        )
    )


def test_generator_renders_hardened_support_levels_without_enum_leakage():
    from scripts.generate_support_matrix import render_generated_block

    en_block = render_generated_block(ROOT, "en")
    zh_block = render_generated_block(ROOT, "zh")

    assert "SupportLevel." not in en_block
    assert "SupportLevel." not in zh_block
    assert "`mujoco`" in en_block
    mujoco_en = next(line for line in en_block.splitlines() if line.startswith("| `mujoco` |"))
    mujoco_zh = next(line for line in zh_block.splitlines() if line.startswith("| `mujoco` |"))
    assert mujoco_en.endswith("| unknown | unknown | Unsupported | Exact |")
    assert mujoco_zh.endswith("| unknown | unknown | 不支持 | 支持 |")
    assert "CPU-authoritative host bridge with explicit ROCm Torch buffers (`cuda`)" in mujoco_en


def test_owner_backend_identity_comes_from_training_sim_backend(
    tmp_path: Path,
) -> None:
    """A filename such as ``tensor`` must never disguise the selected adapter."""

    task_dir = tmp_path / "conf" / "demo-task"
    task_dir.mkdir(parents=True)
    owner = task_dir / "tensor.yaml"
    owner.write_text(
        "\n".join(
            (
                "training:",
                "  task_name: DemoTask",
                "  sim_backend: mjwarp",
            )
        ),
        encoding="utf-8",
    )
    (task_dir / "base.yaml").write_text("training: {}\n", encoding="utf-8")
    spec = EntrypointSpec(
        entrypoint_id="demo",
        label="Demo",
        config_dir="conf",
        task_glob="*/*.yaml",
    )

    assert _load_task_owner(owner) == ("DemoTask", "mjwarp")
    assert _configured_entries(tmp_path, spec) == {"demo-task": {"mjwarp": "DemoTask"}}


def test_platform_profiles_keep_host_and_device_boundaries_fail_closed() -> None:
    profiles = get_tensor_platform_profiles()

    for backend in ("mujoco", "motrix"):
        profile = profiles[backend]
        assert profile.execution.value == "host_bridge"
        assert profile.process_topology.value == "in_process"
        assert profile.data_plane.value == "host_bridge"
        assert profile.torch_devices == ("cpu", "cuda")

    for backend in ("mjwarp", "motrix_gpu"):
        profile = profiles[backend]
        assert profile.execution.value == "device_resident"
        assert profile.process_topology.value == "in_process"
        assert profile.data_plane.value == "direct"
        assert profile.torch_devices == ("cuda",)

    for backend in ("isaacgym", "isaacsim"):
        profile = profiles[backend]
        assert profile.execution.value == "device_resident"
        assert profile.process_topology.value == "external_worker"
        assert profile.data_plane.value == "cuda_ipc"
        assert profile.torch_devices == ("cuda",)
        assert "host Python paths are not inherited" in profile.worker_requirement

    if "libuipc" in profiles:
        libuipc = profiles["libuipc"]
        assert libuipc.execution.value == "host_bridge"
        assert libuipc.process_topology.value == "in_process"
        assert libuipc.data_plane.value == "host_bridge"
        assert libuipc.torch_devices == ("cuda",)
        assert libuipc.packed_host_bridge is SupportLevel.EXACT

    assert profiles["mujoco"].reset_randomization is SupportLevel.UNKNOWN
    assert profiles["mujoco"].fixed_variants is SupportLevel.UNKNOWN
    assert profiles["motrix"].reset_randomization is SupportLevel.UNKNOWN
    assert profiles["motrix"].fixed_variants is SupportLevel.UNKNOWN
    assert profiles["mjwarp"].reset_randomization is SupportLevel.UNSUPPORTED
    assert profiles["motrix_gpu"].fixed_variants is SupportLevel.UNSUPPORTED


def test_bilingual_generated_blocks_are_structurally_consistent():
    """Localization may differ; generated table structure and support data may not."""
    en_block = _generated_block("en")
    zh_block = _generated_block("zh")
    en_headings = tuple(line for line in en_block.splitlines() if line.startswith("### "))
    zh_headings = tuple(line for line in zh_block.splitlines() if line.startswith("### "))
    assert en_headings == zh_headings

    en_evidence = _table_rows(_section(en_block, "Evidence Grades"))
    zh_evidence = _table_rows(_section(zh_block, "Evidence Grades"))
    assert [row[0] for row in en_evidence[2:]] == [row[0] for row in zh_evidence[2:]]
    assert [len(row) for row in en_evidence] == [len(row) for row in zh_evidence]

    en_platform = _table_rows(_section(en_block, "Tensor Backend Platform Matrix"))
    zh_platform = _table_rows(_section(zh_block, "Tensor Backend Platform Matrix"))
    assert en_platform[0] == zh_platform[0]
    assert [row[0] for row in en_platform] == [row[0] for row in zh_platform]
    assert [row[:8] for row in en_platform] == [row[:8] for row in zh_platform]
    assert [len(row) for row in en_platform] == [len(row) for row in zh_platform]

    en_owners = _table_rows(_section(en_block, "Entrypoint x Task Owner"))
    zh_owners = _table_rows(_section(zh_block, "Entrypoint x Task Owner"))
    assert en_owners == zh_owners

    assert _section(en_block, "Source Index") == _section(zh_block, "Source Index")


def test_doc_checks_validate_current_generated_blocks_for_both_languages():
    from tests.scripts.doc_checks import check_generated_support_matrix

    language_dirs = {"en": "en", "zh": "zh_CN"}
    for language, language_dir in language_dirs.items():
        path = (
            ROOT
            / "docs"
            / "sphinx"
            / "source"
            / language_dir
            / "5-reference"
            / "5-support_matrix.md"
        )
        assert check_generated_support_matrix(path.read_text(encoding="utf-8"), path, ROOT) == []


def test_support_matrix_does_not_promote_unvalidated_mjwarp_entries():
    rows = build_support_rows(Path(__file__).resolve().parents[2])

    tested = {
        (row.entrypoint_label, row.task_slug)
        for row in rows
        if row.cells["mjwarp"].level >= EvidenceLevel.TESTED
    }
    assert tested == {
        ("PPO (torch)", "g1_walk_flat"),
        ("SAC (torch)", "g1_walk_flat"),
        ("FlashSAC (torch)", "g1_motion_tracking"),
    }
    appo_row = _row("APPO (torch)", "g1_walk_flat")
    assert appo_row.cells["mjwarp"].level == EvidenceLevel.REGISTERED


def test_generated_support_matrix_exposes_manager_owner_backends() -> None:
    from scripts.tools import support_matrix

    profiles = get_tensor_platform_profiles()
    assert support_matrix.BACKENDS == (
        "mujoco",
        "motrix",
        "mtxwarp",
        "mjwarp",
        *(("enjade",) if "enjade" in profiles else ()),
        "newton",
        *(("libuipc",) if "libuipc" in profiles else ()),
        "isaacsim",
    )


@pytest.mark.parametrize(
    ("backend", "tasks"),
    [
        ("enjade", {"g1_walk_flat", "franka_grasp_cloth", "soft_gripper_lift", "wuji_grasp_ball"}),
        ("libuipc", {"soft_gripper_lift", "franka_grasp_cloth", "wuji_grasp_ball"}),
    ],
)
def test_paired_ppo_owners_follow_installed_inventory(backend, tasks) -> None:
    configs = ROOT / "src/unilab/conf/ppo/task"
    assert {
        path.parent.name
        for path in configs.glob(f"*/{backend}.yaml")
        if _load_task_owner(path)[1] == backend
    } == tasks
    rows = build_support_rows(ROOT)
    if backend not in get_tensor_platform_profiles():
        assert all(backend not in row.cells for row in rows)
        return
    configured = {
        (row.entrypoint_label, row.task_slug, row.cells[backend].level)
        for row in rows
        if row.cells[backend].level >= EvidenceLevel.CONFIGURED
    }
    assert configured == {("PPO (torch)", slug, EvidenceLevel.CONFIGURED) for slug in tasks}
