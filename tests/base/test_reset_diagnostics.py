"""Unit tests for fixed-shape reset interval accumulators."""

from __future__ import annotations

import pytest
import torch

from unilab.base.reset_diagnostics import ResetDoneDiagnostics


def test_cpu_accumulates_and_drains_one_interval() -> None:
    diagnostics = ResetDoneDiagnostics(torch.device("cpu"))
    diagnostics.begin()
    diagnostics.add_count("reset_done_count", 3)
    with diagnostics.measure("reset_done_terminal_obs_ms"):
        pass
    diagnostics.add_host_timings(
        {
            "reset_done_terminal_obs_ms": 100.0,
            "reset_done_command_event_ms": 2.5,
            "not_a_reset_key": 9.0,
        }
    )

    published = diagnostics.publish()
    assert published["reset_done_count"] == 3.0
    assert 0.0 <= published["reset_done_terminal_obs_ms"] < 100.0
    assert published["reset_done_command_event_ms"] == 2.5
    assert "not_a_reset_key" not in published
    assert set(diagnostics.publish().values()) == {0.0}


def test_count_api_rejects_timing_keys() -> None:
    diagnostics = ResetDoneDiagnostics(torch.device("cpu"))
    with pytest.raises(ValueError, match="is not a count"):
        diagnostics.add_count("reset_done_reset_call_ms", 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_replays_accumulate_device_timings() -> None:
    diagnostics = ResetDoneDiagnostics(torch.device("cuda"))

    def body() -> None:
        diagnostics.add_count("reset_done_count", 2)
        with diagnostics.measure("reset_done_terminal_obs_ms"):
            torch.cuda._sleep(10000)

    body()
    diagnostics.publish()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    diagnostics.begin()
    with torch.cuda.graph(graph):
        body()
    graph.replay()
    graph.replay()

    published = diagnostics.publish()
    assert published["reset_done_count"] == 4.0
    assert published["reset_done_terminal_obs_ms"] > 0.0
    assert set(diagnostics.publish().values()) == {0.0}
