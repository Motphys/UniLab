"""Unit tests for fixed-shape reset interval accumulators."""

from __future__ import annotations

import warnings
from contextlib import nullcontext

import pytest
import torch

import unilab.base.reset_diagnostics as reset_diag_module
from unilab.base.reset_diagnostics import ResetDoneDiagnostics, _clock_kernels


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


def test_clock_kernels_warns_once_and_caches_none_on_ptx_runtime_error(monkeypatch) -> None:
    calls = 0

    def fake_compile(source, name):
        nonlocal calls
        calls += 1
        raise RuntimeError("the driver cannot load this PTX version")

    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", fake_compile, raising=False)
    _clock_kernels.cache_clear()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _clock_kernels(0) is None
            assert _clock_kernels(0) is None
        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert len(runtime_warnings) == 1
        assert "fixed-shape CUDA reset timing is unavailable on cuda:0" in str(
            runtime_warnings[0].message
        )
        assert calls == 1
    finally:
        _clock_kernels.cache_clear()


def test_measure_runs_body_and_keeps_timings_zero_without_clock_kernels(monkeypatch) -> None:
    diagnostics = ResetDoneDiagnostics(torch.device("cpu"))
    monkeypatch.setattr(diagnostics, "_device", torch.device("cuda", 0))
    monkeypatch.setattr(reset_diag_module, "_clock_kernels", lambda index: None)

    diagnostics.begin()
    ran: list[bool] = []
    with diagnostics.measure("reset_done_terminal_obs_ms"):
        ran.append(True)
    diagnostics.add_count("reset_done_count", 2)
    diagnostics.add_host_timings(
        {"reset_done_terminal_obs_ms": 12.0, "reset_done_command_event_ms": 3.0}
    )

    published = diagnostics.publish()
    assert ran == [True]
    assert published["reset_done_count"] == 2.0
    assert published["reset_done_terminal_obs_ms"] == 0.0
    assert published["reset_done_command_event_ms"] == 3.0


def test_measure_accumulates_with_supplied_clock_kernels(monkeypatch) -> None:
    diagnostics = ResetDoneDiagnostics(torch.device("cpu"))
    monkeypatch.setattr(diagnostics, "_device", torch.device("cuda", 0))
    events: list[str] = []

    def record(*, grid, block, args):
        events.append("record")

    def accumulate(*, grid, block, args):
        events.append("accumulate")
        args[1].add_(1.5)
        args[2].fill_(1.5)

    monkeypatch.setattr(reset_diag_module, "_clock_kernels", lambda index: (record, accumulate))
    with diagnostics.measure("reset_done_terminal_obs_ms"):
        events.append("body")

    assert events == ["record", "body", "accumulate"]
    assert diagnostics.publish()["reset_done_terminal_obs_ms"] == 1.5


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
