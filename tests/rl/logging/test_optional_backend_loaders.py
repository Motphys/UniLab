"""Optional logging-backend loaders shared with the training-layer experiment tracker."""

from __future__ import annotations

import importlib

from unilab.rl.logging.base import load_wandb, tb_proto_modules


def test_load_wandb_returns_none_when_wandb_is_not_installed(monkeypatch):
    def missing(name: str):
        assert name == "wandb"
        raise ImportError("No module named 'wandb'")

    monkeypatch.setattr(importlib, "import_module", missing)

    assert load_wandb() is None


def test_load_wandb_returns_the_wandb_module(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(importlib, "import_module", lambda name: sentinel)

    assert load_wandb() is sentinel


def test_tb_proto_modules_returns_the_event_and_summary_modules():
    from tensorboard.compat.proto import event_pb2, summary_pb2

    assert tb_proto_modules() == (event_pb2, summary_pb2)
