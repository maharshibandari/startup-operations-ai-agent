"""Shared test fixtures.

The autouse `no_network` fixture is the guarantee behind the "runs with no paid API key"
claim: if any test path tries to open a socket, the test fails instead of quietly reaching
for a model.
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from startup_ops_agent.config import REPO_ROOT, Settings  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def guard(*args, **kwargs):
        raise AssertionError("this test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "STARTUP_OPS_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env(
        data_dir=REPO_ROOT / "data", runs_dir=tmp_path / "runs", provider="offline"
    )
