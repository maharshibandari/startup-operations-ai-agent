"""Tool implementations and the registry that validates and runs them."""
from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..store import RunStore
from .actions import build_action_tools
from .docs import build_doc_tools
from .metrics import build_metric_tools
from .registry import ToolContext, ToolRegistry, ToolSpec


def build_registry(settings: Settings, store: RunStore) -> ToolRegistry:
    """The tool surface the agent gets. Deliberately small."""
    ctx = ToolContext(store=store, data_dir=Path(settings.data_dir))
    specs: list[ToolSpec] = []
    specs.extend(build_doc_tools(ctx))
    specs.extend(build_metric_tools(ctx))
    specs.extend(build_action_tools(ctx))
    return ToolRegistry(specs, ctx)


__all__ = ["ToolRegistry", "ToolSpec", "ToolContext", "build_registry"]
