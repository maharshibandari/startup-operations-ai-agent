"""Provider selection.

`offline` is the default and needs nothing. The paid adapters only construct when their key
is present, and nothing in the test suite or the eval suite ever reaches the network.
"""
from __future__ import annotations

import os
from typing import Any

from .anthropic import AnthropicProvider
from .base import Provider
from .offline import OfflineProvider
from .openai import OpenAIProvider

PROVIDER_NAMES = ("offline", "openai", "anthropic")


def get_provider(name: str = "offline", **kwargs: Any) -> Provider:
    name = (name or "offline").lower()
    if name == "offline":
        return OfflineProvider(**kwargs)
    if name == "openai":
        return OpenAIProvider(**kwargs)
    if name == "anthropic":
        return AnthropicProvider(**kwargs)
    raise ValueError(f"Unknown provider {name!r}. Choose from: {', '.join(PROVIDER_NAMES)}.")


def provider_from_env(**kwargs: Any) -> Provider:
    """Pick a provider from the environment: an explicit name, else a key, else offline."""
    explicit = os.environ.get("STARTUP_OPS_PROVIDER")
    if explicit:
        return get_provider(explicit, **kwargs)
    if os.environ.get("OPENAI_API_KEY"):
        return get_provider("openai", **kwargs)
    if os.environ.get("ANTHROPIC_API_KEY"):
        return get_provider("anthropic", **kwargs)
    return get_provider("offline", **kwargs)


__all__ = [
    "AnthropicProvider",
    "OfflineProvider",
    "OpenAIProvider",
    "PROVIDER_NAMES",
    "Provider",
    "get_provider",
    "provider_from_env",
]
