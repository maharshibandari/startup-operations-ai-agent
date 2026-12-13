"""Anthropic Messages API adapter.

Same shape as the OpenAI adapter: read the key at construction, build the provider-specific
request, parse tool_use blocks back into the shared AssistantTurn. Tested against recorded
response shapes with an injected transport, never against the live API in CI.
"""
from __future__ import annotations

import os
from typing import Any

from ..errors import ProviderError, ProviderNotConfigured
from ..types import AssistantTurn, ToolCall
from .openai import Transport, urllib_post


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        transport: Transport | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ProviderNotConfigured(
                "ANTHROPIC_API_KEY is not set. Use the offline provider, or export a key."
            )
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        self.base_url = (
            base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1"
        ).rstrip("/")
        self.transport = transport or urllib_post
        self.max_tokens = max_tokens

    def to_request(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        system = ""
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                system = message.get("content") or ""
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if message.get("content"):
                    blocks.append({"type": "text", "text": message["content"]})
                for call in message.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["name"],
                            "input": call.get("arguments") or {},
                        }
                    )
                converted.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id"),
                    "content": message.get("content") or "",
                }
                if (
                    converted
                    and converted[-1]["role"] == "user"
                    and isinstance(converted[-1]["content"], list)
                ):
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
            else:
                converted.append({"role": "user", "content": message.get("content") or ""})
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": converted,
            "tools": [
                {
                    "name": schema["name"],
                    "description": schema["description"],
                    "input_schema": schema["parameters"],
                }
                for schema in tools
            ],
            "temperature": 0,
        }

    def parse_response(self, data: dict[str, Any]) -> AssistantTurn:
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ProviderError("Unexpected response shape from Anthropic: no content blocks.")
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in blocks:
            if block.get("type") == "text":
                text_parts.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        id=str(block.get("id")),
                        name=str(block.get("name")),
                        arguments=dict(block.get("input") or {}),
                    )
                )
        return AssistantTurn(
            text="\n".join(part for part in text_parts if part).strip(),
            tool_calls=calls,
            meta={"stop_reason": data.get("stop_reason"), "usage": data.get("usage", {})},
        )

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        body = self.to_request(messages, tools)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        try:
            data = self.transport(f"{self.base_url}/messages", headers, body)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Anthropic request failed: {exc}") from exc
        return self.parse_response(data)
