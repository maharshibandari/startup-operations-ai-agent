"""OpenAI chat-completions adapter.

Reads `OPENAI_API_KEY` and `OPENAI_MODEL` at construction time and nothing else. The HTTP
transport is injectable so the request shape and the response parsing can be tested against
recorded payloads without a key and without a network call.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable

from ..errors import ProviderError, ProviderNotConfigured
from ..types import AssistantTurn, ToolCall

Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def urllib_post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed host
        return json.loads(response.read().decode("utf-8"))


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        transport: Transport | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ProviderNotConfigured(
                "OPENAI_API_KEY is not set. Use the offline provider, or export a key."
            )
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.transport = transport or urllib_post

    def to_request(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
                calls = message.get("tool_calls") or []
                if calls:
                    entry["tool_calls"] = [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call.get("arguments") or {}),
                            },
                        }
                        for call in calls
                    ]
                converted.append(entry)
            elif role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.get("tool_call_id"),
                        "content": message.get("content") or "",
                    }
                )
            else:
                converted.append({"role": role, "content": message.get("content") or ""})
        return {
            "model": self.model,
            "messages": converted,
            "tools": [{"type": "function", "function": schema} for schema in tools],
            "tool_choice": "auto",
            "temperature": 0,
        }

    def parse_response(self, data: dict[str, Any]) -> AssistantTurn:
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"Unexpected response shape from OpenAI: {exc}") from exc
        calls = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError as exc:
                raise ProviderError(f"Tool arguments were not valid JSON: {exc}") from exc
            calls.append(
                ToolCall(id=str(raw.get("id")), name=str(function.get("name")), arguments=arguments)
            )
        return AssistantTurn(
            text=message.get("content") or "",
            tool_calls=calls,
            meta={"finish_reason": choice.get("finish_reason"), "usage": data.get("usage", {})},
        )

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        body = self.to_request(messages, tools)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            data = self.transport(f"{self.base_url}/chat/completions", headers, body)
        except Exception as exc:  # noqa: BLE001 - network failures become a provider error
            raise ProviderError(f"OpenAI request failed: {exc}") from exc
        return self.parse_response(data)
