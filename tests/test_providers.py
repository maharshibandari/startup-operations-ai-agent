from __future__ import annotations

import json

import pytest

from startup_ops_agent.errors import ProviderError, ProviderNotConfigured
from startup_ops_agent.providers import get_provider, provider_from_env
from startup_ops_agent.providers.anthropic import AnthropicProvider
from startup_ops_agent.providers.offline import OfflineProvider
from startup_ops_agent.providers.openai import OpenAIProvider

TOOLS = [
    {
        "name": "query_metrics",
        "description": "read a metric",
        "parameters": {"type": "object", "properties": {"metric": {"type": "string"}}},
    }
]

MESSAGES = [
    {"role": "system", "content": "you are an agent"},
    {"role": "user", "content": "What is our MRR?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_1", "name": "query_metrics", "arguments": {"metric": "mrr"}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "name": "query_metrics", "content": '{"ok": true}'},
]

OPENAI_RESPONSE = {
    "id": "chatcmpl-1",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "query_metrics", "arguments": '{"metric": "mrr"}'},
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
}

ANTHROPIC_RESPONSE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "content": [
        {"type": "text", "text": "Let me check the metrics table."},
        {"type": "tool_use", "id": "toolu_1", "name": "query_metrics", "input": {"metric": "mrr"}},
    ],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 90, "output_tokens": 12},
}


# -- offline ---------------------------------------------------------------
def test_offline_needs_no_key_and_is_deterministic(settings):
    provider = OfflineProvider(settings.data_dir)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "What was our net MRR churn last month?"},
    ]
    first = provider.complete(messages, TOOLS)
    second = provider.complete(messages, TOOLS)
    assert [call.to_dict() for call in first.tool_calls] == [call.to_dict() for call in second.tool_calls]
    assert first.tool_calls[0].name == "query_metrics"


def test_offline_says_what_it_cannot_do(settings):
    provider = OfflineProvider(settings.data_dir)
    turn = provider.complete([{"role": "user", "content": "Book me a flight to Berlin"}], TOOLS)
    assert turn.tool_calls == []
    assert "cannot" in turn.text.lower()


# -- openai ----------------------------------------------------------------
def test_openai_requires_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderNotConfigured):
        OpenAIProvider()


def test_openai_builds_the_request_shape():
    provider = OpenAIProvider(api_key="test-key", transport=lambda url, headers, body: OPENAI_RESPONSE)
    request = provider.to_request(MESSAGES, TOOLS)
    assert request["tools"] == [{"type": "function", "function": TOOLS[0]}]
    assert request["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"metric": "mrr"}'
    assert request["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '{"ok": true}',
    }


def test_openai_parses_a_tool_call():
    seen = {}

    def transport(url, headers, body):
        seen["url"] = url
        seen["headers"] = headers
        return OPENAI_RESPONSE

    provider = OpenAIProvider(api_key="test-key", transport=transport)
    turn = provider.complete(MESSAGES, TOOLS)
    assert seen["url"].endswith("/chat/completions")
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert turn.tool_calls[0].name == "query_metrics"
    assert turn.tool_calls[0].arguments == {"metric": "mrr"}
    assert turn.meta["finish_reason"] == "tool_calls"


def test_openai_rejects_a_malformed_response():
    provider = OpenAIProvider(api_key="k", transport=lambda *args: {"nope": True})
    with pytest.raises(ProviderError):
        provider.complete(MESSAGES, TOOLS)


def test_openai_rejects_non_json_arguments():
    bad = json.loads(json.dumps(OPENAI_RESPONSE))
    bad["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{oops"
    provider = OpenAIProvider(api_key="k", transport=lambda *args: bad)
    with pytest.raises(ProviderError):
        provider.complete(MESSAGES, TOOLS)


# -- anthropic -------------------------------------------------------------
def test_anthropic_requires_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderNotConfigured):
        AnthropicProvider()


def test_anthropic_hoists_the_system_prompt_and_merges_tool_results():
    provider = AnthropicProvider(
        api_key="test-key", transport=lambda url, headers, body: ANTHROPIC_RESPONSE
    )
    request = provider.to_request(MESSAGES, TOOLS)
    assert request["system"] == "you are an agent"
    assert all(message["role"] != "system" for message in request["messages"])
    assert request["tools"][0]["input_schema"] == TOOLS[0]["parameters"]
    last = request["messages"][-1]
    assert last["role"] == "user"
    assert last["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "call_1",
        "content": '{"ok": true}',
    }


def test_anthropic_parses_text_and_tool_use():
    provider = AnthropicProvider(
        api_key="test-key", transport=lambda url, headers, body: ANTHROPIC_RESPONSE
    )
    turn = provider.complete(MESSAGES, TOOLS)
    assert turn.text == "Let me check the metrics table."
    assert turn.tool_calls[0].id == "toolu_1"
    assert turn.tool_calls[0].arguments == {"metric": "mrr"}


def test_anthropic_rejects_a_malformed_response():
    provider = AnthropicProvider(api_key="k", transport=lambda *args: {"content": "not a list"})
    with pytest.raises(ProviderError):
        provider.complete(MESSAGES, TOOLS)


# -- selection -------------------------------------------------------------
def test_provider_from_env_falls_back_to_offline(settings):
    assert isinstance(provider_from_env(data_dir=settings.data_dir), OfflineProvider)


def test_get_provider_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        get_provider("gpt-9000")
