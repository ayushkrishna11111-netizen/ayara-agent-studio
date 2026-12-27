"""Tests for core.brain_router."""

from __future__ import annotations

import os
from typing import Optional

import httpx
import pytest

import core.brain_router as brain_router
from core.brain_router import ask_brain, FAST_ROLES, DEEP_ROLES, ALL_ROLES


class MockResponse:
    def __init__(self, status_code: int = 200, json_data: Optional[dict] = None, text: str = ""):
        self.status_code = status_code
        self._json = json_data or {}
        self.text = text

    def json(self) -> dict:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=self
            )


class MockClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.call_count = 0
        self.call_args = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.call_count += 1
        self.call_args.append((url, headers, json, timeout))
        if self.call_count <= len(self.responses):
            return self.responses[self.call_count - 1]
        return MockResponse(
            status_code=200,
            json_data={"choices": [{"message": {"content": "default-fallback"}}]},
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def mock_client(monkeypatch):
    def factory(responses):
        client = MockClient(responses)
        monkeypatch.setattr("httpx.Client", lambda *a, **kw: client)
        for chain_name in ("FAST_CHAIN", "DEEP_CHAIN"):
            chain = getattr(brain_router, chain_name)
            monkeypatch.setattr(
                brain_router,
                chain_name,
                [(name, model, url, key_pool or ["test-key"])
                 for name, model, url, key_pool in chain],
            )
        return client

    return factory


def test_fast_roles():
    for role in sorted(FAST_ROLES):
        assert role in ALL_ROLES


def test_deep_roles():
    for role in sorted(DEEP_ROLES):
        assert role in ALL_ROLES


def test_unknown_role_raises():
    with pytest.raises(ValueError, match="Unknown agent role"):
        ask_brain("not-a-role", "sys", "user")



def test_fast_role_failover_groq_429_then_openrouter(mock_client):
    groq_429 = MockResponse(status_code=429)
    openrouter_ok = MockResponse(
        status_code=200,
        json_data={"choices": [{"message": {"content": "openrouter-response"}}]},
    )
    client = mock_client([groq_429, openrouter_ok])
    result = ask_brain("tester", "system prompt", "user prompt")
    assert result == "openrouter-response"
    assert client.call_count == 2


def test_deep_role_failover_openrouter_429_then_gemini(mock_client):
    openrouter_429 = MockResponse(status_code=429)
    gemini_ok = MockResponse(
        status_code=200,
        json_data={
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "gemini-deep-response"}]
                    }
                }
            ]
        },
    )
    client = mock_client([openrouter_429, gemini_ok])
    result = ask_brain("architect", "system prompt", "user prompt")
    assert result == "gemini-deep-response"
    assert client.call_count == 2


def test_deep_role_failover_openrouter_500_then_gemini(mock_client):
    openrouter_500 = MockResponse(status_code=500)
    gemini_ok = MockResponse(
        status_code=200,
        json_data={
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "gemini-500-recovery"}]
                    }
                }
            ]
        },
    )
    client = mock_client([openrouter_500, gemini_ok])
    result = ask_brain("builder", "system prompt", "user prompt")
    assert result == "gemini-500-recovery"
    assert client.call_count == 2


def test_all_providers_fail_raises_runtime(mock_client, monkeypatch):
    # All five failover providers return 429; ask_brain must try each configured
    # provider and then raise RuntimeError instead of returning a fallback.
    responses = [MockResponse(status_code=429) for _ in range(5)]
    client = mock_client(responses)
    monkeypatch.setattr(
        "core.brain_router.FAST_CHAIN",
        [
            ("groq", "m", "https://groq.example", "key-groq"),
            ("openrouter", "m", "https://openrouter.example", "key-or"),
            ("gemini", "m", "https://gemini.example", "key-gemini"),
            ("github", "m", "https://github.example", "key-gh"),
            ("nvidia", "m", "https://nvidia.example", "key-nvidia"),
        ],
    )
    with pytest.raises(RuntimeError, match="All LLM providers failed"):
        ask_brain("connector", "system prompt", "user prompt")
    assert client.call_count == 5


def test_empty_response_triggers_failover(mock_client):
    empty_content = MockResponse(
        status_code=200,
        json_data={"choices": [{"message": {"content": ""}}]},
    )
    second_ok = MockResponse(
        status_code=200,
        json_data={"choices": [{"message": {"content": "recovered-content"}}]},
    )
    client = mock_client([empty_content, second_ok])
    result = ask_brain("tester", "system prompt", "user prompt")
    assert result == "recovered-content"
    assert client.call_count == 2



@pytest.mark.live
def test_live_smoke_at_least_one_provider():
    has_key = any(
        os.getenv(k) for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY")
    )
    if not has_key:
        pytest.skip("No LLM API keys configured; skipping live smoke test")
    result = ask_brain(
        "tester",
        "You are a helpful assistant. Reply with exactly the word PONG.",
        "Say PONG.",
        timeout=15.0,
    )
    assert isinstance(result, str)
    assert len(result) > 0

