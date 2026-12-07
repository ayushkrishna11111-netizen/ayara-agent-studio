"""Zero-cost, fault-tolerant LLM router for Ayara Agent Studio.

Provides ask_brain(role, system_prompt, user_prompt) with automatic
provider failover on HTTP 429, 500, timeout, or empty responses.

Provider chains (first healthy provider wins):

* Fast roles (tester, connector):
    Groq (openai/gpt-oss-120b) -> OpenRouter (openrouter/free) -> Gemini (gemini-2.5-flash-lite)
* Deep roles (architect, builder, content):
    OpenRouter (openrouter/free) -> Gemini (gemini-2.5-flash) -> Groq (openai/gpt-oss-120b)

Environment variables (injected by GitHub Codespaces):
    GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import httpx

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

FAST_ROLES = frozenset({"tester", "connector"})
DEEP_ROLES = frozenset({"architect", "builder", "content"})

ALL_ROLES = FAST_ROLES | DEEP_ROLES

FAST_CHAIN: List[Tuple[str, str, str, str]] = [
    ("groq", "openai/gpt-oss-120b", GROQ_BASE_URL, GROQ_API_KEY),
    ("openrouter", "openrouter/free", OPENROUTER_BASE_URL, OPENROUTER_API_KEY),
    ("gemini", "gemini-2.5-flash-lite", GEMINI_BASE_URL.format(model="gemini-2.5-flash-lite"), GEMINI_API_KEY),
]

DEEP_CHAIN: List[Tuple[str, str, str, str]] = [
    ("openrouter", "openrouter/free", OPENROUTER_BASE_URL, OPENROUTER_API_KEY),
    ("gemini", "gemini-2.5-flash", GEMINI_BASE_URL.format(model="gemini-2.5-flash"), GEMINI_API_KEY),
    ("groq", "openai/gpt-oss-120b", GROQ_BASE_URL, GROQ_API_KEY),
]

def _get_chain(role: str) -> List[Tuple[str, str, str, str]]:
    """Return the provider failover chain for the given role."""
    if role in FAST_ROLES:
        return FAST_CHAIN
    if role in DEEP_ROLES:
        return DEEP_CHAIN
    raise ValueError(
        f"Unknown agent role: {role!r}. Expected one of {sorted(ALL_ROLES)}"
    )


def _call_openai_compatible(
    client: httpx.Client,
    url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> Optional[str]:
    """Call Groq or OpenRouter (both expose an OpenAI-compatible chat endpoint).

    Returns the assistant message content, or None on any failure so the
    caller can fall through to the next provider.
    """
    if not api_key:
        return None

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter" in url:
        headers["HTTP-Referer"] = "https://ayara-agent-studio.local"
        headers["X-Title"] = "Ayara Agent Studio"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 4000,
    }

    try:
        resp = client.post(url, headers=headers, json=payload, timeout=timeout)
    except (httpx.TimeoutException, httpx.RequestError):
        return None

    if resp.status_code in (429, 500):
        return None

    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    if not content:
        return None
    return content


def _call_gemini(
    client: httpx.Client,
    url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> Optional[str]:
    """Call the Gemini generateContent endpoint.

    Returns the generated text, or None on any failure so the caller can
    fall through to the next provider.
    """
    if not api_key:
        return None

    full_url = f"{url}?key={api_key}"
    headers = {"Content-Type": "application/json"}

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 4000,
        },
    }

    try:
        resp = client.post(full_url, headers=headers, json=payload, timeout=timeout)
    except (httpx.TimeoutException, httpx.RequestError):
        return None

    if resp.status_code in (429, 500):
        return None

    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    content = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
    if not content:
        return None
    return content


def ask_brain(
    role: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> str:
    """Route an LLM request with automatic provider failover.

    Parameters
    ----------
    role : str
        Agent role: architect, builder, tester, content, or connector.
    system_prompt : str
        System-level instruction for the model.
    user_prompt : str
        User-level prompt to send.
    timeout : float, default 30.0
        Per-request timeout in seconds.

    Returns
    -------
    str
        The LLM's response text from the first healthy provider.

    Raises
    ------
    ValueError
        If role is not recognised.
    RuntimeError
        If every provider in the chain fails.
    """
    chain = _get_chain(role)

    last_error: Optional[str] = None

    with httpx.Client() as client:
        for provider_name, model, url, api_key in chain:
            try:
                if provider_name == "gemini":
                    result = _call_gemini(
                        client, url, model, api_key, system_prompt, user_prompt, timeout
                    )
                else:
                    result = _call_openai_compatible(
                        client, url, model, api_key, system_prompt, user_prompt, timeout
                    )
            except Exception as exc:
                last_error = str(exc)
                continue

            if result is not None:
                return result

            last_error = f"{provider_name} returned no usable content"

    providers = " -> ".join(p[0] for p in chain)
    raise RuntimeError(
        f"All LLM providers failed for role {role!r} "
        f"(chain: {providers}). Last error: {last_error}"
    )

