"""Zero-cost, fault-tolerant LLM router for Ayara Agent Studio.

Provides ask_brain(role, system_prompt, user_prompt) with automatic
provider failover on HTTP 429, 402, 503, 500, timeout, or empty responses.

Provider chains (first healthy provider wins):

* Fast roles (tester, connector):
    Groq -> OpenRouter -> Gemini -> GitHub Models -> NVIDIA NIM
* Deep roles (architect, builder, content):
    OpenRouter -> Gemini -> Groq -> GitHub Models -> NVIDIA NIM

Environment variables (injected by GitHub Codespaces):
    GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, GITHUB_TOKEN, NVIDIA_API_KEY

Rate-limit handling
------------------
Providers that return HTTP 429 (rate limited), 402 (payment required) or 503
(service unavailable) are temporarily *cooled down* (default 60 seconds) so the
router rotates to the next available provider instead of hammering an exhausted
one. Cooldown state lives in :data:`_PROVIDER_COOLDOWN` and is keyed by provider
name.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import httpx

# Load key=value pairs from a local .env file when the corresponding
# environment variable is not already set. Uses only stdlib so no extra
# dependency is required.
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.is_file():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _, _v = _line.partition("=")
        os.environ.setdefault(_k.strip(), _v.strip())

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")

GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GITHUB_BASE_URL = "https://models.github.ai/inference/chat/completions"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# Providers returning these status codes are considered exhausted and cooled down.
EXHAUSTION_STATUSES = frozenset({429, 402, 503})

# Seconds a provider is cooled down after an exhaustion response.
COOLDOWN_SECONDS = 60.0

# Provider name -> expiry timestamp (monotonic). Providers whose expiry is in the
# future are skipped until the cooldown elapses.
_PROVIDER_COOLDOWN: dict[str, float] = {}

FAST_ROLES = frozenset({"tester", "connector"})
DEEP_ROLES = frozenset({"architect", "builder", "content"})

ALL_ROLES = FAST_ROLES | DEEP_ROLES

FAST_CHAIN: List[Tuple[str, str, str, str]] = [
    ("groq", "openai/gpt-oss-120b", GROQ_BASE_URL, GROQ_API_KEY),
    ("openrouter", "openrouter/free", OPENROUTER_BASE_URL, OPENROUTER_API_KEY),
    ("gemini", "gemini-2.5-flash-lite", GEMINI_BASE_URL.format(model="gemini-2.5-flash-lite"), GEMINI_API_KEY),
    ("github", "gpt-4o", GITHUB_BASE_URL, GITHUB_TOKEN),
    ("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_BASE_URL, NVIDIA_API_KEY),
]

DEEP_CHAIN: List[Tuple[str, str, str, str]] = [
    ("openrouter", "openrouter/free", OPENROUTER_BASE_URL, OPENROUTER_API_KEY),
    ("gemini", "gemini-2.5-flash", GEMINI_BASE_URL.format(model="gemini-2.5-flash"), GEMINI_API_KEY),
    ("groq", "openai/gpt-oss-120b", GROQ_BASE_URL, GROQ_API_KEY),
    ("github", "gpt-4o", GITHUB_BASE_URL, GITHUB_TOKEN),
    ("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_BASE_URL, NVIDIA_API_KEY),
]


def _mark_exhausted(provider_name: str) -> None:
    """Record that *provider_name* is exhausted until its cooldown elapses."""
    _PROVIDER_COOLDOWN[provider_name] = time.monotonic() + COOLDOWN_SECONDS


def _is_cooled_down(provider_name: str) -> bool:
    """Return True if *provider_name* is currently in cooldown."""
    expiry = _PROVIDER_COOLDOWN.get(provider_name)
    if expiry is None:
        return False
    if time.monotonic() >= expiry:
        _PROVIDER_COOLDOWN.pop(provider_name, None)
        return False
    return True


def reset_cooldown() -> None:
    """Clear all provider cooldown state (mainly for testing)."""
    _PROVIDER_COOLDOWN.clear()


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
    provider_name: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> Optional[str]:
    """Call an OpenAI-compatible provider (Groq, OpenRouter, GitHub, NVIDIA).

    Returns the assistant message content, or None on any failure so the
    caller can fall through to the next provider. Responses in
    :data:`EXHAUSTION_STATUSES` (429, 402, 503) cool the provider down.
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

    if resp.status_code in EXHAUSTION_STATUSES:
        _mark_exhausted(provider_name)
        return None
    if resp.status_code == 500:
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
    provider_name: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> Optional[str]:
    """Call the Gemini generateContent endpoint.

    Returns the generated text, or None on any failure so the caller can
    fall through to the next provider. Responses in :data:`EXHAUSTION_STATUSES`
    cool the provider down.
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

    if resp.status_code in EXHAUSTION_STATUSES:
        _mark_exhausted(provider_name)
        return None
    if resp.status_code == 500:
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
            # Skip providers that are currently cooling down from an exhaustion
            # response so the router rotates to the next available provider.
            if _is_cooled_down(provider_name):
                last_error = f"{provider_name} is cooling down"
                continue

            try:
                if provider_name == "gemini":
                    result = _call_gemini(
                        client, url, model, api_key, provider_name,
                        system_prompt, user_prompt, timeout,
                    )
                else:
                    result = _call_openai_compatible(
                        client, url, model, api_key, provider_name,
                        system_prompt, user_prompt, timeout,
                    )
            except Exception as exc:
                last_error = str(exc)
                continue

            if result is not None:
                return result

            # A ``None`` result with no cooldown already recorded means a
            # non-exhaustion failure (e.g. 500/timeout/empty); move on without
            # penalizing the provider beyond this attempt.
            last_error = f"{provider_name} returned no usable content"

    providers = " -> ".join(p[0] for p in chain)
    raise RuntimeError(
        f"All LLM providers failed for role {role!r} "
        f"(chain: {providers}). Last error: {last_error}"
    )

