"""Zero-cost, fault-tolerant LLM router for Ayara Agent Studio.

Provides ask_brain(role, system_prompt, user_prompt) with automatic
provider failover on HTTP 429, 402, 503, 500, timeout, or empty responses.

Provider chains (first healthy provider wins):

* Fast roles (tester, connector):
    Groq -> OpenRouter -> Gemini -> GitHub Models -> NVIDIA NIM
* Deep roles (architect, builder, content):
    OpenRouter -> Gemini -> Groq -> GitHub Models -> NVIDIA NIM

Environment variables (injected by GitHub Codespaces):
    GROQ_API_KEY / GROQ_API_KEYS, OPENROUTER_API_KEY / OPENROUTER_API_KEYS,
    GEMINI_API_KEY / GEMINI_API_KEYS, GITHUB_TOKEN / GITHUB_TOKENS,
    NVIDIA_API_KEY / NVIDIA_API_KEYS

    Each provider also accepts a comma-separated ``*_API_KEYS`` (or
    ``*_TOKENS`` for GitHub) pool. When a pool is configured the router
    rotates through the remaining keys on HTTP 429/rate-limit errors before
    failing over to the next provider.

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

def _parse_key_pool(single_env: str, pool_env: str) -> List[str]:
    """Parse a provider's API-key pool.

    The comma-separated ``*_API_KEYS`` (or ``*_TOKENS``) environment variable
    takes precedence when set; otherwise the single ``*_API_KEY`` (or
    ``*_TOKENS``) variable is used. Returns a list of stripped, non-empty keys
    (possibly empty).
    """
    pool_raw = os.getenv(pool_env, "")
    if pool_raw:
        keys = [part.strip() for part in pool_raw.split(",") if part.strip()]
        if keys:
            return keys
    single = os.getenv(single_env, "")
    return [single] if single else []


GROQ_KEY_POOL: List[str] = _parse_key_pool("GROQ_API_KEY", "GROQ_API_KEYS")
OPENROUTER_KEY_POOL: List[str] = _parse_key_pool("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS")
GEMINI_KEY_POOL: List[str] = _parse_key_pool("GEMINI_API_KEY", "GEMINI_API_KEYS")
GITHUB_TOKEN_POOL: List[str] = _parse_key_pool("GITHUB_TOKEN", "GITHUB_TOKENS")
NVIDIA_KEY_POOL: List[str] = _parse_key_pool("NVIDIA_API_KEY", "NVIDIA_API_KEYS")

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

FAST_CHAIN: List[Tuple[str, str, str, List[str]]] = [
    ("groq", "openai/gpt-oss-120b", GROQ_BASE_URL, GROQ_KEY_POOL),
    ("openrouter", "openrouter/free", OPENROUTER_BASE_URL, OPENROUTER_KEY_POOL),
    ("gemini", "gemini-2.5-flash-lite", GEMINI_BASE_URL.format(model="gemini-2.5-flash-lite"), GEMINI_KEY_POOL),
    ("github", "gpt-4o", GITHUB_BASE_URL, GITHUB_TOKEN_POOL),
    ("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_BASE_URL, NVIDIA_KEY_POOL),
]

DEEP_CHAIN: List[Tuple[str, str, str, List[str]]] = [
    ("openrouter", "openrouter/free", OPENROUTER_BASE_URL, OPENROUTER_KEY_POOL),
    ("gemini", "gemini-2.5-flash", GEMINI_BASE_URL.format(model="gemini-2.5-flash"), GEMINI_KEY_POOL),
    ("groq", "openai/gpt-oss-120b", GROQ_BASE_URL, GROQ_KEY_POOL),
    ("github", "gpt-4o", GITHUB_BASE_URL, GITHUB_TOKEN_POOL),
    ("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_BASE_URL, NVIDIA_KEY_POOL),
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


def _get_chain(role: str) -> List[Tuple[str, str, str, List[str]]]:
    """Return the provider failover chain for the given role.

    Chain entries are normalized so the fourth element is always a list of keys.
    Legacy entries that carry a single key string (``(name, model, url, "key")``)
    are wrapped into a one-element pool for backward compatibility.
    """
    if role in FAST_ROLES:
        raw_chain = FAST_CHAIN
    elif role in DEEP_ROLES:
        raw_chain = DEEP_CHAIN
    else:
        raise ValueError(
            f"Unknown agent role: {role!r}. Expected one of {sorted(ALL_ROLES)}"
        )

    chain: List[Tuple[str, str, str, List[str]]] = []
    for provider_name, model, url, key in raw_chain:
        if isinstance(key, str):
            pool: List[str] = [key] if key else []
        else:
            pool = list(key)
        chain.append((provider_name, model, url, pool))
    return chain


def _call_openai_compatible(
    client: httpx.Client,
    url: str,
    model: str,
    api_key: str,
    provider_name: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> Tuple[Optional[str], bool]:
    """Call an OpenAI-compatible provider (Groq, OpenRouter, GitHub, NVIDIA).

    Returns ``(content, exhausted)`` where ``content`` is the assistant message
    text (or ``None`` on failure) and ``exhausted`` is ``True`` when the
    response was a rate-limit/payment/unavailable status (429, 402, 503). The
    caller decides whether to rotate keys or cool the provider down.
    """
    if not api_key:
        return None, False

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
        return None, False

    if resp.status_code in EXHAUSTION_STATUSES:
        return None, True
    if resp.status_code == 500:
        return None, False

    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError:
        return None, False

    try:
        data = resp.json()
    except ValueError:
        return None, False

    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    if not content:
        return None, False
    return content, False


def _call_gemini(
    client: httpx.Client,
    url: str,
    model: str,
    api_key: str,
    provider_name: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> Tuple[Optional[str], bool]:
    """Call the Gemini generateContent endpoint.

    Returns ``(content, exhausted)`` where ``content`` is the generated text
    (or ``None`` on failure) and ``exhausted`` is ``True`` when the response
    was a rate-limit/payment/unavailable status (429, 402, 503). The caller
    decides whether to rotate keys or cool the provider down.
    """
    if not api_key:
        return None, False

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
        return None, False

    if resp.status_code in EXHAUSTION_STATUSES:
        return None, True
    if resp.status_code == 500:
        return None, False

    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError:
        return None, False

    try:
        data = resp.json()
    except ValueError:
        return None, False

    content = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
    if not content:
        return None, False
    return content, False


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
        for provider_name, model, url, key_pool in chain:
            # Skip providers that are currently cooling down from an exhaustion
            # response so the router rotates to the next available provider.
            if _is_cooled_down(provider_name):
                last_error = f"{provider_name} is cooling down"
                continue

            pool_exhausted = False
            for api_key in key_pool:
                if not api_key:
                    continue

                try:
                    if provider_name == "gemini":
                        result, exhausted = _call_gemini(
                            client, url, model, api_key, provider_name,
                            system_prompt, user_prompt, timeout,
                        )
                    else:
                        result, exhausted = _call_openai_compatible(
                            client, url, model, api_key, provider_name,
                            system_prompt, user_prompt, timeout,
                        )
                except Exception as exc:
                    last_error = str(exc)
                    continue

                if result is not None:
                    return result

                if exhausted:
                    # Rate-limited on this key: rotate to the next key in the
                    # provider's pool before failing over to the next provider.
                    pool_exhausted = True
                    continue

                # Non-exhaustion failure (e.g. 500/timeout/empty): no point
                # retrying the remaining keys for this provider.
                break

            if pool_exhausted:
                # Every key in this provider's pool was rate-limited; cool the
                # provider down so subsequent requests skip it.
                _mark_exhausted(provider_name)

            last_error = f"{provider_name} returned no usable content"

    providers = " -> ".join(p[0] for p in chain)
    raise RuntimeError(
        f"All LLM providers failed for role {role!r} "
        f"(chain: {providers}). Last error: {last_error}"
    )

