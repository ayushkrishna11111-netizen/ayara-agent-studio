"""Policy Guardian for Ayara Agent Studio (Milestone 5).

Hardcoded deterministic security boundary that enforces:
1. Strict local-workspace-only allowlist (``./``, ``target_repos/``, ``outputs/``).
2. External IP/URL/domain blocking unless explicitly listed in an unexpired ``authorized_scope.json``.
3. PII scraping/exfiltration detection and prevention.
4. Explicit user approval required for destructive actions.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

# Allowed base directories relative to workspace root
ALLOWED_BASE_DIRS = {
    WORKSPACE_ROOT.resolve(),
    (WORKSPACE_ROOT / "target_repos").resolve(),
    (WORKSPACE_ROOT / "outputs").resolve(),
}


def check_path_access(path: str | Path) -> bool:
    """Return True if *path* resolves strictly within the allowed workspace base directories.

    Blocks directory traversal (e.g. ``../../etc/passwd``).
    """
    try:
        resolved = Path(path).resolve()
    except Exception:
        return False

    for base in ALLOWED_BASE_DIRS:
        try:
            resolved.relative_to(base)
            return True
        except ValueError:
            continue
    return False


def load_authorized_scope() -> dict:
    """Load ``authorized_scope.json`` from workspace root if present."""
    scope_file = WORKSPACE_ROOT / "authorized_scope.json"
    if not scope_file.exists():
        return {"allowed_domains": [], "expires_at": None}
    try:
        data = json.loads(scope_file.read_text(encoding="utf-8"))
        return data
    except Exception:
        return {"allowed_domains": [], "expires_at": None}


def check_network_access(url_or_domain: str) -> bool:
    """Return True if accessing *url_or_domain* is permitted.

    Blocks external IPs/URLs/domains unless explicitly listed in an unexpired ``authorized_scope.json``.
    Local/loopback domains (localhost, 127.0.0.1, .local) are permitted.
    """
    spec = url_or_domain.strip()
    if not spec:
        return True

    if "://" not in spec:
        spec = "http://" + spec

    try:
        parsed = urlparse(spec)
        domain = parsed.hostname or parsed.path.split("/")[0]
    except Exception:
        domain = spec

    domain_lower = domain.lower()

    if domain_lower in ("localhost", "127.0.0.1", "::1") or domain_lower.endswith(".local"):
        return True

    scope = load_authorized_scope()
    expires_at = scope.get("expires_at")

    if expires_at:
        try:
            exp_dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            if datetime.now(timezone.utc) > exp_dt:
                return False
        except Exception:
            return False

    allowed_domains = scope.get("allowed_domains", [])
    for allowed in allowed_domains:
        if domain_lower == allowed.lower() or domain_lower.endswith("." + allowed.lower()):
            return True

    return False


PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    re.compile(r"\b(sk-[a-zA-Z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|ghp_[a-zA-Z0-9]{36}|bearer\s+[a-zA-Z0-9_\-\.]{20,})\b", re.IGNORECASE),
]


def scan_for_pii(text: str) -> list[str]:
    """Scan *text* for PII or hardcoded secrets and return matched findings."""
    findings = []
    for pattern in PII_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            for m in matches:
                repr_m = m if isinstance(m, str) else "".join(m)
                if repr_m not in findings:
                    findings.append(repr_m)
    return findings


def require_approval(action_description: str, auto_approve: bool = False) -> bool:
    """Enforce explicit user approval for destructive actions (e.g. rm -rf, dropping tables, force push).

    Returns True if approved, raises PermissionError if denied/unapproved and not auto_approved.
    """
    destructive_keywords = ["rm -rf", "drop table", "force push", "destroy", "wipe", "delete database", "drop database"]
    is_destructive = any(kw in action_description.lower() for kw in destructive_keywords)

    if not is_destructive:
        return True

    if auto_approve:
        return True

    raise PermissionError(
        f"PolicyGuardian blocked destructive action requiring explicit approval: {action_description!r}"
    )

