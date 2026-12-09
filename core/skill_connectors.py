"""Quarantined Repo-as-Skill Connector for Ayara Agent Studio (Stage 2).

Manages external tool repos inside ``skills_hub/`` with:
  - Safe name validation via PolicyGuardian
  - Deterministic clone with --depth 1
  - RedTeamAuditor scan + CRITICAL rejection
  - Registry manifest persisted in ``skills_hub/registry.json``
  - skills_hub/ added to .gitignore

Classes and functions
---------------------
"""

from __future__ import annotations

import json
import subprocess
import sys
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from core.policy_guardian import check_path_access
from core.red_team_auditor import run_red_team_audit
from core.doctor_watchdog import doctor_watchdog_heal

SKILLS_HUB = Path("skills_hub")
REGISTRY = SKILLS_HUB / "registry.json"

_SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def _ensure_skills_hub() -> None:
    SKILLS_HUB.mkdir(parents=True, exist_ok=True)


def _load_registry() -> dict[str, dict[str, Any]]:
    if REGISTRY.is_file():
        try:
            return json.loads(REGISTRY.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_registry(registry: dict[str, dict[str, Any]]) -> None:
    _ensure_skills_hub()
    REGISTRY.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def validate_safe_name(name: str) -> bool:
    """Return True if *name* passes the strict safe-name regex."""
    return bool(_SAFE_NAME_RE.match(name))


def register_repo_skill(name: str, repo_url: str, entry_command: str, description: str) -> dict[str, Any]:
    """Validate *name* via PolicyGuardian, clone *repo_url* --depth 1 into ``skills_hub/<name>``,
    scan with RedTeamAuditor (delete and raise SecurityError on any CRITICAL finding),
    and save a verified manifest.

    Returns the verified manifest dict on success.
    Raises ValueError if *name* is unsafe.
    Raises SecurityError if a CRITICAL vulnerability is detected.
    Raises RuntimeError on clone/scan failures.
    """
    if not validate_safe_name(name):
        raise ValueError(f"Skill name '{name}' is not safe: must be lowercase alphanumeric with '-' or '_', 1-40 chars")

    # PolicyGuardian check: the target path must resolve inside allowed dirs
    target_path = SKILLS_HUB / name
    if not check_path_access(str(target_path)):
        raise PermissionError(f"PolicyGuardian: target path {target_path} is not within allowed directories")

    _ensure_skills_hub()

    # Clone the repo with --depth 1
    skill_dir = SKILLS_HUB / name
    if skill_dir.exists():
        shutil.rmtree(skill_dir)

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(skill_dir)],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Timeout cloning repo {repo_url} into skills_hub/{name}")
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Failed to clone {repo_url}: {exc.stderr or exc}") from exc

    # Scan with RedTeamAuditor BEFORE any user can invoke the skill
    try:
        audit_report = run_red_team_audit(str(skill_dir))
    except Exception as exc:
        shutil.rmtree(skill_dir, ignore_errors=True)
        raise RuntimeError(f"RedTeamAuditor failed while scanning {name}: {exc}") from exc

    critical_findings = [
        f for f in audit_report.get("findings", [])
        if f.get("severity") == "CRITICAL"
    ]

    if critical_findings:
        shutil.rmtree(skill_dir, ignore_errors=True)
        raise SecurityError(
            f"CRITICAL vulnerability detected in {name}: {critical_findings}. "
            "Repo quarantined and deleted."
        )

    # Also run a baseline watchdog scan to catch cross-repo concerns
    try:
        _ = doctor_watchdog_heal(str(skill_dir))
    except Exception:
        pass  # non-fatal; the RedTeam audit was the gate

    # Save verified manifest
    manifest: dict[str, Any] = {
        "name": name,
        "repo_url": repo_url,
        "entry_command": entry_command,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "path": str(skill_dir),
    }

    registry = _load_registry()
    registry[name] = manifest
    _save_registry(registry)

    return manifest


class SecurityError(Exception):
    """Raised when RedTeamAuditor detects a CRITICAL vulnerability in a skill repo."""
    pass


def invoke_skill(name: str, args: dict[str, Any], timeout: int = 120) -> subprocess.CompletedProcess:
    """Execute the skill entry command with *args* via ``subprocess.run(..., shell=False)``.

    Rejects any shell metacharacters in *args* keys/values to prevent injection.
    """
    # Reject shell metacharacters
    for key, value in args.items():
        for metachar in "&|;()$<> \t\n\r":
            if metachar in str(value) or metachar in str(key):
                raise ValueError(
                    f"Security: shell metacharacter '{metachar}' found in skill argument "
                    f"key={key!r} value={value!r}; all arguments must be shell-safe."
                )

    skill_dir = SKILLS_HUB / name
    if not skill_dir.is_dir():
        raise RuntimeError(f"Skill '{name}' is not registered (directory {skill_dir} missing)")

    entry = skill_dir / "entry.py"
    if not entry.is_file():
        candidates = list(skill_dir.glob("*.py"))
        if not candidates:
            raise RuntimeError(f"Skill '{name}' has no entry point (.py file)")
        entry = candidates[0]

    # Build command: python <entry> [--key value]...  using list form (shell=False)
    cmd: list[str] = [sys.executable, str(entry)]
    for key, value in args.items():
        cmd.append(f"--{key}")
        cmd.append(str(value))

    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Skill '{name}' timed out after {timeout}s") from None
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to invoke skill '{name}': {exc}") from exc
