"""Tests for Milestone 5: Self-Hardening Triad & Policy Guardian.

Covers PolicyGuardian allowlists/blocking, RedTeamAuditor vulnerability detection,
WorktreeSandbox isolation, and DoctorWatchdog dual-gate auto-patching.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pytest

from core.policy_guardian import (
    check_path_access,
    check_network_access,
    scan_for_pii,
    require_approval,
)
from core.red_team_auditor import run_red_team_audit, audit_file
from core.worktree_sandbox import WorktreeSandbox
from core.doctor_watchdog import doctor_watchdog_heal


# --------------------------------------------------------------------------- #
# PolicyGuardian Tests
# --------------------------------------------------------------------------- #


def test_policy_guardian_path_access_allowed() -> None:
    assert check_path_access(".") is True
    assert check_path_access("outputs") is True
    assert check_path_access("target_repos") is True


def test_policy_guardian_path_access_blocked_traversal() -> None:
    assert check_path_access("../../etc/passwd") is False
    assert check_path_access("/etc/passwd") is False


def test_policy_guardian_network_access_local_allowed() -> None:
    assert check_network_access("localhost") is True
    assert check_network_access("127.0.0.1") is True
    assert check_network_access("test.local") is True


def test_policy_guardian_network_access_external_blocked_or_scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Without authorized_scope.json, external domain should be blocked
    assert check_network_access("https://api.external-malicious.com") is False

    # Create authorized_scope.json with valid future expiration
    future_exp = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    scope_data = {
        "allowed_domains": ["api.github.com"],
        "expires_at": future_exp,
    }
    scope_file = Path("authorized_scope.json")
    scope_file.write_text(json.dumps(scope_data), encoding="utf-8")
    try:
        assert check_network_access("https://api.github.com/v3") is True
        assert check_network_access("https://evil.com") is False
    finally:
        if scope_file.exists():
            scope_file.unlink()


def test_policy_guardian_pii_detection() -> None:
    text = "User SSN is 123-45-6789 and api key is sk-proj-abcdef1234567890abcdef."
    pii_found = scan_for_pii(text)
    assert len(pii_found) >= 2
    assert "123-45-6789" in pii_found


def test_policy_guardian_destructive_action_approval() -> None:
    # Non-destructive action is permitted
    assert require_approval("run pytest tests/") is True

    # Destructive action without auto_approve raises PermissionError
    with pytest.raises(PermissionError):
        require_approval("rm -rf /")

    # With auto_approve=True, permitted
    assert require_approval("rm -rf /", auto_approve=True) is True


# --------------------------------------------------------------------------- #
# RedTeamAuditor Tests
# --------------------------------------------------------------------------- #


def test_red_team_auditor_detects_vulnerabilities(tmp_path: Path) -> None:
    vuln_file = tmp_path / "vulnerable_code.py"
    vuln_file.write_text(
        'import pickle\n\ndef bad_func():\n    eval("print(1)")\n    api_key = "sk-proj-1234567890abcdef123456"\n',
        encoding="utf-8",
    )

    findings = audit_file(vuln_file)
    rules = [f["rule"] for f in findings]
    assert "UNSAFE_EXEC_EVAL" in rules
    assert "HARDCODED_SECRET" in rules


def test_red_team_auditor_emits_report(tmp_path: Path) -> None:
    report = run_red_team_audit(tmp_path)
    assert "timestamp" in report
    assert "total_vulnerabilities" in report
    report_file = Path("outputs/security_audit_report.json")
    assert report_file.exists()


# --------------------------------------------------------------------------- #
# WorktreeSandbox Tests
# --------------------------------------------------------------------------- #


def test_worktree_sandbox_isolation(tmp_path: Path) -> None:
    # Initialize a git repo
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@test.local"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "test"], check=True)
    (tmp_path / "README.md").write_text("init\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"], check=True)

    with WorktreeSandbox(tmp_path, branch_suffix="test-sandbox") as workdir:
        assert workdir.exists()
        assert (workdir / ".git").exists() or (workdir / ".git").is_file()  # git worktree .git file reference
        # Write file in sandbox
        (workdir / "sandbox_file.txt").write_text("hello sandbox\n")

    # After exit, sandbox branch and directory are cleaned up
    assert not (tmp_path / "sandbox_file.txt").exists()


# --------------------------------------------------------------------------- #
# DoctorWatchdog Tests
# --------------------------------------------------------------------------- #


def test_doctor_watchdog_heal(tmp_path: Path) -> None:
    # Initialize repo with a test
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@test.local"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "test"], check=True)
    (tmp_path / "README.md").write_text("init\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"], check=True)
    # Add a simple passing Python test so pytest can run
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ping.py").write_text("def test_ping(): assert True\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tests/test_ping.py"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "add test"], check=True)

    result = doctor_watchdog_heal(tmp_path)
    assert result["status"] == "healthy"
