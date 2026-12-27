"""Tests for the External Target Repo Connector (Milestone 4).

Covers git branch isolation (``studio-auto/...`` created before engineering edits,
leaving the default branch untouched) and end-to-end engineering task execution on
an external target repo directory with a monkeypatched ``ask_brain``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable

import pytest

import core.repo_connector as connector_mod
import core.studio_orchestrator as orchestrator_mod
from core.repo_connector import (
    BRANCH_PREFIX,
    ensure_feature_branch,
    is_github_url,
    prepare_target_repo,
    repo_name_from_url,
)
from core.studio_orchestrator import run_studio_goal

BRANCH_RE = rf"^{BRANCH_PREFIX}/\d{{8}}T\d{{6}}$"


# --------------------------------------------------------------------------- #
# git helpers
# --------------------------------------------------------------------------- #


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def _init_git_repo(repo: Path, commit: bool = True) -> None:
    """Initialize a git repo with an identity and an initial README commit."""
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "studio@test.local")
    _git(repo, "config", "user.name", "studio-test")
    (repo / "README.md").write_text("# target repo\n")
    if commit:
        _git(repo, "add", "README.md")
        _git(repo, "commit", "-m", "initial commit")


# --------------------------------------------------------------------------- #
# ask_brain fakes for the engineering route
# --------------------------------------------------------------------------- #


def _install_engineering_ask_brain(
    monkeypatch: pytest.MonkeyPatch,
    target_file: str = "core/hello.py",
    builder_content: str = "def hello():\n    return True\n",
) -> None:
    """Monkeypatch ask_brain so the graph routes to engineering and builds a
    passing module. Both the orchestrator namespace and engineering_studio are
    patched since supervisor_router and the pipeline each import ask_brain."""

    def fake_ask_brain(role, system_prompt, user_prompt, timeout=30.0):
        if role == "connector":
            return "engineering"
        if role == "architect":
            return json.dumps(
                {
                    "target_file": target_file,
                    "requirements": [f"Implement {target_file}"],
                    "test_plan": ["pytest -v must pass"],
                }
            )
        if role == "builder":
            return builder_content
        if role == "tester":
            return "tests pass"
        raise ValueError(f"unexpected ask_brain role: {role!r}")

    monkeypatch.setattr(orchestrator_mod, "ask_brain", fake_ask_brain)
    monkeypatch.setattr("core.engineering_studio.ask_brain", fake_ask_brain)


def _make_passing_python_repo(repo: Path, test_name: str = "test_hello.py", import_name: str = "core.hello") -> None:
    """Create a small importable python package with a passing test, committed."""
    (repo / "core").mkdir()
    (repo / "core" / "__init__.py").write_text("")
    (repo / "tests").mkdir()
    (repo / "tests" / test_name).write_text(
        f"from {import_name} import hello\n\ndef test_hello():\n    assert hello() is True\n"
    )
    _git(repo, "add", "core", "tests")
    _git(repo, "commit", "-m", "add passing test scaffold")

# --------------------------------------------------------------------------- #
# connector unit tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("https://github.com/ayushkrishna11111-netizen/AI-AYARA", True),
        ("https://github.com/owner/name.git", True),
        ("git@github.com:owner/name.git", True),
        ("/some/local/path", False),
        (".", False),
        ("https://gitlab.com/owner/name", False),
    ],
)
def test_is_github_url(spec: str, expected: bool) -> None:
    assert is_github_url(spec) is expected


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("https://github.com/ayushkrishna11111-netizen/AI-AYARA", "AI-AYARA"),
        ("https://github.com/owner/name.git", "name"),
        ("git@github.com:owner/name.git", "name"),
    ],
)
def test_repo_name_from_url(spec: str, expected: str) -> None:
    assert repo_name_from_url(spec) == expected


def test_prepare_target_repo_local_path_returns_resolved(tmp_path: Path) -> None:
    target = prepare_target_repo(str(tmp_path))
    assert target == str(tmp_path.resolve())


def test_ensure_feature_branch_non_git_returns_empty(tmp_path: Path) -> None:
    assert ensure_feature_branch(str(tmp_path)) == ""


def test_prepare_target_repo_github_clone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GitHub URL is cloned under target_repos/<name> (path resolved, .gitignore updated)."""
    fake_target_repos = tmp_path / "target_repos"
    monkeypatch.setattr(connector_mod, "TARGET_REPOS_DIR", fake_target_repos)
    monkeypatch.setattr(connector_mod, "gitignore_ensure", lambda: None)

    calls = []

    def fake_run(cmd, cwd=None, check=True):
        calls.append(list(cmd))
        if cmd[1] == "clone":
            Path(cmd[3]).mkdir(parents=True, exist_ok=True)
            (Path(cmd[3]) / ".git").mkdir()
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(connector_mod, "_run", fake_run)

    result = prepare_target_repo("https://github.com/ayushkrishna11111-netizen/AI-AYARA")
    expected = str((fake_target_repos / "AI-AYARA").resolve())
    assert result == expected
    assert any(c[1] == "clone" for c in calls), f"expected a clone call, got {calls}"


def test_prepare_target_repo_github_pull_when_already_cloned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_target_repos = tmp_path / "target_repos"
    monkeypatch.setattr(connector_mod, "TARGET_REPOS_DIR", fake_target_repos)
    monkeypatch.setattr(connector_mod, "gitignore_ensure", lambda: None)

    target = fake_target_repos / "AI-AYARA"
    (target / ".git").mkdir(parents=True)

    calls = []

    def fake_run(cmd, cwd=None, check=True):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(connector_mod, "_run", fake_run)

    result = prepare_target_repo("https://github.com/ayushkrishna11111-netizen/AI-AYARA")
    assert result == str(target.resolve())
    assert any("pull" in c for c in calls), f"expected a pull call, got {calls}"

# --------------------------------------------------------------------------- #
# branch isolation + e2e engineering on an external target repo
# --------------------------------------------------------------------------- #


def test_branch_isolation_feature_branch_created_main_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A studio-auto/<timestamp> branch is created before engineering edits and
    the default branch is never touched."""
    repo = tmp_path / "target"
    repo.mkdir()
    _init_git_repo(repo)
    _make_passing_python_repo(repo)
    main_sha = _git(repo, "rev-parse", "main").stdout.strip()

    _install_engineering_ask_brain(monkeypatch)

    result = run_studio_goal(
        "add a hello module",
        repo_root=str(repo),
        output_dir=str(tmp_path / "outputs"),
    )

    assert result["route"] == "engineering"
    assert result["status"] == "success"

    current = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    assert current != "main"
    import re

    assert re.match(BRANCH_RE, current), f"unexpected branch: {current}"

    # main branch still points at the original commit: never touched directly.
    assert _git(repo, "rev-parse", "main").stdout.strip() == main_sha

    # The engineered file landed on the feature branch.
    assert (repo / "core" / "hello.py").read_text() == "def hello():\n    return True\n"


def test_e2e_engineering_on_external_target_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end engineering task execution on an external target repo dir."""
    repo = tmp_path / "external-target"
    repo.mkdir()
    _init_git_repo(repo)
    _make_passing_python_repo(repo, test_name="test_health.py", import_name="core.health")

    _install_engineering_ask_brain(monkeypatch, target_file="core/health.py")

    result = run_studio_goal(
        "add a health check module",
        repo_root=str(repo),
        output_dir=str(tmp_path / "outputs"),
    )

    assert result["route"] == "engineering"
    assert result["status"] == "success"
    assert result["artifacts"] == ["core/health.py"]
    assert (repo / "core" / "health.py").read_text() == "def hello():\n    return True\n"
    # The feature branch summary is reflected in the result.
    assert "studio-auto/" in result["summary"]

