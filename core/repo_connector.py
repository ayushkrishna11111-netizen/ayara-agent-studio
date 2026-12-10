"""External Target Repo Connector for Ayara Agent Studio.

Resolves a ``--repo`` target (local path or GitHub URL) to a local directory and
provides isolated git branch safety so engineering work never touches the target
repo's default branch directly.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

TARGET_REPOS_DIR = Path("target_repos")
BRANCH_PREFIX = "studio-auto"
GITHUB_URL_PREFIXES = ("https://github.com/", "git@github.com:")

# Match a GitHub HTTPS URL or scp-style string and capture the full
# ``owner/repo`` (and, in a second group, the bare repo name). Hyphens are
# explicitly allowed so names like ``AI-AYARA`` are captured intact rather
# than being truncated at the first hyphen.
_GITHUB_URL_RE = re.compile(
    r"^(?:https://github\.com/|git@github\.com:)"
    r"(?P<owner>[A-Za-z0-9._-]+)/(?P<repo>[A-Za-z0-9._-]+?)(?:\.git)?/?$"
)


def is_github_url(spec: str) -> bool:
    """Return True if *spec* looks like a GitHub repository URL."""
    return spec.startswith(GITHUB_URL_PREFIXES)


def repo_name_from_url(spec: str) -> str:
    """Derive the repository name from a GitHub URL or scp-style string.

    The full repository name (including any hyphens, e.g. ``AI-AYARA``) is
    returned intact -- it is never truncated at a hyphen.
    """
    s = spec.strip().removesuffix(".git").rstrip("/")
    m = _GITHUB_URL_RE.match(s)
    if m:
        return m.group("repo")
    # Fallback for any non-GitHub spec: use the final path segment.
    return s.split("/")[-1] or spec


def _run(
    cmd: list[str], cwd: str | Path | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=check
        )
    except subprocess.CalledProcessError as e:
        err_msg = e.stderr.strip() if e.stderr else str(e)
        raise RuntimeError(f"Command {' '.join(cmd)} failed with exit code {e.returncode}: {err_msg}") from e


def gitignore_ensure() -> None:
    """Add ``target_repos/`` to the root ``.gitignore`` when missing."""
    gi = Path(".gitignore")
    lines = gi.read_text().splitlines() if gi.exists() else []
    if "target_repos/" in lines:
        return
    with gi.open("a", encoding="utf-8") as fh:
        if lines and lines[-1] != "":
            fh.write("\n")
        fh.write("target_repos/\n")


def _github_auth_url(spec: str) -> str:
    """Insert GITHUB_TOKEN / GH_TOKEN into a GitHub HTTPS clone URL if set."""
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN", "")
    if not token or not spec.startswith("https://github.com/"):
        return spec
    # https://github.com/owner/repo -> https://<token>@github.com/owner/repo
    return spec.replace("https://github.com/", f"https://{token}@github.com/", 1)


def prepare_target_repo(repo_spec: str = ".") -> str:
    """Resolve *repo_spec* to an absolute local target-repo path.

    GitHub URLs are cloned into ``target_repos/<repo_name>`` (or ``git pull``-ed
    if already present). ``GITHUB_TOKEN`` / ``GH_TOKEN`` is used for
    authentication when set. Local paths are resolved to absolute paths and
    returned as-is. If a local path in ``target_repos/`` or a non-existent local
    path is provided, it is automatically initialized as a fresh local git
    repository.
    """
    spec = (repo_spec or ".").strip()
    if is_github_url(spec):
        gitignore_ensure()
        TARGET_REPOS_DIR.mkdir(parents=True, exist_ok=True)
        name = repo_name_from_url(spec)
        target = TARGET_REPOS_DIR / name
        clone_url = _github_auth_url(spec)
        if target.exists() and (target / ".git").is_dir():
            _run(["git", "-C", str(target), "pull", "--ff-only"])
        else:
            if target.exists():
                shutil.rmtree(target)
            _run(["git", "clone", clone_url, str(target)])
        return str(target.resolve())
    
    path_obj = Path(spec)
    resolved = path_obj.resolve()
    # Support initializing a fresh local git repo automatically if a local path in target_repos/
    # or a non-existent path is specified.
    if "target_repos" in path_obj.parts or not resolved.exists():
        resolved.mkdir(parents=True, exist_ok=True)
        if not (resolved / ".git").is_dir():
            _run(["git", "init"], cwd=resolved)
            _run(["git", "config", "user.email", "studio@test.local"], cwd=resolved)
            _run(["git", "config", "user.name", "studio-test"], cwd=resolved)
            readme = resolved / "README.md"
            if not readme.exists():
                readme.write_text(f"# {resolved.name}\n")
                _run(["git", "add", "README.md"], cwd=resolved)
                _run(["git", "commit", "-m", "initial commit"], cwd=resolved)
    return str(resolved)


def ensure_feature_branch(repo_path: str) -> str:
    """Create and checkout a ``studio-auto/<timestamp>`` feature branch.

    Only operates inside a real git repository; returns ``""`` for non-git
    directories so the caller can proceed safely. The target repo's default
    branch is never checked out or modified -- all edits land on the feature
    branch.
    """
    root = Path(repo_path)
    if not (root / ".git").is_dir():
        return ""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    branch = f"{BRANCH_PREFIX}/{stamp}"
    _run(["git", "-C", str(root), "checkout", "-b", branch])
    return branch


def finalize_branch_changes(
    repo_path: str,
    commit_message: str,
    open_pr: bool = False,
) -> dict:
    """Stage and commit verified artifacts on the active ``studio-auto/`` branch.

    If ``open_pr=True`` and a remote ``origin`` exists, pushes the branch and
    runs ``gh pr create --fill``. Gracefully returns status if offline or no
    remote is configured.

    Returns a dict with keys: success, committed, pr_url (if created), error.
    """
    root = Path(repo_path)

    # Check if this is a git repository
    if not (root / ".git").is_dir():
        return {
            "success": False,
            "committed": False,
            "pr_url": None,
            "error": "Not a git repository",
        }

    # Check if we're on a studio-auto branch
    branch_result = _run(["git", "-C", str(root), "branch", "--show-current"])
    branch = branch_result.stdout.strip() if branch_result.stdout else ""
    if not branch.startswith(f"{BRANCH_PREFIX}/"):
        return {
            "success": False,
            "committed": False,
            "pr_url": None,
            "error": f"Not on a studio-auto branch (currently on {branch})",
        }

    try:
        # Stage all changes
        _run(["git", "-C", str(root), "add", "."])

        # Commit the changes
        _run(["git", "-C", str(root), "commit", "-m", commit_message])

        # Push the branch
        remote_url_result = _run(["git", "-C", str(root), "remote", "get-url", "origin"])
        remote_url = remote_url_result.stdout.strip() if remote_url_result.stdout else ""
        pushed = False
        pr_url = None

        if remote_url:
            _run(["git", "-C", str(root), "push", "origin", branch])
            pushed = True

            if open_pr:
                try:
                    # Try to create a PR using gh
                    pr_result = _run([
                        "gh", "pr", "create",
                        "--fill",
                        "--base", "main",
                        "--head", branch,
                        "--title", commit_message,
                        "--body", f"Automated studio changes: {commit_message}"
                    ])
                    pr_url = pr_result.stdout.strip() if pr_result.stdout else None
                except Exception:
                    # Gracefully handle gh not being available or offline
                    pass

        return {
            "success": True,
            "committed": True,
            "pr_url": pr_url,
            "error": None,
        }

    except Exception as e:
        # If commit fails, try to reset
        try:
            _run(["git", "-C", str(root), "reset", "HEAD~1"], check=False)
        except Exception:
            pass
        return {
            "success": False,
            "committed": False,
            "pr_url": None,
            "error": str(e),
        }
