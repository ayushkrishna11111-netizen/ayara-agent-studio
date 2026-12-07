"""External Target Repo Connector for Ayara Agent Studio.

Resolves a ``--repo`` target (local path or GitHub URL) to a local directory and
provides isolated git branch safety so engineering work never touches the target
repo's default branch directly.
"""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

TARGET_REPOS_DIR = Path("target_repos")
BRANCH_PREFIX = "studio-auto"
GITHUB_URL_PREFIXES = ("https://github.com/", "git@github.com:")


def is_github_url(spec: str) -> bool:
    """Return True if *spec* looks like a GitHub repository URL."""
    return spec.startswith(GITHUB_URL_PREFIXES)


def repo_name_from_url(spec: str) -> str:
    """Derive the repository name from a GitHub URL or scp-style string."""
    s = spec.removesuffix(".git")
    if s.startswith("git@github.com:"):
        s = s.split(":", 1)[1]
    else:
        s = s.removeprefix("https://github.com/")
    return s.rstrip("/").split("/")[-1]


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


def prepare_target_repo(repo_spec: str = ".") -> str:
    """Resolve *repo_spec* to an absolute local target-repo path.

    GitHub URLs are cloned into ``target_repos/<repo_name>`` (or ``git pull``-ed
    if already present). Local paths are resolved to absolute paths and returned
    as-is. If a local path in ``target_repos/`` or a non-existent local path
    is provided, it is automatically initialized as a fresh local git repository.
    """
    spec = (repo_spec or ".").strip()
    if is_github_url(spec):
        gitignore_ensure()
        TARGET_REPOS_DIR.mkdir(parents=True, exist_ok=True)
        name = repo_name_from_url(spec)
        target = TARGET_REPOS_DIR / name
        if target.exists() and (target / ".git").is_dir():
            _run(["git", "-C", str(target), "pull", "--ff-only"])
        else:
            if target.exists():
                shutil.rmtree(target)
            _run(["git", "clone", spec, str(target)])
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

