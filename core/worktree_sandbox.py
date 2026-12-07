"""Git Worktree Sandbox Manager for Ayara Agent Studio (Milestone 5).

Provides isolated parallel ``git worktree`` sandboxes for running repairs, patches,
and security regression tests without polluting the primary workspace branch.
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def _run_git(repo: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )


class WorktreeSandbox:
    """Context manager for an isolated git worktree sandbox."""

    def __init__(self, repo_path: str | Path, branch_suffix: str | None = None) -> None:
        self.repo_path = Path(repo_path).resolve()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        suffix = branch_suffix or f"sandbox-{stamp}"
        self.branch_name = f"studio-sandbox/{suffix}"
        self.worktree_dir: Path | None = None
        self._temp_dir: tempfile.TemporaryDirectory | None = None

    def __enter__(self) -> Path:
        # Create a temp directory for the worktree
        self._temp_dir = tempfile.TemporaryDirectory(prefix="ayara-worktree-")
        self.worktree_dir = Path(self._temp_dir.name)

        # Ensure repo has a commit so worktree can be created
        if not (self.repo_path / ".git").is_dir():
            raise RuntimeError(f"Not a valid git repository: {self.repo_path}")

        # Create and checkout worktree on new branch
        try:
            _run_git(
                self.repo_path,
                ["worktree", "add", "-b", self.branch_name, str(self.worktree_dir), "HEAD"],
            )
        except subprocess.CalledProcessError as e:
            # Fallback if branch exists or HEAD issues
            raise RuntimeError(f"Failed to create git worktree sandbox: {e.stderr.strip() if e.stderr else e}") from e

        return self.worktree_dir

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.worktree_dir and (self.repo_path / ".git").is_dir():
            try:
                # Prune / remove worktree
                subprocess.run(
                    ["git", "-C", str(self.repo_path), "worktree", "remove", "--force", str(self.worktree_dir)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except Exception:
                pass
            try:
                # Delete sandbox branch
                subprocess.run(
                    ["git", "-C", str(self.repo_path), "branch", "-D", self.branch_name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except Exception:
                pass

        if self._temp_dir:
            try:
                self._temp_dir.cleanup()
            except Exception:
                pass
