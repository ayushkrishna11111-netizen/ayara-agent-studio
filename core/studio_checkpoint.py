"""Studio Checkpoint for Ayara Agent Studio (Milestone 6).

Provides crash-proof checkpointing using atomic temp-file + os.replace() writes.
The checkpoint file records goal, repo, branch, status, completed_steps,
artifacts, and last_error, and is stored at outputs/studio_checkpoint.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

OUTPUTS_DIR = Path("outputs")
CHECKPOINT_FILE = OUTPUTS_DIR / "studio_checkpoint.json"


class StudioCheckpoint:
    """Manages atomic crash-proof checkpoints for studio execution.

    Writes are performed by first writing to a temporary file in the outputs
    directory, then using ``os.replace()`` to atomically swap it into place.
    This ensures that a crash during a write never leaves a corrupted
    checkpoint file.

    The checkpoint dictionary always contains the following keys:
        goal:       The original user goal/task string.
        repo:       The resolved repository path string.
        branch:     The feature branch name being used.
        status:     Current status string (e.g. "running", "success", "failed").
        completed_steps: List of step descriptions that have completed.
        artifacts:   List of generated artifact file paths.
        last_error:  The most recent error message, or None if no error.
    """

    def __init__(self, goal: str, repo: str, branch: str) -> None:
        self.goal = goal
        self.repo = str(repo)
        self.branch = branch
        self.status = "running"
        self.completed_steps: list[str] = []
        self.artifacts: list[str] = []
        self.last_error: str | None = None
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        """Return the checkpoint as a serializable dictionary."""
        return {
            "goal": self.goal,
            "repo": self.repo,
            "branch": self.branch,
            "status": self.status,
            "completed_steps": list(self.completed_steps),
            "artifacts": list(self.artifacts),
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> StudioCheckpoint:
        """Restore a StudioCheckpoint from a dictionary."""
        cp = cls(goal=data["goal"], repo=data["repo"], branch=data["branch"])
        cp.status = data.get("status", "running")
        cp.completed_steps = data.get("completed_steps", [])
        cp.artifacts = data.get("artifacts", [])
        cp.last_error = data.get("last_error")
        return cp

    def save(self) -> None:
        """Atomically save the checkpoint to disk.

        Uses a temporary file + ``os.replace()`` so that a crash or power
        failure during the write never corrupts the checkpoint.
        """
        temp_path = OUTPUTS_DIR / ".studio_checkpoint.tmp"
        final_text = json.dumps(self.to_dict(), indent=2) + "\n"
        try:
            temp_path.write_text(final_text, encoding="utf-8")
            os.replace(str(temp_path), str(CHECKPOINT_FILE))
        except Exception:
            # If os.replace fails (e.g. same-filesystem issue), fall back to
            # write-and-rename manually.
            temp_path.write_text(final_text, encoding="utf-8")
            temp_path.rename(str(CHECKPOINT_FILE))

    @classmethod
    def load(cls) -> StudioCheckpoint | None:
        """Load the checkpoint from disk, or return None if absent.

        Returns None when the checkpoint file does not exist or is invalid.
        """
        if not CHECKPOINT_FILE.is_file():
            return None
        try:
            data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
            return cls.from_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def update_status(self, status: str, error: str | None = None) -> None:
        """Update status and optionally record an error."""
        self.status = status
        if error:
            self.last_error = error
        else:
            self.last_error = None

        self.save()

    def add_step(self, step: str) -> None:
        """Record a completed step."""
        self.completed_steps.append(step)
        self.save()

    def add_artifact(self, artifact: str) -> None:
        """Record a generated artifact path."""
        self.artifacts.append(artifact)
        self.save()
