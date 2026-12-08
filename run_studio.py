#!/usr/bin/env python3
"""CLI runner for the Ayara Agent Studio Master Orchestrator.

Usage:
    python run_studio.py "your goal here"
    python run_studio.py --repo <path-or-github-url> "your goal here"

Examples:
    python run_studio.py "write a getting-started guide and export it to PDF"
    python run_studio.py "create a product launch video script with voiceover"
    python run_studio.py "draft a business growth plan and outreach emails"
    python run_studio.py "add a health-check endpoint to the API"
    python run_studio.py --repo https://github.com/ayushkrishna11111-netizen/AI-AYARA "add a health-check endpoint"
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from core.repo_connector import prepare_target_repo
from core.studio_checkpoint import StudioCheckpoint
from core.studio_orchestrator import run_studio_goal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_studio.py",
        description="Ayara Agent Studio - autonomous multi-agent orchestrator.",
        usage='python run_studio.py [--repo <path-or-github-url>] "your goal here"',
    )
    parser.add_argument(
        "goal",
        nargs="+",
        help="The goal/task for the studio to execute.",
    )
    parser.add_argument(
        "--repo",
        default=".",
        help="Target repo path or GitHub URL (default: current directory '.')",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the last incomplete checkpoint if available.",
    )
    args = parser.parse_args(argv)

    task = " ".join(args.goal)
    target = prepare_target_repo(args.repo)

    # Check for resume
    if args.resume:
        checkpoint = StudioCheckpoint.load()
        if checkpoint is not None:
            print(f"Resuming from checkpoint: status={checkpoint.status}, goal={checkpoint.goal[:50]}...")
            # Re-run the task with the same parameters
            result = run_studio_goal(checkpoint.goal, repo_root=checkpoint.repo)
            # Update checkpoint with result
            checkpoint.status = result.get("status", "failed")
            checkpoint.summary = str(result.get("summary", ""))
            checkpoint.save()
            print(json.dumps(result, indent=2))
            return 0 if result.get("status") == "success" else 1
        else:
            print("No checkpoint found to resume from. Starting fresh.")

    # Save checkpoint at start
    checkpoint = StudioCheckpoint(goal=task, repo=target, branch="studio-auto/init")
    checkpoint.save()

    result: Dict[str, Any] = run_studio_goal(task, repo_root=target)

    # Update checkpoint after execution
    checkpoint.status = result.get("status", "failed")
    checkpoint.summary = str(result.get("summary", ""))
    checkpoint.artifacts = result.get("artifacts", [])
    checkpoint.save()

    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
