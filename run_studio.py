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

import os
import pathlib

# Automatically load .env from repo root at startup, stripping whitespace/quotes
_repo_root = pathlib.Path(__file__).resolve().parent
if _repo_root.joinpath(".env").is_file():
  for _line in _repo_root.joinpath(".env").read_text(encoding="utf-8").splitlines():
      _line = _line.strip()
      if not _line or _line.startswith("#"):
        continue
    if "=" not in _line:
        continue
    _key, _val = _line.split("=", 1)
    _key = _key.strip()
    _val = _val.strip().strip('"').strip("'").strip()
      os.environ.setdefault(_key, _val)

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

from core.meta_planner import MetaPlanner
from core.live_qa_upgrader import LiveQAUpgrader
from core.repo_connector import prepare_target_repo
from core.studio_orchestrator import run_studio_goal


def _resolve_task(args: argparse.Namespace) -> str:
    """Resolve the task string from args, handling --plan flag."""
    if args.plan is not None:
        plan_path = Path(args.plan)
        if plan_path.is_file():
            return plan_path.read_text(encoding="utf-8").strip()
        return args.plan
    return " ".join(args.goal)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_studio.py",
        description="Ayara Agent Studio - autonomous multi-agent orchestrator.",
        usage='python run_studio.py [--repo <path-or-github-url>] "your goal here"',
    )
    parser.add_argument(
        "goal",
        nargs="*",
        help="The goal/task for the studio to execute (ignored if --plan is given).",
    )
    parser.add_argument(
        "--plan",
        default=None,
        help="Plan file or inline text goal for the studio.",
    )
    parser.add_argument(
        "--repo",
        default=".",
        help="Target repo path or GitHub URL (default: current directory '.')",
    )
    parser.add_argument(
        "--self-test-upgrade",
        action="store_true",
        help="Run self-test and upgrade cycle.",
    )
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="Start Telegram bridge long-polling listener.",
    )
    args = parser.parse_args(argv)

    # Handle --self-test-upgrade
    if args.self_test_upgrade:
        from core.live_qa_upgrader import LiveQAUpgrader

        qa = LiveQAUpgrader()
        results = qa.run_all_scenarios()
        print(f"Self-test upgrade completed: {len(results)} scenarios run")
        for r in results:
            status = "PASS" if r.status == "passed" else "FAIL"
            print(f"  {r.name}: {status} - {r.summary or ''}")
        return 0 if all(r.status == "passed" for r in results) else 1

    # Resolve the task
    task = _resolve_task(args)

    # Handle --telegram
    if args.telegram:
        from core.telegram_bridge import main as telegram_main

        # Telegram bridge runs its own loop; we just init and let it run
        # with allowed chat check. For CLI usage, we just start it and wait.
        import threading

        bridge_thread = threading.Thread(target=telegram_main, daemon=True)
        bridge_thread.start()
        bridge_thread.join()
        return 0

    target = prepare_target_repo(args.repo)
    result: Dict[str, Any] = run_studio_goal(task, repo_root=target)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
