#!/usr/bin/env python3
"""CLI runner for the Ayara Agent Studio Master Orchestrator.

Usage:
    python run_studio.py "your goal here"

Examples:
    python run_studio.py "write a getting-started guide and export it to PDF"
    python run_studio.py "create a product launch video script with voiceover"
    python run_studio.py "draft a business growth plan and outreach emails"
    python run_studio.py "add a health-check endpoint to the API"
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from core.studio_orchestrator import run_studio_goal


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('Usage: python run_studio.py "your goal here"', file=sys.stderr)
        return 2
    task = " ".join(argv)
    result: Dict[str, Any] = run_studio_goal(task)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
