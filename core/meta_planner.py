"""Zero-copy-paste Meta-Planner for Ayara Agent Studio (Stage 2).

Parses any plain-English chat/plan into a structured :class:`ExecutionBlueprint`,
enforces an explicit approval gate before execution, and drives approved plans
through the studio orchestrator with checkpointing and live QA.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.brain_router import ask_brain
from core.live_qa_upgrader import LiveQAUpgrader
from core.repo_connector import GITHUB_URL_PREFIXES, prepare_target_repo, repo_name_from_url
from core.studio_checkpoint import StudioCheckpoint
from core.studio_orchestrator import run_studio_goal

OUTPUTS_DIR = Path("outputs")
BLUEPRINT_FILE = OUTPUTS_DIR / "active_blueprint.json"

PRIORITY_KEYWORDS = ("priority", "p0", "p1", "first", "immediately", "asap", "urgent", "critical")
AI_TASK_KEYWORDS = (
    "code", "build", "write", "create", "implement", "fix", "test", "deploy",
    "refactor", "script", "function", "module", "api", "engineering",
)
HUMAN_TASK_KEYWORDS = ("review", "approve", "present", "email", "call", "meeting",
                       "coordinate", "hire", "sign", "stakeholder")
BOTTLENECK_KEYWORDS = ("block", "bottleneck", "issue", "problem", "risk", "delay",
                       "missing", "unclear", "blocked")
RULE_KEYWORDS = ("must", "should not", "should never", "rule", "guardrail", "only",
                 "never", "require", "shall")


@dataclass
class TaskItem:
    """A single executable task within a blueprint."""

    id: str
    title: str
    description: str
    repo: str = "."
    status: str = "pending"


@dataclass
class BottleneckItem:
    """A discovered bottleneck with a suggested mitigation."""

    id: str
    bottleneck: str
    solution: str
    severity: str = "medium"


@dataclass
class ExecutionBlueprint:
    """A structured, approval-gated plan derived from a plain-English discussion."""

    plan_id: str
    created_at: str
    goal_summary: str
    priorities: list[str]
    autonomous_ai_tasks: list[TaskItem]
    humanized_tasks: list[TaskItem]
    bottlenecks_and_solutions: list[BottleneckItem]
    rules_and_guardrails: list[str]
    approved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "created_at": self.created_at,
            "goal_summary": self.goal_summary,
            "priorities": list(self.priorities),
            "autonomous_ai_tasks": [asdict(t) for t in self.autonomous_ai_tasks],
            "humanized_tasks": [asdict(t) for t in self.humanized_tasks],
            "bottlenecks_and_solutions": [asdict(b) for b in self.bottlenecks_and_solutions],
            "rules_and_guardrails": list(self.rules_and_guardrails),
            "approved": self.approved,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionBlueprint:
        return cls(
            plan_id=data["plan_id"],
            created_at=data.get("created_at", ""),
            goal_summary=data.get("goal_summary", ""),
            priorities=list(data.get("priorities", [])),
            autonomous_ai_tasks=[TaskItem(**t) for t in data.get("autonomous_ai_tasks", [])],
            humanized_tasks=[TaskItem(**t) for t in data.get("humanized_tasks", [])],
            bottlenecks_and_solutions=[BottleneckItem(**b) for b in data.get("bottlenecks_and_solutions", [])],
            rules_and_guardrails=list(data.get("rules_and_guardrails", [])),
            approved=bool(data.get("approved", False)),
        )


class MetaPlanner:
    """Turns plain-English discussion into an approval-gated execution blueprint."""

    def __init__(self, repo_root: str = ".") -> None:
        self.repo_root = Path(repo_root).resolve()

    def analyze_discussion(self, raw_text: str, default_repo: str | None = None) -> ExecutionBlueprint:
        """Parse plain-English *raw_text* into a structured :class:`ExecutionBlueprint`.

        The blueprint is persisted to :data:`BLUEPRINT_FILE`
        (``outputs/active_blueprint.json``) with ``approved = False``.
        """
        default_repo = default_repo or "."
        # Route tasks into target_repos/<full_repo_name> when the discussion
        # names a GitHub repository (hyphens kept intact).
        default_repo = self.extract_target_repo_dir(raw_text, default_repo)
        sentences = _split_sentences(raw_text)
        if not sentences:
            sentences = [raw_text.strip()]

        goal_summary = sentences[0][:200]

        next_id = _counter()
        priorities: list[str] = []
        ai_tasks: list[TaskItem] = []
        human_tasks: list[TaskItem] = []
        bottlenecks: list[BottleneckItem] = []
        rules: list[str] = []

        for sentence in sentences:
            if _contains_any(sentence, PRIORITY_KEYWORDS):
                priorities.append(sentence)
            elif _contains_any(sentence, AI_TASK_KEYWORDS):
                ai_tasks.append(TaskItem(
                    id=f"t{next_id()}",
                    title=sentence[:60],
                    description=sentence,
                    repo=default_repo,
                ))
            elif _contains_any(sentence, HUMAN_TASK_KEYWORDS):
                human_tasks.append(TaskItem(
                    id=f"t{next_id()}",
                    title=sentence[:60],
                    description=sentence,
                    repo=default_repo,
                ))
            elif _contains_any(sentence, BOTTLENECK_KEYWORDS):
                bottlenecks.append(BottleneckItem(
                    id=f"b{next_id()}",
                    bottleneck=sentence,
                    solution="Address before proceeding; assign an owner and a resolution deadline.",
                    severity="high" if _contains_any(sentence, ("critical", "block", "urgent")) else "medium",
                ))
            elif _contains_any(sentence, RULE_KEYWORDS):
                rules.append(sentence)

        if not priorities:
            priorities = sentences[:2] or [goal_summary]

        blueprint = ExecutionBlueprint(
            plan_id=f"plan-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{hashlib.sha1(raw_text.encode()).hexdigest()[:8]}",
            created_at=datetime.now(timezone.utc).isoformat(),
            goal_summary=goal_summary,
            priorities=priorities,
            autonomous_ai_tasks=ai_tasks,
            humanized_tasks=human_tasks,
            bottlenecks_and_solutions=bottlenecks,
            rules_and_guardrails=rules,
            approved=False,
        )

        self._save(blueprint)
        return blueprint

    def _save(self, blueprint: ExecutionBlueprint) -> None:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        BLUEPRINT_FILE.write_text(json.dumps(blueprint.to_dict(), indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def extract_target_repo_dir(raw_text: str, default_repo: str = ".") -> str:
        """Return ``target_repos/<repo_name>`` for a GitHub URL found in *raw_text*.

        Scans *raw_text* for any GitHub HTTPS / scp-style URL and derives the
        full repository name (hyphens kept intact) via
        :func:`core.repo_connector.repo_name_from_url`. Returns
        ``target_repos/<name>`` when a URL is found, otherwise *default_repo*.
        """
        for prefix in GITHUB_URL_PREFIXES:
            start = raw_text.find(prefix)
            while start != -1:
                # Take the substring starting at the URL and grab the first
                # whitespace-delimited token as the candidate URL.
                candidate = raw_text[start:].split(None, 1)[0]
                # Strip common trailing punctuation.
                candidate = candidate.rstrip(".,);]\"'")
                if repo_name_from_url(candidate) != candidate:
                    name = repo_name_from_url(candidate)
                    return str(Path("target_repos") / name)
                # Look for the next occurrence of the same prefix.
                start = raw_text.find(prefix, start + len(prefix))
        return default_repo

    def _load(self) -> ExecutionBlueprint | None:
        if not BLUEPRINT_FILE.is_file():
            return None
        try:
            return ExecutionBlueprint.from_dict(json.loads(BLUEPRINT_FILE.read_text(encoding="utf-8")))
        except Exception:
            return None

    def load_active_blueprint(self) -> ExecutionBlueprint | None:
        """Return the stored active blueprint, or ``None`` if none exists."""
        return self._load()

    def approve_blueprint(self, plan_id: str) -> ExecutionBlueprint:
        """Mark the stored blueprint *plan_id* as approved and return it.

        Raises :class:`ValueError` if no stored blueprint matches *plan_id*.
        """
        blueprint = self._load()
        if blueprint is None:
            raise ValueError(f"No active blueprint found to approve (plan_id={plan_id!r})")
        if blueprint.plan_id != plan_id:
            raise ValueError(
                f"plan_id mismatch: stored {blueprint.plan_id!r}, requested {plan_id!r}"
            )
        blueprint.approved = True
        self._save(blueprint)
        return blueprint

    def execute_blueprint(self, blueprint: ExecutionBlueprint, auto_qa: bool = True) -> dict[str, Any]:
        """Execute an approved blueprint.

        Raises :class:`PermissionError` unless ``blueprint.approved is True``.
        Executes ``autonomous_ai_tasks`` sequentially via
        :func:`core.studio_orchestrator.run_studio_goal` with checkpointing, and
        runs :class:`LiveQAUpgrader` after engineering builds.
        """
        if not blueprint.approved:
            raise PermissionError(
                f"PolicyGuardian: blueprint {blueprint.plan_id!r} is not approved; "
                "refusing to execute."
            )

        checkpoint = StudioCheckpoint(
            goal=blueprint.goal_summary,
            repo=str(self.repo_root),
            branch=f"studio-auto/meta-plan-{blueprint.plan_id[:8]}",
        )
        checkpoint.update_status("running")

        results: list[dict[str, Any]] = []
        try:
            for task in blueprint.autonomous_ai_tasks:
                checkpoint.add_step(f"ai task: {task.title}")
                result = run_studio_goal(
                    task.description, repo_root=task.repo, output_dir="outputs"
                )
                results.append({"task": task.id, "title": task.title, "result": result})
                target_file = result.get("target_file", "")
                if target_file:
                    checkpoint.add_artifact(str(target_file))
                is_engineering = result.get("route") == "engineering" or bool(target_file)
                if auto_qa and is_engineering:
                    qa = LiveQAUpgrader(repo_root=str(self.repo_root))
                    qa_results = qa.run_all_scenarios()
                    results[-1]["qa"] = [
                        {"name": r.name, "status": r.status} for r in qa_results
                    ]
                    if any(r.status == "failed" for r in qa_results):
                        checkpoint.update_status("failed", "live QA reported failures")
                        return {
                            "plan_id": blueprint.plan_id,
                            "status": "failed",
                            "results": results,
                        }
                checkpoint.add_step(f"completed: {task.title}")

            checkpoint.update_status("success")
            return {
                "plan_id": blueprint.plan_id,
                "status": "success",
                "results": results,
            }
        except Exception as exc:  # noqa: BLE001
            checkpoint.update_status("failed", str(exc))
            return {
                "plan_id": blueprint.plan_id,
                "status": "failed",
                "error": str(exc),
                "results": results,
            }

    def ask_brain_plan(self, raw_text: str) -> str:
        """Optional LLM-backed rephrase of *raw_text* into a structured plan hint."""
        return ask_brain(
            "connector",
            "You are a planning assistant. Summarize the user's request into a "
            "concise structured plan with priorities and tasks.",
            raw_text,
        )


def _slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "plan"


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(k in low for k in keywords)


def _counter() -> Callable[[], int]:
    i = 0

    def next_id() -> int:
        nonlocal i
        i += 1
        return i

    return next_id
