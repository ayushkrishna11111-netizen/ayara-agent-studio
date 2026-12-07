"""Master Orchestrator for Ayara Agent Studio.

A LangGraph :class:`~langgraph.graph.StateGraph` whose ``SupervisorRouter``
node classifies any user request into one of four routes -- ``engineering``,
``content_pdf``, ``video``, or ``operations`` -- using the fast ``connector``
brain role, then dispatches to the matching agent and returns a unified
result dictionary with keys ``route``, ``status``, ``summary`` and
``artifacts``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from core.brain_router import ask_brain
from core.engineering_studio import run_engineering_task
from core.repo_connector import ensure_feature_branch
from agents.studio_agents import (
    content_pdf_agent,
    operations_entrepreneur_agent,
    video_creator_agent,
)


ROUTES = ("engineering", "content_pdf", "video", "operations")

_ROUTE_KEYWORDS: Dict[str, set] = {
    "engineering": {
        "code", "file", "fix", "build", "test", "pytest", "repo", "script",
        "program", "function", "class", "bug", "deploy", "refactor",
    },
    "content_pdf": {
        "report", "guide", "document", "pdf", "markdown", "article",
        "write", "content", "readme", "manual", "handbook",
    },
    "video": {
        "video", "scene", "script", "voiceover", "youtube", "film",
        "narration", "visual", "prompt", "cinematic",
    },
    "operations": {
        "business", "growth", "email", "outreach", "plan", "marketing",
        "sales", "revenue", "customer", "launch", "startup", "strategy",
    },
}


class StudioState(TypedDict, total=False):
    """Shared state flowing through the orchestrator graph."""
    task: str
    output_dir: str
    repo_root: str
    route: str
    status: str
    summary: str
    artifacts: List[str]
    error: Optional[str]


SUPERVISOR_SYSTEM_PROMPT = (
    "You are the SupervisorRouter of an autonomous multi-agent studio. "
    "Classify the user's request into exactly ONE of these routes:\n"
    "- engineering: software engineering tasks (write/fix code, tests, "
    "files, repositories)\n"
    "- content_pdf: structured reports, guides, documents exported to "
    "Markdown/PDF\n"
    "- video: video scripts, scenes, visual prompts, voiceover narration\n"
    "- operations: business/growth plans, email/outreach drafts\n"
    "Reply with ONLY the route name, lowercase, no punctuation, no explanation."
)


def _parse_route(raw: Optional[str]) -> str:
    """Parse a supervisor LLM reply into one of :data:`ROUTES`.

    An exact route token wins; otherwise a keyword score is applied and the
    best match is returned, defaulting to ``engineering``.
    """
    text = (raw or "").strip().lower()
    for token in re.findall(r"[a-z0-9_]+", text):
        if token in ROUTES:
            return token
    scores = {route: 0 for route in ROUTES}
    for word in text.split():
        for route, keywords in _ROUTE_KEYWORDS.items():
            if word in keywords:
                scores[route] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "engineering"


# ---------------------------------------------------------------------------
# SupervisorRouter node
# ---------------------------------------------------------------------------


def supervisor_router(state: StudioState) -> Dict[str, Any]:
    """Classify the user's request using the fast ``connector`` brain role."""
    raw = ask_brain("connector", SUPERVISOR_SYSTEM_PROMPT, state["task"])
    return {"route": _parse_route(raw)}


# ---------------------------------------------------------------------------
# Domain nodes
# ---------------------------------------------------------------------------


def engineering_node(state: StudioState) -> Dict[str, Any]:
    try:
        repo_root = state.get("repo_root", ".")
        # Isolate engineering work on a safe feature branch before any edits.
        branch = ensure_feature_branch(repo_root)
        result = run_engineering_task(
            state["task"], repo_root=repo_root
        )
        passed = bool(result.get("passed"))
        summary = str(result.get("summary", ""))
        if branch:
            summary = f"[{branch}] {summary}"
        return {
            "status": "success" if passed else "failed",
            "summary": summary,
            "artifacts": [result["target_file"]] if result.get("target_file") else [],
            "error": None if passed else str(result.get("summary", "")),
        }
    except Exception as exc:  # noqa: BLE001 - surface failure in unified result
        return {"status": "failed", "summary": str(exc), "artifacts": [], "error": str(exc)}


def _run_agent(state: StudioState, agent) -> Dict[str, Any]:
    try:
        result = agent(state["task"], output_dir=state.get("output_dir", "outputs"))
        return {
            "status": result.get("status", "success"),
            "summary": result.get("summary", ""),
            "artifacts": list(result.get("artifacts", []) or []),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - surface failure in unified result
        return {"status": "failed", "summary": str(exc), "artifacts": [], "error": str(exc)}


def content_pdf_node(state: StudioState) -> Dict[str, Any]:
    return _run_agent(state, content_pdf_agent)


def video_node(state: StudioState) -> Dict[str, Any]:
    return _run_agent(state, video_creator_agent)


def operations_node(state: StudioState) -> Dict[str, Any]:
    return _run_agent(state, operations_entrepreneur_agent)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_graph():
    builder = StateGraph(StudioState)
    builder.add_node("supervisor_router", supervisor_router)
    builder.add_node("engineering", engineering_node)
    builder.add_node("content_pdf", content_pdf_node)
    builder.add_node("video", video_node)
    builder.add_node("operations", operations_node)
    builder.add_edge(START, "supervisor_router")
    builder.add_conditional_edges(
        "supervisor_router",
        lambda state: state["route"],
        {route: route for route in ROUTES},
    )
    for route in ROUTES:
        builder.add_edge(route, END)
    return builder.compile()


_GRAPH = build_graph()


def run_studio_goal(
    task: str, output_dir: str = "outputs", repo_root: str = "."
) -> Dict[str, Any]:
    """Run the orchestrator graph on *task* and return a unified result dict.

    The returned dict always contains ``route``, ``status``, ``summary`` and
    ``artifacts`` (a list of generated file paths).
    """
    initial: StudioState = {"task": task, "output_dir": output_dir, "repo_root": repo_root}
    final = _GRAPH.invoke(initial)
    return {
        "route": final.get("route"),
        "status": final.get("status"),
        "summary": final.get("summary", ""),
        "artifacts": list(final.get("artifacts", []) or []),
    }
