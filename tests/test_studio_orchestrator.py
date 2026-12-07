"""Tests for the LangGraph Master Orchestrator and studio agents.

Hermetic: ``ask_brain`` is monkeypatched everywhere, so no LLM API keys or
network access are required. Isolated ``tmp_path`` sandboxes are used for any
file creation or ``pytest`` execution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest

import agents.studio_agents as agents_mod
import core.studio_orchestrator as orchestrator_mod
from core.studio_orchestrator import run_studio_goal

ROUTES = ["engineering", "content_pdf", "video", "operations"]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _install_agent_fakes(
    monkeypatch: pytest.MonkeyPatch, calls: List[str]
) -> None:
    """Replace the domain agents in the orchestrator namespace with recording fakes."""

    def make_agent(name: str) -> Callable:
        def agent(task: str, output_dir: str = "outputs") -> Dict[str, Any]:
            calls.append(name)
            return {
                "status": "success",
                "summary": f"{name} handled: {task}",
                "artifacts": [f"{output_dir}/{name}.md"],
            }

        return agent

    monkeypatch.setattr(
        orchestrator_mod,
        "run_engineering_task",
        lambda goal, repo_root=".": {
            "target_file": "core/handled.py",
            "passed": True,
            "summary": "engineering ok",
            "plan": {},
        },
    )
    monkeypatch.setattr(orchestrator_mod, "content_pdf_agent", make_agent("content_pdf"))
    monkeypatch.setattr(orchestrator_mod, "video_creator_agent", make_agent("video"))
    monkeypatch.setattr(
        orchestrator_mod, "operations_entrepreneur_agent", make_agent("operations")
    )


# ---------------------------------------------------------------------------
# Supervisor routing across all 4 routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_supervisor_routes_to_each_domain(
    monkeypatch: pytest.MonkeyPatch, route: str, tmp_path: Path
) -> None:
    calls: List[str] = []
    _install_agent_fakes(monkeypatch, calls)
    monkeypatch.setattr(orchestrator_mod, "ask_brain", lambda *args, **kwargs: route)

    result = run_studio_goal(
        f"a task that should route to {route}",
        output_dir=str(tmp_path),
        repo_root=str(tmp_path),
    )

    assert result["route"] == route
    assert result["status"] == "success"
    assert result["summary"]
    assert result["artifacts"]
    if route == "engineering":
        assert result["artifacts"] == ["core/handled.py"]
    else:
        assert route in calls


def test_supervisor_extracts_route_from_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: List[str] = []
    _install_agent_fakes(monkeypatch, calls)
    monkeypatch.setattr(
        orchestrator_mod, "ask_brain", lambda *args, **kwargs: "The best route is: video."
    )

    result = run_studio_goal("make a video", output_dir=str(tmp_path), repo_root=str(tmp_path))

    assert result["route"] == "video"
    assert "video" in calls


def test_supervisor_garbage_output_defaults_to_engineering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: List[str] = []
    _install_agent_fakes(monkeypatch, calls)
    monkeypatch.setattr(
        orchestrator_mod, "ask_brain", lambda *args, **kwargs: "blah blah asdf"
    )

    result = run_studio_goal("something", output_dir=str(tmp_path), repo_root=str(tmp_path))

    assert result["route"] == "engineering"
    assert result["status"] == "success"
    assert result["artifacts"] == ["core/handled.py"]


# ---------------------------------------------------------------------------
# PDF file creation on disk
# ---------------------------------------------------------------------------


def test_content_pdf_agent_creates_md_and_pdf_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        agents_mod,
        "ask_brain",
        lambda role, system_prompt, user_prompt, timeout=30.0: (
            "# Quarterly Marketing Report\n\n"
            "## Executive Summary\n\nThis is the summary.\n\n- bullet one\n- bullet two\n"
        ),
    )
    result = agents_mod.content_pdf_agent(
        "quarterly marketing report", output_dir=str(tmp_path)
    )

    md_path = tmp_path / "quarterly-marketing-report.md"
    pdf_path = tmp_path / "quarterly-marketing-report.pdf"

    assert md_path.exists()
    assert pdf_path.exists()
    assert pdf_path.read_bytes()[:4] == b"%PDF"  # valid PDF header
    assert result["status"] == "success"
    assert result["artifacts"] == [str(md_path.resolve()), str(pdf_path.resolve())]
    assert "Quarterly Marketing Report" in md_path.read_text(encoding="utf-8")


def test_video_and_operations_agents_write_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_content = (
        "# Video Script\n\n## Scene 1\n\nAction here.\n\n"
        "## Visual Prompts\n\nPrompt A.\n\n"
        "## Voiceover Narration\n\nNarration A.\n"
    )
    monkeypatch.setattr(
        agents_mod, "ask_brain", lambda *args, **kwargs: video_content
    )
    result = agents_mod.video_creator_agent(
        "product launch video", output_dir=str(tmp_path)
    )

    expected = [
        "product-launch-video_video_script.md",
        "product-launch-video_visual_prompts.md",
        "product-launch-video_voiceover.md",
    ]
    for name in expected:
        assert (tmp_path / name).exists(), f"missing {name}"
    assert len(result["artifacts"]) == 3
    assert all(Path(a).exists() for a in result["artifacts"])

    ops_content = (
        "# Business/Growth Plan\n\nPlan details go here.\n\n"
        "# Outreach Drafts\n\nSubject: partnership\n\nBody: hello there\n"
    )
    monkeypatch.setattr(
        agents_mod, "ask_brain", lambda *args, **kwargs: ops_content
    )
    oresult = agents_mod.operations_entrepreneur_agent(
        "enterprise sales plan", output_dir=str(tmp_path)
    )
    assert (tmp_path / "enterprise-sales-plan_business_plan.md").exists()
    assert (tmp_path / "enterprise-sales-plan_outreach_drafts.md").exists()
    assert len(oresult["artifacts"]) == 2


# ---------------------------------------------------------------------------
# End-to-end graph execution with monkeypatched ask_brain in tmp_path
# ---------------------------------------------------------------------------


def test_end_to_end_graph_execution_creates_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_ask_brain(role, system_prompt, user_prompt, timeout=30.0):
        if role == "connector":
            return "content_pdf"
        return (
            "# Getting Started Guide\n\n"
            "## Overview\n\nWelcome to the guide.\n\n- step one\n- step two\n"
        )

    monkeypatch.setattr(orchestrator_mod, "ask_brain", fake_ask_brain)
    monkeypatch.setattr(agents_mod, "ask_brain", fake_ask_brain)

    result = run_studio_goal(
        "write a getting started guide",
        output_dir=str(tmp_path),
        repo_root=str(tmp_path),
    )

    assert result["route"] == "content_pdf"
    assert result["status"] == "success"
    assert isinstance(result["summary"], str) and result["summary"]
    assert result["artifacts"]
    artifacts = [Path(a) for a in result["artifacts"]]
    for artifact in artifacts:
        assert artifact.exists(), f"missing artifact: {artifact}"
    assert any(artifact.suffix == ".pdf" for artifact in artifacts)
    assert any(artifact.suffix == ".md" for artifact in artifacts)


def test_end_to_end_engineering_route_runs_pytest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    core = tmp_path / "core"
    tests = tmp_path / "tests"
    core.mkdir()
    tests.mkdir()
    (core / "__init__.py").write_text("")
    (core / "module.py").write_text("def add(a, b):\n    return a + b\n")
    (tests / "test_module.py").write_text(
        "from core.module import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
    )

    def fake_ask_brain(role, system_prompt, user_prompt, timeout=30.0):
        if role == "connector":
            return "engineering"
        if role == "architect":
            return json.dumps(
                {
                    "target_file": "core/module.py",
                    "requirements": ["Keep add returning a + b"],
                    "test_plan": ["pytest -v must pass"],
                }
            )
        if role == "builder":
            return "def add(a, b):\n    return a + b\n"
        if role == "tester":
            return "tests pass"
        raise ValueError(f"unexpected role: {role!r}")

    monkeypatch.setattr(orchestrator_mod, "ask_brain", fake_ask_brain)
    monkeypatch.setattr("core.engineering_studio.ask_brain", fake_ask_brain)

    result = run_studio_goal(
        "verify add works", output_dir=str(tmp_path), repo_root=str(tmp_path)
    )

    assert result["route"] == "engineering"
    assert result["status"] == "success"
    assert result["artifacts"] == ["core/module.py"]
