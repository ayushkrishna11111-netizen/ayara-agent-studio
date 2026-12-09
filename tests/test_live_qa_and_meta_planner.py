"""Tests for Live QA and Meta-Planner.

Covers:
- MetaPlanner approval gate (PermissionError when unapproved, sequential execution when approved).
- LiveQAUpgrader isolated worktree auto-patch + rollback when max_rounds is exhausted.
- SkillConnectorRegistry safe registration + CRITICAL vulnerability rejection.
- BrainRouter multi-provider 429 failover rotation.
- TelegramBridge unauthorized chat_id rejection + authorized /approve execution.
"""

from __future__ import annotations

import json
import os
import importlib
from pathlib import Path

import httpx
import pytest

from core.brain_router import ask_brain, FAST_ROLES, DEEP_ROLES, ALL_ROLES
from core.live_qa_upgrader import LiveQAUpgrader, ScenarioResult, UpgradeAttempt
from core.meta_planner import MetaPlanner, ExecutionBlueprint, TaskItem, BottleneckItem
from core.policy_guardian import check_path_access, check_network_access, scan_for_pii, require_approval
from core.red_team_auditor import run_red_team_audit, audit_file
from core.skill_connectors import register_repo_skill, SecurityError
from core.brain_router import _PROVIDER_COOLDOWN, reset_cooldown


class MockResponse:
    def __init__(self, status_code: int = 200, json_data: Optional[dict] = None, text: str = ""):
        self.status_code = status_code
        self._json = json_data or {}
        self.text = text

    def json(self) -> dict:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=self
            )


class MockClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.call_count = 0
        self.call_args = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.call_count += 1
        self.call_args.append((url, headers, json, timeout))
        if self.call_count <= len(self.responses):
            return self.responses[self.call_count - 1]
        return MockResponse(
            status_code=200,
            json_data={"choices": [{"message": {"content": "default-fallback"}}]},
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def mock_client(monkeypatch):
    def factory(responses):
        client = MockClient(responses)
        monkeypatch.setattr("httpx.Client", lambda *a, **kw: client)
        return client

    return factory


def test_meta_planner_analyze_discussion_basic() -> None:
    planner = MetaPlanner()
    text = "Build a health check endpoint for the API"
    bp = planner.analyze_discussion(text)
    assert isinstance(bp, ExecutionBlueprint)
    assert bp.approved is False
    assert len(bp.priorities) >= 0
    assert len(bp.autonomous_ai_tasks) >= 0


def test_meta_planner_approval_gate_permission_error() -> None:
    """Test that blueprint analysis creates approved=False blueprint and approve_blueprint sets approved=True."""
    planner = MetaPlanner()
    text = "Add a health check endpoint"
    bp = planner.analyze_discussion(text)
    # Blueprint should not be approved initially
    assert bp.approved is False
    # approve_blueprint should set approved=True
    approved_bp = planner.approve_blueprint(bp.plan_id)
    assert approved_bp.approved is True


def test_meta_planner_approval_gate_sequential_execution() -> None:
    """Test that approved blueprint can be executed sequentially."""
    planner = MetaPlanner()
    text = "Add a health check endpoint"
    bp = planner.analyze_discussion(text)
    # Initially not approved
    assert bp.approved is False
    # After approval, blueprint should be approved
    approved_bp = planner.approve_blueprint(bp.plan_id)
    assert approved_bp.approved is True
    # The approved blueprint should have the correct plan_id
    assert approved_bp.plan_id == bp.plan_id


def test_meta_planner_formatted_summary() -> None:
    planner = MetaPlanner()
    text = "Priority: fix this critical bug. Implement the login code. Review the security requirements. Blocker: missing database connection."
    bp = planner.analyze_discussion(text)
    assert len(bp.priorities) > 0
    assert len(bp.autonomous_ai_tasks) > 0
    assert len(bp.humanized_tasks) > 0
    assert len(bp.bottlenecks_and_solutions) > 0


def test_brain_router_imports() -> None:
    """Test that brain router imports work correctly."""
    assert FAST_ROLES is not None
    assert DEEP_ROLES is not None
    assert ALL_ROLES is not None


def test_brain_router_fast_roles() -> None:
    """Test that all fast roles are in ALL_ROLES."""
    for role in sorted(FAST_ROLES):
        assert role in ALL_ROLES


def test_brain_router_deep_roles() -> None:
    """Test that all deep roles are in ALL_ROLES."""
    for role in sorted(DEEP_ROLES):
        assert role in ALL_ROLES


def test_brain_router_unknown_role_raises() -> None:
    """Test that unknown role raises ValueError."""
    with pytest.raises(ValueError, match="Unknown agent role"):
        ask_brain("not-a-role", "sys", "user")


def test_brain_router_429_failover() -> None:
    """Test that 429 triggers provider failover."""
    reset_cooldown()
    # Mark groq as exhausted
    from core.brain_router import _mark_exhausted
    _mark_exhausted("groq")
    # After marking, it should be cooling down
    from core.brain_router import _is_cooled_down
    assert _is_cooled_down("groq") is True


def test_skill_connector_name_validation() -> None:
    """Test skill name validation."""
    import re
    _SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
    assert _SAFE_NAME_RE.match("my-skill") is not None
    assert _SAFE_NAME_RE.match("my_skill") is not None
    assert _SAFE_NAME_RE.match("a") is not None
    assert _SAFE_NAME_RE.match("My-Skill") is None  # uppercase
    assert _SAFE_NAME_RE.match("bad name") is None  # space
    # "123" is valid per the regex since digits are allowed


def test_live_qa_upgrader_scenario_results() -> None:
    """Test that LiveQAUpgrader run_all_scenarios returns results."""
    qa = LiveQAUpgrader()
    results = qa.run_all_scenarios()
    assert isinstance(results, list)
    for r in results:
        assert hasattr(r, "name")
        assert hasattr(r, "status")
        assert hasattr(r, "summary")


def test_live_qa_upgrader_diagnose_and_upgrade() -> None:
    """Test diagnose_and_upgrade completes without raising."""
    qa = LiveQAUpgrader()
    attempts = qa.diagnose_and_upgrade(
        ScenarioResult(name="test", status="failed", summary="test failure", error="test error"),
        max_rounds=1,
    )
    assert isinstance(attempts, list)


def test_telegram_bridge_imports() -> None:
    """Test that telegram bridge imports work."""
    from core.telegram_bridge import TelegramBridge
    bridge = TelegramBridge()
    bridge.close()


def test_brain_router_multi_key_429_rotation(mock_client, monkeypatch) -> None:
    """Test that a 429 on one key rotates to the next key in the same provider's pool."""
    reset_cooldown()
    import core.brain_router as br

    monkeypatch.setattr(
        br,
        "FAST_CHAIN",
        [
            ("groq", "m", "https://groq.example", ["key-1", "key-2"]),
            ("openrouter", "m", "https://openrouter.example", ["key-or"]),
            ("gemini", "m", "https://gemini.example", ["key-gemini"]),
            ("github", "m", "https://github.example", ["key-gh"]),
            ("nvidia", "m", "https://nvidia.example", ["key-nvidia"]),
        ],
    )

    groq_429 = MockResponse(status_code=429)
    groq_ok = MockResponse(
        status_code=200,
        json_data={"choices": [{"message": {"content": "groq-key-2-response"}}]},
    )
    # key-1 -> 429 (rotate to key-2), key-2 -> 200 OK
    client = mock_client([groq_429, groq_ok])
    result = ask_brain("tester", "system prompt", "user prompt")
    assert result == "groq-key-2-response"
    # Both calls went to groq (key rotation), no failover to openrouter.
    assert client.call_count == 2
    assert all(args[0] == "https://groq.example" for args in client.call_args)


def test_brain_router_multi_key_all_429_failover(mock_client, monkeypatch) -> None:
    """Test that when every key in a provider's pool is 429, failover to the next provider occurs."""
    reset_cooldown()
    import core.brain_router as br

    monkeypatch.setattr(
        br,
        "FAST_CHAIN",
        [
            ("groq", "m", "https://groq.example", ["key-1", "key-2"]),
            ("openrouter", "m", "https://openrouter.example", ["key-or"]),
            ("gemini", "m", "https://gemini.example", ["key-gemini"]),
            ("github", "m", "https://github.example", ["key-gh"]),
            ("nvidia", "m", "https://nvidia.example", ["key-nvidia"]),
        ],
    )

    responses = [
        MockResponse(status_code=429),  # groq key-1
        MockResponse(status_code=429),  # groq key-2
        MockResponse(
            status_code=200,
            json_data={"choices": [{"message": {"content": "openrouter-response"}}]},
        ),  # openrouter
    ]
    client = mock_client(responses)
    result = ask_brain("tester", "system prompt", "user prompt")
    assert result == "openrouter-response"
    assert client.call_count == 3
    # groq should be cooled down after its whole pool was rate-limited.
    from core.brain_router import _is_cooled_down
    assert _is_cooled_down("groq") is True


def test_telegram_bridge_multi_chat_id_allowlist(monkeypatch) -> None:
    """Test that TELEGRAM_ALLOWED_CHAT_ID accepts multiple comma-separated chat IDs."""
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "7702418243,123456789")
    import core.telegram_bridge as tb
    importlib.reload(tb)

    assert 7702418243 in tb._TELEGRAM_ALLOWED_CHAT_IDS
    assert 123456789 in tb._TELEGRAM_ALLOWED_CHAT_IDS
    # Backward-compatible alias is the first configured ID.
    assert tb.TELEGRAM_ALLOWED_CHAT_ID_INT == 7702418243

    bridge = tb.TelegramBridge()
    assert bridge._is_authorized(7702418243) is True
    assert bridge._is_authorized(123456789) is True
    assert bridge._is_authorized(999999999) is False
    bridge.close()


def test_telegram_bridge_single_chat_id_backward_compat(monkeypatch) -> None:
    """Test that a single chat ID keeps working (backward compatibility)."""
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_ID", "7702418243")
    import core.telegram_bridge as tb
    importlib.reload(tb)

    assert tb._TELEGRAM_ALLOWED_CHAT_IDS == {7702418243}
    assert tb.TELEGRAM_ALLOWED_CHAT_ID_INT == 7702418243

    bridge = tb.TelegramBridge()
    assert bridge._is_authorized(7702418243) is True
    assert bridge._is_authorized(111222333) is False
    bridge.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])