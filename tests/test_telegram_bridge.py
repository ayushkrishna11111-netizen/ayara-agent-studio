"""Unit tests for ``core.telegram_bridge.TelegramBridge``.

Covers the /approve gate with no active checkpoint (no UnboundLocalError) and
plain-English blueprint creation with a Telegram reply.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import core.meta_planner as mp
import core.telegram_bridge as tb
from core.meta_planner import MetaPlanner
from core.telegram_bridge import TelegramBridge

ALLOWED_CHAT_ID = 7702418243


class _CapturingClient:
    """Fake httpx.Client that records every payload POSTed to Telegram."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def post(self, url: str, data: dict | None = None, **kwargs: object) -> httpx.Response:
        self.sent.append(data or {})
        return httpx.Response(200, json={"ok": True})

    def get(self, *args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": []})

    def close(self) -> None:
        return None


def _authorize_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the test chat is the allowed Telegram chat."""
    tb._TELEGRAM_ALLOWED_CHAT_IDS = {ALLOWED_CHAT_ID}
    tb.TELEGRAM_ALLOWED_CHAT_ID_INT = ALLOWED_CHAT_ID


def _isolate_blueprint_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect MetaPlanner's blueprint store into ``tmp_path``."""
    store_dir = tmp_path / "outputs"
    store_dir.mkdir(parents=True, exist_ok=True)
    blueprint_file = store_dir / "active_blueprint.json"
    monkeypatch.setattr(mp, "OUTPUTS_DIR", store_dir)
    monkeypatch.setattr(mp, "BLUEPRINT_FILE", blueprint_file)
    return blueprint_file


def _make_bridge() -> TelegramBridge:
    bridge = TelegramBridge()
    bridge._client = _CapturingClient()
    return bridge


def test_approve_with_no_active_checkpoint_replies_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``/approve`` with no stored blueprint must not raise UnboundLocalError."""
    _isolate_blueprint_store(monkeypatch, tmp_path)
    _authorize_chat(monkeypatch)

    bridge = _make_bridge()
    bridge.planner = MetaPlanner()  # nothing stored -> load_active_blueprint() is None

    bridge._handle_approve({"chat_id": ALLOWED_CHAT_ID, "message_id": 42})

    assert len(bridge._client.sent) == 1
    sent = bridge._client.sent[0]
    assert sent["chat_id"] == ALLOWED_CHAT_ID
    assert sent["text"] == "No active checkpoint to approve."
    assert sent.get("reply_to_message_id") == 42


def test_plain_message_creates_blueprint_and_replies_with_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    """A plain-English message saves a blueprint and replies with its Blueprint ID."""
    blueprint_file = _isolate_blueprint_store(monkeypatch, tmp_path)
    _authorize_chat(monkeypatch)

    bridge = _make_bridge()
    bridge.planner = MetaPlanner()

    text = (
        "Target repo: https://github.com/ayushkrishna11111-netizen/AI-AYARA "
        "\u2014 Build the Phase-1 core architecture for Ayara AI..."
    )
    bridge._handle_plain_message(
        {"message_id": 7, "chat_id": ALLOWED_CHAT_ID, "text": text}
    )

    # Every step is logged, flushed to stdout.
    out = capfd.readouterr().out
    assert "Creating blueprint..." in out

    assert blueprint_file.is_file(), "analyze_discussion must persist the blueprint"
    blueprint_data = json.loads(blueprint_file.read_text(encoding="utf-8"))
    assert f"Saved blueprint {blueprint_data['plan_id']}" in out

    # Always a reply back to Telegram with the Blueprint ID summary.
    assert len(bridge._client.sent) == 1
    sent = bridge._client.sent[0]
    assert sent["chat_id"] == ALLOWED_CHAT_ID
    assert sent["reply_to_message_id"] == 7
    assert "Blueprint ID" in sent["text"]
    assert blueprint_data["plan_id"] in sent["text"]


def test_plain_message_failure_replies_exact_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    """A blueprint-creation failure is logged and the exact error is replied."""
    _isolate_blueprint_store(monkeypatch, tmp_path)
    _authorize_chat(monkeypatch)

    bridge = _make_bridge()
    bridge.planner = MetaPlanner()

    def boom(raw_text: str) -> object:  # noqa: ARG001
        raise RuntimeError("blueprint engine is on fire")

    monkeypatch.setattr(bridge.planner, "analyze_discussion", boom)

    bridge._handle_plain_message(
        {"message_id": 3, "chat_id": ALLOWED_CHAT_ID, "text": "anything at all"}
    )

    assert len(bridge._client.sent) == 1
    sent = bridge._client.sent[0]
    assert sent["chat_id"] == ALLOWED_CHAT_ID
    assert "blueprint engine is on fire" in sent["text"]

    out = capfd.readouterr().out
    assert "Traceback" in out
    assert "RuntimeError" in out


def test_approve_end_to_end_approves_and_executes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``/approve`` end-to-end: creates, approves, and executes a blueprint."""
    _isolate_blueprint_store(monkeypatch, tmp_path)
    _authorize_chat(monkeypatch)

    bridge = _make_bridge()
    bridge.planner = MetaPlanner()

    # Create a blueprint with only human tasks (no autonomous AI tasks) so
    # execute_blueprint returns success without running the orchestrator.
    text = (
        "Please review the design document and send the stakeholder email."
    )
    blueprint = bridge.planner.analyze_discussion(text)
    assert not blueprint.approved

    # Mock run_studio_goal to avoid real work (no autonomous AI tasks means it
    # won't be called anyway, but be safe).
    from core import studio_orchestrator

    monkeypatch.setattr(studio_orchestrator, "run_studio_goal", lambda *a, **k: {"status": "success"})

    bridge._handle_approve({"chat_id": ALLOWED_CHAT_ID, "message_id": 10})

    # The /handle_approve starts execution in a background thread so that
    # /status stays responsive. Wait for the final summary message.
    import time
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if len(bridge._client.sent) >= 3:
            break
        time.sleep(0.1)

    # Three replies: approving, approved+executing, final result.
    assert len(bridge._client.sent) >= 3, f"Expected 3+ messages, got {len(bridge._client.sent)}"

    sent1 = bridge._client.sent[0]
    assert sent1["chat_id"] == ALLOWED_CHAT_ID
    assert "Approving blueprint" in sent1["text"]

    sent2 = bridge._client.sent[1]
    assert sent2["chat_id"] == ALLOWED_CHAT_ID
    assert "approved" in sent2["text"]
    assert "Executing pipeline" in sent2["text"]

    sent3 = bridge._client.sent[2]
    assert sent3["chat_id"] == ALLOWED_CHAT_ID
    assert "success" in sent3["text"]
    assert blueprint.plan_id in sent3["text"]

    # Blueprint on disk must now be marked approved.
    stored = json.loads(
        (tmp_path / "outputs" / "active_blueprint.json").read_text(encoding="utf-8")
    )
    assert stored["approved"] is True


def test_execute_blueprint_requires_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``execute_blueprint`` on an unapproved blueprint raises PermissionError."""
    _isolate_blueprint_store(monkeypatch, tmp_path)
    _authorize_chat(monkeypatch)

    bridge = _make_bridge()
    bridge.planner = MetaPlanner()

    text = "Write a quick script to deploy the app."
    blueprint = bridge.planner.analyze_discussion(text)
    assert not blueprint.approved

    # Calling execute_blueprint directly on an unapproved blueprint must raise.
    with pytest.raises(PermissionError, match="not approved"):
        bridge.planner.execute_blueprint(blueprint)


_REQUEST = httpx.Request("GET", "http://telegram.example.org/getUpdates")


def _response(payload: dict) -> httpx.Response:
    """Build an httpx response whose ``raise_for_status()`` is a safe no-op on 200."""
    return httpx.Response(200, json=payload, request=_REQUEST)


class _OffsetCapturingClient:
    """Fake httpx.Client that records every getUpdates ``offset`` parameter."""

    def __init__(self, first_batch: list[dict]) -> None:
        self.first_batch = list(first_batch)
        self.offsets: list[object] = []
        self.calls = 0

    def get(self, url: str, params: dict | None = None, **kwargs: object) -> httpx.Response:
        self.calls += 1
        self.offsets.append(params.get("offset") if params else None)
        if self.calls == 1:
            return _response({"ok": True, "result": self.first_batch})
        return _response({"ok": True, "result": []})

    def post(self, url: str, data: dict | None = None, **kwargs: object) -> httpx.Response:
        return _response({"ok": True})

    def close(self) -> None:
        return None


def test_process_once_offset_does_not_skip_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """getUpdates offset must resume right after the last processed update_id.

    Polling with ``offset = last_processed_id + 1`` must not skip an update_id.
    The bridge currently stores ``current_id + 1`` as ``_last_update_id`` and then
    adds another ``+ 1`` when building the offset, skipping one update per cycle.
    """
    _authorize_chat(monkeypatch)

    batch = [
        {"update_id": 5, "message": {"message_id": 1, "chat": {"id": ALLOWED_CHAT_ID}, "text": "hi"}},
        {"update_id": 6, "message": {"message_id": 2, "chat": {"id": ALLOWED_CHAT_ID}, "text": "hi"}},
        {"update_id": 7, "message": {"message_id": 3, "chat": {"id": ALLOWED_CHAT_ID}, "text": "hi"}},
    ]
    client = _OffsetCapturingClient(batch)

    bridge = _make_bridge()
    bridge._client = client
    # Plain messages are handled, but no blueprint store is needed; use a dummy
    # planner so analyze_discussion does not touch the real outputs dir.
    bridge.planner = MetaPlanner()

    bridge.process_once()  # processes update_ids 5, 6, 7
    bridge.process_once()  # next poll must resume at update_id 8

    # First poll starts at offset 1 (nothing processed yet).
    assert client.offsets[0] == 1
    # After processing 5, 6, 7 the next offset must be 8 (7 + 1), never 9.
    assert client.offsets[1] == 8, f"expected next offset 8, got {client.offsets[1]!r}"
    assert bridge._last_update_id == 7
