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
