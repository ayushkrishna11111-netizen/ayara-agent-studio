"""Telegram long-polling bridge for Ayara Agent Studio (Stage 2).

Lightweight httpx-based getUpdates polling using TELEGRAM_BOT_TOKEN and
TELEGRAM_ALLOWED_CHAT_ID. Zero public webhooks/ports. Security lock:
immediately ignore/reject any message where chat.id != int(TELEGRAM_ALLOWED_CHAT_ID).

Plain-English messages call MetaPlanner.analyze_discussion(text) and reply
with a formatted summary of Priorities, AI Tasks, Human Tasks, and Bottlenecks.
/approve calls MetaPlanner.approve_blueprint() and execute_blueprint().
/status and /qa report live checkpoint status and run LiveQAUpgrader.run_all_scenarios().
"""

from __future__ import annotations

import os
import re
import threading
import time
import traceback
from typing import Any, Dict

import httpx

from core.meta_planner import MetaPlanner
from core.live_qa_upgrader import LiveQAUpgrader

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_ALLOWED_CHAT_ID = os.getenv("TELEGRAM_ALLOWED_CHAT_ID", "0")

# ``TELEGRAM_ALLOWED_CHAT_ID`` accepts a comma-separated list of integer chat
# IDs (e.g. ``7702418243,123456789``). A single ID keeps working as before.
# Order is preserved; the first configured ID is used as the legacy alias.
_TELEGRAM_ALLOWED_CHAT_ID_LIST: list[int] = []
for _part in TELEGRAM_ALLOWED_CHAT_ID.replace(" ", "").split(","):
    _part = _part.strip()
    if not _part:
        continue
    try:
        _value = int(_part)
    except (ValueError, TypeError):
        continue
    if _value not in _TELEGRAM_ALLOWED_CHAT_ID_LIST:
        _TELEGRAM_ALLOWED_CHAT_ID_LIST.append(_value)

_TELEGRAM_ALLOWED_CHAT_IDS: set[int] = set(_TELEGRAM_ALLOWED_CHAT_ID_LIST)

# Backward-compatible alias: the first allowed chat ID (0 if none configured).
TELEGRAM_ALLOWED_CHAT_ID_INT = _TELEGRAM_ALLOWED_CHAT_ID_LIST[0] if _TELEGRAM_ALLOWED_CHAT_ID_LIST else 0

BASE_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

POLL_INTERVAL = 1.0
GET_UPDATES_TIMEOUT = 30


class TelegramBridge:
    """Zero-webhook Telegram long-polling bridge."""

    def __init__(self) -> None:
        self.planner = MetaPlanner()
        self.qa_upgrader = LiveQAUpgrader()
        self._last_update_id: int = 0
        self._client = httpx.Client(timeout=GET_UPDATES_TIMEOUT)
        # Serializes access to ``self._client`` so the background approval
        # execution thread and the polling loop never send concurrently.
        self._client_lock = threading.Lock()

    def _get_updates(self, offset: int | None = None) -> Dict[str, Any]:
        """Fetch updates from Telegram getUpdates API."""
        params: Dict[str, Any] = {
            "offset": offset,
            "timeout": GET_UPDATES_TIMEOUT,
        }
        resp = self._client.get(f"{BASE_URL}/getUpdates", params=params)
        resp.raise_for_status()
        return resp.json()

    def _extract_message(self, update: Dict[str, Any]) -> Dict[str, Any] | None:
        """Extract message fields from a Telegram update dict."""
        if not update.get("message"):
            return None
        msg = update["message"]
        return {
            "message_id": msg.get("message_id"),
            "chat_id": msg.get("chat", {}).get("id"),
            "from_id": msg.get("from", {}).get("id"),
            "text": msg.get("text", ""),
            "date": msg.get("date", 0),
        }

    def _is_authorized(self, chat_id: int) -> bool:
        """Check if the chat ID is in the allowed set."""
        return chat_id in _TELEGRAM_ALLOWED_CHAT_IDS

    def _format_blueprint_summary(self, blueprint: Any) -> str:
        """Format a blueprint summary for Telegram reply."""
        priorities = blueprint.priorities or []
        ai_tasks = blueprint.autonomous_ai_tasks or []
        human_tasks = blueprint.humanized_tasks or []
        bottlenecks = blueprint.bottlenecks_and_solutions or []

        lines: list[str] = []
        lines.append(f"*Priorities* ({len(priorities)})")
        for p in priorities[:5]:
            lines.append(f"• {p[:80]}")
        if len(priorities) > 5:
            lines.append(f"· +{len(priorities) - 5} more")

        lines.append("")
        lines.append(f"*AI Tasks* ({len(ai_tasks)})")
        for t in ai_tasks[:5]:
            lines.append(f"• {t.title[:80]}")
        if len(ai_tasks) > 5:
            lines.append(f"· +{len(ai_tasks) - 5} more")

        lines.append("")
        lines.append(f"*Human Tasks* ({len(human_tasks)})")
        for t in human_tasks[:5]:
            lines.append(f"• {t.title[:80]}")
        if len(human_tasks) > 5:
            lines.append(f"· +{len(human_tasks) - 5} more")

        lines.append("")
        lines.append(f"*Bottlenecks* ({len(bottlenecks)})")
        for b in bottlenecks[:5]:
            lines.append(f"• {b.bottleneck[:80]}")
        if len(bottlenecks) > 5:
            lines.append(f"· +{len(bottlenecks) - 5} more")

        lines.append("")
        lines.append(f"*Blueprint ID*: {blueprint.plan_id}")
        lines.append(f"*Approved*: {'Yes' if blueprint.approved else 'No'}")

        return "\n".join(lines)

    def _reply_text(self, chat_id: int, text: str, reply_to_message_id: int | None = None) -> None:
        """Send a text message back to the Telegram chat.

        Safe to call from any thread: access to the shared HTTP client is
        serialized with :attr:`_client_lock` so the background approval
        execution thread and the polling loop never send concurrently.
        """
        params: Dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "Markdown",
        }
        if reply_to_message_id is not None:
            params["reply_to_message_id"] = reply_to_message_id

        with self._client_lock:
            self._client.post(f"{BASE_URL}/sendMessage", data=params)

    def _handle_plain_message(self, msg: Dict[str, Any]) -> None:
        """Handle a plain-English message via MetaPlanner."""
        text = msg.get("text", "").strip()
        if not text:
            return

        chat_id = msg["chat_id"]
        message_id = msg.get("message_id")

        try:
            print("Creating blueprint...", flush=True)
            blueprint = self.planner.analyze_discussion(text)
            print(f"Saved blueprint {blueprint.plan_id}", flush=True)
            summary = self._format_blueprint_summary(blueprint)
        except Exception as exc:
            print(traceback.format_exc(), flush=True)
            summary = f"❌ Error: {exc}"

        try:
            self._reply_text(chat_id, summary, message_id)
        except Exception as reply_exc:
            print(f"❌ Failed to send Telegram reply: {reply_exc}", flush=True)

    def _handle_approve(self, msg: Dict[str, Any]) -> None:
        """Handle /approve command - approve and execute blueprint.

        Approval is persisted synchronously, but the (potentially long)
        pipeline execution runs in a background thread so that /status and
        other commands stay responsive while it runs. A final completion
        summary is always sent to Telegram once execution finishes.
        """
        chat_id = msg["chat_id"]
        message_id = msg.get("message_id")

        if not self._is_authorized(chat_id):
            return

        try:
            blueprint = self.planner.load_active_blueprint()
        except Exception as exc:
            print(traceback.format_exc(), flush=True)
            self._reply_text(chat_id, f"❌ {exc}", message_id)
            return

        if blueprint is None:
            self._reply_text(chat_id, "No active checkpoint to approve.", message_id)
            return

        self._reply_text(
            chat_id, f"🔄 Approving blueprint `{blueprint.plan_id}`...", message_id
        )

        try:
            blueprint = self.planner.approve_blueprint(blueprint.plan_id)
        except Exception as exc:
            print(traceback.format_exc(), flush=True)
            self._reply_text(chat_id, f"❌ Approval failed: {exc}", message_id)
            return

        self._reply_text(
            chat_id,
            f"✅ Blueprint `{blueprint.plan_id}` approved. Executing pipeline in background...",
            message_id,
        )

        # Run the potentially long execution off the polling loop so /status
        # keeps responding. The thread always sends a final completion summary.
        thread = threading.Thread(
            target=self._run_approve_in_background,
            args=(chat_id, message_id, blueprint),
            daemon=True,
            name=f"approve-{blueprint.plan_id[:8]}",
        )
        thread.start()

    def _run_approve_in_background(
        self, chat_id: int, message_id: int | None, blueprint: Any
    ) -> None:
        """Execute an approved blueprint and send a final Telegram summary.

        Runs on a background thread. The final summary always includes
        ``status``, ``repo``, ``branch``, ``completed_steps`` and any
        ``last_error``.
        """
        # Execute the pipeline (may be long-running / LLM-backed).
        try:
            result = self.planner.execute_blueprint(blueprint)
        except Exception as exc:  # noqa: BLE001
            print(traceback.format_exc(), flush=True)
            result = {"status": "failed", "error": str(exc), "results": []}

        status = result.get("status", "unknown")
        last_error = result.get("error")
        task_results = result.get("results", [])

        # Pull repo / branch / completed_steps from the live checkpoint.
        repo = "."
        branch = ""
        completed_steps: list[str] = []
        try:
            from core.studio_checkpoint import StudioCheckpoint

            cp = StudioCheckpoint.load()
            if cp is not None:
                repo = cp.repo
                branch = cp.branch
                completed_steps = list(cp.completed_steps)
                if cp.last_error:
                    last_error = cp.last_error
        except Exception:  # noqa: BLE001
            pass

        lines: list[str] = []
        lines.append(f"*Blueprint*: `{blueprint.plan_id}`")
        lines.append(f"*Status*: {status}")
        lines.append(f"*Repo*: {repo}")
        lines.append(f"*Branch*: {branch or '—'}")
        lines.append(f"*Completed steps*: {len(completed_steps)}")
        for step in completed_steps[:10]:
            lines.append(f"  • {step}")
        if last_error:
            lines.append(f"*Last error*: {last_error}")
        lines.append("")
        lines.append("*Tasks:*")
        if task_results:
            for tr in task_results:
                lines.append(
                    f"• Task {tr.get('task', '?')}: {tr.get('title', 'unknown')}"
                )
                if "qa" in tr:
                    for q in tr["qa"]:
                        lines.append(
                            f"  QA {q.get('name', '?')}: {q.get('status', '?')}"
                        )
        else:
            lines.append("  (none)")

        summary = "\n".join(lines)
        try:
            self._reply_text(chat_id, summary, message_id)
        except Exception as reply_exc:  # noqa: BLE001
            print(f"❌ Failed to send Telegram completion summary: {reply_exc}", flush=True)

    def _handle_status(self, msg: Dict[str, Any]) -> None:
        """Handle /status command - report live checkpoint status."""
        chat_id = msg["chat_id"]
        message_id = msg.get("message_id")

        if not self._is_authorized(chat_id):
            return

        from core.studio_checkpoint import StudioCheckpoint

        cp = StudioCheckpoint.load()
        if cp is None:
            self._reply_text(chat_id, "📋 No active checkpoint found.", message_id)
            return

        summary = (
            f"*Goal*: {cp.goal}\n"
            f"*Status*: {cp.status}\n"
            f"*Steps*: {len(cp.completed_steps)} completed\n"
            f"*Artifacts*: {len(cp.artifacts)} recorded\n"
            f"*Last Error*: {cp.last_error or 'None'}"
        )
        self._reply_text(chat_id, summary, message_id)

    def _handle_qa(self, msg: Dict[str, Any]) -> None:
        """Handle /qa command - run live QA scenarios."""
        chat_id = msg["chat_id"]
        message_id = msg.get("message_id")

        if not self._is_authorized(chat_id):
            return

        self._reply_text(chat_id, "🔄 Running live QA scenarios...", message_id)

        try:
            results = self.qa_upgrader.run_all_scenarios()
            lines: list[str] = []
            lines.append(f"📊 Live QA Scenario Results ({len(results)} scenarios):")
            for r in results:
                status_emoji = "✅" if r.status == "passed" else "❌"
                lines.append(
                    f"{status_emoji} {r.name}: {r.status}"
                    f"{f' - {r.summary}' if r.summary else ''}"
                )
            result_text = "\n".join(lines)

            if any(r.status == "failed" for r in results):
                self._reply_text(chat_id, f"⚠️ {result_text}", message_id)
            else:
                self._reply_text(chat_id, f"✅ {result_text}", message_id)
        except Exception as exc:
            self._reply_text(chat_id, f"❌ QA error: {exc}", message_id)

    def process_once(self) -> None:
        """Process a single poll iteration."""
        try:
            data = self._get_updates(offset=self._last_update_id + 1)
        except httpx.HTTPError:
            return

        updates = data.get("result", [])
        if not updates:
            return

        for update in updates:
            current_id = update.get("update_id", 0)
            # Track the last *processed* update_id so the next poll's
            # ``offset = _last_update_id + 1`` resumes right after it without
            # skipping an update_id (off-by-one: storing ``current_id + 1`` here
            # and then adding another ``+ 1`` when building the offset skipped
            # exactly one update per poll cycle).
            self._last_update_id = max(self._last_update_id, current_id)

            msg = self._extract_message(update)
            if msg is None:
                continue

            if not self._is_authorized(msg["chat_id"]):
                continue

            text = msg.get("text", "").strip()
            print(f"📨 Update: chat_id={msg['chat_id']}, text={text!r}", flush=True)

            if text == "/approve":
                self._handle_approve(msg)
            elif text == "/status":
                self._handle_status(msg)
            elif text == "/qa":
                self._handle_qa(msg)
            elif text.startswith("/"):
                pass
            else:
                self._handle_plain_message(msg)

    def start_polling(self, poll_interval: float = POLL_INTERVAL) -> None:
        """Start the long-polling loop."""
        try:
            self._reply_text(
                TELEGRAM_ALLOWED_CHAT_ID_INT,
                "🤖 Telegram bridge online. Send plain-English messages, /approve, /status, or /qa.",
            )
        except Exception:
            pass

        while True:
            try:
                self.process_once()
            except KeyboardInterrupt:
                break
            except Exception:
                pass
            time.sleep(poll_interval)

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()


def main() -> None:
    """Entry point for the Telegram bridge script."""
    bridge = TelegramBridge()
    try:
        bridge.start_polling()
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
