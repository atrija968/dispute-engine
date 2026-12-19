"""Telegram Bot API integration (sole notification & quick-approval channel)
and shared idempotent `resume()` orchestration used by BOTH Telegram and Gradio.

No other notification channels (email, Slack, SMS) are permitted.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional

import httpx

from app.persistence import audit_log, dispute_store
from app.state import HumanAction

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"

# Callback injected by graph.py to avoid circular imports while keeping resume() central
_graph_resume_handler: Optional[Callable[[str, HumanAction, str, str, Optional[str]], Dict[str, Any]]] = None


def register_graph_resume_handler(
    handler: Callable[[str, HumanAction, str, str, Optional[str]], Dict[str, Any]],
) -> None:
    """Register the compiled LangGraph resume executor."""
    global _graph_resume_handler
    _graph_resume_handler = handler


class TelegramNotifier:
    """Thin async/sync Telegram Bot API client for HITL approvals and alerts."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        supervisor_chat_id: Optional[str] = None,
    ) -> None:
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        self.supervisor_chat_id = (
            supervisor_chat_id or os.getenv("TELEGRAM_SUPERVISOR_CHAT_ID") or self.chat_id
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def _post(self, method: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_configured:
            logger.info("Telegram not configured; logging outbound %s locally: %s", method, payload)
            return {"ok": True, "simulated": True, "method": method, "payload": payload}

        url = f"{TELEGRAM_API_BASE}/bot{self.bot_token}/{method}"
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            logger.error("Telegram API call '%s' failed: %s", method, exc)
            return {"ok": False, "error": str(exc)}

    def send_approval_request(
        self,
        dispute_id: str,
        amount_usd: float,
        currency: str,
        proposed_verdict: str,
        confidence: float,
        evidence_summary: str,
        reason: str,
    ) -> Dict[str, Any]:
        """Send structured HITL approval request with inline Approve / Reject / Escalate buttons."""
        text = (
            f"<b>Payment Dispute Approval Required</b>\n"
            f"<b>Dispute ID:</b> <code>{dispute_id}</code>\n"
            f"<b>Financial Impact:</b> ${amount_usd:.2f} {currency}\n"
            f"<b>Proposed Verdict:</b> <code>{proposed_verdict}</code> (confidence: {confidence:.2f})\n"
            f"<b>Escalation Trigger:</b> {reason}\n"
            f"<b>Evidence Summary:</b> {evidence_summary[:500]}"
        )
        inline_keyboard = {
            "inline_keyboard": [
                [
                    {"text": "Approve", "callback_data": f"hitl:{dispute_id}:APPROVE"},
                    {"text": "Reject", "callback_data": f"hitl:{dispute_id}:REJECT"},
                    {"text": "Escalate", "callback_data": f"hitl:{dispute_id}:ESCALATE"},
                ]
            ]
        }
        return self._post(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "HTML",
                "reply_markup": inline_keyboard,
            },
        )

    def send_final_resolution(
        self,
        dispute_id: str,
        status: str,
        verdict: str,
        amount_usd: float,
        summary: str,
    ) -> Dict[str, Any]:
        """Send terminal dispute outcome to Telegram."""
        text = (
            f"<b>Dispute Terminal Update</b>\n"
            f"<b>Dispute ID:</b> <code>{dispute_id}</code>\n"
            f"<b>Terminal Status:</b> <code>{status}</code>\n"
            f"<b>Verdict:</b> <code>{verdict}</code> | <b>Amount:</b> ${amount_usd:.2f}\n"
            f"<b>Details:</b> {summary[:500]}"
        )
        return self._post(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "HTML",
            },
        )

    def send_supervisor_alert(self, title: str, details: str) -> Dict[str, Any]:
        """Alert supervisor on Stale_Escalation timeout or Financial Circuit Breaker trip."""
        text = f"<b>SUPERVISOR ALERT: {title}</b>\n{details[:1000]}"
        return self._post(
            "sendMessage",
            {
                "chat_id": self.supervisor_chat_id,
                "text": text,
                "parse_mode": "HTML",
            },
        )

    def answer_callback_query(self, callback_query_id: str, text: str) -> Dict[str, Any]:
        return self._post(
            "answerCallbackQuery",
            {"callback_query_id": callback_query_id, "text": text, "show_alert": False},
        )


telegram_notifier = TelegramNotifier()


def parse_telegram_callback(update: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Parse Telegram inline button callback_query payload (`hitl:<dispute_id>:<action>`)."""
    cb = update.get("callback_query")
    if not cb:
        return None
    data = cb.get("data", "")
    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "hitl":
        return None
    _, dispute_id, action = parts
    sender = cb.get("from", {})
    actor = sender.get("username") or str(sender.get("id", "telegram_user"))
    return {
        "callback_query_id": str(cb.get("id", "")),
        "dispute_id": dispute_id,
        "action": action.upper(),
        "actor": f"telegram:@{actor}",
    }


def resume(
    dispute_id: str,
    action: str | HumanAction,
    actor: str,
    channel: str = "gradio",
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Shared idempotent resume entrypoint for BOTH Telegram callbacks and Gradio HITL buttons.

    Guarantees that a paused LangGraph thread advances **exactly once** even if a reviewer
    clicks Approve in Telegram and another reviewer simultaneously clicks Approve in Gradio.
    """
    normalized_action = (
        action if isinstance(action, HumanAction) else HumanAction(str(action).upper())
    )

    claimed, existing = dispute_store.try_claim_resume(
        dispute_id=dispute_id,
        action=normalized_action.value,
        actor=actor,
        channel=channel,
    )
    if not claimed:
        audit_log.append(
            dispute_id=dispute_id,
            event_type="HUMAN_ACTION",
            actor=actor,
            node="Human_Approval_Gate",
            details={
                "status": "IDEMPOTENT_DUPLICATE_IGNORED",
                "attempted_action": normalized_action.value,
                "channel": channel,
                "previous_claim": existing,
            },
        )
        return {
            "dispute_id": dispute_id,
            "resumed": False,
            "idempotent_skip": True,
            "message": "Dispute was already resumed or reached a terminal state.",
            "previous": existing,
        }

    if _graph_resume_handler is None:
        dispute_store.release_resume_claim(dispute_id)
        raise RuntimeError("Graph resume handler is not registered.")

    try:
        result = _graph_resume_handler(dispute_id, normalized_action, actor, channel, notes)
        return {
            "dispute_id": dispute_id,
            "resumed": True,
            "idempotent_skip": False,
            "action": normalized_action.value,
            "actor": actor,
            "channel": channel,
            "final_status": result.get("status"),
            "state": result,
        }
    except Exception:
        dispute_store.release_resume_claim(dispute_id)
        raise


def handle_telegram_webhook(update: Dict[str, Any]) -> Dict[str, Any]:
    """Process an inbound Telegram webhook update and resume the paused LangGraph thread."""
    parsed = parse_telegram_callback(update)
    if not parsed:
        return {"ok": True, "ignored": True}

    result = resume(
        dispute_id=parsed["dispute_id"],
        action=parsed["action"],
        actor=parsed["actor"],
        channel="telegram",
        notes="Quick-approval via Telegram inline keyboard",
    )

    ack_text = (
        f"Recorded {parsed['action']} for {parsed['dispute_id']}."
        if result.get("resumed")
        else f"Already processed: {parsed['dispute_id']}."
    )
    if parsed.get("callback_query_id"):
        telegram_notifier.answer_callback_query(parsed["callback_query_id"], ack_text)

    return {"ok": True, "result": result}
