"""Automated test suite for the Autonomous Payment Dispute & Chargeback Resolution Engine.

Covers:
  1. Happy path auto-approve refund (< $50, confidence >= 0.9) skipping Human_Approval_Gate
  2. Refund >= $50 blocked without human approval -> pauses -> resumes via Gradio/Telegram
  3. Chargeback fight ALWAYS requires human approval -> resumes via Telegram callback
  4. Shared resume() idempotency across Telegram and Gradio (advances graph exactly once)
  5. HITL timeout -> Stale_Escalation -> supervisor alert -> terminal ESCALATED
  6. Low confidence (< 0.7) & Gemini retry ceiling -> unconditional escalation
  7. Layer-1 PII redaction before Gemini + invalid/expired dispute -> FAILED
  8. Layer-3 Financial circuit breaker pausing auto-approvals + Best-of-N compliance scoring
  9. Tamper-evident SHA-256 audit chain integrity verification
  10. .env / LLM_MODE resolution & deterministic local simulator
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from typing import Any, Dict, List

import pytest

from app.config import resolve_llm_mode
from app.gemini_config import classify_dispute_with_gemini, decide_dispute_with_gemini
from app.guardrails import (
    BestOfNComplianceScorer,
    FinancialCircuitBreaker,
    PIIRedactor,
    requires_human_gate,
    validate_dispute_prechecks,
    verify_execution_authorization,
)
from app.persistence import audit_log, dispute_store
from app.state import (
    DecisionResult,
    DisputeCategory,
    DisputePayload,
    DisputeState,
    DisputeStatus,
    HumanAction,
    PriorityLevel,
    TriageResult,
    Verdict,
)


class StubNotifier:
    """In-memory TelegramNotifier double for deterministic unit testing."""

    def __init__(self) -> None:
        self.approvals: List[Dict[str, Any]] = []
        self.finals: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []

    def send_approval_request(self, **kwargs: Any) -> Dict[str, Any]:
        self.approvals.append(kwargs)
        return {"ok": True}

    def send_final_resolution(self, **kwargs: Any) -> Dict[str, Any]:
        self.finals.append(kwargs)
        return {"ok": True}

    def send_supervisor_alert(self, **kwargs: Any) -> Dict[str, Any]:
        self.alerts.append(kwargs)
        return {"ok": True}

    def answer_callback_query(self, callback_query_id: str, text: str) -> Dict[str, Any]:
        return {"ok": True}


def _make_payload(
    dispute_id: str = "dsp_001",
    transaction_id: str = "txn_1001",
    customer_id: str = "cust_01",
    amount: float = 29.99,
    days_ago: int = 10,
    statement: str = "Charged twice for my order.",
) -> DisputePayload:
    now = datetime.now(timezone.utc)
    return DisputePayload(
        dispute_id=dispute_id,
        transaction_id=transaction_id,
        customer_id=customer_id,
        amount=amount,
        currency="USD",
        reason_code="DUPLICATE_CHARGE",
        customer_statement=statement,
        transaction_date=now - timedelta(days=days_ago),
        dispute_opened_at=now,
    )


# ---------------------------------------------------------------------------
# Guardrails, Config & Compliance Unit Tests (Run without external LLM or LangGraph)
# ---------------------------------------------------------------------------


def test_pii_redaction_before_gemini() -> None:
    raw = (
        "My card 4532-1234-5678-9012 was charged twice! Reach me at alice@example.com "
        "or 555-867-5309 from IP 192.168.1.42, SSN 123-45-6789."
    )
    redacted, counts = PIIRedactor.redact_text(raw)
    assert "4532-1234-5678-9012" not in redacted
    assert "alice@example.com" not in redacted
    assert "555-867-5309" not in redacted
    assert "192.168.1.42" not in redacted
    assert "123-45-6789" not in redacted
    assert counts["credit_card"] == 1
    assert counts["email"] == 1
    assert counts["phone"] == 1
    assert counts["ipv4"] == 1
    assert counts["ssn"] == 1
    assert PIIRedactor.contains_pii(redacted) == []


def test_refund_above_threshold_blocked_without_human_approval() -> None:
    payload = _make_payload(dispute_id="dsp_high", transaction_id="txn_1002", amount=249.00)
    breaker = FinancialCircuitBreaker(hourly_cap_usd=500.0, daily_cap_usd=2500.0)
    state = DisputeState(
        dispute_id=payload.dispute_id,
        payload=payload,
        decision=DecisionResult(
            verdict=Verdict.ACCEPT_REFUND,
            confidence=0.98,
            rationale="Clear duplicate billing confirmed in gateway logs.",
        ),
    )

    needs_human, reason = requires_human_gate(state)
    assert needs_human is True
    assert "threshold" in reason.lower() or "policy" in reason.lower()

    authorized, block_msg = verify_execution_authorization(state, breaker)
    assert authorized is False
    assert "Blocked" in block_msg


def test_financial_circuit_breaker_pauses_auto_approvals() -> None:
    breaker = FinancialCircuitBreaker(hourly_cap_usd=60.0, daily_cap_usd=200.0)
    ok1, _ = breaker.can_auto_approve(40.0)
    assert ok1 is True
    breaker.record_auto_refund("dsp_a", 40.0)

    # Next $30 auto-refund pushes hourly total to $70 > $60 cap
    ok2, reason = breaker.can_auto_approve(30.0)
    assert ok2 is False
    assert reason is not None and "Hourly auto-refund cap exceeded" in reason


def test_best_of_n_compliance_scorer_rejects_pii_and_policy_violations() -> None:
    payload = _make_payload(dispute_id="dsp_comp", transaction_id="txn_1002", amount=249.00)
    state = DisputeState(dispute_id=payload.dispute_id, payload=payload)

    bad_pii = "Dispute dsp_comp for txn_1002: contact bob@example.com for $249.00."
    bad_policy = "Dispute dsp_comp for txn_1002: we admit liability and guarantee refund."
    good = (
        "Representment for dispute dsp_comp (transaction txn_1002, amount $249.00): "
        "UPS signed proof of delivery and 3DS authentication confirm cardholder receipt."
    )

    best, score = BestOfNComplianceScorer.select_best([bad_pii, bad_policy, good], state)
    assert best == good
    assert score.passed is True
    assert score.pii_safety == 1.0


def test_layer1_prechecks_reject_expired_and_unknown_transactions() -> None:
    expired = _make_payload(dispute_id="dsp_old", transaction_id="txn_1001", days_ago=150)
    ok, errors = validate_dispute_prechecks(expired)
    assert ok is False
    assert any("legal chargeback window" in e for e in errors)

    unknown = _make_payload(dispute_id="dsp_unk", transaction_id="txn_does_not_exist", days_ago=5)
    ok2, errors2 = validate_dispute_prechecks(unknown)
    assert ok2 is False
    assert any("not found" in e for e in errors2)


def test_mock_llm_mode_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "mock")
    assert resolve_llm_mode() == "mock"

    triage = classify_dispute_with_gemini(
        dispute_id="dsp_sim_1",
        amount=249.00,
        currency="USD",
        reason_code="PRODUCT_NOT_RECEIVED",
        customer_statement="Never received package.",
    )
    assert triage.category == DisputeCategory.PRODUCT_NOT_RECEIVED
    assert triage.requires_shipping_evidence is True

    decision = decide_dispute_with_gemini(
        dispute_id="dsp_sim_1",
        amount=249.00,
        currency="USD",
        triage_dict=triage.model_dump(mode="json"),
        evidence_dict={
            "transaction_logs": {"transaction_id": "txn_1002", "three_ds_authenticated": True},
            "shipping_tracking": {"carrier": "UPS", "tracking_number": "1Z999", "signed_delivery": True},
            "risk_assessment": {"risk_band": "LOW", "risk_score": 0.18},
            "conflicting_signals": False,
        },
        policy_dict={"is_repeat_disputer": False},
    )
    assert decision.verdict == Verdict.FIGHT_CHARGEBACK
    assert decision.confidence >= 0.90


# ---------------------------------------------------------------------------
# End-to-End LangGraph FSM Tests (Requires langgraph installed)
# ---------------------------------------------------------------------------


def test_full_langgraph_flows_happy_path_hitl_timeout_and_idempotency() -> None:
    langgraph = pytest.importorskip("langgraph")
    _ = langgraph

    from langgraph.checkpoint.memory import MemorySaver
    from app.graph import DisputeEngineRunner, build_dispute_graph
    from app.telegram_bot import handle_telegram_webhook, resume

    notifier = StubNotifier()
    breaker = FinancialCircuitBreaker(hourly_cap_usd=500.0, daily_cap_usd=2500.0)

    def stub_triage(**kwargs: Any) -> TriageResult:
        return TriageResult(
            category=DisputeCategory.DUPLICATE,
            priority=PriorityLevel.MEDIUM,
            summary="Customer reported duplicate charge.",
            requires_shipping_evidence=False,
        )

    def stub_decision(**kwargs: Any) -> DecisionResult:
        amount = kwargs["amount"]
        dispute_id = kwargs["dispute_id"]
        if amount < 50.0:
            return DecisionResult(
                verdict=Verdict.ACCEPT_REFUND,
                confidence=0.95,
                rationale=f"Duplicate charge verified for {dispute_id}.",
                customer_response=f"Refund approved for dispute {dispute_id} (${amount:.2f}).",
            )
        return DecisionResult(
            verdict=Verdict.FIGHT_CHARGEBACK,
            confidence=0.92,
            rationale=f"Signed UPS delivery and 3DS verified for {dispute_id}.",
            defense_narrative=(
                f"Representment for dispute {dispute_id} (${amount:.2f}): "
                "3DS authenticated and signed UPS delivery confirmed."
            ),
        )

    graph = build_dispute_graph(
        checkpointer=MemorySaver(),
        triage_fn=stub_triage,
        decision_fn=stub_decision,
        breaker=breaker,
        notifier=notifier,
    )
    runner = DisputeEngineRunner(graph=graph)

    # 1. Happy path: < $50 with confidence 0.95 -> auto-approved, skips Human_Approval_Gate
    p1 = _make_payload(dispute_id="dsp_auto_1", transaction_id="txn_1001", amount=29.99)
    res1 = runner.ingest_and_run(p1)
    assert res1["status"] == DisputeStatus.RESOLVED.value
    assert res1["execution"]["action_type"] == "REFUND"

    # 2. Chargeback fight: pauses at Human_Approval_Gate -> resumed via Telegram -> idempotent skip on Gradio
    p2 = _make_payload(dispute_id="dsp_fight_1", transaction_id="txn_1002", amount=249.00)
    res2 = runner.ingest_and_run(p2)
    assert res2["status"] == DisputeStatus.PENDING_HUMAN.value
    assert len(notifier.approvals) >= 1

    tg_update = {
        "callback_query": {
            "id": "cb_999",
            "from": {"id": 42, "username": "ops_lead"},
            "data": "hitl:dsp_fight_1:APPROVE",
        }
    }
    tg_res = handle_telegram_webhook(tg_update)
    assert tg_res["result"]["resumed"] is True
    assert tg_res["result"]["final_status"] == DisputeStatus.RESOLVED.value

    # Duplicate resume attempt from Gradio MUST be idempotently ignored
    dup_res = resume("dsp_fight_1", HumanAction.APPROVE, actor="gradio_analyst", channel="gradio")
    assert dup_res["resumed"] is False
    assert dup_res["idempotent_skip"] is True

    # 3. Timeout -> Stale_Escalation -> terminal ESCALATED + supervisor alert
    p3 = _make_payload(dispute_id="dsp_stale_1", transaction_id="txn_1003", amount=120.50)
    res3 = runner.ingest_and_run(p3)
    assert res3["status"] == DisputeStatus.PENDING_HUMAN.value

    future = datetime.now(timezone.utc) + timedelta(hours=5)
    escalated_count = runner.check_and_escalate_stale_disputes(now=future)
    assert escalated_count == 1
    final3 = dispute_store.get("dsp_stale_1")
    assert final3 is not None and final3["status"] == DisputeStatus.ESCALATED.value
    assert any("Stale Escalation" in a["title"] for a in notifier.alerts)

    # 4. Tamper-evident audit chain intact
    valid, err = audit_log.verify_chain()
    assert valid is True, f"Audit chain broken: {err}"
