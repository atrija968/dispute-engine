"""FastAPI routes for dispute ingestion, human review, idempotent HITL resume, audit,
guardrail controls, and Telegram webhooks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.config import get_gemini_model, resolve_llm_mode
from app.graph import get_runner
from app.guardrails import circuit_breaker
from app.persistence import audit_log, dispute_store, get_storage_backend_name
from app.state import DisputePayload, HumanAction
from app.telegram_bot import handle_telegram_webhook, resume, telegram_notifier

router = APIRouter()


class HumanDecisionRequest(BaseModel):
    actor: str = Field(default="analyst_ui", min_length=1, max_length=100)
    notes: Optional[str] = Field(default=None, max_length=1000)


class CircuitBreakerTripRequest(BaseModel):
    reason: str = Field(
        default="Manual circuit breaker trip from UI for testing",
        min_length=3,
        max_length=500,
    )
    actor: str = Field(default="ops_admin", min_length=1, max_length=100)


@router.post("/webhooks/dispute")
def ingest_dispute_webhook(payload: DisputePayload) -> Dict[str, Any]:
    """Ingest a new payment dispute and execute the deterministic LangGraph FSM."""
    runner = get_runner()
    state = runner.ingest_and_run(payload)
    return {
        "dispute_id": payload.dispute_id,
        "status": state.get("status"),
        "requires_human_approval": state.get("requires_human_approval"),
        "state": state,
    }


@router.post("/telegram/webhook")
def telegram_webhook(update: Dict[str, Any]) -> Dict[str, Any]:
    """Receive Telegram Bot API inline-keyboard callbacks and resume paused graph threads."""
    return handle_telegram_webhook(update)


@router.get("/api/disputes")
def list_disputes(
    status: Optional[str] = Query(default=None, description="Filter by status (e.g., pending, resolved, escalated, failed)")
) -> List[Dict[str, Any]]:
    """Return disputes for the Gradio Dispute Queue panel."""
    return dispute_store.list_disputes(status=status)


@router.get("/api/disputes/{dispute_id}")
def get_dispute(dispute_id: str) -> Dict[str, Any]:
    """Return full case details for the Gradio Case Review panel."""
    record = dispute_store.get(dispute_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
    return record


@router.post("/api/disputes/{dispute_id}/approve")
def approve_dispute(dispute_id: str, body: HumanDecisionRequest) -> Dict[str, Any]:
    """Approve a paused dispute via the shared idempotent resume() path."""
    if not dispute_store.get(dispute_id):
        raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
    return resume(
        dispute_id=dispute_id,
        action=HumanAction.APPROVE,
        actor=body.actor,
        channel="gradio",
        notes=body.notes,
    )


@router.post("/api/disputes/{dispute_id}/reject")
def reject_dispute(dispute_id: str, body: HumanDecisionRequest) -> Dict[str, Any]:
    """Reject the proposed verdict via the shared idempotent resume() path."""
    if not dispute_store.get(dispute_id):
        raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
    return resume(
        dispute_id=dispute_id,
        action=HumanAction.REJECT,
        actor=body.actor,
        channel="gradio",
        notes=body.notes,
    )


@router.post("/api/disputes/{dispute_id}/escalate")
def escalate_dispute(dispute_id: str, body: HumanDecisionRequest) -> Dict[str, Any]:
    """Escalate a paused dispute to a specialist via the shared idempotent resume() path."""
    if not dispute_store.get(dispute_id):
        raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
    return resume(
        dispute_id=dispute_id,
        action=HumanAction.ESCALATE,
        actor=body.actor,
        channel="gradio",
        notes=body.notes,
    )


@router.post("/api/disputes/{dispute_id}/simulate-timeout")
def simulate_hitl_timeout(dispute_id: str, body: HumanDecisionRequest) -> Dict[str, Any]:
    """Simulate a 4-hour HITL SLA expiration to test Stale_Escalation immediately from the UI."""
    if not dispute_store.get(dispute_id):
        raise HTTPException(status_code=404, detail=f"Dispute '{dispute_id}' not found.")
    return resume(
        dispute_id=dispute_id,
        action=HumanAction.TIMEOUT,
        actor=body.actor or "ui_timeout_simulator",
        channel="system_timeout",
        notes=body.notes or "Simulated HITL timeout from UI console",
    )


@router.get("/api/disputes/{dispute_id}/audit")
def get_dispute_audit(dispute_id: str) -> Dict[str, Any]:
    """Return tamper-evident audit trail for a dispute (or 'ALL' for global log)."""
    target_id = None if dispute_id.upper() == "ALL" else dispute_id
    entries = [e.model_dump(mode="json") for e in audit_log.get_entries(dispute_id=target_id)]
    chain_valid, chain_error = audit_log.verify_chain()
    return {
        "dispute_id": dispute_id,
        "chain_valid": chain_valid,
        "chain_error": chain_error,
        "entries": entries,
    }


@router.post("/api/admin/circuit-breaker/trip")
def trip_circuit_breaker(body: CircuitBreakerTripRequest) -> Dict[str, Any]:
    """Manually trip the Financial Circuit Breaker to test auto-approval pause behavior."""
    circuit_breaker.trip_manually(body.reason)
    telegram_notifier.send_supervisor_alert(
        title="Financial Circuit Breaker Manually Tripped",
        details=f"Tripped by {body.actor}: {body.reason}",
    )
    audit_log.append(
        dispute_id="SYSTEM",
        event_type="GUARDRAIL",
        actor=body.actor,
        node="FinancialCircuitBreaker",
        details={"action": "MANUAL_TRIP", "reason": body.reason},
    )
    return {"ok": True, "circuit_breaker": circuit_breaker.status()}


@router.post("/api/admin/circuit-breaker/reset")
def reset_circuit_breaker(body: HumanDecisionRequest) -> Dict[str, Any]:
    """Reset the Financial Circuit Breaker and clear rolling auto-refund totals."""
    circuit_breaker.reset()
    audit_log.append(
        dispute_id="SYSTEM",
        event_type="GUARDRAIL",
        actor=body.actor,
        node="FinancialCircuitBreaker",
        details={"action": "RESET", "notes": body.notes},
    )
    return {"ok": True, "circuit_breaker": circuit_breaker.status()}


@router.post("/api/admin/check-timeouts")
def trigger_timeout_sweep() -> Dict[str, Any]:
    """Manually trigger the stale HITL timeout monitor sweep."""
    runner = get_runner()
    escalated = runner.check_and_escalate_stale_disputes()
    return {"ok": True, "escalated_count": escalated}


@router.get("/api/health")
def system_health() -> Dict[str, Any]:
    """Return graph health, DB backend, LLM mode, queue depth, timeout counters, circuit breaker, and audit integrity."""
    metrics = dispute_store.get_health_metrics()
    chain_valid, chain_error = audit_log.verify_chain()
    return {
        "graph_status": "READY",
        "storage_backend": get_storage_backend_name(),
        "llm_mode": resolve_llm_mode(),
        "gemini_model": get_gemini_model(),
        "telegram_configured": telegram_notifier.is_configured,
        "audit_chain_valid": chain_valid,
        "audit_chain_error": chain_error,
        "circuit_breaker": circuit_breaker.status(),
        **metrics,
    }
