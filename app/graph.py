"""Deterministic LangGraph Finite State Machine (FSM) for Payment Dispute Resolution.

Nodes:
  1. Ingest_Dispute      -> Layer-1 schema & pre-checks + PII redaction
  2. Triage_Classify     -> Gemini structured output (TriageResult)
  3. Gather_Evidence     -> Read-only LangChain @tool calls
  4. Policy_Check        -> Deterministic rules + financial circuit breaker check
  5. Decision_Node       -> Gemini structured output (DecisionResult, temp=0) + retry ceiling
                            + Layer-3 Best-of-N compliance scoring
  6. Human_Approval_Gate -> LangGraph interrupt() node; dispatches Telegram + Gradio queue
  7. Stale_Escalation    -> Timeout handler (e.g. 4h) -> supervisor alert -> terminal ESCALATED
  8. Execute_Action      -> Deterministic payment provider tools (NEVER called by LLM)
  9. Notify_Stakeholders -> Final Telegram notification + terminal state persistence

Every dispute is guaranteed to reach a terminal state: RESOLVED, ESCALATED, or FAILED.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from typing import Any, Callable, Dict, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.gemini_config import (
    classify_dispute_with_gemini,
    decide_dispute_with_gemini,
    generate_narrative_candidates,
)
from app.guardrails import (
    BestOfNComplianceScorer,
    FinancialCircuitBreaker,
    PIIRedactor,
    circuit_breaker as default_circuit_breaker,
    evaluate_policy_rules,
    requires_human_gate,
    validate_dispute_prechecks,
    verify_execution_authorization,
)
from app.persistence import audit_log, create_checkpointer, dispute_store
from app.state import (
    DecisionResult,
    DisputePayload,
    DisputeState,
    DisputeStatus,
    EvidenceBundle,
    ExecutionResult,
    HumanAction,
    HumanDecision,
    TriageResult,
    Verdict,
)
from app.telegram_bot import register_graph_resume_handler, telegram_notifier
from app.tools import (
    get_customer_history,
    get_risk_score,
    get_shipping_tracking,
    get_transaction_logs,
    issue_refund_tool,
    submit_chargeback_defense_tool,
)

logger = logging.getLogger(__name__)

DEFAULT_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "25"))
HITL_TIMEOUT_SECONDS = int(os.getenv("HITL_TIMEOUT_SECONDS", str(4 * 3600)))  # 4 hours


def _snapshot_state(state: DisputeState) -> Dict[str, Any]:
    return state.model_dump(mode="json")


def build_dispute_graph(
    checkpointer: Optional[Any] = None,
    triage_fn: Optional[Callable[..., TriageResult]] = None,
    decision_fn: Optional[Callable[..., DecisionResult]] = None,
    breaker: Optional[FinancialCircuitBreaker] = None,
    notifier: Optional[Any] = None,
) -> Any:
    """Compile the deterministic LangGraph FSM with dependency-injectable collaborators."""
    saver = checkpointer if checkpointer is not None else create_checkpointer()
    active_triage = triage_fn or classify_dispute_with_gemini
    active_decision = decision_fn or decide_dispute_with_gemini
    active_breaker = breaker or default_circuit_breaker
    active_notifier = notifier or telegram_notifier

    # ------------------------------------------------------------------
    # Node 1: Ingest_Dispute
    # ------------------------------------------------------------------
    def ingest_dispute(state: DisputeState) -> Dict[str, Any]:
        redacted_text, pii_counts = PIIRedactor.redact_text(state.payload.customer_statement)
        precheck_ok, errors = validate_dispute_prechecks(state.payload)

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="STATE_TRANSITION",
            actor="system",
            node="Ingest_Dispute",
            details={
                "amount": state.payload.amount,
                "reason_code": state.payload.reason_code,
                "pii_redacted": pii_counts,
                "precheck_ok": precheck_ok,
                "errors": errors,
            },
        )

        if not precheck_ok:
            reason = "; ".join(errors)
            update = {
                "redacted_statement": redacted_text,
                "pii_redaction_counts": pii_counts,
                "status": DisputeStatus.FAILED,
                "current_node": "Ingest_Dispute",
                "failure_reason": reason,
                "state_history": ["Ingest_Dispute->FAILED"],
            }
            dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
            return update

        update = {
            "redacted_statement": redacted_text,
            "pii_redaction_counts": pii_counts,
            "status": DisputeStatus.INGESTED,
            "current_node": "Ingest_Dispute",
            "state_history": ["Ingest_Dispute"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    def route_after_ingest(state: DisputeState) -> str:
        if state.status == DisputeStatus.FAILED:
            return "Notify_Stakeholders"
        return "Triage_Classify"

    # ------------------------------------------------------------------
    # Node 2: Triage_Classify (Gemini Structured Output)
    # ------------------------------------------------------------------
    def triage_classify(state: DisputeState) -> Dict[str, Any]:
        triage = active_triage(
            dispute_id=state.dispute_id,
            amount=state.payload.amount,
            currency=state.payload.currency,
            reason_code=state.payload.reason_code,
            customer_statement=state.redacted_statement,
        )
        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="LLM_DECISION",
            actor="gemini",
            node="Triage_Classify",
            details=triage.model_dump(mode="json"),
        )
        update = {
            "triage": triage,
            "status": DisputeStatus.TRIAGED,
            "current_node": "Triage_Classify",
            "state_history": ["Triage_Classify"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    # ------------------------------------------------------------------
    # Node 3: Gather_Evidence (Read-Only LangChain @tool invocations)
    # ------------------------------------------------------------------
    def gather_evidence(state: DisputeState) -> Dict[str, Any]:
        tool_calls = []

        tx_logs = get_transaction_logs.invoke({"transaction_id": state.payload.transaction_id})
        tool_calls.append({"tool": "get_transaction_logs", "input": state.payload.transaction_id, "output": tx_logs})

        cust_hist = get_customer_history.invoke({"customer_id": state.payload.customer_id})
        tool_calls.append({"tool": "get_customer_history", "input": state.payload.customer_id, "output": cust_hist})

        shipping = get_shipping_tracking.invoke({"transaction_id": state.payload.transaction_id})
        tool_calls.append({"tool": "get_shipping_tracking", "input": state.payload.transaction_id, "output": shipping})

        risk = get_risk_score.invoke(
            {"transaction_id": state.payload.transaction_id, "customer_id": state.payload.customer_id}
        )
        tool_calls.append(
            {
                "tool": "get_risk_score",
                "input": {"transaction_id": state.payload.transaction_id, "customer_id": state.payload.customer_id},
                "output": risk,
            }
        )

        # Detect conflicting signals (e.g., high fraud risk but signed delivery, or AVS mismatch + low risk)
        conflicting = bool(
            (risk.get("risk_band") == "HIGH" and shipping.get("signed_delivery") is True)
            or (tx_logs.get("avs_match") is False and tx_logs.get("cvv_match") is True and risk.get("risk_band") == "HIGH")
        )

        bundle = EvidenceBundle(
            transaction_logs=tx_logs,
            customer_history=cust_hist,
            shipping_tracking=shipping,
            risk_assessment=risk,
            conflicting_signals=conflicting,
            tool_call_history=tool_calls,
        )

        for tc in tool_calls:
            audit_log.append(
                dispute_id=state.dispute_id,
                event_type="TOOL_CALL",
                actor="system",
                node="Gather_Evidence",
                details={"tool": tc["tool"], "input": tc["input"]},
            )

        update = {
            "evidence": bundle,
            "status": DisputeStatus.EVIDENCE_GATHERED,
            "current_node": "Gather_Evidence",
            "state_history": ["Gather_Evidence"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    # ------------------------------------------------------------------
    # Node 4: Policy_Check (Deterministic Rules + Circuit Breaker)
    # ------------------------------------------------------------------
    def policy_check(state: DisputeState) -> Dict[str, Any]:
        policy = evaluate_policy_rules(state, active_breaker)

        if policy.circuit_breaker_tripped:
            active_notifier.send_supervisor_alert(
                title="Financial Circuit Breaker Tripped",
                details=(
                    f"Auto-approvals paused during dispute {state.dispute_id} "
                    f"(${state.payload.amount:.2f}). Flags: {'; '.join(policy.policy_flags)}"
                ),
            )

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="GUARDRAIL",
            actor="policy_engine",
            node="Policy_Check",
            details=policy.model_dump(mode="json"),
        )
        update = {
            "policy": policy,
            "status": DisputeStatus.POLICY_CHECKED,
            "current_node": "Policy_Check",
            "state_history": ["Policy_Check"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    # ------------------------------------------------------------------
    # Node 5: Decision_Node (Gemini temp=0 + Retry Ceiling + Best-of-N)
    # ------------------------------------------------------------------
    def decision_node(state: DisputeState) -> Dict[str, Any]:
        attempts = state.decision_attempts + 1
        decision: Optional[DecisionResult] = None
        last_error: Optional[str] = None

        while attempts <= state.max_decision_retries:
            try:
                decision = active_decision(
                    dispute_id=state.dispute_id,
                    amount=state.payload.amount,
                    currency=state.payload.currency,
                    triage_dict=state.triage.model_dump(mode="json") if state.triage else {},
                    evidence_dict=state.evidence.model_dump(mode="json"),
                    policy_dict=state.policy.model_dump(mode="json") if state.policy else {},
                )
                break
            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "Decision_Node attempt %d/%d failed for %s: %s",
                    attempts,
                    state.max_decision_retries,
                    state.dispute_id,
                    exc,
                )
                attempts += 1

        if decision is None:
            # Unconditional transition to ESCALATE_TO_HUMAN after retry ceiling
            decision = DecisionResult(
                verdict=Verdict.ESCALATE_TO_HUMAN,
                confidence=0.0,
                rationale=(
                    f"Gemini failed to produce a valid structured verdict after "
                    f"{state.max_decision_retries} attempts ({last_error}). Unconditionally escalating."
                ),
                ambiguous_evidence=True,
            )

        # Layer-3 Post-LLM Best-of-N compliance scoring for defense/customer narratives
        base_text = decision.defense_narrative or decision.customer_response or ""
        candidates = generate_narrative_candidates(
            base_narrative=base_text,
            dispute_id=state.dispute_id,
            transaction_id=state.payload.transaction_id,
            amount=state.payload.amount,
            verdict=decision.verdict.value,
            n=3,
        )
        best_text, comp_score = BestOfNComplianceScorer.select_best(candidates, state)

        if decision.verdict == Verdict.FIGHT_CHARGEBACK:
            decision = decision.model_copy(update={"defense_narrative": best_text})
        else:
            decision = decision.model_copy(update={"customer_response": best_text})

        if not comp_score.passed:
            decision = decision.model_copy(
                update={
                    "verdict": Verdict.ESCALATE_TO_HUMAN,
                    "rationale": f"{decision.rationale} | Compliance gate failed: {comp_score.violations}",
                }
            )

        tentative_state = state.model_copy(
            update={
                "decision": decision,
                "compliance_score": comp_score,
                "decision_attempts": min(attempts, state.max_decision_retries),
            }
        )
        needs_human, gate_reason = requires_human_gate(tentative_state)

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="LLM_DECISION",
            actor="gemini",
            node="Decision_Node",
            details={
                "verdict": decision.verdict.value,
                "confidence": decision.confidence,
                "requires_human_approval": needs_human,
                "gate_reason": gate_reason,
                "compliance_score": comp_score.model_dump(mode="json"),
            },
        )

        update = {
            "decision": decision,
            "compliance_score": comp_score,
            "decision_attempts": min(attempts, state.max_decision_retries),
            "requires_human_approval": needs_human,
            "escalation_reason": gate_reason if needs_human else None,
            "status": DisputeStatus.DECIDED,
            "current_node": "Decision_Node",
            "state_history": ["Decision_Node"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    def route_after_decision(state: DisputeState) -> str:
        """Conditional edge from Decision_Node implementing the HITL Escalation Matrix."""
        needs_human, _ = requires_human_gate(state)
        if needs_human:
            return "Human_Approval_Gate"
        return "Execute_Action"

    # ------------------------------------------------------------------
    # Node 6: Human_Approval_Gate (LangGraph interrupt() node)
    # ------------------------------------------------------------------
    def human_approval_gate(state: DisputeState) -> Dict[str, Any]:
        entered_at = state.human_gate_entered_at or datetime.now(timezone.utc)
        pending_snapshot = state.model_copy(
            update={
                "status": DisputeStatus.PENDING_HUMAN,
                "current_node": "Human_Approval_Gate",
                "human_gate_entered_at": entered_at,
            }
        )
        dispute_store.upsert(state.dispute_id, _snapshot_state(pending_snapshot))

        verdict_str = state.decision.verdict.value if state.decision else "ESCALATE_TO_HUMAN"
        confidence = state.decision.confidence if state.decision else 0.0
        reason = state.escalation_reason or "Manual review required"
        summary = state.decision.rationale if state.decision else state.redacted_statement

        # Dispatch Telegram quick-approval message with inline Approve/Reject/Escalate buttons
        active_notifier.send_approval_request(
            dispute_id=state.dispute_id,
            amount_usd=state.payload.amount,
            currency=state.payload.currency,
            proposed_verdict=verdict_str,
            confidence=confidence,
            evidence_summary=summary,
            reason=reason,
        )

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="STATE_TRANSITION",
            actor="system",
            node="Human_Approval_Gate",
            details={"status": "PAUSED_FOR_HITL", "reason": reason, "timeout_seconds": HITL_TIMEOUT_SECONDS},
        )

        # Pause graph execution via LangGraph interrupt() — resumed by Command(resume=...)
        resume_payload: Dict[str, Any] = interrupt(
            {
                "dispute_id": state.dispute_id,
                "proposed_verdict": verdict_str,
                "amount_usd": state.payload.amount,
                "confidence": confidence,
                "reason": reason,
            }
        )

        human_decision = HumanDecision(
            action=HumanAction(str(resume_payload.get("action", "ESCALATE")).upper()),
            actor=str(resume_payload.get("actor", "unknown")),
            channel=str(resume_payload.get("channel", "gradio")),
            notes=resume_payload.get("notes"),
        )

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="HUMAN_ACTION",
            actor=human_decision.actor,
            node="Human_Approval_Gate",
            details=human_decision.model_dump(mode="json"),
        )

        update = {
            "human_gate_entered_at": entered_at,
            "human_decision": human_decision,
            "current_node": "Human_Approval_Gate",
            "state_history": [f"Human_Approval_Gate:{human_decision.action.value}"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    def route_after_human_gate(state: DisputeState) -> str:
        if state.human_decision is None:
            return "Stale_Escalation"
        if state.human_decision.action == HumanAction.TIMEOUT:
            return "Stale_Escalation"
        if state.human_decision.action == HumanAction.APPROVE:
            if state.decision and state.decision.verdict in (
                Verdict.ACCEPT_REFUND,
                Verdict.FIGHT_CHARGEBACK,
            ):
                return "Execute_Action"
            return "Notify_Stakeholders"
        # REJECT or ESCALATE -> do not execute payment tool; notify and terminate as ESCALATED
        return "Notify_Stakeholders"

    # ------------------------------------------------------------------
    # Node 7: Stale_Escalation (Timeout handler)
    # ------------------------------------------------------------------
    def stale_escalation(state: DisputeState) -> Dict[str, Any]:
        dispute_store.increment_timeout()
        reason = (
            f"Human_Approval_Gate timed out after {HITL_TIMEOUT_SECONDS}s without response. "
            "Auto-transitioned to Stale_Escalation."
        )
        active_notifier.send_supervisor_alert(
            title=f"Stale Escalation — {state.dispute_id}",
            details=(
                f"Dispute {state.dispute_id} (${state.payload.amount:.2f}) exceeded HITL SLA "
                f"({HITL_TIMEOUT_SECONDS}s). Immediate supervisor review required."
            ),
        )
        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="STATE_TRANSITION",
            actor="timeout_monitor",
            node="Stale_Escalation",
            details={"reason": reason},
        )
        update = {
            "status": DisputeStatus.ESCALATED,
            "escalation_reason": reason,
            "current_node": "Stale_Escalation",
            "notifications_sent": ["telegram:supervisor_stale_alert"],
            "state_history": ["Stale_Escalation->ESCALATED"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    # ------------------------------------------------------------------
    # Node 8: Execute_Action (Deterministic Tool Execution — Never LLM)
    # ------------------------------------------------------------------
    def execute_action(state: DisputeState) -> Dict[str, Any]:
        authorized, auth_reason = verify_execution_authorization(state, active_breaker)
        if not authorized:
            audit_log.append(
                dispute_id=state.dispute_id,
                event_type="GUARDRAIL",
                actor="execution_gate",
                node="Execute_Action",
                details={"authorized": False, "reason": auth_reason},
            )
            update = {
                "execution": ExecutionResult(
                    executed=False,
                    action_type="NONE",
                    message=auth_reason,
                ),
                "status": DisputeStatus.ESCALATED,
                "escalation_reason": auth_reason,
                "current_node": "Execute_Action",
                "state_history": ["Execute_Action->BLOCKED_ESCALATED"],
            }
            dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
            return update

        assert state.decision is not None
        if state.decision.verdict == Verdict.ACCEPT_REFUND:
            raw = issue_refund_tool.invoke(
                {
                    "dispute_id": state.dispute_id,
                    "transaction_id": state.payload.transaction_id,
                    "amount_usd": state.payload.amount,
                    "reason": auth_reason,
                }
            )
            # Record autonomous refunds in the financial circuit breaker
            if state.human_decision is None:
                active_breaker.record_auto_refund(state.dispute_id, state.payload.amount)

            exec_result = ExecutionResult(
                executed=True,
                action_type="REFUND",
                provider_reference_id=raw["provider_reference_id"],
                amount_refunded_usd=raw["amount_refunded_usd"],
                message=f"Refund issued ({raw['provider_reference_id']}). {auth_reason}",
            )
        else:
            narrative = state.decision.defense_narrative or state.decision.rationale
            raw = submit_chargeback_defense_tool.invoke(
                {
                    "dispute_id": state.dispute_id,
                    "transaction_id": state.payload.transaction_id,
                    "defense_narrative": narrative,
                }
            )
            exec_result = ExecutionResult(
                executed=True,
                action_type="SUBMIT_DEFENSE",
                provider_reference_id=raw["provider_reference_id"],
                amount_refunded_usd=0.0,
                message=f"Chargeback defense submitted ({raw['provider_reference_id']}). {auth_reason}",
            )

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="TOOL_CALL",
            actor="execute_action_node",
            node="Execute_Action",
            details=exec_result.model_dump(mode="json"),
        )
        update = {
            "execution": exec_result,
            "status": DisputeStatus.RESOLVED,
            "current_node": "Execute_Action",
            "state_history": [f"Execute_Action:{exec_result.action_type}"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    # ------------------------------------------------------------------
    # Node 9: Notify_Stakeholders (Terminal state guarantor)
    # ------------------------------------------------------------------
    def notify_stakeholders(state: DisputeState) -> Dict[str, Any]:
        # Guarantee terminal state: RESOLVED, ESCALATED, or FAILED
        if state.status == DisputeStatus.FAILED:
            terminal = DisputeStatus.FAILED
            summary = state.failure_reason or "Dispute failed Layer-1 validation."
        elif state.execution and state.execution.executed:
            terminal = DisputeStatus.RESOLVED
            summary = state.execution.message
        else:
            terminal = DisputeStatus.ESCALATED
            if state.human_decision:
                summary = (
                    f"Human reviewer ({state.human_decision.actor} via {state.human_decision.channel}) "
                    f"chose {state.human_decision.action.value}. Escalated for specialist handling."
                )
            else:
                summary = state.escalation_reason or "Escalated to human specialist."

        verdict_str = state.decision.verdict.value if state.decision else "N/A"
        active_notifier.send_final_resolution(
            dispute_id=state.dispute_id,
            status=terminal.value,
            verdict=verdict_str,
            amount_usd=state.payload.amount,
            summary=summary,
        )

        audit_log.append(
            dispute_id=state.dispute_id,
            event_type="NOTIFICATION",
            actor="telegram_bot",
            node="Notify_Stakeholders",
            details={"terminal_status": terminal.value, "summary": summary},
        )

        update = {
            "status": terminal,
            "current_node": "Notify_Stakeholders",
            "notifications_sent": [f"telegram:final:{terminal.value}"],
            "state_history": [f"Notify_Stakeholders->{terminal.value}"],
        }
        dispute_store.upsert(state.dispute_id, _snapshot_state(state.model_copy(update=update)))
        return update

    # ------------------------------------------------------------------
    # Assemble Deterministic StateGraph
    # ------------------------------------------------------------------
    builder = StateGraph(DisputeState)

    builder.add_node("Ingest_Dispute", ingest_dispute)
    builder.add_node("Triage_Classify", triage_classify)
    builder.add_node("Gather_Evidence", gather_evidence)
    builder.add_node("Policy_Check", policy_check)
    builder.add_node("Decision_Node", decision_node)
    builder.add_node("Human_Approval_Gate", human_approval_gate)
    builder.add_node("Stale_Escalation", stale_escalation)
    builder.add_node("Execute_Action", execute_action)
    builder.add_node("Notify_Stakeholders", notify_stakeholders)

    builder.add_edge(START, "Ingest_Dispute")
    builder.add_conditional_edges(
        "Ingest_Dispute",
        route_after_ingest,
        {
            "Triage_Classify": "Triage_Classify",
            "Notify_Stakeholders": "Notify_Stakeholders",
        },
    )
    builder.add_edge("Triage_Classify", "Gather_Evidence")
    builder.add_edge("Gather_Evidence", "Policy_Check")
    builder.add_edge("Policy_Check", "Decision_Node")
    builder.add_conditional_edges(
        "Decision_Node",
        route_after_decision,
        {
            "Human_Approval_Gate": "Human_Approval_Gate",
            "Execute_Action": "Execute_Action",
        },
    )
    builder.add_conditional_edges(
        "Human_Approval_Gate",
        route_after_human_gate,
        {
            "Execute_Action": "Execute_Action",
            "Stale_Escalation": "Stale_Escalation",
            "Notify_Stakeholders": "Notify_Stakeholders",
        },
    )
    builder.add_edge("Execute_Action", "Notify_Stakeholders")
    builder.add_edge("Stale_Escalation", "Notify_Stakeholders")
    builder.add_edge("Notify_Stakeholders", END)

    return builder.compile(checkpointer=saver)


class DisputeEngineRunner:
    """High-level facade managing the compiled graph, thread configs, and HITL timeouts."""

    def __init__(self, graph: Optional[Any] = None) -> None:
        self.graph = graph or build_dispute_graph()
        register_graph_resume_handler(self._resume_thread)

    def _config(self, dispute_id: str) -> Dict[str, Any]:
        return {
            "configurable": {"thread_id": dispute_id},
            "recursion_limit": DEFAULT_RECURSION_LIMIT,
        }

    def ingest_and_run(self, payload: DisputePayload) -> Dict[str, Any]:
        initial = DisputeState(dispute_id=payload.dispute_id, payload=payload)
        result = self.graph.invoke(initial, config=self._config(payload.dispute_id))
        return dispute_store.get(payload.dispute_id) or (
            result.model_dump(mode="json") if isinstance(result, DisputeState) else dict(result)
        )

    def _resume_thread(
        self,
        dispute_id: str,
        action: HumanAction,
        actor: str,
        channel: str,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        resume_cmd = Command(
            resume={
                "action": action.value,
                "actor": actor,
                "channel": channel,
                "notes": notes,
            }
        )
        result = self.graph.invoke(resume_cmd, config=self._config(dispute_id))
        return dispute_store.get(dispute_id) or (
            result.model_dump(mode="json") if isinstance(result, DisputeState) else dict(result)
        )

    def check_and_escalate_stale_disputes(self, now: Optional[datetime] = None) -> int:
        """Scan pending HITL disputes and auto-escalate any past HITL_TIMEOUT_SECONDS."""
        from app.telegram_bot import resume as shared_resume

        current_time = now or datetime.now(timezone.utc)
        escalated = 0
        for item in dispute_store.list_disputes(status="PENDING"):
            entered_raw = item.get("human_gate_entered_at")
            if not entered_raw:
                continue
            entered = datetime.fromisoformat(entered_raw)
            if entered.tzinfo is None:
                entered = entered.replace(tzinfo=timezone.utc)
            if (current_time - entered).total_seconds() >= HITL_TIMEOUT_SECONDS:
                res = shared_resume(
                    dispute_id=item["dispute_id"],
                    action=HumanAction.TIMEOUT,
                    actor="system_timeout_monitor",
                    channel="system_timeout",
                    notes=f"Exceeded {HITL_TIMEOUT_SECONDS}s HITL window",
                )
                if res.get("resumed"):
                    escalated += 1
        return escalated


_default_runner: Optional[DisputeEngineRunner] = None


def get_runner() -> DisputeEngineRunner:
    global _default_runner
    if _default_runner is None:
        _default_runner = DisputeEngineRunner()
    return _default_runner
