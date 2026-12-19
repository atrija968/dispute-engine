"""Pydantic schemas and LangGraph state definition for the Dispute Resolution Engine.

All structured LLM outputs, tool payloads, policy evaluations, and FSM transitions
are strictly typed via Pydantic v2 models to guarantee deterministic validation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional
import operator

from pydantic import BaseModel, ConfigDict, Field


class DisputeCategory(str, Enum):
    FRAUD = "FRAUD"
    DUPLICATE = "DUPLICATE"
    PRODUCT_NOT_RECEIVED = "PRODUCT_NOT_RECEIVED"
    CREDIT_NOT_PROCESSED = "CREDIT_NOT_PROCESSED"
    SUBSCRIPTION_CANCELED = "SUBSCRIPTION_CANCELED"
    PRODUCT_UNACCEPTABLE = "PRODUCT_UNACCEPTABLE"
    OTHER = "OTHER"


class PriorityLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Verdict(str, Enum):
    ACCEPT_REFUND = "ACCEPT_REFUND"
    FIGHT_CHARGEBACK = "FIGHT_CHARGEBACK"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"


class HumanAction(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    ESCALATE = "ESCALATE"
    TIMEOUT = "TIMEOUT"


class DisputeStatus(str, Enum):
    INGESTED = "INGESTED"
    TRIAGED = "TRIAGED"
    EVIDENCE_GATHERED = "EVIDENCE_GATHERED"
    POLICY_CHECKED = "POLICY_CHECKED"
    DECIDED = "DECIDED"
    PENDING_HUMAN = "PENDING_HUMAN"
    EXECUTING = "EXECUTING"
    # Terminal states — every dispute MUST finish in one of these three
    RESOLVED = "RESOLVED"
    ESCALATED = "ESCALATED"
    FAILED = "FAILED"


TERMINAL_STATUSES = frozenset({
    DisputeStatus.RESOLVED,
    DisputeStatus.ESCALATED,
    DisputeStatus.FAILED,
})


class DisputePayload(BaseModel):
    """Inbound dispute webhook / API payload."""

    model_config = ConfigDict(extra="forbid")

    dispute_id: str = Field(..., min_length=3, max_length=64)
    transaction_id: str = Field(..., min_length=3, max_length=64)
    customer_id: str = Field(..., min_length=3, max_length=64)
    merchant_id: str = Field(default="merch_default")
    amount: float = Field(..., gt=0.0, description="Disputed amount in USD")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    reason_code: str = Field(..., min_length=2, max_length=64)
    customer_statement: str = Field(..., min_length=1, max_length=4000)
    transaction_date: datetime = Field(..., description="UTC timestamp of original charge")
    dispute_opened_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the dispute was opened",
    )


class TriageResult(BaseModel):
    """Structured Gemini output for Triage_Classify node."""

    category: DisputeCategory = Field(..., description="Normalized dispute category")
    priority: PriorityLevel = Field(..., description="Triage priority level")
    summary: str = Field(..., min_length=5, max_length=500, description="Concise redacted summary")
    requires_shipping_evidence: bool = Field(
        default=False, description="True if shipping/tracking logs are relevant"
    )
    risk_indicators: List[str] = Field(
        default_factory=list, description="Observed fraud or abuse signals"
    )


class EvidenceBundle(BaseModel):
    """Aggregated read-only evidence fetched by LangChain @tool functions."""

    transaction_logs: Dict[str, Any] = Field(default_factory=dict)
    customer_history: Dict[str, Any] = Field(default_factory=dict)
    shipping_tracking: Dict[str, Any] = Field(default_factory=dict)
    risk_assessment: Dict[str, Any] = Field(default_factory=dict)
    conflicting_signals: bool = Field(
        default=False, description="True if evidence sources contradict each other"
    )
    tool_call_history: List[Dict[str, Any]] = Field(default_factory=list)


class PolicyCheckResult(BaseModel):
    """Deterministic business-rule evaluation output."""

    within_legal_window: bool
    transaction_exists: bool
    under_auto_refund_threshold: bool
    auto_refund_threshold_usd: float = 50.0
    is_repeat_disputer: bool = False
    customer_ltv_usd: float = 0.0
    circuit_breaker_tripped: bool = False
    policy_flags: List[str] = Field(default_factory=list)
    passed: bool = True


class DecisionResult(BaseModel):
    """Structured Gemini output for Decision_Node (temperature=0)."""

    verdict: Verdict = Field(..., description="Proposed dispute resolution verdict")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence between 0 and 1")
    rationale: str = Field(..., min_length=10, max_length=2000, description="Evidence-backed reasoning")
    ambiguous_evidence: bool = Field(
        default=False, description="True if evidence is incomplete or contradictory"
    )
    defense_narrative: Optional[str] = Field(
        default=None,
        description="Draft chargeback representment narrative (required if FIGHT_CHARGEBACK)",
    )
    customer_response: Optional[str] = Field(
        default=None,
        description="Draft customer-facing resolution message",
    )


class ComplianceScore(BaseModel):
    """Layer-3 Best-of-N compliance scoring breakdown."""

    schema_correctness: float = Field(..., ge=0.0, le=1.0)
    policy_compliance: float = Field(..., ge=0.0, le=1.0)
    hallucination_safety: float = Field(..., ge=0.0, le=1.0)
    pii_safety: float = Field(..., ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    violations: List[str] = Field(default_factory=list)


class HumanDecision(BaseModel):
    """Captured human reviewer decision from Telegram or Gradio."""

    action: HumanAction
    actor: str
    channel: str  # "telegram" | "gradio" | "system_timeout"
    notes: Optional[str] = None
    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExecutionResult(BaseModel):
    """Result from deterministic payment provider execution tool."""

    executed: bool
    action_type: str  # "REFUND" | "SUBMIT_DEFENSE" | "NONE"
    provider_reference_id: Optional[str] = None
    amount_refunded_usd: float = 0.0
    message: str
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DisputeState(BaseModel):
    """Canonical LangGraph FSM state for a single payment dispute thread."""

    dispute_id: str
    payload: DisputePayload
    redacted_statement: str = ""
    pii_redaction_counts: Dict[str, int] = Field(default_factory=dict)

    status: DisputeStatus = DisputeStatus.INGESTED
    current_node: str = "Ingest_Dispute"
    failure_reason: Optional[str] = None

    triage: Optional[TriageResult] = None
    evidence: EvidenceBundle = Field(default_factory=EvidenceBundle)
    policy: Optional[PolicyCheckResult] = None
    decision: Optional[DecisionResult] = None
    compliance_score: Optional[ComplianceScore] = None

    requires_human_approval: bool = False
    human_gate_entered_at: Optional[datetime] = None
    human_decision: Optional[HumanDecision] = None

    execution: Optional[ExecutionResult] = None
    notifications_sent: Annotated[List[str], operator.add] = Field(default_factory=list)

    decision_attempts: int = 0
    max_decision_retries: int = 3
    escalation_reason: Optional[str] = None
    state_history: Annotated[List[str], operator.add] = Field(default_factory=list)
