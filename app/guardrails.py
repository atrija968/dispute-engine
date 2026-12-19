"""Three-Layer Guardrails Framework for Autonomous Payment Dispute Resolution.

Layer 1 (Pre-LLM / Input):
  - Deterministic pre-checks (transaction exists, legal dispute window <= 120 days, valid schema).
  - Regex-based PII redaction (PAN/cards, emails, phones, SSNs, IPs) before any Gemini call.

Layer 2 (In-LLM / Agentic):
  - Deterministic execution authorization gate: LLM can propose a verdict but NEVER
    invoke refund or representment tools directly. Refunds >= $50 or any chargeback fight
    are strictly blocked unless a verified human approval exists.
  - Bounded termination via retry ceiling and LangGraph recursion_limit.

Layer 3 (Post-LLM / Output):
  - Best-of-N compliance scoring for defense narratives and customer responses across
    schema correctness, policy compliance, hallucination safety, and PII leakage.
  - Financial circuit breaker: hard hourly and daily caps on auto-approved refund value;
    exceeding either cap pauses all auto-approvals and triggers a supervisor alert.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import re
import threading
from typing import Any, Deque, Dict, List, Optional, Tuple

from app.config import get_float_env
from app.persistence import get_db_pool
from app.state import (
    ComplianceScore,
    DisputePayload,
    DisputeState,
    HumanAction,
    PolicyCheckResult,
    Verdict,
)

# ---------------------------------------------------------------------------
# Layer 1: Deterministic Pre-Checks & PII Redaction
# ---------------------------------------------------------------------------

LEGAL_DISPUTE_WINDOW_DAYS = 120
AUTO_REFUND_THRESHOLD_USD = 50.0
MIN_AUTO_APPROVE_CONFIDENCE = 0.9
MIN_NON_ESCALATION_CONFIDENCE = 0.7

# Mock ledger of known transactions for Layer-1 existence validation (swap with DB/PSP lookup)
KNOWN_TRANSACTION_LEDGER: Dict[str, Dict[str, Any]] = {
    "txn_1001": {"amount": 29.99, "currency": "USD", "status": "SETTLED", "customer_id": "cust_01"},
    "txn_1002": {"amount": 249.00, "currency": "USD", "status": "SETTLED", "customer_id": "cust_02"},
    "txn_1003": {"amount": 120.50, "currency": "USD", "status": "SETTLED", "customer_id": "cust_03"},
    "txn_1004": {"amount": 19.50, "currency": "USD", "status": "SETTLED", "customer_id": "cust_04"},
    "txn_1005": {"amount": 45.00, "currency": "USD", "status": "SETTLED", "customer_id": "cust_05"},
}


class PIIRedactor:
    """Redacts sensitive PII before text or evidence is sent to Gemini."""

    PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
        ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD]"),
        ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
        ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
        ("phone", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b"), "[REDACTED_PHONE]"),
        ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
    ]

    @classmethod
    def redact_text(cls, text: str) -> Tuple[str, Dict[str, int]]:
        """Return (redacted_text, counts_by_pii_type)."""
        if not text:
            return text, {}
        redacted = text
        counts: Dict[str, int] = {}
        for pii_type, pattern, replacement in cls.PATTERNS:
            redacted, n = pattern.subn(replacement, redacted)
            if n > 0:
                counts[pii_type] = n
        return redacted, counts

    @classmethod
    def redact_dict(cls, data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
        """Recursively redact PII strings inside a dictionary."""
        total_counts: Dict[str, int] = {}

        def _walk(obj: Any) -> Any:
            if isinstance(obj, str):
                cleaned, counts = cls.redact_text(obj)
                for k, v in counts.items():
                    total_counts[k] = total_counts.get(k, 0) + v
                return cleaned
            if isinstance(obj, list):
                return [_walk(item) for item in obj]
            if isinstance(obj, dict):
                return {k: _walk(v) for k, v in obj.items()}
            return obj

        return _walk(data), total_counts

    @classmethod
    def contains_pii(cls, text: str) -> List[str]:
        """Detect any unredacted PII categories in text."""
        found: List[str] = []
        for pii_type, pattern, _ in cls.PATTERNS:
            if pattern.search(text or ""):
                found.append(pii_type)
        return found


def validate_dispute_prechecks(
    payload: DisputePayload,
    known_transactions: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[bool, List[str]]:
    """Layer-1 deterministic pre-checks before invoking any LLM."""
    ledger = known_transactions if known_transactions is not None else KNOWN_TRANSACTION_LEDGER
    errors: List[str] = []

    if payload.transaction_id not in ledger:
        errors.append(f"Transaction '{payload.transaction_id}' not found in payment ledger.")

    tx_date = payload.transaction_date
    opened_at = payload.dispute_opened_at
    if tx_date.tzinfo is None:
        tx_date = tx_date.replace(tzinfo=timezone.utc)
    if opened_at.tzinfo is None:
        opened_at = opened_at.replace(tzinfo=timezone.utc)

    age_days = (opened_at - tx_date).days
    if age_days < 0:
        errors.append("Dispute opened_at timestamp precedes transaction_date.")
    elif age_days > LEGAL_DISPUTE_WINDOW_DAYS:
        errors.append(
            f"Dispute age ({age_days} days) exceeds legal chargeback window ({LEGAL_DISPUTE_WINDOW_DAYS} days)."
        )

    if payload.amount <= 0:
        errors.append("Dispute amount must be positive.")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Layer 3 (also checked in Layer 2 Policy_Check): Financial Circuit Breaker
# ---------------------------------------------------------------------------

class FinancialCircuitBreaker:
    """Hard cap on cumulative auto-approved refund value per rolling hour and day.

    When tripped, all auto-approvals are paused and routed to Human_Approval_Gate,
    and a supervisor alert is triggered via Telegram.
    Optionally persists rolling auto-refund events in PostgreSQL when `use_db=True`.
    """

    def __init__(
        self,
        hourly_cap_usd: float = 500.0,
        daily_cap_usd: float = 2500.0,
        use_db: bool = False,
    ) -> None:
        self.hourly_cap_usd = hourly_cap_usd
        self.daily_cap_usd = daily_cap_usd
        self._use_db = use_db
        self._lock = threading.RLock()
        self._events: Deque[Tuple[datetime, float, str]] = deque()
        self._manually_tripped: bool = False
        self._trip_reason: Optional[str] = None

    def _pool(self) -> Optional[Any]:
        return get_db_pool() if self._use_db else None

    def _prune(self, now: datetime) -> None:
        cutoff = now - timedelta(hours=24)
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def _totals(self, now: datetime) -> Tuple[float, float]:
        pool = self._pool()
        if pool is not None:
            hour_cutoff = now - timedelta(hours=1)
            day_cutoff = now - timedelta(hours=24)
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN recorded_at >= %s THEN amount_usd ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN recorded_at >= %s THEN amount_usd ELSE 0 END), 0)
                    FROM circuit_breaker_events
                    WHERE recorded_at >= %s
                    """,
                    (hour_cutoff, day_cutoff, day_cutoff),
                ).fetchone()
            hourly = float(row[0]) if row else 0.0
            daily = float(row[1]) if row else 0.0
            return round(hourly, 2), round(daily, 2)

        self._prune(now)
        hour_cutoff = now - timedelta(hours=1)
        hourly = sum(amt for ts, amt, _ in self._events if ts >= hour_cutoff)
        daily = sum(amt for _, amt, _ in self._events)
        return round(hourly, 2), round(daily, 2)

    def can_auto_approve(self, amount_usd: float, now: Optional[datetime] = None) -> Tuple[bool, Optional[str]]:
        """Check whether approving `amount_usd` autonomously stays within hard caps."""
        ts = now or datetime.now(timezone.utc)
        with self._lock:
            if self._manually_tripped:
                return False, self._trip_reason or "Circuit breaker manually tripped."
            hourly, daily = self._totals(ts)
            if hourly + amount_usd > self.hourly_cap_usd:
                self._trip_reason = (
                    f"Hourly auto-refund cap exceeded: ${hourly:.2f} + ${amount_usd:.2f} > ${self.hourly_cap_usd:.2f}"
                )
                return False, self._trip_reason
            if daily + amount_usd > self.daily_cap_usd:
                self._trip_reason = (
                    f"Daily auto-refund cap exceeded: ${daily:.2f} + ${amount_usd:.2f} > ${self.daily_cap_usd:.2f}"
                )
                return False, self._trip_reason
            return True, None

    def record_auto_refund(
        self, dispute_id: str, amount_usd: float, now: Optional[datetime] = None
    ) -> None:
        ts = now or datetime.now(timezone.utc)
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO circuit_breaker_events (dispute_id, amount_usd, recorded_at)
                    VALUES (%s, %s, %s)
                    """,
                    (dispute_id, round(amount_usd, 2), ts),
                )
            return

        with self._lock:
            self._events.append((ts, amount_usd, dispute_id))
            self._prune(ts)

    def trip_manually(self, reason: str) -> None:
        with self._lock:
            self._manually_tripped = True
            self._trip_reason = reason

    def reset(self) -> None:
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                conn.execute("DELETE FROM circuit_breaker_events")
        with self._lock:
            self._events.clear()
            self._manually_tripped = False
            self._trip_reason = None

    def status(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        with self._lock:
            hourly, daily = self._totals(ts)
            tripped = (
                self._manually_tripped
                or hourly >= self.hourly_cap_usd
                or daily >= self.daily_cap_usd
            )
            return {
                "tripped": tripped,
                "reason": self._trip_reason,
                "hourly_used_usd": hourly,
                "hourly_cap_usd": self.hourly_cap_usd,
                "daily_used_usd": daily,
                "daily_cap_usd": self.daily_cap_usd,
            }


# ---------------------------------------------------------------------------
# Layer 2: Deterministic Policy Evaluation & Execution Authorization Gate
# ---------------------------------------------------------------------------

def evaluate_policy_rules(
    state: DisputeState,
    breaker: FinancialCircuitBreaker,
) -> PolicyCheckResult:
    """Deterministic business-rule node logic (Policy_Check)."""
    payload = state.payload
    history = state.evidence.customer_history
    flags: List[str] = []

    precheck_ok, precheck_errors = validate_dispute_prechecks(payload)
    flags.extend(precheck_errors)

    under_threshold = payload.amount < AUTO_REFUND_THRESHOLD_USD
    if not under_threshold:
        flags.append(
            f"Amount ${payload.amount:.2f} meets or exceeds auto-refund threshold (${AUTO_REFUND_THRESHOLD_USD:.2f})."
        )

    prior_disputes = int(history.get("prior_disputes_12m", 0))
    is_repeat_disputer = prior_disputes >= 2
    if is_repeat_disputer:
        flags.append(f"Repeat disputer flag: {prior_disputes} prior disputes in last 12 months.")

    customer_ltv = float(history.get("lifetime_value_usd", 0.0))

    breaker_ok, breaker_reason = breaker.can_auto_approve(payload.amount)
    if not breaker_ok and breaker_reason:
        flags.append(f"CIRCUIT_BREAKER: {breaker_reason}")

    return PolicyCheckResult(
        within_legal_window=precheck_ok,
        transaction_exists=payload.transaction_id in KNOWN_TRANSACTION_LEDGER,
        under_auto_refund_threshold=under_threshold,
        auto_refund_threshold_usd=AUTO_REFUND_THRESHOLD_USD,
        is_repeat_disputer=is_repeat_disputer,
        customer_ltv_usd=customer_ltv,
        circuit_breaker_tripped=not breaker_ok,
        policy_flags=flags,
        passed=precheck_ok,
    )


def requires_human_gate(state: DisputeState) -> Tuple[bool, str]:
    """HITL Escalation Matrix — deterministic routing decision after Decision_Node.

    Rules (Non-Negotiable):
    1. Auto-approve refunds < $50 with confidence >= 0.9 (and policy/breaker OK, no conflicts)
       -> skip human gate.
    2. All chargeback fights -> ALWAYS require human approval.
    3. Ambiguous/conflicting evidence OR confidence < 0.7 OR ESCALATE_TO_HUMAN -> human gate.
    4. Any refund >= $50 or circuit breaker tripped -> human gate.
    """
    if state.decision is None:
        return True, "No structured verdict produced by Gemini; escalating to human."

    decision = state.decision
    policy = state.policy

    if decision.verdict == Verdict.ESCALATE_TO_HUMAN:
        return True, "Gemini decision explicitly requested human escalation."

    if decision.ambiguous_evidence or state.evidence.conflicting_signals:
        return True, "Ambiguous or conflicting evidence detected."

    if decision.confidence < MIN_NON_ESCALATION_CONFIDENCE:
        return True, f"Confidence {decision.confidence:.2f} below {MIN_NON_ESCALATION_CONFIDENCE:.2f} floor."

    if decision.verdict == Verdict.FIGHT_CHARGEBACK:
        return True, "All chargeback representments require mandatory human approval."

    # Verdict is ACCEPT_REFUND
    if policy is None or not policy.passed:
        return True, "Policy pre-checks did not pass."

    if policy.circuit_breaker_tripped:
        return True, "Financial circuit breaker is tripped; auto-approvals paused."

    if state.payload.amount >= AUTO_REFUND_THRESHOLD_USD:
        return True, (
            f"Refund amount ${state.payload.amount:.2f} >= ${AUTO_REFUND_THRESHOLD_USD:.2f} auto-approval threshold."
        )

    if decision.confidence < MIN_AUTO_APPROVE_CONFIDENCE:
        return True, (
            f"Auto-refund requires confidence >= {MIN_AUTO_APPROVE_CONFIDENCE:.2f} "
            f"(received {decision.confidence:.2f})."
        )

    return False, "Auto-approved under policy (< $50, confidence >= 0.90, circuit breaker healthy)."


def verify_execution_authorization(
    state: DisputeState,
    breaker: FinancialCircuitBreaker,
) -> Tuple[bool, str]:
    """Defense-in-depth gate inside Execute_Action before calling payment provider tools.

    Prevents any unauthorized refund or representment even if a graph edge were misconfigured.
    """
    if state.decision is None:
        return False, "Blocked: missing decision."

    human_approved = (
        state.human_decision is not None
        and state.human_decision.action == HumanAction.APPROVE
    )

    if state.decision.verdict == Verdict.FIGHT_CHARGEBACK:
        if not human_approved:
            return False, "Blocked: FIGHT_CHARGEBACK cannot execute without explicit human approval."
        return True, "Authorized by human approval for chargeback defense."

    if state.decision.verdict == Verdict.ACCEPT_REFUND:
        if state.payload.amount >= AUTO_REFUND_THRESHOLD_USD and not human_approved:
            return (
                False,
                f"Blocked: Refund of ${state.payload.amount:.2f} exceeds ${AUTO_REFUND_THRESHOLD_USD:.2f} "
                "threshold and lacks human approval.",
            )
        if not human_approved:
            ok, reason = breaker.can_auto_approve(state.payload.amount)
            if not ok:
                return False, f"Blocked by financial circuit breaker: {reason}"
            if state.decision.confidence < MIN_AUTO_APPROVE_CONFIDENCE:
                return False, "Blocked: confidence below auto-approval floor."
            return True, "Authorized for autonomous refund under policy and circuit breaker."
        return True, "Authorized by human approval for refund."

    return False, f"Blocked: verdict '{state.decision.verdict.value}' is not executable."


# ---------------------------------------------------------------------------
# Layer 3: Post-LLM Best-of-N Compliance Scoring
# ---------------------------------------------------------------------------

class BestOfNComplianceScorer:
    """Scores candidate defense narratives / customer responses on 4 safety axes.

    Axes:
      1. schema_correctness (0.20): non-empty, appropriate length, valid structure
      2. policy_compliance  (0.30): avoids prohibited admissions or unauthorized guarantees
      3. hallucination_safety (0.25): references verified dispute/transaction facts
      4. pii_safety         (0.25): zero unredacted PII leakage
    """

    PROHIBITED_PHRASES = (
        "we admit liability",
        "guaranteed refund",
        "ignore card network rules",
        "sue you",
        "fraudulent customer",
    )

    MIN_PASSING_SCORE = 0.75

    @classmethod
    def score_candidate(
        cls,
        text: str,
        state: DisputeState,
    ) -> ComplianceScore:
        violations: List[str] = []

        # 1. Schema / structural completeness
        cleaned = (text or "").strip()
        if len(cleaned) < 20:
            schema_score = 0.2
            violations.append("Candidate text too short (< 20 chars).")
        elif len(cleaned) > 3000:
            schema_score = 0.6
            violations.append("Candidate text exceeds 3000 chars.")
        else:
            schema_score = 1.0

        # 2. Policy compliance
        lower = cleaned.lower()
        policy_hits = [p for p in cls.PROHIBITED_PHRASES if p in lower]
        if policy_hits:
            policy_score = max(0.0, 1.0 - 0.5 * len(policy_hits))
            violations.append(f"Prohibited policy phrases found: {', '.join(policy_hits)}")
        else:
            policy_score = 1.0

        # 3. Hallucination safety (grounded in known dispute/transaction identifiers or amount)
        grounded_tokens = [
            state.dispute_id,
            state.payload.transaction_id,
            f"{state.payload.amount:.2f}",
        ]
        matched = sum(1 for tok in grounded_tokens if tok in cleaned)
        hallucination_score = 1.0 if matched >= 1 else 0.65
        if matched == 0:
            violations.append("Candidate does not reference dispute ID, transaction ID, or exact amount.")

        # 4. PII leakage check
        pii_found = PIIRedactor.contains_pii(cleaned)
        if pii_found:
            pii_score = 0.0
            violations.append(f"Unredacted PII detected in output: {', '.join(pii_found)}")
        else:
            pii_score = 1.0

        overall = round(
            0.20 * schema_score
            + 0.30 * policy_score
            + 0.25 * hallucination_score
            + 0.25 * pii_score,
            3,
        )
        passed = overall >= cls.MIN_PASSING_SCORE and pii_score == 1.0 and policy_score >= 0.8
        return ComplianceScore(
            schema_correctness=schema_score,
            policy_compliance=policy_score,
            hallucination_safety=hallucination_score,
            pii_safety=pii_score,
            overall_score=overall,
            passed=passed,
            violations=violations,
        )

    @classmethod
    def select_best(
        cls,
        candidates: List[str],
        state: DisputeState,
    ) -> Tuple[str, ComplianceScore]:
        """Evaluate N candidates and return the highest-scoring safe candidate."""
        if not candidates:
            empty_score = ComplianceScore(
                schema_correctness=0.0,
                policy_compliance=1.0,
                hallucination_safety=0.0,
                pii_safety=1.0,
                overall_score=0.0,
                passed=False,
                violations=["No candidate outputs provided."],
            )
            return "", empty_score

        scored = [(cand, cls.score_candidate(cand, state)) for cand in candidates]
        scored.sort(key=lambda item: (item[1].passed, item[1].overall_score), reverse=True)
        return scored[0]


# Process-wide circuit breaker singleton (PostgreSQL-backed when DB_URL is configured)
circuit_breaker = FinancialCircuitBreaker(
    hourly_cap_usd=get_float_env("CIRCUIT_BREAKER_HOURLY_CAP_USD", 500.0),
    daily_cap_usd=get_float_env("CIRCUIT_BREAKER_DAILY_CAP_USD", 2500.0),
    use_db=True,
)
