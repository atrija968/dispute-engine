"""Google Gemini LLM configuration — the sole permitted LLM provider.

Uses `ChatGoogleGenerativeAI` from `langchain-google-genai` exclusively with:
- Structured Pydantic outputs via `.with_structured_output(...)` (no free-text parsing)
- `temperature=0.0` on triage and decision nodes for deterministic behavior
- Explicit Gemini safety settings blocking harmful content
- Mandatory PII redaction before every LLM invocation

When `LLM_MODE=mock` (or `LLM_MODE=auto` without a configured `GOOGLE_API_KEY`),
uses a deterministic local simulator so every FSM & UI flow can be tested offline
before adding a live Gemini API key.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from app.config import get_gemini_model, get_google_api_key, resolve_llm_mode
from app.guardrails import PIIRedactor
from app.state import (
    DecisionResult,
    DisputeCategory,
    PriorityLevel,
    TriageResult,
    Verdict,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = get_gemini_model()


def build_gemini_llm(
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> Any:
    """Instantiate ChatGoogleGenerativeAI with deterministic settings and safety blocks."""
    from langchain_google_genai import ChatGoogleGenerativeAI, HarmBlockThreshold, HarmCategory

    api_key = get_google_api_key()
    if not api_key or api_key.lower() in {"your-gemini-api-key", "changeme", "replace-me"}:
        raise EnvironmentError(
            "GOOGLE_API_KEY environment variable is required to invoke Google Gemini."
        )

    safety_settings = {
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    }

    return ChatGoogleGenerativeAI(
        model=model or get_gemini_model(),
        google_api_key=api_key,
        temperature=temperature,
        safety_settings=safety_settings,
        max_retries=2,
    )


def get_triage_chain(llm: Optional[Any] = None) -> Any:
    """Return a Gemini runnable bound to the TriageResult Pydantic schema."""
    client = llm or build_gemini_llm(temperature=0.0)
    return client.with_structured_output(TriageResult)


def get_decision_chain(llm: Optional[Any] = None) -> Any:
    """Return a Gemini runnable bound to the DecisionResult Pydantic schema."""
    client = llm or build_gemini_llm(temperature=0.0)
    return client.with_structured_output(DecisionResult)


# ---------------------------------------------------------------------------
# Deterministic Local Simulator (used only when LLM_MODE resolves to 'mock')
# ---------------------------------------------------------------------------


def _simulate_triage(
    dispute_id: str,
    amount: float,
    currency: str,
    reason_code: str,
    redacted_statement: str,
) -> TriageResult:
    rc = reason_code.upper()
    if "DUPLICATE" in rc:
        category = DisputeCategory.DUPLICATE
        shipping = False
        risk_indicators = ["duplicate_billing_claim"]
    elif "PRODUCT_NOT_RECEIVED" in rc or "NOT_RECEIVED" in rc:
        category = DisputeCategory.PRODUCT_NOT_RECEIVED
        shipping = True
        risk_indicators = ["delivery_dispute"]
    elif "FRAUD" in rc or "UNAUTHORIZED" in rc:
        category = DisputeCategory.FRAUD
        shipping = True
        risk_indicators = ["unauthorized_claim", "potential_account_takeover"]
    elif "CREDIT" in rc:
        category = DisputeCategory.CREDIT_NOT_PROCESSED
        shipping = False
        risk_indicators = ["refund_delay_claim"]
    elif "SUBSCRIPTION" in rc:
        category = DisputeCategory.SUBSCRIPTION_CANCELED
        shipping = False
        risk_indicators = ["recurring_billing_dispute"]
    elif "UNACCEPTABLE" in rc:
        category = DisputeCategory.PRODUCT_UNACCEPTABLE
        shipping = True
        risk_indicators = ["merchandise_quality_claim"]
    else:
        category = DisputeCategory.OTHER
        shipping = False
        risk_indicators = []

    if amount >= 200 or category == DisputeCategory.FRAUD:
        priority = PriorityLevel.HIGH
    elif amount >= 50:
        priority = PriorityLevel.MEDIUM
    else:
        priority = PriorityLevel.LOW

    return TriageResult(
        category=category,
        priority=priority,
        summary=(
            f"[Simulator] Classified {dispute_id} (${amount:.2f} {currency}) as {category.value}: "
            f"{redacted_statement[:180]}"
        ),
        requires_shipping_evidence=shipping,
        risk_indicators=risk_indicators,
    )


def _simulate_decision(
    dispute_id: str,
    amount: float,
    currency: str,
    triage_dict: Dict[str, Any],
    evidence_dict: Dict[str, Any],
    policy_dict: Dict[str, Any],
) -> DecisionResult:
    tx_logs = evidence_dict.get("transaction_logs") or {}
    shipping = evidence_dict.get("shipping_tracking") or {}
    risk = evidence_dict.get("risk_assessment") or {}
    tx_id = str(tx_logs.get("transaction_id", "unknown_txn"))
    conflicting = bool(evidence_dict.get("conflicting_signals", False))
    is_repeat = bool(policy_dict.get("is_repeat_disputer", False))

    # Case 1: Conflicting signals, high fraud risk, or repeat disputer -> Escalate
    if conflicting or risk.get("risk_band") == "HIGH" or is_repeat:
        return DecisionResult(
            verdict=Verdict.ESCALATE_TO_HUMAN,
            confidence=0.58,
            rationale=(
                f"[Simulator] Conflicting risk/transaction signals for {dispute_id} ({tx_id}): "
                f"risk_band={risk.get('risk_band')}, repeat_disputer={is_repeat}, "
                f"conflicting_signals={conflicting}. Escalating for specialist review."
            ),
            ambiguous_evidence=True,
            customer_response=(
                f"Dispute {dispute_id} for transaction {tx_id} (${amount:.2f} {currency}) "
                "is under specialist review. We will provide an update once verification completes."
            ),
        )

    # Case 2: Strong representment evidence (signed delivery + 3DS authenticated) -> Fight
    if shipping.get("signed_delivery") is True and tx_logs.get("three_ds_authenticated") is True:
        tracking = shipping.get("tracking_number", "N/A")
        carrier = shipping.get("carrier", "carrier")
        return DecisionResult(
            verdict=Verdict.FIGHT_CHARGEBACK,
            confidence=0.92,
            rationale=(
                f"[Simulator] Strong compelling evidence for {dispute_id} ({tx_id}): "
                f"3DS authenticated, AVS/CVV matched, and {carrier} signed delivery confirmed "
                f"(tracking {tracking}). Recommending chargeback representment."
            ),
            ambiguous_evidence=False,
            defense_narrative=(
                f"Representment package for dispute {dispute_id} (transaction {tx_id}, "
                f"amount ${amount:.2f} {currency}): Transaction passed 3D-Secure authentication "
                f"with AVS and CVV match, and {carrier} tracking {tracking} confirms signed "
                "delivery to the verified cardholder address."
            ),
        )

    # Case 3: Verified duplicate charge or low-risk refund -> Accept Refund
    if tx_logs.get("duplicate_charge_detected") is True or amount < 50.0:
        return DecisionResult(
            verdict=Verdict.ACCEPT_REFUND,
            confidence=0.95,
            rationale=(
                f"[Simulator] Gateway logs confirm duplicate charge / clear refund eligibility for "
                f"{dispute_id} ({tx_id}, ${amount:.2f} {currency}) with low fraud risk "
                f"({risk.get('risk_score')}). Recommending refund."
            ),
            ambiguous_evidence=False,
            customer_response=(
                f"Resolution notice for dispute {dispute_id} (transaction {tx_id}, "
                f"amount ${amount:.2f} {currency}): A refund has been approved following "
                "verification of gateway billing records."
            ),
        )

    # Case 4: High-value non-fight refund (will pause at Human_Approval_Gate due to >= $50 cap)
    return DecisionResult(
        verdict=Verdict.ACCEPT_REFUND,
        confidence=0.91,
        rationale=(
            f"[Simulator] Insufficient compelling evidence to contest {dispute_id} ({tx_id}, "
            f"${amount:.2f} {currency}). Recommending refund subject to human approval."
        ),
        ambiguous_evidence=False,
        customer_response=(
            f"Resolution notice for dispute {dispute_id} (transaction {tx_id}, "
            f"amount ${amount:.2f} {currency}): Your refund request is pending final authorization."
        ),
    )


def classify_dispute_with_gemini(
    dispute_id: str,
    amount: float,
    currency: str,
    reason_code: str,
    customer_statement: str,
    llm: Optional[Any] = None,
) -> TriageResult:
    """Invoke Gemini structured output for dispute classification (with mandatory PII redaction)."""
    redacted_statement, _ = PIIRedactor.redact_text(customer_statement)

    if llm is None and resolve_llm_mode() == "mock":
        logger.info("LLM_MODE=mock: simulating triage for %s", dispute_id)
        return _simulate_triage(dispute_id, amount, currency, reason_code, redacted_statement)

    from langchain_core.messages import HumanMessage, SystemMessage

    chain = get_triage_chain(llm=llm)
    messages = [
        SystemMessage(
            content=(
                "You are a senior payment dispute triage classifier. "
                "Classify the incoming payment dispute strictly into the provided schema. "
                "Never invent facts not present in the payload. "
                "Set requires_shipping_evidence=true for physical goods or Product Not Received disputes."
            )
        ),
        HumanMessage(
            content=(
                f"Dispute ID: {dispute_id}\n"
                f"Amount: {amount:.2f} {currency}\n"
                f"Network Reason Code: {reason_code}\n"
                f"Redacted Customer Statement: {redacted_statement}"
            )
        ),
    ]
    return chain.invoke(messages)


def decide_dispute_with_gemini(
    dispute_id: str,
    amount: float,
    currency: str,
    triage_dict: Dict[str, Any],
    evidence_dict: Dict[str, Any],
    policy_dict: Dict[str, Any],
    llm: Optional[Any] = None,
) -> DecisionResult:
    """Invoke Gemini (temperature=0) to synthesize redacted evidence + policy into DecisionResult."""
    redacted_evidence, _ = PIIRedactor.redact_dict(evidence_dict)

    if llm is None and resolve_llm_mode() == "mock":
        logger.info("LLM_MODE=mock: simulating decision for %s", dispute_id)
        return _simulate_decision(
            dispute_id=dispute_id,
            amount=amount,
            currency=currency,
            triage_dict=triage_dict,
            evidence_dict=redacted_evidence,
            policy_dict=policy_dict,
        )

    from langchain_core.messages import HumanMessage, SystemMessage

    chain = get_decision_chain(llm=llm)
    messages = [
        SystemMessage(
            content=(
                "You are an autonomous payment dispute decision engine. "
                "Evaluate the redacted evidence and deterministic policy check results. "
                "Choose exactly one verdict: ACCEPT_REFUND, FIGHT_CHARGEBACK, or ESCALATE_TO_HUMAN. "
                "Rules: "
                "1) If evidence is conflicting, incomplete, or ambiguous, set ambiguous_evidence=true "
                "   and verdict=ESCALATE_TO_HUMAN. "
                "2) Never include raw PII in rationale, defense_narrative, or customer_response. "
                "3) Reference the dispute_id and transaction_id in any defense_narrative or customer_response. "
                "4) You are ONLY proposing a verdict; you cannot execute refunds or representments."
            )
        ),
        HumanMessage(
            content=(
                f"Dispute ID: {dispute_id}\n"
                f"Disputed Amount: {amount:.2f} {currency}\n"
                f"Triage Summary:\n{json.dumps(triage_dict, default=str, indent=2)}\n\n"
                f"Redacted Evidence:\n{json.dumps(redacted_evidence, default=str, indent=2)}\n\n"
                f"Deterministic Policy Check:\n{json.dumps(policy_dict, default=str, indent=2)}"
            )
        ),
    ]
    return chain.invoke(messages)


def generate_narrative_candidates(
    base_narrative: str,
    dispute_id: str,
    transaction_id: str,
    amount: float,
    verdict: str,
    n: int = 3,
    llm: Optional[Any] = None,
) -> List[str]:
    """Generate N candidate narratives for Layer-3 Best-of-N compliance scoring.

    Uses the primary deterministic draft plus concise compliant refinements so the
    BestOfNComplianceScorer can select the highest-scoring safe output.
    """
    candidates: List[str] = []
    if base_narrative and base_narrative.strip():
        candidates.append(base_narrative.strip())

    # Deterministic grounded fallback candidate guaranteed to cite verified IDs and zero PII
    grounded_template = (
        f"Resolution notice for dispute {dispute_id} (transaction {transaction_id}, "
        f"amount ${amount:.2f}): Based on verified transaction logs, delivery records, "
        f"and card-network policy review, the proposed action is {verdict}. "
        f"All supporting evidence is archived in our audit ledger."
    )
    candidates.append(grounded_template)

    if llm is not None and len(candidates) < n:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            prompt = [
                SystemMessage(
                    content=(
                        "Rewrite the following payment dispute response to be concise, factual, "
                        "policy-compliant, and free of any PII or liability admissions. "
                        f"Must explicitly cite dispute {dispute_id} and transaction {transaction_id}."
                    )
                ),
                HumanMessage(content=base_narrative or grounded_template),
            ]
            resp = llm.invoke(prompt)
            text = getattr(resp, "content", str(resp)).strip()
            if text:
                candidates.append(text)
        except Exception:
            pass

    return candidates[:n]
