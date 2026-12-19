"""LangChain @tool definitions for evidence gathering and payment provider execution.

CRITICAL GUARDRAIL SEPARATION:
- EVIDENCE_TOOLS (read-only): Exposed to the Gather_Evidence node. All input schemas
  use explicit flat Pydantic fields (no Union types, no untyped dict properties) to
  comply with Google Gemini function-calling schema restrictions.
- EXECUTION_TOOLS (state-mutating): `issue_refund_tool` and `submit_chargeback_defense_tool`
  are NEVER bound to Gemini. They are invoked exclusively by the deterministic
  `Execute_Action` FSM node after policy checks, circuit breaker checks, and (where
  required) verified human approval.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict
import uuid

from langchain_core.tools import tool
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Explicit Flat Schemas (Gemini function-schema compliant: no Union / Dict)
# ---------------------------------------------------------------------------


class TransactionLookupInput(BaseModel):
    transaction_id: str = Field(..., description="Unique payment transaction identifier")


class CustomerHistoryInput(BaseModel):
    customer_id: str = Field(..., description="Unique customer account identifier")


class ShippingTrackingInput(BaseModel):
    transaction_id: str = Field(..., description="Transaction ID linked to the shipment")


class RiskScoreInput(BaseModel):
    transaction_id: str = Field(..., description="Transaction ID to evaluate for fraud risk")
    customer_id: str = Field(..., description="Customer ID associated with the transaction")


class IssueRefundInput(BaseModel):
    dispute_id: str = Field(..., description="Dispute identifier")
    transaction_id: str = Field(..., description="Original payment transaction identifier")
    amount_usd: float = Field(..., gt=0.0, description="Refund amount in USD")
    reason: str = Field(..., description="Audit reason for issuing refund")


class SubmitDefenseInput(BaseModel):
    dispute_id: str = Field(..., description="Dispute identifier")
    transaction_id: str = Field(..., description="Original payment transaction identifier")
    defense_narrative: str = Field(..., description="Compliance-scored representment narrative")


# ---------------------------------------------------------------------------
# Mock Backing Data (replace with live PSP / OMS / Risk API clients in prod)
# ---------------------------------------------------------------------------

_MOCK_TRANSACTIONS: Dict[str, Dict[str, Any]] = {
    "txn_1001": {
        "transaction_id": "txn_1001",
        "amount_usd": 29.99,
        "status": "SETTLED",
        "avs_match": True,
        "cvv_match": True,
        "three_ds_authenticated": False,
        "duplicate_charge_detected": True,
        "ip_country": "US",
        "billing_country": "US",
    },
    "txn_1002": {
        "transaction_id": "txn_1002",
        "amount_usd": 249.00,
        "status": "SETTLED",
        "avs_match": True,
        "cvv_match": True,
        "three_ds_authenticated": True,
        "duplicate_charge_detected": False,
        "ip_country": "US",
        "billing_country": "US",
    },
    "txn_1003": {
        "transaction_id": "txn_1003",
        "amount_usd": 120.50,
        "status": "SETTLED",
        "avs_match": False,
        "cvv_match": True,
        "three_ds_authenticated": False,
        "duplicate_charge_detected": False,
        "ip_country": "GB",
        "billing_country": "US",
    },
    "txn_1004": {
        "transaction_id": "txn_1004",
        "amount_usd": 19.50,
        "status": "SETTLED",
        "avs_match": True,
        "cvv_match": True,
        "three_ds_authenticated": False,
        "duplicate_charge_detected": True,
        "ip_country": "US",
        "billing_country": "US",
    },
    "txn_1005": {
        "transaction_id": "txn_1005",
        "amount_usd": 45.00,
        "status": "SETTLED",
        "avs_match": True,
        "cvv_match": True,
        "three_ds_authenticated": False,
        "duplicate_charge_detected": True,
        "ip_country": "US",
        "billing_country": "US",
    },
}

_MOCK_CUSTOMERS: Dict[str, Dict[str, Any]] = {
    "cust_01": {
        "customer_id": "cust_01",
        "account_age_days": 410,
        "lifetime_value_usd": 1420.00,
        "prior_orders": 18,
        "prior_disputes_12m": 0,
        "vip_tier": "GOLD",
    },
    "cust_02": {
        "customer_id": "cust_02",
        "account_age_days": 95,
        "lifetime_value_usd": 249.00,
        "prior_orders": 1,
        "prior_disputes_12m": 0,
        "vip_tier": "STANDARD",
    },
    "cust_03": {
        "customer_id": "cust_03",
        "account_age_days": 14,
        "lifetime_value_usd": 120.50,
        "prior_orders": 1,
        "prior_disputes_12m": 3,
        "vip_tier": "STANDARD",
    },
    "cust_04": {
        "customer_id": "cust_04",
        "account_age_days": 220,
        "lifetime_value_usd": 640.00,
        "prior_orders": 9,
        "prior_disputes_12m": 0,
        "vip_tier": "SILVER",
    },
    "cust_05": {
        "customer_id": "cust_05",
        "account_age_days": 300,
        "lifetime_value_usd": 880.00,
        "prior_orders": 12,
        "prior_disputes_12m": 0,
        "vip_tier": "SILVER",
    },
}

_MOCK_SHIPPING: Dict[str, Dict[str, Any]] = {
    "txn_1001": {"carrier": "N/A", "status": "DIGITAL_GOOD", "signed_delivery": False},
    "txn_1002": {
        "carrier": "UPS",
        "tracking_number": "1Z999AA10123456784",
        "status": "DELIVERED",
        "signed_delivery": True,
        "delivered_at": "2026-12-01T15:22:00Z",
    },
    "txn_1003": {
        "carrier": "FedEx",
        "tracking_number": "784512963210",
        "status": "IN_TRANSIT_DELAYED",
        "signed_delivery": False,
    },
    "txn_1004": {"carrier": "N/A", "status": "DIGITAL_GOOD", "signed_delivery": False},
    "txn_1005": {"carrier": "N/A", "status": "DIGITAL_GOOD", "signed_delivery": False},
}

_MOCK_RISK: Dict[str, Dict[str, Any]] = {
    "txn_1001": {"risk_score": 0.12, "risk_band": "LOW", "device_fingerprint_match": True},
    "txn_1002": {"risk_score": 0.18, "risk_band": "LOW", "device_fingerprint_match": True},
    "txn_1003": {"risk_score": 0.84, "risk_band": "HIGH", "device_fingerprint_match": False},
    "txn_1004": {"risk_score": 0.09, "risk_band": "LOW", "device_fingerprint_match": True},
    "txn_1005": {"risk_score": 0.15, "risk_band": "LOW", "device_fingerprint_match": True},
}


# ---------------------------------------------------------------------------
# Read-Only Evidence Tools (Safe for Gather_Evidence node)
# ---------------------------------------------------------------------------


@tool("get_transaction_logs", args_schema=TransactionLookupInput)
def get_transaction_logs(transaction_id: str) -> Dict[str, Any]:
    """Fetch payment gateway authorization, settlement, AVS/CVV, and duplicate-charge logs."""
    return _MOCK_TRANSACTIONS.get(
        transaction_id,
        {"transaction_id": transaction_id, "status": "NOT_FOUND", "duplicate_charge_detected": False},
    )


@tool("get_customer_history", args_schema=CustomerHistoryInput)
def get_customer_history(customer_id: str) -> Dict[str, Any]:
    """Fetch customer account age, lifetime value (LTV), order count, and prior dispute count."""
    return _MOCK_CUSTOMERS.get(
        customer_id,
        {
            "customer_id": customer_id,
            "account_age_days": 0,
            "lifetime_value_usd": 0.0,
            "prior_orders": 0,
            "prior_disputes_12m": 0,
            "vip_tier": "UNKNOWN",
        },
    )


@tool("get_shipping_tracking", args_schema=ShippingTrackingInput)
def get_shipping_tracking(transaction_id: str) -> Dict[str, Any]:
    """Fetch carrier tracking status and signed proof-of-delivery metadata for a transaction."""
    return _MOCK_SHIPPING.get(
        transaction_id,
        {"carrier": "UNKNOWN", "status": "NO_SHIPMENT_RECORD", "signed_delivery": False},
    )


@tool("get_risk_score", args_schema=RiskScoreInput)
def get_risk_score(transaction_id: str, customer_id: str) -> Dict[str, Any]:
    """Fetch fraud risk score (0.0–1.0), risk band, and device fingerprint match status."""
    return _MOCK_RISK.get(
        transaction_id,
        {"risk_score": 0.50, "risk_band": "MEDIUM", "device_fingerprint_match": False},
    )


EVIDENCE_TOOLS = [
    get_transaction_logs,
    get_customer_history,
    get_shipping_tracking,
    get_risk_score,
]


# ---------------------------------------------------------------------------
# Deterministic Execution Tools (NEVER bound to Gemini!)
# ---------------------------------------------------------------------------


@tool("issue_refund_tool", args_schema=IssueRefundInput)
def issue_refund_tool(
    dispute_id: str,
    transaction_id: str,
    amount_usd: float,
    reason: str,
) -> Dict[str, Any]:
    """Execute a refund against the payment processor API. Only callable by Execute_Action."""
    ref_id = f"ref_{uuid.uuid4().hex[:12]}"
    return {
        "executed": True,
        "action_type": "REFUND",
        "dispute_id": dispute_id,
        "transaction_id": transaction_id,
        "amount_refunded_usd": round(amount_usd, 2),
        "provider_reference_id": ref_id,
        "reason": reason,
        "executed_at": datetime.now(timezone.utc).isoformat(),
    }


@tool("submit_chargeback_defense_tool", args_schema=SubmitDefenseInput)
def submit_chargeback_defense_tool(
    dispute_id: str,
    transaction_id: str,
    defense_narrative: str,
) -> Dict[str, Any]:
    """Submit a representment defense package to the card network. Only callable by Execute_Action."""
    ref_id = f"rep_{uuid.uuid4().hex[:12]}"
    return {
        "executed": True,
        "action_type": "SUBMIT_DEFENSE",
        "dispute_id": dispute_id,
        "transaction_id": transaction_id,
        "provider_reference_id": ref_id,
        "narrative_length": len(defense_narrative),
        "executed_at": datetime.now(timezone.utc).isoformat(),
    }
