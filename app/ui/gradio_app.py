"""Gradio Interactive Testing, Review & Audit Console mounted onto FastAPI at `/ui`.

Exposes 5 comprehensive tabs using `gr.Blocks` so every FSM flow can be tested end-to-end
without writing curl commands:
  1. Submit & Simulate Disputes — 6 one-click scenario presets + custom dispute submission
  2. Dispute Queue              — filterable table of all disputes stored in PostgreSQL
  3. Case Review & HITL Actions — full triage/evidence/policy/decision/tools + Gradio HITL,
                                  Telegram Webhook Simulator (for idempotency testing), &
                                  Stale Timeout Simulator
  4. Audit Trail                — tamper-evident SHA-256 hash-chained log + integrity check
  5. System Health & Guardrails — live DB/LLM/queue status + Financial Circuit Breaker controls
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from typing import Any, List, Tuple
import uuid

import gradio as gr
import httpx

API_BASE_URL = os.getenv("INTERNAL_API_BASE_URL", "http://127.0.0.1:8000")


def _new_dispute_id(prefix: str = "dsp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:6]}"


def _api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_BASE_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def _api_post(path: str, payload: dict[str, Any]) -> Any:
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{API_BASE_URL}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# Scenario Presets for Testing Every Engine Flow
# ---------------------------------------------------------------------------

SCENARIO_PRESETS = {
    "auto_refund": {
        "prefix": "dsp_auto",
        "transaction_id": "txn_1001",
        "customer_id": "cust_01",
        "amount": 29.99,
        "currency": "USD",
        "reason_code": "DUPLICATE_CHARGE",
        "days_ago": 5,
        "statement": (
            "My card 4532-1234-5678-9012 was charged twice! Contact me at alice@example.com "
            "or 555-867-5309 from IP 192.168.1.42."
        ),
    },
    "chargeback_fight": {
        "prefix": "dsp_fight",
        "transaction_id": "txn_1002",
        "customer_id": "cust_02",
        "amount": 249.00,
        "currency": "USD",
        "reason_code": "PRODUCT_NOT_RECEIVED",
        "days_ago": 10,
        "statement": "I never received my order package and want a chargeback.",
    },
    "conflicting_escalate": {
        "prefix": "dsp_risk",
        "transaction_id": "txn_1003",
        "customer_id": "cust_03",
        "amount": 120.50,
        "currency": "USD",
        "reason_code": "FRAUD",
        "days_ago": 7,
        "statement": "I do not recognize this charge on my card statement.",
    },
    "expired_window": {
        "prefix": "dsp_exp",
        "transaction_id": "txn_1001",
        "customer_id": "cust_01",
        "amount": 29.99,
        "currency": "USD",
        "reason_code": "DUPLICATE_CHARGE",
        "days_ago": 150,
        "statement": "Disputing a very old charge from 5 months ago.",
    },
    "unknown_txn": {
        "prefix": "dsp_unk",
        "transaction_id": "txn_unknown_999",
        "customer_id": "cust_01",
        "amount": 35.00,
        "currency": "USD",
        "reason_code": "DUPLICATE_CHARGE",
        "days_ago": 4,
        "statement": "Disputing a transaction ID that does not exist in our ledger.",
    },
    "small_refund_cb": {
        "prefix": "dsp_cb",
        "transaction_id": "txn_1005",
        "customer_id": "cust_05",
        "amount": 45.00,
        "currency": "USD",
        "reason_code": "DUPLICATE_CHARGE",
        "days_ago": 3,
        "statement": "Charged twice for my $45.00 subscription renewal.",
    },
}


def apply_preset(preset_key: str) -> Tuple[str, str, str, float, str, str, int, str]:
    p = SCENARIO_PRESETS[preset_key]
    return (
        _new_dispute_id(p["prefix"]),
        p["transaction_id"],
        p["customer_id"],
        float(p["amount"]),
        p["currency"],
        p["reason_code"],
        int(p["days_ago"]),
        p["statement"],
    )


def submit_dispute_from_ui(
    dispute_id: str,
    transaction_id: str,
    customer_id: str,
    amount: float,
    currency: str,
    reason_code: str,
    days_ago: int,
    customer_statement: str,
) -> Tuple[str, str, List[List[Any]], gr.Dropdown]:
    did = (dispute_id or "").strip() or _new_dispute_id()
    now = datetime.now(timezone.utc)
    tx_date = now - timedelta(days=int(days_ago or 0))
    payload = {
        "dispute_id": did,
        "transaction_id": (transaction_id or "").strip(),
        "customer_id": (customer_id or "").strip(),
        "amount": float(amount),
        "currency": (currency or "USD").strip().upper(),
        "reason_code": (reason_code or "OTHER").strip(),
        "customer_statement": (customer_statement or "").strip(),
        "transaction_date": tx_date.isoformat(),
        "dispute_opened_at": now.isoformat(),
    }

    try:
        res = _api_post("/webhooks/dispute", payload)
        state = res.get("state") or {}
        status = state.get("status", "UNKNOWN")
        decision = state.get("decision") or {}
        verdict = decision.get("verdict", "N/A")
        confidence = decision.get("confidence", 0.0)
        pii_counts = state.get("pii_redaction_counts") or {}
        redacted_stmt = state.get("redacted_statement", "")
        execution = state.get("execution") or {}
        history = " -> ".join(state.get("state_history") or [])
        reason = state.get("escalation_reason") or state.get("failure_reason") or execution.get("message") or "Completed"

        summary_md = (
            f"### Dispute `{did}` -> Status: **`{status}`**\n"
            f"- **FSM Path:** `{history}`\n"
            f"- **Proposed Verdict:** `{verdict}` (confidence: `{confidence:.2f}`)\n"
            f"- **Outcome / Gate Reason:** {reason}\n"
            f"- **Layer-1 PII Redacted:** `{json.dumps(pii_counts)}` -> *\"{redacted_stmt}\"*"
        )
        raw_json = json.dumps(res, indent=2)
    except Exception as exc:
        summary_md = f"### Submission Error\n`{exc}`"
        raw_json = json.dumps({"error": str(exc)}, indent=2)

    rows, dropdown = fetch_dispute_queue("ALL")
    return summary_md, raw_json, rows, dropdown


def fetch_status_banner() -> str:
    try:
        h = _api_health_raw()
        storage = h.get("storage_backend", "unknown").upper()
        llm_mode = h.get("llm_mode", "unknown").upper()
        model = h.get("gemini_model", "gemini-3.5-flash-lite")
        cb = h.get("circuit_breaker") or {}
        cb_state = "TRIPPED (Auto-Refunds Paused)" if cb.get("tripped") else "HEALTHY"
        chain = "VERIFIED" if h.get("audit_chain_valid") else "BROKEN"
        return (
            f"**Storage:** `{storage}` | **LLM Mode:** `{llm_mode}` (`{model}`) | "
            f"**Circuit Breaker:** `{cb_state}` (`${cb.get('hourly_used_usd', 0):.2f}/${cb.get('hourly_cap_usd', 500):.2f}` hr) | "
            f"**Audit Chain:** `{chain}` | **Pending HITL:** `{h.get('pending_human_queue_depth', 0)}`"
        )
    except Exception as exc:
        return f"**Status unavailable:** `{exc}`"


def _api_health_raw() -> Dict[str, Any]:
    return _api_get("/api/health")


def fetch_dispute_queue(status_filter: str) -> Tuple[List[List[Any]], gr.Dropdown]:
    params = None if status_filter == "ALL" else {"status": status_filter.lower()}
    try:
        items = _api_get("/api/disputes", params=params)
    except Exception as exc:
        return [[f"Error loading queue: {exc}", "", "", "", "", "", ""]], gr.Dropdown(choices=[])

    rows: List[List[Any]] = []
    ids: List[str] = []
    for d in items:
        did = d.get("dispute_id", "")
        ids.append(did)
        amount = d.get("payload", {}).get("amount", 0.0)
        triage_type = (d.get("triage") or {}).get("category", "N/A")
        decision = d.get("decision") or {}
        verdict = decision.get("verdict", "N/A")
        confidence = decision.get("confidence", 0.0)
        status = d.get("status", "UNKNOWN")
        node = d.get("current_node", "")
        rows.append([did, f"${amount:.2f}", triage_type, verdict, f"{confidence:.2f}", status, node])

    return rows, gr.Dropdown(choices=ids, value=ids[0] if ids else None)


def load_case_review(dispute_id: str) -> Tuple[str, str, str, str, str, str]:
    if not dispute_id:
        empty = "{}"
        return "Select a Dispute ID to inspect its full state.", empty, empty, empty, empty, empty
    try:
        case = _api_get(f"/api/disputes/{dispute_id}")
    except Exception as exc:
        err = json.dumps({"error": str(exc)}, indent=2)
        return f"Error loading `{dispute_id}`: {exc}", err, err, err, err, err

    payload = case.get("payload") or {}
    decision = case.get("decision") or {}
    execution = case.get("execution") or {}
    human = case.get("human_decision") or {}
    history = " -> ".join(case.get("state_history") or [])

    summary = (
        f"**Dispute:** `{dispute_id}` | **Status:** `{case.get('status')}` | "
        f"**Amount:** `${payload.get('amount', 0.0):.2f} {payload.get('currency', 'USD')}` | "
        f"**Transaction:** `{payload.get('transaction_id')}`\n\n"
        f"**Proposed Verdict:** `{decision.get('verdict', 'N/A')}` (conf: `{decision.get('confidence', 0.0):.2f}`) | "
        f"**Human Decision:** `{human.get('action', 'NONE')}` ({human.get('channel', '-')}) | "
        f"**Execution:** `{execution.get('action_type', 'NONE')}` (`{execution.get('provider_reference_id', '-')}`)\n\n"
        f"**FSM Path:** `{history}`"
    )

    triage_json = json.dumps(case.get("triage") or {}, indent=2)
    evidence_obj = case.get("evidence") or {}
    tool_history = evidence_obj.get("tool_call_history", [])
    evidence_clean = {k: v for k, v in evidence_obj.items() if k != "tool_call_history"}
    evidence_json = json.dumps(evidence_clean, indent=2)
    policy_json = json.dumps(case.get("policy") or {}, indent=2)
    decision_payload = {
        "decision": case.get("decision"),
        "compliance_score": case.get("compliance_score"),
        "escalation_reason": case.get("escalation_reason"),
        "failure_reason": case.get("failure_reason"),
        "human_decision": case.get("human_decision"),
        "execution": case.get("execution"),
        "pii_redaction_counts": case.get("pii_redaction_counts"),
        "redacted_statement": case.get("redacted_statement"),
    }
    decision_json = json.dumps(decision_payload, indent=2)
    tools_json = json.dumps(tool_history, indent=2)
    return summary, triage_json, evidence_json, policy_json, decision_json, tools_json


def submit_hitl_action(dispute_id: str, action: str, actor: str, notes: str) -> str:
    if not dispute_id:
        return json.dumps({"error": "Select a Dispute ID first."}, indent=2)
    endpoint = f"/api/disputes/{dispute_id}/{action.lower()}"
    try:
        res = _api_post(endpoint, {"actor": actor or "gradio_analyst", "notes": notes or None})
        return json.dumps(res, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


def simulate_telegram_callback(dispute_id: str, action: str, username: str) -> str:
    if not dispute_id:
        return json.dumps({"error": "Select a Dispute ID first."}, indent=2)
    update = {
        "callback_query": {
            "id": f"cb_{uuid.uuid4().hex[:8]}",
            "from": {"id": 987654, "username": (username or "ops_lead").lstrip("@")},
            "data": f"hitl:{dispute_id}:{action.upper()}",
        }
    }
    try:
        res = _api_post("/telegram/webhook", update)
        return json.dumps(res, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


def simulate_timeout_action(dispute_id: str, actor: str) -> str:
    if not dispute_id:
        return json.dumps({"error": "Select a Dispute ID first."}, indent=2)
    try:
        res = _api_post(
            f"/api/disputes/{dispute_id}/simulate-timeout",
            {
                "actor": actor or "ui_timeout_simulator",
                "notes": "Simulated 4-hour HITL SLA expiration from UI",
            },
        )
        return json.dumps(res, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


def load_audit_trail(dispute_id_filter: str) -> Tuple[str, List[List[Any]]]:
    target = (dispute_id_filter or "ALL").strip() or "ALL"
    try:
        data = _api_get(f"/api/disputes/{target}/audit")
    except Exception as exc:
        return f"Audit load error: {exc}", []

    integrity = (
        f"VERIFIED (SHA-256 hash chain intact — {len(data.get('entries', []))} record(s) shown)"
        if data.get("chain_valid")
        else f"INTEGRITY FAILURE: {data.get('chain_error')}"
    )
    rows = [
        [
            e.get("sequence"),
            e.get("timestamp"),
            e.get("dispute_id"),
            e.get("event_type"),
            e.get("node"),
            e.get("actor"),
            json.dumps(e.get("details", {}))[:180],
            str(e.get("entry_hash", ""))[:14] + "...",
        ]
        for e in data.get("entries", [])
    ]
    return integrity, rows


def load_system_health() -> Tuple[str, str]:
    try:
        health = _api_get("/api/health")
        return fetch_status_banner(), json.dumps(health, indent=2)
    except Exception as exc:
        return f"**Health Error:** `{exc}`", json.dumps({"error": str(exc)}, indent=2)


def trip_breaker_ui(reason: str) -> Tuple[str, str, str]:
    try:
        res = _api_post(
            "/api/admin/circuit-breaker/trip",
            {"reason": reason or "Manual circuit breaker trip from UI", "actor": "ui_admin"},
        )
        banner, health_json = load_system_health()
        return json.dumps(res, indent=2), banner, health_json
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2), fetch_status_banner(), "{}"


def reset_breaker_ui() -> Tuple[str, str, str]:
    try:
        res = _api_post(
            "/api/admin/circuit-breaker/reset",
            {"actor": "ui_admin", "notes": "Reset circuit breaker from UI"},
        )
        banner, health_json = load_system_health()
        return json.dumps(res, indent=2), banner, health_json
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2), fetch_status_banner(), "{}"


def run_timeout_sweep_ui() -> Tuple[str, str, str]:
    try:
        res = _api_post("/api/admin/check-timeouts", {})
        banner, health_json = load_system_health()
        return json.dumps(res, indent=2), banner, health_json
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2), fetch_status_banner(), "{}"


def build_gradio_dashboard() -> gr.Blocks:
    """Build the full 5-tab Gradio Testing, Review & Audit Console."""
    with gr.Blocks(title="Autonomous Payment Dispute Engine — Testing & Audit Console") as demo:
        gr.Markdown(
            "# Autonomous Payment Dispute & Chargeback Resolution Engine\n"
            "End-to-End Flow Simulator, Human-in-the-Loop Review Console, Tamper-Evident Audit Trail & System Health"
        )
        status_banner = gr.Markdown("Loading live engine status...")

        # ------------------------------------------------------------------
        # Tab 1: Submit & Simulate Disputes (Test All Flows)
        # ------------------------------------------------------------------
        with gr.Tab("1. Submit & Test Disputes"):
            gr.Markdown(
                "### Quick Scenario Presets\n"
                "Click any preset below to pre-fill a test payload for that exact engine flow, then click **Submit Dispute to Engine**."
            )
            with gr.Row():
                btn_auto = gr.Button("1. Auto-Refund (< $50 + PII)", variant="secondary")
                btn_fight = gr.Button("2. Chargeback Fight (HITL)", variant="secondary")
                btn_risk = gr.Button("3. Conflicting / High-Risk (HITL)", variant="secondary")
            with gr.Row():
                btn_expired = gr.Button("4. Layer-1 Fail: Expired (>120d)", variant="secondary")
                btn_unknown = gr.Button("5. Layer-1 Fail: Unknown Txn", variant="secondary")
                btn_cb_small = gr.Button("6. Small Refund #2 ($45, Circuit Breaker)", variant="secondary")

            with gr.Row():
                sub_dispute_id = gr.Textbox(value=_new_dispute_id("dsp_auto"), label="Dispute ID")
                btn_gen_id = gr.Button("New Unique ID", scale=0)
                sub_txn_id = gr.Textbox(value="txn_1001", label="Transaction ID (Known: txn_1001..txn_1005)")
                sub_cust_id = gr.Textbox(value="cust_01", label="Customer ID (Known: cust_01..cust_05)")

            with gr.Row():
                sub_amount = gr.Number(value=29.99, label="Amount (USD)")
                sub_currency = gr.Textbox(value="USD", label="Currency")
                sub_reason = gr.Dropdown(
                    choices=[
                        "DUPLICATE_CHARGE",
                        "PRODUCT_NOT_RECEIVED",
                        "FRAUD",
                        "CREDIT_NOT_PROCESSED",
                        "SUBSCRIPTION_CANCELED",
                        "PRODUCT_UNACCEPTABLE",
                        "OTHER",
                    ],
                    value="DUPLICATE_CHARGE",
                    allow_custom_value=True,
                    label="Reason Code",
                )
                sub_days_ago = gr.Number(value=5, precision=0, label="Transaction Age (Days Ago)")

            sub_statement = gr.Textbox(
                value=SCENARIO_PRESETS["auto_refund"]["statement"],
                lines=2,
                label="Customer Statement (include PAN/email/phone/IP to verify Layer-1 PII redaction)",
            )

            submit_btn = gr.Button("Submit Dispute to Engine", variant="primary")
            submit_summary = gr.Markdown("Submit a dispute above to see its FSM route, PII redaction, and outcome.")
            submit_json = gr.Code(label="Raw Ingestion Response", language="json")

        # ------------------------------------------------------------------
        # Tab 2: Dispute Queue
        # ------------------------------------------------------------------
        with gr.Tab("2. Dispute Queue"):
            with gr.Row():
                status_filter = gr.Dropdown(
                    choices=["ALL", "PENDING", "RESOLVED", "ESCALATED", "FAILED"],
                    value="ALL",
                    label="Status Filter",
                )
                refresh_queue_btn = gr.Button("Refresh Queue", variant="primary")
            queue_table = gr.Dataframe(
                headers=["Dispute ID", "Amount", "Category", "Proposed Verdict", "Confidence", "Status", "Current Node"],
                interactive=False,
                label="Disputes (Persisted in PostgreSQL when DB_URL is configured)",
            )

        # ------------------------------------------------------------------
        # Tab 3: Case Review & HITL Actions
        # ------------------------------------------------------------------
        with gr.Tab("3. Case Review & HITL Actions"):
            with gr.Row():
                case_selector = gr.Dropdown(choices=[], label="Select Dispute ID", allow_custom_value=True)
                refresh_ids_btn = gr.Button("Refresh IDs", scale=0)
                load_case_btn = gr.Button("Load Case Details", variant="primary")

            case_summary_md = gr.Markdown("Select a Dispute ID and click **Load Case Details**.")

            with gr.Row():
                triage_box = gr.Code(label="Gemini Triage Output", language="json")
                policy_box = gr.Code(label="Deterministic Policy Check", language="json")

            with gr.Row():
                evidence_box = gr.Code(label="Gathered Evidence", language="json")
                decision_box = gr.Code(label="Decision, Compliance Score & Execution", language="json")

            tool_history_box = gr.Code(label="Read-Only Tool-Call History", language="json")

            gr.Markdown("### Channel A: Gradio HITL Action Panel (Shared Idempotent Resume)")
            with gr.Row():
                actor_input = gr.Textbox(value="risk_analyst_1", label="Reviewer Actor ID")
                notes_input = gr.Textbox(placeholder="Optional audit justification...", label="Review Notes")
            with gr.Row():
                approve_btn = gr.Button("Approve (Gradio)", variant="primary")
                reject_btn = gr.Button("Reject (Gradio)", variant="stop")
                escalate_btn = gr.Button("Escalate to Specialist (Gradio)", variant="secondary")

            gr.Markdown(
                "### Channel B: Telegram Webhook & Timeout Simulators\n"
                "Test the Telegram inline-keyboard callback (`POST /telegram/webhook`), cross-channel idempotency "
                "(approve in Telegram then click Gradio Approve), or simulate a 4-hour HITL SLA timeout (`Stale_Escalation`)."
            )
            with gr.Row():
                tg_username = gr.Textbox(value="ops_lead", label="Simulated Telegram Username")
                tg_approve_btn = gr.Button("Simulate Telegram Approve", variant="primary")
                tg_reject_btn = gr.Button("Simulate Telegram Reject", variant="stop")
                tg_escalate_btn = gr.Button("Simulate Telegram Escalate", variant="secondary")
                sim_timeout_btn = gr.Button("Simulate 4h HITL Timeout (Stale_Escalation)", variant="secondary")

            hitl_result_box = gr.Code(label="HITL Resume / Webhook Outcome", language="json")

        # ------------------------------------------------------------------
        # Tab 4: Tamper-Evident Audit Trail
        # ------------------------------------------------------------------
        with gr.Tab("4. Audit Trail"):
            with gr.Row():
                audit_filter = gr.Textbox(value="ALL", label="Filter by Dispute ID (or ALL)")
                refresh_audit_btn = gr.Button("Refresh Audit Trail", variant="primary")
            chain_status_md = gr.Textbox(label="SHA-256 Hash-Chain Integrity Status", interactive=False)
            audit_table = gr.Dataframe(
                headers=["Seq", "Timestamp", "Dispute ID", "Event", "Node", "Actor", "Details", "Hash"],
                interactive=False,
                label="Tamper-Evident Audit Log",
            )

        # ------------------------------------------------------------------
        # Tab 5: System Health & Guardrail Controls
        # ------------------------------------------------------------------
        with gr.Tab("5. System Health & Guardrails"):
            with gr.Row():
                refresh_health_btn = gr.Button("Refresh System Health", variant="primary")
                sweep_timeouts_btn = gr.Button("Run Stale Timeout Sweep", variant="secondary")

            gr.Markdown("### Financial Circuit Breaker Test Controls")
            with gr.Row():
                cb_reason_input = gr.Textbox(
                    value="Simulated hourly refund cap breach for UI testing",
                    label="Trip Reason",
                )
                trip_cb_btn = gr.Button("Trip Circuit Breaker (Pause Auto-Refunds)", variant="stop")
                reset_cb_btn = gr.Button("Reset Circuit Breaker", variant="secondary")

            guardrail_action_box = gr.Code(label="Guardrail Action Result", language="json")
            health_box = gr.Code(
                label="Live System Health (PostgreSQL, LLM Mode, Queue Depth, Timeouts & Circuit Breaker)",
                language="json",
            )

        # ------------------------------------------------------------------
        # Event Wiring
        # ------------------------------------------------------------------
        preset_outputs = [
            sub_dispute_id,
            sub_txn_id,
            sub_cust_id,
            sub_amount,
            sub_currency,
            sub_reason,
            sub_days_ago,
            sub_statement,
        ]
        btn_auto.click(fn=lambda: apply_preset("auto_refund"), outputs=preset_outputs)
        btn_fight.click(fn=lambda: apply_preset("chargeback_fight"), outputs=preset_outputs)
        btn_risk.click(fn=lambda: apply_preset("conflicting_escalate"), outputs=preset_outputs)
        btn_expired.click(fn=lambda: apply_preset("expired_window"), outputs=preset_outputs)
        btn_unknown.click(fn=lambda: apply_preset("unknown_txn"), outputs=preset_outputs)
        btn_cb_small.click(fn=lambda: apply_preset("small_refund_cb"), outputs=preset_outputs)
        btn_gen_id.click(fn=lambda: _new_dispute_id("dsp"), outputs=[sub_dispute_id])

        submit_btn.click(
            fn=submit_dispute_from_ui,
            inputs=[
                sub_dispute_id,
                sub_txn_id,
                sub_cust_id,
                sub_amount,
                sub_currency,
                sub_reason,
                sub_days_ago,
                sub_statement,
            ],
            outputs=[submit_summary, submit_json, queue_table, case_selector],
        ).then(fn=fetch_status_banner, outputs=[status_banner])

        refresh_queue_btn.click(
            fn=fetch_dispute_queue,
            inputs=[status_filter],
            outputs=[queue_table, case_selector],
        ).then(fn=fetch_status_banner, outputs=[status_banner])

        refresh_ids_btn.click(
            fn=lambda: fetch_dispute_queue("ALL")[1],
            outputs=[case_selector],
        )

        case_outputs = [case_summary_md, triage_box, evidence_box, policy_box, decision_box, tool_history_box]
        load_case_btn.click(fn=load_case_review, inputs=[case_selector], outputs=case_outputs)

        approve_btn.click(
            fn=lambda did, actor, notes: submit_hitl_action(did, "approve", actor, notes),
            inputs=[case_selector, actor_input, notes_input],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        reject_btn.click(
            fn=lambda did, actor, notes: submit_hitl_action(did, "reject", actor, notes),
            inputs=[case_selector, actor_input, notes_input],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        escalate_btn.click(
            fn=lambda did, actor, notes: submit_hitl_action(did, "escalate", actor, notes),
            inputs=[case_selector, actor_input, notes_input],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        tg_approve_btn.click(
            fn=lambda did, user: simulate_telegram_callback(did, "APPROVE", user),
            inputs=[case_selector, tg_username],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        tg_reject_btn.click(
            fn=lambda did, user: simulate_telegram_callback(did, "REJECT", user),
            inputs=[case_selector, tg_username],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        tg_escalate_btn.click(
            fn=lambda did, user: simulate_telegram_callback(did, "ESCALATE", user),
            inputs=[case_selector, tg_username],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        sim_timeout_btn.click(
            fn=simulate_timeout_action,
            inputs=[case_selector, actor_input],
            outputs=[hitl_result_box],
        ).then(fn=load_case_review, inputs=[case_selector], outputs=case_outputs).then(
            fn=fetch_status_banner, outputs=[status_banner]
        )

        refresh_audit_btn.click(
            fn=load_audit_trail,
            inputs=[audit_filter],
            outputs=[chain_status_md, audit_table],
        )

        refresh_health_btn.click(
            fn=load_system_health,
            inputs=[],
            outputs=[status_banner, health_box],
        )

        trip_cb_btn.click(
            fn=trip_breaker_ui,
            inputs=[cb_reason_input],
            outputs=[guardrail_action_box, status_banner, health_box],
        )
        reset_cb_btn.click(
            fn=reset_breaker_ui,
            inputs=[],
            outputs=[guardrail_action_box, status_banner, health_box],
        )
        sweep_timeouts_btn.click(
            fn=run_timeout_sweep_ui,
            inputs=[],
            outputs=[guardrail_action_box, status_banner, health_box],
        )

        # Auto-load live status, queue, audit trail, and health when the UI opens
        demo.load(fn=fetch_status_banner, outputs=[status_banner])
        demo.load(fn=lambda: fetch_dispute_queue("ALL"), outputs=[queue_table, case_selector])
        demo.load(fn=lambda: load_audit_trail("ALL"), outputs=[chain_status_md, audit_table])
        demo.load(fn=load_system_health, outputs=[status_banner, health_box])

    return demo
