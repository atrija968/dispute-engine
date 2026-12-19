# Architectural Blueprint: Autonomous Payment Dispute & Chargeback Resolution Engine

## 1. System Overview & Non-Negotiable Stack

The engine is designed as a **deterministic Finite State Machine (FSM)** rather than an unbounded autonomous agent. Every inbound payment dispute is guaranteed to terminate in one of three auditable terminal states: `RESOLVED`, `ESCALATED`, or `FAILED`.

| Layer | Technology | Enforcement / Role |
| :--- | :--- | :--- |
| **Orchestration** | LangGraph (`StateGraph` + Checkpointer) | Deterministic FSM, `interrupt()` HITL pause, `Command(resume=...)`, `recursion_limit=25` |
| **Agent Framework** | LangChain (`@tool`, `.with_structured_output`) | Flat Pydantic tool schemas (Gemini-safe) and strict structured output binding |
| **LLM** | Google Gemini (`ChatGoogleGenerativeAI`) | Sole LLM provider (`temperature=0`, explicit safety blocks, PII-redacted inputs) |
| **API Server** | FastAPI + Uvicorn | Dispute ingestion webhook, Telegram webhook, internal review/resume/audit routes |
| **Human Console** | Gradio (`gr.Blocks`) mounted at `/ui` | Mounted via `gr.mount_gradio_app(app, demo, path="/ui")` in the same FastAPI process |
| **Notifications / HITL** | Telegram Bot API | Sole notification & quick-approval channel (inline keyboard buttons + supervisor alerts) |
| **Persistence** | `MemorySaver` (dev) / `PostgresSaver` (prod) | Thread-scoped graph checkpointing + SHA-256 hash-chained tamper-evident audit log |
| **Validation** | Pydantic v2 | Strict schema validation across payloads, LLM verdicts, policy checks, and tool inputs |

## 2. Deterministic LangGraph FSM Architecture

```mermaid
stateDiagram-v2
    [*] --> Ingest_Dispute
    Ingest_Dispute --> Notify_Stakeholders : "Layer-1 Precheck Failed (FAILED)"
    Ingest_Dispute --> Triage_Classify : "Valid & Redacted"
    Triage_Classify --> Gather_Evidence
    Gather_Evidence --> Policy_Check
    Policy_Check --> Decision_Node
    Decision_Node --> Execute_Action : "Auto-Approve (< $50, conf >= 0.90, policy & breaker OK)"
    Decision_Node --> Human_Approval_Gate : "Fight | >= $50 | conf < 0.70 | Ambiguous | Breaker Tripped"
    Human_Approval_Gate --> Execute_Action : "Human APPROVE (Refund or Fight)"
    Human_Approval_Gate --> Stale_Escalation : "Timeout (4h SLA exceeded)"
    Human_Approval_Gate --> Notify_Stakeholders : "Human REJECT or ESCALATE"
    Stale_Escalation --> Notify_Stakeholders : "Supervisor Alerted (ESCALATED)"
    Execute_Action --> Notify_Stakeholders : "Provider API Executed (RESOLVED) or Gate Blocked (ESCALATED)"
    Notify_Stakeholders --> [*]
```

### Node Responsibilities

1. **`Ingest_Dispute`**: Validates `DisputePayload` against Pydantic schema, runs Layer-1 deterministic pre-checks (transaction exists in ledger, dispute opened within 120-day legal window, positive amount), and strips PII via `PIIRedactor` before any LLM call. Invalid disputes short-circuit to `Notify_Stakeholders` as `FAILED`.
2. **`Triage_Classify`**: Invokes `ChatGoogleGenerativeAI(temperature=0).with_structured_output(TriageResult)` on the redacted statement to classify `DisputeCategory`, `PriorityLevel`, shipping evidence relevance, and risk indicators.
3. **`Gather_Evidence`**: Invokes four read-only LangChain `@tool` functions (`get_transaction_logs`, `get_customer_history`, `get_shipping_tracking`, `get_risk_score`) with flat Gemini-compatible Pydantic schemas. Flags contradictory signals (`conflicting_signals=True`) and records every tool call in the audit log.
4. **`Policy_Check`**: Pure deterministic Python business-rule evaluation: legal window, `$50` auto-refund threshold, repeat-disputer flag (`>= 2` disputes in 12 months), customer LTV, and `FinancialCircuitBreaker` status. Trips supervisor alert on Telegram if the hourly/daily cap is breached.
5. **`Decision_Node`**: Invokes `ChatGoogleGenerativeAI(temperature=0).with_structured_output(DecisionResult)` with redacted evidence + policy results. Enforces a retry ceiling (`max_decision_retries=3`): if Gemini cannot return a valid structured verdict, it unconditionally sets `ESCALATE_TO_HUMAN`. Runs Layer-3 `BestOfNComplianceScorer` on generated defense/customer narratives.
6. **`Human_Approval_Gate`**: Persists `PENDING_HUMAN` status to the queue (visible in Gradio `/ui`), dispatches a Telegram inline-keyboard approval card (`Approve`, `Reject`, `Escalate`), and pauses execution via LangGraph `interrupt()`. Resumed via `Command(resume=...)` from either channel through the shared idempotent `resume()` function.
7. **`Stale_Escalation`**: Triggered by the FastAPI async background timeout monitor when a paused dispute exceeds `HITL_TIMEOUT_SECONDS` (default 4 hours). Increments timeout counters, alerts the supervisor on Telegram, and transitions to terminal `ESCALATED`.
8. **`Execute_Action`**: Deterministic payment execution node. Execution tools (`issue_refund_tool`, `submit_chargeback_defense_tool`) are **never bound to Gemini**. Re-verifies authorization via `verify_execution_authorization()` before calling the payment provider API and records autonomous refunds against the `FinancialCircuitBreaker`.
9. **`Notify_Stakeholders`**: Guarantees every path settles into `RESOLVED`, `ESCALATED`, or `FAILED`, dispatches the final Telegram update, and commits the terminal audit record.

## 3. HITL Escalation Matrix

| Proposed Verdict | Amount | Confidence | Policy / Evidence / Breaker | Route |
| :--- | :--- | :--- | :--- | :--- |
| `ACCEPT_REFUND` | `< $50.00` | `>= 0.90` | Policy passed, no conflicts, breaker healthy | **`Execute_Action`** (Auto-approve) |
| `ACCEPT_REFUND` | `>= $50.00` | Any | Any | **`Human_Approval_Gate`** |
| `ACCEPT_REFUND` | `< $50.00` | `< 0.90` or breaker tripped | Any | **`Human_Approval_Gate`** |
| `FIGHT_CHARGEBACK` | Any | Any | Mandatory human review for all representments | **`Human_Approval_Gate`** |
| Any | Any | `< 0.70` | Ambiguous/conflicting evidence or retry ceiling hit | **`Human_Approval_Gate`** |
| Paused in HITL | Any | Any | Exceeds `HITL_TIMEOUT_SECONDS` (4h default) | **`Stale_Escalation`** -> `ESCALATED` |

## 4. Three-Layer Guardrails Architecture

### Layer 1 — Pre-LLM / Input
- **Deterministic Pre-Checks (`validate_dispute_prechecks`)**: Blocks unknown transaction IDs, negative timestamps, and disputes older than 120 days before spending LLM tokens.
- **PII Redaction (`PIIRedactor`)**: Redacts PAN/credit card numbers, SSNs, email addresses, phone numbers, and IPv4 addresses into typed tokens (`[REDACTED_CARD]`, `[REDACTED_EMAIL]`, etc.) across both free-text statements and nested evidence dictionaries.

### Layer 2 — In-LLM / Agentic
- **Tool Privilege Separation**: Only read-only evidence tools live in `EVIDENCE_TOOLS`. State-mutating tools (`issue_refund_tool`, `submit_chargeback_defense_tool`) are excluded from LLM bindings and invoked exclusively inside `Execute_Action`.
- **Defense-in-Depth Execution Gate (`verify_execution_authorization`)**: Re-checks human approval, `$50` cap, confidence floor, and circuit breaker immediately prior to calling payment provider APIs.
- **Bounded Termination**: Enforces `recursion_limit=25` on graph execution and `max_decision_retries=3` on `Decision_Node`, converting persistent LLM failures into deterministic human escalations.

### Layer 3 — Post-LLM / Output
- **Best-of-N Compliance Scoring (`BestOfNComplianceScorer`)**: Evaluates N candidate defense narratives or customer messages across four weighted dimensions: schema completeness (`0.20`), policy compliance (`0.30`), factual grounding (`0.25`), and zero PII leakage (`0.25`). Any candidate leaking PII scores `0.0` on PII safety and is rejected; if no candidate passes, the case escalates to human review.
- **Tamper-Evident Audit Trail (`TamperEvidentAuditLog`)**: Every state transition, tool call, Gemini decision, guardrail event, and human action is appended with a SHA-256 digest linking `prev_hash -> entry_hash`. Integrity is continuously verifiable via `verify_chain()` and surfaced in the Gradio Audit Trail tab.
- **Financial Circuit Breaker (`FinancialCircuitBreaker`)**: Enforces rolling hourly (`$500`) and daily (`$2,500`) caps on autonomous refunds. Exceeding either cap pauses all auto-approvals, forces all subsequent refunds to `Human_Approval_Gate`, and dispatches a Telegram supervisor alert.

## 5. Dual-Channel Idempotent Resume & API Surface

Both **Telegram** (quick approval via inline buttons) and **Gradio** (detailed case review at `/ui`) funnel through a single thread-safe function: `app.telegram_bot.resume(dispute_id, action, actor, channel, notes)`.

1. `dispute_store.try_claim_resume(...)` atomically acquires an in-memory/DB lock for `dispute_id` and rejects duplicate clicks or already-terminal disputes with `idempotent_skip=True`.
2. Only the winning caller executes `graph.invoke(Command(resume=...), config={"configurable": {"thread_id": dispute_id}})`.
3. Duplicate attempts from the second channel are logged in the audit trail as `IDEMPOTENT_DUPLICATE_IGNORED` without re-triggering payment tools.

### FastAPI Endpoints

- `POST /webhooks/dispute` — Ingest dispute payload and run FSM until pause or terminal state.
- `POST /telegram/webhook` — Parse Telegram `callback_query` (`hitl:{dispute_id}:{action}`), answer callback, and call shared `resume()`.
- `GET /api/disputes?status=pending` — Populate Gradio Dispute Queue.
- `GET /api/disputes/{id}` — Load full triage, evidence, policy, decision, compliance, and tool history for Case Review.
- `POST /api/disputes/{id}/approve` | `/reject` | `/escalate` — Gradio HITL action buttons calling shared `resume()`.
- `GET /api/disputes/{id}/audit` — Hash-chained audit entries + `chain_valid` cryptographic status.
- `GET /api/health` — Graph status, pending queue depth, timeout escalation count, recent escalations, and circuit breaker utilization.
- `GET /ui` — Mounted Gradio 5-panel Review & Audit Console.
