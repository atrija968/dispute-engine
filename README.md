# Autonomous Payment Dispute & Chargeback Resolution Engine

A production-grade, deterministic multi-agent payment dispute resolution engine built with **LangGraph**, **LangChain**, **Google Gemini (`ChatGoogleGenerativeAI`)**, **FastAPI**, **PostgreSQL (Docker)**, **Gradio** (mounted at `/ui`), and **Telegram Bot API**.

---

## 1. Main Purpose: What This Project Does & What It Resolves

### The Business Problem It Resolves
When a cardholder disputes a payment (duplicate billing, item not received, unauthorized/fraud claim, or friendly fraud), payment operations teams face five costly failure modes:

1. **Manual Triage Bottlenecks**: Risk analysts spend hours manually pulling gateway logs, customer history, carrier tracking, and fraud scores—even for clear-cut, low-value duplicate charges under $50.
2. **Unsafe AI Automation**: Unconstrained LLM agents cannot be trusted with money movement; hallucinated verdicts or prompt-injected customer statements could trigger unauthorized refunds or invalid chargeback representments.
3. **PII & Compliance Exposure**: Raw card numbers (PANs), SSNs, emails, phone numbers, and IP addresses inside customer dispute messages must never be sent to external LLM APIs or leaked into card-network representment letters.
4. **Lost Deadlines & Duplicate Human Actions**: Chargebacks have strict card-network SLA windows (e.g., 120-day legal window, fast representment turnaround). If an approval sits unreviewed indefinitely—or if two analysts click Approve simultaneously in two different tools—merchants lose money or issue double refunds.
5. **Lack of Regulatory Auditability**: Financial audits require cryptographic proof of why a refund or chargeback defense was executed, which evidence was inspected, and who approved it.

### What This Engine Does
Instead of an unbounded autonomous agent, this project models dispute resolution as a **deterministic Finite State Machine (FSM)** in LangGraph where every dispute is guaranteed to end in an auditable terminal state (`RESOLVED`, `ESCALATED`, or `FAILED`):

1. **Ingests & Sanitizes (`Ingest_Dispute`)**: Validates the dispute against the payment ledger and the 120-day legal chargeback window, and redacts all PII (`[REDACTED_CARD]`, `[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_SSN]`, `[REDACTED_IP]`) before any LLM call. Invalid or expired disputes fail fast with zero LLM cost.
2. **Triages with Google Gemini (`Triage_Classify`)**: Classifies the dispute category, priority, shipping-evidence requirement, and risk indicators into a strict Pydantic schema (`temperature=0`).
3. **Gathers Read-Only Evidence (`Gather_Evidence`)**: Calls four read-only LangChain `@tool` functions (`get_transaction_logs`, `get_customer_history`, `get_shipping_tracking`, `get_risk_score`) and flags conflicting signals.
4. **Enforces Deterministic Financial Policy (`Policy_Check`)**: Evaluates the `$50` auto-refund threshold, repeat-disputer flags, customer lifetime value, and the rolling hourly/daily **Financial Circuit Breaker**.
5. **Proposes & Compliance-Scores the Verdict (`Decision_Node`)**: Synthesizes redacted evidence + policy into `ACCEPT_REFUND`, `FIGHT_CHARGEBACK`, or `ESCALATE_TO_HUMAN`, then scores candidate narratives with the Layer-3 **Best-of-N Compliance Scorer** (checking schema, policy compliance, factual grounding, and zero PII leakage).
6. **Routes via the HITL Escalation Matrix (`Human_Approval_Gate` vs. `Execute_Action`)**:
   - **Auto-Approved**: Only `ACCEPT_REFUND` under `$50.00` with confidence `>= 0.90`, passing policy, no conflicting signals, and a healthy Financial Circuit Breaker skips human review.
   - **Paused for Human Review**: Every `FIGHT_CHARGEBACK`, any refund `>= $50.00`, low confidence (`< 0.70`), conflicting evidence, or a tripped circuit breaker pauses cleanly via LangGraph `interrupt()`.
7. **Dual-Channel Idempotent Resume + Timeout Protection**: Reviewers can Approve, Reject, or Escalate from either the **Gradio UI (`/ui`)** or **Telegram inline buttons**; a PostgreSQL-backed atomic lock (`hitl_resumes`) guarantees the paused thread advances **exactly once**. If no human responds within `HITL_TIMEOUT_SECONDS` (default 4 hours), the case auto-transitions to `Stale_Escalation` and alerts a supervisor.
8. **Executes Deterministically & Audits Cryptographically**: Payment execution tools (`issue_refund_tool`, `submit_chargeback_defense_tool`) are **never bound to Gemini**. Every state transition, tool call, LLM decision, guardrail check, and human action is persisted to **PostgreSQL** and chained with **SHA-256 hashes** (`prev_hash -> entry_hash`) for tamper-evident verification.

---

## 2. Project Structure & Database Persistence

```text
dispute-engine/
├── .env                        # Local environment config (PostgreSQL, Gemini, guardrails)
├── .env.example                # Shareable environment template
├── Dockerfile                  # Container image for FastAPI + Gradio app
├── docker-compose.yml          # PostgreSQL 16 (with persistent volume) + App service
├── docker/
│   └── init.sql                # PostgreSQL tables for disputes, audit logs, idempotency, circuit breaker
├── requirements.txt            # Python dependencies
├── app/
│   ├── config.py               # Centralized .env loader & LLM_MODE resolver
│   ├── main.py                 # FastAPI entrypoint, timeout monitor, Gradio mounted at /ui
│   ├── state.py                # Pydantic v2 schemas & LangGraph DisputeState
│   ├── gemini_config.py        # Google Gemini structured output + offline simulator mode
│   ├── guardrails.py           # 3-Layer Guardrails (PII, Policy, Auth Gate, Best-of-N, Circuit Breaker)
│   ├── persistence.py          # PostgreSQL + In-Memory stores, PostgresSaver, SHA-256 audit log
│   ├── tools.py                # Read-only evidence tools vs. isolated payment execution tools
│   ├── graph.py                # Deterministic 9-node LangGraph FSM
│   ├── telegram_bot.py         # Telegram Bot API client + shared idempotent resume()
│   ├── api/routes.py           # FastAPI REST, webhook, and guardrail testing endpoints
│   └── ui/gradio_app.py        # 5-tab interactive Gradio testing, review, and audit console
└── tests/
    └── test_graph.py           # Automated unit and FSM integration tests
```

### PostgreSQL Tables (Docker)
When connected to PostgreSQL via `DB_URL`, the engine durably stores:
- **`disputes`**: Full JSONB dispute snapshots, status, amount, transaction ID, and timestamps.
- **`hitl_resumes`**: Atomic primary-key idempotency lock preventing duplicate resumes across Gradio & Telegram.
- **`audit_logs`**: Advisory-locked, sequentially ordered SHA-256 hash-chained audit trail.
- **`circuit_breaker_events`**: Rolling 24-hour auto-refund ledger for hourly/daily cap enforcement.
- **`system_metrics`**: Durable counters (such as `timeout_escalations`).
- **LangGraph `checkpoints` tables**: Managed automatically by `PostgresSaver.setup()` so paused `Human_Approval_Gate` threads survive container restarts.

---

## 3. Setup Guide

### Prerequisites
- **Docker** and **Docker Compose** (for PostgreSQL and/or full containerized deployment)
- **Python 3.11+** (only needed if running FastAPI locally outside Docker)
- **Google Gemini API Key** (optional for initial UI testing — see `LLM_MODE` below)

### Step 1: Review `.env`
A ready-to-use `.env` file is included in the project root (and mirrored in `.env.example`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_MODE` | `auto` | `auto` uses live **Google Gemini** whenever `GOOGLE_API_KEY` is set, or falls back to the deterministic local simulator when empty/placeholder so you can test all UI flows immediately. Set `gemini` for strict production or `mock` for zero-cost offline testing. |
| `GOOGLE_API_KEY` | `your-gemini-api-key` | Your Google Gemini API key from Google AI Studio. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model used by `ChatGoogleGenerativeAI`. |
| `POSTGRES_USER` | `dispute_user` | PostgreSQL username for the Docker database. |
| `POSTGRES_PASSWORD` | `dispute_pass` | PostgreSQL password for the Docker database. |
| `POSTGRES_DB` | `disputes` | PostgreSQL database name. |
| `POSTGRES_PORT` | `5432` | Host port mapped to the Docker PostgreSQL container. |
| `DB_URL` | `postgresql://dispute_user:dispute_pass@localhost:5432/disputes` | Connection string used when running the app locally against Docker Postgres. (Inside Docker Compose, the `app` service automatically points to host `postgres`.) |
| `TELEGRAM_BOT_TOKEN` | *(empty)* | Optional Telegram Bot API token for live notifications. |
| `TELEGRAM_CHAT_ID` | *(empty)* | Optional Telegram chat ID for HITL approval cards. |
| `TELEGRAM_SUPERVISOR_CHAT_ID` | *(empty)* | Optional supervisor chat ID for timeout & circuit breaker alerts. |
| `HITL_TIMEOUT_SECONDS` | `14400` | Seconds (4 hours) before a paused dispute auto-escalates to `Stale_Escalation`. |
| `CIRCUIT_BREAKER_HOURLY_CAP_USD` | `500.0` | Rolling 1-hour auto-refund dollar cap. |
| `CIRCUIT_BREAKER_DAILY_CAP_USD` | `2500.0` | Rolling 24-hour auto-refund dollar cap. |
| `APP_PORT` | `8000` | Port exposed for FastAPI & Gradio UI. |

### Step 2: Run the Project

#### Option A: Full Docker Stack (Recommended — Database + App in One Command)
```bash
docker compose up --build
```
Wait until logs show PostgreSQL is healthy and `Dispute Engine started | storage=postgresql | UI mounted at /ui`.

- **Interactive Testing & Review UI**: `http://localhost:8000/ui` (visiting `http://localhost:8000` redirects here automatically)
- **FastAPI Swagger / OpenAPI Docs**: `http://localhost:8000/docs`

To stop containers while **keeping all PostgreSQL data** in the `pgdata` volume:
```bash
docker compose down
```
To wipe the database volume completely and start fresh:
```bash
docker compose down -v
```

#### Option B: Hybrid Local Dev (PostgreSQL in Docker + FastAPI/Gradio Locally)
```bash
# 1. Start only PostgreSQL in Docker
docker compose up -d postgres

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Start FastAPI + Gradio UI (automatically loads .env and connects to localhost:5432)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 3: Verify PostgreSQL Data Storage in Docker
At any point after submitting disputes, inspect the persisted rows directly inside the Docker database:
```bash
docker compose exec postgres psql -U dispute_user -d disputes -c "SELECT dispute_id, status, amount, updated_at FROM disputes ORDER BY updated_at DESC;"
docker compose exec postgres psql -U dispute_user -d disputes -c "SELECT sequence, dispute_id, event_type, node, LEFT(entry_hash, 16) AS hash_prefix FROM audit_logs ORDER BY sequence ASC;"
docker compose exec postgres psql -U dispute_user -d disputes -c "SELECT * FROM hitl_resumes;"
```

---

## 4. Thorough End-to-End Testing Guide Using the UI (`/ui`)

Open **`http://localhost:8000/ui`** in your browser. Check the live status banner at the top of the page—it should display `Storage: POSTGRESQL`, your active `LLM Mode`, `Circuit Breaker: HEALTHY`, and `Audit Chain: VERIFIED`.

Follow these **8 end-to-end test flows** directly in the UI (no `curl` needed):

### Flow 1: Auto-Approved Refund (`< $50`) + Layer-1 PII Redaction
1. Open **Tab 1: Submit & Test Disputes**.
2. Click preset **`1. Auto-Refund (< $50 + PII)`**. Notice the customer statement intentionally contains a credit card number, email, phone number, and IP address (`txn_1001`, `$29.99`).
3. Click **`Submit Dispute to Engine`**.
4. **Verify**:
   - Status immediately reaches **`RESOLVED`** (skips `Human_Approval_Gate`).
   - FSM Path shows: `Ingest_Dispute -> Triage_Classify -> Gather_Evidence -> Policy_Check -> Decision_Node -> Execute_Action:REFUND -> Notify_Stakeholders->RESOLVED`.
   - **Layer-1 PII Redacted** shows counts for `credit_card`, `email`, `phone`, `ipv4` and all sensitive tokens are replaced with `[REDACTED_*]`.
   - In **Tab 5: System Health & Guardrails**, click **Refresh System Health** and confirm `circuit_breaker.hourly_used_usd` increased by `$29.99`.

### Flow 2: Chargeback Fight (Mandatory HITL) -> Approve via Gradio
1. In **Tab 1**, click preset **`2. Chargeback Fight (HITL)`** (`txn_1002`, `$249.00`, `PRODUCT_NOT_RECEIVED` with UPS signed delivery & 3DS).
2. Click **`Submit Dispute to Engine`**.
3. **Verify**: Status pauses at **`PENDING_HUMAN`** because all chargeback fights require mandatory human approval.
4. Go to **Tab 2: Dispute Queue**, filter by `PENDING`, and click **Refresh Queue** to confirm the case is queued.
5. Go to **Tab 3: Case Review & HITL Actions**, select the `dsp_fight_*` ID, and click **`Load Case Details`**.
   - Inspect **Gathered Evidence** (UPS signed delivery, `three_ds_authenticated: true`), **Decision & Compliance Score** (`FIGHT_CHARGEBACK`, `passed: true`, `pii_safety: 1.0`), and **Tool-Call History**.
6. Under **Channel A: Gradio HITL Action Panel**, enter Reviewer Actor ID (e.g. `risk_lead`), add review notes, and click **`Approve (Gradio)`**.
7. **Verify**:
   - Resume Outcome shows `"resumed": true`, `"final_status": "RESOLVED"`.
   - Case Summary updates to **`RESOLVED`** with Execution **`SUBMIT_DEFENSE`** and a provider reference ID (`rep_...`).

### Flow 3: High-Risk / Conflicting Signals -> Reject or Escalate
1. In **Tab 1**, click preset **`3. Conflicting / High-Risk (HITL)`** (`txn_1003`, `$120.50`, `FRAUD`, AVS mismatch, risk score `0.84`, repeat disputer with 3 prior disputes).
2. Click **`Submit Dispute to Engine`**.
3. **Verify**: Status pauses at **`PENDING_HUMAN`**.
4. Open **Tab 3: Case Review & HITL Actions**, load the `dsp_risk_*` case, and inspect `conflicting_signals: true` in Evidence and `is_repeat_disputer: true` in Policy Check.
5. Click **`Reject (Gradio)`** (or **`Escalate to Specialist (Gradio)`**).
6. **Verify**: Status transitions to terminal **`ESCALATED`** and **no** payment tool (`issue_refund_tool` / `submit_chargeback_defense_tool`) is executed.

### Flow 4: Telegram Webhook Callback + Cross-Channel Idempotency
1. In **Tab 1**, click preset **`2. Chargeback Fight (HITL)`** again (generates a fresh unique `dsp_fight_*` ID) and click **`Submit Dispute to Engine`**.
2. Go to **Tab 3: Case Review & HITL Actions** and load this new `PENDING_HUMAN` dispute.
3. Under **Channel B: Telegram Webhook & Timeout Simulators**, enter a username (e.g. `ops_lead`) and click **`Simulate Telegram Approve`**.
   - **Verify**: Outcome shows `"ok": true`, `"resumed": true`, `"channel": "telegram"`, `"final_status": "RESOLVED"`.
4. Now **immediately click `Approve (Gradio)`** on the exact same dispute to test cross-channel idempotency.
   - **Verify**: Outcome returns `"resumed": false`, `"idempotent_skip": true`, and `"message": "Dispute was already resumed or reached a terminal state."`
5. Go to **Tab 4: Audit Trail**, filter by that Dispute ID, and confirm an `IDEMPOTENT_DUPLICATE_IGNORED` audit entry was recorded without re-executing the payment tool.

### Flow 5: HITL SLA Expiration -> `Stale_Escalation`
1. In **Tab 1**, submit another **`2. Chargeback Fight (HITL)`** (or **`3. Conflicting / High-Risk (HITL)`**) dispute so it pauses at `PENDING_HUMAN`.
2. Go to **Tab 3: Case Review & HITL Actions**, load that dispute, and click **`Simulate 4h HITL Timeout (Stale_Escalation)`**.
3. **Verify**:
   - Status transitions through `Stale_Escalation->ESCALATED` to terminal **`ESCALATED`**.
   - In **Tab 5: System Health & Guardrails**, `timeout_escalations` increments by `1`.

### Flow 6: Layer-1 Deterministic Pre-Check Failures (`FAILED`)
1. **Expired Window (> 120 days)**: In **Tab 1**, click **`4. Layer-1 Fail: Expired (>120d)`** and submit.
   - **Verify**: Short-circuits at `Ingest_Dispute` directly to **`FAILED`** (`exceeds legal chargeback window (120 days)`) with zero LLM calls and zero evidence tool calls.
2. **Unknown Transaction**: In **Tab 1**, click **`5. Layer-1 Fail: Unknown Txn`** and submit.
   - **Verify**: Short-circuits at `Ingest_Dispute` directly to **`FAILED`** (`not found in payment ledger`).

### Flow 7: Financial Circuit Breaker Protection
1. Open **Tab 5: System Health & Guardrails** and click **`Trip Circuit Breaker (Pause Auto-Refunds)`**.
   - **Verify**: Top status banner switches to `Circuit Breaker: TRIPPED (Auto-Refunds Paused)`.
2. Go to **Tab 1**, click **`6. Small Refund #2 ($45, Circuit Breaker)`** (`txn_1005`, `$45.00` — normally eligible for auto-refund), and submit.
   - **Verify**: Instead of auto-approving, `Policy_Check` flags `circuit_breaker_tripped: true` and routes the `$45.00` refund to **`PENDING_HUMAN`**!
3. Return to **Tab 5** and click **`Reset Circuit Breaker`** to restore normal auto-refund behavior.

### Flow 8: Tamper-Evident Audit Trail & PostgreSQL Restart Persistence
1. Open **Tab 4: Audit Trail**, keep filter set to `ALL`, and click **`Refresh Audit Trail`**.
   - **Verify**: Integrity box displays **`VERIFIED (SHA-256 hash chain intact)`** with every state transition, tool call, LLM decision, guardrail event, and human action listed in strict sequence.
2. **Test Database Durability**:
   - Restart the app container (`docker compose restart app`) or restart `uvicorn`.
   - Reload `http://localhost:8000/ui`.
   - **Verify**: All disputes in **Tab 2**, full case details in **Tab 3**, the complete SHA-256 hash chain in **Tab 4**, and health counters in **Tab 5** are still intact from PostgreSQL—and any `PENDING_HUMAN` dispute created *before* the restart can still be resumed cleanly via `PostgresSaver`!

---

## 5. Automated Unit & FSM Tests

Run the automated test suite locally (or inside the running container):

```bash
# Locally
pytest -v tests/test_graph.py

# Or inside Docker
docker compose exec app pytest -v tests/test_graph.py
```

---

## 6. Quick API Reference (`curl`)

- `POST /webhooks/dispute` — Ingest a dispute and run the LangGraph FSM
- `POST /telegram/webhook` — Receive Telegram inline-keyboard callback (`hitl:<dispute_id>:<ACTION>`)
- `GET /api/disputes?status=pending` — List disputes (`all`, `pending`, `resolved`, `escalated`, `failed`)
- `GET /api/disputes/{dispute_id}` — Retrieve full case snapshot
- `POST /api/disputes/{dispute_id}/approve` | `/reject` | `/escalate` — Shared idempotent HITL resume
- `POST /api/disputes/{dispute_id}/simulate-timeout` — Simulate 4h HITL timeout (`Stale_Escalation`)
- `GET /api/disputes/{dispute_id}/audit` — Retrieve SHA-256 hash-chained audit trail (`ALL` for global log)
- `POST /api/admin/circuit-breaker/trip` | `/reset` — Control Financial Circuit Breaker
- `POST /api/admin/check-timeouts` — Trigger stale timeout monitor sweep
- `GET /api/health` — System health, DB backend, LLM mode, queue depth, circuit breaker, audit integrity
- `GET /ui` — Mounted Gradio 5-tab Review & Testing Console
