"""State persistence, PostgreSQL/in-memory stores, checkpointer factory, and tamper-evident audit log.

- PostgreSQL mode (when `DB_URL` is configured & reachable):
  * LangGraph `PostgresSaver` for durable FSM checkpoints & HITL `interrupt()` state
  * `disputes` table for dispute snapshots and queue queries
  * `hitl_resumes` table with atomic `ON CONFLICT DO NOTHING` for distributed idempotency
  * `audit_logs` table with PostgreSQL advisory-locked SHA-256 hash chaining
  * `circuit_breaker_events` and `system_metrics` tables for durable guardrail state
- In-memory fallback (dev / unit tests when `DB_URL` is unset or unreachable):
  * LangGraph `MemorySaver` + thread-safe in-memory dicts/lists
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.config import get_db_url
from app.state import DisputeStatus, TERMINAL_STATUSES

logger = logging.getLogger(__name__)

_APP_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS disputes (
    dispute_id      VARCHAR(64) PRIMARY KEY,
    status          VARCHAR(32) NOT NULL,
    amount          NUMERIC(12, 2) NOT NULL,
    currency        VARCHAR(8) NOT NULL DEFAULT 'USD',
    transaction_id  VARCHAR(64) NOT NULL,
    customer_id     VARCHAR(64) NOT NULL,
    snapshot        JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_disputes_status ON disputes (status);
CREATE INDEX IF NOT EXISTS idx_disputes_updated_at ON disputes (updated_at DESC);

CREATE TABLE IF NOT EXISTS hitl_resumes (
    dispute_id      VARCHAR(64) PRIMARY KEY,
    action          VARCHAR(32) NOT NULL,
    actor           VARCHAR(128) NOT NULL,
    channel         VARCHAR(32) NOT NULL,
    claimed_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    sequence        BIGSERIAL PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    dispute_id      VARCHAR(64) NOT NULL,
    event_type      VARCHAR(32) NOT NULL,
    actor           VARCHAR(128) NOT NULL,
    node            VARCHAR(64) NOT NULL,
    details         JSONB NOT NULL DEFAULT '{}'::jsonb,
    prev_hash       CHAR(64) NOT NULL,
    entry_hash      CHAR(64) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_dispute_id ON audit_logs (dispute_id, sequence);

CREATE TABLE IF NOT EXISTS circuit_breaker_events (
    id              BIGSERIAL PRIMARY KEY,
    dispute_id      VARCHAR(64) NOT NULL,
    amount_usd      NUMERIC(12, 2) NOT NULL,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cb_events_recorded_at ON circuit_breaker_events (recorded_at DESC);

CREATE TABLE IF NOT EXISTS system_metrics (
    metric_key      VARCHAR(64) PRIMARY KEY,
    int_value       BIGINT NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO system_metrics (metric_key, int_value)
VALUES ('timeout_escalations', 0)
ON CONFLICT (metric_key) DO NOTHING;
"""

_pool_lock = threading.RLock()
_db_pool: Optional[Any] = None
_db_pool_initialized: bool = False


def get_db_pool(db_url: Optional[str] = None) -> Optional[Any]:
    """Return a shared psycopg ConnectionPool if PostgreSQL is configured and reachable."""
    global _db_pool, _db_pool_initialized
    with _pool_lock:
        if _db_pool_initialized and db_url is None:
            return _db_pool

        resolved_url = (db_url if db_url is not None else get_db_url()).strip()
        if not resolved_url or not resolved_url.startswith(("postgres://", "postgresql://")):
            if db_url is None:
                _db_pool_initialized = True
                _db_pool = None
            return None

        try:
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                conninfo=resolved_url,
                min_size=1,
                max_size=10,
                timeout=5.0,
                open=True,
                kwargs={"autocommit": True},
            )
            with pool.connection() as conn:
                conn.execute(_APP_SCHEMA_SQL)
            logger.info("Connected to PostgreSQL and verified dispute-engine schema.")
            if db_url is None:
                _db_pool = pool
                _db_pool_initialized = True
            return pool
        except Exception as exc:
            logger.warning(
                "PostgreSQL unavailable (%s); falling back to in-memory persistence.", exc
            )
            if db_url is None:
                _db_pool = None
                _db_pool_initialized = True
            return None


def get_storage_backend_name() -> str:
    return "postgresql" if get_db_pool() is not None else "in_memory"


def create_checkpointer(db_url: Optional[str] = None) -> Any:
    """Create a LangGraph checkpointer: PostgresSaver when DB_URL is reachable, else MemorySaver."""
    resolved_url = (db_url if db_url is not None else get_db_url()).strip()
    if resolved_url and resolved_url.startswith(("postgres://", "postgresql://")):
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                conninfo=resolved_url,
                min_size=1,
                max_size=20,
                timeout=5.0,
                open=True,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
            )
            saver = PostgresSaver(pool)
            saver.setup()
            logger.info("Initialized PostgresSaver checkpointer.")
            return saver
        except Exception as exc:
            logger.warning(
                "Failed to initialize PostgresSaver (%s); falling back to MemorySaver.", exc
            )

    from langgraph.checkpoint.memory import MemorySaver

    logger.info("Initialized MemorySaver checkpointer (dev/in-memory mode).")
    return MemorySaver()


class AuditEntry(BaseModel):
    """Single immutable, hash-chained audit record."""

    sequence: int
    timestamp: str
    dispute_id: str
    event_type: str  # STATE_TRANSITION | TOOL_CALL | LLM_DECISION | HUMAN_ACTION | GUARDRAIL | NOTIFICATION
    actor: str
    node: str
    details: Dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


class TamperEvidentAuditLog:
    """Append-only SHA-256 hash-chained audit trail backed by PostgreSQL (with in-memory fallback).

    Every entry commits to `prev_hash`, making retroactive deletion or modification
    detectable via `verify_chain()`.
    """

    GENESIS_HASH = "0" * 64
    _PG_ADVISORY_LOCK_KEY = 884422

    def __init__(self, use_db: bool = True) -> None:
        self._lock = threading.RLock()
        self._entries: List[AuditEntry] = []
        self._use_db = use_db

    def _pool(self) -> Optional[Any]:
        return get_db_pool() if self._use_db else None

    @staticmethod
    def _compute_hash(
        sequence: int,
        timestamp: str,
        dispute_id: str,
        event_type: str,
        actor: str,
        node: str,
        details: Dict[str, Any],
        prev_hash: str,
    ) -> str:
        canonical = json.dumps(
            {
                "sequence": sequence,
                "timestamp": timestamp,
                "dispute_id": dispute_id,
                "event_type": event_type,
                "actor": actor,
                "node": node,
                "details": details,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def append(
        self,
        dispute_id: str,
        event_type: str,
        actor: str,
        node: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditEntry:
        payload = json.loads(json.dumps(details or {}, default=str))
        ts = datetime.now(timezone.utc).isoformat()

        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                with conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(%s)", (self._PG_ADVISORY_LOCK_KEY,))
                    row = conn.execute(
                        "SELECT sequence, entry_hash FROM audit_logs ORDER BY sequence DESC LIMIT 1"
                    ).fetchone()
                    seq = (int(row[0]) + 1) if row else 1
                    prev_hash = str(row[1]).strip() if row else self.GENESIS_HASH
                    entry_hash = self._compute_hash(
                        seq, ts, dispute_id, event_type, actor, node, payload, prev_hash
                    )
                    conn.execute(
                        """
                        INSERT INTO audit_logs
                            (sequence, timestamp, dispute_id, event_type, actor, node, details, prev_hash, entry_hash)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                        """,
                        (
                            seq,
                            ts,
                            dispute_id,
                            event_type,
                            actor,
                            node,
                            json.dumps(payload, default=str),
                            prev_hash,
                            entry_hash,
                        ),
                    )
                    return AuditEntry(
                        sequence=seq,
                        timestamp=ts,
                        dispute_id=dispute_id,
                        event_type=event_type,
                        actor=actor,
                        node=node,
                        details=payload,
                        prev_hash=prev_hash,
                        entry_hash=entry_hash,
                    )

        with self._lock:
            seq = len(self._entries) + 1
            prev_hash = self._entries[-1].entry_hash if self._entries else self.GENESIS_HASH
            entry_hash = self._compute_hash(
                seq, ts, dispute_id, event_type, actor, node, payload, prev_hash
            )
            entry = AuditEntry(
                sequence=seq,
                timestamp=ts,
                dispute_id=dispute_id,
                event_type=event_type,
                actor=actor,
                node=node,
                details=payload,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            self._entries.append(entry)
            return entry

    def get_entries(self, dispute_id: Optional[str] = None) -> List[AuditEntry]:
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                if dispute_id:
                    rows = conn.execute(
                        """
                        SELECT sequence, timestamp, dispute_id, event_type, actor, node, details, prev_hash, entry_hash
                        FROM audit_logs
                        WHERE dispute_id = %s
                        ORDER BY sequence ASC
                        """,
                        (dispute_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT sequence, timestamp, dispute_id, event_type, actor, node, details, prev_hash, entry_hash
                        FROM audit_logs
                        ORDER BY sequence ASC
                        """
                    ).fetchall()
            return [
                AuditEntry(
                    sequence=int(r[0]),
                    timestamp=str(r[1]),
                    dispute_id=str(r[2]),
                    event_type=str(r[3]),
                    actor=str(r[4]),
                    node=str(r[5]),
                    details=r[6] if isinstance(r[6], dict) else json.loads(r[6] or "{}"),
                    prev_hash=str(r[7]).strip(),
                    entry_hash=str(r[8]).strip(),
                )
                for r in rows
            ]

        with self._lock:
            if dispute_id:
                return [e for e in self._entries if e.dispute_id == dispute_id]
            return list(self._entries)

    def verify_chain(self) -> Tuple[bool, Optional[str]]:
        """Verify cryptographic continuity across all audit records."""
        entries = self.get_entries(dispute_id=None)
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(entries, start=1):
            if entry.sequence != idx:
                return False, f"Sequence gap at entry {idx}"
            if entry.prev_hash != expected_prev:
                return False, f"Broken prev_hash link at sequence {entry.sequence}"
            recomputed = self._compute_hash(
                entry.sequence,
                entry.timestamp,
                entry.dispute_id,
                entry.event_type,
                entry.actor,
                entry.node,
                entry.details,
                entry.prev_hash,
            )
            if entry.entry_hash != recomputed:
                return False, f"Tampered payload detected at sequence {entry.sequence}"
            expected_prev = entry.entry_hash
        return True, None


class DisputeStore:
    """PostgreSQL-backed dispute snapshot store + atomic idempotency locks for HITL resumes.

    Automatically falls back to thread-safe in-memory dictionaries when PostgreSQL is not configured.
    """

    def __init__(self, use_db: bool = True) -> None:
        self._lock = threading.RLock()
        self._disputes: Dict[str, Dict[str, Any]] = {}
        self._resumed_ids: Dict[str, Dict[str, Any]] = {}
        self._timeout_count: int = 0
        self._use_db = use_db

    def _pool(self) -> Optional[Any]:
        return get_db_pool() if self._use_db else None

    def upsert(self, dispute_id: str, snapshot: Dict[str, Any]) -> None:
        pool = self._pool()
        if pool is not None:
            payload = snapshot.get("payload") or {}
            status = str(snapshot.get("status", DisputeStatus.INGESTED.value))
            amount = float(payload.get("amount", 0.0))
            currency = str(payload.get("currency", "USD"))
            transaction_id = str(payload.get("transaction_id", ""))
            customer_id = str(payload.get("customer_id", ""))
            with pool.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO disputes
                        (dispute_id, status, amount, currency, transaction_id, customer_id, snapshot, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                    ON CONFLICT (dispute_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        amount = EXCLUDED.amount,
                        currency = EXCLUDED.currency,
                        transaction_id = EXCLUDED.transaction_id,
                        customer_id = EXCLUDED.customer_id,
                        snapshot = EXCLUDED.snapshot,
                        updated_at = NOW()
                    """,
                    (
                        dispute_id,
                        status,
                        amount,
                        currency,
                        transaction_id,
                        customer_id,
                        json.dumps(snapshot, default=str),
                    ),
                )
            return

        with self._lock:
            self._disputes[dispute_id] = snapshot

    def get(self, dispute_id: str) -> Optional[Dict[str, Any]]:
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT snapshot FROM disputes WHERE dispute_id = %s",
                    (dispute_id,),
                ).fetchone()
            if not row:
                return None
            val = row[0]
            return val if isinstance(val, dict) else json.loads(val)

        with self._lock:
            return self._disputes.get(dispute_id)

    def list_disputes(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                if not status:
                    rows = conn.execute(
                        "SELECT snapshot FROM disputes ORDER BY updated_at DESC"
                    ).fetchall()
                else:
                    target = status.strip().upper()
                    if target == "PENDING":
                        target = DisputeStatus.PENDING_HUMAN.value
                    rows = conn.execute(
                        "SELECT snapshot FROM disputes WHERE status = %s ORDER BY updated_at DESC",
                        (target,),
                    ).fetchall()
            return [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in rows]

        with self._lock:
            items = list(self._disputes.values())
            if not status:
                return items
            target = status.strip().upper()
            if target == "PENDING":
                return [d for d in items if d.get("status") == DisputeStatus.PENDING_HUMAN.value]
            return [d for d in items if d.get("status") == target]

    def try_claim_resume(
        self, dispute_id: str, action: str, actor: str, channel: str
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Atomically claim the right to resume a paused dispute exactly once."""
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                with conn.transaction():
                    cur_row = conn.execute(
                        "SELECT status FROM disputes WHERE dispute_id = %s FOR UPDATE",
                        (dispute_id,),
                    ).fetchone()
                    if cur_row and cur_row[0] in {s.value for s in TERMINAL_STATUSES}:
                        return False, {
                            "already_terminal": True,
                            "status": cur_row[0],
                        }

                    inserted = conn.execute(
                        """
                        INSERT INTO hitl_resumes (dispute_id, action, actor, channel)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (dispute_id) DO NOTHING
                        RETURNING dispute_id
                        """,
                        (dispute_id, action, actor, channel),
                    ).fetchone()

                    if inserted:
                        return True, None

                    existing = conn.execute(
                        """
                        SELECT dispute_id, action, actor, channel, claimed_at
                        FROM hitl_resumes WHERE dispute_id = %s
                        """,
                        (dispute_id,),
                    ).fetchone()
                    if existing:
                        return False, {
                            "dispute_id": existing[0],
                            "action": existing[1],
                            "actor": existing[2],
                            "channel": existing[3],
                            "claimed_at": existing[4].isoformat() if hasattr(existing[4], "isoformat") else str(existing[4]),
                        }
                    return False, {"dispute_id": dispute_id}

        with self._lock:
            if dispute_id in self._resumed_ids:
                return False, self._resumed_ids[dispute_id]

            current = self._disputes.get(dispute_id)
            if current and current.get("status") in {s.value for s in TERMINAL_STATUSES}:
                return False, {
                    "already_terminal": True,
                    "status": current.get("status"),
                }

            claim = {
                "dispute_id": dispute_id,
                "action": action,
                "actor": actor,
                "channel": channel,
                "claimed_at": datetime.now(timezone.utc).isoformat(),
            }
            self._resumed_ids[dispute_id] = claim
            return True, None

    def release_resume_claim(self, dispute_id: str) -> None:
        """Release claim only if graph resumption threw an unexpected transport error."""
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                conn.execute("DELETE FROM hitl_resumes WHERE dispute_id = %s", (dispute_id,))
            return

        with self._lock:
            self._resumed_ids.pop(dispute_id, None)

    def increment_timeout(self) -> int:
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                row = conn.execute(
                    """
                    INSERT INTO system_metrics (metric_key, int_value, updated_at)
                    VALUES ('timeout_escalations', 1, NOW())
                    ON CONFLICT (metric_key) DO UPDATE SET
                        int_value = system_metrics.int_value + 1,
                        updated_at = NOW()
                    RETURNING int_value
                    """
                ).fetchone()
                return int(row[0]) if row else 1

        with self._lock:
            self._timeout_count += 1
            return self._timeout_count

    def _get_timeout_count(self) -> int:
        pool = self._pool()
        if pool is not None:
            with pool.connection() as conn:
                row = conn.execute(
                    "SELECT int_value FROM system_metrics WHERE metric_key = 'timeout_escalations'"
                ).fetchone()
                return int(row[0]) if row else 0
        return self._timeout_count

    def get_health_metrics(self) -> Dict[str, Any]:
        all_items = self.list_disputes()
        pending = [d for d in all_items if d.get("status") == DisputeStatus.PENDING_HUMAN.value]
        escalated = [d for d in all_items if d.get("status") == DisputeStatus.ESCALATED.value]
        resolved = [d for d in all_items if d.get("status") == DisputeStatus.RESOLVED.value]
        failed = [d for d in all_items if d.get("status") == DisputeStatus.FAILED.value]
        return {
            "storage_backend": "postgresql" if self._pool() is not None else "in_memory",
            "total_disputes": len(all_items),
            "pending_human_queue_depth": len(pending),
            "resolved_count": len(resolved),
            "escalated_count": len(escalated),
            "failed_count": len(failed),
            "timeout_escalations": self._get_timeout_count(),
            "recent_escalations": [
                {
                    "dispute_id": d.get("dispute_id"),
                    "amount": d.get("payload", {}).get("amount"),
                    "reason": d.get("escalation_reason"),
                }
                for d in escalated[:5]
            ],
        }


# Process-wide singletons (replaceable via dependency injection in tests)
audit_log = TamperEvidentAuditLog()
dispute_store = DisputeStore()
