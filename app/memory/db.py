"""SQLite persistence for rules, hypotheses, transitions, audit logs, and HITL actions."""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.guardrails import compute_state_hash
from app.memory.pii_scrubber import PIIScrubber

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rules (
    rule_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    condition_pattern TEXT NOT NULL,
    action_rule TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.85,
    status TEXT NOT NULL DEFAULT 'active',
    success_count INTEGER NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    source_session_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rules_domain_status ON rules (domain, status);

CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    summary TEXT NOT NULL,
    category TEXT NOT NULL,
    score REAL,
    status TEXT NOT NULL DEFAULT 'proposed',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hypotheses_run_id ON hypotheses (run_id);

CREATE TABLE IF NOT EXISTS state_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    env_id TEXT NOT NULL DEFAULT 'default',
    step_index INTEGER NOT NULL,
    state_json TEXT NOT NULL,
    action TEXT NOT NULL,
    next_state_json TEXT NOT NULL,
    state_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transitions_env_step ON state_transitions (env_id, step_index);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    run_id TEXT,
    session_id TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_actions (
    action_id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    description TEXT NOT NULL,
    target_json TEXT NOT NULL DEFAULT '{}',
    token_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    approved_by TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def resolve_sqlite_path(database_url: str) -> str:
    """Convert sqlite:/// URLs into local filesystem paths or ':memory:'."""
    url = database_url.strip()
    if url in (":memory:", "sqlite:///:memory:", "sqlite://"):
        return ":memory:"
    if url.startswith("sqlite:///"):
        return url[len("sqlite:///") :]
    if url.startswith("sqlite://"):
        return url[len("sqlite://") :]
    raise ValueError(f"Unsupported SQLite database_url: {database_url!r}")


class DeltaCoreDB:
    """Thread-safe SQLite wrapper enforcing PII scrubbing on every write path."""

    def __init__(
        self,
        database_url: str = "sqlite:///./workspace/deltacore.db",
        *,
        scrubber: PIIScrubber | None = None,
    ) -> None:
        self.database_url = database_url
        self.db_path = resolve_sqlite_path(database_url)
        self.scrubber = scrubber or PIIScrubber()
        self._lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None

        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        else:
            parent = Path(self.db_path).parent
            parent.mkdir(parents=True, exist_ok=True)

        self.init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection (closes cleanly on Windows)."""
        with self._lock:
            if self._memory_conn is not None:
                try:
                    yield self._memory_conn
                    self._memory_conn.commit()
                except Exception:
                    self._memory_conn.rollback()
                    raise
                return

            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def close(self) -> None:
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    def init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def scrub_and_dump(self, data: Any) -> str:
        scrubbed = self.scrubber.scrub_value(data).value
        return json.dumps(scrubbed, ensure_ascii=False, sort_keys=True)

    def scrub_text(self, text: str) -> str:
        return str(self.scrubber.scrub_text(text).value)

    def log_audit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        run_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        clean_event = self.scrub_text(event_type)
        clean_payload = self.scrub_and_dump(payload or {})
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_logs (event_type, run_id, session_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_event, run_id, session_id, clean_payload, utc_now_iso()),
            )
            return int(cur.lastrowid or 0)

    def get_audit_logs(self, *, event_type: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if event_type is None:
                rows = conn.execute("SELECT * FROM audit_logs ORDER BY id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE event_type = ? ORDER BY id ASC",
                    (event_type,),
                ).fetchall()
        return [
            {
                "id": row["id"],
                "event_type": row["event_type"],
                "run_id": row["run_id"],
                "session_id": row["session_id"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def record_hypothesis(
        self,
        *,
        run_id: str,
        domain: str,
        summary: str,
        category: str,
        score: float | None = None,
        status: str = "proposed",
        metadata: dict[str, Any] | None = None,
        hypothesis_id: str | None = None,
    ) -> str:
        hid = hypothesis_id or str(uuid4())
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO hypotheses (
                    hypothesis_id, run_id, domain, summary, category,
                    score, status, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hid,
                    run_id,
                    self.scrub_text(domain),
                    self.scrub_text(summary),
                    self.scrub_text(category),
                    score,
                    self.scrub_text(status),
                    self.scrub_and_dump(metadata or {}),
                    utc_now_iso(),
                ),
            )
        return hid


class SQLiteTransitionStore:
    """SQLite-backed TransitionStore satisfying the EWM loop protocol."""

    def __init__(self, db: DeltaCoreDB, *, env_id: str = "default") -> None:
        self.db = db
        self.env_id = env_id

    def log_transition(
        self,
        state: dict[str, Any],
        action: str,
        next_state: dict[str, Any],
    ) -> None:
        state_json = self.db.scrub_and_dump(state)
        next_json = self.db.scrub_and_dump(next_state)
        clean_action = self.db.scrub_text(action)
        digest = compute_state_hash(next_state)
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(step_index), -1) + 1 AS next_idx "
                "FROM state_transitions WHERE env_id = ?",
                (self.env_id,),
            ).fetchone()
            next_idx = int(row["next_idx"])
            conn.execute(
                """
                INSERT INTO state_transitions (
                    env_id, step_index, state_json, action,
                    next_state_json, state_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.env_id,
                    next_idx,
                    state_json,
                    clean_action,
                    next_json,
                    digest,
                    utc_now_iso(),
                ),
            )

    def get_all_transitions(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT state_json, action, next_state_json
                FROM state_transitions
                WHERE env_id = ?
                ORDER BY step_index ASC, id ASC
                """,
                (self.env_id,),
            ).fetchall()
        return [
            {
                "state": copy.deepcopy(json.loads(row["state_json"])),
                "action": row["action"],
                "next_state": copy.deepcopy(json.loads(row["next_state_json"])),
            }
            for row in rows
        ]