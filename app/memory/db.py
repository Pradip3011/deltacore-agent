"""SQLite persistence for rules, hypotheses, transitions, consolidations, audit logs, and HITL actions."""

from __future__ import annotations

import copy
import hashlib
import json
import math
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
    regime_signature TEXT NOT NULL DEFAULT 'global',
    quarantine_reason TEXT,
    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    rollback_snapshot_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rules_domain_status ON rules (domain, status);

CREATE TABLE IF NOT EXISTS consolidation_checkpoints (
    env_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    regime_signature TEXT NOT NULL,
    last_transition_id INTEGER NOT NULL CHECK(last_transition_id >= 0),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (env_id, domain, regime_signature)
);

-- Operational-memory metadata is deliberately separate from rule lifecycle.
CREATE TABLE IF NOT EXISTS memory_policies_v32 (
    domain TEXT NOT NULL,
    regime_signature TEXT NOT NULL,
    max_operational_rules INTEGER NOT NULL CHECK(max_operational_rules >= 0),
    updated_at TEXT NOT NULL,
    PRIMARY KEY(domain, regime_signature)
);
CREATE TABLE IF NOT EXISTS memory_rule_metadata_v32 (
    rule_id TEXT PRIMARY KEY REFERENCES rules(rule_id),
    protected INTEGER NOT NULL DEFAULT 0 CHECK(protected IN (0,1)),
    usage_count INTEGER NOT NULL DEFAULT 0 CHECK(usage_count >= 0),
    last_used_at TEXT
);
CREATE TABLE IF NOT EXISTS memory_usage_events_v32 (
    rule_id TEXT NOT NULL REFERENCES rules(rule_id),
    event_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(rule_id, event_id)
);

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
CREATE INDEX IF NOT EXISTS idx_transitions_env_id ON state_transitions (env_id, id);

-- V3.7.1: authoritative world-model registry; schema matches ModelRegistry.
CREATE TABLE IF NOT EXISTS ewm_models_v371 (
                env_id TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>=1),
                source TEXT NOT NULL, sha256 TEXT NOT NULL, contract TEXT NOT NULL,
                evidence_digest TEXT NOT NULL, evidence_count INTEGER NOT NULL CHECK(evidence_count>=0),
                created_at TEXT NOT NULL, PRIMARY KEY(env_id,version));

CREATE TABLE IF NOT EXISTS ewm_active_v371 (
                env_id TEXT PRIMARY KEY, version INTEGER NOT NULL CHECK(version>=1));

CREATE TABLE IF NOT EXISTS consolidation_runs (
    consolidation_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    regime_chain_json TEXT NOT NULL DEFAULT '[]',
    target_regime_signature TEXT NOT NULL,
    anchor_regime_signature TEXT NOT NULL,
    retention_score REAL NOT NULL,
    ood_pass_rate_delta REAL NOT NULL DEFAULT 0.0,
    transfer_delta REAL NOT NULL DEFAULT 0.0,
    quarantined_rules_json TEXT NOT NULL DEFAULT '[]',
    rollback_count INTEGER NOT NULL DEFAULT 0,
    promoted INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'recorded',
    run_id TEXT,
    session_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_consolidation_domain_created
    ON consolidation_runs (domain, created_at);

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

RULE_COLUMN_MIGRATIONS: dict[str, str] = {
    "regime_signature": "TEXT NOT NULL DEFAULT 'global'",
    "quarantine_reason": "TEXT",
    "evidence_ids_json": "TEXT NOT NULL DEFAULT '[]'",
    "rollback_snapshot_json": "TEXT",
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return copy.deepcopy(fallback)
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return copy.deepcopy(fallback)


def flat_rule_snapshot(row: Any) -> str:
    """Serialize one previous rule version, without recursive history."""
    snapshot = dict(row)
    snapshot.pop("rollback_snapshot_json", None)
    return json.dumps(snapshot, ensure_ascii=False, sort_keys=True)


def compute_regime_signature(constraints: list[str] | tuple[str, ...] | None) -> str:
    """Deterministic fingerprint for workload/regime constraints (or 'global')."""
    if not constraints:
        return "global"
    normalized = sorted({item.strip().lower() for item in constraints if item and item.strip()})
    if not normalized:
        return "global"
    digest = hashlib.sha256(json.dumps(normalized, ensure_ascii=True).encode("utf-8")).hexdigest()
    return f"reg_{digest[:16]}"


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


ARCHIVE_SCHEMA_V32 = "\nCREATE TABLE IF NOT EXISTS memory_archive_v32 (\n rule_id TEXT PRIMARY KEY, archived_at TEXT NOT NULL, snapshot_json TEXT NOT NULL,\n validation_json TEXT NOT NULL\n);\nCREATE TRIGGER IF NOT EXISTS memory_archive_insert_guard_v32 BEFORE INSERT ON rules\nWHEN NEW.status='archived' OR EXISTS(SELECT 1 FROM memory_archive_v32 a WHERE a.rule_id=NEW.rule_id)\nBEGIN SELECT RAISE(ABORT,'archived identity cannot be inserted'); END;\nCREATE TRIGGER IF NOT EXISTS memory_archive_update_guard_v32 BEFORE UPDATE ON rules\nWHEN (EXISTS(SELECT 1 FROM memory_archive_v32 a WHERE a.rule_id=OLD.rule_id)\n AND (NEW.status NOT IN ('archived','quarantined','pruned') OR NEW.rule_id<>OLD.rule_id\n OR NEW.domain<>OLD.domain OR NEW.regime_signature<>OLD.regime_signature\n OR NEW.action_rule<>OLD.action_rule OR NEW.condition_pattern<>OLD.condition_pattern))\n OR (NEW.status='archived' AND NOT EXISTS(SELECT 1 FROM memory_archive_v32 a WHERE a.rule_id=OLD.rule_id))\nBEGIN SELECT RAISE(ABORT,'archive lifecycle violation'); END;\nCREATE TRIGGER IF NOT EXISTS memory_archive_delete_guard_v32 BEFORE DELETE ON rules\nWHEN EXISTS(SELECT 1 FROM memory_archive_v32 a WHERE a.rule_id=OLD.rule_id)\nBEGIN SELECT RAISE(ABORT,'archived evidence must be preserved'); END;\nCREATE TRIGGER IF NOT EXISTS memory_capacity_insert_v32 BEFORE INSERT ON rules\nWHEN NEW.status IN ('active','candidate','downgraded') AND EXISTS(\n SELECT 1 FROM memory_policies_v32 p WHERE p.domain=NEW.domain AND p.regime_signature=NEW.regime_signature\n AND (SELECT count(*) FROM rules r WHERE r.domain=NEW.domain AND r.regime_signature=NEW.regime_signature\n AND r.status IN ('active','candidate','downgraded') AND r.rule_id<>NEW.rule_id)>=p.max_operational_rules)\n AND NOT EXISTS(SELECT 1 FROM rules r WHERE r.rule_id=NEW.rule_id AND r.domain=NEW.domain AND r.regime_signature=NEW.regime_signature AND r.status IN ('active','candidate','downgraded'))\nBEGIN SELECT RAISE(ABORT,'operational memory capacity exhausted'); END;\nCREATE TRIGGER IF NOT EXISTS memory_capacity_update_v32 BEFORE UPDATE ON rules\nWHEN NEW.status IN ('active','candidate','downgraded') AND (OLD.status NOT IN ('active','candidate','downgraded') OR OLD.domain<>NEW.domain OR OLD.regime_signature<>NEW.regime_signature)\n AND EXISTS(SELECT 1 FROM memory_policies_v32 p WHERE p.domain=NEW.domain AND p.regime_signature=NEW.regime_signature\n AND (SELECT count(*) FROM rules r WHERE r.domain=NEW.domain AND r.regime_signature=NEW.regime_signature AND r.status IN ('active','candidate','downgraded') AND r.rule_id<>OLD.rule_id)>=p.max_operational_rules)\nBEGIN SELECT RAISE(ABORT,'operational memory capacity exhausted'); END;\n"

REACTIVATION_SCHEMA_V32 = """
CREATE TABLE IF NOT EXISTS memory_reactivation_v32 (
    rule_id TEXT NOT NULL, archived_at TEXT NOT NULL,
    reactivated_at TEXT NOT NULL, archive_json TEXT NOT NULL,
    validation_json TEXT NOT NULL, PRIMARY KEY(rule_id, archived_at)
);
CREATE TRIGGER IF NOT EXISTS memory_archive_release_guard_v32
BEFORE DELETE ON memory_archive_v32
WHEN NOT EXISTS(SELECT 1 FROM memory_reactivation_v32 h
 WHERE h.rule_id=OLD.rule_id AND h.archived_at=OLD.archived_at)
BEGIN SELECT RAISE(ABORT,'archive release requires reactivation history'); END;
"""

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
            conn.execute("PRAGMA busy_timeout = 10000")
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
            if self._memory_conn is None:
                conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA_SQL)
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(rules)").fetchall()
            }
            for col_name, col_ddl in RULE_COLUMN_MIGRATIONS.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE rules ADD COLUMN {col_name} {col_ddl}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rules_domain_regime_status "
                "ON rules (domain, regime_signature, status)"
            )
            conn.executescript(ARCHIVE_SCHEMA_V32)
            conn.executescript(REACTIVATION_SCHEMA_V32)

    @staticmethod
    def _archive_scope_digest(conn, domain, regime_signature):
        rows = [dict(r) for r in conn.execute('''SELECT r.*, m.protected, m.usage_count, m.last_used_at
            FROM rules r LEFT JOIN memory_rule_metadata_v32 m ON r.rule_id=m.rule_id
            WHERE r.domain=? AND r.regime_signature=? ORDER BY r.rule_id''', (domain, regime_signature))]
        policy = conn.execute('SELECT * FROM memory_policies_v32 WHERE domain=? AND regime_signature=?', (domain, regime_signature)).fetchone()
        return hashlib.sha256(json.dumps([rows, dict(policy) if policy else None], sort_keys=True).encode()).hexdigest()

    def archive_scope_digest(self, *, domain: str, regime_signature: str) -> str:
        """Fingerprint the rule/metadata/policy state used by an external evaluator."""
        with self.connection() as conn:
            conn.execute('BEGIN')
            return self._archive_scope_digest(conn, domain, regime_signature)

    def archive_rule(self, rule_id: str, *, expected_digest: str,
                     validation_run_id: str, evidence_ids: list[str],
                     retention_score: float, ood_pass_rate_delta: float) -> bool:
        """Explicit trusted evaluator boundary; does not execute or authenticate tests.

        No automatic archival. Caller must evaluate removal of this exact rule
        against independent baseline/holdout workloads before submitting results.
        """
        from datetime import timedelta
        if not isinstance(validation_run_id, str) or not validation_run_id.strip() or not evidence_ids or any(not isinstance(e,str) or not e.strip() for e in evidence_ids):
            raise ValueError('Removal validation provenance required')
        for value, low, high in ((retention_score,0,1),(ood_pass_rate_delta,-1,1)):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
                raise ValueError('Invalid removal metric')
        if retention_score < .90 or ood_pass_rate_delta < -.05:
            return False
        with self.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row=conn.execute('SELECT * FROM rules WHERE rule_id=?',(rule_id,)).fetchone()
            if row is None or row['status']!='active':
                return False
            domain,regime=row['domain'],row['regime_signature']
            if self._archive_scope_digest(conn,domain,regime)!=expected_digest:
                return False
            meta=conn.execute('SELECT * FROM memory_rule_metadata_v32 WHERE rule_id=?',(rule_id,)).fetchone()
            if not meta or meta['protected'] or meta['usage_count']<1:
                return False
            try:
                dates=[datetime.fromisoformat(v) for v in (row['created_at'],row['updated_at'],meta['last_used_at'])]
                if any(d.tzinfo is None for d in dates) or max(dates)>datetime.now(UTC)-timedelta(days=30):
                    return False
            except (TypeError,ValueError,OverflowError):
                return False
            policy=conn.execute('SELECT max_operational_rules FROM memory_policies_v32 WHERE domain=? AND regime_signature=?',(domain,regime)).fetchone()
            if not policy:
                return False
            active=conn.execute("SELECT count(*) FROM rules WHERE domain=? AND regime_signature=? AND status='active'",(domain,regime)).fetchone()[0]
            operational=conn.execute("SELECT count(*) FROM rules WHERE domain=? AND regime_signature=? AND status IN ('active','candidate','downgraded')",(domain,regime)).fetchone()[0]
            deferred_table=conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_deferred_v32'").fetchone()
            deferred=conn.execute('SELECT count(*) FROM memory_deferred_v32 WHERE domain=? AND regime=?',(domain,regime)).fetchone()[0] if deferred_table else 0
            if active<=1 or operational+deferred<=policy[0]:
                return False
            now=utc_now_iso()
            proof={'rule_id':rule_id,'scope_digest':expected_digest,'validation_run_id':validation_run_id,'evidence_ids':evidence_ids,'retention_score':retention_score,'ood_pass_rate_delta':ood_pass_rate_delta,'trusted_external_attestation':True}
            conn.execute('INSERT INTO memory_archive_v32 VALUES(?,?,?,?)',(rule_id,now,json.dumps(dict(row),sort_keys=True),self.scrub_and_dump(proof)))
            conn.execute("UPDATE rules SET status='archived',updated_at=? WHERE rule_id=?",(now,rule_id))
            self._memory_audit(conn,'memory_rule_archived',proof)
            return True

    def reactivate_rule(self, rule_id: str, *, expected_digest: str,
                        env_id: str, source_run_id: str, validation_run_id: str,
                        retention_score: float, ood_pass_rate_delta: float) -> bool:
        """Explicit reactivation; fresh stored holdout, external retention attestation.

        The database and observation writer are trusted boundaries. No tool execution
        or automatic reactivation is performed here.
        """
        for value in (env_id, source_run_id, validation_run_id):
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError('Nonempty canonical provenance required')
        if source_run_id == validation_run_id:
            return False
        for value, low, high in ((retention_score,0,1),(ood_pass_rate_delta,-1,1)):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
                raise ValueError('Invalid reactivation metric')
        if retention_score < .90 or ood_pass_rate_delta < -.05:
            return False
        def key(value):
            try:
                return ('json',json.dumps(json.loads(value),sort_keys=True,separators=(',',':'),allow_nan=False))
            except (ValueError,TypeError):
                return ('text',value.strip())
        with self.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row=conn.execute('SELECT * FROM rules WHERE rule_id=?',(rule_id,)).fetchone()
            archive=conn.execute('SELECT * FROM memory_archive_v32 WHERE rule_id=?',(rule_id,)).fetchone()
            if not row or row['status']!='archived' or not archive:
                return False
            domain,regime=row['domain'],row['regime_signature']
            if self._archive_scope_digest(conn,domain,regime)!=expected_digest:
                return False
            policy=conn.execute('SELECT max_operational_rules FROM memory_policies_v32 WHERE domain=? AND regime_signature=?',(domain,regime)).fetchone()
            count=conn.execute("SELECT count(*) FROM rules WHERE domain=? AND regime_signature=? AND status IN ('active','candidate','downgraded')",(domain,regime)).fetchone()[0]
            if not policy or count>=policy[0] or env_id==row['source_session_id']:
                return False
            try:
                archived_at=datetime.fromisoformat(archive['archived_at'])
                cutoff=max(archived_at,datetime.fromisoformat(row['updated_at']))
                if cutoff.tzinfo is None:
                    return False
                matched=[]
                for tx in conn.execute('SELECT id,env_id,state_json,action,next_state_json,created_at FROM state_transitions ORDER BY id'):
                    if key(tx['action'])!=key(row['action_rule']):
                        continue
                    state=json.loads(tx['state_json'])
                    if not isinstance(state,dict):
                        continue
                    limits=state.get('technical_limits')
                    if compute_regime_signature(limits if isinstance(limits,list) else None)!=regime:
                        continue
                    stamp=datetime.fromisoformat(tx['created_at'])
                    source=state.get('source_run_id')
                    if stamp<=cutoff:
                        if tx['env_id']==env_id or source==source_run_id:
                            return False
                        continue
                    if tx['env_id']!=env_id or source!=source_run_id:
                        continue
                    if stamp>datetime.now(UTC) or state.get('evidence_role')!='holdout':
                        return False
                    outcome=json.loads(tx['next_state_json'])
                    if not isinstance(outcome,dict) or outcome.get('ok') is not True or outcome.get('failed') is True or outcome.get('invariant_ok') is False or outcome.get('violations'):
                        return False
                    matched.append(f'reactivation_ok:id:{tx["id"]}')
                if len(matched)<3:
                    return False
                evidence=json.loads(row['evidence_ids_json'])
                if not isinstance(evidence,list):
                    return False
            except (ValueError,TypeError,OverflowError):
                return False
            now=utc_now_iso()
            proof={'rule_id':rule_id,'scope_digest':expected_digest,'env_id':env_id,'source_run_id':source_run_id,'validation_run_id':validation_run_id,'evidence_ids':matched,'retention_score':retention_score,'ood_pass_rate_delta':ood_pass_rate_delta,'trusted_external_attestation':True}
            conn.execute('INSERT INTO memory_reactivation_v32 VALUES(?,?,?,?,?)',(rule_id,archive['archived_at'],now,json.dumps(dict(archive),sort_keys=True),self.scrub_and_dump(proof)))
            conn.execute('DELETE FROM memory_archive_v32 WHERE rule_id=?',(rule_id,))
            changed=conn.execute("UPDATE rules SET status='active',evidence_ids_json=?,rollback_snapshot_json=NULL,quarantine_reason=NULL,updated_at=? WHERE rule_id=? AND status='archived'",(self.scrub_and_dump(list(dict.fromkeys(evidence+matched))),now,rule_id))
            if changed.rowcount!=1:
                raise RuntimeError('Reactivation state changed')
            self._memory_audit(conn,'memory_rule_reactivated',proof)
            return True

    def scrub_and_dump(self, data: Any) -> str:
        scrubbed = self.scrubber.scrub_value(data).value
        return json.dumps(scrubbed, ensure_ascii=False, sort_keys=True)

    def scrub_text(self, text: Any) -> str:
        if text is None:
            return ""
        if isinstance(text, (dict, list)):
            text = json.dumps(text, ensure_ascii=False, sort_keys=True)
        return str(self.scrubber.scrub_text(str(text)).value)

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
                "payload": _safe_json_loads(row["payload_json"], {}),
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

    def upsert_regime_rule(
        self,
        *,
        rule_id: str,
        domain: str,
        condition_pattern: str,
        action_rule: str,
        regime_signature: str = "global",
        confidence: float = 0.85,
        status: str = "active",
        source_session_id: str | None = None,
        evidence_ids: list[str] | None = None,
        preserve_lifecycle: bool = False,
    ) -> None:
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        now = utc_now_iso()
        evidence_json = self.scrub_and_dump(evidence_ids or [])
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM rules WHERE rule_id = ?",
                (rule_id,),
            ).fetchone()
            if existing is not None and conn.execute("SELECT 1 FROM memory_archive_v32 WHERE rule_id=?", (rule_id,)).fetchone():
                raise ValueError("Archived identity cannot be upserted; use explicit safety quarantine")
            if existing is not None and preserve_lifecycle:
                identity = (self.scrub_text(domain), self.scrub_text(condition_pattern),
                            self.scrub_text(action_rule), self.scrub_text(regime_signature or "global"))
                if identity != tuple(existing[k] for k in ("domain", "condition_pattern", "action_rule", "regime_signature")):
                    raise ValueError("Existing rule identity differs")
                old = _safe_json_loads(existing["evidence_ids_json"], [])
                if not isinstance(old, list):
                    raise ValueError("Invalid stored evidence")
                merged = list(dict.fromkeys([*old, *(evidence_ids or [])]))
                merged_json = self.scrub_and_dump(merged)
                if merged_json != existing["evidence_ids_json"]:
                    conn.execute(
                        "UPDATE rules SET evidence_ids_json=?, updated_at=? WHERE rule_id=?",
                        (merged_json, now, rule_id),
                    )
                return
            snapshot_json = (
                flat_rule_snapshot(existing)
                if existing is not None
                else None
            )
            conn.execute(
                """
                INSERT INTO rules (
                    rule_id, domain, condition_pattern, action_rule,
                    confidence, status, success_count, failure_count,
                    source_session_id, regime_signature, quarantine_reason,
                    evidence_ids_json, rollback_snapshot_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, NULL, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    domain = excluded.domain,
                    condition_pattern = excluded.condition_pattern,
                    action_rule = excluded.action_rule,
                    confidence = excluded.confidence,
                    status = excluded.status,
                    source_session_id = COALESCE(excluded.source_session_id, rules.source_session_id),
                    regime_signature = excluded.regime_signature,
                    quarantine_reason = NULL,
                    evidence_ids_json = excluded.evidence_ids_json,
                    rollback_snapshot_json = excluded.rollback_snapshot_json,
                    updated_at = excluded.updated_at
                """,
                (
                    rule_id,
                    self.scrub_text(domain),
                    self.scrub_text(condition_pattern),
                    self.scrub_text(action_rule),
                    float(confidence),
                    self.scrub_text(status),
                    source_session_id,
                    self.scrub_text(regime_signature or "global"),
                    evidence_json,
                    snapshot_json,
                    now,
                    now,
                ),
            )

    def quarantine_rule(
        self,
        rule_id: str,
        *,
        reason: str,
        evidence_ids: list[str] | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
    ) -> bool:
        now = utc_now_iso()
        clean_reason = self.scrub_text(reason)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                return False
            snapshot_json = flat_rule_snapshot(row)
            existing_evidence = _safe_json_loads(row["evidence_ids_json"], [])
            if not isinstance(existing_evidence, list):
                existing_evidence = []
            merged_evidence = list(dict.fromkeys(existing_evidence + (evidence_ids or [])))
            conn.execute(
                """
                UPDATE rules
                SET status = 'quarantined',
                    quarantine_reason = ?,
                    evidence_ids_json = ?,
                    rollback_snapshot_json = ?,
                    updated_at = ?
                WHERE rule_id = ?
                """,
                (
                    clean_reason,
                    self.scrub_and_dump(merged_evidence),
                    snapshot_json,
                    now,
                    rule_id,
                ),
            )
            regime_sig = row["regime_signature"]
            source_session = row["source_session_id"]
        self.log_audit(
            "rule_quarantined_direct",
            {
                "rule_id": rule_id,
                "reason": clean_reason,
                "regime_signature": regime_sig,
            },
            run_id=run_id,
            session_id=session_id or source_session,
        )
        return True

    def rollback_rule(
        self,
        rule_id: str,
        *,
        run_id: str | None = None,
        session_id: str | None = None,
    ) -> bool:
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM rules WHERE rule_id = ?",
                (rule_id,),
            ).fetchone()
            if conn.execute("SELECT 1 FROM memory_archive_v32 WHERE rule_id=?", (rule_id,)).fetchone():
                return False
            if row is None or not row["rollback_snapshot_json"]:
                return False
            snap = _safe_json_loads(row["rollback_snapshot_json"], None)
            if not isinstance(snap, dict):
                return False
            current_snapshot = flat_rule_snapshot(row)
            current_evidence = _safe_json_loads(row["evidence_ids_json"], [])
            snap_evidence = _safe_json_loads(snap.get("evidence_ids_json"), [])
            if not isinstance(current_evidence, list):
                current_evidence = []
            if not isinstance(snap_evidence, list):
                snap_evidence = []
            merged_evidence = list(dict.fromkeys(snap_evidence + current_evidence))
            conn.execute(
                """
                UPDATE rules
                SET domain = ?,
                    condition_pattern = ?,
                    action_rule = ?,
                    confidence = ?,
                    status = ?,
                    success_count = ?,
                    failure_count = ?,
                    regime_signature = ?,
                    quarantine_reason = ?,
                    evidence_ids_json = ?,
                    rollback_snapshot_json = ?,
                    updated_at = ?
                WHERE rule_id = ?
                """,
                (
                    snap["domain"],
                    snap["condition_pattern"],
                    snap["action_rule"],
                    snap["confidence"],
                    snap["status"],
                    snap["success_count"],
                    snap["failure_count"],
                    snap.get("regime_signature", "global"),
                    snap.get("quarantine_reason"),
                    self.scrub_and_dump(merged_evidence),
                    current_snapshot,
                    now,
                    rule_id,
                ),
            )
        self.log_audit(
            "rule_rolled_back",
            {
                "rule_id": rule_id,
                "restored_status": snap["status"],
                "restored_confidence": snap["confidence"],
                "regime_signature": snap.get("regime_signature", "global"),
            },
            run_id=run_id,
            session_id=session_id or snap.get("source_session_id"),
        )
        return True

    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM rules WHERE rule_id=?", (rule_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_consolidation_checkpoint(self, *, env_id: str, domain: str,
                                     regime_signature: str) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT last_transition_id FROM consolidation_checkpoints "
                "WHERE env_id=? AND domain=? AND regime_signature=?",
                (env_id, domain, regime_signature),
            ).fetchone()
        return int(row[0]) if row else 0

    def advance_consolidation_checkpoint(self, *, env_id: str, domain: str,
                                         regime_signature: str, expected_id: int,
                                         last_transition_id: int,
                                         conn: sqlite3.Connection) -> None:
        """Call inside the SAME write transaction as durable evidence processing.

        Caller owns the transaction and must roll back on any exception.
        """
        if not conn.in_transaction:
            raise RuntimeError("An active write transaction is required")
        if expected_id < 0 or last_transition_id < expected_id:
            raise ValueError("Invalid checkpoint progression")
        key = (env_id, domain, regime_signature)
        row = conn.execute(
            "SELECT last_transition_id FROM consolidation_checkpoints "
            "WHERE env_id=? AND domain=? AND regime_signature=?", key,
        ).fetchone()
        if (int(row[0]) if row else 0) != expected_id:
            raise RuntimeError("Checkpoint changed concurrently")
        if last_transition_id and not conn.execute(
            "SELECT 1 FROM state_transitions WHERE env_id=? AND id=?",
            (env_id, last_transition_id),
        ).fetchone():
            raise ValueError("Checkpoint transition does not belong to environment")
        conn.execute(
            "INSERT INTO consolidation_checkpoints VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(env_id, domain, regime_signature) DO UPDATE SET "
            "last_transition_id=excluded.last_transition_id, updated_at=excluded.updated_at",
            (*key, last_transition_id, utc_now_iso()),
        )

    def _memory_audit(self, conn: sqlite3.Connection, event: str,
                      payload: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO audit_logs(event_type,payload_json,created_at) VALUES(?,?,?)",
            (event, self.scrub_and_dump(payload), utc_now_iso()),
        )

    def set_memory_policy(self, *, domain: str, regime_signature: str,
                          max_operational_rules: int) -> bool:
        """Store a proposed budget. Enforcement is a later integration stage."""
        if type(max_operational_rules) is not int or max_operational_rules < 0:
            raise ValueError("Budget must be a nonnegative integer")
        domain = self.scrub_text(domain.strip())
        regime_signature = self.scrub_text(regime_signature.strip())
        if not domain or not regime_signature:
            raise ValueError("Domain and regime are required")
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute(
                "SELECT max_operational_rules FROM memory_policies_v32 WHERE domain=? AND regime_signature=?",
                (domain, regime_signature),
            ).fetchone()
            if old is not None and old[0] == max_operational_rules:
                return False
            conn.execute(
                "INSERT INTO memory_policies_v32 VALUES(?,?,?,?) "
                "ON CONFLICT(domain,regime_signature) DO UPDATE SET "
                "max_operational_rules=excluded.max_operational_rules,updated_at=excluded.updated_at",
                (domain, regime_signature, max_operational_rules, utc_now_iso()),
            )
            self._memory_audit(conn, "memory_policy_configured", {
                "domain": domain, "regime_signature": regime_signature,
                "max_operational_rules": max_operational_rules, "enforced": True})
            return True

    def get_memory_policy(self, *, domain: str, regime_signature: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM memory_policies_v32 WHERE domain=? AND regime_signature=?",
                (domain, regime_signature),
            ).fetchone()
            return dict(row) if row is not None else None

    def set_rule_protection(self, rule_id: str, *, protected: bool) -> bool:
        """Record archival protection intent; never overrides safety quarantine."""
        if type(protected) is not bool:
            raise ValueError("protected must be boolean")
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute("SELECT 1 FROM rules WHERE rule_id=?", (rule_id,)).fetchone():
                raise KeyError(rule_id)
            old = conn.execute("SELECT protected FROM memory_rule_metadata_v32 WHERE rule_id=?", (rule_id,)).fetchone()
            if bool(old[0] if old else 0) == protected:
                return False
            conn.execute(
                "INSERT INTO memory_rule_metadata_v32(rule_id,protected) VALUES(?,?) "
                "ON CONFLICT(rule_id) DO UPDATE SET protected=excluded.protected",
                (rule_id, int(protected)),
            )
            self._memory_audit(conn, "memory_protection_configured", {"rule_id": rule_id, "protected": protected})
            return True

    def record_rule_usage(self, rule_id: str, *, event_id: str) -> bool:
        """Record explicit execution usage, not retrieval. Retries are idempotent."""
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("event_id is required")
        # Hash the caller's stable event identity rather than storing raw text.
        key = hashlib.sha256(event_id.strip().encode("utf-8")).hexdigest()
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM rules WHERE rule_id=?", (rule_id,)).fetchone()
            if row is None:
                raise KeyError(rule_id)
            if conn.execute("SELECT 1 FROM memory_usage_events_v32 WHERE rule_id=? AND event_id=?", (rule_id,key)).fetchone():
                return False
            if row[0] != "active":
                raise ValueError("Usage requires an active rule")
            now = utc_now_iso()
            conn.execute("INSERT INTO memory_usage_events_v32 VALUES(?,?,?)", (rule_id,key,now))
            conn.execute(
                "INSERT INTO memory_rule_metadata_v32(rule_id,usage_count,last_used_at) VALUES(?,1,?) "
                "ON CONFLICT(rule_id) DO UPDATE SET usage_count=usage_count+1,last_used_at=excluded.last_used_at",
                (rule_id,now),
            )
            return True

    def get_rule_memory_metadata(self, rule_id: str) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT r.rule_id,COALESCE(m.protected,0) AS protected, "
                "COALESCE(m.usage_count,0) AS usage_count,m.last_used_at "
                "FROM rules r LEFT JOIN memory_rule_metadata_v32 m ON r.rule_id=m.rule_id WHERE r.rule_id=?",
                (rule_id,),
            ).fetchone()
            if row is None:
                raise KeyError(rule_id)
            return dict(row)

    def list_rules_for_regime(
        self,
        domain: str,
        *,
        regime_signature: str = "global",
        include_global_fallback: bool = True,
        statuses: tuple[str, ...] = ("active",),
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit must be a positive integer")
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        regimes = [regime_signature]
        if include_global_fallback and regime_signature != "global":
            regimes.append("global")
        regime_placeholders = ",".join("?" for _ in regimes)
        query = (
            f"SELECT * FROM rules WHERE domain = ? "
            f"AND regime_signature IN ({regime_placeholders}) "
            f"AND status IN ({placeholders}) "
            f"ORDER BY confidence DESC, updated_at DESC"
        )
        params: list[Any] = [domain, *regimes, *statuses]
        if limit is not None:
            query += ", rule_id ASC LIMIT ?"
            params.append(limit)
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def passes_retention_gate(
        *,
        retention_score: float,
        ood_pass_rate_delta: float,
        min_retention: float = 0.90,
        min_delta: float = -0.05,
    ) -> bool:
        values = (retention_score, ood_pass_rate_delta, min_retention, min_delta)
        if not all(math.isfinite(v) for v in values):
            return False
        return (0 <= retention_score <= 1 and -1 <= ood_pass_rate_delta <= 1
                and 0 <= min_retention <= 1 and -1 <= min_delta <= 1
                and retention_score >= min_retention and ood_pass_rate_delta >= min_delta)

    def record_consolidation_run(
        self,
        *,
        domain: str,
        regime_chain: list[str],
        target_regime_signature: str,
        anchor_regime_signature: str,
        retention_score: float,
        ood_pass_rate_delta: float = 0.0,
        transfer_delta: float = 0.0,
        quarantined_rules: list[str] | None = None,
        rollback_count: int = 0,
        promoted: bool = False,
        status: str = "recorded",
        run_id: str | None = None,
        session_id: str | None = None,
        consolidation_id: str | None = None,
    ) -> str:
        cid = consolidation_id or str(uuid4())
        clean_domain = self.scrub_text(domain)
        chain_json = self.scrub_and_dump(regime_chain)
        quarantined_json = self.scrub_and_dump(quarantined_rules or [])
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO consolidation_runs (
                    consolidation_id, domain, regime_chain_json,
                    target_regime_signature, anchor_regime_signature,
                    retention_score, ood_pass_rate_delta, transfer_delta,
                    quarantined_rules_json, rollback_count, promoted,
                    status, run_id, session_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    clean_domain,
                    chain_json,
                    self.scrub_text(target_regime_signature),
                    self.scrub_text(anchor_regime_signature),
                    float(retention_score),
                    float(ood_pass_rate_delta),
                    float(transfer_delta),
                    quarantined_json,
                    int(rollback_count),
                    1 if promoted else 0,
                    self.scrub_text(status),
                    run_id,
                    session_id,
                    now,
                ),
            )
        self.log_audit(
            "consolidation_recorded",
            {
                "consolidation_id": cid,
                "domain": clean_domain,
                "target_regime_signature": target_regime_signature,
                "anchor_regime_signature": anchor_regime_signature,
                "retention_score": float(retention_score),
                "ood_pass_rate_delta": float(ood_pass_rate_delta),
                "transfer_delta": float(transfer_delta),
                "rollback_count": int(rollback_count),
                "promoted": bool(promoted),
                "status": status,
            },
            run_id=run_id,
            session_id=session_id,
        )
        return cid

    def list_consolidation_runs(
        self,
        domain: str,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM consolidation_runs
                WHERE domain = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (domain, safe_limit),
            ).fetchall()
        return [
            {
                "consolidation_id": row["consolidation_id"],
                "domain": row["domain"],
                "regime_chain": _safe_json_loads(row["regime_chain_json"], []),
                "target_regime_signature": row["target_regime_signature"],
                "anchor_regime_signature": row["anchor_regime_signature"],
                "retention_score": float(row["retention_score"]),
                "ood_pass_rate_delta": float(row["ood_pass_rate_delta"]),
                "transfer_delta": float(row["transfer_delta"]),
                "quarantined_rules": _safe_json_loads(row["quarantined_rules_json"], []),
                "rollback_count": int(row["rollback_count"]),
                "promoted": bool(row["promoted"]),
                "status": row["status"],
                "run_id": row["run_id"],
                "session_id": row["session_id"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]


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
            conn.execute("BEGIN IMMEDIATE")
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
                "state": copy.deepcopy(_safe_json_loads(row["state_json"], {})),
                "action": row["action"],
                "next_state": copy.deepcopy(_safe_json_loads(row["next_state_json"], {})),
            }
            for row in rows
        ]
    def get_transitions_after(self, after_id: int = 0, *, limit: int = 1000) -> list[dict[str, Any]]:
        """Read a bounded page ordered by persistent database identity."""
        if after_id < 0 or not 1 <= limit <= 10000:
            raise ValueError("Invalid transition cursor or page size")
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, step_index, state_json, action, next_state_json, created_at "
                "FROM state_transitions WHERE env_id=? AND id>? ORDER BY id LIMIT ?",
                (self.env_id, after_id, limit),
            ).fetchall()
        return [{"id": int(r["id"]), "step_index": int(r["step_index"]),
                 "state": _safe_json_loads(r["state_json"], {}), "action": r["action"],
                 "next_state": _safe_json_loads(r["next_state_json"], {}),
                 "created_at": r["created_at"]} for r in rows]
