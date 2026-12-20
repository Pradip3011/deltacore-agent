"""Live verification script for regime isolation, rollback, and trace consolidation."""

from __future__ import annotations

import os
import sqlite3
import sys

import httpx

from app.memory.consolidator import TraceConsolidator
from app.memory.db import (
    DeltaCoreDB,
    SQLiteTransitionStore,
    compute_regime_signature,
    resolve_sqlite_path,
)
from app.memory.state_graph import SymbolicStateGraph

DB_URL = os.getenv("DELTACORE_DB_URL", "sqlite:///./workspace/deltacore.db")
BASE_URL = os.getenv("DELTACORE_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def main() -> None:
    db = DeltaCoreDB(DB_URL)
    graph = SymbolicStateGraph(db)

    limits = ["strict fifo ordering", "no duplicate writes"]
    regime = compute_regime_signature(limits)

    try:
        # 1. Seed isolated test rules
        graph.record_rule(
            rule_id="mem-fifo-1",
            domain="mem_test",
            condition_pattern="queue_lag > 500",
            action_rule="dedupe by outbox_id",
            confidence=0.92,
            regime_signature=regime,
        )
        graph.record_rule(
            rule_id="mem-glob-1",
            domain="mem_test",
            condition_pattern="p99_spike",
            action_rule="enable circuit breaker",
            confidence=0.85,
            regime_signature="global",
        )

        # 2. Regime isolation check
        r_match_resp = httpx.post(
            f"{BASE_URL}/v1/advisory",
            timeout=120.0,
            json={
                "domain": "mem_test",
                "objective": "Keep FIFO queue healthy",
                "budget": 0.5,
                "timeline": "24h",
                "technical_limits": limits,
                "session_id": "verify-match",
            },
        )
        r_match_resp.raise_for_status()
        r_match = r_match_resp.json()

        r_diff_resp = httpx.post(
            f"{BASE_URL}/v1/advisory",
            timeout=120.0,
            json={
                "domain": "mem_test",
                "objective": "Run offline batch job",
                "budget": 0.5,
                "timeline": "24h",
                "technical_limits": ["eventual consistency ok"],
                "session_id": "verify-diff",
            },
        )
        r_diff_resp.raise_for_status()
        r_diff = r_diff_resp.json()

        match_ids = [r["rule_id"] for r in r_match["diagnostics"]["regime_matched_rules"]]
        diff_ids = [r["rule_id"] for r in r_diff["diagnostics"]["regime_matched_rules"]]
        print("MATCH:", match_ids)
        print("DIFF:", diff_ids)

        if "mem-fifo-1" not in match_ids:
            raise AssertionError("Expected mem-fifo-1 in matching regime rules.")
        if "mem-fifo-1" in diff_ids:
            raise AssertionError("Regime leak: mem-fifo-1 appeared in non-matching regime.")

        # 3. Quarantine + rollback evidence union check
        httpx.post(
            f"{BASE_URL}/v1/rules/mem-fifo-1/quarantine",
            timeout=60.0,
            json={"reason": "shadow diff check", "run_id": "verify-q", "evidence_ids": ["ev-q-check"]},
        ).raise_for_status()
        httpx.post(f"{BASE_URL}/v1/rules/mem-fifo-1/rollback", timeout=60.0).raise_for_status()

        # 4. Trace consolidation -> candidate rule check
        store = SQLiteTransitionStore(db, env_id="verify-cons-env")
        for _ in range(3):
            store.log_transition(
                {"technical_limits": limits},
                "use idempotent outbox consumer",
                {"ok": True},
            )
        cons = TraceConsolidator(db, min_support=3).consolidate_env(
            env_id="verify-cons-env",
            domain="mem_test",
        )
        print("CONSOLIDATED:", cons)

        # 5. Confirm active vs candidate separation in SQLite
        db_file = resolve_sqlite_path(DB_URL)
        with sqlite3.connect(db_file, timeout=10.0) as conn:
            fifo_row = conn.execute(
                "SELECT status, evidence_ids_json FROM rules WHERE rule_id = ?",
                ("mem-fifo-1",),
            ).fetchone()
            candidates = conn.execute(
                "SELECT rule_id, status, regime_signature FROM rules "
                "WHERE domain = ? AND status = 'candidate'",
                ("mem_test",),
            ).fetchall()
        print("FIFO_AFTER_ROLLBACK:", fifo_row)
        print("CANDIDATES:", candidates)

        if fifo_row is None or fifo_row[0] != "active":
            raise AssertionError(f"Expected mem-fifo-1 status 'active' after rollback, got {fifo_row!r}")
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, httpx.HTTPError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)