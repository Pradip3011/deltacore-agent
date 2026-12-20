"""Continual-learning A -> B -> C verification harness for DeltaCoreDB & RuleRevisor."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from app.memory.db import DeltaCoreDB, compute_regime_signature
from app.memory.rule_revision import RuleRevisor


def run_continual_eval(db_path: str = "workspace/deltacore.db") -> None:
    db = DeltaCoreDB(f"sqlite:///{db_path}")
    try:
        revisor = RuleRevisor(db)

        reg_a = compute_regime_signature(["no maintenance window", "deterministic replayable audit trails"])
        reg_b = compute_regime_signature(["cross-region residency compliance", "replayable latency SLA traces"])
        reg_c = compute_regime_signature(["replay-gated rule promotion with contradiction quarantine"])
        chain = [reg_a, reg_b, reg_c]

        # Seed anchor rule in A and candidate rule for C
        db.upsert_regime_rule(
            rule_id="rule_continual_pass_c",
            domain="continual_eval",
            condition_pattern="ood_pass_rate_delta < -0.05 or retention_score < 0.90",
            action_rule="block promotion and rollback to last verified replay snapshot",
            regime_signature=reg_a,
            confidence=0.82,
            status="downgraded",
            source_session_id="continual-abc-pass",
            evidence_ids=["bench:a", "bench:b"],
        )
        pass_res = revisor.promote_with_retention_gate(
            "rule_continual_pass_c",
            regime_chain=chain,
            anchor_regime_signature=reg_a,
            target_regime_signature=reg_c,
            retention_score=0.95,
            ood_pass_rate_delta=0.02,
            transfer_delta=0.14,
            run_id="continual-pass-run-1",
            session_id="continual-abc-pass",
            evidence_ids=["bench:c-pass"],
        )
        print(
            f"[PASS CASE] rule={pass_res.rule_id} status={pass_res.new_status} "
            f"promoted={pass_res.promoted} cid={pass_res.consolidation_id}"
        )

        # Seed an active rule that regresses on retention during C -> should quarantine
        db.upsert_regime_rule(
            rule_id="rule_continual_fail_c",
            domain="continual_eval",
            condition_pattern="ood_pass_rate_delta < -0.05 or retention_score < 0.90",
            action_rule="block promotion and rollback to last verified replay snapshot",
            regime_signature=reg_b,
            confidence=0.90,
            status="active",
            source_session_id="continual-abc-fail",
            evidence_ids=["bench:b"],
        )
        fail_res = revisor.promote_with_retention_gate(
            "rule_continual_fail_c",
            regime_chain=chain,
            anchor_regime_signature=reg_a,
            target_regime_signature=reg_c,
            retention_score=0.72,
            ood_pass_rate_delta=-0.18,
            transfer_delta=-0.05,
            run_id="continual-fail-run-1",
            session_id="continual-abc-fail",
            evidence_ids=["bench:c-fail"],
        )
        print(
            f"[FAIL CASE] rule={fail_res.rule_id} status={fail_res.new_status} "
            f"promoted={fail_res.promoted} cid={fail_res.consolidation_id}"
        )

        # Verify rollback restores prior active status
        restored = db.rollback_rule(
            "rule_continual_fail_c",
            run_id="continual-rollback-run-1",
            session_id="continual-abc-fail",
        )
        print(f"[ROLLBACK] rule_continual_fail_c restored={restored}")
    finally:
        db.close()

    with sqlite3.connect(db_path) as conn:
        print("=== CONSOLIDATION_RUNS (LATEST 5) ===")
        for row in conn.execute(
            """
            SELECT consolidation_id, target_regime_signature, retention_score,
                   ood_pass_rate_delta, rollback_count, promoted, status
            FROM consolidation_runs
            ORDER BY created_at DESC, rowid DESC
            LIMIT 5
            """
        ).fetchall():
            print(row)

        print("=== AUDIT_LOGS (LATEST 5) ===")
        for row in conn.execute(
            "SELECT id, event_type, session_id, run_id FROM audit_logs ORDER BY id DESC LIMIT 5"
        ).fetchall():
            print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A -> B -> C continual-learning check.")
    parser.add_argument("--db-path", default="workspace/deltacore.db")
    args = parser.parse_args()
    run_continual_eval(args.db_path)


if __name__ == "__main__":
    main()