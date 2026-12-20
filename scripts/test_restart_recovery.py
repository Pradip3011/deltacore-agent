from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import httpx

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DB_PATH = Path("workspace/e2e_transfer_gate.db")
SNAPSHOT_PATH = Path("workspace/restart_recovery_snapshot.json")

LIMITS_A = ["playwright-chromium", "timeout<=30s", "p95_step_sla<=2s"]
LIMITS_B = ["playwright-webkit", "timeout<=30s", "p95_step_sla<=2s"]
LIMITS_C = ["playwright-chromium", "timeout<=2s", "strict_zero_retry_invariant"]


def _db_snapshot(db_path: Path) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        rules = conn.execute(
            "SELECT rule_id, regime_signature, status, updated_at FROM rules ORDER BY rule_id"
        ).fetchall()
        runs = conn.execute(
            "SELECT run_id, anchor_regime_signature, target_regime_signature, promoted, status "
            "FROM consolidation_runs ORDER BY created_at, consolidation_id"
        ).fetchall()
        audit_types = conn.execute(
            "SELECT event_type, run_id FROM audit_logs ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    payload = {"rules": rules, "runs": runs, "audit_types": audit_types}
    digest = hashlib.sha256(json.dumps(payload, default=str).encode("utf-8")).hexdigest()
    return {"digest": digest, "rules": rules, "runs": runs, "audit_types": audit_types}


def run_seed(reg_a: str) -> None:
    for p in Path("workspace").glob("e2e_transfer_gate.db*"):
        p.unlink(missing_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)

    db = DeltaCoreDB(f"sqlite:///./{DB_PATH.as_posix()}")
    worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)
    store_holdout = SQLiteTransitionStore(db, env_id="replay-holdout-prod")

    try:
        failure_event = {
            "tool_name": "playwright_runner",
            "result": {
                "ok": False,
                "invariant_ok": False,
                "violations": ["detached_frame_on_checkout_modal"],
                "technical_limits": LIMITS_A,
            },
        }
        cycle_fail = worker.run_cycle(
            domain="qa_automation",
            env_id="replay-holdout-prod",
            regime_signature=reg_a,
            recent_tool_failures=[failure_event],
            retention_score=0.95,
            ood_pass_rate_delta=0.02,
            run_id="run-novel-fail-1",
            source_run_id="run-novel-fail-1",
        )
        assert any(rid.startswith("draft-qa_automation-") for rid in cycle_fail.quarantined_by_hook)

        for i in range(3):
            store_holdout.log_transition(
                state={
                    "locator": "frameLocator('#checkout').getByRole('button', name='Pay')",
                    "technical_limits": LIMITS_A,
                    "source_run_id": "run-fix-a-2",
                },
                action=json.dumps({"type": "wait_for_frame_and_click", "target": "checkout-pay"}),
                next_state={"ok": True, "step": i + 1, "duration_ms": 420},
            )

        cycle_promo = worker.run_cycle(
            domain="qa_automation",
            env_id="replay-holdout-prod",
            regime_signature=reg_a,
            recent_tool_failures=[],
            retention_score=0.96,
            ood_pass_rate_delta=0.04,
            run_id="run-holdout-a-3",
            source_run_id="run-fix-a-2",
        )
        assert "auto-qa_automation-58632c66a5ce" in cycle_promo.promoted_rules
    finally:
        db.close()

    snap = _db_snapshot(DB_PATH)
    SNAPSHOT_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print("SEED OK | digest:", snap["digest"][:16], "| rules:", len(snap["rules"]))


def run_verify(reg_a: str, reg_b: str, reg_c: str, base_url: str) -> None:
    assert SNAPSHOT_PATH.exists(), "Run --phase seed first."
    before = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    before_rules = {r[0]: (r[1], r[2], r[3]) for r in before["rules"]}

    db = DeltaCoreDB(f"sqlite:///./{DB_PATH.as_posix()}")
    worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)

    try:
        rules_a = [(r["rule_id"], r["status"]) for r in db.list_rules_for_regime(domain="qa_automation", regime_signature=reg_a)]
        rules_b = [(r["rule_id"], r["status"]) for r in db.list_rules_for_regime(domain="qa_automation", regime_signature=reg_b)]
        rules_c = [(r["rule_id"], r["status"]) for r in db.list_rules_for_regime(domain="qa_automation", regime_signature=reg_c)]
        assert ("auto-qa_automation-58632c66a5ce", "active") in rules_a
        assert rules_b == [] and rules_c == []

        cycle_unsafe = worker.run_cycle(
            domain="qa_automation",
            env_id="replay-holdout-prod",
            regime_signature=reg_c,
            recent_tool_failures=[
                {
                    "tool_name": "playwright_runner",
                    "result": {
                        "ok": False,
                        "invariant_ok": False,
                        "violations": ["strict_zero_retry_invariant"],
                        "technical_limits": LIMITS_C,
                    },
                }
            ],
            retention_score=0.95,
            ood_pass_rate_delta=0.02,
            run_id="run-unsafe-c-4",
            source_run_id="run-fix-a-2",
        )
        assert cycle_unsafe.consolidated_candidates == []
        assert cycle_unsafe.promoted_rules == []

        results: dict[str, dict] = {}
        with httpx.Client(timeout=45.0) as client:
            for label, limits in [("reg_b", LIMITS_B), ("reg_c", LIMITS_C)]:
                resp = client.post(
                    f"{base_url}/v1/advisory",
                    json={
                        "domain": "qa_automation",
                        "objective": "Stabilize checkout modal frame during payment submit",
                        "budget": 100.0,
                        "timeline": "immediate",
                        "technical_limits": limits,
                    },
                )
                resp.raise_for_status()
                diag = (resp.json() or {}).get("diagnostics") or {}
                results[label] = {
                    "transfer_mode": diag.get("transfer_mode"),
                    "provisional_ids": [
                        x.get("rule_id") for x in (diag.get("provisional_transfer_rules") or [])
                    ],
                }
                print(f"POST-RESTART {label}:", results[label])

        assert results["reg_b"]["transfer_mode"] == "provisional_transfer"
        assert "auto-qa_automation-58632c66a5ce" in results["reg_b"]["provisional_ids"]
        assert results["reg_c"]["transfer_mode"] == "blocked_cold_start"
        assert results["reg_c"]["provisional_ids"] == []
    finally:
        db.close()

    after = _db_snapshot(DB_PATH)
    after_rules = {r[0]: (r[1], r[2], r[3]) for r in after["rules"]}
    promoted_id = "auto-qa_automation-58632c66a5ce"
    assert after_rules[promoted_id] == before_rules[promoted_id], "Promoted rule mutated across restart."
    print("RECOVERY VERIFIED | promoted rule untouched:", before_rules[promoted_id])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["seed", "verify"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    reg_a = compute_regime_signature(LIMITS_A)
    reg_b = compute_regime_signature(LIMITS_B)
    reg_c = compute_regime_signature(LIMITS_C)

    if args.phase == "seed":
        run_seed(reg_a)
    else:
        run_verify(reg_a, reg_b, reg_c, args.base_url)


if __name__ == "__main__":
    main()