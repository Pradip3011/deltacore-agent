from __future__ import annotations

import sqlite3
from pathlib import Path

from app.memory.db import DeltaCoreDB, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DB_PATH = Path("workspace/novelty_gate.db")
for p in Path("workspace").glob("novelty_gate.db*"):
    p.unlink(missing_ok=True)

LIMITS = ["playwright-chromium", "timeout<=20s", "p95_step_sla<=2s"]
REG_SIG = compute_regime_signature(LIMITS)

TRACES = [
    ("run-n1", "shadow_root_null", "coupon-apply"),
    ("run-n2", "shadow_root_null", "coupon-apply"),
    ("run-n3", "shadow_root_null", "coupon-apply"),
    ("run-n4", "sw_fetch_abort", "quote-refresh"),
    ("run-n5", "QuotaExceededError", "cart-persist"),
]

db = DeltaCoreDB(f"sqlite:///./{DB_PATH.as_posix()}")
worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)

try:
    quarantined_all: list[str] = []
    for run_id, code, target in TRACES:
        summary = worker.run_cycle(
            domain="qa_automation",
            env_id="novelty-lab",
            regime_signature=REG_SIG,
            recent_tool_failures=[
                {
                    "tool_name": "playwright_runner",
                    "result": {
                        "ok": False,
                        "invariant_ok": False,
                        "violations": [code],
                        "target": target,
                        "technical_limits": LIMITS,
                    },
                }
            ],
            retention_score=0.95,
            ood_pass_rate_delta=0.01,
            run_id=run_id,
            source_run_id=run_id,
        )
        quarantined_all.extend(summary.quarantined_by_hook)
        assert summary.promoted_rules == []
        print(run_id, code, "->", summary.quarantined_by_hook)
finally:
    db.close()

conn = sqlite3.connect(DB_PATH)
rows = conn.execute(
    "SELECT rule_id, status, regime_signature FROM rules WHERE status = 'quarantined' ORDER BY rule_id"
).fetchall()
conn.close()

print("QUARANTINED_COUNT:", len(rows))
for r in rows:
    print(" ", r)