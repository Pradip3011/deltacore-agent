from __future__ import annotations

import json
from pathlib import Path

from app.api.advisory import _select_provisional_transfers
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DB_PATH = Path("workspace/transfer_intel_gate.db")
for p in Path("workspace").glob("transfer_intel_gate.db*"):
    p.unlink(missing_ok=True)

ANCHOR_LIMITS = ["playwright-chromium", "timeout<=30s", "p95_step_sla<=2s"]
ANCHOR_REG = compute_regime_signature(ANCHOR_LIMITS)

MATRIX = [
    ("sibling_engine", ["playwright-webkit", "timeout<=30s", "p95_step_sla<=2s"]),
    ("tighter_timeout", ["playwright-chromium", "timeout<=5s", "p95_step_sla<=2s"]),
    ("zero_retry_block", ["playwright-chromium", "timeout<=30s", "strict_zero_retry_invariant"]),
    ("relaxed_budget", ["playwright-chromium", "timeout<=60s", "p95_step_sla<=5s"]),
]

db = DeltaCoreDB(f"sqlite:///./{DB_PATH.as_posix()}")
worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)
store = SQLiteTransitionStore(db, env_id="transfer-intel-lab")

try:
    worker.run_cycle(
        domain="qa_automation",
        env_id="transfer-intel-lab",
        regime_signature=ANCHOR_REG,
        recent_tool_failures=[
            {
                "tool_name": "playwright_runner",
                "result": {
                    "ok": False,
                    "invariant_ok": False,
                    "violations": ["detached_frame_on_checkout_modal"],
                    "technical_limits": ANCHOR_LIMITS,
                },
            }
        ],
        retention_score=0.95,
        ood_pass_rate_delta=0.02,
        run_id="run-ti-seed",
        source_run_id="run-ti-seed",
    )
    for i in range(3):
        store.log_transition(
            state={
                "locator": "frameLocator('#checkout').getByRole('button', name='Pay')",
                "technical_limits": ANCHOR_LIMITS,
                "source_run_id": "run-ti-fix",
            },
            action=json.dumps({"type": "wait_for_frame_and_click", "target": "checkout-pay"}),
            next_state={"ok": True, "step": i + 1, "duration_ms": 420},
        )
    promo = worker.run_cycle(
        domain="qa_automation",
        env_id="transfer-intel-lab",
        regime_signature=ANCHOR_REG,
        recent_tool_failures=[],
        retention_score=0.96,
        ood_pass_rate_delta=0.04,
        run_id="run-ti-promo",
        source_run_id="run-ti-fix",
    )
    assert promo.promoted_rules, "Anchor rule did not promote."

    for label, limits in MATRIX:
        target_reg = compute_regime_signature(limits)
        native = db.list_rules_for_regime(domain="qa_automation", regime_signature=target_reg)
        provisional = _select_provisional_transfers(
            db,
            domain="qa_automation",
            target_regime=target_reg,
            target_limits=limits,
        )
        print(
            f"{label:16s} | native={len(native)} | provisional={[r['rule_id'] for r in provisional]}"
        )
finally:
    db.close()