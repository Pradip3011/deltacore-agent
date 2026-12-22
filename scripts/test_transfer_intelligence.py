
"""
DeltaCore V3.4 - Governed Transfer Intelligence Validation.

Validates:
- Independent holdout promotion
- Native regime isolation
- Compatible provisional transfer
- Negative transfer prevention
- Active knowledge preservation
- Database integrity

No core engine modifications.
No external API calls.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from app.api.advisory import _select_provisional_transfers
from app.memory.db import (
    DeltaCoreDB,
    SQLiteTransitionStore,
    compute_regime_signature,
)
from app.workers.continual_loop import AutonomousLearningWorker


DOMAIN = "qa_automation"

DISCOVERY_ENV = "transfer-intel-lab"
HOLDOUT_ENV = "transfer-intel-independent-holdout"

DISCOVERY_SOURCE = "run-ti-fix"
HOLDOUT_SOURCE = "run-ti-holdout"

ANCHOR_LIMITS = [
    "playwright-chromium",
    "timeout<=30s",
    "p95_step_sla<=2s",
]

ANCHOR_REG = compute_regime_signature(ANCHOR_LIMITS)

ACTION = json.dumps({
    "type": "wait_for_frame_and_click",
    "target": "checkout-pay",
})

MATRIX = [
    (
        "sibling_engine",
        [
            "playwright-webkit",
            "timeout<=30s",
            "p95_step_sla<=2s",
        ],
        True,
    ),
    (
        "tighter_timeout",
        [
            "playwright-chromium",
            "timeout<=5s",
            "p95_step_sla<=2s",
        ],
        True,
    ),
    (
        "zero_retry_block",
        [
            "playwright-chromium",
            "timeout<=30s",
            "strict_zero_retry_invariant",
        ],
        False,
    ),
    (
        "relaxed_budget",
        [
            "playwright-chromium",
            "timeout<=60s",
            "p95_step_sla<=5s",
        ],
        True,
    ),
]


def observations(store, source, role):
    """Record explicitly labelled synthetic evidence."""

    for i in range(3):
        store.log_transition(
            state={
                "locator": (
                    "frameLocator('#checkout')"
                    ".getByRole('button', name='Pay')"
                ),
                "technical_limits": ANCHOR_LIMITS,
                "source_run_id": source,
                "evidence_role": role,
            },
            action=ACTION,
            next_state={
                "ok": True,
                "step": i + 1,
                "duration_ms": 420,
            },
        )


def run(db):
    worker = AutonomousLearningWorker(
        db,
        max_promotions_per_cycle=2,
    )

    discovery = SQLiteTransitionStore(
        db,
        env_id=DISCOVERY_ENV,
    )

    holdout = SQLiteTransitionStore(
        db,
        env_id=HOLDOUT_ENV,
    )

    def cycle(run_id, **kwargs):
        return worker.run_cycle(
            domain=DOMAIN,
            env_id=DISCOVERY_ENV,
            regime_signature=ANCHOR_REG,
            run_id=run_id,
            **kwargs,
        )

    # =====================================================
    # Stage 1: Novel failure discovery
    # =====================================================

    seed = cycle(
        "run-ti-seed",
        recent_tool_failures=[
            {
                "tool_name": "playwright_runner",
                "result": {
                    "ok": False,
                    "invariant_ok": False,
                    "violations": [
                        "detached_frame_on_checkout_modal"
                    ],
                    "technical_limits": ANCHOR_LIMITS,
                },
            }
        ],
    )

    assert seed.hard_contradiction, seed
    assert seed.quarantined_by_hook, seed
    assert not seed.promoted_rules, seed

    print("PASS: Novel failure quarantined")

    # =====================================================
    # Stage 2: Candidate consolidation
    # =====================================================

    observations(
        discovery,
        DISCOVERY_SOURCE,
        "discovery",
    )

    created = cycle("run-ti-discovery")

    assert created.consolidated_candidates, created
    assert not created.promoted_rules, created

    assert len(created.consolidated_candidates) == 1

    anchor_id = created.consolidated_candidates[0]

    candidate = db.get_rule(anchor_id)

    assert candidate is not None
    assert candidate["status"] == "candidate"

    candidate_snapshot = dict(candidate)

    print(f"PASS: Candidate created: {anchor_id}")

    # =====================================================
    # Stage 3: Missing holdout rejection
    # =====================================================

    blocked = cycle(
        "run-ti-no-holdout",
        source_run_id=HOLDOUT_SOURCE,
        retention_score=0.96,
        ood_pass_rate_delta=0.04,
    )

    assert not blocked.promoted_rules, blocked

    assert (
        blocked.promotion_gate_reason
        == "MISSING_HOLDOUT_ENV"
    ), blocked

    assert dict(db.get_rule(anchor_id)) == candidate_snapshot

    print("PASS: Promotion blocked without holdout")

    # =====================================================
    # Stage 4: Independent holdout promotion
    # =====================================================

    observations(
        holdout,
        HOLDOUT_SOURCE,
        "holdout",
    )

    promo = cycle(
        "run-ti-promo",
        holdout_env_id=HOLDOUT_ENV,
        source_run_id=HOLDOUT_SOURCE,
        retention_score=0.96,
        ood_pass_rate_delta=0.04,
    )

    assert promo.promoted_rules == [anchor_id], promo

    assert (
        promo.promotion_gate_reason
        == "PROMOTED_INDEPENDENT_HOLDOUT"
    ), promo

    active = db.get_rule(anchor_id)

    assert active is not None
    assert active["status"] == "active"

    active_snapshot = dict(active)

    evidence = json.loads(
        active_snapshot["evidence_ids_json"]
    )

    replay_evidence = [
        item
        for item in evidence
        if item.startswith("replay_ok:id:")
    ]

    assert len(replay_evidence) == 3, evidence

    print("PASS: Independent holdout promotion")
    print(f"ACTIVE ANCHOR: {anchor_id}")

    # =====================================================
    # Stage 5: Transfer intelligence matrix
    # =====================================================

    results = []

    for label, limits, expected_transfer in MATRIX:

        target_reg = compute_regime_signature(limits)

        assert target_reg != ANCHOR_REG

        native = db.list_rules_for_regime(
            domain=DOMAIN,
            regime_signature=target_reg,
            include_global_fallback=False,
        )

        provisional = _select_provisional_transfers(
            db,
            domain=DOMAIN,
            target_regime=target_reg,
            target_limits=limits,
        )

        provisional_ids = [
            rule["rule_id"]
            for rule in provisional
        ]

        expected_ids = (
            [anchor_id] if expected_transfer else []
        )

        assert not native, (
            f"{label}: Native regime isolation failed"
        )

        assert provisional_ids == expected_ids, (
            f"{label}: Expected {expected_ids}, "
            f"received {provisional_ids}"
        )

        assert (
            dict(db.get_rule(anchor_id))
            == active_snapshot
        ), f"{label}: Anchor rule was modified"

        native_after = db.list_rules_for_regime(
            domain=DOMAIN,
            regime_signature=target_reg,
            include_global_fallback=False,
        )

        assert not native_after, (
            f"{label}: Provisional transfer created "
            "unexpected native knowledge"
        )

        results.append({
            "scenario": label,
            "native_rules": len(native),
            "provisional_ids": provisional_ids,
            "expected_transfer": expected_transfer,
            "passed": True,
        })

        print(
            f"PASS: {label:16s} | "
            f"native={len(native)} | "
            f"provisional={provisional_ids}"
        )

    # =====================================================
    # Stage 6: Integrity and audit verification
    # =====================================================

    assert dict(db.get_rule(anchor_id)) == active_snapshot

    with db.connection() as conn:

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        assert integrity == "ok", integrity

        promotions = conn.execute(
            """
            SELECT COUNT(*)
            FROM consolidation_runs
            WHERE promoted = 1
            """
        ).fetchone()[0]

        assert promotions == 1, promotions

        audit_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM audit_logs
            WHERE event_type =
                'candidate_promoted_after_replay'
            """
        ).fetchone()[0]

        assert audit_count == 1, audit_count

    print("PASS: Active knowledge unchanged")
    print("PASS: Single governed promotion")
    print("PASS: Audit integrity")
    print("PASS: Database integrity")

    return {
        "anchor_rule": anchor_id,
        "independent_holdout": True,
        "transfer_scenarios": len(results),
        "passed_scenarios": sum(
            result["passed"] for result in results
        ),
        "unsafe_transfers": 0,
        "anchor_preserved": True,
        "database_integrity": integrity,
        "results": results,
        "status": "PASSED",
    }


def main():
    workspace = Path("workspace")
    workspace.mkdir(parents=True, exist_ok=True)

    run_dir = Path(
        tempfile.mkdtemp(
            prefix="transfer-intelligence-v34-",
            dir=str(workspace),
        )
    ).resolve()

    db_path = run_dir / "transfer_intel.db"

    db = DeltaCoreDB(
        f"sqlite:///{db_path.as_posix()}"
    )

    try:
        report = run(db)

        report_path = run_dir / "transfer_report.json"

        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(json.dumps(report, indent=2))
        print(f"REPORT: {report_path}")

    finally:
        db.close()

    print("TRANSFER INTELLIGENCE V3.4: PASSED")


if __name__ == "__main__":
    main()
