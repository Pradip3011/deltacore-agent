from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker


def _validate_report(report: dict[str, Any]) -> None:
    required = ("domain", "eval_env_id", "replay_env_id", "run_id")
    missing = [k for k in required if not report.get(k)]
    if missing:
        raise ValueError(f"Report missing required fields: {', '.join(missing)}")

    if report["eval_env_id"] == report["replay_env_id"]:
        raise ValueError(
            "eval_env_id and replay_env_id must differ to prevent self-replay certification."
        )


def main(report_path: str, db_url: str, max_promotions: int = 3) -> int:
    path = Path(report_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry report not found: {path}")

    report = json.loads(path.read_text(encoding="utf-8-sig"))
    _validate_report(report)

    domain = str(report["domain"])
    eval_env_id = str(report["eval_env_id"])
    replay_env_id = str(report["replay_env_id"])
    run_id = str(report["run_id"])
    source_run_id_raw = report.get("source_run_id")
    source_run_id = str(source_run_id_raw) if source_run_id_raw is not None else None
    limits = list(report.get("technical_limits") or [])
    regime = compute_regime_signature(limits)

    retention_score = report.get("retention_score")
    ood_delta = report.get("ood_pass_rate_delta")
    metrics_complete = retention_score is not None and ood_delta is not None
    distinct_run = source_run_id is None or source_run_id != run_id

    db = DeltaCoreDB(db_url)
    try:
        store = SQLiteTransitionStore(db, env_id=eval_env_id)
        logged = 0
        for tx in report.get("transitions") or []:
            state = dict(tx.get("state") or {})
            state.setdefault("technical_limits", limits)
            state.setdefault("source_run_id", run_id)
            action_obj = tx.get("action") or {}
            action_val = action_obj if isinstance(action_obj, str) else json.dumps(action_obj)
            store.log_transition(
                state=state,
                action=action_val,
                next_state=tx.get("next_state") or {},
            )
            logged += 1

        failures = [
            {
                "tool_name": str(f.get("tool_name") or "unknown_tool"),
                "result": dict(f.get("result") or {"ok": False}),
            }
            for f in (report.get("tool_failures") or [])
        ]

        worker = AutonomousLearningWorker(db, max_promotions_per_cycle=max_promotions)
        effective_retention = float(retention_score) if (metrics_complete and distinct_run) else None
        effective_ood = float(ood_delta) if (metrics_complete and distinct_run) else None

        summary = worker.run_cycle(
            domain=domain,
            env_id=replay_env_id,
            regime_signature=regime,
            recent_tool_failures=failures,
            retention_score=effective_retention,
            ood_pass_rate_delta=effective_ood,
            run_id=run_id,
            source_run_id=source_run_id,
            max_promotions_per_cycle=max_promotions,
        )

        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "domain": domain,
                    "regime_signature": regime,
                    "transitions_logged": logged,
                    "failures_evaluated": len(failures),
                    "promotion_metrics_applied": effective_retention is not None,
                    "quarantined_by_hook": summary.quarantined_by_hook,
                    "consolidated_candidates": summary.consolidated_candidates,
                    "promoted_rules_capped": list(summary.promoted_rules),
                },
                indent=2,
            )
        )
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report_path")
    parser.add_argument(
        "--db-url",
        default=os.getenv("DELTACORE_DB_URL", "sqlite:///./workspace/deltacore.db"),
    )
    parser.add_argument("--max-promotions", type=int, default=3)
    args = parser.parse_args()
    sys.exit(main(args.report_path, args.db_url, args.max_promotions))