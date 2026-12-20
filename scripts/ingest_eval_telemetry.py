from __future__ import annotations

import json
import sys
from pathlib import Path

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker


def main(report_path: str) -> None:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    domain = report["domain"]
    eval_env_id = report["eval_env_id"]          # e.g. "ci-pytest-pr-42"
    replay_env_id = report["replay_env_id"]      # distinct source env for replay gate
    run_id = report["run_id"]
    limits = report.get("technical_limits", [])
    regime = compute_regime_signature(limits)

    db = DeltaCoreDB("sqlite:///./workspace/deltacore.db")
    try:
        store = SQLiteTransitionStore(db, env_id=eval_env_id)
        for tx in report.get("transitions", []):
            store.log_transition(
                state={**tx["state"], "technical_limits": limits},
                action=tx["action"],
                next_state=tx["next_state"],
            )

        failures = [
            {"tool_name": f["tool_name"], "result": f["result"]}
            for f in report.get("tool_failures", [])
        ]

        worker = AutonomousLearningWorker(db)
        summary = worker.run_cycle(
            domain=domain,
            env_id=replay_env_id,
            regime_signature=regime,
            recent_tool_failures=failures,
            retention_score=report.get("retention_score"),
            ood_pass_rate_delta=report.get("ood_pass_rate_delta"),
            run_id=run_id,
        )
        print(summary)
    finally:
        db.close()


if __name__ == "__main__":
    main(sys.argv[1])