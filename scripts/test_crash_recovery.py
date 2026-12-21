"""DeltaCore V3.2 Phase 2: deterministic abrupt-process recovery.

Run from the repository root. Requires the validated Phase 1 script.
Only disposable SQLite backups are modified. No server is required.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from test_restart_recovery import (
    DOMAIN, DISCOVERY, HOLDOUT, LIMITS, REG, snapshot, readonly, require,
)
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.workers.continual_loop import AutonomousLearningWorker

EXIT_CRASH = 73
ACTION = json.dumps({"type": "wait_for_frame_and_click", "target": "v32-crash-fixture"})
SOURCE = "v32-crash-discovery"
VALIDATION = "v32-crash-holdout"
CASES = {
    "ledger": ("consolidate", "INSERT OR IGNORE INTO CONSOLIDATION_EVIDENCE_V3", False),
    "checkpoint": ("consolidate", "INSERT INTO CONSOLIDATION_CHECKPOINTS", False),
    "consolidation_commit": ("consolidate", "INSERT INTO CONSOLIDATION_CHECKPOINTS", True),
    "promotion_update": ("promote", "UPDATE RULES SET STATUS='ACTIVE'", False),
    "promotion_audit": ("promote", "INSERT INTO AUDIT_LOGS", False),
    "promotion_commit": ("promote", "UPDATE RULES SET STATUS='ACTIVE'", True),
}


def engine(path):
    return DeltaCoreDB(f"sqlite:///{path.resolve().as_posix()}")


def copy_db(source, target):
    require(not target.exists(), "Refusing to overwrite database")
    with closing(readonly(source)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


def observations(db, role):
    env, source = (DISCOVERY, SOURCE) if role == "discovery" else (HOLDOUT, VALIDATION)
    store = SQLiteTransitionStore(db, env_id=env)
    for step in range(3):
        store.log_transition(
            state={"technical_limits": LIMITS, "source_run_id": source,
                   "evidence_role": role},
            action=ACTION, next_state={"ok": True, "step": step+1},
        )


def cycle(db, stage):
    args = {}
    if stage == "promote":
        args = dict(holdout_env_id=HOLDOUT, source_run_id=VALIDATION,
                    retention_score=.96, ood_pass_rate_delta=.04)
    return AutonomousLearningWorker(db, max_promotions_per_cycle=2).run_cycle(
        domain=DOMAIN, env_id=DISCOVERY, regime_signature=REG,
        run_id="v32-crash-" + stage, **args)


def inspect(path):
    # snapshot performs SQLite integrity and foreign-key checks.
    snap = snapshot(path)
    with closing(readonly(path)) as conn:
        conn.row_factory = sqlite3.Row
        rules = {r["rule_id"]: dict(r) for r in conn.execute("SELECT * FROM rules")}
        ledger = [tuple(r) for r in conn.execute(
            "SELECT * FROM consolidation_evidence_v3 ORDER BY env_id,domain,transition_id")]
        checkpoint = conn.execute(
            "SELECT last_transition_id FROM consolidation_checkpoints "
            "WHERE env_id=? AND domain=? AND regime_signature=?",
            (DISCOVERY, DOMAIN, REG)).fetchone()
        promotions = conn.execute(
            "SELECT COUNT(*) FROM consolidation_runs WHERE promoted=1").fetchone()[0]
        audits = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE event_type='candidate_promoted_after_replay'").fetchone()[0]
        fixture = [r for r in rules.values() if r["action_rule"] == ACTION]
        require(len(fixture) <= 1, "Duplicate fixture rule")
        return dict(snapshot=snap, rules=rules, ledger=ledger,
                    checkpoint=checkpoint[0] if checkpoint else 0,
                    promotions=promotions, audits=audits,
                    fixture=fixture[0] if fixture else None)


def abrupt(case, point):
    print(f"CRASH_INJECTED:{case}:{point}", flush=True)
    # No finally blocks, context-manager cleanup or normal SQLite close.
    os._exit(EXIT_CRASH)


def child(path, case):
    stage, needle, after_commit = CASES[case]
    db = engine(path)
    original = db.connection

    @contextmanager
    def injected_connection():
        hit = False
        promotion_updated = False

        class Proxy:
            def __getattr__(self, name):
                return getattr(conn, name)

            def execute(self, sql, *args, **kwargs):
                nonlocal hit, promotion_updated
                result = conn.execute(sql, *args, **kwargs)
                normalized = " ".join(sql.upper().split())
                if normalized.startswith("UPDATE RULES SET STATUS='ACTIVE'"):
                    promotion_updated = True
                match = normalized.startswith(needle)
                if case == "promotion_audit":
                    match = match and promotion_updated
                if match:
                    require(conn.in_transaction, "Fault point is not inside a transaction")
                    hit = True
                    if not after_commit:
                        abrupt(case, "before_commit")
                return result

        with original() as conn:
            yield Proxy()
        # The real DeltaCoreDB context manager has committed and closed.
        if hit and after_commit:
            abrupt(case, "after_commit")

    db.connection = injected_connection
    try:
        cycle(db, stage)
    finally:
        db.close()
    raise RuntimeError("Fault point was not reached; inspect engine SQL/API changes")


def assert_preserved(base, current, allowed=None):
    for rid, row in base["rules"].items():
        if rid != allowed:
            require(current["rules"].get(rid) == row, f"Existing rule mutated: {rid}")


def assert_candidate(before, after, last_id):
    assert_preserved(before, after)
    require(len(after["rules"]) == len(before["rules"])+1, "Candidate count mismatch")
    rule = after["fixture"]
    require(rule and rule["status"] == "candidate", "Candidate missing")
    require(rule["regime_signature"] == REG, "Wrong candidate regime")
    require(after["checkpoint"] == last_id, "Checkpoint not advanced")
    require(len(after["ledger"]) == len(before["ledger"])+3, "Ledger count mismatch")
    require(set(before["ledger"]) <= set(after["ledger"]), "Old ledger changed")
    require(after["promotions"] == before["promotions"], "Unexpected promotion")
    require(after["audits"] == before["audits"], "Unexpected promotion audit")
    ids = json.loads(rule["evidence_ids_json"])
    require(len(ids) == 3 and len(set(ids)) == 3 and
            all(i.startswith("trace:id:") for i in ids), "Discovery evidence mismatch")


def assert_promoted(before, after):
    candidate = before["fixture"]
    require(candidate and candidate["status"] == "candidate", "Missing initial candidate")
    assert_preserved(before, after, candidate["rule_id"])
    require(set(before["rules"]) == set(after["rules"]), "Rule IDs changed")
    rule = after["fixture"]
    require(rule and rule["rule_id"] == candidate["rule_id"] and
            rule["status"] == "active" and rule["regime_signature"] == REG,
            "Promotion not recovered")
    require(after["ledger"] == before["ledger"], "Discovery ledger changed")
    require(after["checkpoint"] == before["checkpoint"], "Checkpoint changed")
    require(after["promotions"] == before["promotions"]+1, "Promotion count mismatch")
    require(after["audits"] == before["audits"]+1, "Promotion audit mismatch")
    ids = json.loads(rule["evidence_ids_json"])
    old = set(json.loads(candidate["evidence_ids_json"]))
    new = set(ids)-old
    require(old <= set(ids) and len(ids) == len(set(ids)) == 6 and
            len(new) == 3 and all(i.startswith("replay_ok:id:") for i in new),
            "Holdout evidence mismatch")


def run_case(source, directory, case, timeout):
    stage, _, committed = CASES[case]
    directory.mkdir()
    path = directory / "crash.db"
    copy_db(source, path)
    db = engine(path)
    try:
        observations(db, "discovery")
        if stage == "promote":
            result = cycle(db, "consolidate")
            require(len(result.consolidated_candidates) == 1 and not result.promoted_rules,
                    "Candidate setup failed")
            observations(db, "holdout")
    finally:
        db.close()
    before = inspect(path)
    with closing(readonly(path)) as conn:
        last_id = conn.execute("SELECT MAX(id) FROM state_transitions WHERE env_id=?",
                               (DISCOVERY,)).fetchone()[0]
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--child", case,
         "--child-db", str(path.resolve())],
        capture_output=True, text=True, timeout=timeout)
    point = "after_commit" if committed else "before_commit"
    require(proc.returncode == EXIT_CRASH and
            f"CRASH_INJECTED:{case}:{point}" in proc.stdout.splitlines(),
            f"Expected crash not observed: exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    recovered = inspect(path)
    if not committed:
        require(recovered["snapshot"] == before["snapshot"], "Uncommitted state survived")
    elif stage == "consolidate":
        assert_candidate(before, recovered, last_id)
    else:
        assert_promoted(before, recovered)

    db = engine(path)
    try:
        result = cycle(db, stage)
        if committed:
            require(result.scanned_transitions == 0 and not result.promoted_rules
                    and not result.consolidated_candidates, "Committed work repeated")
        elif stage == "consolidate":
            require(result.scanned_transitions == 3 and
                    len(result.consolidated_candidates) == 1 and not result.promoted_rules,
                    "Rolled-back consolidation did not resume")
        else:
            require(result.scanned_transitions == 0 and len(result.promoted_rules) == 1,
                    "Rolled-back promotion did not resume")
    finally:
        db.close()
    final = inspect(path)
    if committed:
        require(final["snapshot"] == recovered["snapshot"], "No-op retry changed state")
    if stage == "consolidate":
        assert_candidate(before, final, last_id)
        # Complete the normal independent holdout pathway after recovery.
        db = engine(path)
        try:
            observations(db, "holdout")
        finally:
            db.close()
        candidate_state = inspect(path)
        db = engine(path)
        try:
            result = cycle(db, "promote")
            require(len(result.promoted_rules) == 1, "Post-crash learning failed")
        finally:
            db.close()
        assert_promoted(candidate_state, inspect(path))
    final = inspect(path)
    db = engine(path)
    try:
        result = cycle(db, "promote")
        require(result.scanned_transitions == 0 and not result.promoted_rules
                and result.promotion_attempts == 0, "Duplicate learning on retry")
    finally:
        db.close()
    require(inspect(path)["snapshot"] == final["snapshot"], "Final retry mutated state")
    return {"case": case, "status": "PASSED", "crash_point": point,
            "rollback_verified": not committed, "commit_preserved": committed,
            "integrity": "ok", "duplicate_promotions": 0,
            "learning_continued": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-db", type=Path,
                        default=Path("workspace/restart-v32-baseline/recovery.db"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--case", choices=list(CASES), action="append")
    parser.add_argument("--child", choices=list(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--child-db", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        require(args.child_db is not None, "Missing child database")
        child(args.child_db, args.child)
        return
    source = args.source_db.resolve()
    initial = inspect(source)
    require(initial["fixture"] is None, "Source already contains crash fixture")
    require(not any(r["status"] == "candidate" for r in initial["rules"].values()),
            "Source contains pending candidates; use validated Phase 1 database")
    if args.run_dir:
        directory = args.run_dir.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    else:
        Path("workspace").mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="crash-v32-", dir="workspace")).resolve()
    report = {"version": "3.2-phase2", "status": "FAILED",
              "source": str(source), "cases": [], "physical_power_loss_tested": False,
              "live_api_tested": False}
    try:
        for case in dict.fromkeys(args.case or CASES):
            print(f"RUN {case}", flush=True)
            result = run_case(source, directory / case, case, args.timeout)
            report["cases"].append(result)
            print(f"PASS {case}", flush=True)
        require(inspect(source)["snapshot"] == initial["snapshot"], "Source database changed")
        report["source_unchanged"] = True
        report["status"] = "PASSED"
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        (directory / "crash_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("REPORT:", directory / "crash_report.json")
    print(f"CRASH RECOVERY V3.2 PHASE 2: PASSED ({len(report['cases'])} cases)")


if __name__ == "__main__":
    main()
