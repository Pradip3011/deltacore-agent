"""DeltaCore V3.2 phase 1: non-destructive, two-process recovery regression.
Run seed and verify as separate commands. Uses the V3.0 adaptation fixture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.memory.db import DeltaCoreDB, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DOMAIN = 'qa_automation'
DISCOVERY = 'long-term-stream'
HOLDOUT = 'long-term-holdout'
LIMITS = ['playwright-chromium', 'timeout<=30s', 'p95_step_sla<=2s']
REG = compute_regime_signature(LIMITS)
OTHER_LIMITS = [
    ['playwright-webkit', 'timeout<=30s', 'p95_step_sla<=2s'],
    ['playwright-chromium', 'timeout<=2s', 'strict_zero_retry_invariant'],
]
REQUIRED = {'rules', 'state_transitions', 'consolidation_runs', 'audit_logs',
            'consolidation_checkpoints', 'consolidation_evidence_v3'}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'),
                      allow_nan=False, default=lambda x: {'blob_hex': x.hex()} if isinstance(x, bytes) else str(x))


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def readonly(path):
    require(path.is_file(), f'Database not found: {path}')
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)


def snapshot(path):
    with closing(readonly(path)) as conn:
        conn.execute('BEGIN')
        require(conn.execute('PRAGMA integrity_check').fetchall() == [('ok',)], 'SQLite integrity failure')
        require(not conn.execute('PRAGMA foreign_key_check').fetchall(), 'Foreign key failure')
        schema = conn.execute('SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name').fetchall()
        names = [r[1] for r in schema if r[0] == 'table']
        require(REQUIRED <= set(names), f'Missing tables: {REQUIRED-set(names)}')
        tables = {}
        for name in names:
            quoted = '"' + name.replace('"', '""') + '"'
            cursor = conn.execute(f'SELECT * FROM {quoted}')
            columns = [d[0] for d in cursor.description]
            rows = sorted(canonical(row) for row in cursor)
            tables[name] = {'rows': len(rows), 'digest': digest([columns, rows])}
        result = {'schema_digest': digest(schema), 'tables': tables}
        result['digest'] = digest(result)
        return result


def validate(path, tasks):
    active_expected = (tasks+1)//3
    quarantine_expected = (tasks+2)//3+1
    with closing(readonly(path)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('BEGIN')
        rules = list(conn.execute('SELECT * FROM rules'))
        counts = Counter(r['status'] for r in rules)
        require(counts == {'active': active_expected, 'quarantined': quarantine_expected}, f'Unexpected lifecycle counts: {counts}')
        transitions = {r['id']: r for r in conn.execute('SELECT * FROM state_transitions')}
        ledger = {r['transition_id']: r for r in conn.execute('SELECT * FROM consolidation_evidence_v3')}
        require(len(ledger) == 3*active_expected, 'Discovery ledger count mismatch')
        require(len(transitions) == 6*active_expected, 'Transition count mismatch')
        used_discovery, used_holdout = set(), set()
        for rule in rules:
            if rule['status'] != 'active':
                continue
            require(rule['regime_signature'] == REG and rule['domain'] == DOMAIN, 'Active regime mismatch')
            require(rule['source_session_id'] == DISCOVERY, 'Rule discovery environment mismatch')
            evidence = json.loads(rule['evidence_ids_json'])
            d_ids = [int(e.split(':')[-1]) for e in evidence if e.startswith('trace:id:')]
            h_ids = [int(e.split(':')[-1]) for e in evidence if e.startswith('replay_ok:id:')]
            require(len(d_ids) == len(set(d_ids)) == len(h_ids) == len(set(h_ids)) == 3, 'Invalid evidence counts')
            require(not set(d_ids)&set(h_ids), 'Overlapping evidence')
            require(not used_discovery.intersection(d_ids) and not used_holdout.intersection(h_ids), 'Evidence reused across rules')
            used_discovery.update(d_ids); used_holdout.update(h_ids)
            sources = []
            for ids, env, role in [(d_ids, DISCOVERY, 'discovery'), (h_ids, HOLDOUT, 'holdout')]:
                runs = set()
                for tid in ids:
                    row = transitions[tid]
                    state = json.loads(row['state_json'])
                    outcome = json.loads(row['next_state_json'])
                    require(row['env_id'] == env and state.get('evidence_role') == role, 'Evidence role/environment mismatch')
                    require(json.loads(row['action']) == json.loads(rule['action_rule']), 'Evidence action mismatch')
                    require(compute_regime_signature(state['technical_limits']) == REG, 'Evidence regime mismatch')
                    require(outcome.get('ok') is True and not outcome.get('failed') and not outcome.get('violations') and outcome.get('invariant_ok') is not False, 'Evidence outcome mismatch')
                    source = state.get('source_run_id')
                    require(isinstance(source, str) and source.strip(), 'Missing source provenance')
                    runs.add(source)
                    if role == 'discovery':
                        item = ledger[tid]
                        require(item['env_id'] == env and item['domain'] == DOMAIN and item['regime'] == REG and item['action'] == rule['action_rule'] and item['outcome'] == 'success', 'Ledger mismatch')
                    else:
                        require(tid not in ledger and row['created_at'] > rule['created_at'], 'Invalid holdout provenance')
                require(len(runs) == 1, 'Unexpected source grouping')
                sources.append(runs)
            require(not sources[0]&sources[1], 'Shared discovery and holdout source')
        require(used_discovery == set(ledger), 'Unaccounted discovery ledger entries')
        require(used_discovery | used_holdout == set(transitions), 'Unaccounted transitions')
        checkpoint = conn.execute('SELECT last_transition_id FROM consolidation_checkpoints WHERE env_id=? AND domain=? AND regime_signature=?', (DISCOVERY, DOMAIN, REG)).fetchone()
        require(checkpoint is not None and checkpoint[0] == max(used_discovery), 'Checkpoint mismatch')
        require(conn.execute('SELECT COUNT(*) FROM consolidation_runs WHERE promoted=1').fetchone()[0] == active_expected, 'Promotion count mismatch')
        require(conn.execute("SELECT COUNT(*) FROM audit_logs WHERE event_type='candidate_promoted_after_replay'").fetchone()[0] == active_expected, 'Promotion audit mismatch')
        return {'active': active_expected, 'quarantined': quarantine_expected, 'checkpoint': checkpoint[0], 'discovery_rows': len(ledger), 'holdout_rows': len(used_holdout)}


def seed(directory, tasks, source):
    require(not directory.exists(), f'Recovery directory already exists: {directory}; choose a new --run-dir')
    directory.mkdir(parents=True, exist_ok=False)
    if source is None:
        script = Path(__file__).resolve().with_name('test_adaptation_stream.py')
        result = subprocess.run([sys.executable, str(script), '--tasks', str(tasks), '--max-rules', str((tasks+1)//3+(tasks+2)//3+1)], check=True, capture_output=True, text=True)
        print(result.stdout, end='')
        reports = [line.removeprefix('REPORT: ').strip() for line in result.stdout.splitlines() if line.startswith('REPORT: ')]
        require(len(reports) == 1, 'Expected one adaptation report path')
        source = Path(reports[0]).parent / 'adaptation.db'
    target = directory / 'recovery.db'
    # SQLite online backup includes committed WAL contents; never copy a live DB with shutil.
    with closing(readonly(source)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
    metrics = validate(target, tasks)
    baseline = {'version': '3.2-phase1', 'tasks': tasks, 'source': str(source.resolve()), 'snapshot': snapshot(target), 'metrics': metrics}
    (directory/'baseline.json').write_text(json.dumps(baseline, indent=2), encoding='utf-8')
    print('SEED PASSED:', json.dumps(metrics), '| digest:', baseline['snapshot']['digest'])
    print('RECOVERY DIRECTORY:', directory.resolve())


def verify(directory):
    target = directory/'recovery.db'
    baseline = json.loads((directory/'baseline.json').read_text(encoding='utf-8'))
    require(baseline['version'] == '3.2-phase1', 'Unsupported baseline')
    expected = baseline['snapshot']
    require(snapshot(target) == expected, 'Persistent state differs before engine initialization')
    db = DeltaCoreDB(f'sqlite:///{target.resolve().as_posix()}')
    try:
        require(snapshot(target) == expected, 'Engine initialization changed persistent state')
        metrics = validate(target, baseline['tasks'])
        require(metrics == baseline['metrics'], 'Recovered metrics mismatch')
        native = db.list_rules_for_regime(domain=DOMAIN, regime_signature=REG)
        require(sum(r['status']=='active' for r in native) == metrics['active'], 'Native active retrieval mismatch')
        for limits in OTHER_LIMITS:
            require(not db.list_rules_for_regime(domain=DOMAIN, regime_signature=compute_regime_signature(limits)), 'Cross-regime native leakage')
        worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)
        cycle = worker.run_cycle(domain=DOMAIN, env_id=DISCOVERY, regime_signature=REG,
                                 run_id='restart-verification', source_run_id='restart-verification-holdout',
                                 holdout_env_id=HOLDOUT, retention_score=.96, ood_pass_rate_delta=.04)
        require(cycle.scanned_transitions == 0 and cycle.consolidation_checkpoint == metrics['checkpoint'], 'Checkpoint was not resumed')
        require(not cycle.promoted_rules and not cycle.consolidated_candidates and cycle.promotion_attempts == 0 and cycle.promotion_gate_reason == 'NO_CANDIDATES', 'Unexpected replay or promotion')
    finally:
        db.close()
    require(snapshot(target) == expected, 'No-op recovery cycle mutated persistent state')
    report = {'status':'PASSED', 'version':'3.2-phase1', 'metrics':metrics, 'digest':expected['digest'], 'scanned_transitions':0, 'duplicate_promotions':0, 'live_api_tested':False}
    (directory/'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('RESTART RECOVERY V3.2 PHASE 1: PASSED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['seed','verify'], required=True)
    parser.add_argument('--run-dir', type=Path, default=Path('workspace/restart-v32-baseline'))
    parser.add_argument('--tasks', type=int, default=6)
    parser.add_argument('--source-db', type=Path)
    args = parser.parse_args()
    if args.phase == 'seed':
        require(args.tasks >= 6, 'At least six tasks required')
        seed(args.run_dir, args.tasks, args.source_db)
    else:
        require(args.source_db is None, '--source-db is seed-only')
        verify(args.run_dir)


if __name__ == '__main__':
    main()
