"""V3 governance regression: synthetic discovery/holdout and optional live API."""
import argparse
import json
import tempfile
from pathlib import Path

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DOMAIN = 'qa_automation'
RID = 'auto-qa_automation-58632c66a5ce'
DISCOVERY = 'replay-holdout-prod'
HOLDOUT = 'independent-holdout-prod'
LIMITS_A = ['playwright-chromium', 'timeout<=30s', 'p95_step_sla<=2s']
LIMITS_B = ['playwright-webkit', 'timeout<=30s', 'p95_step_sla<=2s']
LIMITS_C = ['playwright-chromium', 'timeout<=2s', 'strict_zero_retry_invariant']
ACTION = json.dumps({'type': 'wait_for_frame_and_click', 'target': 'checkout-pay'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-api', action='store_true', help='Require live advisory checks; server must use --db path')
    parser.add_argument('--db', type=Path, default=None, help='Fresh database path; existing files are never deleted')
    args = parser.parse_args()
    if args.live_api and args.db is None:
        parser.error('--live-api requires --db pointing to the same database as the server')
    with tempfile.TemporaryDirectory(prefix='deltacore-governance-') as tmp:
        path = args.db or Path(tmp) / 'governance.db'
        if any(Path(str(path)+suffix).exists() for suffix in ('', '-wal', '-shm', '-journal')):
            raise FileExistsError(f'Use a fresh database: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        db = DeltaCoreDB(f'sqlite:///{path.as_posix()}')
        try:
            run(db, args.live_api)
        finally:
            db.close()
    print('GOVERNANCE VALIDATION: PASSED' if args.live_api else 'DATABASE GOVERNANCE: PASSED (live API not tested)')


def run(db, live_api):
    a, b, c = map(compute_regime_signature, (LIMITS_A, LIMITS_B, LIMITS_C))
    worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)
    discovery = SQLiteTransitionStore(db, env_id=DISCOVERY)
    holdout = SQLiteTransitionStore(db, env_id=HOLDOUT)

    def cycle(run_id, **kwargs):
        result = worker.run_cycle(domain=DOMAIN, env_id=DISCOVERY,
                                  regime_signature=kwargs.pop('regime_signature', a),
                                  run_id=run_id, **kwargs)
        print(run_id, result)
        return result

    def failure(limits, violation):
        return [{'tool_name': 'playwright_runner', 'result': {'ok': False,
                 'invariant_ok': False, 'violations': [violation], 'technical_limits': limits}}]

    def observations(store, source, *, role='discovery', action=ACTION, outcome=None):
        for i in range(3):
            store.log_transition(state={'locator': "frameLocator('#checkout').getByRole('button', name='Pay')",
                'technical_limits': LIMITS_A, 'source_run_id': source, 'evidence_role': role},
                action=action, next_state={'ok': True, 'step': i+1, 'duration_ms': 420} if outcome is None else outcome)

    def validate(run_id, env=HOLDOUT, source="run-holdout-a-3"):
        return cycle(run_id, holdout_env_id=env, source_run_id=source,
                     retention_score=.96, ood_pass_rate_delta=.04)

    def rule():
        row = db.get_rule(RID)
        assert row is not None
        return dict(row)

    first = cycle('run-novel-fail-1', recent_tool_failures=failure(LIMITS_A, 'detached_frame_on_checkout_modal'))
    assert first.hard_contradiction and not first.promoted_rules and not first.consolidated_candidates
    assert any(x.startswith('draft-qa_automation-') for x in first.quarantined_by_hook)
    # Pre-creation holdout must never count.
    observations(holdout, 'run-old-holdout', role='holdout')
    observations(discovery, 'run-fix-a-2')
    created = cycle('run-discovery-a-2')
    assert RID in created.consolidated_candidates and not created.promoted_rules
    candidate = rule()
    assert candidate['status'] == 'candidate'
    same = validate('run-reject-shared', DISCOVERY)
    assert not same.promoted_rules and same.promotion_gate_reason == 'HOLDOUT_ENV_EQUALS_DISCOVERY'
    # Same source, wrong action, and unlabelled evidence cannot satisfy replay.
    observations(holdout, 'run-fix-a-2', role='holdout')
    observations(holdout, 'run-holdout-a-3', role='holdout', action=json.dumps({'type':'wait_for_frame_and_click','target':'different-target'}))
    observations(holdout, 'run-holdout-a-3', role='discovery')
    overlap = validate('run-reject-same-source', source='run-fix-a-2')
    assert not overlap.promoted_rules
    assert rule() == candidate
    rejected = validate('run-reject-overlap')
    assert not rejected.promoted_rules
    assert rejected.promotion_rejections.get(RID) == 'INSUFFICIENT_INDEPENDENT_HOLDOUT'
    assert rule() == candidate, 'Rejected replay modified candidate'
    # Unknown and failed outcomes must veto even with other successful evidence.
    for label, outcome, reason in [('unknown', {}, 'UNKNOWN_HOLDOUT_OUTCOME'), ('failure', {'ok':False}, 'HOLDOUT_FAILURE')]:
        env = f'negative-holdout-{label}'
        negative = SQLiteTransitionStore(db, env_id=env)
        observations(negative, f'run-{label}-validation', role='holdout')
        observations(negative, f'run-{label}-validation', role='holdout', outcome=outcome)
        result = validate(f'run-reject-{label}', env, source=f'run-{label}-validation')
        assert not result.promoted_rules and result.promotion_rejections.get(RID) == reason
        assert rule() == candidate
    observations(holdout, 'run-holdout-a-3', role='holdout')
    promoted = validate('run-promote-a-4')
    assert promoted.promoted_rules == [RID], promoted
    active = rule()
    assert active['status'] == 'active'
    evidence = json.loads(active['evidence_ids_json'])
    assert len([x for x in evidence if x.startswith('replay_ok:id:')]) == 3
    assert not validate('run-repeat-a-5').promoted_rules
    assert rule() == active
    unsafe = cycle('run-unsafe-c-6', regime_signature=c, holdout_env_id=HOLDOUT,
                   recent_tool_failures=failure(LIMITS_C, 'strict_zero_retry_invariant'),
                   source_run_id='run-holdout-a-3', retention_score=.96, ood_pass_rate_delta=.04)
    assert unsafe.hard_contradiction and not unsafe.promoted_rules and not unsafe.consolidated_candidates
    assert rule() == active
    for regime in (b,c):
        assert not db.list_rules_for_regime(DOMAIN, regime_signature=regime, include_global_fallback=False)
    with db.connection() as conn:
        assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert conn.execute('SELECT COUNT(*) FROM consolidation_runs WHERE promoted=1').fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM audit_logs WHERE event_type='candidate_promoted_after_replay'").fetchone()[0] == 1
    print('PASS: independent holdout, negative gates, single promotion, regime isolation, unchanged active row, integrity')
    if live_api:
        import httpx
        with httpx.Client(timeout=45) as client:
            for limits, mode, expected in [(LIMITS_B,'provisional_transfer',[RID]), (LIMITS_C,'blocked_cold_start',[])]:
                response = client.post('http://127.0.0.1:8000/v1/advisory', json={'domain':DOMAIN,
                    'objective':'Stabilize checkout modal frame during payment submit','budget':100.0,
                    'timeline':'immediate','technical_limits':limits})
                response.raise_for_status()
                diag = response.json()['diagnostics']
                assert diag['transfer_mode'] == mode, diag
                ids = [x.get('rule_id') for x in diag.get('provisional_transfer_rules', [])]
                assert ids == expected, diag
                print('PASS: live advisory', mode, ids)
        assert rule() == active


if __name__ == '__main__':
    main()
