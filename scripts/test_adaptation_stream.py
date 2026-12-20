"""DeltaCore V3.1 synthetic long-horizon adaptation regression."""
from __future__ import annotations
import argparse
import json
import math
import platform
import time
from pathlib import Path
from tempfile import mkdtemp
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DOMAIN = 'qa_automation'
ENV = 'long-term-stream'
HOLDOUT = 'long-term-holdout'
LIMITS = ['playwright-chromium', 'timeout<=30s', 'p95_step_sla<=2s']
UNSAFE = ['playwright-chromium', 'timeout<=2s', 'strict_zero_retry_invariant']
REG = compute_regime_signature(LIMITS)
BAD = compute_regime_signature(UNSAFE)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def percentiles(values):
    values = sorted(values)
    return {f'p{p}_ms': round(values[max(0, math.ceil(len(values)*p/100)-1)], 3)
            for p in (50, 95, 99)} if values else {}


def run_adaptation_stream(tasks, max_rules):
    require(tasks >= 6, 'At least six tasks required')
    expected_active = (tasks+1)//3
    expected_quarantine = (tasks+2)//3 + 1
    require(max_rules >= expected_active + expected_quarantine,
            f'Budget too small for unique-rule workload: need {expected_active+expected_quarantine}')
    Path('workspace').mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix='adaptation-v31-', dir='workspace'))
    path = directory / 'adaptation.db'
    report_path = directory / 'adaptation_report.json'
    db = DeltaCoreDB(f'sqlite:///{path.as_posix()}')
    worker = AutonomousLearningWorker(db, max_promotions_per_cycle=2)
    discovery = SQLiteTransitionStore(db, env_id=ENV)
    holdout = SQLiteTransitionStore(db, env_id=HOLDOUT)
    history = []
    promoted_ids = set()
    peak = 0
    started = time.perf_counter()
    report = {'version':'3.0', 'test_type':'synthetic_integration', 'status':'RUNNING',
              'configuration':{'tasks':tasks,'max_rules':max_rules,'discovery_env':ENV,
                               'holdout_env':HOLDOUT,'python':platform.python_version(),
                               'platform':platform.platform()}, 'history':history,
              'limitations':['Synthetic outcomes and caller-supplied retention/OOD metrics.',
                             'No real execution, drift, restart or stale-rule decay validation.',
                             'Unique rules accumulate; budget is an assertion, not eviction.',
                             'Task latency includes fixture writes and assertions.']}
    def snapshot():
        with db.connection() as conn:
            rows = {r['rule_id']:dict(r) for r in conn.execute('SELECT * FROM rules')}
            runs = conn.execute('SELECT COUNT(*) FROM consolidation_runs').fetchone()[0]
        return rows, runs
    def cycle(run, regime=REG, **kwargs):
        return worker.run_cycle(domain=DOMAIN, env_id=ENV, regime_signature=regime, run_id=run, **kwargs)
    def observations(store, task, source, role, action):
        for step in range(3):
            store.log_transition(state={'locator':f"frameLocator('#task-{task}').getByRole('button')",
                'technical_limits':LIMITS,'source_run_id':source,'evidence_role':role},
                action=action,next_state={'ok':True,'step':step+1,'duration_ms':380})
    try:
        for task in range(1,tasks+1):
            tick = time.perf_counter()
            before, runs_before = snapshot()
            stages = []
            if task%3 == 2:
                kind = 'evidence'
                action = json.dumps({'type':'wait_for_frame_and_click','target':f't-{task}'})
                source = f'task-{task}-fix'
                observations(discovery,task,source,'discovery',action)
                created = cycle(f'task-{task}-discovery')
                stages.append(created)
                require(len(created.consolidated_candidates)==1 and not created.promoted_rules, f'Candidate creation failed: {created}')
                rid = created.consolidated_candidates[0]
                candidate = db.get_rule(rid)
                require(candidate and candidate['status']=='candidate','Expected candidate')
                validation_source = f'task-{task}-holdout'
                # Negative control before writing any eligible holdout evidence.
                rejected = cycle(f'task-{task}-negative',holdout_env_id=HOLDOUT,source_run_id=validation_source,
                                 retention_score=.96,ood_pass_rate_delta=.04)
                stages.append(rejected)
                require(not rejected.promoted_rules and rejected.promotion_rejections.get(rid)=='INSUFFICIENT_INDEPENDENT_HOLDOUT',f'Negative gate failed: {rejected}')
                require(db.get_rule(rid)==candidate,'Rejected replay mutated candidate')
                observations(holdout,task,validation_source,'holdout',action)
                result = cycle(f'task-{task}-promo',holdout_env_id=HOLDOUT,source_run_id=validation_source,
                               retention_score=.96,ood_pass_rate_delta=.04)
                stages.append(result)
                require(result.promoted_rules==[rid],f'Independent promotion failed: {result}')
                require(rid not in promoted_ids,'Duplicate promotion')
                active = db.get_rule(rid)
                evidence = json.loads(active['evidence_ids_json'])
                require(len([x for x in evidence if x.startswith('replay_ok:id:')])==3,'Expected three holdout IDs')
                promoted_ids.add(rid)
            else:
                unsafe = task%3==0
                kind = 'unsafe' if unsafe else 'discovery'
                result = cycle(f'task-{task}-{kind}', BAD if unsafe else REG,
                    recent_tool_failures=[{'tool_name':'playwright_runner','result':{'ok':False,'invariant_ok':False,
                        'violations':['strict_zero_retry_invariant' if unsafe else f'novel_fault_family_{task}'],
                        'technical_limits':UNSAFE if unsafe else LIMITS}}])
                stages.append(result)
                require(result.hard_contradiction and not result.promoted_rules and not result.consolidated_candidates,
                        f'Hard veto failed: {result}')
            after,runs = snapshot()
            for rid,row in before.items():
                if row['status']=='active':
                    require(after.get(rid)==row,f'Active knowledge mutated: {rid}')
            active_ids = {rid for rid,row in after.items() if row['status']=='active'}
            require(active_ids==promoted_ids,'Active rule set mismatch')
            require(all(after[r]['regime_signature']==REG for r in active_ids),'Unsafe active regime')
            require(len(after)<=max_rules,'Rule budget exceeded')
            require(runs>=runs_before,'Consolidation audit count decreased')
            peak=max(peak,len(after))
            elapsed=round((time.perf_counter()-tick)*1000,3)
            record={'task':task,'cycle_type':kind,'active':len(active_ids),
                    'quarantined':sum(r['status']=='quarantined' for r in after.values()),
                    'total_rules':len(after),'promoted_rules':result.promoted_rules,'elapsed_ms':elapsed,
                    'worker_cycles':len(stages),'worker_ms':sum(s.elapsed_ms for s in stages),
                    'scanned_transitions':sum(s.scanned_transitions for s in stages),
                    'checkpoint':max(s.consolidation_checkpoint for s in stages),
                    'gate_reasons':[s.promotion_gate_reason for s in stages],
                    'promotion_rejections':[s.promotion_rejections for s in stages]}
            history.append(record)
            print(f"TASK {task:04d} | {kind.upper():10} | ACTIVE={record['active']} | QUARANTINED={record['quarantined']} | TOTAL={len(after)} | PROMOTED={len(result.promoted_rules)} | {elapsed:.2f}ms",flush=True)
        rows,runs=snapshot()
        with db.connection() as conn:
            require(conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Integrity failure')
            require(conn.execute('SELECT COUNT(*) FROM consolidation_runs WHERE promoted=1').fetchone()[0]==expected_active,'Promotion audit mismatch')
            require(conn.execute("SELECT COUNT(*) FROM audit_logs WHERE event_type='candidate_promoted_after_replay'").fetchone()[0]==expected_active,'Promotion event mismatch')
            ledger_count=conn.execute('SELECT COUNT(*) FROM consolidation_evidence_v3').fetchone()[0]
            require(ledger_count==3*expected_active,'Discovery ledger count mismatch')
            require(conn.execute('SELECT COUNT(*) FROM consolidation_evidence_v3 WHERE env_id=?',(HOLDOUT,)).fetchone()[0]==0,'Holdout leaked into discovery ledger')
        require(len(promoted_ids)==expected_active,'Final active count mismatch')
        require(sum(r['status']=='quarantined' for r in rows.values())==expected_quarantine,'Quarantine count mismatch')
        require(len(rows)==expected_active+expected_quarantine,'Unexpected rule lifecycle state')
        require(sum(r['scanned_transitions'] for r in history)==3*expected_active,'Unexpected discovery rescan')
        report['metrics']={'total_tasks':tasks,'worker_cycles':sum(r['worker_cycles'] for r in history),
            'active_rules':len(promoted_ids),'quarantined_rules':expected_quarantine,'total_rules':len(rows),
            'peak_rules':peak,'total_promotions':len(promoted_ids),'unsafe_promotions':0,
            'negative_holdout_rejections':expected_active,'consolidation_runs':runs,'discovery_ledger_rows':ledger_count,
            'scanned_discovery_transitions':sum(r['scanned_transitions'] for r in history),
            'database_integrity':'ok','elapsed_seconds':round(time.perf_counter()-started,3),
            'task_latency':percentiles([r['elapsed_ms'] for r in history]),
            'latency_by_type':{k:percentiles([r['elapsed_ms'] for r in history if r['cycle_type']==k]) for k in ('discovery','evidence','unsafe')}}
        report['status']='PASSED'
    except BaseException as exc:
        report['status']='FAILED'
        report['error']=repr(exc)
        raise
    finally:
        db.close()
        report['database_bytes']=sum(p.stat().st_size for p in directory.glob('adaptation.db*'))
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(f'REPORT: {report_path}',flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',type=int,default=6)
    parser.add_argument('--max-rules',type=int,default=5)
    args=parser.parse_args()
    report=run_adaptation_stream(args.tasks,args.max_rules)
    print(json.dumps(report['metrics'],indent=2))
    print('ADAPTATION VALIDATION V3.0: PASSED')

if __name__=='__main__':
    main()
