"""Offline V3.7.1 cross-process integration gate. Uses a fresh isolated database."""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker
from app.world_model.model_registry import ModelRegistry
from app.world_model.loop import PredictionErrorController
from app.envs.mock_grid_env import MockGridEnv

LEARNED = '''def predict_next_state(state, action):
    dx, dy = 0, 0
    if action == "UP":
        dy = -1
    elif action == "DOWN":
        dy = 1
    elif action == "LEFT":
        dx = -1
    elif action == "RIGHT":
        dx = 1
    x, y = state["x"] + dx, state["y"] + dy
    if x < 0 or y < 0 or x >= state["width"] or y >= state["height"] or [x, y] in state["walls"]:
        x, y = state["x"], state["y"]
    return {**state, "x": x, "y": y, "steps": state["steps"] + 1}

def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
'''

class OfflinePatcher:
    calls = 0
    async def propose_patch(self, *args, **kwargs):
        self.calls += 1
        return LEARNED

class Guard:
    def check_and_record_state(self, *args, **kwargs):
        pass


DOMAIN = 'qa_automation'
DISCOVERY = 'replay-holdout-prod'
HOLDOUT = 'independent-holdout-prod'
RID = 'auto-qa_automation-58632c66a5ce'
LIMITS = ['playwright-chromium', 'timeout<=30s', 'p95_step_sla<=2s']
UNSAFE = ['playwright-chromium', 'timeout<=2s', 'strict_zero_retry_invariant']
ACTION = json.dumps({'type':'wait_for_frame_and_click','target':'checkout-pay'})

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def snapshot(db):
    with db.connection() as conn:
        require(conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'DB integrity failed')
        return {table: [dict(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY rowid')]
                for table in ('rules','state_transitions','audit_logs','ewm_models_v371','ewm_active_v371')}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',',':'), allow_nan=False).encode()).hexdigest()

def rule(db):
    row = db.get_rule(RID)
    require(row is not None, 'Expected rule missing')
    return dict(row)

def cycle(db, run_id, **kw):
    return AutonomousLearningWorker(db, max_promotions_per_cycle=2).run_cycle(
        domain=DOMAIN, env_id=DISCOVERY, run_id=run_id,
        regime_signature=kw.pop('regime_signature', compute_regime_signature(LIMITS)), **kw)

def observations(db, env, source, role, outcome=None):
    store = SQLiteTransitionStore(db, env_id=env)
    for i in range(3):
        store.log_transition(state={'locator': "frameLocator('#checkout').getByRole('button', name='Pay')",
            'technical_limits': LIMITS, 'source_run_id': source, 'evidence_role': role},
            action=ACTION, next_state={'ok':True,'step':i+1,'duration_ms':420} if outcome is None else outcome)

def failure(limits, violation):
    return [{'tool_name':'playwright_runner','result':{'ok':False,'invariant_ok':False,'violations':[violation],'technical_limits':limits}}]

def validate(db, run, env=HOLDOUT, source='run-holdout-a-3'):
    return cycle(db, run, holdout_env_id=env, source_run_id=source, retention_score=.96, ood_pass_rate_delta=.04)

def controller(db, root, patcher):
    reg = ModelRegistry(db, env_id='ewm-e2e', contract='mock-grid-v1')
    c = PredictionErrorController(env=MockGridEnv(), patcher=patcher, guardrails=Guard(),
        models_dir=root/'models', transition_store=SQLiteTransitionStore(db, env_id='ewm-e2e'),
        model_registry=reg, mdl_refactor_interval=0, sandbox_timeout_sec=10)
    return c, reg

def seed(db, root):
    first=cycle(db,'run-novel-fail-1',recent_tool_failures=failure(LIMITS,'detached_frame_on_checkout_modal'))
    require(first.hard_contradiction and not first.promoted_rules and first.quarantined_by_hook, 'Cold start gate failed')
    observations(db, DISCOVERY,'run-fix-a-2','discovery')
    created=cycle(db,'run-discovery-a-2')
    require(RID in created.consolidated_candidates and not created.promoted_rules, 'Candidate creation failed')
    candidate=rule(db)
    require(candidate['status']=='candidate','Candidate status incorrect')
    require(not validate(db,'run-reject-missing').promoted_rules,'Missing holdout promoted')
    require(rule(db)==candidate,'Candidate mutated without evidence')
    observations(db,'negative-holdout','run-negative','holdout',{'ok':False})
    require(not validate(db,'run-reject-negative','negative-holdout','run-negative').promoted_rules,'Negative holdout promoted')
    require(rule(db)==candidate,'Negative holdout mutated candidate')
    observations(db,HOLDOUT,'run-holdout-a-3','holdout')
    promoted=validate(db,'run-promote-a-4')
    require(promoted.promoted_rules==[RID],f'Promotion failed: {promoted}')
    active=rule(db)
    require(active['status']=='active','No active rule')
    require(not validate(db,'run-repeat-a-5').promoted_rules,'Duplicate promotion')
    unsafe=cycle(db,'run-unsafe-c-6',regime_signature=compute_regime_signature(UNSAFE),
        holdout_env_id=HOLDOUT, recent_tool_failures=failure(UNSAFE,'strict_zero_retry_invariant'),
        source_run_id='run-holdout-a-3',retention_score=.96,ood_pass_rate_delta=.04)
    require(unsafe.hard_contradiction and not unsafe.promoted_rules and rule(db)==active,'Unsafe update')
    patcher=OfflinePatcher(); c,reg=controller(db,root,patcher)
    r=asyncio.run(c.step_and_learn('UP'))
    require(not r.prediction_matched and r.patched and c.model_version==2 and patcher.calls==1,'Learning failed')
    require(asyncio.run(c.step_and_learn('RIGHT')).prediction_matched,'Learned prediction failed')
    snap=snapshot(db)
    return {'promoted_rules':[RID],'active_rule':active,'snapshot':snap,'model_hash':reg.load().sha256,
            'model_version':2,'model_evidence_count':reg.snapshot().count,'artifact':str(c.model_path)}

def replay(db,root,prior):
    require(snapshot(db)==prior['snapshot'],'Fresh process snapshot mismatch')
    require(rule(db)==prior['active_rule'],'Active rule changed')
    require(not validate(db,'run-fresh-replay').promoted_rules,'Duplicate promotion after restart')
    require(rule(db)==prior['active_rule'],'Active rule mutated after replay')
    patcher=OfflinePatcher(); c,reg=controller(db,root,patcher)
    require(c.model_version==2 and reg.load().sha256==prior['model_hash'],'Model recovery failed')
    require(c.recovery_diagnostics['verified_transitions']==prior['model_evidence_count'],'Historical replay incomplete')
    actions=['UP','LEFT','RIGHT','RIGHT','DOWN','DOWN','DOWN','RIGHT','RIGHT','RIGHT','DOWN','DOWN','RIGHT']
    for action in actions:
        r=asyncio.run(c.step_and_learn(action))
        require(r.prediction_matched and not r.patched and c.model_version==2,f'Retention failed: {action}')
    require(c.env.is_goal_reached() and patcher.calls==0,'Goal or no-relearning check failed')
    after=snapshot(db)
    for table in ('state_transitions','audit_logs'):
        require(after[table][:len(prior['snapshot'][table])]==prior['snapshot'][table],f'Historical {table} changed')
    for table in ('ewm_models_v371','ewm_active_v371'):
        require(after[table]==prior['snapshot'][table],f'{table} changed')
    require(reg.snapshot().count==prior['model_evidence_count']+len(actions),'Transition count mismatch')
    require(hashlib.sha256(c.model_path.read_bytes()).hexdigest()==prior['model_hash'],'Artifact hash mismatch')
    return {'correct_predictions':len(actions),'new_patches':patcher.calls,'model_version':2,'goal_reached':True,
            'active_rule_preserved':True,'model_hash':reg.load().sha256,'snapshot_digest':digest(after)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-advisory',action='store_true',help='Compatibility flag; this harness is offline only')
    p.add_argument('--phase',choices=['all','seed','replay'],default='all')
    p.add_argument('--run-dir',type=Path)
    args=p.parse_args()
    if args.phase=='all':
        base=Path('workspace'); base.mkdir(exist_ok=True)
        root=Path(tempfile.mkdtemp(prefix='v371-e2e-',dir=base)).resolve() if args.run_dir is None else args.run_dir.resolve()
        if args.run_dir is not None: root.mkdir(parents=True,exist_ok=False)
        for phase in ('seed','replay'):
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--phase',phase,'--run-dir',str(root)],check=True,timeout=180)
        report={'status':'PASSED','scope':'offline synthetic governance and scripted world-model correction','external_provider_calls':0,
                'live_advisory':'NOT_TESTED','seed':json.loads((root/'seed.json').read_text()),'replay':json.loads((root/'replay.json').read_text())}
        (root/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('V3.7.1 OFFLINE E2E: PASSED',root/'report.json'); return
    require(args.run_dir is not None,'Child phase requires run directory')
    root=args.run_dir.resolve(); path=root/'test.db'
    if args.phase=='seed':
        require(not any(Path(str(path)+suffix).exists() for suffix in ('','-wal','-shm')),'Refusing existing database')
    else: require(path.is_file() and (root/'seed.json').is_file(),'Missing seed evidence')
    db=DeltaCoreDB('sqlite:///'+str(path))
    try:
        result=seed(db,root) if args.phase=='seed' else replay(db,root,json.loads((root/'seed.json').read_text(encoding='utf-8')))
    finally: db.close()
    (root/(args.phase+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(args.phase.upper(),'PASSED')

if __name__=='__main__':
    main()
