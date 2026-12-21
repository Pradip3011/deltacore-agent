"""V3.2 synthetic lifecycle stress test. Never opens an existing database."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

from test_memory_reactivation import DOMAIN, REG, LIMITS, ENV, require
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.memory.contradiction_hook import PostToolContradictionHook
from app.workers.continual_loop import AutonomousLearningWorker

RID = 'resilience-stale'
ACTION = 'resilience-click'

def open_db(path):
    return DeltaCoreDB(f'sqlite:///{Path(path).resolve().as_posix()}')

def rows(db, sql, args=()):
    with db.connection() as conn:
        return [tuple(r) for r in conn.execute(sql,args)]

def budget(db,n):
    db.set_memory_policy(domain=DOMAIN,regime_signature=REG,max_operational_rules=n)

def count(db):
    return rows(db,"SELECT count(*) FROM rules WHERE domain=? AND regime_signature=? AND status IN ('active','candidate','downgraded')",(DOMAIN,REG))[0][0]

def seed_rule(db,rid,action):
    db.upsert_regime_rule(rule_id=rid,domain=DOMAIN,regime_signature=REG,condition_pattern='synthetic fixture',action_rule=action,evidence_ids=['seed:'+rid])

def age(db,i):
    db.record_rule_usage(RID,event_id=f'usage-{i}')
    old=(datetime.now(UTC)-timedelta(days=60)).isoformat()
    with db.connection() as conn:
        conn.execute('UPDATE rules SET created_at=?,updated_at=? WHERE rule_id=?',(old,old,RID))
        conn.execute('UPDATE memory_rule_metadata_v32 SET last_used_at=? WHERE rule_id=?',(old,RID))

def observe(db,env,source,action,role='holdout',ok=True):
    store=SQLiteTransitionStore(db,env_id=env)
    for i in range(3):
        store.log_transition({'technical_limits':LIMITS,'source_run_id':source,'evidence_role':role},action,{'ok':ok,'step':i})

def seed(path):
    db=open_db(path)
    budget(db,2)
    seed_rule(db,'resilience-anchor','anchor')
    db.set_rule_protection('resilience-anchor',protected=True)
    seed_rule(db,RID,ACTION)
    age(db,'initial')
    observe(db,ENV,'resilience-discovery','resilience-deferred','discovery')
    result=AutonomousLearningWorker(db).run_cycle(domain=DOMAIN,env_id=ENV,regime_signature=REG,run_id='resilience-seed')
    require(len(result.deferred_rule_ids)==1 and count(db)==2,'deferred pressure missing')
    return db

def archive(db,i):
    return db.archive_rule(RID,expected_digest=db.archive_scope_digest(domain=DOMAIN,regime_signature=REG),validation_run_id=f'removal-{i}',evidence_ids=[f'synthetic-removal-{i}'],retention_score=.96,ood_pass_rate_delta=.04)

def react(db,i):
    return db.reactivate_rule(RID,expected_digest=db.archive_scope_digest(domain=DOMAIN,regime_signature=REG),env_id=f'hold-{i}',source_run_id=f'source-{i}',validation_run_id=f'validation-{i}',retention_score=.96,ood_pass_rate_delta=.04)

def integrity(db):
    require(rows(db,'PRAGMA integrity_check')==[('ok',)],'integrity')

def snapshot(db):
    tables=['rules','memory_archive_v32','memory_reactivation_v32','audit_logs','memory_rule_metadata_v32','memory_policies_v32','state_transitions','memory_deferred_v32']
    return {t:rows(db,f'SELECT * FROM {t} ORDER BY rowid') for t in tables}

def bypass(db):
    for sql in ["UPDATE rules SET status='active' WHERE rule_id=?",'DELETE FROM rules WHERE rule_id=?','DELETE FROM memory_archive_v32 WHERE rule_id=?']:
        try:
            with db.connection() as conn: conn.execute(sql,(RID,))
        except sqlite3.IntegrityError: pass
        else: raise AssertionError('bypass accepted: '+sql)
    require(not db.rollback_rule(RID),'rollback bypass')

def repeated(path,n):
    db=seed(path)
    anchor=db.get_rule('resilience-anchor')
    peak=count(db)
    try:
        for i in range(n):
            age(db,i)
            before=set(json.loads(db.get_rule(RID)['evidence_ids_json']))
            require(archive(db,i),'archive failed '+str(i))
            require(count(db)==1,'archive count')
            require(not react(db,i),'missing fresh evidence accepted')
            if i==0: bypass(db)
            observe(db,f'hold-{i}',f'source-{i}',ACTION)
            require(react(db,i),'reactivation failed '+str(i))
            require(not react(db,i),'duplicate reactivation')
            after=set(json.loads(db.get_rule(RID)['evidence_ids_json']))
            require(before<=after and len(after-before)==3,'evidence lost or duplicated')
            require(count(db)==2 and db.get_rule('resilience-anchor')==anchor,'capacity or anchor changed')
            peak=max(peak,count(db))
            if (i+1)%10==0 or i+1==n:
                db.close(); db=open_db(path)
                require(db.get_rule(RID)['status']=='active','reopen status')
                print(f'PASS lifecycle {i+1}/{n}',flush=True)
        require(rows(db,'SELECT count(*) FROM memory_reactivation_v32')==[(n,)],'history count')
        require(rows(db,'SELECT count(*) FROM memory_archive_v32')==[(0,)],'archive not released')
        integrity(db)
        return {'cycles':n,'peak_operational':peak,'history':n,'preserved_evidence':len(json.loads(db.get_rule(RID)['evidence_ids_json']))}
    finally: db.close()

def child(path,operation,point):
    db=open_db(path)
    original=db.connection
    needle='INSERT INTO MEMORY_ARCHIVE_V32' if operation=='archive' else 'INSERT INTO MEMORY_REACTIVATION_V32'
    hit=False
    class Proxy:
        def __init__(self,conn): self.conn=conn
        def __getattr__(self,k): return getattr(self.conn,k)
        def execute(self,sql,*args,**kwargs):
            nonlocal hit
            result=self.conn.execute(sql,*args,**kwargs)
            normalized=' '.join(sql.upper().split())
            if needle in normalized: hit=True
            if hit and ((point=='history' and needle in normalized) or (point=='status' and 'UPDATE RULES SET STATUS=' in normalized) or (point=='audit' and 'INSERT INTO AUDIT_LOGS' in normalized)):
                print('CRASH_INJECTED',flush=True); os._exit(73)
            return result
    @contextmanager
    def wrapped():
        with original() as conn: yield Proxy(conn)
        if hit and point=='commit':
            print('CRASH_INJECTED',flush=True); os._exit(73)
    db.connection=wrapped
    (archive if operation=='archive' else react)(db,'crash')
    raise AssertionError('crash point not reached')

def crash_case(path,operation,point):
    db=seed(path)
    if operation=='reactivate':
        require(archive(db,'setup'),'setup archive')
        observe(db,'hold-crash','source-crash',ACTION)
    before=snapshot(db); db.close()
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child',str(path),operation,point],capture_output=True,text=True,timeout=120)
    require(p.returncode==73 and 'CRASH_INJECTED' in p.stdout,f'child failed: {p.returncode} {p.stdout} {p.stderr}')
    db=open_db(path)
    try:
        if point!='commit':
            require(snapshot(db)==before,'partial transaction survived')
            require((archive if operation=='archive' else react)(db,'crash'),'retry failed')
        expected='archived' if operation=='archive' else 'active'
        require(db.get_rule(RID)['status']==expected,'committed status missing')
        require(not (archive if operation=='archive' else react)(db,'crash'),'duplicate after crash')
        require(rows(db,'SELECT count(*) FROM memory_archive_v32')==[(int(operation=='archive'),)],'archive history')
        require(rows(db,'SELECT count(*) FROM memory_reactivation_v32')==[(int(operation=='reactivate'),)],'reactivation history')
        integrity(db)
    finally: db.close()
    print(f'PASS crash {operation}/{point}',flush=True)

def concurrent(path):
    db=open_db(path); budget(db,2); seed_rule(db,'anchor','anchor'); db.close()
    clients=[open_db(path) for _ in range(4)]
    barrier=threading.Barrier(len(clients))
    def attempt(i):
        barrier.wait(timeout=30)
        try: seed_rule(clients[i],f'contender-{i}',f'action-{i}'); return True
        except sqlite3.IntegrityError as exc:
            require('capacity exhausted' in str(exc),'unexpected integrity error'); return False
    try:
        with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(attempt,range(4)))
        require(sum(results)==1 and count(clients[0])==2,'concurrent capacity violation')
        integrity(clients[0])
    finally:
        for db in clients: db.close()
    print('PASS concurrent admission: 1 accepted, 3 rejected',flush=True)

def contradiction(path):
    db=seed(path)
    try:
        require(archive(db,'contradiction'),'archive setup')
        report=PostToolContradictionHook(db).evaluate_tool_result(domain=DOMAIN,tool_name='synthetic',result={'ok':False,'contradicted_rule_ids':[RID]},regime_signature=REG,run_id='contradiction')
        require(RID in report.quarantined_rule_ids and db.get_rule(RID)['status']=='quarantined','archived contradiction missed')
        observe(db,'hold-contradiction','source-contradiction',ACTION)
        require(not react(db,'contradiction'),'contradicted rule reactivated')
        require(db.get_rule('resilience-anchor')['status']=='active','unrelated anchor affected')
        integrity(db)
    finally: db.close()
    print('PASS archived contradiction and isolation',flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--tasks',type=int,default=30); parser.add_argument('--child',nargs=3,help=argparse.SUPPRESS); args=parser.parse_args()
    if args.child: child(*args.child); return
    if args.tasks<1: parser.error('--tasks must be positive')
    Path('workspace').mkdir(exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix='resilience-v32-',dir='workspace')).resolve()
    start=time.perf_counter(); report={'status':'FAILED','synthetic':True,'tasks':args.tasks,'crash_cases':[],'live_api_tested':False,'physical_power_loss_tested':False}
    try:
        report['lifecycle']=repeated(root/'cycles.db',args.tasks)
        for op in ('archive','reactivate'):
            for point in ('history','status','audit','commit'):
                crash_case(root/f'{op}-{point}.db',op,point); report['crash_cases'].append(f'{op}/{point}')
        concurrent(root/'concurrent.db'); report['concurrent_admission']='PASS'
        contradiction(root/'contradiction.db'); report['archived_contradiction']='PASS'
        report['status']='PASSED'
    except Exception as exc:
        report['error']=repr(exc); raise
    finally:
        report['elapsed_seconds']=round(time.perf_counter()-start,3)
        (root/'resilience_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('REPORT:',root/'resilience_report.json',flush=True)
    print('MEMORY RESILIENCE V3.2: PASSED',flush=True)

if __name__=='__main__': main()
