"""Phase 3.6: synthetic configured-budget integration regression; disposable DB only."""
from __future__ import annotations
import json
import tempfile
import sqlite3
from pathlib import Path
from datetime import UTC, datetime, timedelta
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.workers.continual_loop import AutonomousLearningWorker

DOMAIN = 'qa_automation'
LIMITS = ['playwright-chromium', 'timeout<=30s']
REG = compute_regime_signature(LIMITS)
ENV = 'bounded-discovery'
HOLD = 'bounded-holdout'

def require(condition, message):
    if not condition:
        raise AssertionError(message)

def run(path):
    def open_db():
        return DeltaCoreDB(f'sqlite:///{path.resolve().as_posix()}')
    db = open_db()
    def cycle(**kwargs):
        return AutonomousLearningWorker(db).run_cycle(domain=DOMAIN, env_id=ENV, regime_signature=REG, **kwargs)
    def observe(target, holdout=False):
        store = SQLiteTransitionStore(db, env_id=HOLD if holdout else ENV)
        for i in range(3):
            store.log_transition({'technical_limits': LIMITS, 'source_run_id': ('hold-' if holdout else 'discover-')+target, 'evidence_role': 'holdout' if holdout else 'discovery'}, json.dumps({'type':'click','target':target}), {'ok':True,'step':i})
    def rows(sql, args=()):
        with db.connection() as conn:
            return [tuple(r) for r in conn.execute(sql,args)]
    def count():
        return rows("SELECT count(*) FROM rules WHERE domain=? AND regime_signature=? AND status IN ('active','candidate','downgraded')", (DOMAIN,REG))[0][0]
    try:
        db.set_memory_policy(domain=DOMAIN, regime_signature=REG, max_operational_rules=3)
        for rid, confidence in [('protected-fixture',.1),('stale-fixture',.4),('unknown-fixture',.2)]:
            db.upsert_regime_rule(rule_id=rid,domain=DOMAIN,regime_signature=REG,condition_pattern='fixture',action_rule=rid,confidence=confidence)
        db.set_rule_protection('protected-fixture',protected=True)
        for rid in ('protected-fixture','stale-fixture'):
            before=db.get_rule(rid)
            require(db.record_rule_usage(rid,event_id='fixture-use'),'first usage')
            require(not db.record_rule_usage(rid,event_id='fixture-use'),'duplicate usage')
            require(db.get_rule(rid)==before,'usage modified rule')
        # Age synthetic fixtures only; production timestamps are never edited.
        old=(datetime.now(UTC)-timedelta(days=60)).isoformat()
        with db.connection() as conn:
            conn.execute('UPDATE rules SET created_at=?,updated_at=?',(old,old))
            conn.execute('UPDATE memory_rule_metadata_v32 SET last_used_at=? WHERE usage_count>0',(old,))
        original=rows('SELECT * FROM rules ORDER BY rule_id')
        observe('new-fixture')
        first=cycle(run_id='bounded-first')
        require(len(first.deferred_rule_ids)==1 and not first.consolidated_candidates,'capacity did not defer')
        rid=first.deferred_rule_ids[0]
        require(count()==3 and db.get_rule(rid) is None,'budget exceeded')
        require(first.memory_assessment_error is None and first.memory_plan is not None,'missing plan')
        require(first.memory_plan.proposed_archive_ids==('stale-fixture',),'unsafe archival ranking')
        require(rows('SELECT * FROM rules ORDER BY rule_id')==original,'planning changed rules')
        require(rows('SELECT count(*) FROM consolidation_evidence_v3')[0][0]==3,'lost evidence')
        checkpoint=first.consolidation_checkpoint
        require(checkpoint>0,'checkpoint missing')
        print('PASS capacity, protection, staleness, usage deduplication, read-only planning')
        db.close(); db=open_db()
        retry=cycle(run_id='bounded-retry')
        require(retry.deferred_rule_ids==[rid] and retry.scanned_transitions==0 and retry.consolidation_checkpoint==checkpoint,'deferred retry after reopen failed')
        require(rows('SELECT count(*) FROM memory_deferred_v32')[0][0]==1,'duplicate queue')
        print('PASS deferred queue persistence and zero-rescan retry')
        digest=db.archive_scope_digest(domain=DOMAIN,regime_signature=REG)
        proof=dict(expected_digest=digest,validation_run_id='synthetic-removal-holdout',evidence_ids=['fixture-removal-evidence'],retention_score=.96,ood_pass_rate_delta=.04)
        require(not db.archive_rule('protected-fixture',**proof),'protected archive')
        require(not db.archive_rule('unknown-fixture',**proof),'unknown usage archive')
        require(not db.archive_rule('stale-fixture',**dict(proof,retention_score=.5)),'bad retention archive')
        require(not db.archive_rule('stale-fixture',**dict(proof,expected_digest='wrong')),'stale digest archive')
        require(db.archive_rule('stale-fixture',**proof),'archive failed')
        require(db.get_rule('stale-fixture')['status']=='archived','archive status')
        require(not db.rollback_rule('stale-fixture'),'rollback bypass')
        from app.memory.rule_revision import RuleRevisor
        from app.memory.state_graph import SymbolicStateGraph
        require(RuleRevisor(db).apply_feedback('stale-fixture',outcome='success').new_status=='archived','feedback bypass')
        require('stale-fixture' not in [r['rule_id'] for r in SymbolicStateGraph(db).get_active_rules(DOMAIN,regime_signature=REG,min_confidence=0)],'retrieval bypass')
        try:
            with db.connection() as conn:
                conn.execute("UPDATE rules SET status='active' WHERE rule_id='stale-fixture'")
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError('SQL lifecycle bypass')
        db.close(); db=open_db()
        require(db.get_rule('stale-fixture')['status']=='archived','archive restart')
        require(rows('SELECT count(*) FROM memory_archive_v32')[0][0]==1,'archive record missing')
        print('PASS archival gate, protection, stale digest, feedback, rollback, retrieval and reopen')
        admitted=cycle(run_id='bounded-admit')
        require(admitted.consolidated_candidates==[rid] and admitted.scanned_transitions==0,'admission retry failed')
        require(db.get_rule(rid)['status']=='candidate' and count()==3,'candidate status or capacity')
        require(rows('SELECT count(*) FROM memory_deferred_v32')[0][0]==0,'queue not cleared')
        args=dict(holdout_env_id=HOLD,source_run_id='hold-new-fixture',retention_score=.96,ood_pass_rate_delta=.04)
        negative=cycle(run_id='bounded-negative',**args)
        require(not negative.promoted_rules and db.get_rule(rid)['status']=='candidate','promotion without holdout')
        observe('new-fixture',True)
        positive=cycle(run_id='bounded-positive',**args)
        require(positive.promoted_rules==[rid] and count()==3,'valid promotion failed')
        require(not cycle(run_id='bounded-repeat',**args).promoted_rules,'duplicate promotion')
        require(rows("SELECT * FROM rules WHERE rule_id IN ('protected-fixture','unknown-fixture') ORDER BY rule_id")==[r for r in original if r[0]!='stale-fixture'],'existing rules changed')
        require(rows('PRAGMA integrity_check')==[('ok',)],'database integrity')
        print('PASS admission after capacity expansion, independent holdout, existing knowledge preservation')
        # Fresh independent observations for the archived rule.
        args=dict(env_id='reactivation-holdout',source_run_id='reactivation-source',validation_run_id='reactivation-validation',retention_score=.96,ood_pass_rate_delta=.04)
        def react(**overrides):
            proof=dict(args,expected_digest=db.archive_scope_digest(domain=DOMAIN,regime_signature=REG))
            proof.update(overrides)
            return db.reactivate_rule('stale-fixture',**proof)
        require(not react(),'full capacity bypass')
        db.set_memory_policy(domain=DOMAIN,regime_signature=REG,max_operational_rules=4)
        require(not react(),'missing holdout bypass')
        store=SQLiteTransitionStore(db,env_id=args['env_id'])
        for i in range(3):
            store.log_transition({'technical_limits':LIMITS,'source_run_id':args['source_run_id'],'evidence_role':'holdout'},'stale-fixture',{'ok':True,'step':i})
        require(not react(expected_digest='wrong'),'stale digest bypass')
        require(not react(retention_score=.5),'retention bypass')
        require(react(),'valid reactivation rejected')
        require(db.get_rule('stale-fixture')['status']=='active' and count()==4,'reactivation capacity/status')
        require(not react(),'duplicate reactivation')
        require(rows('SELECT count(*) FROM memory_reactivation_v32')==[(1,)],'history missing')
        db.close(); db=open_db()
        require(db.get_rule('stale-fixture')['status']=='active','reactivation not durable')
        require(rows('PRAGMA integrity_check')==[('ok',)],'integrity after reactivation')
        print('PASS fresh holdout, capacity, stale digest, retention, single reactivation and reopen')
    finally:
        db.close()

if __name__=='__main__':
    Path('workspace').mkdir(exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix='reactivate-v32-',dir='workspace'))
    run(directory/'bounded.db')
    print(f'DATABASE: {directory.resolve()}')
    print('MEMORY REACTIVATION V3.2 PHASE 3.7: PASSED')
