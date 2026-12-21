"""V3.4.13 offline release evidence replay. Run with explicit evidence directory.
Does not retrain, modify evidence, or fetch HTTP. Trusts local evidence provenance.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DOMAIN = {'x': 'finite_number'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def structural(s):
    return digest(ast.dump(ast.parse(s), include_attributes=False))

def transition(r):
    return {k:r[k] for k in ('state','action','next_state')}

def relations(header):
    return dict((rel,url) for url,rel in re.findall(r'<([^>]+)>\s*;\s*rel="([^"]+)"',header))

def replay(directory):
    from app.world_model.verifier import predict_with_model, verify_model_code
    from app.world_model.semantic_normalizer import state_in_domain
    history = read(directory/'history.json')
    holdout = read(directory/'holdout.json')['rows']
    initial = (directory/'initial.py').read_text(encoding='utf-8')
    learned = (directory/'learned.py').read_text(encoding='utf-8')
    def score(code, rows):
        return sum(predict_with_model(code,r['state'],r['action'],timeout_sec=3)==r['next_state'] for r in rows)
    verified = verify_model_code(learned,history,timeout_sec=3)
    return {'history':score(learned,history),'holdout':score(learned,holdout),
            'baseline':score(initial,holdout),'strict_history':verified.passed is True and not verified.timed_out and verified.passed_count==verified.total_count==len(history),
            'domain':all(state_in_domain(r[k],DOMAIN) for r in history+holdout for k in ('state','next_state')),
            'invalid_domain_rejected':all(not state_in_domain(s,DOMAIN) for s in ({},{'x':True},{'x':'1'},{'x':float('nan')},{'x':float('inf')}))}

def validate(d):
    report=read(d/'benchmark_report.json'); session=read(d/'session.json')
    train=read(d/'training.json'); active=read(d/'active_observations.json')
    history=read(d/'history.json'); holdout=read(d/'holdout.json')['rows']
    http=lines(d/'http_evidence.jsonl')
    initial=(d/'initial.py').read_text(encoding='utf-8'); learned=(d/'learned.py').read_text(encoding='utf-8')
    audit_name=PureWindowsPath(session['audit_path']).name
    require(re.fullmatch(r'active_learning_[0-9a-f]{32}\.jsonl',audit_name),'Invalid audit filename')
    audit=lines(d/'models'/audit_name)
    checks={}
    def check(name, condition):
        checks[name]=bool(condition)
        print(('PASS' if condition else 'FAIL')+': '+name,flush=True)
    check('original_report',report['status']=='PASS' and len(report['checks'])==15 and all(v is True for v in report['checks'].values()))
    check('model_fingerprints',digest(initial)==report['initial_sha256'] and digest(learned)==report['learned_sha256'] and digest(initial)!=digest(learned))
    check('model_versions',initial==(d/'models/world_model_v1.py').read_text(encoding='utf-8') and learned==(d/'models/world_model_v2.py').read_text(encoding='utf-8'))
    check('history_integrity',len(train)==3 and len(active)==2 and len(history)==5 and history==[transition(r) for r in train+active])
    check('session_consistency',session==report['session'] and session['committed'] is True and session['reason']=='committed' and session['model_version']==2 and session['semantic_domain']==DOMAIN)
    check('http_sequence',len(http)==report['http_requests']==25 and [r['request'] for r in http]==list(range(1,26)))
    check('http_metadata',all(r['status']==200 and 'error' not in r and re.fullmatch(r'[0-9a-f]{64}',r['body_sha256']) and r['count']==len(r['commit_shas']) and all(re.fullmatch(r'[0-9a-f]{40}',s) for s in r['commit_shas']) for r in http))
    by_id={r['request']:r for r in http}
    def match(row):
        s=row['source']; r=by_id[s['request']]; u=urlparse(r['url']); q=parse_qs(u.query)
        # Verify the pre-observation last-page metadata from an earlier pinned request.
        setups=[]
        for prior in http:
            if prior['request']>=r['request']: break
            pu=urlparse(prior['url']); pq=parse_qs(pu.query)
            if pu.path==u.path and pq.get('sha')==[s['sha']] and pq.get('page')==['1'] and pq.get('per_page')==['100']:
                last=relations(prior['link']).get('last')
                if last: setups.append(int(parse_qs(urlparse(last).query)['page'][0]))
        return (u.scheme=='https' and u.hostname=='api.github.com' and u.path=='/repos/'+s['repo']+'/commits' and q.get('sha')==[s['sha']] and q.get('page')==[str(s['page'])] and q.get('per_page')==['100'] and setups==[s['last_page']] and s['count']==r['count'] and row['state']['x']==(s['last_page']-s['page'])/2 and row['action']=='CHECK' and row['next_state']=={'x':.5,'decision':'next' in relations(r['link'])})
    rows=train+active+holdout
    check('http_observation_binding',len({r['source']['request'] for r in rows})==17 and all(match(r) for r in rows))
    check('holdout_isolation',len(holdout)==12 and {r['source']['repo'] for r in train+active}=={'psf/requests'} and {r['source']['repo'] for r in holdout}=={'pypa/pip','django/django','pytest-dev/pytest'} and len({(r['source']['repo'],r['source']['sha'],r['source']['page']) for r in holdout})==12 and all(sum(r['source']['repo']==repo for r in holdout)==4 for repo in {'pypa/pip','django/django','pytest-dev/pytest'}) and max(r['source']['request'] for r in train+active)<min(r['source']['request'] for r in holdout))
    events=[r['event'] for r in audit]
    check('audit_order',events==['synthesis','initial_pool','execution_intent','observation','execution_intent','observation','learning_result','commit_authorized','summary'])
    obs=[transition(r) for r in audit if r['event']=='observation']; intents=[r['proposal'] for r in audit if r['event']=='execution_intent']
    check('audit_observations',obs==[transition(r) for r in active] and len(intents)==2 and all(p['state']==r['state'] and p['action']==r['action'] and p['cost']==1 for p,r in zip(intents,obs)))
    commits=[r for r in audit if r['event']=='commit_authorized']; summaries=[r for r in audit if r['event']=='summary']; results=[r for r in audit if r['event']=='learning_result']; synth=[r for r in audit if r['event']=='synthesis']
    from app.world_model.loop import compute_hypothesis_hash
    check('audit_commit',len(commits)==1 and commits[0]['candidate_hash']==compute_hypothesis_hash(learned) and commits[0]['verified_transitions']==5 and session['surviving_hypotheses']==[structural(learned)] and len(summaries)==1 and {k:v for k,v in summaries[0].items() if k!='event'}==session)
    check('audit_learning',len(results)==1 and results[0]['reason']=='single_survivor' and results[0]['history']==history and results[0]['hypothesis_ids']==session['surviving_hypotheses'] and results[0]['uncertain_experiment'] is None and len(synth)==1 and any(structural(c)==structural(learned) for c in synth[0]['candidates']))
    check('budgets_and_provider',session['attempted']==2 and session['observations']==2 and session['reserved_cost']==2 and len(http)<=32 and report['provider_accesses']==[] and report['candidate_fixtures_used'] is False)
    # Child interpreter loads saved models independently, not the live controller.
    child=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(d),'--child'],capture_output=True,text=True,timeout=120)
    require(child.returncode==0,'Replay child failed: '+child.stderr[-2000:])
    result=json.loads(child.stdout)
    check('fresh_process_history',result['history']==5 and result['strict_history'])
    check('fresh_process_holdout',result['holdout']==12 and result['baseline']==9)
    check('semantic_domain_validation',result['domain'] and result['invalid_domain_rejected'])
    return {'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'replay':result,'source':str(d),'fresh_process_replay_tested':True,'live_http_reverified':False,'raw_response_hashes_recomputed':False,'controller_restart_tested':False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--output',type=Path,help='Optional NEW report path outside evidence directory')
    args=parser.parse_args(); d=args.directory.resolve()
    if args.child:
        print(json.dumps(replay(d),allow_nan=False)); return 0
    try:
        result=validate(d)
    except Exception as exc:
        result={'status':'INCOMPLETE','error':type(exc).__name__,'message':str(exc)}
    if args.output:
        out=args.output.resolve()
        require(not out.is_relative_to(d),'Report must be outside evidence directory')
        with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))
    print('FINAL:',result['status'])
    return 0 if result['status']=='PASS' else 1

if __name__=='__main__':
    sys.exit(main())
