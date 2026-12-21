"""Read-only live GitHub pagination benchmark; no LLM or core modifications."""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlencode, urlparse, parse_qs
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.guardrails import GuardrailEngine
from app.world_model.loop import PredictionErrorController, InMemoryTransitionStore, ModelPatchFailedError
from app.world_model.verifier import predict_with_model, verify_model_code

INITIAL = '''def predict_next_state(state, action):
    return {**state, "has_next": state["page"] <= state["last_page"]}

def is_goal_reached(state):
    return not state["has_next"]
'''

class NoProvider:
    calls = 0
    async def propose_patch(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError('Provider forbidden')
    propose_mdl_refactor = propose_patch


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def core_hashes():
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted((ROOT/'app').rglob('*.py'))}


class GitHub:
    def __init__(self, directory):
        self.directory = directory
        self.calls = 0

    def fetch(self, repo, **params):
        if self.calls >= 24:
            raise RuntimeError('HTTP request budget exhausted')
        self.calls += 1
        url = f'https://api.github.com/repos/{repo}/commits?' + urlencode(params)
        request = Request(url, headers={'Accept':'application/vnd.github+json', 'User-Agent':'DeltaCore-readonly-benchmark', 'X-GitHub-Api-Version':'2022-11-28'})
        with urlopen(request, timeout=20) as response:
            raw = response.read(8_000_001)
            if len(raw) > 8_000_000:
                raise RuntimeError('Response size limit exceeded')
            body = json.loads(raw)
            link = response.headers.get('Link', '')
            links = {rel: target for target, rel in re.findall(r'<([^>]+)>;\s*rel="([^"]+)"', link)}
            record = {'url':url, 'status':response.status, 'date':response.headers.get('Date'), 'link':link, 'body_sha256':digest(raw), 'count':len(body) if isinstance(body,list) else None, 'rate_remaining':response.headers.get('X-RateLimit-Remaining')}
            with (self.directory/'http_evidence.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(record)+'\n')
            if not isinstance(body,list) or not body:
                raise RuntimeError('Expected nonempty commit list')
            return body, links

    def setup(self, repo, size):
        body, _ = self.fetch(repo, per_page=1, page=1)
        sha = body[0]['sha']
        _, links = self.fetch(repo, sha=sha, per_page=size, page=1)
        if 'last' not in links:
            raise RuntimeError(f'{repo}: no last-page metadata; benchmark incomplete')
        last = int(parse_qs(urlparse(links['last']).query)['page'][0])
        if last < 2:
            raise RuntimeError('Need at least two pages')
        return sha, last


class Environment:
    def __init__(self, api, repo, sha, size, last):
        self.api, self.repo, self.sha, self.size, self.last = api, repo, sha, size, last
        self.state = {}

    def prepare(self, page):
        self.state = {'page':page, 'last_page':self.last, 'per_page':self.size, 'has_next':False}

    def get_state(self):
        return dict(self.state)

    def step(self, action):
        if action != 'FETCH':
            raise ValueError(action)
        _, links = self.api.fetch(self.repo, sha=self.sha, per_page=self.size, page=self.state['page'])
        self.state = {**self.state, 'has_next':'next' in links}
        return self.get_state()

    def is_goal_reached(self):
        return not self.state['has_next']


def score(code, rows):
    return sum(predict_with_model(code,r['state'],r['action'],timeout_sec=3.0)==r['next_state'] for r in rows)


def replay(directory):
    rows=json.loads((directory/'holdout.json').read_text(encoding='utf-8'))
    code=(directory/'learned.py').read_text(encoding='utf-8')
    print(json.dumps({'correct':score(code,rows),'total':len(rows)}))


async def run():
    (ROOT/'workspace').mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='real-world-v33-b-',dir=ROOT/'workspace'))
    print('Evidence:',out,flush=True)
    before=core_hashes()
    api=GitHub(out)
    patcher=NoProvider()
    store=InMemoryTransitionStore()
    report={'status':'INCOMPLETE','autonomous_action_selection_tested':False,'seeded_model':True,'holdout_repositories':['psf/requests','pallets/flask'],'training_repository':'octocat/Hello-World','automatic_controller_restart_tested':False,'steps':[]}
    (out/'initial.py').write_text(INITIAL,encoding='utf-8')
    try:
        sha,last=api.setup('octocat/Hello-World',1)
        env=Environment(api,'octocat/Hello-World',sha,1,last)
        controller=PredictionErrorController(env=env,patcher=patcher,guardrails=GuardrailEngine(),models_dir=out/'models',transition_store=store,initial_model_code=INITIAL,run_id=out.name,symbolic_enabled=True,symbolic_max_candidates=32,symbolic_max_seconds=20.0,llm_fallback_enabled=False,mdl_refactor_interval=0)
        report['training_plan'] = [{'per_page': 1, 'pages': 'first,last'}, {'per_page': 2, 'pages': 'first,last'}]
        report['patch_failures'] = []
        for size in (1, 2):
            if size != 1:
                sha2,last=api.setup('octocat/Hello-World',size)
                if sha2 != sha:
                    raise RuntimeError('Training snapshot changed')
                env=Environment(api,'octocat/Hello-World',sha,size,last)
                controller.env=env
            for page in (1,last):
                env.prepare(page)
                try:
                    outcome=await controller.step_and_learn('FETCH')
                except ModelPatchFailedError as exc:
                    report['patch_failures'].append({'per_page':size,'page':page,'error':str(exc)})
                    print('Training patch failed',size,page,flush=True)
                    break
                report['steps'].append(asdict(outcome))
                print('Training size',size,'page',page,'patched',outcome.patched,flush=True)
            if report['patch_failures']:
                break
        training=store.get_all_transitions()
        write(out/'training.json',training)
        learned=controller.model_code
        (out/'learned.py').write_text(learned,encoding='utf-8')
        report['learned_sha256']=digest(learned.encode())
        # Freeze the model before collecting independent observations.
        rows=[]
        for repo,size in [('psf/requests',100),('pallets/flask',100)]:
            sha,last=api.setup(repo,size)
            test=Environment(api,repo,sha,size,last)
            for page in sorted({1,max(1,last//2),last-1,last}):
                test.prepare(page)
                state=test.get_state()
                actual=test.step('FETCH')
                rows.append({'state':state,'action':'FETCH','next_state':actual,'repository':repo,'sha':sha})
                write(out/'holdout.json',rows)
        baseline=score(INITIAL,rows)
        final=score(learned,rows)
        history=verify_model_code(learned,training,timeout_sec=3.0)
        child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--replay',str(out)],capture_output=True,text=True,timeout=90,check=True)
        retained=json.loads(child.stdout.strip().splitlines()[-1])
        report.update(baseline_correct=baseline,learned_correct=final,holdout_total=len(rows),history_correct=history.passed_count,history_total=len(training),fresh_process_replay=retained)
        checks={'no_patch_failure':not report['patch_failures'],'improvement':final>baseline,'holdout_exact':final==len(rows),'history_exact':history.passed is True and not history.timed_out and history.passed_count==history.total_count==len(training),'symbolic_commit':any(s['patched'] and s['diagnostics'].get('correction_source')=='symbolic' for s in report['steps']),'zero_provider_calls':patcher.calls==0,'fresh_process_exact':retained=={'correct':len(rows),'total':len(rows)},'core_unchanged':before==core_hashes(),'training_store_isolated':store.get_all_transitions()==training}
        report['checks']=checks
        report['status']='PASS' if all(checks.values()) else 'FAIL'
        report['baseline_discriminating_training']=score(INITIAL,training)<len(training)
        if not report['baseline_discriminating_training']:
            report['status']='INCOMPLETE'
            report['reason']='No training counterexample observed'
    except Exception as exc:
        report['error_type']=type(exc).__name__
        report['error']=str(exc)
        from app.world_model.loop import ModelPatchFailedError
        report['status']='FAIL' if isinstance(exc,ModelPatchFailedError) else 'INCOMPLETE'
    finally:
        write(out/'training.json',store.get_all_transitions())
        report['http_requests_attempted']=api.calls
        report['provider_calls']=patcher.calls
        report['core_unchanged']=before==core_hashes()
        write(out/'benchmark_report.json',report)
        print(json.dumps(report,indent=2),flush=True)
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',help='Authorize bounded public read-only HTTP requests')
    parser.add_argument('--replay',type=Path)
    args=parser.parse_args()
    if args.replay:
        replay(args.replay)
    elif args.live:
        sys.exit(asyncio.run(run()))
    else:
        parser.error('Use --live to authorize the public API experiment')
