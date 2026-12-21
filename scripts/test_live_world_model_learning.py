"""Isolated V3.2 benchmark. Run from repository root; live calls require --live.
No engine changes. Controlled simulation, not autonomous exploration or AGI.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import Settings
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.envs.mock_grid_env import MockGridEnv
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.world_model.contract import NAIVE_WORLD_MODEL_CODE
from app.world_model.loop import PredictionErrorController
from app.world_model.patcher import ModelPatcher
from app.world_model.verifier import predict_with_model, verify_model_code

ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']

class NovelGrid(MockGridEnv):
    """Benchmark-only dynamics: action labels are permuted; not sent to patcher."""
    def step(self, action):
        return super().step({'UP':'RIGHT','RIGHT':'DOWN','DOWN':'LEFT','LEFT':'UP'}[action])

class MeteredRouter(LLMRouter):
    def __init__(self, settings, cap):
        super().__init__(settings, max_429_retries=0)
        self.cap = cap
        self.calls = []
    async def complete(self, request):
        if len(self.calls) >= self.cap:
            raise RuntimeError('Benchmark provider call cap reached')
        row = {'role': request.role, 'status':'attempted'}
        self.calls.append(row)
        response = await super().complete(request)
        row.update(provider=response.provider, model=response.model,
                   input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                   attempts=response.attempts, reported_cost_usd=str(response.cost_usd))
        if response.provider != self.settings.llm_provider:
            raise RuntimeError('Unexpected provider; refusing fallback')
        row['status'] = 'completed'
        return response

def collect(env, actions):
    rows = []
    for action in actions:
        state = env.get_state()
        rows.append({'state':state, 'action':action, 'next_state':env.step(action)})
    return rows

def holdout(cls, training):
    rng = random.Random(8217)
    rows = []
    def key(row):
        return json.dumps([row['state'],row['action']],sort_keys=True)
    seen = {key(r) for r in training}
    # Independent layouts, starts and goals; deliberately cover collisions and free moves.
    for i in range(300):
        w,h = rng.randint(6,8),rng.randint(6,8)
        action = ACTIONS[i%4]
        x,y = rng.randrange(w),rng.randrange(h)
        if i%3 == 0:
            physical = {'UP':'RIGHT','RIGHT':'DOWN','DOWN':'LEFT','LEFT':'UP'}[action] if cls is NovelGrid else action
            if physical == 'UP': y=0
            elif physical == 'DOWN': y=h-1
            elif physical == 'LEFT': x=0
            else: x=w-1
        walls = [(rng.randrange(w),rng.randrange(h)) for _ in range(4)]
        if i%3 == 1:
            dx,dy = {'UP':(0,-1),'DOWN':(0,1),'LEFT':(-1,0),'RIGHT':(1,0)}[action]
            if cls is NovelGrid:
                dx,dy = -dy,dx
            nx,ny=x+dx,y+dy
            if 0<=nx<w and 0<=ny<h: walls.append((nx,ny))
        walls = sorted(set(walls)-{(x,y),(w-1,h-1)})
        row = collect(cls(width=w,height=h,start=(x,y),goal=(w-1,h-1),walls=walls),[action])[0]
        if key(row) not in seen:
            seen.add(key(row)); rows.append(row)
        if len(rows)==30: return rows
    raise RuntimeError('Unable to build independent holdout')

def score(code, rows):
    flags=[]; errors=[]
    for i,row in enumerate(rows):
        try:
            flags.append(predict_with_model(code,row['state'],row['action']) == row['next_state'])
        except Exception as exc:
            flags.append(False); errors.append({'index':i,'error':type(exc).__name__})
    return {'correct':sum(flags),'total':len(rows),'accuracy':sum(flags)/len(rows), 'flags':flags,'errors':errors}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def retention_child(model, evidence):
    rows=json.loads(Path(evidence).read_text(encoding='utf-8'))
    print(json.dumps(score(Path(model).read_text(encoding='utf-8'),rows)))

async def experiment(name, cls, settings, directory, cap):
    directory.mkdir(parents=True, exist_ok=True)
    db_path=directory/'experience.db'
    db=DeltaCoreDB('sqlite:///'+db_path.resolve().as_posix())
    router=MeteredRouter(settings,cap)
    report={'name':name,'provider':settings.llm_provider,'calls':router.calls,'status':'ERROR','steps':[]}
    started=time.monotonic()
    try:
        settings.assert_provider_ready()
        store=SQLiteTransitionStore(db,env_id=name)
        env=cls()
        guard=GuardrailEngine(max_run_cost_usd=settings.max_run_cost_usd,daily_cost_cap_usd=settings.daily_cost_cap_usd)
        controller=PredictionErrorController(env=env,patcher=ModelPatcher(router),guardrails=guard,
            models_dir=directory/'models',transition_store=store,run_id=name,max_patch_retries=3,mdl_refactor_interval=0)
        actions=['RIGHT','RIGHT','UP','DOWN','LEFT','LEFT','DOWN','DOWN','RIGHT','UP']
        for action in actions:
            outcome=await controller.step_and_learn(action)
            report['steps'].append({'action':action,'matched_before_patch':outcome.prediction_matched,
                'patched':outcome.patched,'patch_attempts':outcome.patch_attempts,'version':outcome.model_version})
        training=store.get_all_transitions()
        if len(training)!=len(actions): raise RuntimeError('Unexpected training trace count')
        (directory/'training.json').write_text(json.dumps(training,indent=2),encoding='utf-8')
        test=holdout(cls,training)
        code=controller.model_code
        baseline=score(NAIVE_WORLD_MODEL_CODE,test)
        learned=score(code,test)
        historical=score(code,training)
        historical_base=score(NAIVE_WORLD_MODEL_CODE,training)
        replay=verify_model_code(code,training)
        regressions=sum(a and not b for a,b in zip(historical_base['flags'],historical['flags']))
        holdout_regressions=sum(a and not b for a,b in zip(baseline['flags'],learned['flags']))
        evidence=directory/'holdout.json'; evidence.write_text(json.dumps(test,indent=2),encoding='utf-8')
        model=controller.model_path
        before=digest(model)
        child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--retention-child',str(model),str(evidence)],
            capture_output=True,text=True,timeout=150,check=True,cwd=ROOT)
        restored=json.loads(child.stdout)
        retained=restored['flags']==learned['flags'] and before==digest(model)
        report.update(baseline=baseline,learned=learned,historical=historical,
            historical_regressions=regressions,holdout_regressions=holdout_regressions,
            improvement=learned['accuracy']-baseline['accuracy'],model_version=controller.model_version,
            model_path=str(model),model_sha256=before,retention=restored,retention_matches=retained,
            automatic_restart_recovery_tested=False, historical_replay_passed=replay.passed,
            historical_replay_count=replay.passed_count)
        checks={'historical_exact':historical['correct']==len(training) and replay.passed and replay.passed_count==len(training) and replay.total_count==len(training),
            'holdout_95_percent':learned['accuracy']>=.95,'positive_improvement':learned['correct']>baseline['correct'],
            'no_historical_regression':regressions==0,'patch_committed':controller.model_version>1,
            'retention':retained,'provider_verified':bool(router.calls) and all(r.get('provider')==settings.llm_provider for r in router.calls)}
        report['checks']=checks
        report['status']='PASS' if all(checks.values()) else 'FAIL'
    except Exception as exc:
        # Avoid dumping provider payloads or credentials into the report.
        report['error_type']=type(exc).__name__
        report['error']=str(exc)[:500] if type(exc).__name__ in {'ModelPatchFailedError','LoopDetectedError','RuntimeError'} else 'See exception type; sensitive details omitted.'
    finally:
        db.close()
        report['elapsed_seconds']=round(time.monotonic()-started,3)
        (directory/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"{name}: {report['status']}",flush=True)
    if 'learned' in report:
        print(f"  Holdout: {report['baseline']['correct']}/30 -> {report['learned']['correct']}/30; calls={len(router.calls)}",flush=True)
    elif 'error_type' in report: print('  '+report['error_type'],flush=True)
    return report

async def main(args):
    workspace=ROOT/'workspace'; workspace.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='live-world-v32-',dir=workspace))
    print('REPORT DIRECTORY:',out,flush=True)
    mock=await experiment('mock_smoke',MockGridEnv,Settings(llm_provider='mock'),out,10)
    results=[mock]
    if args.live and mock['status']=='PASS':
        settings=Settings(llm_provider='gemini')
        live=await experiment('live_grid',MockGridEnv,settings,out,10)
        results.append(live)
        remaining=10-len(live['calls'])
        if args.novel and remaining>0 and live['status']=='PASS':
            results.append(await experiment('live_novel',NovelGrid,settings,out,remaining))
    expected=1+int(args.live)+int(args.live and args.novel)
    passed=len(results)==expected and all(r['status']=='PASS' for r in results)
    summary={'status':'PASS' if passed else 'FAIL_OR_INCOMPLETE','live_requested':args.live,
        'live_executed':any(r['provider']=='gemini' for r in results),'novel_requested':args.novel,
        'external_real_world_tested':False,'autonomous_action_selection_tested':False,
        'automatic_restart_recovery_tested':False,'core_engine_modified':False,
        'live_provider_call_cap':10,'provider_retries':0,'actual_monetary_cost_verified':False,'experiments':results}
    (out/'benchmark_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('FINAL:',summary['status']); print('REPORT:',out/'benchmark_report.json')
    return 0 if passed else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',help='Opt in to Gemini API calls (may incur charges)')
    parser.add_argument('--novel',action='store_true',help='Also test permuted dynamics within same live call cap')
    parser.add_argument('--retention-child',nargs=2,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.retention_child: retention_child(*args.retention_child)
    else:
        if args.novel and not args.live: parser.error('--novel requires --live')
        raise SystemExit(asyncio.run(main(args)))
