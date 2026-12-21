"""V3.3 offline regression. Run from repository root; no network or persistent DB."""
from __future__ import annotations

import asyncio
import copy
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.guardrails import GuardrailEngine
from app.envs.mock_grid_env import MockGridEnv
from app.world_model import loop
from app.world_model.symbolic_search import search_hypotheses
from app.world_model.verifier import VerificationResult, verify_model_code

BAD = '''def predict_next_state(state, action):
    dx, dy = {"UP": (1, 0), "DOWN": (-1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}.get(action, (0, 0))
    nx, ny = state["x"] + dx, state["y"] + dy
    if nx < 0 or nx >= state["height"] or ny < 0 or ny >= state["width"] or [nx, ny] in state["walls"]:
        nx, ny = state["x"], state["y"]
    return {**state, "x": nx, "y": ny, "steps": state["steps"] + 1}

def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
'''

class NovelGrid(MockGridEnv):
    def step(self, action):
        return super().step({"UP":"RIGHT", "DOWN":"LEFT", "LEFT":"UP", "RIGHT":"DOWN"}[action])

class NoProvider:
    calls = 0
    async def propose_patch(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError('Unexpected provider patch call')
    async def propose_mdl_refactor(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError('Unexpected provider MDL call')

class ScriptedFallback(NoProvider):
    def __init__(self, code):
        self.code = code
        self.calls = 0
    async def propose_patch(self, *args, **kwargs):
        self.calls += 1
        return self.code


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def strict(result, count):
    return result.passed is True and not result.timed_out and result.passed_count == result.total_count == count


def collect(env, actions):
    rows = []
    for action in actions:
        state = env.get_state()
        rows.append({'state': state, 'action': action, 'next_state': env.step(action)})
    return rows


def old_history():
    return collect(NovelGrid(), ['RIGHT','RIGHT','UP','DOWN','LEFT','LEFT','DOWN','DOWN','RIGHT','UP'])


def rectangular():
    return NovelGrid(width=8, height=6, start=(5,5), goal=(7,5), walls=[(4,4),(6,4)])


def controller(path, provider, *, budget=32, fallback=False):
    store = loop.InMemoryTransitionStore()
    for row in old_history():
        store.log_transition(row['state'], row['action'], row['next_state'])
    return loop.PredictionErrorController(env=rectangular(), patcher=provider,
        guardrails=GuardrailEngine(), models_dir=path, transition_store=store,
        initial_model_code=BAD, symbolic_enabled=True, symbolic_max_candidates=budget,
        symbolic_max_seconds=20, llm_fallback_enabled=fallback, mdl_refactor_interval=1 if not fallback else 0)


def unchanged(c):
    require(c.model_version == 1 and c.model_code == BAD, 'Unsafe model committed')
    require(c.model_path.read_text(encoding='utf-8') == BAD, 'Original file changed')
    require(len(list(c.models_dir.glob('world_model_v*.py'))) == 1, 'Unexpected version')
    require(len(c.store.get_all_transitions()) == 11, 'New experience lost')


def rejected_verifier(code, rows, *, timeout_sec):
    return VerificationResult(False, 0, len(rows), 'synthetic rejection', False)


async def main():
    old = old_history()
    training = old + collect(rectangular(), ['UP'])
    require(strict(verify_model_code(BAD, old), len(old)), 'Fixture historical replay failed')
    require(not verify_model_code(BAD, training).passed, 'Fixture must expose a prediction error')
    snapshot = copy.deepcopy(training)
    found = search_hypotheses(BAD, training)
    require(found.code is not None and found.reason == 'verified', f'Search failed: {found.reason}')
    require(1 <= found.tested <= 32 and len(found.audit) == found.tested, 'Invalid candidate accounting')
    require(len({r['candidate_hash'] for r in found.audit}) == found.tested, 'Duplicate candidate tested')
    require(training == snapshot, 'Search mutated evidence')
    require(strict(verify_model_code(found.code, training), len(training)), 'Generated correction failed replay')
    print(f'PASS: independent symbolic correction, historical replay, unique candidates ({found.tested})')

    # Separate non-grid fixture: state reference substitution in a comparison.
    generic = '''def predict_next_state(s, a):
    return {**s, "alarm": s["reading"] > s["backup"]}
def is_goal_reached(s):
    return False
'''
    rows = []
    for reading, backup, limit in [(5,9,3),(5,2,7),(4,4,4),(9,1,6)]:
        s = dict(reading=reading, backup=backup, limit=limit, alarm=False)
        rows.append(dict(state=s, action='sample', next_state={**s, 'alarm': reading > limit}))
    result = search_hypotheses(generic, rows)
    require(result.code is not None and strict(verify_model_code(result.code, rows), len(rows)), 'Non-grid correction failed')
    print('PASS: non-grid state dependency correction')

    capped = search_hypotheses(BAD, training, max_candidates=1, verifier=rejected_verifier)
    require(capped.code is None and capped.tested == 1 and capped.reason == 'candidate_budget', 'Candidate cap failed')
    inconsistent = search_hypotheses(BAD, training, max_candidates=1,
        verifier=lambda code, rows, **kw: VerificationResult(True, 0, len(rows), '', False))
    require(inconsistent.code is None, 'Inconsistent verification accepted')
    timed = search_hypotheses(BAD, training, max_candidates=1,
        verifier=lambda code, rows, **kw: VerificationResult(True, len(rows), len(rows), '', True))
    require(timed.code is None, 'Timed-out verification accepted')
    require(search_hypotheses(BAD, []).reason == 'no_evidence', 'Empty evidence accepted')
    require(search_hypotheses('def broken(', training).reason == 'invalid_source', 'Invalid syntax accepted')
    with patch('app.world_model.symbolic_search.time.monotonic', side_effect=[0.0, 21.0, 21.0]):
        expired = search_hypotheses(BAD, training, verifier=rejected_verifier)
    require(expired.code is None and expired.reason == 'time_budget' and expired.tested == 0, 'Time budget failed')
    print('PASS: candidate/time budgets, strict verification, invalid and empty inputs')

    with tempfile.TemporaryDirectory(prefix='deltacore-symbolic-') as tmp:
        root = Path(tmp)
        provider = NoProvider()
        c = controller(root/'success', provider)
        outcome = await c.step_and_learn('UP')
        require(outcome.patched and outcome.patch_attempts == 0 and c.model_version == 2, 'Symbolic commit failed')
        require(outcome.diagnostics['correction_source'] == 'symbolic' and not outcome.mdl_refactored, 'Wrong correction source or MDL called')
        require(provider.calls == 0, 'Provider invoked')
        require(strict(verify_model_code(c.model_path.read_text(encoding='utf-8'), c.store.get_all_transitions()), 11), 'Persisted model replay failed')
        audit = [json.loads(line) for line in Path(outcome.diagnostics['symbolic_audit_path']).read_text(encoding='utf-8').splitlines()]
        require(audit[-1]['event'] == 'search_summary' and audit[-1]['tested'] == len(audit)-1, 'Audit incomplete')
        require(any(r.get('passed') is True for r in audit[:-1]), 'Verified candidate absent from audit')
        print('PASS: controller symbolic commit, durable audit, persisted replay, no provider or MDL calls')

        c = controller(root/'failure', provider, budget=1)
        with patch.object(loop, 'verify_model_code', side_effect=rejected_verifier):
            try:
                await c.step_and_learn('UP')
            except loop.ModelPatchFailedError:
                pass
            else:
                raise AssertionError('Expected bounded failure')
        unchanged(c)
        require(provider.calls == 0, 'Disabled fallback invoked')
        print('PASS: bounded failure, experience retained, fallback disabled')

        c = controller(root/'authorization', provider)
        with patch.object(loop, 'search_hypotheses', return_value=found), patch.object(loop, 'verify_model_code', side_effect=rejected_verifier):
            try:
                await c.step_and_learn('UP')
            except loop.ModelPatchFailedError:
                pass
            else:
                raise AssertionError('Controller trusted advisory search without verification')
        unchanged(c)
        print('PASS: independent controller authorization rejects advisory candidate')

        fallback = ScriptedFallback(found.code)
        c = controller(root/'fallback', fallback, fallback=True)
        with patch.object(loop, 'search_hypotheses', return_value=capped):
            outcome = await c.step_and_learn('UP')
        require(fallback.calls == 1 and outcome.diagnostics['correction_source'] == 'llm' and outcome.patched, 'Scripted fallback failed')
        require(strict(verify_model_code(c.model_code, c.store.get_all_transitions()), 11), 'Fallback replay failed')
        print('PASS: optional fallback (scripted, no network)')
    print('FINAL: PASS | live API calls=0')


if __name__ == '__main__':
    asyncio.run(main())
