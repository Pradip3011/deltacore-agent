"""Offline regression for V3.2.2. Run from repository root; no network or production DB."""
from __future__ import annotations
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMResponse, LLMRouter
from app.config import Settings
from app.envs.mock_grid_env import MockGridEnv
from app.world_model import loop
from app.world_model.contract import NAIVE_WORLD_MODEL_CODE
from app.world_model.patcher import ModelPatcher, _MOCK_CLAMP_AND_WALL_MODEL, _MOCK_MDL_COMPACT_MODEL
from app.world_model.verifier import VerificationResult, verify_model_code

BAD = NAIVE_WORLD_MODEL_CODE
GOOD = _MOCK_CLAMP_AND_WALL_MODEL

class OfflineRouter:
    """Scripted provider responses, not evidence of actual LLM learning."""
    def __init__(self, candidates):
        self.candidates = list(candidates)
        self.requests = []
    async def complete(self, request):
        self.requests.append(request)
        if not self.candidates:
            raise AssertionError('Unexpected extra provider request')
        return LLMResponse(text=json.dumps({'code': self.candidates.pop(0)}),
                           provider='offline-test', model='scripted', cost_usd=Decimal('0'))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def controller(directory, router, retries=3, mdl=0):
    return loop.PredictionErrorController(env=MockGridEnv(), patcher=ModelPatcher(router),
        guardrails=GuardrailEngine(), models_dir=directory, max_patch_retries=retries,
        mdl_refactor_interval=mdl)


def audit(c):
    files = list(c.models_dir.glob('rejected_hypotheses_*.jsonl'))
    require(len(files)==1, 'Expected one rejection audit')
    return [json.loads(line) for line in files[0].read_text(encoding='utf-8').splitlines()]


def unchanged(c):
    require(c.model_version == 1 and c.model_code == BAD, 'Rejected model committed')
    require(c.model_path.read_text(encoding='utf-8') == BAD, 'Initial file changed')
    require(len(list(c.models_dir.glob('world_model_v*.py'))) == 1, 'Unexpected model file')


async def main():
    with tempfile.TemporaryDirectory(prefix='hypothesis-recovery-') as tmp:
        root = Path(tmp)
        router = OfflineRouter([BAD, BAD.strip() + "\n# cosmetic change\n", GOOD])
        c = controller(root/'recovery', router)
        # First observation matches; second action crosses the top boundary.
        await c.step_and_learn('RIGHT')
        real_verify = loop.verify_model_code
        with patch.object(loop, 'verify_model_code', wraps=real_verify) as verifier:
            result = await c.step_and_learn('UP')
            require(verifier.call_count == 2, 'Duplicate was reverified or unique candidate skipped')
        require(result.patched and result.patch_attempts == 3 and c.model_version == 2, 'Recovery failed')
        rows = c.store.get_all_transitions()
        require(len(rows)==2 and verify_model_code(c.model_code, rows).passed, 'Historical replay failed')
        entries = audit(c)
        require([r['reason'] for r in entries] == ['verification_failed','duplicate_candidate'], 'Incorrect rejection reasons')
        require(entries[0]['candidate_code'] == BAD.strip(), 'Rejected candidate code mismatch after normalization')
        require(bool(entries[0]['counterexample']), 'Missing rejection counterexample')
        require(entries[0]['candidate_hash']==entries[1]['candidate_hash'], 'Duplicate hash mismatch')
        require(entries[0]['source_hash'] != entries[1]['source_hash'], 'Raw source identity lost')
        require(all(r['fingerprint_kind'] == 'ast_v1' for r in entries), 'Fingerprint metadata missing')
        payload = json.loads(router.requests[2].user_prompt)
        require(payload['rejected_hypotheses']==entries and payload['transitions']==rows, 'Retry feedback lost')
        require(payload['current_code']==BAD and payload['attempt']==3, 'Retry context incorrect')
        print('PASS: incorrect candidate rejection, duplicate detection, alternative recovery, historical preservation, audit and retry feedback')

        router = OfflineRouter([BAD]*3)
        c = controller(root/'exhaustion', router)
        await c.step_and_learn('RIGHT')
        try:
            await c.step_and_learn('UP')
        except loop.ModelPatchFailedError:
            pass
        else:
            raise AssertionError('Expected bounded failure')
        unchanged(c)
        require(len(router.requests)==3 and len(audit(c))==3, 'Retry limit or audit incorrect')
        require(len(c.store.get_all_transitions())==2 and c.env.get_state()['steps']==2, 'Failed learning lost or repeated experience')
        print('PASS: bounded exhaustion, no unsafe commit, experience retained')

        for i, invalid in enumerate([VerificationResult(True,0,1), VerificationResult(True,1,2), VerificationResult(True,1,1,timed_out=True)]):
            router = OfflineRouter([GOOD])
            c = controller(root/f'inconsistent-{i}', router, retries=1)
            with patch.object(loop, 'verify_model_code', return_value=invalid):
                try:
                    await c.step_and_learn('UP')
                except loop.ModelPatchFailedError:
                    pass
                else:
                    raise AssertionError('Inconsistent verification accepted')
            unchanged(c)
        print('PASS: inconsistent verification counts and timeout rejected')

        router = LLMRouter(Settings(llm_provider='mock'), max_429_retries=0)
        c = controller(root/'mock', router)
        result = await c.step_and_learn('UP')
        require(result.patched and verify_model_code(c.model_code,c.store.get_all_transitions()).passed, 'Mock regression')
        print('PASS: existing mock learning')

        # Reproduce the observed rectangular failure with a scripted correction.
        novel_bad = GOOD.replace('"UP": (0, -1)', '"UP": (1, 0)').replace('"DOWN": (0, 1)', '"DOWN": (-1, 0)').replace('"LEFT": (-1, 0)', '"LEFT": (0, -1)').replace('"RIGHT": (1, 0)', '"RIGHT": (0, 1)')
        novel_bad = novel_bad.replace('state["width"] - 1', 'state["height"] - 1', 1).replace('ny = max(0, min(state["height"]', 'ny = max(0, min(state["width"]', 1)
        novel_good = novel_bad.replace('nx = max(0, min(state["height"]', 'nx = max(0, min(state["width"]', 1).replace('ny = max(0, min(state["width"]', 'ny = max(0, min(state["height"]', 1)
        require(loop.compute_hypothesis_hash(novel_bad) != loop.compute_hypothesis_hash(novel_good), 'Changed logic collapsed')
        require(loop.compute_hypothesis_hash('def broken(') == loop.compute_hypothesis_hash('def broken('), 'Invalid syntax fingerprint unstable')
        class NovelGrid(MockGridEnv):
            def step(self, action):
                return super().step({'UP':'RIGHT','RIGHT':'DOWN','DOWN':'LEFT','LEFT':'UP'}[action])
        router = OfflineRouter([novel_bad, novel_bad + '\n# formatting only', novel_good])
        c = loop.PredictionErrorController(env=NovelGrid(width=8,height=6,start=(5,5),goal=(7,5),walls=[(4,4),(6,4)]), patcher=ModelPatcher(router), guardrails=GuardrailEngine(), models_dir=root/'rectangular', initial_model_code=novel_bad, mdl_refactor_interval=0)
        result = await c.step_and_learn('UP')
        require(result.patched and result.patch_attempts == 3, 'Rectangular recovery failed')
        require(result.actual_state['x'] == 6 and result.predicted_state['x'] == 5, 'Wrong fixture')
        for request in router.requests:
            diagnostic = json.loads(request.user_prompt)['error_localization']
            require(diagnostic['prediction_to_expected']['x']['before'] == 5 and diagnostic['prediction_to_expected']['x']['after'] == 6, 'Incorrect localization')
            require(any(h['kind']=='output_dependency' and 'height' in h['expression'] for h in diagnostic['static_expression_hints']), 'Boundary dependency missing')
        require([r['reason'] for r in audit(c)] == ['verification_failed','duplicate_candidate'], 'Rectangular rejection audit incorrect')
        require(verify_model_code(c.model_code,c.store.get_all_transitions()).passed, 'Rectangular replay failed')
        print('PASS: rectangular counterexample localization and structural duplicate recovery (scripted)')


        router = OfflineRouter([GOOD, _MOCK_MDL_COMPACT_MODEL])
        c = controller(root/'mdl', router, mdl=1)
        result = await c.step_and_learn('UP')
        require(result.mdl_refactored and c.model_version==3 and len(router.requests)==2, 'MDL regression')
        require(verify_model_code(c.model_code,c.store.get_all_transitions()).passed, 'MDL historical regression')
        print('PASS: MDL compression and replay')
    print('FINAL: PASS | live API calls=0')

if __name__ == '__main__':
    asyncio.run(main())
