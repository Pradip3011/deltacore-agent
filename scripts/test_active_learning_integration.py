"""Offline controller integration. Controlled candidate fixtures isolate commit gates.
Run from repository root; no provider, network, or existing model directory used.
"""
import asyncio
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.loop import PredictionErrorController, InMemoryTransitionStore
from app.world_model.expression_synthesis import SynthesisPoolResult
from app.world_model.experiment_planner import ExperimentProposal
from app.world_model.verifier import verify_model_code


def model(expr):
    return f'def predict_next_state(state, action):\n    return {{"x": 0.5, "decision": {expr}}}\n\ndef is_goal_reached(state):\n    return False\n'

GOOD = model("state['x'] > 0")
ORIGINAL = model("state['x'] >= 1")
OTHER = model("state['x'] != 0")


class NoProvider:
    def __getattr__(self, name):
        raise AssertionError(f'Unexpected provider/guardrail call: {name}')


class Environment:
    def __init__(self):
        self.state = {'x': -1}
        self.calls = []

    def get_state(self):
        return copy.deepcopy(self.state)

    def step(self, action):
        assert action == 'CHECK'
        self.calls.append(action)
        self.state = {'x': .5, 'decision': self.state['x'] > 0}
        return self.get_state()

    def is_goal_reached(self):
        return False


class ControllerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = Environment()
        self.store = InMemoryTransitionStore()
        for x in (0, 1, 3):
            self.store.log_transition({'x': x}, 'CHECK', {'x': .5, 'decision': x > 0})
        self.initial = self.store.get_all_transitions()
        self.controller = PredictionErrorController(env=self.env, patcher=NoProvider(),
            guardrails=NoProvider(), models_dir=self.tmp.name, transition_store=self.store,
            initial_model_code=ORIGINAL, llm_fallback_enabled=False)

    def propose(self, state):
        return [ExperimentProposal(str(state['x']), state, 'CHECK')]

    def execute(self, proposal, *, timeout_sec):
        self.assertGreater(timeout_sec, 0)
        self.assertEqual(proposal.state, self.env.get_state())
        return self.env.step(proposal.action)

    def run_session(self, *, real_synthesis=False, **overrides):
        options = dict(propose=self.propose, authorize=lambda p: True, execute=self.execute)
        options.update(overrides)
        if real_synthesis:
            return self.controller.run_active_learning(**options)
        fixture = SynthesisPoolResult((GOOD, OTHER), 2, 'fixture', 0.0, ())
        with patch('app.world_model.expression_synthesis.synthesize_hypothesis_pool', return_value=fixture):
            return self.controller.run_active_learning(**options)

    def unchanged(self):
        self.assertEqual(self.controller.model_version, 1)
        self.assertEqual(self.controller.model_code, ORIGINAL)
        self.assertEqual(len(list(Path(self.tmp.name).glob('world_model_v*.py'))), 1)

    def test_commit_and_audit(self):
        r = self.run_session(authorize_commit=lambda code, history: code == GOOD and len(history) == 5)
        self.assertEqual(r['reason'], 'committed')
        self.assertTrue(r['committed'])
        self.assertEqual(self.controller.model_version, 2)
        self.assertEqual(self.controller.model_path.read_text(encoding='utf-8'), GOOD)
        history = self.store.get_all_transitions()
        self.assertEqual(history[:3], self.initial)
        self.assertEqual(len(history), 5)
        v = verify_model_code(GOOD, history, timeout_sec=3)
        self.assertTrue(v.passed and not v.timed_out and v.passed_count == v.total_count == 5)
        rows = [json.loads(line) for line in Path(r['audit_path']).read_text(encoding='utf-8').splitlines()]
        events = [row['event'] for row in rows]
        self.assertEqual(events.count('execution_intent'), 2)
        self.assertEqual(events.count('observation'), 2)
        self.assertLess(events.index('observation'), events.index('commit_authorized'))
        self.assertEqual(events[-1], 'summary')

    def test_no_commit_policy(self):
        r = self.run_session()
        self.assertEqual(r['reason'], 'commit_not_authorized')
        self.assertEqual(len(self.store.get_all_transitions()), 5)
        self.unchanged()

    def test_truthy_commit_denied(self):
        r = self.run_session(authorize_commit=lambda *a: 1)
        self.assertEqual(r['reason'], 'commit_not_authorized')
        self.unchanged()

    def test_action_denied(self):
        r = self.run_session(authorize=lambda p: False)
        self.assertFalse(r['committed'])
        self.assertEqual(self.env.calls, [])
        self.assertEqual(self.store.get_all_transitions(), self.initial)
        self.unchanged()

    def test_step_budget(self):
        r = self.run_session(max_steps=1, authorize_commit=lambda *a: True)
        self.assertEqual(r['reason'], 'step_budget')
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(len(self.store.get_all_transitions()), 4)
        self.unchanged()

    def test_uncertain_execution_blocks_reuse(self):
        def broken(p, **kwargs):
            self.env.step(p.action)
            raise RuntimeError('lost observation after side effect')
        r = self.run_session(execute=broken)
        self.assertEqual(r['reason'], 'execution_uncertain')
        self.assertEqual(len(self.env.calls), 1)
        with self.assertRaises(RuntimeError):
            self.run_session()
        with self.assertRaises(RuntimeError):
            asyncio.run(self.controller.step_and_learn('CHECK'))
        self.assertEqual(len(self.env.calls), 1)
        self.unchanged()

    def test_history_change_during_commit_policy(self):
        def policy(code, history):
            self.store.log_transition({'x': 2}, 'CHECK', {'x': .5, 'decision': True})
            return True
        r = self.run_session(authorize_commit=policy)
        self.assertEqual(r['reason'], 'history_or_model_changed')
        self.unchanged()

    def test_independent_final_verification(self):
        # Only final controller replay fails; pool captured original verifier.
        from types import SimpleNamespace
        def policy(code, history):
            p = patch('app.world_model.loop.verify_model_code', return_value=SimpleNamespace(
                passed=True, timed_out=False, passed_count=0, total_count=len(history)))
            p.start()
            self.addCleanup(p.stop)
            return True
        r = self.run_session(authorize_commit=policy)
        self.assertEqual(r['reason'], 'controller_verification_failed')
        self.unchanged()

    def test_actual_synthesis_pipeline(self):
        r = self.run_session(real_synthesis=True, max_hypotheses=4, max_steps=2)
        self.assertFalse(r['committed'])
        self.assertIn('synthesis_reason', r)
        rows = [json.loads(line) for line in Path(r['audit_path']).read_text(encoding='utf-8').splitlines()]
        synthesis = next(row for row in rows if row['event'] == 'synthesis')
        self.assertGreaterEqual(len(synthesis['candidates']), 2)
        self.assertIn('decision', r['feature_discovery'])
        self.assertEqual(len(self.store.get_all_transitions()), 3 + len(self.env.calls))
        self.unchanged()


if __name__ == '__main__':
    unittest.main(verbosity=2)
