"""Offline V3.4.6 regression tests; run from the repository root."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.active_learning import ActiveLearner
from app.world_model.experiment_planner import ExperimentPlanner, ExperimentProposal
from app.world_model.hypothesis_pool import HypothesisPool


def model(expr):
    return f'def predict_next_state(state, action):\n    return {{"x": 0.5, "decision": {expr}}}\n\ndef is_goal_reached(state):\n    return False\n'


MODELS = [model(e) for e in ("state['x'] > 0", "state['x'] >= 1", "state['x'] != 0")]


class ActiveLearningTests(unittest.TestCase):
    def setUp(self):
        self.history = [dict(state={'x': x}, action='CHECK', next_state={'x': .5, 'decision': x > 0}) for x in (0, 1, 3)]
        self.pool = HypothesisPool()
        self.assertEqual(len(self.pool.update(MODELS, self.history).accepted), 3)
        self.state = {'x': -1}
        self.calls = []
        self.planner = ExperimentPlanner(self.pool, authorize=lambda p: True)

    def proposals(self, state):
        return [ExperimentProposal(str(state['x']), state, 'CHECK', 1)]

    def execute(self, p, *, timeout_sec):
        self.assertGreater(timeout_sec, 0)
        self.assertEqual(p.state, self.state)
        self.calls.append(p.experiment_id)
        self.state = {'x': .5, 'decision': p.state['x'] > 0}
        return copy.deepcopy(self.state)

    def learner(self, **kwargs):
        defaults = dict(get_state=lambda: copy.deepcopy(self.state), propose=self.proposals,
                        execute=self.execute, authorize=lambda p: True)
        defaults.update(kwargs)
        return ActiveLearner(self.planner, **defaults)

    def test_progressive_elimination(self):
        # Second observation includes decision in the input; models ignore it.
        original = copy.deepcopy(self.history)
        r = self.learner().run(self.history)
        self.assertEqual(r.reason, 'single_survivor')
        self.assertEqual(self.calls, ['-1', '0.5'])
        self.assertEqual(len(r.history), 5)
        self.assertEqual(len(r.steps[0].update.accepted), 2)
        self.assertEqual(len(r.hypothesis_ids), 1)
        self.assertEqual(self.pool.hypotheses[0].code, MODELS[0])
        self.assertEqual(r.reserved_cost, 2)
        self.assertEqual(self.history, original)

    def test_execution_denied(self):
        r = self.learner(authorize=lambda p: False).run(self.history)
        self.assertEqual(r.reason, 'execution_denied')
        self.assertEqual(r.attempted, 0)
        self.assertEqual(self.calls, [])

    def test_stale_state(self):
        def authorize(p):
            self.state = {'x': 99}
            return True
        r = self.learner(authorize=authorize).run(self.history)
        self.assertEqual(r.reason, 'stale_plan')
        self.assertEqual(r.attempted, 0)

    def test_unreachable_proposal(self):
        r = self.learner(propose=lambda s: [ExperimentProposal('other', {'x': .5}, 'CHECK')]).run(self.history)
        self.assertEqual(r.reason, 'no_informative_experiment')
        self.assertEqual(self.calls, [])

    def test_uncertain_execution_no_retry(self):
        def broken(p, **kwargs):
            self.calls.append(p.experiment_id)
            raise RuntimeError('connection lost')
        learner = self.learner(execute=broken)
        r = learner.run(self.history)
        self.assertEqual(r.reason, 'execution_uncertain')
        self.assertEqual(r.uncertain_experiment, '-1')
        self.assertEqual(r.reserved_cost, 1)
        self.assertEqual(r.attempted, 1)
        self.assertEqual(len(r.history), 3)
        with self.assertRaises(RuntimeError):
            learner.run(self.history)
        self.assertEqual(self.calls, ['-1'])

    def test_step_budget(self):
        r = self.learner(max_steps=1).run(self.history)
        self.assertEqual(r.reason, 'step_budget')
        self.assertEqual(len(r.hypothesis_ids), 2)
        self.assertEqual(r.attempted, 1)

    def test_cost_budget(self):
        r = self.learner(max_cost=.5).run(self.history)
        self.assertEqual(r.attempted, 0)
        self.assertEqual(r.reserved_cost, 0)

    def test_history_budget(self):
        r = self.learner().run([self.history[0]] * 256)
        self.assertEqual(r.reason, 'history_budget')
        self.assertEqual(r.attempted, 0)

    def test_initial_verification_failure(self):
        with patch.object(self.pool, '_verifier', side_effect=RuntimeError('unavailable')):
            r = self.learner().run(self.history)
        self.assertEqual(r.reason, 'verification_incomplete')
        self.assertEqual(r.attempted, 0)

    def test_observation_preserved_on_replay_failure(self):
        def execute(p, **kwargs):
            actual = self.execute(p, **kwargs)
            self.pool._verifier = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('unavailable'))
            return actual
        r = self.learner(execute=execute).run(self.history)
        self.assertEqual(r.reason, 'verification_incomplete')
        self.assertEqual(len(r.history), 4)
        self.assertEqual(r.history[-1]['next_state'], self.state)
        self.assertIsNone(r.uncertain_experiment)

    def test_late_observation_preserved(self):
        clock = [0.0]
        def execute(p, **kwargs):
            actual = self.execute(p, **kwargs)
            clock[0] = 61.0
            return actual
        with patch('app.world_model.active_learning.time.monotonic', side_effect=lambda: clock[0]):
            r = self.learner(execute=execute).run(self.history)
        self.assertEqual(r.reason, 'time_budget_after_observation')
        self.assertEqual(len(r.history), 4)
        self.assertIsNone(r.steps[0].update)

    def test_invalid_inputs(self):
        for kwargs in ({'max_steps': 0}, {'max_cost': float('nan')}, {'max_seconds': 0}, {'execute': None}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.learner(**kwargs)
        for history in ([], [{}], self.history * 100):
            with self.assertRaises(ValueError):
                self.learner().run(history)


if __name__ == '__main__':
    unittest.main(verbosity=2)
