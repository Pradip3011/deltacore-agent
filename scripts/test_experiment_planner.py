"""Offline V3.4.5 regression suite. Run from repository root."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.hypothesis_pool import HypothesisPool
from app.world_model.experiment_planner import ExperimentPlanner, ExperimentProposal


def model(expr):
    return f'def predict_next_state(state, action):\n    return {{**state, "decision": {expr}}}\n\ndef is_goal_reached(state):\n    return False\n'


A, B, C = map(model, ("state['x'] > 0", "state['x'] >= 1", "state['x'] != 0"))
HISTORY = [{'state': {'x': x}, 'action': 'CHECK', 'next_state': {'x': x, 'decision': x > 0}} for x in (0, 1, 3)]


def proposal(name, x=-1, cost=1):
    return ExperimentProposal(name, {'x': x}, 'CHECK', cost)


class ExperimentPlannerTests(unittest.TestCase):
    def setUp(self):
        self.pool = HypothesisPool()
        self.assertEqual(len(self.pool.update([A, B, C], HISTORY).accepted), 3)

    def planner(self, **kwargs):
        kwargs.setdefault('authorize', lambda p: True)
        return ExperimentPlanner(self.pool, **kwargs)

    def test_cost_aware_selection(self):
        before = self.pool.hypotheses
        result = self.planner().plan([proposal('expensive'), proposal('cheap', .5, .5)])
        self.assertEqual(result.reason, 'complete')
        self.assertEqual(result.selected.proposal.experiment_id, 'cheap')
        self.assertAlmostEqual(result.selected.score.information_gain, .9182958340544896)
        self.assertEqual(self.pool.hypotheses, before)

    def test_authorization_before_prediction(self):
        def authorize(p):
            if p.experiment_id == 'error':
                raise RuntimeError('policy unavailable')
            return 1 if p.experiment_id == 'truthy' else p.experiment_id == 'allowed'
        with patch.object(self.pool, 'disagreement', wraps=self.pool.disagreement) as predict:
            result = self.planner(authorize=authorize).plan([proposal(n) for n in ('denied', 'error', 'truthy', 'allowed')] + [proposal('costly', cost=2)])
            self.assertEqual(predict.call_count, 1)
        self.assertEqual(result.selected.proposal.experiment_id, 'allowed')
        self.assertEqual(dict(result.excluded), {'denied': 'not_authorized', 'error': 'not_authorized', 'truthy': 'not_authorized', 'costly': 'cost_limit'})

    def test_no_information(self):
        result = self.planner().plan([proposal('same', 2)])
        self.assertIsNone(result.selected)
        self.assertEqual(result.reason, 'no_informative_experiment')
        self.assertEqual(result.excluded, (('same', 'no_information'),))

    def test_incomplete_predictions(self):
        def broken(*args, **kwargs):
            raise RuntimeError('prediction unavailable')
        with patch.object(self.pool, '_predictor', broken):
            result = self.planner().plan([proposal('missing')])
        self.assertIsNone(result.selected)
        self.assertEqual(result.excluded, (('missing', 'incomplete_predictions'),))

    def test_deterministic_ties(self):
        result = self.planner().plan([proposal('z'), proposal('a')])
        self.assertEqual([r.proposal.experiment_id for r in result.ranked], ['a', 'z'])

    def test_experiment_budget(self):
        result = self.planner(max_experiments=1).plan([proposal('a'), proposal('b')])
        self.assertEqual(result.reason, 'experiment_budget')
        self.assertEqual(result.evaluated, 1)
        self.assertIsNone(result.selected)

    def test_time_budget(self):
        with patch('app.world_model.experiment_planner.time.monotonic', side_effect=[0, 2, 2, 2]):
            result = self.planner(max_seconds=1).plan([proposal('a')])
        self.assertEqual(result.reason, 'time_budget')
        self.assertIsNone(result.selected)
        self.assertEqual(result.evaluated, 0)

    def test_pool_change(self):
        def authorize(p):
            self.pool.update([], HISTORY + [{'state': {'x': -1}, 'action': 'CHECK', 'next_state': {'x': -1, 'decision': False}}])
            return True
        result = self.planner(authorize=authorize).plan([proposal('a')])
        self.assertEqual(result.reason, 'pool_changed')
        self.assertIsNone(result.selected)
        self.assertEqual(result.evaluated, 0)

    def test_input_isolation(self):
        p = proposal('a')
        def authorize(q):
            q.state['x'] = 2
            return True
        result = self.planner(authorize=authorize).plan([p])
        self.assertEqual(p.state, {'x': -1})
        self.assertEqual(result.selected.proposal.state, p.state)
        self.assertIsNot(result.selected.proposal.state, p.state)

    def test_invalid_inputs(self):
        for kwargs in ({'authorize': None}, {'max_experiments': 0}, {'max_seconds': float('nan')}, {'max_cost': 0}, {'min_gain': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.planner(**kwargs)
        for proposals in ([proposal('a', cost=float('inf'))], [proposal('a'), proposal('a')], [proposal('a', x=object())]):
            with self.subTest(proposals=proposals), self.assertRaises(ValueError):
                self.planner().plan(proposals)

    def test_insufficient_hypotheses(self):
        self.pool = HypothesisPool()
        result = self.planner().plan([proposal('a')])
        self.assertEqual(result.reason, 'insufficient_hypotheses')
        self.assertIsNone(result.selected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
