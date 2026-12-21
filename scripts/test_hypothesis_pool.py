"""Offline V3.4.2 regression tests; run from the DeltaCore repository."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.hypothesis_pool import HypothesisPool


def model(expression):
    return f'''def predict_next_state(state, action):
    return {{**state, "decision": {expression}}}

def is_goal_reached(state):
    return False
'''


A = model("state['x'] > 0")
B = model("state['x'] >= 1")
C = model("state['x'] != 0")


def row(x, decision):
    return {'state': {'x': x}, 'action': 'OBSERVE',
            'next_state': {'x': x, 'decision': decision}}


def history():
    return [row(0, False), row(1, True), row(3, True)]


def verdict(passed=True, count=3, total=3, timeout=False):
    return SimpleNamespace(passed=passed, passed_count=count,
                           total_count=total, timed_out=timeout)


class HypothesisPoolTests(unittest.TestCase):
    def populated(self):
        pool = HypothesisPool()
        evidence = history()
        original = copy.deepcopy(evidence)
        result = pool.update([A, B, C], evidence)
        self.assertEqual(evidence, original)
        self.assertEqual(result.reason, 'complete')
        self.assertEqual(len(result.accepted), 3)
        self.assertFalse(result.rejected or result.unresolved)
        return pool

    def test_competing_hypotheses(self):
        pool = self.populated()
        self.assertTrue(pool.ambiguous)
        self.assertEqual({h.code for h in pool.hypotheses}, {A, B, C})
        ranks = [(h.complexity, h.fingerprint) for h in pool.hypotheses]
        self.assertEqual(ranks, sorted(ranks))

    def test_structural_deduplication(self):
        pool = HypothesisPool()
        result = pool.update([A, '# comment\n' + A, A.replace(' > ', '>'), B], history())
        self.assertEqual(len(result.accepted), 2)
        self.assertEqual(len(pool.hypotheses), 2)
        self.assertEqual(len(pool.update([A], history()).accepted), 2)

    def test_counterexample_elimination(self):
        pool = self.populated()
        ids = {h.code: h.fingerprint for h in pool.hypotheses}
        evidence = history() + [row(-1, False)]
        result = pool.update([], evidence)
        self.assertEqual(result.rejected, (ids[C],))
        self.assertEqual(set(result.accepted), {ids[A], ids[B]})
        self.assertTrue(pool.ambiguous)
        result = pool.update([], evidence + [row(0.5, True)])
        self.assertEqual(result.rejected, (ids[B],))
        self.assertEqual(result.accepted, (ids[A],))
        self.assertFalse(pool.ambiguous)

    def test_prediction_disagreement(self):
        pool = self.populated()
        before = pool.hypotheses
        ids = {h.code: h.fingerprint for h in before}
        state = {'x': -1}
        result = pool.disagreement(state, 'OBSERVE')
        self.assertTrue(result.disagrees)
        self.assertFalse(result.unresolved)
        groups = {p['decision']: set(g) for p, g in zip(result.predictions, result.groups)}
        self.assertEqual(groups, {False: {ids[A], ids[B]}, True: {ids[C]}})
        self.assertFalse(pool.disagreement({'x': 2}, 'OBSERVE').disagrees)
        self.assertEqual(pool.hypotheses, before)
        self.assertEqual(state, {'x': -1})

    def test_strict_verification(self):
        for response in (verdict(timeout=True), verdict(count=2), verdict(total=4),
                         verdict(passed=False, count=3), verdict(passed=1)):
            with self.subTest(response=response):
                pool = HypothesisPool(verifier=lambda *a, **k: response)
                result = pool.update([A], history())
                self.assertFalse(result.accepted or result.rejected)
                self.assertEqual(len(result.unresolved), 1)
                self.assertFalse(pool.hypotheses)
        pool = HypothesisPool(verifier=lambda *a, **k: verdict(False, 1))
        self.assertEqual(len(pool.update([A], history()).rejected), 1)

    def test_unresolved_replay_and_prediction(self):
        def broken(*args, **kwargs):
            raise RuntimeError('injected failure')
        pool = HypothesisPool(predictor=broken)
        pool.update([A, B], history())
        result = pool.disagreement({'x': 0}, 'OBSERVE')
        self.assertEqual(len(result.unresolved), 2)
        self.assertFalse(result.groups or result.disagrees)
        self.assertTrue(pool.ambiguous)
        # Inject a failed replay without changing the production module.
        pool._verifier = broken
        result = pool.update([], history())
        self.assertEqual(len(result.unresolved), 2)
        self.assertFalse(result.rejected or pool.hypotheses)

    def test_capacity_and_generation_budget(self):
        pool = HypothesisPool(max_hypotheses=2)
        result = pool.update([A, B, C], history())
        self.assertEqual(len(result.accepted), 2)
        self.assertEqual(len(result.unresolved), 1)
        self.assertEqual(result.reason, 'capacity_budget')
        consumed = []
        def candidates():
            while True:
                consumed.append(1)
                yield A
        pool = HypothesisPool(max_hypotheses=1)
        result = pool.update(candidates(), history())
        self.assertEqual(len(consumed), 5)  # includes one lookahead
        self.assertEqual(result.reason, 'generation_budget')
        self.assertEqual(len(result.accepted), 1)

    def test_input_limits(self):
        for kwargs in ({'max_hypotheses': 0}, {'max_hypotheses': 65},
                       {'max_seconds': float('nan')}, {'sandbox_timeout_sec': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HypothesisPool(**kwargs)
        pool = HypothesisPool()
        for evidence in ([], history()*86, [{'state': {}}]):
            with self.assertRaises(ValueError):
                pool.update([A], evidence)
        result = pool.update(['invalid !', ' '*32001, model('True') + '\n' + 'a=1\n'*500, A], history())
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(pool.hypotheses[0].code, A)


if __name__ == '__main__':
    unittest.main(verbosity=2)
