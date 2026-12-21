"""Offline regression tests for DeltaCore V3.4.3 feature discovery."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.feature_discovery import Feature, discover_features


def row(state, outcome, action='CHECK', **extra):
    return {'state': state, 'action': action,
            'next_state': {'allowed': outcome, **extra}}


class FeatureDiscoveryTests(unittest.TestCase):
    def test_derived_feature_ranking(self):
        rows = [row({'load': a, 'reserve': b}, a+b == 2)
                for a in range(3) for b in range(3)]
        result = discover_features(rows, 'allowed')
        scores = {s.feature: s for s in result.scores}
        derived = scores[Feature('add', ('load', 'reserve'))]
        self.assertGreater(derived.information_gain_bits,
                           scores[Feature('field', ('load',))].information_gain_bits)
        self.assertGreater(derived.information_gain_bits, 0)
        self.assertEqual(derived.feature.evaluate({'load': 7, 'reserve': 8}, 'CHECK'), 15)
        self.assertEqual(result.reason, 'completed')

    def test_conflicting_observations(self):
        result = discover_features([row({'x': 1}, True), row({'x': 1}, False)], 'allowed')
        self.assertEqual(result.reason, 'conflicting_observations')
        self.assertEqual(result.conflicting_groups, ((0, 1),))

    def test_action_awareness(self):
        result = discover_features([row({'x': 1}, True, 'OPEN'),
                                    row({'x': 1}, False, 'CLOSE')], 'allowed')
        self.assertEqual(result.conflicting_groups, ())
        self.assertEqual(result.scores[0].feature, Feature('action', ()))
        self.assertAlmostEqual(result.scores[0].information_gain_bits, 1.0)

    def test_no_future_state_leakage(self):
        rows = [row({'x': i % 2}, bool(i % 2), future_secret=i) for i in range(4)]
        result = discover_features(rows, 'allowed')
        self.assertTrue(result.scores)
        for score in result.scores:
            self.assertTrue(set(score.feature.keys) <= {'x'})
        changed = [row(r['state'], r['next_state']['allowed'], future_secret=99) for r in rows]
        self.assertEqual(result.scores, discover_features(changed, 'allowed').scores)

    def test_excluded_fields_and_projection(self):
        rows = [row({'x': 1, 'nested': [1], 'optional': 2}, True),
                row({'x': 1, 'nested': [2]}, False)]
        result = discover_features(rows, 'allowed')
        self.assertEqual(result.excluded_fields, ('nested', 'optional'))
        self.assertEqual(result.conflicting_groups, ((0, 1),))

    def test_feature_and_result_budgets(self):
        rows = [row({'a': i, 'b': i+1, 'c': i+2}, bool(i % 2)) for i in range(4)]
        result = discover_features(rows, 'allowed', max_features=3, max_results=2)
        self.assertEqual(result.reason, 'feature_budget')
        self.assertEqual(result.evaluated, 3)
        self.assertLessEqual(len(result.scores), 2)

    def test_input_validation(self):
        self.assertEqual(discover_features([], 'allowed').reason, 'no_evidence')
        self.assertEqual(discover_features([row({}, True)]*257, 'allowed').reason, 'input_limit')
        self.assertEqual(discover_features([row({}, True), row({}, 1)], 'allowed').reason, 'invalid_target')
        self.assertEqual(discover_features([row({}, True, [])], 'allowed').reason, 'invalid_evidence')
        for kwargs in ({'max_features': 0}, {'max_results': 0}, {'max_seconds': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                discover_features([], 'allowed', **kwargs)

    def test_typed_feature_evaluation(self):
        with self.assertRaises(ValueError):
            Feature('add', ('a', 'b')).evaluate({'a': True, 'b': 1}, 'CHECK')
        with self.assertRaises(ValueError):
            Feature('add', ('a', 'b')).evaluate({'a': 10**9, 'b': 1}, 'CHECK')
        with self.assertRaises(ValueError):
            Feature('unknown', ()).evaluate({}, 'CHECK')
        self.assertTrue(Feature('equal', ('a', 'b')).evaluate({'a': 'on', 'b': 'on'}, 'CHECK'))

    def test_deterministic_ranking_and_singletons(self):
        rows = [row({'unique': i, 'group': i % 2}, bool(i % 2)) for i in range(8)]
        first = discover_features(rows, 'allowed')
        second = discover_features(rows, 'allowed')
        self.assertEqual(first.scores, second.scores)
        scores = {s.feature: s for s in first.scores}
        unique = scores[Feature('field', ('unique',))]
        group = scores[Feature('field', ('group',))]
        self.assertAlmostEqual(unique.information_gain_bits, group.information_gain_bits)
        self.assertEqual(unique.singleton_fraction, 1.0)
        self.assertEqual(group.singleton_fraction, 0.0)
        self.assertLess(first.scores.index(group), first.scores.index(unique))


if __name__ == '__main__':
    unittest.main(verbosity=2)
