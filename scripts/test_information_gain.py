"""Offline regression suite for DeltaCore V3.4.4."""
from __future__ import annotations

import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model import information_gain as ig


@dataclass(frozen=True)
class Partition:
    groups: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...] = ()


IDS = ('a', 'b', 'c', 'd')


def experiment(name='e', groups=(('a', 'b'), ('c', 'd')), cost=1, unresolved=()):
    return ig.Experiment(name, Partition(groups, unresolved), cost)


class InformationGainTests(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(ig.shannon_entropy([1, 1, 1, 1]), 2)
        self.assertEqual(ig.shannon_entropy([1]), 0)
        self.assertAlmostEqual(ig.shannon_entropy([3, 1]), 0.8112781244591328)
        self.assertAlmostEqual(ig.shannon_entropy([30, 10]), ig.shannon_entropy([3, 1]))

    def test_balanced_partition(self):
        s = ig.score_experiment(experiment(), IDS)
        self.assertEqual(s.reason, 'informative')
        self.assertAlmostEqual(s.prior_entropy, 2)
        self.assertAlmostEqual(s.information_gain, 1)
        self.assertAlmostEqual(s.expected_posterior_entropy, 1)
        self.assertAlmostEqual(s.disagreement, .5)
        self.assertEqual(s.coverage, 1)

    def test_unbalanced_and_full_resolution(self):
        s = ig.score_experiment(experiment(groups=(('a',), ('b', 'c', 'd'))), IDS)
        self.assertAlmostEqual(s.information_gain, .8112781244591328)
        self.assertAlmostEqual(s.disagreement, .375)
        s = ig.score_experiment(experiment(groups=tuple((i,) for i in IDS)), IDS)
        self.assertAlmostEqual(s.information_gain, 2)
        self.assertAlmostEqual(s.expected_posterior_entropy, 0)

    def test_weighted_prior(self):
        weights = dict(zip(IDS, [3, 3, 1, 1]))
        s = ig.score_experiment(experiment(), IDS, weights=weights)
        self.assertAlmostEqual(s.information_gain, .8112781244591328)
        self.assertAlmostEqual(s.prior_entropy, 1.8112781244591328)
        self.assertAlmostEqual(s.expected_posterior_entropy, 1)

    def test_incomplete_and_uninformative_exclusion(self):
        incomplete = experiment('partial', (('a', 'b'), ('c',)), unresolved=('d',))
        s = ig.score_experiment(incomplete, IDS)
        self.assertEqual(s.reason, 'incomplete_predictions')
        self.assertAlmostEqual(s.coverage, .75)
        for value in (s.information_gain, s.utility, s.disagreement, s.expected_posterior_entropy):
            self.assertIsNone(value)
        r = ig.rank_experiments([incomplete, experiment('same', (IDS,)), experiment('split')], IDS)
        self.assertEqual([s.experiment_id for s in r.ranked], ['split'])
        self.assertEqual([s.reason for s in r.excluded], ['incomplete_predictions', 'no_information'])

    def test_cost_aware_ranking_and_ties(self):
        items = [experiment('expensive', cost=4), experiment('z'), experiment('a'),
                 experiment('cheap', (('a',), ('b', 'c', 'd')), .5)]
        expected = ['cheap', 'a', 'z', 'expensive']
        for order in (items, list(reversed(items))):
            r = ig.rank_experiments(order, IDS)
            self.assertEqual(r.reason, 'complete')
            self.assertEqual([s.experiment_id for s in r.ranked], expected)
            self.assertAlmostEqual(r.ranked[0].utility, 1.6225562489182656)

    def test_partition_validation(self):
        for groups, unresolved in [((('a', 'b'),), ()), ((IDS, ('a',)), ()),
                                    ((IDS, ()), ()), ((('a', 'b', 'c', 'q'),), ()),
                                    ((IDS,), ('a',))]:
            with self.subTest(groups=groups, unresolved=unresolved), self.assertRaises(ValueError):
                ig.score_experiment(experiment(groups=groups, unresolved=unresolved), IDS)
        with self.assertRaises(ValueError):
            ig.rank_experiments([experiment(), experiment()], IDS)

    def test_invalid_inputs(self):
        for value in (0, -1, math.inf, math.nan, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ig.score_experiment(experiment(cost=value), IDS)
            with self.assertRaises(ValueError):
                ig.shannon_entropy([value])
        for ids in ((), ('a', 'a'), tuple(str(i) for i in range(65))):
            with self.assertRaises(ValueError):
                ig.score_experiment(experiment(), ids)
        with self.assertRaises(ValueError):
            ig.score_experiment(experiment(), IDS, weights={'a': 1})
        with self.assertRaises(ValueError):
            ig.rank_experiments([], IDS, max_experiments=0)
        with self.assertRaises(ValueError):
            ig.rank_experiments([], IDS, max_seconds=math.nan)

    def test_experiment_budget(self):
        consumed = []
        def generate():
            for i in range(100):
                consumed.append(i)
                yield experiment(str(i))
        r = ig.rank_experiments(generate(), IDS, max_experiments=2)
        self.assertEqual(r.reason, 'experiment_budget')
        self.assertEqual(len(r.ranked), 2)
        self.assertEqual(len(consumed), 3)  # one lookahead detects truncation
        self.assertEqual(ig.rank_experiments([experiment()], IDS, max_experiments=1).reason, 'complete')

    def test_time_budget(self):
        # Deterministic clock: first score completes, second is not started.
        with patch.object(ig.time, 'monotonic', side_effect=[0, .1, .2, 2.1]):
            r = ig.rank_experiments([experiment('first'), experiment('second')], IDS, max_seconds=2)
        self.assertEqual(r.reason, 'time_budget')
        self.assertEqual([s.experiment_id for s in r.ranked], ['first'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
