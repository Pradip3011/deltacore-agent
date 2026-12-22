"""V3.7 offline observation discovery regression suite."""
import copy
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.observation_discovery import (
    ObservationDiscovery, ObservationSource, HistoricalObservation,
)


def history(nested=True):
    return [dict(evidence_id=f'obs-{i}', state=dict(load=3, capacity=10,
                 **({'context': {'authorized': bool(i % 2), 'region': 'default'}} if nested else {})),
                 action='CHECK', next_state={'allowed': bool(i % 2)}) for i in range(4)]


class SourceFixture:
    def __init__(self):
        self.sources = [ObservationSource('access')]
        self.reads = []
        self.permissions = []
        self.list_calls = 0
        self.permission = True
        self.transform = lambda records: records

    def list_sources(self):
        self.list_calls += 1
        return self.sources

    def authorize(self, source):
        self.permissions.append(source.source_id)
        return self.permission

    def read(self, source, ids, *, timeout_sec):
        assert timeout_sec > 0
        self.reads.append(source.source_id)
        return self.transform([HistoricalObservation(source.source_id, i, 'pre_action', bool(int(i.split('-')[1]) % 2)) for i in ids])

    def engine(self, **kwargs):
        return ObservationDiscovery(list_sources=self.list_sources, authorize=self.authorize,
                                    read_source=self.read, **kwargs)


class NestedTests(unittest.TestCase):
    def test_01_nested_discovery(self):
        r = ObservationDiscovery().discover(history(), 'allowed')
        self.assertEqual(r.reason, 'completed')
        c = r.candidates[0]
        self.assertEqual(c.path, ('context', 'authorized'))
        self.assertEqual(c.origin, 'nested')
        self.assertEqual(c.values, (False, True, False, True))
        self.assertEqual((c.conflicts_before, c.conflicts_after), (1, 0))
        self.assertEqual((c.conflicting_pairs_before, c.conflicting_pairs_after), (4, 0))
        self.assertAlmostEqual(c.information_gain_bits, 1)

    def test_02_history_unchanged(self):
        h = history(); frozen = copy.deepcopy(h)
        ObservationDiscovery().discover(h, 'allowed')
        self.assertEqual(h, frozen)

    def test_03_deterministic_ranking(self):
        h = history()
        for row in h: row['state']['context']['alias'] = row['state']['context']['authorized']
        e = ObservationDiscovery()
        a = e.discover(h, 'allowed'); b = e.discover(h, 'allowed')
        self.assertEqual(a.candidates, b.candidates)
        self.assertEqual(len({c.candidate_id for c in a.candidates}), 2)

    def test_04_missing_nested_value(self):
        h = history(); del h[1]['state']['context']['authorized']
        r = ObservationDiscovery().discover(h, 'allowed')
        self.assertFalse(r.candidates)
        self.assertIn('incomplete_or_mixed_type', [v for _, v in r.excluded])

    def test_05_mixed_types(self):
        h = history(); h[1]['state']['context']['authorized'] = 1
        self.assertFalse(ObservationDiscovery().discover(h, 'allowed').candidates)

    def test_06_depth_limit(self):
        self.assertFalse(ObservationDiscovery(max_depth=1).discover(history(), 'allowed').candidates)

    def test_07_deep_path(self):
        h = history()
        for row in h: row['state']['context'] = {'inner': row['state']['context']}
        r = ObservationDiscovery(max_depth=3).discover(h, 'allowed')
        self.assertEqual(r.candidates[0].path, ('context', 'inner', 'authorized'))

    def test_08_no_future_or_metadata(self):
        h = history(False)
        for row in h:
            row['metadata'] = {'secret': row['next_state']['allowed']}
            row['next_state']['future'] = {'secret': row['next_state']['allowed']}
        self.assertFalse(ObservationDiscovery().discover(h, 'allowed').candidates)

    def test_09_list_not_traversed(self):
        h = history(False)
        for row in h: row['state']['items'] = [row['next_state']['allowed']]
        self.assertFalse(ObservationDiscovery().discover(h, 'allowed').candidates)

    def test_10_no_conflicts_no_access(self):
        h = history(False)
        for row in h: row['next_state']['allowed'] = True
        f = SourceFixture(); r = f.engine().discover(h, 'allowed')
        self.assertEqual(r.reason, 'no_conflicts'); self.assertEqual(f.list_calls, 0)

    def test_11_partial_conflict_reduction(self):
        h = history(False)
        for i, row in enumerate(h): row['state']['nested'] = {'signal': i == 0}
        c = ObservationDiscovery().discover(h, 'allowed').candidates[0]
        self.assertEqual(c.conflicting_pairs_after, 2)
        self.assertEqual(c.conflicts_after, 1)
        self.assertGreater(c.information_gain_bits, 0)

    def test_12_candidate_budget(self):
        r = ObservationDiscovery(max_candidates=1).discover(history(), 'allowed')
        self.assertEqual(r.reason, 'candidate_budget'); self.assertEqual(r.evaluated, 1)


class SourceTests(unittest.TestCase):
    def test_13_authorized_source(self):
        f = SourceFixture(); h = history(False); frozen = copy.deepcopy(h)
        r = f.engine().discover(h, 'allowed')
        self.assertEqual(r.reason, 'completed'); self.assertEqual(f.reads, ['access'])
        self.assertEqual(r.candidates[0].path, ('access',)); self.assertEqual(r.candidates[0].origin, 'source')
        self.assertEqual(r.reserved_cost, 1); self.assertEqual(h, frozen)

    def test_14_denied(self):
        f = SourceFixture(); f.permission = False
        r = f.engine().discover(history(False), 'allowed')
        self.assertEqual(f.reads, []); self.assertIn(('access', 'denied'), r.excluded)
        self.assertEqual(r.reserved_cost, 0)

    def test_15_truthy_denied(self):
        f = SourceFixture(); f.permission = 1
        self.assertFalse(f.engine().discover(history(False), 'allowed').candidates)
        self.assertFalse(f.reads)

    def test_16_authorization_exception(self):
        f = SourceFixture()
        def fail(source): raise RuntimeError('policy unavailable')
        f.authorize = fail
        self.assertIn(('access', 'denied'), f.engine().discover(history(False), 'allowed').excluded)
        self.assertFalse(f.reads)

    def test_17_future_records(self):
        f = SourceFixture(); f.transform = lambda rs: [HistoricalObservation(r.source_id, r.evidence_id, 'post_action', r.value) for r in rs]
        r = f.engine().discover(history(False), 'allowed')
        self.assertFalse(r.candidates); self.assertIn(('access', 'invalid_historical_records'), r.excluded)

    def test_18_missing_records(self):
        f = SourceFixture(); f.transform = lambda rs: rs[:-1]
        self.assertFalse(f.engine().discover(history(False), 'allowed').candidates)

    def test_19_duplicate_records(self):
        f = SourceFixture(); f.transform = lambda rs: [rs[0], rs[0], *rs[2:]]
        r = f.engine().discover(history(False), 'allowed')
        self.assertIn(('access', 'evidence_alignment_failed'), r.excluded)
        self.assertFalse(r.candidates)

    def test_20_wrong_source(self):
        f = SourceFixture(); f.transform = lambda rs: [HistoricalObservation('other', r.evidence_id, r.phase, r.value) for r in rs]
        self.assertFalse(f.engine().discover(history(False), 'allowed').candidates)

    def test_21_wrong_evidence_id(self):
        f = SourceFixture(); f.transform = lambda rs: [HistoricalObservation(r.source_id, 'wrong', r.phase, r.value) for r in rs]
        self.assertFalse(f.engine().discover(history(False), 'allowed').candidates)

    def test_22_reordered_records(self):
        f = SourceFixture(); f.transform = lambda rs: list(reversed(rs))
        self.assertEqual(f.engine().discover(history(False), 'allowed').candidates[0].values, (False, True, False, True))

    def test_23_malformed_response(self):
        f = SourceFixture(); f.transform = lambda rs: tuple(rs)
        self.assertFalse(f.engine().discover(history(False), 'allowed').candidates)

    def test_24_failed_read_cost_reserved(self):
        f = SourceFixture()
        def fail(rs): raise RuntimeError('read failed')
        f.transform = fail
        r = f.engine().discover(history(False), 'allowed')
        self.assertEqual(r.reserved_cost, 1); self.assertIn(('access', 'read_error'), r.excluded)
        self.assertFalse(r.candidates)

    def test_25_cost_limit(self):
        f = SourceFixture(); f.sources = [ObservationSource('access', 2)]
        r = f.engine(max_cost=1).discover(history(False), 'allowed')
        self.assertIn(('access', 'cost_budget'), r.excluded); self.assertFalse(f.reads)

    def test_26_duplicate_source(self):
        f = SourceFixture(); f.sources *= 2
        self.assertEqual(f.engine().discover(history(False), 'allowed').reason, 'duplicate_source')
        self.assertFalse(f.reads)

    def test_27_source_limit(self):
        f = SourceFixture(); f.sources.append(ObservationSource('other'))
        self.assertEqual(f.engine(max_sources=1).discover(history(False), 'allowed').reason, 'source_budget_or_invalid')
        self.assertFalse(f.reads)

    def test_28_invalid_source(self):
        f = SourceFixture(); f.sources = [ObservationSource('access', float('nan'))]
        self.assertEqual(f.engine().discover(history(False), 'allowed').reason, 'invalid_source')
        self.assertFalse(f.reads)

    def test_29_invalid_evidence_ids(self):
        f = SourceFixture(); h = history(False); h[1]['evidence_id'] = h[0]['evidence_id']
        self.assertEqual(f.engine().discover(h, 'allowed').reason, 'invalid_evidence_ids')
        self.assertEqual(f.list_calls, 0)

    def test_30_source_discovery_exception(self):
        f = SourceFixture()
        def fail(): raise RuntimeError('catalog unavailable')
        f.list_sources = fail
        self.assertEqual(f.engine().discover(history(False), 'allowed').reason, 'source_discovery_error')

    def test_31_late_read(self):
        f = SourceFixture()
        def slow(rs): time.sleep(0.25); return rs
        f.transform = slow
        r = f.engine(max_seconds=0.2).discover(history(False), 'allowed')
        self.assertEqual(r.reason, 'time_budget'); self.assertFalse(r.candidates)
        self.assertEqual(r.reserved_cost, 1)

    def test_32_mixed_source_values(self):
        f = SourceFixture(); f.transform = lambda rs: [HistoricalObservation(r.source_id, r.evidence_id, r.phase, int(r.value) if i == 0 else r.value) for i,r in enumerate(rs)]
        self.assertFalse(f.engine().discover(history(False), 'allowed').candidates)


class InputTests(unittest.TestCase):
    def test_33_invalid_configuration(self):
        for kw in ({'max_depth':0}, {'max_candidates':0}, {'max_sources':0}, {'max_cost':float('nan')}, {'max_seconds':0}, {'list_sources':lambda: []}):
            with self.subTest(kw=kw), self.assertRaises(ValueError): ObservationDiscovery(**kw)

    def test_34_invalid_history(self):
        for h in ([], None, history()*65):
            self.assertEqual(ObservationDiscovery().discover(h, 'allowed').reason, 'invalid_evidence')

    def test_35_invalid_target(self):
        self.assertEqual(ObservationDiscovery().discover(history(), 'absent').reason, 'baseline_invalid_target')

    def test_36_unsupported_evidence(self):
        h = history(); h[0]['state']['bad'] = float('nan')
        self.assertEqual(ObservationDiscovery().discover(h, 'allowed').reason, 'invalid_evidence')


if __name__ == '__main__':
    print('===== DELTACORE V3.7 OBSERVATION DISCOVERY VALIDATION =====', flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print('\n===== FINAL VALIDATION SUMMARY =====')
    print('TOTAL_TESTS:', result.testsRun)
    print('FAILURES:', len(result.failures))
    print('ERRORS:', len(result.errors))
    print('SKIPPED:', len(result.skipped))
    print('V3.7 OBSERVATION DISCOVERY:', 'PASSED' if result.wasSuccessful() and not result.skipped else 'FAILED')
    sys.exit(0 if result.wasSuccessful() and not result.skipped else 1)
