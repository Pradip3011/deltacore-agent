"""V3.7 offline representation expansion regression tests."""
import copy
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.observation_discovery import (
    ObservationDiscovery, ObservationSource, HistoricalObservation, _identity,
)
from app.world_model.representation_expansion import RepresentationExpansion


def history(nested=True):
    return [dict(evidence_id=f'obs-{i}', state=dict(load=3, capacity=10,
        **({'context': {'authorized': bool(i % 2)}} if nested else {})),
        action='CHECK', next_state={'allowed': bool(i % 2)}, metadata={'index': i})
        for i in range(4)]


def engine(discovery=None, **kw):
    kw.setdefault('authorize', lambda c: True)
    return RepresentationExpansion(discovery or ObservationDiscovery(), **kw)


def expand(h=None, **kw):
    return engine(**kw).expand(history() if h is None else h, 'allowed')


class SourceFixture:
    def __init__(self):
        self.reads = []
        self.permission = True
        self.transform = lambda rows: rows

    def read(self, source, ids, *, timeout_sec):
        assert timeout_sec > 0
        self.reads.append(source.source_id)
        return self.transform([HistoricalObservation(source.source_id, i, 'pre_action',
            bool(int(i.split('-')[1]) % 2)) for i in ids])

    def discovery(self):
        return ObservationDiscovery(list_sources=lambda: [ObservationSource('access'), ObservationSource('restricted')],
            authorize=lambda s: self.permission and s.source_id == 'access', read_source=self.read)


class ExpansionTests(unittest.TestCase):
    def test_01_full_resolution(self):
        r = expand(); self.assertTrue(r.expanded); self.assertEqual(r.reason, 'completed')
        self.assertEqual((r.conflicting_pairs_before, r.conflicting_pairs_after), (4, 0))
        self.assertEqual(r.conflicts_after, ())
        self.assertEqual(r.field.path, ('context', 'authorized'))

    def test_02_evidence_integrity(self):
        h = history(); original = copy.deepcopy(h); r = expand(h)
        self.assertTrue(r.expanded); self.assertEqual(h, original)
        restored = copy.deepcopy(list(r.history))
        for row in restored: del row['state'][r.field.name]
        self.assertEqual(restored, original)
        self.assertNotEqual(r.original_digest, r.expanded_digest)

    def test_03_result_isolation(self):
        h = history(); original = copy.deepcopy(h); r = expand(h)
        r.history[0]['state']['context']['authorized'] = True
        self.assertEqual(h, original)

    def test_04_determinism(self):
        a, b = expand(), expand()
        self.assertEqual(a.field, b.field); self.assertEqual(a.history, b.history)
        self.assertEqual(a.expanded_digest, b.expanded_digest)

    def test_05_collision(self):
        h = history(); name = expand().field.name
        for row in h: row['state'][name] = 0
        r = expand(h); self.assertFalse(r.expanded)
        self.assertIn('field_collision_or_limit', [why for _, why in r.rejected])

    def test_06_output_collision(self):
        h = history(); name = expand().field.name
        for row in h: row['next_state'][name] = 0
        r = expand(h); self.assertFalse(r.expanded)
        self.assertIn('field_collision_or_limit', [why for _, why in r.rejected])

    def test_07_denied(self):
        h = history(); r = expand(h, authorize=lambda c: False)
        self.assertFalse(r.expanded); self.assertEqual(r.reason, 'no_eligible_candidate')
        self.assertEqual(list(r.history), h)

    def test_08_truthy_denied(self):
        self.assertFalse(expand(authorize=lambda c: 1).expanded)

    def test_09_authorization_exception(self):
        def deny(c): raise RuntimeError('policy unavailable')
        self.assertFalse(expand(authorize=deny).expanded)

    def test_10_no_conflicts(self):
        h = history()
        for row in h: row['next_state']['allowed'] = True
        self.assertEqual(expand(h).reason, 'no_conflicts')

    def test_11_partial_default_rejected(self):
        h = history(False)
        for i, row in enumerate(h): row['state']['nested'] = {'signal': i == 0}
        self.assertFalse(expand(h).expanded)

    def test_12_partial_opt_in(self):
        h = history(False)
        for i, row in enumerate(h): row['state']['nested'] = {'signal': i == 0}
        r = expand(h, require_full_resolution=False)
        self.assertTrue(r.expanded); self.assertEqual(r.conflicting_pairs_after, 2)

    def test_13_id_like_rejected(self):
        h = history(False)
        for i, row in enumerate(h): row['state']['nested'] = {'id': i}
        r = expand(h); self.assertFalse(r.expanded)
        self.assertIn('candidate_policy', [why for _, why in r.rejected])

    def test_14_gain_threshold(self):
        self.assertFalse(expand(min_information_gain=1.1).expanded)

    def test_15_candidate_budget(self):
        h = history()
        for row in h: row['state']['context']['extra'] = 0
        r = engine(ObservationDiscovery(max_candidates=1)).expand(h, 'allowed')
        self.assertFalse(r.expanded); self.assertEqual(r.reason, 'discovery_candidate_budget')

    def test_16_late_authorization(self):
        def late(c): time.sleep(.06); return True
        r = expand(authorize=late, max_seconds=.03)
        self.assertFalse(r.expanded); self.assertEqual(r.reason, 'time_budget')


class SchemaTests(unittest.TestCase):
    def setUp(self): self.field = expand().field

    def test_17_unseen_state(self):
        s = {'load': 99, 'context': {'authorized': True}}
        self.assertIs(self.field.apply(s)[self.field.name], True)
        self.assertNotIn(self.field.name, s)

    def test_18_missing_path(self):
        with self.assertRaises(ValueError): self.field.apply({'context': {}})

    def test_19_wrong_type(self):
        with self.assertRaises(ValueError): self.field.apply({'context': {'authorized': 1}})

    def test_20_collision(self):
        with self.assertRaises(ValueError): self.field.apply({'context': {'authorized': True}, self.field.name: False})

    def test_21_state_limit(self):
        s = {'context': {'authorized': True}, **{f'k{i}': i for i in range(63)}}
        with self.assertRaises(ValueError): self.field.apply(s)

    def test_22_unexpected_source(self):
        with self.assertRaises(ValueError): self.field.apply({'context': {'authorized': True}}, observation=HistoricalObservation('access','new','pre_action',True))

    def test_23_invalid_state(self):
        with self.assertRaises(ValueError): self.field.apply([])


class SourceTests(unittest.TestCase):
    def test_24_source_expansion(self):
        f = SourceFixture(); h = history(False); original = copy.deepcopy(h)
        r = engine(f.discovery()).expand(h, 'allowed')
        self.assertTrue(r.expanded); self.assertEqual(r.field.origin, 'source')
        self.assertEqual(f.reads, ['access']); self.assertEqual(h, original)
        self.assertEqual(r.discovery.reserved_cost, 1.0)

    def test_25_denied_source(self):
        f = SourceFixture(); f.permission = False
        r = engine(f.discovery()).expand(history(False), 'allowed')
        self.assertFalse(r.expanded); self.assertEqual(f.reads, [])

    def test_26_future_source(self):
        f = SourceFixture(); f.transform = lambda rows: [replace(x, phase='post_action') for x in rows]
        self.assertFalse(engine(f.discovery()).expand(history(False), 'allowed').expanded)

    def test_27_missing_source_record(self):
        f = SourceFixture(); f.transform = lambda rows: rows[:-1]
        self.assertFalse(engine(f.discovery()).expand(history(False), 'allowed').expanded)

    def test_28_source_schema(self):
        field = engine(SourceFixture().discovery()).expand(history(False), 'allowed').field
        s = {'load': 8}; record = HistoricalObservation('access','new','pre_action',True)
        self.assertIs(field.apply(s, evidence_id='new', observation=record)[field.name], True)
        self.assertNotIn(field.name, s)

    def test_29_source_schema_alignment(self):
        field = engine(SourceFixture().discovery()).expand(history(False), 'allowed').field
        record = HistoricalObservation('access','new','pre_action',True)
        for bad in (replace(record, phase='post_action'), replace(record, source_id='other'), replace(record, evidence_id='old'), replace(record, value=1), None):
            with self.subTest(record=bad), self.assertRaises(ValueError):
                field.apply({}, evidence_id='new', observation=bad)


class GovernanceTests(unittest.TestCase):
    def test_30_invalid_configuration(self):
        for kw in ({'authorize': None}, {'max_seconds': 0}, {'max_singleton_fraction': 1.1}, {'require_full_resolution': 1}, {'min_information_gain': float('nan')}):
            with self.subTest(kw=kw), self.assertRaises(ValueError): engine(**kw)

    def test_31_invalid_history(self):
        for h in ([], None, history()*65):
            self.assertEqual(engine().expand(h, 'allowed').reason, 'invalid_evidence')

    def test_32_invalid_target(self):
        self.assertEqual(engine().expand(history(), 'missing').reason, 'baseline_invalid_target')

    def test_33_discovery_exception(self):
        class Broken(ObservationDiscovery):
            def discover(self, *args): raise RuntimeError('failed')
        self.assertEqual(engine(Broken()).expand(history(), 'allowed').reason, 'discovery_error')

    def test_34_forged_nested_values(self):
        class Broken(ObservationDiscovery):
            def discover(self, *args):
                r = super().discover(*args)
                c = r.candidates[0]
                return replace(r, candidates=(replace(c, values=tuple(not v for v in c.values)),))
        r = engine(Broken()).expand(history(), 'allowed')
        self.assertFalse(r.expanded); self.assertIn('projection_error', [why for _, why in r.rejected])

    def test_35_forged_conflict_score(self):
        class Broken(ObservationDiscovery):
            def discover(self, *args):
                r = super().discover(*args)
                return replace(r, candidates=(replace(r.candidates[0], conflicting_pairs_before=99),))
        r = engine(Broken()).expand(history(), 'allowed')
        self.assertFalse(r.expanded); self.assertIn('conflict_score_mismatch', [why for _, why in r.rejected])

    def test_36_baseline_mismatch(self):
        class Broken(ObservationDiscovery):
            def discover(self, *args): return replace(super().discover(*args), baseline_conflicts=())
        self.assertEqual(engine(Broken()).expand(history(), 'allowed').reason, 'baseline_mismatch')


if __name__ == '__main__':
    print('===== DELTACORE V3.7 REPRESENTATION EXPANSION VALIDATION =====', flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print('\n===== FINAL VALIDATION SUMMARY =====')
    for key, value in [('TOTAL_TESTS', result.testsRun), ('FAILURES', len(result.failures)), ('ERRORS', len(result.errors)), ('SKIPPED', len(result.skipped))]: print(f'{key}: {value}')
    ok = result.wasSuccessful() and not result.skipped
    print('V3.7 REPRESENTATION EXPANSION:', 'PASSED' if ok else 'FAILED')
    sys.exit(0 if ok else 1)
