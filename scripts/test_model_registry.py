"""V3.7.1 registry tests. Run from repository root; uses temporary databases only."""
from pathlib import Path
import sys
import tempfile
import unittest
import json
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.world_model.model_registry import ModelRegistry, ModelRegistryError

SOURCE = 'def predict(state, action):\n    return state\n'
LEARNED = 'def predict(state, action):\n    return {**state, "x": 1}\n'

class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.url = 'sqlite:///' + str(Path(self.tmp.name) / 'registry.db')
        self.db = DeltaCoreDB(self.url)
        self.addCleanup(self.db.close)
        self.reg = ModelRegistry(self.db, env_id='test-a', contract='grid-v1')
        self.store = SQLiteTransitionStore(self.db, env_id='test-a')

    def evidence(self):
        self.store.log_transition({'x': 0}, 'RIGHT', {'x': 1})

    def activate(self, version=1, source=SOURCE, expected=None, **kwargs):
        kwargs.setdefault('verified_snapshot', self.reg.snapshot())
        kwargs.setdefault('verified_source_hash', hashlib.sha256(source.encode()).hexdigest())
        return self.reg.activate(version=version, source=source, expected_version=expected, **kwargs)

    def seed(self):
        self.activate()
        self.evidence()
        return self.activate(2, LEARNED, 1)

    def sql(self, query, params=()):
        with self.db.connection() as conn:
            conn.execute(query, params)

    def test_empty(self):
        self.assertIsNone(self.reg.load())
        self.assertEqual(self.reg.snapshot().count, 0)

    def test_initial(self):
        self.assertEqual(self.activate(), self.reg.load())

    def test_progression(self):
        self.assertEqual(self.seed().version, 2)
        self.assertEqual(self.reg.load().source, LEARNED)

    def test_restart(self):
        record = self.seed()
        self.db.close()
        db = DeltaCoreDB(self.url)
        self.addCleanup(db.close)
        reg = ModelRegistry(db, env_id='test-a', contract='grid-v1')
        self.assertEqual(reg.load(), record)
        self.assertEqual(reg.snapshot().digest, record.evidence_digest)

    def test_isolation(self):
        self.seed()
        other = ModelRegistry(self.db, env_id='test-b', contract='grid-v1')
        self.assertIsNone(other.load())
        self.assertEqual(other.snapshot().count, 0)
        other.activate(version=1, source=SOURCE, expected_version=None,
                       verified_snapshot=other.snapshot(), verified_source_hash=other.source_hash(SOURCE))
        self.assertEqual(self.reg.load().version, 2)

    def test_contract_mismatch(self):
        self.seed()
        with self.assertRaises(ModelRegistryError):
            ModelRegistry(self.db, env_id='test-a', contract='other').load()

    def test_source_corruption(self):
        self.seed()
        self.sql('UPDATE ewm_models_v371 SET source=? WHERE env_id=? AND version=2', (SOURCE,'test-a'))
        with self.assertRaises(ModelRegistryError): self.reg.load()

    def test_missing_pointer(self):
        self.seed()
        self.sql('DELETE FROM ewm_active_v371 WHERE env_id=?', ('test-a',))
        with self.assertRaises(ModelRegistryError): self.reg.load()

    def test_dangling_pointer(self):
        self.seed()
        self.sql('UPDATE ewm_active_v371 SET version=99 WHERE env_id=?', ('test-a',))
        with self.assertRaises(ModelRegistryError): self.reg.load()

    def test_wrong_source_hash(self):
        with self.assertRaises(ModelRegistryError): self.activate(verified_source_hash='0'*64)
        self.assertIsNone(self.reg.load())

    def test_stale_evidence(self):
        self.activate()
        snap = self.reg.snapshot()
        self.evidence()
        with self.assertRaises(ModelRegistryError): self.activate(2, LEARNED, 1, verified_snapshot=snap)
        self.assertEqual(self.reg.load().version, 1)

    def test_stale_version(self):
        self.seed()
        with self.assertRaises(ModelRegistryError): self.activate(3, LEARNED, 1)
        self.assertEqual(self.reg.load().version, 2)

    def test_skip_version(self):
        self.activate(); self.evidence()
        with self.assertRaises(ModelRegistryError): self.activate(3, LEARNED, 1)

    def test_no_evidence_update(self):
        self.activate()
        with self.assertRaises(ModelRegistryError): self.activate(2, LEARNED, 1)

    def test_legacy_requires_explicit_adoption(self):
        self.evidence()
        with self.assertRaises(ModelRegistryError): self.activate(2, LEARNED)
        self.assertIsNone(self.reg.load())
        self.assertEqual(self.activate(2, LEARNED, legacy=True).version, 2)

    def test_legacy_empty_rejected(self):
        with self.assertRaises(ModelRegistryError): self.activate(2, LEARNED, legacy=True)

    def test_legacy_existing_rejected(self):
        self.seed()
        with self.assertRaises(ModelRegistryError): self.activate(3, LEARNED, 2, legacy=True)

    def test_invalid_json(self):
        self.evidence()
        self.sql('UPDATE state_transitions SET state_json=? WHERE env_id=?', ('{','test-a'))
        with self.assertRaises(ModelRegistryError): self.reg.snapshot()

    def test_gap(self):
        self.evidence()
        self.sql('UPDATE state_transitions SET step_index=5 WHERE env_id=?', ('test-a',))
        with self.assertRaises(ModelRegistryError): self.reg.snapshot()

    def test_evidence_mutation(self):
        self.activate(); self.evidence()
        snap = self.reg.snapshot()
        self.sql('UPDATE state_transitions SET next_state_json=? WHERE env_id=?', (json.dumps({'x':2}),'test-a'))
        with self.assertRaises(ModelRegistryError): self.activate(2, LEARNED, 1, verified_snapshot=snap)

    def test_atomic_rollback(self):
        self.activate(); self.evidence()
        self.sql("CREATE TRIGGER reject_activation BEFORE UPDATE ON ewm_active_v371 BEGIN SELECT RAISE(ABORT,'injected failure'); END")
        import sqlite3
        with self.assertRaises(sqlite3.DatabaseError): self.activate(2, LEARNED, 1)
        self.assertEqual(self.reg.load().version, 1)
        with self.db.connection() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM ewm_models_v371').fetchone()[0], 1)

    def test_invalid_version(self):
        for version in (0, -1, True, 1.5):
            with self.subTest(version=version), self.assertRaises(ValueError): self.activate(version)

    def test_empty_source(self):
        with self.assertRaises(ValueError): self.activate(source=' ')

    def test_oversized_source(self):
        with self.assertRaises(ValueError): self.activate(source='x'*(1024*1024+1))

    def test_invalid_identity(self):
        with self.assertRaises(ValueError): ModelRegistry(self.db, env_id='', contract='grid-v1')
        with self.assertRaises(ValueError): ModelRegistry(self.db, env_id='test-a', contract='')

if __name__ == '__main__':
    unittest.main(verbosity=2)
