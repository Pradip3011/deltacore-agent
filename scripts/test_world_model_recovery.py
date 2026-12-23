"""Offline V3.7.1 integration tests; never opens the production database."""
import asyncio
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.world_model.model_registry import ModelRegistry, ModelRegistryError
from app.world_model.loop import PredictionErrorController
from app.envs.mock_grid_env import MockGridEnv

# Full mock-grid transition contract, including the step counter.
LEARNED = '''def predict_next_state(state, action):
    dx, dy = 0, 0
    if action == "UP":
        dy = -1
    elif action == "DOWN":
        dy = 1
    elif action == "LEFT":
        dx = -1
    elif action == "RIGHT":
        dx = 1
    x, y = state["x"] + dx, state["y"] + dy
    if x < 0 or y < 0 or x >= state["width"] or y >= state["height"] or [x, y] in state["walls"]:
        x, y = state["x"], state["y"]
    return {**state, "x": x, "y": y, "steps": state["steps"] + 1}

def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
'''

class OfflinePatcher:
    calls = 0
    async def propose_patch(self, *args, **kwargs):
        self.calls += 1
        return LEARNED

class Guard:
    def check_and_record_state(self, *args, **kwargs):
        pass

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.url = 'sqlite:///' + str(self.root / 'test.db')
        self.open_db()
        self.patcher = OfflinePatcher()

    def open_db(self):
        self.db = DeltaCoreDB(self.url)
        self.addCleanup(self.db.close)
        self.reg = ModelRegistry(self.db, env_id='test', contract='mock-grid-v1')
        self.store = SQLiteTransitionStore(self.db, env_id='test')

    def controller(self, **kwargs):
        return PredictionErrorController(env=MockGridEnv(), patcher=self.patcher,
            guardrails=Guard(), models_dir=self.root / 'models',
            transition_store=self.store, model_registry=self.reg,
            mdl_refactor_interval=0, sandbox_timeout_sec=10, **kwargs)

    def learn(self):
        c = self.controller()
        result = asyncio.run(c.step_and_learn('UP'))
        self.assertTrue(result.patched)
        self.assertEqual(c.model_version, 2)
        self.assertEqual(self.patcher.calls, 1)
        return c

    def reopen(self):
        self.db.close()
        self.open_db()
        return self.controller()

    def evidence(self, action='UP'):
        env = MockGridEnv()
        state = env.get_state()
        self.store.log_transition(state, action, env.step(action))

    def legacy(self, source=LEARNED):
        path = self.root / 'legacy.py'
        raw = source.encode('utf-8')
        path.write_bytes(raw)
        return dict(legacy_model_path=path, legacy_model_version=2,
                    legacy_model_sha256=hashlib.sha256(raw).hexdigest())

    def test_bootstrap(self):
        c = self.controller()
        self.assertEqual(c.model_version, 1)
        self.assertEqual(self.reg.load().version, 1)
        self.assertEqual(self.reg.snapshot().count, 0)

    def test_learning_and_reopen(self):
        c = self.learn()
        before = self.reg.load()
        history = self.reg.snapshot()
        restored = self.reopen()
        self.assertEqual(restored.model_version, 2)
        self.assertEqual(restored.model_code, c.model_code)
        self.assertEqual(self.reg.load(), before)
        self.assertEqual(self.reg.snapshot(), history)
        self.assertEqual(restored.recovery_diagnostics['verified_transitions'], 1)
        self.assertEqual(self.patcher.calls, 1)
        result = asyncio.run(restored.step_and_learn('LEFT'))
        self.assertTrue(result.prediction_matched)
        self.assertEqual(self.patcher.calls, 1)
        self.assertEqual(self.reg.snapshot().count, 2)

    def test_extended_history_replay(self):
        c = self.learn()
        self.assertTrue(asyncio.run(c.step_and_learn('RIGHT')).prediction_matched)
        restored = self.reopen()
        self.assertEqual(restored.recovery_diagnostics['verified_transitions'], 2)

    def test_missing_artifact_rebuilt(self):
        c = self.learn()
        c.model_path.unlink()
        restored = self.reopen()
        self.assertEqual(restored.model_path.read_bytes(), LEARNED.encode())

    def test_corrupt_artifact_rebuilt(self):
        c = self.learn()
        c.model_path.write_text('invalid source')
        self.assertEqual(self.reopen().model_path.read_bytes(), LEARNED.encode())

    def test_unregistered_history_blocks_bootstrap(self):
        self.evidence()
        with self.assertRaises(ModelRegistryError):
            self.controller()
        self.assertIsNone(self.reg.load())

    def test_explicit_legacy_adoption(self):
        self.evidence()
        c = self.controller(**self.legacy(LEARNED.replace('\n', '\r\n')))
        self.assertEqual(c.model_version, 2)
        self.assertEqual(c.recovery_diagnostics['mode'], 'legacy_adopted')
        self.assertEqual(self.reopen().model_path.read_bytes(), LEARNED.replace('\n', '\r\n').encode())
        self.assertEqual(self.patcher.calls, 0)

    def test_wrong_legacy_hash(self):
        self.evidence()
        args = self.legacy()
        args['legacy_model_sha256'] = '0' * 64
        with self.assertRaises(ModelRegistryError):
            self.controller(**args)
        self.assertIsNone(self.reg.load())

    def test_bad_legacy_replay(self):
        self.evidence()
        with self.assertRaises(ModelRegistryError):
            self.controller(**self.legacy('def predict_next_state(state, action):\n    return state\n'))
        self.assertIsNone(self.reg.load())

    def test_existing_registry_rejects_adoption(self):
        self.learn()
        with self.assertRaises(ModelRegistryError):
            self.controller(**self.legacy())

    def test_committed_evidence_mutation(self):
        self.learn()
        with self.db.connection() as conn:
            conn.execute("UPDATE state_transitions SET action='LEFT' WHERE env_id='test'")
        with self.assertRaises(ModelRegistryError):
            self.reopen()

    def test_unexplained_new_evidence_blocks_recovery(self):
        self.learn()
        env = MockGridEnv()
        state = env.get_state()
        self.store.log_transition(state, 'RIGHT', state)
        with self.assertRaises(ModelRegistryError):
            self.reopen()

    def test_file_failure_after_activation(self):
        c = self.controller()
        with patch.object(c, '_write_version', side_effect=OSError('injected artifact failure')):
            with self.assertRaises(OSError):
                asyncio.run(c.step_and_learn('UP'))
        self.assertEqual(self.reg.load().version, 2)
        with self.assertRaises(ModelRegistryError):
            asyncio.run(c.step_and_learn('LEFT'))
        self.assertEqual(self.reopen().model_version, 2)

    def test_environment_mismatch(self):
        self.store = SQLiteTransitionStore(self.db, env_id='other')
        with self.assertRaises(ModelRegistryError):
            self.controller()

if __name__ == '__main__':
    unittest.main(verbosity=2)
