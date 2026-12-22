"""DeltaCore V3.6.2 controlled autonomous recovery validation."""
from __future__ import annotations
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.exploration_planner import ExplorationPlanner, AutonomousExplorer
from app.world_model.hypothesis_recovery import HypothesisRecovery
from app.world_model.hypothesis_pool import HypothesisPool
from app.world_model.verifier import verify_model_code

DOMAIN = {'ready': 'bool', 'override': 'bool', 'decision': 'bool', 'load': 'integer'}


def model(expr):
    return (
        'def predict_next_state(state, action):\n'
        "    return {**state, 'ready': True if action == 'MOVE' else state['ready'], "
        "'override': False if action == 'MOVE' else state['override'], "
        "'decision': " + expr + '}\n\n'
        "def is_goal_reached(state):\n    return state['decision']\n"
    )


def state(ready, override, load=0, decision=False):
    return dict(ready=ready, override=override, load=load, decision=decision)


def transition(s, action):
    n = {**s, 'decision': s['ready'] or s['override']}
    if action == 'MOVE':
        n.update(ready=True, override=False)
    return {'state': copy.deepcopy(s), 'action': action, 'next_state': n}


def history_fixture():
    return [transition(state(False, False), 'CHECK'),
            transition(state(True, True, 1), 'CHECK')]


class Environment:
    def __init__(self):
        self.state = state(False, True, 2)
        self.executions = []

    def get_state(self):
        return copy.deepcopy(self.state)

    def actions_for_state(self, s):
        return ['MOVE'] if not s['ready'] else ['CHECK']

    def valid_actions(self):
        return self.actions_for_state(self.state)

    def execute(self, proposal, *, timeout_sec):
        assert timeout_sec > 0
        assert proposal.state == self.state
        assert proposal.action in self.valid_actions()
        self.executions.append(proposal.action)
        self.state = transition(self.state, proposal.action)['next_state']
        return self.get_state()


def fixture(**recovery_options):
    pool = HypothesisPool(max_hypotheses=8, max_seconds=30, semantic_domain=DOMAIN)
    history = history_fixture()
    codes = [model("state['ready']"), model("state['ready'] and state['override']")]
    update = pool.update(codes, copy.deepcopy(history))
    assert update.reason == 'complete' and not update.unresolved
    assert len(pool.hypotheses) == 2
    env = Environment()
    planner = ExplorationPlanner(pool, actions_for_state=env.actions_for_state,
                                 authorize=lambda p: True, max_seconds=60)
    recovery = HypothesisRecovery(pool, **recovery_options)
    return pool, history, env, planner, recovery


def runner(env, planner, recovery, **options):
    config = dict(get_state=env.get_state, valid_actions=env.valid_actions,
                  execute=env.execute, authorize=lambda p: True,
                  max_steps=5, max_cost=5, max_seconds=180, recovery=recovery)
    config.update(options)
    return AutonomousExplorer(planner, **config)


def exhaust(pool, history):
    codes = tuple(h.code for h in pool.hypotheses)
    history.append(transition(state(False, True, 2), 'MOVE'))
    update = pool.update([], copy.deepcopy(history))
    assert update.reason == 'complete' and not update.unresolved
    assert not pool.hypotheses and len(update.rejected) == 2
    return codes, update


class IntegrationTests(unittest.TestCase):
    def test_01_real_recovery_and_resumption(self):
        pool, history, env, planner, recovery = fixture()
        frozen = copy.deepcopy(history)
        plan = planner.plan(env.get_state())
        self.assertTrue(plan.found)
        self.assertEqual([s.proposal.action for s in plan.steps], ['MOVE', 'CHECK'])
        self.assertFalse(env.executions)
        result = runner(env, planner, recovery).run(history)
        print('\nRecovery integration:', result.reason, env.executions,
              'survivors:', len(result.hypothesis_ids))
        self.assertTrue(result.recovery_results, result)
        self.assertTrue(result.recovery_results[0].recovered)
        self.assertGreaterEqual(len(env.executions), 2, result)
        self.assertEqual(env.executions[:2], ['MOVE', 'CHECK'])
        self.assertEqual(result.history[:2], tuple(frozen))
        self.assertEqual(history, frozen)
        self.assertEqual(result.history[2], transition(state(False, True, 2), 'MOVE'))
        self.assertEqual(len(result.history), 2 + len(env.executions))
        self.assertEqual(result.attempted, len(env.executions))
        self.assertEqual(result.reserved_cost, float(result.attempted))
        self.assertLessEqual(result.attempted, 5)
        self.assertIsNone(result.uncertain_experiment)
        self.assertTrue(pool.hypotheses)
        for h in pool.hypotheses:
            v = verify_model_code(h.code, list(result.history), timeout_sec=15)
            self.assertTrue(v.passed and not v.timed_out)
            self.assertEqual(v.passed_count, len(result.history))
            self.assertEqual(v.total_count, len(result.history))
        print('[PASS] Real synthesis, automatic resumption, actual evidence and cumulative budgets')

    def test_02_disabled_recovery(self):
        pool, history, env, planner, recovery = fixture()
        result = runner(env, planner, None).run(history)
        self.assertEqual(result.reason, 'no_survivors')
        self.assertEqual(env.executions, ['MOVE'])
        self.assertFalse(result.recovery_results)

    def test_03_step_budget(self):
        pool, history, env, planner, recovery = fixture()
        result = runner(env, planner, recovery, max_steps=1).run(history)
        self.assertEqual(result.reason, 'depth_budget')
        self.assertFalse(env.executions)
        self.assertEqual(recovery.attempts, 0)

    def test_04_history_budget_after_action(self):
        pool, history, env, planner, recovery = fixture()
        result = runner(env, planner, recovery, max_history=3).run(history)
        self.assertEqual(result.reason, 'history_budget')
        self.assertEqual(env.executions, ['MOVE'])
        self.assertEqual(len(result.history), 3)
        self.assertEqual(recovery.attempts, 0)

    def test_05_uncertain_execution(self):
        pool, history, env, planner, recovery = fixture()
        def lost_ack(p, *, timeout_sec):
            env.execute(p, timeout_sec=timeout_sec)
            raise RuntimeError('lost acknowledgement')
        result = runner(env, planner, recovery, execute=lost_ack).run(history)
        self.assertEqual(result.reason, 'execution_uncertain')
        self.assertIsNotNone(result.uncertain_experiment)
        self.assertEqual(env.executions, ['MOVE'])
        self.assertEqual(len(result.history), 2)
        self.assertEqual(recovery.attempts, 0)

    def test_06_denied_execution(self):
        pool, history, env, planner, recovery = fixture()
        result = runner(env, planner, recovery, authorize=lambda p: False).run(history)
        self.assertEqual(result.reason, 'execution_denied')
        self.assertFalse(env.executions)
        self.assertEqual(recovery.attempts, 0)

    def test_07_recovery_deadline(self):
        pool, history, env, planner, recovery = fixture(max_seconds=0.001)
        result = runner(env, planner, recovery).run(history)
        self.assertEqual(result.reason, 'recovery_time_budget')
        self.assertEqual(env.executions, ['MOVE'])
        self.assertEqual(len(result.history), 3)
        self.assertFalse(result.recovery_results[0].recovered)

    def test_08_recovery_exception(self):
        pool, history, env, planner, recovery = fixture()
        with patch.object(recovery, 'recover', side_effect=RuntimeError('fault injection')):
            result = runner(env, planner, recovery).run(history)
        self.assertEqual(result.reason, 'recovery_error')
        self.assertEqual(env.executions, ['MOVE'])
        self.assertEqual(len(result.history), 3)

    def test_09_environment_change_during_recovery(self):
        pool, history, env, planner, recovery = fixture()
        real = recovery.recover
        def changed(*args, **kwargs):
            result = real(*args, **kwargs)
            env.state['load'] += 1
            return result
        with patch.object(recovery, 'recover', side_effect=changed):
            result = runner(env, planner, recovery).run(history)
        self.assertEqual(result.reason, 'environment_changed_during_recovery')
        self.assertEqual(env.executions, ['MOVE'])
        self.assertTrue(result.recovery_results[0].recovered)

    def test_10_initial_exhaustion(self):
        pool, history, env, planner, recovery = fixture()
        history.append(transition(env.get_state(), 'MOVE'))
        env.state = copy.deepcopy(history[-1]['next_state'])
        result = runner(env, planner, recovery).run(history)
        self.assertTrue(result.recovery_results[0].recovered)
        self.assertEqual(result.history[:3], tuple(history))
        self.assertNotIn('MOVE', env.executions)


class RecoveryTests(unittest.TestCase):
    def test_11_nonempty_pool(self):
        pool, history, env, planner, recovery = fixture()
        result = recovery.recover([], history, exhaustion=None)
        self.assertEqual(result.reason, 'pool_not_exhausted')
        self.assertEqual(recovery.attempts, 0)

    def test_12_source_mismatch(self):
        pool, history, env, planner, recovery = fixture()
        codes, update = exhaust(pool, history)
        result = recovery.recover(codes[:1], history, exhaustion=update)
        self.assertEqual(result.reason, 'exhaustion_source_mismatch')
        self.assertFalse(pool.hypotheses)

    def test_13_missing_exhaustion(self):
        pool, history, env, planner, recovery = fixture()
        codes, update = exhaust(pool, history)
        result = recovery.recover(codes, history, exhaustion=None)
        self.assertEqual(result.reason, 'exhaustion_not_confirmed')

    def test_14_contradictory_evidence(self):
        pool, history, env, planner, recovery = fixture(max_attempts=1)
        codes, update = exhaust(pool, history)
        conflicting = copy.deepcopy(history[-1])
        conflicting['next_state']['decision'] = False
        history.append(conflicting)
        frozen = copy.deepcopy(history)
        result = recovery.recover(codes, history, exhaustion=update)
        self.assertFalse(result.recovered)
        self.assertFalse(pool.hypotheses)
        self.assertEqual(history, frozen)
        self.assertLessEqual(result.attempts, 1)

    def test_15_domain_violation(self):
        pool, history, env, planner, recovery = fixture()
        codes, update = exhaust(pool, history)
        history[-1]['state']['load'] = True
        result = recovery.recover(codes, history, exhaustion=update)
        self.assertEqual(result.reason, 'domain_violation')
        self.assertEqual(recovery.attempts, 0)

    def test_16_falsification_replay_gate(self):
        pool, history, env, planner, recovery = fixture()
        codes, update = exhaust(pool, history)
        result = recovery.recover(codes, history[:-1], exhaustion=update)
        self.assertEqual(result.reason, 'exhaustion_replay_incomplete')
        self.assertEqual(recovery.attempts, 0)

    def test_17_candidate_budget(self):
        pool, history, env, planner, recovery = fixture(max_candidates=1, max_attempts=1)
        codes, update = exhaust(pool, history)
        result = recovery.recover(codes, history, exhaustion=update)
        self.assertLessEqual(result.candidates_tested, 1)
        self.assertLessEqual(result.attempts, 1)
        if result.recovered:
            self.assertEqual(len(result.hypothesis_ids), 1)
        else:
            self.assertFalse(pool.hypotheses)

    def test_18_wrong_pool(self):
        pool, history, env, planner, recovery = fixture()
        other = HypothesisRecovery(HypothesisPool(max_hypotheses=8))
        with self.assertRaises((ValueError, TypeError)):
            runner(env, planner, other)


if __name__ == '__main__':
    print('===== DELTACORE V3.6.2 AUTONOMOUS RECOVERY VALIDATION =====', flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print('\n===== FINAL VALIDATION SUMMARY =====')
    print('TOTAL_TESTS:', result.testsRun)
    print('FAILURES:', len(result.failures))
    print('ERRORS:', len(result.errors))
    print('SKIPPED:', len(result.skipped))
    passed = result.wasSuccessful() and not result.skipped
    print('V3.6.2 AUTONOMOUS RECOVERY:', 'PASSED' if passed else 'FAILED')
    sys.exit(0 if passed else 1)
