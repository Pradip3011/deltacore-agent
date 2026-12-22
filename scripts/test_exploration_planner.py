"""DeltaCore V3.6.1: controlled multi-step exploration regression suite."""
from __future__ import annotations

import copy
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.world_model.exploration_planner import (
    ExplorationPlanner, AutonomousExplorer,
)
from app.world_model.hypothesis_pool import HypothesisPool, Disagreement


class Environment:
    def __init__(self):
        self.state = {'x': 0, 'decision': False}
        self.executions = []
        self.resets = 0

    def get_state(self):
        return copy.deepcopy(self.state)

    def actions_for_state(self, state):
        return ['MOVE', 'CHECK'] if state['x'] < 2 else ['CHECK']

    def valid_actions(self):
        return self.actions_for_state(self.state)

    def step(self, action):
        if action not in self.valid_actions():
            raise ValueError('Unavailable action')
        self.executions.append(action)
        if action == 'MOVE':
            self.state['x'] += 1
        elif action == 'CHECK':
            self.state['decision'] = self.state['x'] > 1
        return self.get_state()

    def reset(self):
        self.resets += 1
        raise AssertionError('Unexpected reset')


def model(threshold):
    return (
        'def predict_next_state(state, action):\n'
        "    return {**state, 'x': state['x'] + 1 if action == 'MOVE' "
        "else state['x'], 'decision': state['x'] > "
        f"{threshold} if action == 'CHECK' else state['decision']" + '}\n\n'
        'def is_goal_reached(state):\n'
        "    return state['decision']\n"
    )


def history_fixture():
    return [
        {'state': {'x': 0, 'decision': False}, 'action': 'CHECK',
         'next_state': {'x': 0, 'decision': False}},
        {'state': {'x': 3, 'decision': False}, 'action': 'CHECK',
         'next_state': {'x': 3, 'decision': True}},
    ]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        self.history = history_fixture()
        self.pool = HypothesisPool(max_hypotheses=8, max_seconds=30)
        result = self.pool.update([model(1), model(2)], copy.deepcopy(self.history))
        self.assertEqual(result.reason, 'complete')
        self.assertFalse(result.unresolved)
        self.assertEqual(len(self.pool.hypotheses), 2)

    def planner(self, **kwargs):
        options = dict(actions_for_state=self.env.actions_for_state,
                       authorize=lambda p: True, max_depth=5,
                       max_nodes=32, max_cost=10, max_seconds=60)
        options.update(kwargs)
        return ExplorationPlanner(self.pool, **options)

    def execute(self, proposal, *, timeout_sec):
        self.assertGreater(timeout_sec, 0)
        self.assertEqual(proposal.state, self.env.get_state())
        return self.env.step(proposal.action)

    def explorer(self, planner=None, **kwargs):
        options = dict(get_state=self.env.get_state,
                       valid_actions=self.env.valid_actions,
                       execute=self.execute, authorize=lambda p: True,
                       max_steps=5, max_cost=5, max_seconds=120)
        options.update(kwargs)
        return AutonomousExplorer(planner or self.planner(), **options)

    def assert_no_execution(self):
        self.assertEqual(self.env.executions, [])
        self.assertEqual(self.env.resets, 0)

    def assert_no_plan(self, plan, reason):
        self.assertEqual(plan.reason, reason)
        self.assertFalse(plan.found)
        self.assertEqual(plan.steps, ())
        self.assertEqual(plan.total_cost, 0)
        self.assert_no_execution()


class PlanningTests(Fixture):
    def test_01_multistep_path(self):
        plan = self.planner().plan(self.env.get_state())
        self.assertTrue(plan.found)
        self.assertEqual([s.proposal.action for s in plan.steps], ['MOVE', 'MOVE', 'CHECK'])
        self.assertEqual([s.informative for s in plan.steps], [False, False, True])
        self.assertEqual(plan.total_cost, 3)
        self.assertEqual(plan.steps[0].predicted_state['x'], 1)
        self.assertEqual(plan.steps[1].predicted_state['x'], 2)
        self.assertIsNone(plan.steps[2].predicted_state)

    def test_02_planning_is_advisory(self):
        before = self.env.get_state()
        ids = tuple(h.fingerprint for h in self.pool.hypotheses)
        self.planner().plan(before)
        self.assertEqual(self.env.get_state(), before)
        self.assertEqual(tuple(h.fingerprint for h in self.pool.hypotheses), ids)
        self.assert_no_execution()

    def test_03_deterministic_plan(self):
        planner = self.planner()
        a = planner.plan(self.env.get_state())
        b = planner.plan(self.env.get_state())
        self.assertTrue(a.found and b.found)
        self.assertEqual(a.steps, b.steps)

    def test_04_immediate_information(self):
        self.env.state['x'] = 2
        plan = self.planner().plan(self.env.get_state())
        self.assertTrue(plan.found)
        self.assertEqual(len(plan.steps), 1)
        self.assertTrue(plan.steps[0].informative)

    def test_05_noop_cycle(self):
        plan = self.planner(actions_for_state=lambda s: ['CHECK']).plan(self.env.get_state())
        self.assert_no_plan(plan, 'no_informative_path')
        self.assertEqual(plan.explored_nodes, 1)

    def test_06_duplicate_actions(self):
        plan = self.planner(actions_for_state=lambda s: self.env.actions_for_state(s)*2).plan(self.env.get_state())
        self.assertTrue(plan.found)
        self.assertEqual(plan.evaluated_actions, 5)

    def test_07_state_key_order(self):
        self.assertEqual(ExplorationPlanner.state_key({'a': 1, 'b': 2}),
                         ExplorationPlanner.state_key({'b': 2, 'a': 1}))

    def test_08_cost_aware_path(self):
        # Inject a deterministic prediction graph to isolate search policy.
        ids = tuple(h.fingerprint for h in self.pool.hypotheses)
        def actions(s):
            return {0: ['DIRECT', 'MOVE'], 1: ['MOVE'], 2: ['CHECK']}[s['x']]
        def predict(s, a):
            if a == 'CHECK':
                return Disagreement(((ids[0],), (ids[1],)), (),
                                    ({'x': 2, 'decision': True}, {'x': 2, 'decision': False}))
            target = 2 if a == 'DIRECT' else s['x'] + 1
            return Disagreement((ids,), (), ({'x': target, 'decision': False},))
        with patch.object(self.pool, 'disagreement', side_effect=predict):
            plan = self.planner(actions_for_state=actions,
                                action_cost=lambda s,a: 5 if a == 'DIRECT' else 1).plan(self.env.get_state())
        self.assertTrue(plan.found)
        self.assertEqual([s.proposal.action for s in plan.steps], ['MOVE','MOVE','CHECK'])
        self.assertEqual(plan.total_cost, 3)

    def test_09_nontrivial_cycle(self):
        ids = tuple(h.fingerprint for h in self.pool.hypotheses)
        def predict(s, a):
            return Disagreement((ids,), (), ({'x': 1-s['x'], 'decision': False},))
        with patch.object(self.pool, 'disagreement', side_effect=predict):
            plan = self.planner(actions_for_state=lambda s: ['TOGGLE']).plan(self.env.get_state())
        self.assert_no_plan(plan, 'no_informative_path')
        self.assertEqual(plan.explored_nodes, 2)


class GovernanceTests(Fixture):
    def test_10_depth_budget(self):
        self.assert_no_plan(self.planner(max_depth=2).plan(self.env.get_state()), 'depth_budget')

    def test_11_node_budget(self):
        self.assert_no_plan(self.planner(max_nodes=1).plan(self.env.get_state()), 'node_budget')

    def test_12_evaluation_budget(self):
        self.assert_no_plan(self.planner(max_evaluations=1).plan(self.env.get_state()), 'evaluation_budget')

    def test_13_cost_budget(self):
        self.assert_no_plan(self.planner(max_cost=2).plan(self.env.get_state()), 'cost_budget')

    def test_14_time_budget(self):
        def slow(s):
            time.sleep(.03)
            return ['MOVE']
        self.assert_no_plan(self.planner(actions_for_state=slow, max_seconds=.01).plan(self.env.get_state()), 'time_budget')

    def test_15_denied_before_prediction(self):
        with patch.object(self.pool, 'disagreement') as predict:
            plan = self.planner(authorize=lambda p: False).plan(self.env.get_state())
            predict.assert_not_called()
        self.assert_no_plan(plan, 'no_informative_path')

    def test_16_truthy_permission_denied(self):
        self.assert_no_plan(self.planner(authorize=lambda p: 1).plan(self.env.get_state()), 'no_informative_path')

    def test_17_invalid_adapter(self):
        self.assert_no_plan(self.planner(actions_for_state=lambda s: ('MOVE',)).plan(self.env.get_state()), 'action_adapter_error')

    def test_18_action_overflow(self):
        self.assert_no_plan(self.planner(max_actions=1).plan(self.env.get_state()), 'action_adapter_error')

    def test_19_invalid_cost(self):
        self.assert_no_plan(self.planner(action_cost=lambda s,a: float('nan')).plan(self.env.get_state()), 'no_informative_path')

    def test_20_incomplete_prediction(self):
        ids = tuple(h.fingerprint for h in self.pool.hypotheses)
        with patch.object(self.pool, 'disagreement', return_value=Disagreement((), ids, ())):
            plan = self.planner().plan(self.env.get_state())
        self.assert_no_plan(plan, 'prediction_incomplete')

    def test_21_invalid_state(self):
        self.assert_no_plan(self.planner().plan({'x': float('nan')}), 'invalid_state')

    def test_22_invalid_configuration(self):
        for options in ({'max_depth':0}, {'max_nodes':0}, {'max_actions':129},
                        {'max_evaluations':0}, {'max_cost':0}, {'max_seconds':301}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.planner(**options)


class ExecutionTests(Fixture):
    def test_23_autonomous_learning(self):
        before = copy.deepcopy(self.history)
        result = self.explorer().run(self.history)
        self.assertEqual(result.reason, 'single_survivor')
        self.assertEqual(result.navigation_actions, 2)
        self.assertEqual(result.informative_actions, 1)
        self.assertEqual(result.attempted, 3)
        self.assertEqual(result.replans, 3)
        self.assertEqual(result.reserved_cost, 3)
        self.assertEqual(len(result.hypothesis_ids), 1)
        self.assertEqual(self.env.executions, ['MOVE','MOVE','CHECK'])
        self.assertEqual(self.env.resets, 0)
        self.assertEqual(list(result.history[:2]), before)
        self.assertEqual(self.history, before)
        self.assertEqual(list(result.history[2:]), [
            {'state': {'x':0,'decision':False}, 'action':'MOVE', 'next_state':{'x':1,'decision':False}},
            {'state': {'x':1,'decision':False}, 'action':'MOVE', 'next_state':{'x':2,'decision':False}},
            {'state': {'x':2,'decision':False}, 'action':'CHECK', 'next_state':{'x':2,'decision':True}},
        ])
        self.assertIsNone(result.uncertain_experiment)
        print('\n[PASS] Autonomous MOVE -> MOVE -> CHECK; hypotheses 2 -> 1; actual evidence preserved')

    def test_24_execution_denied(self):
        result = self.explorer(authorize=lambda p: False).run(self.history)
        self.assertEqual(result.reason, 'execution_denied')
        self.assertEqual(result.attempted, 0)
        self.assert_no_execution()

    def test_25_stale_state(self):
        def mutate(p):
            self.env.state['x'] = 1
            return True
        result = self.explorer(authorize=mutate).run(self.history)
        self.assertEqual(result.reason, 'stale_plan')
        self.assertEqual(result.attempted, 0)
        self.assert_no_execution()

    def test_26_unavailable_action(self):
        result = self.explorer(valid_actions=lambda: ['CHECK']).run(self.history)
        self.assertEqual(result.reason, 'action_unavailable')
        self.assert_no_execution()

    def test_27_uncertain_execution_no_retry(self):
        calls = []
        def broken(p, *, timeout_sec):
            calls.append(p.experiment_id)
            self.env.step(p.action)
            raise RuntimeError('Lost acknowledgement')
        result = self.explorer(execute=broken).run(self.history)
        self.assertEqual(result.reason, 'execution_uncertain')
        self.assertEqual(result.attempted, 1)
        self.assertEqual(result.reserved_cost, 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.uncertain_experiment, calls[0])
        self.assertEqual(len(result.history), 2)

    def test_28_unexpected_observation(self):
        def unexpected(p, *, timeout_sec):
            self.env.executions.append(p.action)
            self.env.state['x'] = 3
            return self.env.get_state()
        result = self.explorer(execute=unexpected).run(self.history)
        self.assertEqual(result.reason, 'no_survivors')
        self.assertEqual(result.attempted, 1)
        self.assertEqual(result.history[-1]['next_state']['x'], 3)
        self.assertEqual(len(result.hypothesis_ids), 0)

    def test_29_insufficient_step_budget(self):
        result = self.explorer(max_steps=2).run(self.history)
        self.assertEqual(result.reason, 'depth_budget')
        self.assert_no_execution()

    def test_30_insufficient_cost_budget(self):
        result = self.explorer(max_cost=2).run(self.history)
        self.assertEqual(result.reason, 'cost_budget')
        self.assert_no_execution()

    def test_31_history_budget(self):
        result = self.explorer(max_history=2).run(self.history)
        self.assertEqual(result.reason, 'history_budget')
        self.assert_no_execution()

    def test_32_single_use(self):
        explorer = self.explorer(authorize=lambda p: False)
        explorer.run(self.history)
        with self.assertRaises(RuntimeError):
            explorer.run(self.history)
        self.assert_no_execution()

    def test_33_live_state_mismatch_after_execution(self):
        def mismatch(p, *, timeout_sec):
            observed = self.env.step(p.action)
            self.env.state['x'] = 2
            return observed
        result = self.explorer(execute=mismatch).run(self.history)
        self.assertEqual(result.reason, 'environment_changed_after_execution')
        self.assertEqual(result.attempted, 1)
        self.assertEqual(result.history[-1]['next_state']['x'], 1)

    def test_34_verification_failure_preserves_observation(self):
        original = self.pool.update
        calls = 0
        def update(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('Verifier unavailable')
            return original(*args, **kwargs)
        with patch.object(self.pool, 'update', side_effect=update):
            result = self.explorer().run(self.history)
        self.assertEqual(result.reason, 'verification_error')
        self.assertEqual(result.attempted, 1)
        self.assertEqual(result.history[-1]['next_state'], self.env.get_state())

    def test_35_no_informative_path(self):
        result = self.explorer(self.planner(actions_for_state=lambda s: ['CHECK'])).run(self.history)
        self.assertEqual(result.reason, 'no_informative_path')
        self.assert_no_execution()


if __name__ == '__main__':
    print('===== DELTACORE V3.6.1 EXPLORATION VALIDATION =====', flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print('\n===== FINAL VALIDATION SUMMARY =====')
    print('TOTAL_TESTS:', result.testsRun)
    print('FAILURES:', len(result.failures))
    print('ERRORS:', len(result.errors))
    print('SKIPPED:', len(result.skipped))
    passed = result.wasSuccessful() and not result.skipped
    print('V3.6.1 EXPLORATION:', 'PASSED' if passed else 'FAILED')
    sys.exit(0 if passed else 1)
