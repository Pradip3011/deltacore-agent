
"""
=============================================================
DeltaCore V3.6.0 — Experiment Discovery Validation Suite
=============================================================

Validates:
- Autonomous experiment generation
- Deterministic experiment identity
- Environment state preservation
- Authorization and cost governance
- Duplicate and invalid action rejection
- Resource budget enforcement
- Stale environment protection
- Information gain integration
- Autonomous hypothesis elimination

No external APIs, LLM providers or model commits.
=============================================================
"""

from __future__ import annotations

import copy
import sys
import time
import unittest

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

from app.envs.mock_grid_env import MockGridEnv

from app.world_model.experiment_discovery import (
    ExperimentDiscovery,
)

from app.world_model.experiment_planner import (
    ExperimentPlanner,
)

from app.world_model.hypothesis_pool import (
    HypothesisPool,
)

from app.world_model.active_learning import (
    ActiveLearner,
)


# =========================================================
# TEST ENVIRONMENT
# =========================================================


class ControlledEnvironment:

    def __init__(self, actions=None):
        self.state = {
            "x": 1,
            "decision": False,
        }

        self.actions = (
            list(actions)
            if actions is not None
            else ["CHECK", "WAIT"]
        )

        self.execution_count = 0
        self.reset_count = 0

    def get_state(self):
        return copy.deepcopy(self.state)

    def valid_actions(self):
        return copy.deepcopy(self.actions)

    def step(self, action):

        if action not in self.actions:
            raise ValueError("Unsupported action")

        self.execution_count += 1

        if action == "CHECK":
            self.state["decision"] = (
                self.state["x"] > 0
            )

        return self.get_state()

    def reset(self):
        self.reset_count += 1

        raise AssertionError(
            "Discovery must never reset environment"
        )


# =========================================================
# COMPETING WORLD MODELS
# =========================================================


def make_model(expression):

    return (
        "def predict_next_state(state, action):\n"
        "    return {**state, 'decision': "
        f"({expression}) if action == 'CHECK' "
        "else state['decision']}\n\n"
        "def is_goal_reached(state):\n"
        "    return state['decision']\n"
    )


def make_history():

    return [
        {
            "state": {
                "x": -1,
                "decision": False,
            },
            "action": "CHECK",
            "next_state": {
                "x": -1,
                "decision": False,
            },
        },
        {
            "state": {
                "x": 2,
                "decision": False,
            },
            "action": "CHECK",
            "next_state": {
                "x": 2,
                "decision": True,
            },
        },
    ]


def make_pool():

    pool = HypothesisPool(
        max_hypotheses=8,
        max_seconds=30,
    )

    history = make_history()

    candidates = [
        make_model("state['x'] > 0"),
        make_model("state['x'] > 1"),
    ]

    result = pool.update(
        candidates,
        copy.deepcopy(history),
    )

    if result.reason != "complete":
        raise AssertionError(
            f"Pool initialization failed: {result}"
        )

    if result.unresolved:
        raise AssertionError(
            "Unresolved initial hypotheses"
        )

    if len(pool.hypotheses) != 2:
        raise AssertionError(
            "Expected two competing hypotheses"
        )

    return pool, history


# =========================================================
# DISCOVERY CORE TESTS
# =========================================================


class DiscoveryCoreTests(unittest.TestCase):

    def setUp(self):

        self.env = MockGridEnv()

        self.discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
        )

    def test_01_automatic_generation(self):

        result = self.discovery.discover()

        self.assertEqual(
            result.reason,
            "complete",
        )

        self.assertEqual(
            len(result.proposals),
            4,
        )

        self.assertEqual(
            {p.action for p in result.proposals},
            set(self.env.valid_actions()),
        )

    def test_02_deterministic_identity(self):

        first = self.discovery.discover()
        second = self.discovery.discover()

        self.assertEqual(
            [p.experiment_id for p in first.proposals],
            [p.experiment_id for p in second.proposals],
        )

    def test_03_identity_dictionary_order(self):

        first = {"x": 1, "y": 2}
        second = {"y": 2, "x": 1}

        self.assertEqual(
            ExperimentDiscovery.experiment_id(
                first, "CHECK"
            ),
            ExperimentDiscovery.experiment_id(
                second, "CHECK"
            ),
        )

    def test_04_distinct_action_identity(self):

        state = self.env.get_state()

        self.assertNotEqual(
            ExperimentDiscovery.experiment_id(
                state, "LEFT"
            ),
            ExperimentDiscovery.experiment_id(
                state, "RIGHT"
            ),
        )

    def test_05_distinct_state_identity(self):

        first = self.env.get_state()

        second = copy.deepcopy(first)
        second["x"] = 1

        self.assertNotEqual(
            ExperimentDiscovery.experiment_id(
                first, "RIGHT"
            ),
            ExperimentDiscovery.experiment_id(
                second, "RIGHT"
            ),
        )

    def test_06_environment_unchanged(self):

        before = self.env.get_state()

        self.discovery.discover()

        self.assertEqual(
            self.env.get_state(),
            before,
        )

    def test_07_proposal_snapshot_isolation(self):

        result = self.discovery.discover()

        before = self.env.get_state()

        result.proposals[0].state["x"] = 999

        self.assertEqual(
            self.env.get_state(),
            before,
        )

        self.assertEqual(
            result.proposals[1].state,
            before,
        )

    def test_08_duplicate_actions(self):

        env = ControlledEnvironment(
            ["CHECK", "CHECK", "WAIT"]
        )

        discovery = ExperimentDiscovery(
            env,
            authorize=lambda p: True,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "complete",
        )

        self.assertEqual(
            len(result.proposals),
            2,
        )

        self.assertIn(
            ("CHECK", "duplicate_action"),
            result.excluded,
        )

    def test_09_invalid_actions(self):

        env = ControlledEnvironment(
            ["CHECK", "", None, 123, "   "]
        )

        discovery = ExperimentDiscovery(
            env,
            authorize=lambda p: True,
        )

        result = discovery.discover()

        self.assertEqual(
            len(result.proposals),
            1,
        )

        self.assertEqual(
            result.proposals[0].action,
            "CHECK",
        )

        self.assertEqual(
            len(result.excluded),
            4,
        )

    def test_10_empty_actions(self):

        env = ControlledEnvironment([])

        discovery = ExperimentDiscovery(
            env,
            authorize=lambda p: True,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "no_eligible_experiments",
        )

        self.assertEqual(result.proposals, ())

    def test_11_invalid_action_container(self):

        env = ControlledEnvironment()

        env.valid_actions = lambda: (
            "CHECK", "WAIT"
        )

        discovery = ExperimentDiscovery(
            env,
            authorize=lambda p: True,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "invalid_actions",
        )

        self.assertEqual(result.proposals, ())

    def test_12_no_execution_or_reset(self):

        env = ControlledEnvironment()

        discovery = ExperimentDiscovery(
            env,
            authorize=lambda p: True,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "complete",
        )

        self.assertEqual(env.execution_count, 0)
        self.assertEqual(env.reset_count, 0)


# =========================================================
# GOVERNANCE AND RESOURCE TESTS
# =========================================================


class DiscoveryGovernanceTests(unittest.TestCase):

    def setUp(self):
        self.env = ControlledEnvironment()

    def test_13_authorization_filter(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: p.action == "CHECK",
        )

        result = discovery.discover()

        self.assertEqual(
            [p.action for p in result.proposals],
            ["CHECK"],
        )

        self.assertIn(
            ("WAIT", "not_authorized"),
            result.excluded,
        )

    def test_14_all_actions_denied(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: False,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "no_eligible_experiments",
        )

        self.assertEqual(result.proposals, ())

    def test_15_explicit_true_required(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: 1,
        )

        result = discovery.discover()

        self.assertEqual(result.proposals, ())

        self.assertEqual(
            result.reason,
            "no_eligible_experiments",
        )

    def test_16_authorization_exception(self):

        def deny(proposal):
            raise RuntimeError("Permission unavailable")

        discovery = ExperimentDiscovery(
            self.env,
            authorize=deny,
        )

        result = discovery.discover()

        self.assertEqual(result.proposals, ())

        self.assertEqual(
            result.reason,
            "no_eligible_experiments",
        )

    def test_17_cost_limit(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
            action_cost=lambda s, a: (
                1.0 if a == "CHECK" else 5.0
            ),
            max_cost=2.0,
        )

        result = discovery.discover()

        self.assertEqual(
            [p.action for p in result.proposals],
            ["CHECK"],
        )

        self.assertIn(
            ("WAIT", "cost_limit"),
            result.excluded,
        )

    def test_18_invalid_costs(self):

        for cost in [
            0,
            -1,
            True,
            float("nan"),
            float("inf"),
        ]:

            with self.subTest(cost=cost):

                discovery = ExperimentDiscovery(
                    self.env,
                    authorize=lambda p: True,
                    action_cost=lambda s, a: cost,
                )

                result = discovery.discover()

                self.assertEqual(
                    result.proposals,
                    (),
                )

                self.assertEqual(
                    result.reason,
                    "no_eligible_experiments",
                )

    def test_19_cost_callback_exception(self):

        def broken_cost(state, action):
            raise RuntimeError("Cost unavailable")

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
            action_cost=broken_cost,
        )

        result = discovery.discover()

        self.assertEqual(result.proposals, ())

        self.assertIn(
            ("CHECK", "cost_error"),
            result.excluded,
        )

    def test_20_action_budget(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
            max_actions=1,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "action_budget",
        )

        self.assertEqual(result.proposals, ())

    def test_21_time_budget(self):

        def slow_authorization(proposal):
            time.sleep(0.03)
            return True

        discovery = ExperimentDiscovery(
            self.env,
            authorize=slow_authorization,
            max_seconds=0.01,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "time_budget",
        )

        self.assertEqual(result.proposals, ())

    def test_22_invalid_configuration(self):

        for options in [
            {"max_actions": 0},
            {"max_actions": 129},
            {"max_actions": True},
            {"max_seconds": 0},
            {"max_seconds": 61},
            {"max_cost": -1},
        ]:

            with self.subTest(options=options):

                with self.assertRaises(ValueError):

                    ExperimentDiscovery(
                        self.env,
                        authorize=lambda p: True,
                        **options,
                    )

    def test_23_stale_expected_state(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
        )

        stale = self.env.get_state()
        stale["x"] = 999

        result = discovery.discover(
            expected_state=stale
        )

        self.assertEqual(
            result.reason,
            "stale_state",
        )

        self.assertEqual(result.proposals, ())

    def test_24_environment_changes(self):

        def mutate(proposal):
            self.env.state["x"] = 999
            return True

        discovery = ExperimentDiscovery(
            self.env,
            authorize=mutate,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "environment_changed",
        )

        self.assertEqual(result.proposals, ())

    def test_25_actions_change(self):

        def mutate(proposal):
            self.env.actions = ["CHECK"]
            return True

        discovery = ExperimentDiscovery(
            self.env,
            authorize=mutate,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "actions_changed",
        )

        self.assertEqual(result.proposals, ())

    def test_26_callback_snapshot_isolation(self):

        before = self.env.get_state()

        def mutate_snapshot(proposal):
            proposal.state["x"] = 999
            return True

        discovery = ExperimentDiscovery(
            self.env,
            authorize=mutate_snapshot,
        )

        result = discovery.discover()

        self.assertEqual(
            result.reason,
            "complete",
        )

        self.assertEqual(
            self.env.get_state(),
            before,
        )

        for proposal in result.proposals:

            self.assertEqual(
                proposal.state,
                before,
            )


# =========================================================
# ACTIVE LEARNING CALLBACK TESTS
# =========================================================


class DiscoveryCallbackTests(unittest.TestCase):

    def setUp(self):
        self.env = ControlledEnvironment()

    def test_27_propose_callback(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
        )

        proposals = discovery.propose(
            self.env.get_state()
        )

        self.assertEqual(
            len(proposals),
            2,
        )

    def test_28_propose_fails_closed(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
            max_actions=1,
        )

        with self.assertRaises(RuntimeError):

            discovery.propose(
                self.env.get_state()
            )

    def test_29_propose_no_eligible_actions(self):

        discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: False,
        )

        proposals = discovery.propose(
            self.env.get_state()
        )

        self.assertEqual(proposals, ())


# =========================================================
# HYPOTHESIS-DRIVEN DISCOVERY INTEGRATION
# =========================================================


class DiscoveryIntegrationTests(unittest.TestCase):

    def setUp(self):

        self.env = ControlledEnvironment()

        self.pool, self.history = make_pool()

        self.discovery = ExperimentDiscovery(
            self.env,
            authorize=lambda p: True,
        )

        self.planner = ExperimentPlanner(
            self.pool,
            authorize=lambda p: True,
            max_experiments=8,
            max_seconds=30,
            max_cost=1,
        )

    def test_30_information_gain_selection(self):

        before = self.env.get_state()

        discovery, plan = (
            self.discovery.discover_and_plan(
                self.planner
            )
        )

        self.assertEqual(
            discovery.reason,
            "complete",
        )

        self.assertIsNotNone(plan)

        self.assertEqual(
            plan.reason,
            "complete",
        )

        self.assertIsNotNone(plan.selected)

        self.assertEqual(
            plan.selected.proposal.action,
            "CHECK",
        )

        self.assertGreater(
            plan.selected.score.information_gain,
            0,
        )

        self.assertEqual(
            self.env.get_state(),
            before,
        )

        self.assertEqual(
            self.env.execution_count,
            0,
        )

        print(
            "\n[PASS] Informative action "
            "automatically discovered"
        )

    def test_31_uninformative_actions(self):

        self.env.actions = ["WAIT"]

        discovery, plan = (
            self.discovery.discover_and_plan(
                self.planner
            )
        )

        self.assertEqual(
            discovery.reason,
            "complete",
        )

        self.assertIsNotNone(plan)

        self.assertEqual(
            plan.reason,
            "no_informative_experiment",
        )

        self.assertIsNone(plan.selected)

        self.assertEqual(
            self.env.execution_count,
            0,
        )

    def test_32_planner_authorization_gate(self):

        planner = ExperimentPlanner(
            self.pool,
            authorize=lambda p: False,
            max_seconds=30,
        )

        discovery, plan = (
            self.discovery.discover_and_plan(
                planner
            )
        )

        self.assertEqual(
            discovery.reason,
            "complete",
        )

        self.assertIsNotNone(plan)
        self.assertIsNone(plan.selected)

        self.assertEqual(
            self.env.execution_count,
            0,
        )

    def test_33_stale_plan_discarded(self):

        def mutate(proposal):
            self.env.state["x"] = 999
            return True

        planner = ExperimentPlanner(
            self.pool,
            authorize=mutate,
            max_seconds=30,
        )

        discovery, plan = (
            self.discovery.discover_and_plan(
                planner
            )
        )

        self.assertEqual(
            discovery.reason,
            "complete",
        )

        self.assertIsNone(plan)

        self.assertEqual(
            self.env.execution_count,
            0,
        )

    def test_34_autonomous_hypothesis_elimination(self):

        original_history = copy.deepcopy(
            self.history
        )

        original_count = len(
            self.pool.hypotheses
        )

        def execute(proposal, *, timeout_sec):

            self.assertGreater(timeout_sec, 0)

            self.assertEqual(
                proposal.state,
                self.env.get_state(),
            )

            self.assertIn(
                proposal.action,
                self.env.valid_actions(),
            )

            return self.env.step(
                proposal.action
            )

        learner = ActiveLearner(
            self.planner,
            get_state=self.env.get_state,
            propose=self.discovery.propose,
            execute=execute,
            authorize=lambda p: True,
            max_steps=2,
            max_cost=2,
            max_seconds=60,
        )

        result = learner.run(
            copy.deepcopy(self.history)
        )

        self.assertEqual(
            result.reason,
            "single_survivor",
        )

        self.assertEqual(
            original_count,
            2,
        )

        self.assertEqual(
            len(result.hypothesis_ids),
            1,
        )

        self.assertEqual(
            len(result.steps),
            1,
        )

        self.assertEqual(
            result.attempted,
            1,
        )

        self.assertEqual(
            self.env.execution_count,
            1,
        )

        self.assertEqual(
            self.env.reset_count,
            0,
        )

        self.assertEqual(
            result.steps[0].transition["action"],
            "CHECK",
        )

        self.assertTrue(
            result.steps[0]
            .transition["next_state"]["decision"]
        )

        self.assertEqual(
            len(result.history),
            len(original_history) + 1,
        )

        self.assertEqual(
            list(result.history[:-1]),
            original_history,
        )

        self.assertEqual(
            self.history,
            original_history,
        )

        self.assertIsNone(
            result.uncertain_experiment
        )

        print("\n===== AUTONOMOUS LEARNING RESULT =====")
        print("Initial hypotheses:", original_count)
        print("Surviving hypotheses:", len(result.hypothesis_ids))
        print("Experiments executed:", result.attempted)
        print("Termination reason:", result.reason)
        print("Historical evidence preserved: True")
        print("Manual experiment proposals: 0")
        print("Environment resets: 0")

    def test_35_execution_authorization_denied(self):

        def execute(proposal, *, timeout_sec):

            raise AssertionError(
                "Unauthorized execution"
            )

        learner = ActiveLearner(
            self.planner,
            get_state=self.env.get_state,
            propose=self.discovery.propose,
            execute=execute,
            authorize=lambda p: False,
            max_steps=2,
            max_cost=2,
            max_seconds=60,
        )

        result = learner.run(
            copy.deepcopy(self.history)
        )

        self.assertEqual(
            result.reason,
            "execution_denied",
        )

        self.assertEqual(
            result.attempted,
            0,
        )

        self.assertEqual(
            self.env.execution_count,
            0,
        )

        self.assertEqual(
            len(result.hypothesis_ids),
            2,
        )

    def test_36_no_informative_experiment_no_execution(self):

        self.env.actions = ["WAIT"]

        def execute(proposal, *, timeout_sec):

            raise AssertionError(
                "Uninformative action executed"
            )

        learner = ActiveLearner(
            self.planner,
            get_state=self.env.get_state,
            propose=self.discovery.propose,
            execute=execute,
            authorize=lambda p: True,
            max_steps=2,
            max_cost=2,
            max_seconds=60,
        )

        result = learner.run(
            copy.deepcopy(self.history)
        )

        self.assertEqual(
            result.reason,
            "no_informative_experiment",
        )

        self.assertEqual(
            result.attempted,
            0,
        )

        self.assertEqual(
            self.env.execution_count,
            0,
        )

        self.assertEqual(
            len(result.hypothesis_ids),
            2,
        )


# =========================================================
# TEST ENTRY POINT
# =========================================================


if __name__ == "__main__":

    print(
        "\n===== DELTACORE V3.6 "
        "EXPERIMENT DISCOVERY VALIDATION =====\n"
    )

    suite = unittest.defaultTestLoader.loadTestsFromModule(
        sys.modules[__name__]
    )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    print("\n===== FINAL VALIDATION SUMMARY =====")

    print("TOTAL_TESTS:", result.testsRun)
    print("FAILURES:", len(result.failures))
    print("ERRORS:", len(result.errors))
    print("SKIPPED:", len(result.skipped))
    print("External API calls: 0")
    print("Model commits: 0")

    if result.wasSuccessful() and not result.skipped:

        print("V3.6 EXPERIMENT DISCOVERY: PASSED")

        sys.exit(0)

    print("V3.6 EXPERIMENT DISCOVERY: FAILED")

    sys.exit(1)
