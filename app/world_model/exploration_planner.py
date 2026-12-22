"""
=============================================================
DeltaCore V3.6.2 — Autonomous Multi-Step Exploration Planner
=============================================================

Capabilities:
- Bounded future-state exploration.
- Consensus-based navigation.
- Automatic informative experiment discovery.
- Cost-aware path selection.
- Cycle and duplicate-state prevention.
- Governed environmental execution.
- Replanning from actual observations.
- Progressive hypothesis elimination.

Safety:
- Predicted states are never recorded as actual evidence.
- Navigation requires complete hypothesis agreement.
- Every actual action requires explicit authorization.
- No automatic environment reset.
- No automatic retry after uncertain execution.
- No automatic model commitment.
- No external provider calls.

Single-owner operation.
Callbacks must be trusted and timeout-aware.
=============================================================
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import time

from dataclasses import dataclass
from itertools import count
from typing import Any, Callable

from app.world_model.experiment_discovery import (
    ExperimentDiscovery,
)

from app.world_model.experiment_planner import (
    ExperimentProposal,
    _positive,
    _snapshot,
)

from app.world_model.hypothesis_recovery import HypothesisRecovery, RecoveryResult

from app.world_model.hypothesis_pool import (
    HypothesisPool,
)


# =========================================================
# EXPLORATION DATA STRUCTURES
# =========================================================


@dataclass(frozen=True)
class ExplorationStep:

    proposal: ExperimentProposal
    predicted_state: dict[str, Any] | None
    informative: bool


@dataclass(frozen=True)
class ExplorationPlan:

    reason: str
    steps: tuple[ExplorationStep, ...]
    hypothesis_ids: tuple[str, ...]
    explored_nodes: int
    evaluated_actions: int
    total_cost: float
    elapsed_sec: float

    @property
    def found(self) -> bool:

        return (
            self.reason == "complete"
            and bool(self.steps)
            and self.steps[-1].informative
        )


@dataclass(frozen=True)
class ExplorationResult:

    reason: str
    history: tuple[dict[str, Any], ...]
    hypothesis_ids: tuple[str, ...]
    navigation_actions: int
    informative_actions: int
    attempted: int
    reserved_cost: float
    replans: int
    elapsed_sec: float
    uncertain_experiment: str | None = None
    recovery_results: tuple[RecoveryResult, ...] = ()


# =========================================================
# MULTI-STEP EXPLORATION PLANNER
# =========================================================


class ExplorationPlanner:
    """
    Search predicted states for informative experiments.

    Only transitions on which every surviving hypothesis
    agrees may be used as hypothetical navigation edges.

    Disagreement terminates a candidate path and identifies
    an informative experiment.

    Future action availability must come from an explicit,
    trusted state-aware action adapter.
    """

    def __init__(
        self,
        pool: HypothesisPool,
        *,
        actions_for_state: Callable[
            [dict[str, Any]], list[str]
        ],
        authorize: Callable[
            [ExperimentProposal], bool
        ],
        action_cost: Callable[
            [dict[str, Any], str], float
        ] | None = None,
        max_depth: int = 5,
        max_nodes: int = 128,
        max_actions: int = 32,
        max_evaluations: int = 256,
        max_cost: float = 10.0,
        max_seconds: float = 60.0,
    ) -> None:

        if not isinstance(pool, HypothesisPool):
            raise ValueError("Expected HypothesisPool")

        if not callable(actions_for_state):
            raise ValueError(
                "State-aware action adapter required"
            )

        if not callable(authorize):
            raise ValueError(
                "Explicit authorization required"
            )

        if (
            action_cost is not None
            and not callable(action_cost)
        ):
            raise ValueError("Invalid cost callback")

        limits = (
            (max_depth, 1, 16),
            (max_nodes, 1, 4096),
            (max_actions, 1, 128),
            (max_evaluations, 1, 8192),
        )

        for value, lower, upper in limits:

            if (
                type(value) is not int
                or not lower <= value <= upper
            ):
                raise ValueError(
                    "Invalid exploration budget"
                )

        if not _positive(max_cost):
            raise ValueError("Invalid cost budget")

        if not _positive(max_seconds, 300):
            raise ValueError("Invalid time budget")

        self.pool = pool
        self.actions_for_state = actions_for_state
        self.authorize = authorize
        self.action_cost = action_cost

        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.max_actions = max_actions
        self.max_evaluations = max_evaluations
        self.max_cost = float(max_cost)
        self.max_seconds = float(max_seconds)

    # =====================================================
    # STATE AND HYPOTHESIS UTILITIES
    # =====================================================

    def hypothesis_ids(self) -> tuple[str, ...]:

        return tuple(
            h.fingerprint
            for h in self.pool.hypotheses
        )

    @staticmethod
    def snapshot_state(
        state: dict[str, Any],
    ) -> dict[str, Any]:

        return _snapshot(
            ExperimentProposal(
                "exploration-state",
                state,
                None,
            )
        ).state

    @classmethod
    def state_key(
        cls,
        state: dict[str, Any],
    ) -> str:

        validated = cls.snapshot_state(state)

        payload = json.dumps(
            validated,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

    def _actions(
        self,
        state: dict[str, Any],
    ) -> tuple[str, ...]:

        actions = self.actions_for_state(
            copy.deepcopy(state)
        )

        if type(actions) is not list:
            raise ValueError("Invalid action container")

        if len(actions) > self.max_actions:
            raise ValueError("Action budget exceeded")

        if any(
            type(action) is not str
            or not action.strip()
            or len(action) > 1024
            for action in actions
        ):
            raise ValueError("Invalid action")

        return tuple(sorted(set(actions)))

    def _proposal(
        self,
        state: dict[str, Any],
        action: str,
    ) -> ExperimentProposal:

        cost = (
            self.action_cost(
                copy.deepcopy(state),
                action,
            )
            if self.action_cost is not None
            else 1.0
        )

        if not _positive(cost):
            raise ValueError("Invalid action cost")

        return _snapshot(
            ExperimentProposal(
                experiment_id=(
                    ExperimentDiscovery.experiment_id(
                        state,
                        action,
                    )
                ),
                state=copy.deepcopy(state),
                action=action,
                cost=float(cost),
            )
        )

    # =====================================================
    # BOUNDED FUTURE-STATE SEARCH
    # =====================================================

    def plan(
        self,
        state: dict[str, Any],
        *,
        max_cost: float | None = None,
        max_seconds: float | None = None,
        max_depth: int | None = None,
    ) -> ExplorationPlan:

        started = time.monotonic()

        cost_limit = self.max_cost
        seconds_limit = self.max_seconds
        depth_limit = self.max_depth

        if max_cost is not None:

            if not _positive(max_cost):
                raise ValueError("Invalid remaining cost")

            cost_limit = min(
                cost_limit,
                float(max_cost),
            )

        if max_seconds is not None:

            if not _positive(max_seconds):
                raise ValueError("Invalid remaining time")

            seconds_limit = min(
                seconds_limit,
                float(max_seconds),
            )

        if max_depth is not None:

            if (
                type(max_depth) is not int
                or max_depth < 1
            ):
                raise ValueError("Invalid remaining depth")

            depth_limit = min(
                depth_limit,
                max_depth,
            )

        deadline = started + seconds_limit

        ids = self.hypothesis_ids()

        explored_nodes = 0
        evaluated_actions = 0

        def finish(
            reason: str,
            steps: tuple[ExplorationStep, ...] = (),
            total_cost: float = 0.0,
        ) -> ExplorationPlan:

            return ExplorationPlan(
                reason=reason,
                steps=steps if reason == "complete" else (),
                hypothesis_ids=ids,
                explored_nodes=explored_nodes,
                evaluated_actions=evaluated_actions,
                total_cost=(
                    total_cost
                    if reason == "complete"
                    else 0.0
                ),
                elapsed_sec=time.monotonic() - started,
            )

        if len(ids) < 2:
            return finish("insufficient_hypotheses")

        if len(set(ids)) != len(ids):
            return finish("invalid_hypothesis_pool")

        try:
            initial = self.snapshot_state(state)
            initial_key = self.state_key(initial)

        except Exception:
            return finish("invalid_state")

        # Uniform-cost search.
        #
        # Queue entries:
        # cost, depth, sequence, terminal, state, path
        #
        # Terminal entries represent informative experiments.

        sequence = count()

        queue = [
            (
                0.0,
                0,
                next(sequence),
                False,
                initial,
                (),
            )
        ]

        # Depth is included because a cheaper but deeper
        # route must not suppress a shorter feasible route.

        best_cost = {
            (initial_key, 0): 0.0,
        }

        incomplete_predictions = False
        depth_limited = False
        cost_limited = False

        while queue:

            if time.monotonic() >= deadline:
                return finish("time_budget")

            if self.hypothesis_ids() != ids:
                return finish("pool_changed")

            (
                path_cost,
                depth,
                _,
                terminal,
                current,
                path,
            ) = heapq.heappop(queue)

            if terminal:

                return finish(
                    "complete",
                    path,
                    path_cost,
                )

            current_key = self.state_key(current)

            if path_cost > best_cost.get(
                (current_key, depth),
                float("inf"),
            ):
                continue

            if explored_nodes >= self.max_nodes:
                return finish("node_budget")

            explored_nodes += 1

            if depth >= depth_limit:

                depth_limited = True
                continue

            try:
                actions = self._actions(current)

            except Exception:
                return finish("action_adapter_error")

            for action in actions:

                if time.monotonic() >= deadline:
                    return finish("time_budget")

                if self.hypothesis_ids() != ids:
                    return finish("pool_changed")

                if (
                    evaluated_actions
                    >= self.max_evaluations
                ):
                    return finish("evaluation_budget")

                evaluated_actions += 1

                try:

                    proposal = self._proposal(
                        current,
                        action,
                    )

                    new_cost = (
                        path_cost + proposal.cost
                    )

                    if new_cost > cost_limit:

                        cost_limited = True
                        continue

                    permitted = self.authorize(
                        copy.deepcopy(proposal)
                    )

                    if permitted is not True:
                        continue

                except Exception:
                    continue

                if time.monotonic() >= deadline:
                    return finish("time_budget")

                if self.hypothesis_ids() != ids:
                    return finish("pool_changed")

                # -----------------------------------------
                # Predict using existing hypothesis pool
                # -----------------------------------------

                try:

                    disagreement = self.pool.disagreement(
                        copy.deepcopy(current),
                        action,
                    )

                except Exception:

                    incomplete_predictions = True
                    continue

                if time.monotonic() >= deadline:
                    return finish("time_budget")

                if self.hypothesis_ids() != ids:
                    return finish("pool_changed")

                predicted_ids = tuple(
                    fingerprint
                    for group in disagreement.groups
                    for fingerprint in group
                )

                if (
                    disagreement.unresolved
                    or len(predicted_ids) != len(ids)
                    or set(predicted_ids) != set(ids)
                    or len(disagreement.groups)
                    != len(disagreement.predictions)
                    or any(
                        not group
                        for group in disagreement.groups
                    )
                ):

                    incomplete_predictions = True
                    continue

                try:

                    predictions = tuple(
                        self.snapshot_state(prediction)
                        for prediction
                        in disagreement.predictions
                    )

                except Exception:

                    incomplete_predictions = True
                    continue

                # -----------------------------------------
                # Informative terminal experiment
                # -----------------------------------------

                if len(disagreement.groups) > 1:

                    step = ExplorationStep(
                        proposal=proposal,
                        predicted_state=None,
                        informative=True,
                    )

                    heapq.heappush(
                        queue,
                        (
                            new_cost,
                            depth + 1,
                            next(sequence),
                            True,
                            current,
                            path + (step,),
                        ),
                    )

                    continue

                # -----------------------------------------
                # Consensus navigation
                # -----------------------------------------

                if len(predictions) != 1:

                    incomplete_predictions = True
                    continue

                predicted = predictions[0]

                predicted_key = self.state_key(
                    predicted
                )

                # Ignore no-op navigation.

                if predicted_key == current_key:
                    continue

                # Prevent cycles within the current path.

                ancestor_keys = {
                    self.state_key(
                        step.proposal.state
                    )
                    for step in path
                }

                ancestor_keys.add(current_key)

                if predicted_key in ancestor_keys:
                    continue

                next_depth = depth + 1

                # Leave room for the informative action.

                if next_depth >= depth_limit:

                    depth_limited = True
                    continue

                # A previously discovered route dominates
                # this route if it is no more expensive
                # and uses no more steps.

                dominated = any(
                    best_cost.get(
                        (predicted_key, d),
                        float("inf"),
                    ) <= new_cost
                    for d in range(next_depth + 1)
                )

                if dominated:
                    continue

                best_cost[
                    (predicted_key, next_depth)
                ] = new_cost

                step = ExplorationStep(
                    proposal=proposal,
                    predicted_state=predicted,
                    informative=False,
                )

                heapq.heappush(
                    queue,
                    (
                        new_cost,
                        next_depth,
                        next(sequence),
                        False,
                        predicted,
                        path + (step,),
                    ),
                )

        if incomplete_predictions:
            return finish("prediction_incomplete")

        if depth_limited:
            return finish("depth_budget")

        if cost_limited:
            return finish("cost_budget")

        return finish("no_informative_path")


# =========================================================
# GOVERNED AUTONOMOUS EXPLORATION RUNNER
# =========================================================


class AutonomousExplorer:
    """
    Execute exploration plans one actual action at a time.

    After each actual observation:
    - Preserve the observed transition.
    - Revalidate surviving hypotheses.
    - Replan from the actual environment state.

    No hypothetical transition enters the learning history.
    """

    def __init__(
        self,
        planner: ExplorationPlanner,
        *,
        get_state: Callable[[], dict[str, Any]],
        valid_actions: Callable[[], list[str]],
        execute: Callable[..., dict[str, Any]],
        authorize: Callable[
            [ExperimentProposal], bool
        ],
        max_steps: int = 16,
        max_cost: float = 16.0,
        max_seconds: float = 120.0,
        max_history: int = 256,
        recovery: HypothesisRecovery | None = None,
    ) -> None:

        if not isinstance(planner, ExplorationPlanner):
            raise ValueError("Invalid exploration planner")

        if not all(
            callable(callback)
            for callback in (
                get_state,
                valid_actions,
                execute,
                authorize,
            )
        ):
            raise ValueError("Invalid execution callbacks")

        if (
            type(max_steps) is not int
            or not 1 <= max_steps <= 32
        ):
            raise ValueError("Invalid execution budget")

        if (
            type(max_history) is not int
            or not 1 <= max_history <= 256
        ):
            raise ValueError("Invalid history budget")

        if not _positive(max_cost):
            raise ValueError("Invalid cost budget")

        if not _positive(max_seconds, 300):
            raise ValueError("Invalid time budget")

        if recovery is not None and (
            not isinstance(recovery, HypothesisRecovery)
            or recovery.pool is not planner.pool
        ):
            raise ValueError("Recovery must share the exploration pool")
        self.recovery = recovery
        self.planner = planner
        self.get_state = get_state
        self.valid_actions = valid_actions
        self.execute = execute
        self.authorize = authorize

        self.max_steps = max_steps
        self.max_cost = float(max_cost)
        self.max_seconds = float(max_seconds)
        self.max_history = max_history

        self._used = False

    # =====================================================
    # HISTORY VALIDATION
    # =====================================================

    def _history(
        self,
        history: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        if (
            type(history) is not list
            or not 1 <= len(history) <= self.max_history
        ):
            raise ValueError("Invalid initial history")

        validated = []

        for row in history:

            if type(row) is not dict:
                raise ValueError("Invalid transition")

            if not {
                "state",
                "action",
                "next_state",
            }.issubset(row):
                raise ValueError("Incomplete transition")

            proposal = _snapshot(
                ExperimentProposal(
                    "history-validation",
                    row["state"],
                    row["action"],
                )
            )

            next_state = (
                self.planner.snapshot_state(
                    row["next_state"]
                )
            )

            preserved = copy.deepcopy(row)

            preserved["state"] = proposal.state
            preserved["action"] = proposal.action
            preserved["next_state"] = next_state

            validated.append(preserved)

        return validated

    # =====================================================
    # AUTONOMOUS EXPLORATION SESSION
    # =====================================================

    def run(
        self,
        history: list[dict[str, Any]],
    ) -> ExplorationResult:

        if self._used:
            raise RuntimeError(
                "Exploration session is single-use"
            )

        self._used = True

        started = time.monotonic()
        deadline = started + self.max_seconds

        evidence = self._history(history)

        pool = self.planner.pool

        attempted = 0
        navigation_actions = 0
        informative_actions = 0
        reserved_cost = 0.0
        replans = 0

        uncertain_experiment = None

        recovery_results: list[RecoveryResult] = []
        seen_experiments: set[str] = set()

        def finish(reason: str) -> ExplorationResult:

            return ExplorationResult(
                reason=reason,
                history=tuple(
                    copy.deepcopy(evidence)
                ),
                hypothesis_ids=(
                    self.planner.hypothesis_ids()
                ),
                navigation_actions=navigation_actions,
                informative_actions=informative_actions,
                attempted=attempted,
                reserved_cost=reserved_cost,
                replans=replans,
                elapsed_sec=time.monotonic() - started,
                uncertain_experiment=uncertain_experiment,
                recovery_results=tuple(copy.deepcopy(recovery_results)),
            )

        # -------------------------------------------------
        # Verify initial historical evidence
        # -------------------------------------------------

        prior_codes = tuple(h.code for h in pool.hypotheses)
        try:

            initial_update = pool.update(
                [],
                copy.deepcopy(evidence),
            )

        except Exception:
            return finish("initial_verification_error")

        if (
            initial_update.reason != "complete"
            or initial_update.unresolved
        ):
            return finish("initial_verification_incomplete")

        if time.monotonic() >= deadline:
            return finish("time_budget")

        # -------------------------------------------------
        # Receding-horizon exploration
        # -------------------------------------------------

        last_update = initial_update

        while True:

            if time.monotonic() >= deadline:
                return finish("time_budget")

            ids = self.planner.hypothesis_ids()

            if not ids:
                if self.recovery is None or not prior_codes:
                    return finish("no_survivors")
                if attempted >= self.max_steps:
                    return finish("step_budget")
                if len(evidence) >= self.max_history:
                    return finish("history_budget")
                if reserved_cost >= self.max_cost:
                    return finish("cost_budget")
                try:
                    recovery_state = self.planner.snapshot_state(self.get_state())
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return finish("time_budget")
                    recovered = self.recovery.recover(
                        prior_codes, copy.deepcopy(evidence),
                        exhaustion=last_update, max_seconds=remaining,
                    )
                    recovery_results.append(recovered)
                    if time.monotonic() >= deadline:
                        return finish("time_budget")
                    if not recovered.recovered:
                        return finish("recovery_" + recovered.reason)
                    if recovered.hypothesis_ids != self.planner.hypothesis_ids():
                        return finish("pool_changed")
                    if self.planner.snapshot_state(self.get_state()) != recovery_state:
                        return finish("environment_changed_during_recovery")
                except Exception:
                    return finish("recovery_error")
                # Retain action IDs, history, and all session budgets.
                # Never replay an already executed experiment.
                continue

            if len(ids) == 1:
                return finish("single_survivor")

            if attempted >= self.max_steps:
                return finish("step_budget")

            if len(evidence) >= self.max_history:
                return finish("history_budget")

            remaining_cost = (
                self.max_cost - reserved_cost
            )

            if remaining_cost <= 0:
                return finish("cost_budget")

            try:

                current = self.planner.snapshot_state(
                    self.get_state()
                )

            except Exception:
                return finish("state_error")

            remaining_seconds = (
                deadline - time.monotonic()
            )

            if remaining_seconds < 1e-12:
                return finish("time_budget")

            # ---------------------------------------------
            # Discover a complete informative path
            # ---------------------------------------------

            try:

                plan = self.planner.plan(
                    current,
                    max_cost=remaining_cost,
                    max_seconds=remaining_seconds,
                    max_depth=(
                        self.max_steps - attempted
                    ),
                )

            except Exception:
                return finish("planning_error")

            replans += 1

            if time.monotonic() >= deadline:
                return finish("time_budget")

            if not plan.found:
                return finish(plan.reason)

            if (
                plan.hypothesis_ids
                != self.planner.hypothesis_ids()
            ):
                return finish("pool_changed")

            # Execute only the first action.
            # All later states remain hypothetical.

            step = plan.steps[0]

            proposal = _snapshot(
                step.proposal
            )

            if proposal.experiment_id in seen_experiments:
                return finish("repeated_experiment")

            if proposal.cost > remaining_cost:
                return finish("cost_budget")

            # ---------------------------------------------
            # Explicit execution authorization
            # ---------------------------------------------

            try:

                permitted = (
                    self.authorize(
                        copy.deepcopy(proposal)
                    )
                    is True
                )

            except Exception:
                permitted = False

            if not permitted:
                return finish("execution_denied")

            # ---------------------------------------------
            # Validate actual state and action availability
            # ---------------------------------------------

            try:

                live_actions = self.valid_actions()

                if (
                    type(live_actions) is not list
                    or len(live_actions)
                    > self.planner.max_actions
                    or proposal.action not in live_actions
                ):
                    return finish("action_unavailable")

                live_state = (
                    self.planner.snapshot_state(
                        self.get_state()
                    )
                )

                if live_state != proposal.state:
                    return finish("stale_plan")

            except Exception:
                return finish("state_verification_error")

            if self.planner.hypothesis_ids() != ids:
                return finish("pool_changed")

            remaining_seconds = (
                deadline - time.monotonic()
            )

            if remaining_seconds <= 0:
                return finish("time_budget")

            # ---------------------------------------------
            # Reserve resources before execution
            # ---------------------------------------------

            attempted += 1
            reserved_cost += proposal.cost

            seen_experiments.add(
                proposal.experiment_id
            )

            uncertain_experiment = (
                proposal.experiment_id
            )

            # ---------------------------------------------
            # Execute actual environmental action
            # ---------------------------------------------

            try:

                observed = self.execute(
                    copy.deepcopy(proposal),
                    timeout_sec=remaining_seconds,
                )

                observed = (
                    self.planner.snapshot_state(
                        observed
                    )
                )

            except Exception:

                # Never retry uncertain execution.

                return finish("execution_uncertain")

            # ---------------------------------------------
            # Preserve actual observation
            # ---------------------------------------------

            transition = {
                "state": copy.deepcopy(
                    proposal.state
                ),
                "action": copy.deepcopy(
                    proposal.action
                ),
                "next_state": copy.deepcopy(
                    observed
                ),
            }

            evidence.append(transition)

            uncertain_experiment = None

            if step.informative:
                informative_actions += 1
            else:
                navigation_actions += 1

            # ---------------------------------------------
            # Revalidate every surviving hypothesis
            # ---------------------------------------------

            if time.monotonic() >= deadline:
                return finish("time_budget")

            prior_codes = tuple(h.code for h in pool.hypotheses)
            try:

                update = pool.update(
                    [],
                    copy.deepcopy(evidence),
                )

            except Exception:
                return finish("verification_error")

            if (
                update.reason != "complete"
                or update.unresolved
            ):
                return finish("verification_incomplete")

            # ---------------------------------------------
            # Verify observed state matches live state
            # ---------------------------------------------

            try:

                latest = (
                    self.planner.snapshot_state(
                        self.get_state()
                    )
                )

                if latest != observed:
                    return finish(
                        "environment_changed_after_execution"
                    )

            except Exception:
                return finish("state_verification_error")

            last_update = update
            # Replan from actual state; optional recovery handles exhaustion.
            # No automatic model commitment.
