
"""
=============================================================
DeltaCore V3.6.0 — Autonomous Experiment Discovery Engine
=============================================================

Responsibilities:
- Discover experiments from observable environment states.
- Enumerate environment-supported actions automatically.
- Generate deterministic experiment identifiers.
- Enforce bounded discovery and explicit authorization.
- Prevent duplicate experiment proposals.
- Integrate with existing ExperimentPlanner and ActiveLearner.

Safety:
- No environment execution.
- No environment reset.
- No hypothetical state injection.
- No fabricated observations.
- No model modification or commitment.
- No external provider calls.

Single-owner use. Environment callbacks must be trusted.
=============================================================
"""

from __future__ import annotations

import copy
import hashlib
import json
import time

from dataclasses import dataclass
from itertools import islice
from typing import Any, Callable

from app.envs.base_env import BaseEnvironment

from app.world_model.experiment_planner import (
    ExperimentPlanner,
    ExperimentProposal,
    PlanResult,
    _positive,
    _snapshot,
)


# =========================================================
# DISCOVERY RESULT
# =========================================================


@dataclass(frozen=True)
class DiscoveryResult:
    """Bounded, advisory experiment discovery result."""

    proposals: tuple[ExperimentProposal, ...]
    excluded: tuple[tuple[str, str], ...]
    reason: str
    observed_actions: int
    elapsed_sec: float


# =========================================================
# DISCOVERY ENGINE
# =========================================================


class ExperimentDiscovery:
    """
    Automatically generate experiment proposals from the
    environment's current state and valid discrete actions.

    Discovery never executes an action.

    Information gain and hypothesis disagreement are evaluated
    by the existing ExperimentPlanner.
    """

    def __init__(
        self,
        environment: BaseEnvironment,
        *,
        authorize: Callable[[ExperimentProposal], bool],
        action_cost: Callable[[dict[str, Any], str], float] | None = None,
        max_actions: int = 32,
        max_seconds: float = 10.0,
        max_cost: float = 1.0,
    ) -> None:

        if not callable(getattr(environment, "get_state", None)):
            raise ValueError("Environment must expose get_state().")

        if not callable(getattr(environment, "valid_actions", None)):
            raise ValueError("Environment must expose valid_actions().")

        if not callable(authorize):
            raise ValueError("Explicit authorization callback required.")

        if action_cost is not None and not callable(action_cost):
            raise ValueError("Invalid action cost callback.")

        if type(max_actions) is not int or not 1 <= max_actions <= 128:
            raise ValueError("Invalid action discovery budget.")

        if not _positive(max_seconds, 60):
            raise ValueError("Invalid discovery time budget.")

        if not _positive(max_cost):
            raise ValueError("Invalid discovery cost limit.")

        self.environment = environment
        self.authorize = authorize
        self.action_cost = action_cost
        self.max_actions = max_actions
        self.max_seconds = float(max_seconds)
        self.max_cost = float(max_cost)

    # =====================================================
    # STATE SNAPSHOT
    # =====================================================

    def _current_state(self) -> dict[str, Any]:
        """Validate and isolate the observable environment state."""

        return _snapshot(
            ExperimentProposal(
                experiment_id="discovery-state",
                state=self.environment.get_state(),
                action=None,
            )
        ).state

    # =====================================================
    # DETERMINISTIC EXPERIMENT IDENTITY
    # =====================================================

    @staticmethod
    def experiment_id(
        state: dict[str, Any],
        action: str,
    ) -> str:
        """
        Generate a stable identifier for a state-action pair.

        Equivalent JSON states produce identical identifiers,
        regardless of dictionary insertion order.
        """

        validated = _snapshot(
            ExperimentProposal(
                experiment_id="identity",
                state=state,
                action=action,
            )
        )

        payload = json.dumps(
            {
                "version": "experiment-discovery-v1",
                "state": validated.state,
                "action": validated.action,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        digest = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

        return f"exp-{digest}"

    # =====================================================
    # AUTOMATIC EXPERIMENT DISCOVERY
    # =====================================================

    def discover(
        self,
        *,
        expected_state: dict[str, Any] | None = None,
    ) -> DiscoveryResult:
        """
        Discover permitted experiments at the current state.

        Returns no usable proposals when discovery is incomplete,
        the environment changes, or a resource budget is exceeded.
        """

        started = time.monotonic()
        deadline = started + self.max_seconds

        proposals: list[ExperimentProposal] = []
        excluded: list[tuple[str, str]] = []
        seen_actions: set[str] = set()

        observed_actions = 0

        def finish(reason: str) -> DiscoveryResult:
            return DiscoveryResult(
                proposals=(
                    tuple(proposals)
                    if reason == "complete"
                    else ()
                ),
                excluded=tuple(excluded),
                reason=reason,
                observed_actions=observed_actions,
                elapsed_sec=time.monotonic() - started,
            )

        # -------------------------------------------------
        # Observe and validate the current environment
        # -------------------------------------------------

        try:
            current = self._current_state()

            if expected_state is not None:
                expected = _snapshot(
                    ExperimentProposal(
                        "expected-state",
                        expected_state,
                        None,
                    )
                ).state

                if expected != current:
                    return finish("stale_state")

        except Exception:
            return finish("state_error")

        if time.monotonic() >= deadline:
            return finish("time_budget")

        # -------------------------------------------------
        # Discover environment-supported actions
        # -------------------------------------------------

        try:
            actions = self.environment.valid_actions()

            if type(actions) is not list:
                return finish("invalid_actions")

            if len(actions) > self.max_actions:
                return finish("action_budget")

            # Bound iteration and isolate the action list.
            actions = list(
                islice(actions, self.max_actions)
            )

        except Exception:
            return finish("action_discovery_error")

        if time.monotonic() >= deadline:
            return finish("time_budget")

        # -------------------------------------------------
        # Generate bounded candidate experiments
        # -------------------------------------------------

        for action in actions:

            if time.monotonic() >= deadline:
                return finish("time_budget")

            observed_actions += 1

            if (
                type(action) is not str
                or not action.strip()
                or len(action) > 1024
            ):
                excluded.append(
                    ("invalid-action", "invalid_action")
                )
                continue

            if action in seen_actions:
                excluded.append(
                    (action, "duplicate_action")
                )
                continue

            seen_actions.add(action)

            # ---------------------------------------------
            # Estimate experiment cost
            # ---------------------------------------------

            try:
                cost = (
                    self.action_cost(
                        copy.deepcopy(current),
                        action,
                    )
                    if self.action_cost is not None
                    else 1.0
                )

            except Exception:
                excluded.append(
                    (action, "cost_error")
                )
                continue

            if not _positive(cost):
                excluded.append(
                    (action, "invalid_cost")
                )
                continue

            if cost > self.max_cost:
                excluded.append(
                    (action, "cost_limit")
                )
                continue

            # ---------------------------------------------
            # Build isolated experiment proposal
            # ---------------------------------------------

            try:
                proposal = _snapshot(
                    ExperimentProposal(
                        experiment_id=self.experiment_id(
                            current,
                            action,
                        ),
                        state=copy.deepcopy(current),
                        action=action,
                        cost=float(cost),
                    )
                )

            except Exception:
                excluded.append(
                    (action, "proposal_error")
                )
                continue

            if time.monotonic() >= deadline:
                return finish("time_budget")

            # ---------------------------------------------
            # Explicit authorization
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
                excluded.append(
                    (action, "not_authorized")
                )
                continue

            proposals.append(proposal)

        # -------------------------------------------------
        # Verify environment stability
        # -------------------------------------------------

        if time.monotonic() >= deadline:
            return finish("time_budget")

        try:
            latest = self._current_state()

            if latest != current:
                return finish("environment_changed")

            latest_actions = self.environment.valid_actions()

            if type(latest_actions) is not list:
                return finish("invalid_actions")

            if len(latest_actions) > self.max_actions:
                return finish("action_budget")

            if latest_actions != actions:
                return finish("actions_changed")

            # Recheck state after the final action enumeration.
            if self._current_state() != current:
                return finish("environment_changed")

        except Exception:
            return finish("state_verification_error")

        if time.monotonic() >= deadline:
            return finish("time_budget")

        if not proposals:
            return finish("no_eligible_experiments")

        return finish("complete")

    # =====================================================
    # ACTIVE LEARNER CALLBACK
    # =====================================================

    def propose(
        self,
        state: dict[str, Any],
    ) -> tuple[ExperimentProposal, ...]:
        """
        Compatible with ActiveLearner's existing propose callback.

        Example:
            propose=discovery.propose
        """

        result = self.discover(
            expected_state=state
        )

        if result.reason in (
            "complete",
            "no_eligible_experiments",
        ):
            return result.proposals

        # Fail closed rather than returning partial discovery.
        raise RuntimeError(
            f"Experiment discovery incomplete: {result.reason}"
        )

    # =====================================================
    # HYPOTHESIS-DRIVEN EXPERIMENT SELECTION
    # =====================================================

    def discover_and_plan(
        self,
        planner: ExperimentPlanner,
        *,
        expected_state: dict[str, Any] | None = None,
    ) -> tuple[DiscoveryResult, PlanResult | None]:
        """
        Discover candidate experiments and delegate information
        gain evaluation to the existing ExperimentPlanner.

        This method never executes the selected experiment.
        """

        if not isinstance(planner, ExperimentPlanner):
            raise ValueError("Expected ExperimentPlanner.")

        discovery = self.discover(
            expected_state=expected_state
        )

        if discovery.reason != "complete":
            return discovery, None

        plan = planner.plan(
            discovery.proposals
        )

        # Planner callbacks must not mutate the environment.
        # Discard the advisory plan if its state is now stale.
        try:
            current = self._current_state()

            if any(
                proposal.state != current
                for proposal in discovery.proposals
            ):
                return discovery, None

            actions = self.environment.valid_actions()

            if type(actions) is not list:
                return discovery, None

            if len(actions) > self.max_actions:
                return discovery, None

            if any(
                proposal.action not in actions
                for proposal in discovery.proposals
            ):
                return discovery, None

            if self._current_state() != current:
                return discovery, None

        except Exception:
            return discovery, None

        return discovery, plan
