"""V3.4.6: bounded, advisory active learning on a live current-state adapter.

Single owner only. No reset, model commit, provider calls or automatic retry.
Callbacks must be trusted and honor deadlines. Costs are reserved before execution.
Caller owns durable evidence and recovery after uncertain execution.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from app.world_model.experiment_planner import ExperimentPlanner, ExperimentProposal, _snapshot, _positive
from app.world_model.hypothesis_pool import PoolUpdate


@dataclass(frozen=True)
class LearningStep:
    experiment_id: str
    transition: dict[str, Any]
    update: PoolUpdate | None
    cost: float


@dataclass(frozen=True)
class LearningResult:
    reason: str
    steps: tuple[LearningStep, ...]
    history: tuple[dict[str, Any], ...]
    hypothesis_ids: tuple[str, ...]
    reserved_cost: float
    attempted: int
    elapsed_sec: float
    uncertain_experiment: str | None = None


class ActiveLearner:
    """Execute only proposals matching the adapter's current observable state.

    execute(proposal, timeout_sec=...) returns the actual next state. It must
    atomically check the expected state and permissions before acting. No
    hypothetical state injection. A failed/late execution is never retried.
    A single surviving model is advisory, not proof or authorization.
    """

    def __init__(self, planner: ExperimentPlanner, *,
                 get_state: Callable[[], dict[str, Any]],
                 propose: Callable[[dict[str, Any]], Iterable[ExperimentProposal]],
                 execute: Callable[..., dict[str, Any]],
                 authorize: Callable[[ExperimentProposal], bool],
                 max_steps: int = 8, max_cost: float = 8.0,
                 max_seconds: float = 60.0):
        if not all(callable(f) for f in (get_state, propose, execute, authorize)):
            raise ValueError('Trusted adapter and authorization callbacks required')
        if type(max_steps) is not int or not 1 <= max_steps <= 32:
            raise ValueError('Invalid step budget')
        if not _positive(max_cost) or not _positive(max_seconds, 300):
            raise ValueError('Invalid cost or time budget')
        self.planner = planner
        self.get_state = get_state
        self.propose = propose
        self.execute = execute
        self.authorize = authorize
        self.max_steps = max_steps
        self.max_cost = max_cost
        self.max_seconds = max_seconds
        self._used = False

    def run(self, transitions: list[dict[str, Any]]) -> LearningResult:
        if self._used:
            raise RuntimeError('Single-use learner; reconcile evidence before another run')
        if type(transitions) is not list or not 1 <= len(transitions) <= 256:
            raise ValueError('Expected 1..256 historical transitions')
        history = []
        for row in transitions:
            if type(row) is not dict or not {'state', 'action', 'next_state'} <= row.keys():
                raise ValueError('Malformed transition')
            before = _snapshot(ExperimentProposal('history', row['state'], row['action']))
            after = _snapshot(ExperimentProposal('history', row['next_state'], None))
            history.append(dict(state=before.state, action=before.action, next_state=after.state))
        self._used = True
        start = time.monotonic()
        deadline = start + self.max_seconds
        steps = []
        reserved = 0.0
        attempted = 0
        uncertain = None
        pool = self.planner.pool
        def ids():
            return tuple(h.fingerprint for h in pool.hypotheses)
        def finish(reason):
            return LearningResult(reason, tuple(steps), tuple(history), ids(), reserved,
                                  attempted, time.monotonic()-start, uncertain)
        # Revalidate even a pre-populated pool against this exact history.
        try:
            update = pool.update([], copy.deepcopy(history))
        except Exception:
            return finish('verification_error')
        if update.reason != 'complete' or update.unresolved:
            return finish('verification_incomplete')
        seen = set()
        for _ in range(self.max_steps):
            if time.monotonic() >= deadline:
                return finish('time_budget')
            if len(ids()) < 2:
                return finish('single_survivor' if ids() else 'no_survivors')
            if len(history) >= 256:
                return finish('history_budget')
            try:
                current = _snapshot(ExperimentProposal('current', self.get_state(), None)).state
                def eligible():
                    # Bound raw proposals, even when all are excluded.
                    from itertools import islice
                    for i, raw in enumerate(islice(self.propose(copy.deepcopy(current)), self.planner.max_experiments + 1)):
                        if i == self.planner.max_experiments:
                            raise ValueError('Proposal budget')
                        p = _snapshot(raw)
                        if p.state == current and p.experiment_id not in seen and p.cost <= self.max_cost-reserved:
                            yield p
                plan = self.planner.plan(eligible())
            except Exception:
                return finish('planning_error')
            if time.monotonic() >= deadline:
                return finish('time_budget')
            if plan.selected is None:
                return finish(plan.reason)
            p = _snapshot(plan.selected.proposal)
            try:
                if (p.state != current or p.cost > self.max_cost-reserved or
                    self.planner.authorize(copy.deepcopy(p)) is not True or
                    self.authorize(copy.deepcopy(p)) is not True):
                    return finish('execution_denied')
                live = _snapshot(ExperimentProposal('current', self.get_state(), None)).state
                if live != p.state or ids() != plan.hypothesis_ids:
                    return finish('stale_plan')
            except Exception:
                return finish('execution_denied')
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                return finish('time_budget')
            reserved += p.cost
            attempted += 1
            seen.add(p.experiment_id)
            uncertain = p.experiment_id
            try:
                actual = self.execute(copy.deepcopy(p), timeout_sec=remaining)
                actual = _snapshot(ExperimentProposal('observed', actual, None)).state
            except Exception:
                return finish('execution_uncertain')
            transition = dict(state=p.state, action=p.action, next_state=actual)
            history.append(copy.deepcopy(transition))
            uncertain = None
            # Preserve valid observations even when execution exceeds deadline.
            steps.append(LearningStep(p.experiment_id, copy.deepcopy(transition), None, p.cost))
            if time.monotonic() >= deadline:
                return finish('time_budget_after_observation')
            try:
                update = pool.update([], copy.deepcopy(history))
            except Exception:
                return finish('verification_error')
            steps[-1] = LearningStep(p.experiment_id, copy.deepcopy(transition), update, p.cost)
            if update.reason != 'complete' or update.unresolved:
                return finish('verification_incomplete')
            if time.monotonic() >= deadline:
                return finish('time_budget')
            if not ids():
                return finish('no_survivors')
            if len(ids()) == 1:
                return finish('single_survivor')
        return finish('step_budget')
