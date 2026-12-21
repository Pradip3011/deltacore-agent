"""V3.4.5: permission-gated, advisory experiment selection.

Only caller-supplied proposals are considered. No environment execution,
state reset, provider calls or model commits. Single-owner use only.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from itertools import islice
from typing import Any, Callable, Iterable, Mapping

from app.world_model.hypothesis_pool import HypothesisPool
from app.world_model.information_gain import Experiment, InformationScore, score_experiment


@dataclass(frozen=True)
class ExperimentProposal:
    experiment_id: str
    state: dict[str, Any]
    action: Any
    cost: float = 1.0


@dataclass(frozen=True)
class PlannedExperiment:
    proposal: ExperimentProposal
    score: InformationScore


@dataclass(frozen=True)
class PlanResult:
    selected: PlannedExperiment | None
    ranked: tuple[PlannedExperiment, ...]
    excluded: tuple[tuple[str, str], ...]
    reason: str
    evaluated: int
    elapsed_sec: float
    hypothesis_ids: tuple[str, ...]


def _positive(value: float, upper: float = 1e12) -> bool:
    return type(value) in (int, float) and 1e-12 <= value <= upper


def _snapshot(p: ExperimentProposal) -> ExperimentProposal:
    if not isinstance(p, ExperimentProposal):
        raise ValueError('Expected ExperimentProposal')
    if type(p.experiment_id) is not str or not 1 <= len(p.experiment_id) <= 128:
        raise ValueError('Invalid experiment ID')
    if type(p.state) is not dict or not _positive(p.cost):
        raise ValueError('Invalid state or cost')
    # JSON-only proposals; bound serialized input, nesting and scalar sizes.
    stack = [(p.state, 0), (p.action, 0)]
    count = 0
    while stack:
        value, depth = stack.pop()
        count += 1
        if count > 4096 or depth > 16:
            raise ValueError('Proposal structure limit')
        t = type(value)
        if t is dict:
            if len(value) > 256 or any(type(k) is not str or len(k) > 1024 for k in value):
                raise ValueError('Invalid object')
            stack.extend((v, depth + 1) for v in value.values())
        elif t is list:
            if len(value) > 256:
                raise ValueError('Array limit')
            stack.extend((v, depth + 1) for v in value)
        elif t is str:
            if len(value) > 8192:
                raise ValueError('String limit')
        elif t is int:
            if value.bit_length() > 128:
                raise ValueError('Integer limit')
        elif t is float:
            if not math.isfinite(value):
                raise ValueError('Nonfinite value')
        elif value is not None and t is not bool:
            raise ValueError('Non-JSON value')
    raw = json.dumps([p.state, p.action], allow_nan=False, sort_keys=True)
    if len(raw) > 65536:
        raise ValueError('Proposal size limit')
    state, action = json.loads(raw)
    return ExperimentProposal(p.experiment_id, state, action, float(p.cost))


class ExperimentPlanner:
    """Rank permitted proposals against a stable, verified hypothesis pool.

    authorize must explicitly return True for each proposal, including its
    state reachability and action permissions. It must not execute actions.
    Time budget is cooperative: pool.disagreement has its own deadline and
    can overrun this planner's deadline. Late results are discarded and
    incomplete rankings never produce a selected experiment.
    """

    def __init__(self, pool: HypothesisPool, *,
                 authorize: Callable[[ExperimentProposal], bool],
                 max_experiments: int = 32, max_seconds: float = 20.0,
                 max_cost: float = 1.0, min_gain: float = 1e-9):
        if not callable(authorize):
            raise ValueError('Explicit authorization callback required')
        if type(max_experiments) is not int or not 1 <= max_experiments <= 128:
            raise ValueError('Invalid experiment budget')
        if not _positive(max_seconds, 60) or not _positive(max_cost):
            raise ValueError('Invalid time or cost budget')
        if type(min_gain) not in (int, float) or not 0 < min_gain <= 6:
            raise ValueError('Invalid minimum gain')
        self.pool = pool
        self.authorize = authorize
        self.max_experiments = max_experiments
        self.max_seconds = max_seconds
        self.max_cost = max_cost
        self.min_gain = min_gain

    def plan(self, proposals: Iterable[ExperimentProposal], *,
             weights: Mapping[str, float] | None = None) -> PlanResult:
        start = time.monotonic()
        deadline = start + self.max_seconds
        ids = tuple(h.fingerprint for h in self.pool.hypotheses)
        ranked: list[PlannedExperiment] = []
        excluded: list[tuple[str, str]] = []
        evaluated = 0
        seen: set[str] = set()
        def stable() -> bool:
            return ids == tuple(h.fingerprint for h in self.pool.hypotheses)
        def finish(reason: str) -> PlanResult:
            ranked.sort(key=lambda r: (-r.score.utility, -r.score.information_gain,
                                       r.score.cost, r.proposal.experiment_id))
            if not stable():
                reason = 'pool_changed'
            elif time.monotonic() >= deadline:
                reason = 'time_budget'
            selected = ranked[0] if reason == 'complete' and ranked else None
            if reason == 'complete' and not ranked:
                reason = 'no_informative_experiment'
            return PlanResult(selected, tuple(ranked), tuple(excluded), reason,
                              evaluated, time.monotonic() - start, ids)
        if len(ids) < 2:
            return finish('insufficient_hypotheses')
        if len(ids) > 64 or len(set(ids)) != len(ids):
            raise ValueError('Invalid hypothesis pool')
        if weights is not None:
            if len(weights) != len(ids) or any(i not in weights or not _positive(weights[i]) for i in ids):
                raise ValueError('Invalid hypothesis weights')
            weights = dict(weights)
        for index, raw in enumerate(islice(proposals, self.max_experiments + 1)):
            if time.monotonic() >= deadline:
                return finish('time_budget')
            if not stable():
                return finish('pool_changed')
            if index == self.max_experiments:
                return finish('experiment_budget')
            p = _snapshot(raw)
            if p.experiment_id in seen:
                raise ValueError('Duplicate experiment ID')
            seen.add(p.experiment_id)
            if p.cost > self.max_cost:
                excluded.append((p.experiment_id, 'cost_limit')); continue
            try:
                permitted = self.authorize(copy.deepcopy(p)) is True
            except Exception:
                permitted = False
            if not permitted:
                excluded.append((p.experiment_id, 'not_authorized')); continue
            if time.monotonic() >= deadline or not stable():
                return finish('time_budget' if time.monotonic() >= deadline else 'pool_changed')
            evaluated += 1
            try:
                partition = self.pool.disagreement(copy.deepcopy(p.state), copy.deepcopy(p.action))
                score = score_experiment(Experiment(p.experiment_id, partition, p.cost), ids, weights=weights)
            except Exception:
                excluded.append((p.experiment_id, 'prediction_error')); continue
            if time.monotonic() >= deadline or not stable():
                return finish('time_budget' if time.monotonic() >= deadline else 'pool_changed')
            if score.reason != 'informative':
                excluded.append((p.experiment_id, score.reason))
            elif score.information_gain < self.min_gain:
                excluded.append((p.experiment_id, 'below_minimum_gain'))
            else:
                ranked.append(PlannedExperiment(p, score))
        return finish('complete')
