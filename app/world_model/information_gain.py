"""V3.4.4: bounded, advisory information gain for deterministic hypotheses.

Consumes HypothesisPool.disagreement results; never executes an environment
or commits a model. Incomplete predictions are not eligible for ranking.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Mapping, Protocol


class Partition(Protocol):
    groups: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    disagreement: Partition
    cost: float = 1.0


@dataclass(frozen=True)
class InformationScore:
    experiment_id: str
    prior_entropy: float
    expected_posterior_entropy: float | None
    information_gain: float | None
    disagreement: float | None
    utility: float | None
    coverage: float
    cost: float
    reason: str


@dataclass(frozen=True)
class RankingResult:
    ranked: tuple[InformationScore, ...]
    excluded: tuple[InformationScore, ...]
    reason: str


def _positive(value: float) -> float:
    if type(value) not in (int, float) or not 1e-12 <= value <= 1e12:
        raise ValueError('Expected finite positive value in [1e-12, 1e12]')
    return float(value)


def _entropy(probabilities: Iterable[float]) -> float:
    return max(0.0, -math.fsum(p * math.log2(p) for p in probabilities if p > 0))


def shannon_entropy(weights: Iterable[float]) -> float:
    """Entropy in bits of up to 64 positive, unnormalized weights."""
    values = [_positive(v) for v in islice(weights, 65)]
    if not 1 <= len(values) <= 64:
        raise ValueError('Expected 1..64 weights')
    total = math.fsum(values)
    return _entropy(v / total for v in values)


def _prior(hypothesis_ids: Iterable[str], weights: Mapping[str, float] | None) -> dict[str, float]:
    ids = tuple(islice(hypothesis_ids, 65))
    if not 1 <= len(ids) <= 64 or any(type(i) is not str or not i or len(i) > 128 for i in ids):
        raise ValueError('Expected 1..64 valid hypothesis IDs')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate hypothesis IDs')
    if weights is not None and (len(weights) != len(ids) or any(i not in weights for i in ids)):
        raise ValueError('Weights must match the hypothesis IDs exactly')
    raw = {i: 1.0 if weights is None else _positive(weights[i]) for i in ids}
    total = math.fsum(raw.values())
    return {i: v / total for i, v in raw.items()}


def _score(experiment: Experiment, prior: dict[str, float]) -> InformationScore:
    if type(experiment.experiment_id) is not str or not 1 <= len(experiment.experiment_id) <= 128:
        raise ValueError('Invalid experiment ID')
    cost = _positive(experiment.cost)
    groups = experiment.disagreement.groups
    unresolved = experiment.disagreement.unresolved
    if type(groups) is not tuple or type(unresolved) is not tuple or len(groups) > 64 or len(unresolved) > 64:
        raise ValueError('Invalid partition')
    seen: set[str] = set()
    def register(ids: tuple[str, ...]) -> None:
        if type(ids) is not tuple or len(ids) > 64:
            raise ValueError('Invalid group')
        for i in ids:
            if type(i) is not str or i not in prior or i in seen:
                raise ValueError('Unknown or duplicate partition member')
            seen.add(i)
    for group in groups:
        if not group:
            raise ValueError('Empty prediction group')
        register(group)
    register(unresolved)
    if seen != set(prior):
        raise ValueError('Partition must account for every hypothesis')
    h = _entropy(prior.values())
    coverage = math.fsum(prior[i] for group in groups for i in group)
    if unresolved:
        return InformationScore(experiment.experiment_id, h, None, None, None, None, coverage, cost, 'incomplete_predictions')
    masses = [math.fsum(prior[i] for i in group) for group in groups]
    # For deterministic observations, I(H;Y) = H(Y).
    gain = min(h, _entropy(masses))
    posterior = max(0.0, h - gain)
    disagreement = max(0.0, min(1.0, 1.0 - math.fsum(p*p for p in masses)))
    return InformationScore(experiment.experiment_id, h, posterior, gain, disagreement, gain/cost, 1.0, cost, 'informative' if gain > 1e-12 else 'no_information')


def score_experiment(experiment: Experiment, hypothesis_ids: Iterable[str], *, weights: Mapping[str, float] | None = None) -> InformationScore:
    """Score a complete partition using uniform or caller-supplied priors."""
    return _score(experiment, _prior(hypothesis_ids, weights))


def rank_experiments(experiments: Iterable[Experiment], hypothesis_ids: Iterable[str], *, weights: Mapping[str, float] | None = None, max_experiments: int = 128, max_seconds: float = 2.0) -> RankingResult:
    """Rank informative experiments by bits per cost, then gain, cost and ID.

    Budget is cooperative; callers must supply nonblocking iterators. A partial
    ranking is explicitly marked and does not certify a globally best action.
    Costs must use comparable units. Safety/permission checks belong upstream.
    """
    if type(max_experiments) is not int or not 1 <= max_experiments <= 256:
        raise ValueError('Invalid experiment budget')
    if type(max_seconds) not in (int, float) or not 0 < max_seconds <= 60:
        raise ValueError('Invalid time budget')
    deadline = time.monotonic() + max_seconds
    prior = _prior(hypothesis_ids, weights)
    ranked, excluded = [], []
    seen = set()
    reason = 'complete'
    for index, experiment in enumerate(islice(experiments, max_experiments + 1)):
        if time.monotonic() >= deadline:
            reason = 'time_budget'; break
        if index == max_experiments:
            reason = 'experiment_budget'; break
        score = _score(experiment, prior)
        if score.experiment_id in seen:
            raise ValueError('Duplicate experiment ID')
        seen.add(score.experiment_id)
        if time.monotonic() >= deadline:
            reason = 'time_budget'; break
        (ranked if score.reason == 'informative' else excluded).append(score)
    ranked.sort(key=lambda s: (-s.utility, -s.information_gain, s.cost, s.experiment_id))
    return RankingResult(tuple(ranked), tuple(excluded), reason)
