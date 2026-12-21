"""Bounded, advisory feature discovery from pre-action observations.

Conflicting labels are evidence against a deterministic mapping of the observed
inputs, not proof of a hidden variable. No model edits, provider calls or I/O.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Any

Scalar = bool | int | float | str


def _scalar(v: Any) -> bool:
    return (type(v) is bool or type(v) is int and abs(v) <= 10**9
            or type(v) is float and math.isfinite(v) and abs(v) <= 10**9
            or type(v) is str and len(v) <= 256)


def _token(v: Scalar) -> tuple[str, Scalar]:
    return type(v).__name__, v


def _entropy(values: list[Scalar]) -> float:
    counts = {}
    for v in values:
        k = _token(v)
        counts[k] = counts.get(k, 0) + 1
    n = len(values)
    return -sum((c/n)*math.log2(c/n) for c in counts.values()) if n else 0.0


@dataclass(frozen=True)
class Feature:
    operator: str
    keys: tuple[str, ...]

    def evaluate(self, state: dict[str, Any], action: Any) -> Scalar:
        """Evaluate only against pre-action inputs; never execute source code."""
        if self.operator == 'action' and not self.keys:
            result = action
        elif self.operator == 'field' and len(self.keys) == 1:
            result = state[self.keys[0]]
        elif self.operator in ('add', 'subtract', 'less', 'equal') and len(self.keys) == 2:
            a, b = (state[k] for k in self.keys)
            if not (_scalar(a) and _scalar(b)) or type(a) is not type(b):
                raise ValueError('Incompatible operands')
            if self.operator == 'equal':
                result = a == b
            else:
                if type(a) not in (int, float):
                    raise ValueError('Numeric operands required')
                if self.operator == 'add':
                    result = a + b
                elif self.operator == 'subtract':
                    result = a - b
                else:
                    result = a < b
        else:
            raise ValueError('Unsupported feature')
        if not _scalar(result):
            raise ValueError('Unsupported feature value')
        return result


@dataclass(frozen=True)
class FeatureScore:
    feature: Feature
    information_gain_bits: float
    distinct_values: int
    singleton_fraction: float


@dataclass(frozen=True)
class DiscoveryResult:
    reason: str
    scores: tuple[FeatureScore, ...]
    conflicting_groups: tuple[tuple[int, ...], ...]
    excluded_fields: tuple[str, ...]
    evaluated: int
    elapsed_sec: float


def discover_features(transitions: list[dict[str, Any]], target_key: str, *,
                      max_features: int = 256, max_seconds: float = 2.0,
                      max_results: int = 32) -> DiscoveryResult:
    """Rank scalar features by empirical information gain about a target.

    Conflict detection uses the complete supported scalar input projection,
    including action, not only ranked features. Excluded fields may explain
    conflicts. Scores are descriptive training statistics, not holdout results.
    Deadline is cooperative; partial search is explicitly reported.
    """
    if (type(max_features) is not int or not 1 <= max_features <= 4096
            or type(max_results) is not int or not 1 <= max_results <= 256
            or type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
            or not 0 < max_seconds <= 60 or type(target_key) is not str
            or not 1 <= len(target_key) <= 128):
        raise ValueError('Invalid discovery budget or target')
    start = time.monotonic()
    scores = []
    conflicts = ()
    excluded = ()
    evaluated = 0
    def finish(reason):
        ranked = sorted(scores, key=lambda s: (-s.information_gain_bits,
                        s.singleton_fraction, len(s.feature.keys),
                        s.feature.operator, s.feature.keys))
        return DiscoveryResult(reason, tuple(ranked[:max_results]), conflicts,
                               excluded, evaluated, time.monotonic()-start)
    if type(transitions) is not list or len(transitions) > 256:
        return finish('input_limit')
    if not transitions:
        return finish('no_evidence')
    states, actions, labels = [], [], []
    for row in transitions:
        if time.monotonic()-start >= max_seconds:
            return finish('time_budget')
        if type(row) is not dict:
            return finish('invalid_evidence')
        s, o, a = row.get('state'), row.get('next_state'), row.get('action')
        if type(s) is not dict or type(o) is not dict or not _scalar(a):
            return finish('invalid_evidence')
        if len(s) > 64 or len(o) > 64:
            return finish('input_limit')
        if any(type(k) is not str or len(k)>128 for k in s):
            return finish('invalid_evidence')
        y = o.get(target_key)
        if not _scalar(y):
            return finish('invalid_target')
        states.append(s)
        actions.append(a)
        labels.append(y)
    if any(type(y) is not type(labels[0]) for y in labels):
        return finish('invalid_target')
    all_keys = sorted(set().union(*(s.keys() for s in states)))
    keys = [k for k in all_keys if all(k in s and _scalar(s[k]) and
            type(s[k]) is type(states[0].get(k)) for s in states)]
    excluded = tuple(k for k in all_keys if k not in keys)
    groups = {}
    for i, (s,a) in enumerate(zip(states,actions)):
        signature = (_token(a), *(_token(s[k]) for k in keys))
        groups.setdefault(signature, []).append(i)
    conflicts = tuple(tuple(ids) for ids in groups.values()
                      if len({_token(labels[i]) for i in ids}) > 1)
    base = _entropy(labels)
    def candidates():
        yield Feature('action', ())
        for k in keys:
            yield Feature('field', (k,))
        for a,b in itertools.combinations(keys,2):
            if type(states[0][a]) is not type(states[0][b]):
                continue
            yield Feature('equal',(a,b))
            if type(states[0][a]) in (int,float):
                for op in ('add','subtract','less'):
                    yield Feature(op,(a,b))
                for op in ('subtract','less'):
                    yield Feature(op,(b,a))
    for f in candidates():
        if time.monotonic()-start >= max_seconds:
            return finish('time_budget')
        if evaluated >= max_features:
            return finish('feature_budget')
        evaluated += 1
        buckets = {}
        try:
            for s,a,y in zip(states,actions,labels):
                buckets.setdefault(_token(f.evaluate(s,a)), []).append(y)
        except (ValueError, KeyError, OverflowError):
            continue
        n = len(labels)
        gain = max(0.0, base-sum(len(v)/n*_entropy(v) for v in buckets.values()))
        scores.append(FeatureScore(f,gain,len(buckets),sum(len(v)==1 for v in buckets.values())/n))
    return finish('conflicting_observations' if conflicts else 'completed')
