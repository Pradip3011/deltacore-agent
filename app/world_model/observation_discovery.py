"""V3.7 bounded, advisory discovery of additional pre-action information.

External adapters are trusted to supply authentic, historically aligned evidence.
This module cannot authenticate timestamps or prove causality. It never commits,
executes environment actions, or modifies the caller's history.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from app.world_model.feature_discovery import discover_features, _scalar, _token, _entropy


@dataclass(frozen=True)
class ObservationSource:
    source_id: str
    cost: float = 1.0


@dataclass(frozen=True)
class HistoricalObservation:
    source_id: str
    evidence_id: str
    phase: str
    value: Any


@dataclass(frozen=True)
class ObservationCandidate:
    candidate_id: str
    origin: str
    path: tuple[str, ...]
    values: tuple[Any, ...]
    information_gain_bits: float
    conflicts_before: int
    conflicts_after: int
    conflicting_pairs_before: int
    conflicting_pairs_after: int
    singleton_fraction: float


@dataclass(frozen=True)
class ObservationDiscoveryResult:
    reason: str
    candidates: tuple[ObservationCandidate, ...]
    excluded: tuple[tuple[str, str], ...]
    evaluated: int
    reserved_cost: float
    elapsed_sec: float
    baseline_conflicts: tuple[tuple[int, ...], ...]


def _number(v, upper):
    return type(v) in (int, float) and math.isfinite(v) and 0 < v <= upper


def _snapshot(value):
    nodes = 0
    def visit(v, depth):
        nonlocal nodes
        nodes += 1
        if nodes > 65536 or depth > 16:
            raise ValueError('Evidence size limit')
        if type(v) is dict:
            if len(v) > 256 or any(type(k) is not str or len(k)>128 for k in v):
                raise ValueError('Invalid mapping')
            for x in v.values(): visit(x, depth+1)
        elif type(v) is list:
            if len(v)>256: raise ValueError('List limit')
            for x in v: visit(x, depth+1)
        elif v is not None and not _scalar(v):
            raise ValueError('Invalid scalar')
    visit(value, 0)
    return copy.deepcopy(value)


def _identity(origin, path):
    payload = json.dumps([origin, list(path)], ensure_ascii=True, separators=(',', ':'))
    return 'obs-' + hashlib.sha256(payload.encode()).hexdigest()


class ObservationDiscovery:
    """Discover complete, typed candidate columns from historical pre-action inputs.

    Optional list_sources() returns a bounded list of ObservationSource objects.
    authorize(source) must return exactly True before read_source(source, ids,
    timeout_sec=...) is invoked. The reader returns HistoricalObservation records,
    one per unique caller-provided evidence_id, with phase='pre_action'. Cost is
    reserved before each read, including failed reads. Callbacks must be trusted,
    read-only and cooperative with deadlines. No current sensor backfilling.
    """
    def __init__(self, *, list_sources: Callable | None = None,
                 read_source: Callable | None = None, authorize: Callable | None = None,
                 max_depth=4, max_candidates=128, max_sources=16,
                 max_cost=16.0, max_seconds=20.0):
        for v, limit in ((max_depth, 12), (max_candidates, 1024), (max_sources, 128)):
            if type(v) is not int or not 1 <= v <= limit:
                raise ValueError('Invalid discovery limit')
        if not _number(max_cost, 1e9) or not _number(max_seconds, 60):
            raise ValueError('Invalid discovery budget')
        callbacks = (list_sources, read_source, authorize)
        if any(x is not None for x in callbacks) and not all(callable(x) for x in callbacks):
            raise ValueError('All source callbacks required')
        self.list_sources, self.read_source, self.authorize = callbacks
        self.max_depth, self.max_candidates, self.max_sources = max_depth, max_candidates, max_sources
        self.max_cost, self.max_seconds = max_cost, max_seconds

    def discover(self, history, target_key):
        start = time.monotonic()
        candidates, excluded = [], []
        evaluated = 0
        cost = 0.0
        conflicts = ()
        def remaining(): return self.max_seconds - (time.monotonic()-start)
        def finish(reason):
            ranked = sorted(candidates, key=lambda c: (c.conflicting_pairs_after,
                -c.information_gain_bits, c.singleton_fraction, len(c.path), c.candidate_id))
            return ObservationDiscoveryResult(reason, tuple(ranked), tuple(excluded),
                evaluated, cost, time.monotonic()-start, conflicts)
        if type(history) is not list or not 1 <= len(history) <= 256:
            return finish('invalid_evidence')
        try:
            rows = _snapshot(history)
            if type(target_key) is not str or not 1 <= len(target_key) <= 128:
                raise ValueError('Invalid target')
            base = discover_features(rows, target_key, max_seconds=min(60, max(0.000001, remaining())))
        except (ValueError, TypeError, KeyError, OverflowError):
            return finish('invalid_evidence')
        if remaining() <= 0: return finish('time_budget')
        # A partial baseline must not be treated as complete evidence.
        if base.reason not in ('completed', 'conflicting_observations'):
            return finish('baseline_' + base.reason)
        conflicts = base.conflicting_groups
        if not conflicts: return finish('no_conflicts')
        states = [r['state'] for r in rows]
        labels = [r['next_state'][target_key] for r in rows]
        def pairs(groups):
            return sum(sum(_token(labels[i]) != _token(labels[j])
                for pos, i in enumerate(g) for j in g[pos+1:]) for g in groups)
        before = pairs(conflicts)
        def evaluate(origin, path, values):
            nonlocal evaluated
            evaluated += 1
            cid = _identity(origin, path)
            if len(values)!=len(rows) or not all(_scalar(v) and type(v) is type(values[0]) for v in values):
                excluded.append((cid, 'incomplete_or_mixed_type')); return
            groups = []
            gain = 0.0
            for group in conflicts:
                buckets = {}
                for i in group: buckets.setdefault(_token(values[i]), []).append(i)
                gain += len(group)*_entropy([labels[i] for i in group])
                for ids in buckets.values():
                    gain -= len(ids)*_entropy([labels[i] for i in ids])
                    if len({_token(labels[i]) for i in ids}) > 1: groups.append(ids)
            after = pairs(groups)
            if after >= before:
                excluded.append((cid, 'no_conflict_reduction')); return
            counts = {}
            for v in values: counts[_token(v)] = counts.get(_token(v), 0)+1
            candidates.append(ObservationCandidate(cid, origin, path, tuple(values),
                max(0.0, gain/len(rows)), len(conflicts), len(groups), before, after,
                sum(n==1 for n in counts.values())/len(rows)))
        # Only nested dictionary paths in pre-action state. No list indexing,
        # outcome fields, row metadata or arbitrary code execution.
        def paths(obj, prefix=()):
            if remaining() <= 0: return
            if len(prefix)>=self.max_depth: return
            for key in sorted(obj):
                value = obj[key]
                path = prefix+(key,)
                if type(value) is dict: yield from paths(value, path)
                elif len(path)>1 and _scalar(value): yield path
        def lookup(state, path):
            for key in path:
                if type(state) is not dict or key not in state: return None
                state = state[key]
            return state
        for path in paths(states[0]):
            if remaining()<=0: return finish('time_budget')
            if evaluated>=self.max_candidates: return finish('candidate_budget')
            evaluate('nested', path, [lookup(s,path) for s in states])
        if remaining()<=0: return finish('time_budget')
        if self.list_sources is not None:
            ids = tuple(r.get('evidence_id') for r in rows)
            if not all(type(i) is str and 1<=len(i)<=128 for i in ids) or len(set(ids))!=len(ids):
                return finish('invalid_evidence_ids')
            try: sources = self.list_sources()
            except Exception: return finish('source_discovery_error')
            if remaining()<=0: return finish('time_budget')
            if type(sources) is not list or len(sources)>self.max_sources:
                return finish('source_budget_or_invalid')
            if any(type(s) is not ObservationSource or type(s.source_id) is not str
                   or not 1<=len(s.source_id)<=128 or not _number(s.cost,1e9) for s in sources):
                return finish('invalid_source')
            if len({s.source_id for s in sources})!=len(sources): return finish('duplicate_source')
            for source in sorted(sources, key=lambda s:s.source_id):
                if remaining()<=0: return finish('time_budget')
                if evaluated>=self.max_candidates: return finish('candidate_budget')
                if cost+source.cost>self.max_cost:
                    excluded.append((source.source_id,'cost_budget')); continue
                try: allowed = self.authorize(source) is True
                except Exception: allowed = False
                if remaining()<=0: return finish('time_budget')
                if not allowed:
                    excluded.append((source.source_id,'denied')); continue
                cost += source.cost
                try: records = self.read_source(source, ids, timeout_sec=remaining())
                except Exception:
                    excluded.append((source.source_id,'read_error')); continue
                if remaining()<=0: return finish('time_budget')
                if type(records) is not list or len(records)!=len(ids) or any(
                    type(r) is not HistoricalObservation or r.source_id!=source.source_id
                    or type(r.evidence_id) is not str or r.phase!='pre_action' for r in records):
                    excluded.append((source.source_id,'invalid_historical_records')); continue
                indexed = {r.evidence_id:r.value for r in records}
                if set(indexed)!=set(ids) or len(indexed)!=len(records):
                    excluded.append((source.source_id,'evidence_alignment_failed')); continue
                evaluate('source', (source.source_id,), [indexed[i] for i in ids])
        if remaining()<=0: return finish('time_budget')
        return finish('completed' if candidates else 'no_useful_candidate')
