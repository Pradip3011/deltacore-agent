"""V3.7 governed, advisory expansion of historical input representations.

Discovery and expansion are separate from model adoption. Only pre-action
inputs are augmented; observed outputs are never fabricated. A successful
result is training evidence, not proof of generalization or source authenticity.
Callbacks are trusted and deadlines cooperative. No model or database writes.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from app.world_model.feature_discovery import discover_features, _scalar, _token
from app.world_model.observation_discovery import (
    ObservationDiscovery, ObservationDiscoveryResult, ObservationCandidate,
    HistoricalObservation, _snapshot, _identity,
)


@dataclass(frozen=True)
class RepresentationField:
    name: str
    origin: str
    path: tuple[str, ...]
    candidate_id: str
    value_type: str

    def apply(self, state: dict, *, observation: HistoricalObservation | None = None,
              evidence_id: str | None = None) -> dict:
        """Project a new pre-action state using this schema, without source I/O.

        For external sources the caller must obtain an authorized, authentic
        pre-action record for this particular observation. No historical value
        is reused or inferred. This method does not authorize source reads.
        """
        if type(state) is not dict:
            raise ValueError('Invalid state')
        result = _snapshot(state)
        if self.name in result or len(result) >= 64:
            raise ValueError('Field collision or state limit')
        if self.origin == 'nested':
            if observation is not None:
                raise ValueError('Unexpected source observation')
            value = result
            for key in self.path:
                if type(value) is not dict or key not in value:
                    raise ValueError('Missing nested observation')
                value = value[key]
        elif self.origin == 'source':
            if (type(observation) is not HistoricalObservation
                    or type(evidence_id) is not str or not 1 <= len(evidence_id) <= 128
                    or observation.evidence_id != evidence_id
                    or observation.source_id != self.path[0]
                    or observation.phase != 'pre_action'):
                raise ValueError('Invalid source observation alignment')
            value = observation.value
        else:
            raise ValueError('Unknown field origin')
        if not _scalar(value) or type(value).__name__ != self.value_type:
            raise ValueError('Invalid observation type')
        result[self.name] = value
        return result


@dataclass(frozen=True)
class ExpansionResult:
    reason: str
    field: RepresentationField | None
    history: tuple[dict, ...]
    original_digest: str | None
    expanded_digest: str | None
    conflicts_before: tuple[tuple[int, ...], ...]
    conflicts_after: tuple[tuple[int, ...], ...]
    conflicting_pairs_before: int
    conflicting_pairs_after: int
    discovery: ObservationDiscoveryResult | None
    rejected: tuple[tuple[str, str], ...]
    elapsed_sec: float

    @property
    def expanded(self) -> bool:
        return self.reason == 'completed' and self.field is not None


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _pairs(groups, rows, target):
    labels = [_token(r['next_state'][target]) for r in rows]
    return sum(labels[i] != labels[j] for group in groups
               for pos, i in enumerate(group) for j in group[pos+1:])


class RepresentationExpansion:
    """Select one candidate per invocation; never mutate input or commit a model.

    authorize(candidate) must return exactly True. Source read authorization is
    independently enforced by ObservationDiscovery. By default require complete
    conflict resolution and reject high-singleton candidates (ID-like features).
    Partial expansion can be explicitly enabled. No iterative source rereads.
    """
    def __init__(self, discovery: ObservationDiscovery, *, authorize: Callable,
                 require_full_resolution: bool = True,
                 max_singleton_fraction: float = 0.5,
                 min_information_gain: float = 1e-9,
                 max_seconds: float = 60.0):
        if not isinstance(discovery, ObservationDiscovery) or not callable(authorize):
            raise ValueError('Discovery and explicit authorization required')
        if type(require_full_resolution) is not bool:
            raise ValueError('Invalid resolution policy')
        for value, low, high in ((max_singleton_fraction, 0, 1),
                                 (min_information_gain, 0, 64),
                                 (max_seconds, 0, 120)):
            if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
                raise ValueError('Invalid expansion budget or threshold')
        if max_seconds == 0:
            raise ValueError('Invalid deadline')
        self.discovery = discovery
        self.authorize = authorize
        self.require_full_resolution = require_full_resolution
        self.max_singleton_fraction = max_singleton_fraction
        self.min_information_gain = min_information_gain
        self.max_seconds = max_seconds

    def expand(self, history: list[dict], target_key: str) -> ExpansionResult:
        start = time.monotonic()
        rows = []
        original_digest = None
        discovered = None
        before = ()
        before_pairs = 0
        rejected = []

        def remaining():
            return self.max_seconds - (time.monotonic() - start)

        def finish(reason, field=None, enriched=None, after=None, after_pairs=None):
            return ExpansionResult(reason, field, tuple(rows if enriched is None else enriched),
                original_digest, None if enriched is None else _digest(enriched),
                before, before if after is None else after, before_pairs,
                before_pairs if after_pairs is None else after_pairs,
                discovered, tuple(rejected), time.monotonic()-start)

        def check(data):
            return discover_features(data, target_key, max_features=4096,
                max_seconds=min(60.0, max(0.000001, remaining())))

        if type(history) is not list or not 1 <= len(history) <= 256:
            return finish('invalid_evidence')
        try:
            rows = _snapshot(history)
            original_digest = _digest(rows)
            baseline = check(rows)
        except (ValueError, TypeError, KeyError, OverflowError):
            return finish('invalid_evidence')
        if remaining() <= 0:
            return finish('time_budget')
        if baseline.reason not in ('completed', 'conflicting_observations'):
            return finish('baseline_' + baseline.reason)
        before = baseline.conflicting_groups
        before_pairs = _pairs(before, rows, target_key)
        if not before:
            return finish('no_conflicts')
        try:
            # A fresh discovery on this exact snapshot avoids stale positional
            # candidate columns being applied to a different history.
            discovered = self.discovery.discover(_snapshot(rows), target_key)
        except Exception:
            return finish('discovery_error')
        if remaining() <= 0:
            return finish('time_budget')
        if type(discovered) is not ObservationDiscoveryResult:
            return finish('invalid_discovery')
        if discovered.reason != 'completed':
            return finish('discovery_' + discovered.reason)
        if discovered.baseline_conflicts != before:
            return finish('baseline_mismatch')
        occupied = set().union(*(set(r['state']) | set(r['next_state']) for r in rows))
        for candidate in discovered.candidates:
            if remaining() <= 0:
                return finish('time_budget')
            if type(candidate) is not ObservationCandidate:
                return finish('invalid_candidate')
            cid = candidate.candidate_id
            def reject(reason):
                rejected.append((cid, reason))
            if (candidate.origin not in ('nested', 'source') or type(candidate.path) is not tuple
                    or not candidate.path or any(type(k) is not str or len(k)>128 for k in candidate.path)
                    or (candidate.origin == 'nested' and len(candidate.path)<2)
                    or (candidate.origin == 'source' and len(candidate.path)!=1)
                    or cid != _identity(candidate.origin, candidate.path)
                    or type(candidate.values) is not tuple or len(candidate.values)!=len(rows)
                    or not all(_scalar(v) and type(v) is type(candidate.values[0]) for v in candidate.values)):
                reject('invalid_candidate'); continue
            if (not math.isfinite(candidate.information_gain_bits)
                    or candidate.information_gain_bits < self.min_information_gain
                    or not 0 <= candidate.singleton_fraction <= self.max_singleton_fraction):
                reject('candidate_policy'); continue
            name = 'obs_' + cid.removeprefix('obs-')
            if name in occupied or name == target_key or any(len(r['state'])>=64 for r in rows):
                reject('field_collision_or_limit'); continue
            field = RepresentationField(name, candidate.origin, candidate.path, cid,
                                        type(candidate.values[0]).__name__)
            try:
                allowed = self.authorize(candidate) is True
            except Exception:
                allowed = False
            if remaining() <= 0:
                return finish('time_budget')
            if not allowed:
                reject('denied'); continue
            try:
                enriched = _snapshot(rows)
                for row, value in zip(enriched, candidate.values):
                    if field.origin == 'nested':
                        state = field.apply(row['state'])
                        if _token(state[name]) != _token(value):
                            raise ValueError('Nested evidence mismatch')
                    else:
                        # Values were aligned by the trusted discovery adapter.
                        state = dict(row['state'])
                        state[name] = value
                    row['state'] = state
                verification = check(enriched)
            except (ValueError, TypeError, KeyError, OverflowError):
                reject('projection_error'); continue
            if remaining() <= 0:
                return finish('time_budget')
            if verification.reason not in ('completed', 'conflicting_observations'):
                reject('verification_' + verification.reason); continue
            after = verification.conflicting_groups
            after_pairs = _pairs(after, enriched, target_key)
            if after_pairs >= before_pairs or (self.require_full_resolution and after_pairs):
                reject('insufficient_conflict_reduction'); continue
            if (candidate.conflicting_pairs_before != before_pairs
                    or candidate.conflicting_pairs_after != after_pairs):
                reject('conflict_score_mismatch'); continue
            # Verify exact preservation, including row metadata and outputs.
            restored = _snapshot(enriched)
            for row in restored:
                del row['state'][name]
            if _digest(restored) != original_digest or _digest(history) != original_digest:
                return finish('evidence_changed')
            return finish('completed', field, enriched, after, after_pairs)
        return finish('no_eligible_candidate')
