"""Bounded advisory pool of competing world models. No commits or provider calls."""
from __future__ import annotations

import ast
import copy
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping
from types import MappingProxyType

from app.world_model.semantic_normalizer import semantic_identity, state_in_domain

from app.world_model.verifier import verify_model_code, predict_with_model


@dataclass(frozen=True)
class Hypothesis:
    fingerprint: str
    code: str
    complexity: int


@dataclass(frozen=True)
class PoolUpdate:
    accepted: tuple[str, ...]
    rejected: tuple[str, ...]
    unresolved: tuple[str, ...]
    reason: str
    semantic_duplicates: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Disagreement:
    groups: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]
    predictions: tuple[dict[str, Any], ...]

    @property
    def disagrees(self) -> bool:
        return len(self.groups) > 1


class HypothesisPool:
    """Single-owner, in-memory pool; caller owns evidence and durable audit.

    All retained models are replayed on the complete supplied history during
    update. An incomplete replay removes a model from the verified pool but
    does not classify it as falsified. Semantic merging requires an explicit domain, never inferred from samples.
    Caller must enforce that domain after model commitment as well.
    Deadlines are cooperative and require timeout-aware injected functions.
    """

    def __init__(self, *, max_hypotheses: int = 32, max_seconds: float = 20.0,
                 sandbox_timeout_sec: float = 3.0,
                 verifier: Callable[..., Any] = verify_model_code,
                 predictor: Callable[..., Any] = predict_with_model,
                 semantic_domain: Mapping[str, str] | None = None):
        if (type(max_hypotheses) is not int or not 1 <= max_hypotheses <= 64
                or not math.isfinite(max_seconds) or max_seconds <= 0
                or not math.isfinite(sandbox_timeout_sec) or sandbox_timeout_sec <= 0):
            raise ValueError('Invalid pool budget')
        self.max_hypotheses = max_hypotheses
        self.max_seconds = max_seconds
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self._verifier = verifier
        self._predictor = predictor
        fields = dict(semantic_domain) if semantic_domain is not None else {}
        state_in_domain({}, fields)  # validate the contract even before evidence
        self._semantic_domain = MappingProxyType(fields)
        self._items: tuple[Hypothesis, ...] = ()

    @property
    def semantic_domain(self) -> Mapping[str, str]:
        return self._semantic_domain

    def _semantic_key(self, h: Hypothesis) -> str:
        if not self._semantic_domain:
            return h.fingerprint
        return semantic_identity(h.code, self._semantic_domain).fingerprint

    @property
    def hypotheses(self) -> tuple[Hypothesis, ...]:
        return self._items

    @property
    def ambiguous(self) -> bool:
        return len(self._items) > 1

    @staticmethod
    def _parse(code: str) -> Hypothesis:
        if type(code) is not str or len(code) > 32000:
            raise ValueError('Invalid model source')
        tree = ast.parse(code)
        complexity = sum(1 for _ in ast.walk(tree))
        if complexity > 1500:
            raise ValueError('AST limit')
        digest = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
        return Hypothesis(digest, code, complexity)

    def update(self, candidates: Iterable[str], transitions: list[dict[str, Any]]) -> PoolUpdate:
        if not transitions or len(transitions) > 256:
            raise ValueError('Expected 1..256 complete historical transitions')
        if any(type(r) is not dict or type(r.get('state')) is not dict
               or type(r.get('next_state')) is not dict or 'action' not in r for r in transitions):
            raise ValueError('Malformed transition')
        deadline = time.monotonic() + self.max_seconds
        history = copy.deepcopy(transitions)
        pending = {h.fingerprint: h for h in self._items}
        reason = 'complete'
        # Bound raw candidate consumption, including duplicates and invalid inputs.
        from itertools import islice
        for i, code in enumerate(islice(candidates, self.max_hypotheses * 4 + 1)):
            if time.monotonic() >= deadline:
                reason = 'time_budget'; break
            if i >= self.max_hypotheses * 4:
                reason = 'generation_budget'; break
            try:
                h = self._parse(code)
            except (SyntaxError, ValueError, TypeError, RecursionError):
                continue
            pending.setdefault(h.fingerprint, h)
        ranked = sorted(pending.values(), key=lambda h: (h.complexity, h.fingerprint))
        accepted, rejected, unresolved = [], [], []
        duplicates = []
        representatives = {}
        if self._semantic_domain and any(
                not state_in_domain(r[key], self._semantic_domain)
                for r in history for key in ('state', 'next_state')):
            self._items = ()
            return PoolUpdate((), (), tuple(h.fingerprint for h in ranked), 'domain_violation')
        for h in ranked:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (not self._semantic_domain and len(accepted) >= self.max_hypotheses):
                unresolved.append(h.fingerprint)
                reason = 'time_budget' if remaining <= 0 else 'capacity_budget'
                continue
            try:
                r = self._verifier(h.code, copy.deepcopy(history), timeout_sec=min(remaining, self.sandbox_timeout_sec))
                if time.monotonic() >= deadline or r.timed_out:
                    unresolved.append(h.fingerprint)
                elif r.passed is True and r.passed_count == r.total_count == len(history):
                    key = self._semantic_key(h)
                    if time.monotonic() >= deadline:
                        unresolved.append(h.fingerprint)
                        reason = 'time_budget'
                    elif key in representatives:
                        duplicates.append((h.fingerprint, representatives[key]))
                    elif len(accepted) >= self.max_hypotheses:
                        unresolved.append(h.fingerprint)
                        reason = 'capacity_budget'
                    else:
                        accepted.append(h)
                        representatives[key] = h.fingerprint
                elif r.passed is False and r.total_count == len(history) and 0 <= r.passed_count < r.total_count:
                    rejected.append(h.fingerprint)
                else:
                    unresolved.append(h.fingerprint)
            except Exception:
                unresolved.append(h.fingerprint)
        self._items = tuple(accepted)
        if unresolved and reason == 'complete':
            reason = 'verification_incomplete'
        return PoolUpdate(tuple(h.fingerprint for h in accepted), tuple(rejected), tuple(unresolved), reason, tuple(duplicates))

    def disagreement(self, state: dict[str, Any], action: Any) -> Disagreement:
        """Predict a proposed observation without executing an environment action."""
        if self._semantic_domain and not state_in_domain(state, self._semantic_domain):
            return Disagreement((), tuple(h.fingerprint for h in self._items), ())
        deadline = time.monotonic() + self.max_seconds
        groups: list[list[str]] = []
        predictions: list[dict[str, Any]] = []
        unresolved = []
        for h in self._items:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                unresolved.append(h.fingerprint); continue
            try:
                result = self._predictor(h.code, copy.deepcopy(state), copy.deepcopy(action), timeout_sec=min(remaining, self.sandbox_timeout_sec))
                if type(result) is not dict or time.monotonic() >= deadline:
                    raise ValueError('Invalid or late prediction')
                if self._semantic_domain and not state_in_domain(result, self._semantic_domain):
                    raise ValueError('Predicted state outside semantic domain')
                # Match the existing verifier's dictionary equality semantics.
                index = next((i for i, p in enumerate(predictions) if p == result), None)
                if index is None:
                    predictions.append(copy.deepcopy(result))
                    groups.append([h.fingerprint])
                else:
                    groups[index].append(h.fingerprint)
            except Exception:
                unresolved.append(h.fingerprint)
        return Disagreement(tuple(tuple(g) for g in groups), tuple(unresolved), tuple(predictions))
