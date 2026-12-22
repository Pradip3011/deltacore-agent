"""DeltaCore V3.6.2: bounded, advisory symbolic recovery of an exhausted pool.

Single-owner session. No environment actions, provider calls, or model commits.
The caller owns durable evidence, audit persistence and exploration resumption.
Deadlines are cooperative; a late pool update is not permission to resume.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

from app.world_model.expression_synthesis import synthesize_hypothesis_pool
from app.world_model.experiment_planner import ExperimentProposal, _snapshot
from app.world_model.hypothesis_pool import HypothesisPool, PoolUpdate
from app.world_model.semantic_normalizer import state_in_domain
from app.world_model.verifier import verify_model_code


@dataclass(frozen=True)
class RecoveryResult:
    reason: str
    hypothesis_ids: tuple[str, ...]
    attempts: int
    candidates_tested: int
    elapsed_sec: float
    audit: tuple[dict[str, Any], ...]

    @property
    def recovered(self) -> bool:
        return self.reason == 'recovered' and bool(self.hypothesis_ids)


def _fingerprint(code: str) -> str:
    if type(code) is not str or len(code) > 32000:
        raise ValueError('Invalid model source')
    tree = ast.parse(code)
    if sum(1 for _ in ast.walk(tree)) > 1500:
        raise ValueError('AST limit')
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _history(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if type(rows) is not list or not 1 <= len(rows) <= 256:
        raise ValueError('Expected 1..256 historical observations')
    result = []
    for row in rows:
        if type(row) is not dict or not {'state', 'action', 'next_state'} <= row.keys():
            raise ValueError('Malformed observation')
        p = _snapshot(ExperimentProposal('recovery-input', row['state'], row['action']))
        n = _snapshot(ExperimentProposal('recovery-output', row['next_state'], None))
        result.append({'state': p.state, 'action': p.action, 'next_state': n.state})
    return result


class HypothesisRecovery:
    """Recover only after a complete, resolved falsification of the prior pool.

    Supply the exact prior model sources and the PoolUpdate that emptied the pool.
    One instance shares attempt, candidate and time budgets across recovery calls.
    A successful result is advisory; even a unique survivor is not a commit.
    """

    def __init__(self, pool: HypothesisPool, *, max_attempts: int = 3,
                 max_candidates: int = 32, max_hypotheses: int = 8,
                 max_expressions: int = 8192, max_seconds: float = 120.0,
                 sandbox_timeout_sec: float = 5.0):
        if not isinstance(pool, HypothesisPool):
            raise TypeError('Expected HypothesisPool')
        for value, upper in ((max_attempts, 16), (max_candidates, 32),
                             (max_hypotheses, min(32, pool.max_hypotheses)),
                             (max_expressions, 8192)):
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError('Invalid recovery budget')
        for value, upper in ((max_seconds, 300), (sandbox_timeout_sec, 60)):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= upper:
                raise ValueError('Invalid recovery deadline')
        self.pool = pool
        self.max_attempts = max_attempts
        self.max_candidates = max_candidates
        self.max_hypotheses = max_hypotheses
        self.max_expressions = max_expressions
        self.max_seconds = float(max_seconds)
        self.sandbox_timeout_sec = float(sandbox_timeout_sec)
        self.attempts = 0
        self.candidates_tested = 0
        self._started: float | None = None
        self._rejected: set[str] = set()
        self._previous_history: list[dict[str, Any]] = []
        self._blocked = False

    def recover(self, prior_codes: list[str] | tuple[str, ...],
                history: list[dict[str, Any]], *, exhaustion: PoolUpdate,
                max_seconds: float | None = None) -> RecoveryResult:
        start = time.monotonic()
        audit: list[dict[str, Any]] = []

        def finish(reason: str) -> RecoveryResult:
            return RecoveryResult(reason, tuple(h.fingerprint for h in self.pool.hypotheses),
                                  self.attempts, self.candidates_tested,
                                  time.monotonic() - start, tuple(copy.deepcopy(audit)))

        if self._blocked:
            return finish('recovery_blocked')
        if self.pool.hypotheses:
            return finish('pool_not_exhausted')
        if (not isinstance(exhaustion, PoolUpdate) or exhaustion.reason != 'complete'
                or exhaustion.accepted or exhaustion.unresolved or not exhaustion.rejected):
            return finish('exhaustion_not_confirmed')
        try:
            if type(prior_codes) not in (list, tuple) or not 1 <= len(prior_codes) <= 64:
                raise ValueError('Invalid prior sources')
            sources = {_fingerprint(code): code for code in prior_codes}
            if set(sources) != set(exhaustion.rejected):
                return finish('exhaustion_source_mismatch')
            evidence = _history(history)
            if self._previous_history and (len(evidence) <= len(self._previous_history)
                    or evidence[:len(self._previous_history)] != self._previous_history):
                return finish('history_not_extended')
            domain = dict(self.pool.semantic_domain)
            if domain and any(not state_in_domain(row[key], domain)
                              for row in evidence for key in ('state', 'next_state')):
                return finish('domain_violation')
            if max_seconds is not None and (type(max_seconds) not in (int, float)
                    or not math.isfinite(max_seconds) or max_seconds <= 0):
                raise ValueError('Invalid call deadline')
        except (ValueError, TypeError, SyntaxError, RecursionError, KeyError):
            return finish('invalid_input')

        if self._started is None:
            self._started = start
        deadline = min(self._started + self.max_seconds,
                       start + (max_seconds if max_seconds is not None else self.max_seconds))

        def remaining() -> float:
            return deadline - time.monotonic()

        if self.attempts >= self.max_attempts:
            return finish('attempt_budget')
        if self.candidates_tested >= self.max_candidates:
            return finish('candidate_budget')
        if remaining() <= 0:
            return finish('time_budget')

        # Do not trust an exhaustion record alone: independently replay each
        # prior source and require an actual, resolved prediction failure.
        for digest, code in sorted(sources.items()):
            if remaining() <= 0:
                return finish('time_budget')
            try:
                r = verify_model_code(code, copy.deepcopy(evidence),
                                      timeout_sec=min(remaining(), self.sandbox_timeout_sec))
                falsified = (r.passed is False and not r.timed_out
                             and r.total_count == len(evidence)
                             and 0 <= r.passed_count < r.total_count)
            except Exception:
                falsified = False
            if remaining() <= 0:
                return finish('time_budget')
            if not falsified:
                return finish('exhaustion_replay_incomplete')
            audit.append({'event': 'prior_falsified', 'fingerprint': digest})

        self._rejected.update(sources)
        self._previous_history = copy.deepcopy(evidence)
        # Deterministic template order; never inject a replacement expression.
        templates = sorted(sources.items(), key=lambda item: (
            sum(1 for _ in ast.walk(ast.parse(item[1]))), item[0]))
        candidates: dict[str, str] = {}
        for digest, template in templates:
            if self.attempts >= self.max_attempts or self.candidates_tested >= self.max_candidates:
                break
            # Pool.update has its own fixed deadline. Reserve its full budget.
            available = remaining() - self.pool.max_seconds
            if available <= 0:
                break
            self.attempts += 1
            allowance = self.max_candidates - self.candidates_tested
            try:
                search = synthesize_hypothesis_pool(
                    template, copy.deepcopy(evidence), max_candidates=allowance,
                    max_hypotheses=self.max_hypotheses,
                    max_expressions=self.max_expressions, max_seconds=available,
                    sandbox_timeout_sec=min(available, self.sandbox_timeout_sec),
                    semantic_domain=domain or None)
                self.candidates_tested += search.tested
                audit.append({'event': 'synthesis', 'template': digest,
                              'reason': search.reason, 'tested': search.tested,
                              'semantic_duplicates': search.semantic_duplicates,
                              'details': search.audit})
                for code in search.candidates:
                    key = _fingerprint(code)
                    if key not in self._rejected:
                        candidates.setdefault(key, code)
                    if len(candidates) >= self.max_hypotheses:
                        break
            except Exception as exc:
                audit.append({'event': 'synthesis_error', 'type': type(exc).__name__})
                return finish('synthesis_error')
            if len(candidates) >= self.max_hypotheses:
                break

        if remaining() <= 0:
            return finish('time_budget')
        if not candidates:
            if remaining() <= self.pool.max_seconds:
                return finish('time_budget')
            if self.candidates_tested >= self.max_candidates:
                return finish('candidate_budget')
            if self.attempts >= self.max_attempts:
                return finish('attempt_budget')
            return finish('no_verified_replacements')
        if remaining() < self.pool.max_seconds:
            return finish('time_budget')
        if self.pool.hypotheses:
            return finish('pool_changed')
        try:
            update = self.pool.update(list(candidates.values()), copy.deepcopy(evidence))
        except Exception as exc:
            self._blocked = True
            audit.append({'event': 'pool_error', 'type': type(exc).__name__})
            return finish('pool_update_error')
        self._rejected.update(update.rejected)
        audit.append({'event': 'pool_replay', 'reason': update.reason,
                      'accepted': update.accepted, 'rejected': update.rejected,
                      'unresolved': update.unresolved,
                      'semantic_duplicates': update.semantic_duplicates})
        if remaining() <= 0 or update.reason != 'complete' or update.unresolved:
            # The public pool API may retain verified subsets on incomplete
            # replay. Block this session; caller must not resume on this result.
            self._blocked = True
            return finish('time_budget' if remaining() <= 0 else 'pool_replay_incomplete')
        if not self.pool.hypotheses:
            return finish('no_verified_replacements')
        return finish('recovered')
