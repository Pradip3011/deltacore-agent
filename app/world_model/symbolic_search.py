"""Bounded, deterministic AST hypothesis search. No provider calls or model commits."""
from __future__ import annotations

import ast
import copy
import hashlib
import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from app.world_model.verifier import verify_model_code


@dataclass(frozen=True)
class SearchResult:
    code: str | None
    tested: int
    reason: str
    elapsed_sec: float
    audit: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def fingerprint(tree: ast.AST) -> str:
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        if isinstance(node.slice.value, str):
            return node.slice.value
    return None


def _compatible(a: str, b: str, states: list[dict]) -> bool:
    return bool(states) and all(a in s and b in s and type(s[a]) is type(s[b])
                                and isinstance(s[a], (int, float, bool, str)) for s in states)


def _candidates(tree: ast.Module, states: list[dict]) -> Iterator[tuple[str, ast.Module]]:
    # Restrict edits to prediction function; goal logic is not verified by transition replay.
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == 'predict_next_state'), None)
    if fn is None:
        return
    nodes = list(ast.walk(tree))
    index = {id(n): i for i, n in enumerate(nodes)}
    # Only references in comparison expressions, not output dictionary keys.
    comparisons = [n for n in ast.walk(fn) if isinstance(n, ast.Compare)]
    refs = sorted({index[id(n)] for c in comparisons for n in ast.walk(c)
                   if _key(n) is not None and isinstance(n.ctx, ast.Load)})
    def edited(changes):
        result = copy.deepcopy(tree)
        copied = list(ast.walk(result))
        for i, attr, value in changes:
            setattr(copied[i], attr, copy.deepcopy(value))
        return ast.fix_missing_locations(result)
    # Paired substitutions preserve related dependencies. No field names are assumed.
    for i, j in itertools.combinations(refs, 2):
        a, b = _key(nodes[i]), _key(nodes[j])
        if a != b and _compatible(a, b, states):
            yield 'paired_reference_swap', edited([(i, 'slice', ast.Constant(b)), (j, 'slice', ast.Constant(a))])
    keys = sorted(k for k in states[0] if isinstance(k, str)) if states else []
    for i in refs:
        a = _key(nodes[i])
        for b in keys:
            if a != b and _compatible(a, b, states):
                yield 'reference_substitution', edited([(i, 'slice', ast.Constant(b))])
    for n in comparisons:
        for j, op in enumerate(n.ops):
            for cls in (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq):
                if isinstance(op, cls) or not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                    continue
                ops = copy.deepcopy(n.ops)
                ops[j] = cls()
                yield 'comparison_mutation', edited([(index[id(n)], 'ops', ops)])
    for n in ast.walk(fn):
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
            for cls in (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod):
                if not isinstance(n.op, cls):
                    yield 'arithmetic_mutation', edited([(index[id(n)], 'op', cls())])
        elif isinstance(n, ast.BoolOp):
            yield 'boolean_mutation', edited([(index[id(n)], 'op', ast.Or() if isinstance(n.op, ast.And) else ast.And())])
        elif isinstance(n, ast.Constant) and type(n.value) is int and abs(n.value) <= 1000000:
            for value in (n.value - 1, n.value + 1):
                yield 'constant_mutation', edited([(index[id(n)], 'value', value)])


def search_hypotheses(current_code: str, transitions: list[dict[str, Any]], *,
                      max_candidates: int = 32, max_seconds: float = 20.0,
                      sandbox_timeout_sec: float = 3.0,
                      verifier: Callable[..., Any] = verify_model_code) -> SearchResult:
    """Return first full-history verified mutation, never commit it.

    Budget is cooperative: the verifier must honor its timeout. Audit is in memory;
    caller owns durable logging and final independent verification.
    """
    import math
    if not 1 <= max_candidates <= 32 or not math.isfinite(max_seconds) or max_seconds <= 0 or not math.isfinite(sandbox_timeout_sec) or sandbox_timeout_sec <= 0:
        raise ValueError('Invalid symbolic search budget')
    start = time.monotonic()
    audit: list[dict[str, Any]] = []
    def finish(code, reason):
        return SearchResult(code, len(audit), reason, time.monotonic() - start, tuple(audit))
    if not transitions:
        return finish(None, 'no_evidence')
    if len(current_code) > 32000:
        return finish(None, 'source_limit')
    try:
        tree = ast.parse(current_code)
        if sum(1 for _ in ast.walk(tree)) > 1500:
            return finish(None, 'ast_limit')
    except (SyntaxError, ValueError, RecursionError):
        return finish(None, 'invalid_source')
    history = copy.deepcopy(transitions)
    states = [r['state'] for r in history]
    seen = {fingerprint(tree)}
    # Bound generation as well as sandbox invocations.
    for operator, candidate in itertools.islice(_candidates(tree, states), max_candidates * 8):
        remaining = max_seconds - (time.monotonic() - start)
        if remaining <= 0:
            return finish(None, 'time_budget')
        digest = fingerprint(candidate)
        if digest in seen:
            continue
        seen.add(digest)
        code = ast.unparse(candidate)
        result = verifier(code, copy.deepcopy(history), timeout_sec=min(remaining, sandbox_timeout_sec))
        passed = (result.passed is True and not result.timed_out and
                  result.passed_count == result.total_count == len(history))
        audit.append({'operator': operator, 'candidate_hash': digest, 'candidate_code': code,
                      'passed': passed, 'counterexample': result.first_failure_diff})
        if time.monotonic() - start > max_seconds:
            return finish(None, 'time_budget')
        if passed:
            return finish(code, 'verified')
        if len(audit) >= max_candidates:
            return finish(None, 'candidate_budget')
    return finish(None, 'search_exhausted')
