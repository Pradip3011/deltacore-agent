"""Opt-in bounded synthesis of direct Boolean output expressions.

No execution of generated expressions outside the existing verifier. Observational
 equivalence is used for pruning, not as proof of general equivalence.
"""
from __future__ import annotations

import ast
import copy
import itertools
import math
import operator
import time
from typing import Any, Callable
from dataclasses import dataclass

from app.world_model.symbolic_search import SearchResult, fingerprint
from app.world_model.verifier import verify_model_code
from app.world_model.semantic_normalizer import semantic_identity, state_in_domain
from typing import Mapping


@dataclass(frozen=True)
class SynthesisPoolResult:
    candidates: tuple[str, ...]
    tested: int
    reason: str
    elapsed_sec: float
    audit: tuple[dict[str, Any], ...]

    semantic_duplicates: tuple[tuple[str, str], ...] = ()

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1


def _synthesize(current_code: str, transitions: list[dict[str, Any]], *,
                          max_candidates: int = 32, max_seconds: float = 20.0,
                          sandbox_timeout_sec: float = 3.0,
                          max_expressions: int = 4096,
                          verifier: Callable[..., Any] = verify_model_code,
                          collect: bool = False, max_hypotheses: int = 8,
                          variants_per_vector: int = 4,
                          semantic_domain: Mapping[str, str] | None = None) -> SearchResult | SynthesisPoolResult:
    """Return an advisory verified candidate; never mutate inputs or commit.

    Supports one direct return dictionary in predict_next_state, replacing one
    explicit Boolean output at a time. Grammar: scalar features, numeric 0/1,
    one arithmetic operation, comparisons, NOT and binary AND/OR. Finite search,
    not complete program synthesis. Deadline is cooperative.
    """
    if (type(max_candidates) is not int or not 1 <= max_candidates <= 32
            or type(max_expressions) is not int or not 1 <= max_expressions <= 8192
            or not math.isfinite(max_seconds) or max_seconds <= 0
            or not math.isfinite(sandbox_timeout_sec) or sandbox_timeout_sec <= 0):
        raise ValueError('Invalid synthesis budget')
    start = time.monotonic()
    audit = []
    semantic_duplicates = []
    domain = dict(semantic_domain) if semantic_domain is not None else None
    generated = 0
    accepted = []
    if type(max_hypotheses) is not int or not 1 <= max_hypotheses <= 32 or type(variants_per_vector) is not int or not 1 <= variants_per_vector <= 8:
        raise ValueError("Invalid pool synthesis budget")
    def finish(code, reason):
        if collect:
            ranked = sorted(accepted, key=lambda c: (sum(1 for _ in ast.walk(ast.parse(c))), fingerprint(ast.parse(c))))
            return SynthesisPoolResult(tuple(ranked), len(audit), reason, time.monotonic()-start, tuple(audit), tuple(semantic_duplicates))
        return SearchResult(code, len(audit), reason, time.monotonic()-start, tuple(audit))
    def remaining():
        return max_seconds - (time.monotonic()-start)
    if not transitions:
        return finish(None, 'no_evidence')
    if len(transitions) > 256 or len(current_code) > 32000:
        return finish(None, 'input_limit')
    try:
        tree = ast.parse(current_code)
        if sum(1 for _ in ast.walk(tree)) > 1500:
            return finish(None, 'ast_limit')
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'predict_next_state')
        # Restrict scope: no ambiguous local bindings or multiple return paths.
        if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return) or not isinstance(fn.body[0].value, ast.Dict) or len(fn.args.args) != 2 or fn.args.posonlyargs:
            return finish(None, 'unsupported_model_shape')
        state_name = fn.args.args[0].arg
        states = [r['state'] for r in transitions]
        outputs = [r['next_state'] for r in transitions]
        if any(type(s) is not dict or len(s) > 64 for s in states + outputs):
            return finish(None, 'input_limit')
        targets = [(i,k.value) for i,k in enumerate(fn.body[0].value.keys)
                   if isinstance(k, ast.Constant) and isinstance(k.value,str)
                   and all(type(o.get(k.value)) is bool for o in outputs)]
    except (SyntaxError, ValueError, RecursionError, StopIteration, KeyError, TypeError):
        return finish(None, 'invalid_or_unsupported_input')
    if not targets:
        return finish(None, 'no_boolean_output')
    if domain is not None and not all(state_in_domain(s, domain) for s in states):
        return finish(None, 'semantic_domain_violation')
    semantic_seen = {}
    if domain is not None:
        identity = semantic_identity(current_code, domain)
        semantic_seen[identity.fingerprint] = identity.structural_fingerprint
    # Each expression carries its vector of observed values. No eval/exec.
    nums, strings, bools = [], [], []
    def scalar(v):
        return (type(v) is bool or (type(v) is int and abs(v)<=10**9)
                or (type(v) is float and math.isfinite(v) and abs(v)<=10**9)
                or (type(v) is str and len(v)<=256))
    keys = sorted(k for k in states[0] if type(k) is str and len(k)<=128)
    for k in keys:
        vals = tuple(s.get(k) for s in states)
        if not all(scalar(v) and type(v) is type(vals[0]) for v in vals):
            continue
        node = ast.Subscript(value=ast.Name(id=state_name,ctx=ast.Load()),slice=ast.Constant(k),ctx=ast.Load())
        (bools if type(vals[0]) is bool else strings if type(vals[0]) is str else nums).append((node,vals))
    for v in (0,1):
        nums.append((ast.Constant(v),(v,)*len(states)))
    for v in (False,True):
        bools.append((ast.Constant(v),(v,)*len(states)))
    # Keep lowest-complexity representative per observed Boolean vector.
    seen_vectors = {}
    seen_expressions = set()
    pool = []
    seen_models = {fingerprint(tree)}
    class Budget(Exception):
        pass
    def tick():
        nonlocal generated
        if remaining() <= 0:
            raise Budget('time_budget')
        if generated >= max_expressions:
            raise Budget('expression_budget')
        generated += 1
    def consider(node, vals):
        tick()
        if collect:
            expression_id = fingerprint(node)
            if expression_id in seen_expressions:
                return None
            seen_expressions.add(expression_id)
        count = seen_vectors.get(vals, 0)
        if not collect and count:
            return None
        # In collection mode verify matching expressions even if their
        # training vector is already represented. Bound composition seeds.
        if count < (variants_per_vector if collect else 1):
            seen_vectors[vals] = count + 1
            if len(pool) < 128:
                pool.append((node,vals))
        for idx,key in targets:
            if vals != tuple(o[key] for o in outputs):
                continue
            candidate = copy.deepcopy(tree)
            f = next(n for n in candidate.body if isinstance(n,ast.FunctionDef) and n.name=='predict_next_state')
            f.body[0].value.values[idx] = copy.deepcopy(node)
            candidate = ast.fix_missing_locations(candidate)
            digest = fingerprint(candidate)
            if digest in seen_models:
                continue
            seen_models.add(digest)
            if remaining() <= 0:
                raise Budget('time_budget')
            code = ast.unparse(candidate)
            semantic_key = None
            if domain is not None:
                identity = semantic_identity(code, domain)
                semantic_key = identity.fingerprint
                if semantic_key in semantic_seen:
                    semantic_duplicates.append((digest, semantic_seen[semantic_key]))
                    continue
            try:
                result = verifier(code, copy.deepcopy(transitions), timeout_sec=min(remaining(),sandbox_timeout_sec))
                passed = (result.passed is True and not result.timed_out and result.passed_count == result.total_count == len(transitions) and remaining() > 0)
                counterexample = result.first_failure_diff
            except Exception as exc:
                if not collect:
                    raise
                passed = False
                counterexample = 'verification_error:' + type(exc).__name__
            audit.append({'operator':'expression_synthesis','candidate_hash':digest,'candidate_code':code,'passed':passed,'counterexample':counterexample,'output_key':key})
            if remaining() <= 0:
                raise Budget('time_budget')
            if passed:
                if not collect:
                    return code
                accepted.append(code)
                if semantic_key is not None:
                    semantic_seen[semantic_key] = digest
                if len(accepted) >= max_hypotheses:
                    raise Budget('hypothesis_budget')
            if len(audit)>=max_candidates:
                raise Budget('candidate_budget')
        return None
    comparisons = ((ast.Lt,operator.lt),(ast.LtE,operator.le),(ast.Eq,operator.eq),(ast.NotEq,operator.ne),(ast.Gt,operator.gt),(ast.GtE,operator.ge))
    def compare(left,right,ops):
        for cls,op in ops:
            code = consider(ast.Compare(left=left[0],ops=[cls()],comparators=[right[0]]),tuple(op(a,b) for a,b in zip(left[1],right[1])))
            if code:
                return code
    try:
        for node,vals in bools:
            code=consider(node,vals)
            if code: return finish(code,'verified')
        for group,ops in ((nums,comparisons),(strings,comparisons[2:4])):
            for left,right in itertools.combinations(group,2):
                code=compare(left,right,ops)
                if code: return finish(code,'verified')
        # Compose simple predicates before expanding arithmetic.
        def compose(items):
            for node,vals in items:
                code=consider(ast.UnaryOp(op=ast.Not(),operand=node),tuple(not v for v in vals))
                if code: return code
            for left,right in itertools.combinations(items,2):
                for cls,op in ((ast.And,operator.and_),(ast.Or,operator.or_)):
                    code=consider(ast.BoolOp(op=cls(),values=[left[0],right[0]]),tuple(op(a,b) for a,b in zip(left[1],right[1])))
                    if code: return code
        code=compose(tuple(pool))
        if code: return finish(code,'verified')
        for left,right in itertools.product(nums,repeat=2):
            for cls,op in ((ast.Add,operator.add),(ast.Sub,operator.sub),(ast.Mult,operator.mul),(ast.Mod,operator.mod),(ast.FloorDiv,operator.floordiv)):
                tick()
                try:
                    vals=tuple(op(a,b) for a,b in zip(left[1],right[1]))
                except (ArithmeticError,ValueError):
                    continue
                if not all(scalar(v) for v in vals): continue
                term=(ast.BinOp(left=left[0],op=cls(),right=right[0]),vals)
                for other in nums:
                    code=compare(term,other,comparisons)
                    if code: return finish(code,'verified')
        code=compose(tuple(pool))
        if code: return finish(code,'verified')
    except Budget as exc:
        return finish(None,str(exc))
    return finish(None,'search_exhausted')


def synthesize_hypotheses(current_code: str, transitions: list[dict[str, Any]], *,
                          max_candidates: int = 32, max_seconds: float = 20.0,
                          sandbox_timeout_sec: float = 3.0, max_expressions: int = 4096,
                          verifier: Callable[..., Any] = verify_model_code) -> SearchResult:
    """Legacy first-verified advisory search."""
    return _synthesize(current_code, transitions, max_candidates=max_candidates,
                       max_seconds=max_seconds, sandbox_timeout_sec=sandbox_timeout_sec,
                       max_expressions=max_expressions, verifier=verifier)


def synthesize_hypothesis_pool(current_code: str, transitions: list[dict[str, Any]], *,
                               max_candidates: int = 32, max_seconds: float = 20.0,
                               sandbox_timeout_sec: float = 3.0, max_expressions: int = 4096,
                               max_hypotheses: int = 8, variants_per_vector: int = 4,
                               verifier: Callable[..., Any] = verify_model_code,
                               semantic_domain: Mapping[str, str] | None = None) -> SynthesisPoolResult:
    """Collect distinct verified alternatives (optionally domain-semantic); never authorize a commit.

    Candidate sources can be passed to HypothesisPool.update for fresh replay.
    The caller must enforce the explicit semantic domain on future inputs.
    A budget stop is not proof of completeness or uniqueness. The current model
    is excluded, as in legacy mutation search. Caller may replay it separately.
    """
    return _synthesize(current_code, transitions, max_candidates=max_candidates,
                       max_seconds=max_seconds, sandbox_timeout_sec=sandbox_timeout_sec,
                       max_expressions=max_expressions, verifier=verifier, collect=True,
                       max_hypotheses=max_hypotheses, variants_per_vector=variants_per_vector,
                        semantic_domain=semantic_domain)
