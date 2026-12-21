"""Conservative, domain-scoped semantic identity for direct world models.

Keys are advisory equivalence certificates, not verification or commit authority.
The caller must enforce the declared domain on every prediction and execution
state (including future states). Historical samples alone cannot prove a domain.
Unsupported syntax falls back to structural identity. No generated code executes.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping

_DOMAINS = frozenset({'finite_number', 'bool', 'str'})

@dataclass(frozen=True)
class SemanticIdentity:
    fingerprint: str
    structural_fingerprint: str
    domain: tuple[tuple[str, str], ...]
    transformations: int
    reason: str


def _domain(fields: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    if len(fields) > 64 or any(type(k) is not str or not k or len(k) > 128
                              or type(v) is not str or v not in _DOMAINS
                              for k, v in fields.items()):
        raise ValueError('Invalid semantic domain')
    return tuple(sorted(fields.items()))


def state_in_domain(state: dict, fields: Mapping[str, str]) -> bool:
    """Check explicit required fields; extra fields are allowed."""
    domain = _domain(fields)
    if type(state) is not dict:
        return False
    for key, kind in domain:
        if key not in state:
            return False
        value = state[key]
        if kind == 'finite_number':
            if not (type(value) is int or
                    (type(value) is float and math.isfinite(value))):
                return False
        elif type(value) is not {'bool': bool, 'str': str}[kind]:
            return False
    return True


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=True,
                                    separators=(',', ':')).encode()).hexdigest()


class _Normalize(ast.NodeTransformer):
    def __init__(self, state_name: str, fields: dict[str, str]):
        self.state_name = state_name
        self.fields = fields
        self.changes = 0

    def kind(self, node):
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) is bool: return 'bool'
            if type(v) is str: return 'str'
            if type(v) is int or (type(v) is float and math.isfinite(v)):
                return 'finite_number'
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == self.state_name and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is str):
            return self.fields.get(node.slice.value)
        if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
            a, b = self.kind(node.left), self.kind(node.comparators[0])
            if a is not None and a == b:
                if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    return 'bool'
                if a in ('finite_number', 'str') and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    return 'bool'
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and self.kind(node.operand) == 'bool':
            return 'bool'
        if isinstance(node, ast.BoolOp) and all(self.kind(v) == 'bool' for v in node.values):
            return 'bool'
        return None

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if self.kind(node) != 'bool': return node
        # Orient ordered comparisons consistently, without arbitrary operand sorting.
        reverse = {ast.Lt: ast.Gt, ast.LtE: ast.GtE}
        cls = reverse.get(type(node.ops[0]))
        if cls:
            self.changes += 1
            return ast.Compare(left=node.comparators[0], ops=[cls()], comparators=[node.left])
        return node

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if not isinstance(node.op, ast.Not) or self.kind(node.operand) != 'bool': return node
        inner = node.operand
        if isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.Not):
            self.changes += 1
            return inner.operand
        if isinstance(inner, ast.Compare):
            inverse = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE,
                       ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
            cls = inverse.get(type(inner.ops[0]))
            if cls:
                self.changes += 1
                return self.visit_Compare(ast.Compare(left=inner.left, ops=[cls()], comparators=inner.comparators))
        return node

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        if self.kind(node) != 'bool': return node
        # Only adjacent identical pure Boolean operands; preserve evaluation order.
        values = []
        for v in node.values:
            if values and ast.dump(values[-1]) == ast.dump(v):
                self.changes += 1
            else:
                values.append(v)
        if len(values) == 1: return values[0]
        node.values = values
        return node


def semantic_identity(code: str, fields: Mapping[str, str], *,
                      max_source: int = 32000, max_nodes: int = 1500) -> SemanticIdentity:
    """Normalize only direct return-dict values in a restricted model shape.

    All other model syntax, including goal logic, remains in the identity.
    No arithmetic simplification, sampling-based equivalence, or user-code execution.
    """
    domain = _domain(fields)
    if (type(max_source) is not int or not 1 <= max_source <= 32000 or
            type(max_nodes) is not int or not 1 <= max_nodes <= 1500):
        raise ValueError('Invalid normalization budget')
    if type(code) is not str or len(code) > max_source:
        raise ValueError('Source exceeds normalization budget')
    try:
        tree = ast.parse(code)
        if sum(1 for _ in ast.walk(tree)) > max_nodes:
            raise ValueError('AST exceeds normalization budget')
        structural = _hash(ast.dump(tree, include_attributes=False))
    except (SyntaxError, RecursionError) as exc:
        raise ValueError('Invalid model source') from exc
    def result(changes, reason):
        return SemanticIdentity(_hash(['semantic_v1', domain, ast.dump(tree, include_attributes=False)]),
                                structural, domain, changes, reason)
    # No decorators, defaults, annotations, module-level effects or extra functions.
    if len(tree.body) != 2 or any(type(n) is not ast.FunctionDef for n in tree.body):
        return result(0, 'unsupported_shape')
    funcs = {n.name: n for n in tree.body}
    if set(funcs) != {'predict_next_state', 'is_goal_reached'}:
        return result(0, 'unsupported_shape')
    for name, fn in funcs.items():
        a = fn.args
        if (fn.decorator_list or fn.returns or getattr(fn, 'type_params', []) or
                a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults or
                any(arg.annotation for arg in a.args) or
                len(a.args) != (2 if name == 'predict_next_state' else 1)):
            return result(0, 'unsupported_shape')
    fn = funcs['predict_next_state']
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return) or not isinstance(fn.body[0].value, ast.Dict):
        return result(0, 'unsupported_shape')
    # Restrict entire predictor to pure scalar expressions and state dictionary reads.
    # This prevents other return values from mutating state before a normalized read.
    allowed = (ast.Dict, ast.Constant, ast.Subscript, ast.Name, ast.Load,
               ast.Compare, ast.cmpop, ast.BoolOp, ast.boolop, ast.UnaryOp, ast.Not)
    expr = fn.body[0].value
    state_name = fn.args.args[0].arg
    if any(not isinstance(n, allowed) or (isinstance(n, ast.Name) and n.id != state_name)
           for n in ast.walk(expr)):
        return result(0, 'unsupported_expression')
    # Only normalize entire values with proven Boolean type, not arbitrary subtrees.
    normalizer = _Normalize(state_name, dict(domain))
    try:
        for i, value in enumerate(expr.values):
            if normalizer.kind(value) == 'bool':
                expr.values[i] = normalizer.visit(value)
        return result(normalizer.changes, 'normalized' if normalizer.changes else 'structural_only')
    except RecursionError as exc:
        raise ValueError('Normalization depth exceeded') from exc
