
"""
=========================================================
DeltaCore V3.5.2
Domain-Aware Semantic Normalization
=========================================================

Responsibilities
----------------
- Conservative semantic identity generation.
- Strict domain validation.
- Integer-aware comparison normalization.
- Positive-integer boundary equivalence.
- Branch-local integer equality substitution.
- Domain-scoped hypothesis deduplication.
- Backward compatibility with V3.4.

Safety
------
Semantic identities are advisory equivalence certificates,
not verification or commit authority.

The caller must enforce the declared domain on every
prediction and execution state, including future states.

Historical samples alone cannot establish a domain.

Unsupported syntax falls back to structural identity.
No generated code executes.
=========================================================
"""

from __future__ import annotations

import ast
import hashlib
import json
import math

from dataclasses import dataclass
from typing import Mapping


# =========================================================
# SUPPORTED DOMAINS
# =========================================================

_DOMAINS = frozenset({
    "finite_number",
    "integer",
    "positive_integer",
    "bool",
    "str",
})

_INTEGER_DOMAINS = frozenset({
    "integer",
    "positive_integer",
})

_NUMERIC_DOMAINS = frozenset({
    "finite_number",
    "integer",
    "positive_integer",
})


# =========================================================
# SEMANTIC IDENTITY
# =========================================================

@dataclass(frozen=True)
class SemanticIdentity:
    fingerprint: str
    structural_fingerprint: str
    domain: tuple[tuple[str, str], ...]
    transformations: int
    reason: str


# =========================================================
# DOMAIN VALIDATION
# =========================================================

def _domain(
    fields: Mapping[str, str],
) -> tuple[tuple[str, str], ...]:

    if len(fields) > 64 or any(
        type(k) is not str
        or not k
        or len(k) > 128
        or type(v) is not str
        or v not in _DOMAINS
        for k, v in fields.items()
    ):
        raise ValueError("Invalid semantic domain")

    return tuple(sorted(fields.items()))


def state_in_domain(
    state: dict,
    fields: Mapping[str, str],
) -> bool:
    """
    Validate required domain fields.

    Additional state fields are allowed.
    Boolean values are never treated as integers.
    """

    domain = _domain(fields)

    if type(state) is not dict:
        return False

    for key, kind in domain:

        if key not in state:
            return False

        value = state[key]

        if kind == "finite_number":

            if not (
                type(value) is int
                or (
                    type(value) is float
                    and math.isfinite(value)
                )
            ):
                return False

        elif kind == "integer":

            if type(value) is not int:
                return False

        elif kind == "positive_integer":

            if type(value) is not int or value <= 0:
                return False

        elif kind == "bool":

            if type(value) is not bool:
                return False

        elif kind == "str":

            if type(value) is not str:
                return False

        else:
            return False

    return True


# =========================================================
# FINGERPRINT GENERATION
# =========================================================

def _hash(value) -> str:

    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


# =========================================================
# CONSERVATIVE AST NORMALIZER
# =========================================================

class _Normalize(ast.NodeTransformer):

    def __init__(
        self,
        state_name: str,
        fields: dict[str, str],
    ):
        self.state_name = state_name
        self.fields = fields
        self.changes = 0

    # =====================================================
    # FIELD DOMAIN RESOLUTION
    # =====================================================

    def _field_domain(self, node):

        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == self.state_name
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is str
        ):
            return self.fields.get(node.slice.value)

        return None

    # =====================================================
    # TYPE INFERENCE
    # =====================================================

    def kind(self, node):

        if isinstance(node, ast.Constant):

            value = node.value

            if type(value) is bool:
                return "bool"

            if type(value) is str:
                return "str"

            if (
                type(value) is int
                or (
                    type(value) is float
                    and math.isfinite(value)
                )
            ):
                return "finite_number"

        field_domain = self._field_domain(node)

        if field_domain is not None:
            return field_domain

        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and len(node.comparators) == 1
        ):

            left_kind = self.kind(node.left)
            right_kind = self.kind(
                node.comparators[0]
            )

            compatible = (
                left_kind is not None
                and right_kind is not None
                and (
                    left_kind == right_kind
                    or (
                        left_kind in _NUMERIC_DOMAINS
                        and right_kind in _NUMERIC_DOMAINS
                    )
                )
            )

            if not compatible:
                return None

            operator = node.ops[0]

            if isinstance(
                operator,
                (ast.Eq, ast.NotEq),
            ):
                return "bool"

            if (
                (
                    left_kind in _NUMERIC_DOMAINS
                    and right_kind in _NUMERIC_DOMAINS
                )
                or left_kind == right_kind == "str"
            ) and isinstance(
                operator,
                (
                    ast.Lt,
                    ast.LtE,
                    ast.Gt,
                    ast.GtE,
                ),
            ):
                return "bool"

        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.Not)
            and self.kind(node.operand) == "bool"
        ):
            return "bool"

        if (
            isinstance(node, ast.BoolOp)
            and all(
                self.kind(value) == "bool"
                for value in node.values
            )
        ):
            return "bool"

        return None

    # =====================================================
    # INTEGER-AWARE COMPARISON NORMALIZATION
    # =====================================================

    def _normalize_integer_comparison(self, node):
        """
        Normalize direct integer-field comparisons
        against exact integer constants.

        Examples:

            integer:
                x > 0  -> x >= 1
                x < 2  -> x <= 1

            positive_integer:
                x <= 1 -> x == 1
                x < 2  -> x == 1
                x > 1  -> x != 1

        No sample-based equivalence is used.
        """

        if (
            len(node.ops) != 1
            or len(node.comparators) != 1
        ):
            return None

        left = node.left
        right = node.comparators[0]
        operator = type(node.ops[0])

        field_domain = self._field_domain(left)

        # Orient integer field / constant comparisons
        # so that the declared field is on the left.

        if (
            field_domain not in _INTEGER_DOMAINS
            and self._field_domain(right)
            in _INTEGER_DOMAINS
            and isinstance(left, ast.Constant)
            and type(left.value) is int
        ):

            reverse = {
                ast.Lt: ast.Gt,
                ast.LtE: ast.GtE,
                ast.Gt: ast.Lt,
                ast.GtE: ast.LtE,
                ast.Eq: ast.Eq,
                ast.NotEq: ast.NotEq,
            }

            if operator not in reverse:
                return None

            left, right = right, left
            operator = reverse[operator]
            field_domain = self._field_domain(left)

        if field_domain not in _INTEGER_DOMAINS:
            return None

        if (
            not isinstance(right, ast.Constant)
            or type(right.value) is not int
        ):
            return None

        threshold = right.value

        # Discrete integer threshold equivalence.

        if operator is ast.Gt:
            operator = ast.GtE
            threshold += 1

        elif operator is ast.Lt:
            operator = ast.LtE
            threshold -= 1

        # Positive-integer boundary equivalence.
        #
        # x <= 1 is equivalent to x == 1
        # only when x is guaranteed to be positive.

        if field_domain == "positive_integer":

            if (
                operator is ast.LtE
                and threshold == 1
            ):
                operator = ast.Eq

            elif (
                operator is ast.GtE
                and threshold == 2
            ):
                operator = ast.NotEq
                threshold = 1

        normalized = ast.Compare(
            left=left,
            ops=[operator()],
            comparators=[
                ast.Constant(value=threshold)
            ],
        )

        if ast.dump(normalized) != ast.dump(node):
            self.changes += 1

        return normalized

    # =====================================================
    # COMPARISON VISITOR
    # =====================================================

    def visit_Compare(self, node):

        node = self.generic_visit(node)

        if self.kind(node) != "bool":
            return node

        integer_normalized = (
            self._normalize_integer_comparison(node)
        )

        if integer_normalized is not None:
            return integer_normalized

        # Preserve V3.4 comparison orientation
        # for all existing supported domains.

        reverse = {
            ast.Lt: ast.Gt,
            ast.LtE: ast.GtE,
        }

        operator = reverse.get(
            type(node.ops[0])
        )

        if operator:

            self.changes += 1

            return ast.Compare(
                left=node.comparators[0],
                ops=[operator()],
                comparators=[node.left],
            )

        return node

    # =====================================================
    # BOOLEAN NEGATION NORMALIZATION
    # =====================================================

    def visit_UnaryOp(self, node):

        node = self.generic_visit(node)

        if (
            not isinstance(node.op, ast.Not)
            or self.kind(node.operand) != "bool"
        ):
            return node

        inner = node.operand

        # Double negation.

        if (
            isinstance(inner, ast.UnaryOp)
            and isinstance(inner.op, ast.Not)
        ):

            self.changes += 1

            return inner.operand

        # Comparison complements.

        if isinstance(inner, ast.Compare):

            inverse = {
                ast.Lt: ast.GtE,
                ast.LtE: ast.Gt,
                ast.Gt: ast.LtE,
                ast.GtE: ast.Lt,
                ast.Eq: ast.NotEq,
                ast.NotEq: ast.Eq,
            }

            operator = inverse.get(
                type(inner.ops[0])
            )

            if operator:

                self.changes += 1

                return self.visit_Compare(
                    ast.Compare(
                        left=inner.left,
                        ops=[operator()],
                        comparators=inner.comparators,
                    )
                )

        return node

    # =====================================================
    # BOOLEAN DUPLICATE ELIMINATION
    # =====================================================

    def _integer_field_key(self, node):
        """Return a direct, declared integer field key only."""
        if self._field_domain(node) in _INTEGER_DOMAINS:
            return node.slice.value
        return None

    def _contextual_operands(self, node):
        """Canonicalize direct comparisons under short-circuit equality.

        In OR, reaching the next operand means earlier != guards
        were false. In AND, earlier == guards must have been true.
        Only equal fields with the same declared integer domain are
        substituted. Facts never escape this Boolean expression.
        """
        guard = ast.NotEq if isinstance(node.op, ast.Or) else ast.Eq
        parents = {}

        def representative(key):
            while key in parents:
                key = parents[key]
            return key

        def substitute(operand):
            key = self._integer_field_key(operand)
            if key is None:
                return operand
            canonical = representative(key)
            if canonical == key:
                return operand
            self.changes += 1
            return ast.Subscript(
                value=ast.Name(id=self.state_name, ctx=ast.Load()),
                slice=ast.Constant(value=canonical),
                ctx=ast.Load(),
            )

        values = []
        for value in node.values:
            # Restrict substitution to direct, proven comparisons.
            if (
                isinstance(value, ast.Compare)
                and len(value.ops) == 1
                and len(value.comparators) == 1
                and self.kind(value) == "bool"
            ):
                left = value.left
                right = value.comparators[0]
                op = value.ops[0]
                value = ast.Compare(
                    left=substitute(left),
                    ops=[op],
                    comparators=[substitute(right)],
                )
                # Record facts only for subsequent operands.
                a = self._integer_field_key(left)
                b = self._integer_field_key(right)
                if (
                    isinstance(op, guard)
                    and a is not None and b is not None
                    and self.fields[a] == self.fields[b]
                ):
                    a, b = sorted((representative(a), representative(b)))
                    if a != b:
                        parents[b] = a
            values.append(value)
        return values

    def visit_BoolOp(self, node):

        node = self.generic_visit(node)

        if self.kind(node) != "bool":
            return node

        # Only adjacent identical pure Boolean operands.
        # Preserve short-circuit evaluation order.

        values = []

        for value in self._contextual_operands(node):

            if (
                values
                and ast.dump(values[-1])
                == ast.dump(value)
            ):

                self.changes += 1

            else:
                values.append(value)

        if len(values) == 1:
            return values[0]

        node.values = values

        return node


# =========================================================
# PUBLIC SEMANTIC IDENTITY API
# =========================================================

def semantic_identity(
    code: str,
    fields: Mapping[str, str],
    *,
    max_source: int = 32000,
    max_nodes: int = 1500,
) -> SemanticIdentity:
    """
    Generate conservative, domain-scoped semantic identity.

    Only direct return-dictionary values in restricted
    world models are normalized.

    All other model syntax, including goal logic,
    remains part of the identity.

    No generated code execution.
    No sample-based equivalence.
    No model commitment.
    """

    domain = _domain(fields)

    # =====================================================
    # RESOURCE BUDGET VALIDATION
    # =====================================================

    if (
        type(max_source) is not int
        or not 1 <= max_source <= 32000
        or type(max_nodes) is not int
        or not 1 <= max_nodes <= 1500
    ):
        raise ValueError(
            "Invalid normalization budget"
        )

    if (
        type(code) is not str
        or len(code) > max_source
    ):
        raise ValueError(
            "Source exceeds normalization budget"
        )

    # =====================================================
    # SAFE AST PARSING
    # =====================================================

    try:

        tree = ast.parse(code)

        if sum(
            1 for _ in ast.walk(tree)
        ) > max_nodes:

            raise ValueError(
                "AST exceeds normalization budget"
            )

        structural = _hash(
            ast.dump(
                tree,
                include_attributes=False,
            )
        )

    except (
        SyntaxError,
        RecursionError,
    ) as exc:

        raise ValueError(
            "Invalid model source"
        ) from exc

    # Preserve existing fingerprint namespace for
    # legacy domains. New integer domains are scoped
    # separately and cannot collide with legacy contracts.

    identity_version = (
        "semantic_v2"
        if any(
            kind in _INTEGER_DOMAINS
            for _, kind in domain
        )
        else "semantic_v1"
    )

    def result(changes, reason):

        return SemanticIdentity(
            fingerprint=_hash([
                identity_version,
                domain,
                ast.dump(
                    tree,
                    include_attributes=False,
                ),
            ]),
            structural_fingerprint=structural,
            domain=domain,
            transformations=changes,
            reason=reason,
        )

    # =====================================================
    # MODEL STRUCTURE VALIDATION
    # =====================================================

    if (
        len(tree.body) != 2
        or any(
            type(node) is not ast.FunctionDef
            for node in tree.body
        )
    ):
        return result(
            0,
            "unsupported_shape",
        )

    funcs = {
        node.name: node
        for node in tree.body
    }

    if set(funcs) != {
        "predict_next_state",
        "is_goal_reached",
    }:
        return result(
            0,
            "unsupported_shape",
        )

    for name, fn in funcs.items():

        args = fn.args

        expected_args = (
            2
            if name == "predict_next_state"
            else 1
        )

        if (
            fn.decorator_list
            or fn.returns
            or getattr(fn, "type_params", [])
            or args.posonlyargs
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
            or args.defaults
            or any(
                arg.annotation
                for arg in args.args
            )
            or len(args.args) != expected_args
        ):
            return result(
                0,
                "unsupported_shape",
            )

    fn = funcs["predict_next_state"]

    if (
        len(fn.body) != 1
        or not isinstance(
            fn.body[0],
            ast.Return,
        )
        or not isinstance(
            fn.body[0].value,
            ast.Dict,
        )
    ):
        return result(
            0,
            "unsupported_shape",
        )

    # =====================================================
    # EXPRESSION SAFETY VALIDATION
    # =====================================================

    allowed = (
        ast.Dict,
        ast.Constant,
        ast.Subscript,
        ast.Name,
        ast.Load,
        ast.Compare,
        ast.cmpop,
        ast.BoolOp,
        ast.boolop,
        ast.UnaryOp,
        ast.Not,
    )

    expression = fn.body[0].value
    state_name = fn.args.args[0].arg

    if any(
        not isinstance(node, allowed)
        or (
            isinstance(node, ast.Name)
            and node.id != state_name
        )
        for node in ast.walk(expression)
    ):
        return result(
            0,
            "unsupported_expression",
        )

    # =====================================================
    # DOMAIN-AWARE NORMALIZATION
    # =====================================================

    normalizer = _Normalize(
        state_name,
        dict(domain),
    )

    try:

        for index, value in enumerate(
            expression.values
        ):

            # Normalize only expressions with
            # proven Boolean type.

            if normalizer.kind(value) == "bool":

                expression.values[index] = (
                    normalizer.visit(value)
                )

        return result(
            normalizer.changes,
            (
                "normalized"
                if normalizer.changes
                else "structural_only"
            ),
        )

    except RecursionError as exc:

        raise ValueError(
            "Normalization depth exceeded"
        ) from exc
