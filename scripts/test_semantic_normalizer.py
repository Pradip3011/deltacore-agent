
"""
=========================================================
DeltaCore V3.5.2
Domain-Aware and Contextual Semantic Intelligence Regression Suite
=========================================================

Coverage
--------
- Legacy V3.4 semantic compatibility.
- Integer domain validation.
- Positive-integer domain validation.
- Discrete threshold equivalence.
- Domain-aware hypothesis consolidation.
- Unsafe semantic merge prevention.
- Historical evidence preservation.
- Hypothesis pool integration.

Execution
---------
Offline only.
No external API calls.
No LLM dependency.
No model commits.
=========================================================
"""

from pathlib import Path

import copy
import sys
import unittest


sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

from app.world_model.semantic_normalizer import (
    semantic_identity,
    state_in_domain,
)

from app.world_model.hypothesis_pool import (
    HypothesisPool,
)


# =========================================================
# MODEL FACTORIES
# =========================================================

def model(expr, goal="False"):

    return (
        "def predict_next_state(state, action):\n"
        f"    return {{'decision': {expr}}}\n\n"
        "def is_goal_reached(state):\n"
        f"    return {goal}\n"
    )


def preserving_model(expr):

    return (
        "def predict_next_state(state, action):\n"
        f"    return {{**state, 'decision': {expr}}}\n\n"
        "def is_goal_reached(state):\n"
        "    return False\n"
    )


# =========================================================
# LEGACY V3.4 REGRESSION TESTS
# =========================================================

class SemanticNormalizerTests(unittest.TestCase):

    def same(self, a, b, domain):

        x, y = (
            semantic_identity(model(e), domain)
            for e in (a, b)
        )

        self.assertEqual(
            x.fingerprint,
            y.fingerprint,
        )

        self.assertNotEqual(
            x.structural_fingerprint,
            y.structural_fingerprint,
        )

    def different(self, a, b, domain):

        self.assertNotEqual(
            semantic_identity(
                model(a), domain
            ).fingerprint,

            semantic_identity(
                model(b), domain
            ).fingerprint,
        )

    def test_threshold_complement(self):

        self.same(
            "state['x'] > 0",
            "not state['x'] <= 0",
            {"x": "finite_number"},
        )

    def test_all_ordered_complements(self):

        for op, inverse in [
            (">", "<="),
            (">=", "<"),
            ("<", ">="),
            ("<=", ">"),
        ]:

            with self.subTest(op=op):

                self.same(
                    f"state['x'] {op} 0",
                    f"not (state['x'] {inverse} 0)",
                    {"x": "finite_number"},
                )

    def test_reversed_comparison(self):

        self.same(
            "state['x'] > state['y']",
            "state['y'] < state['x']",
            {
                "x": "finite_number",
                "y": "finite_number",
            },
        )

    def test_distinct_rules(self):

        self.different(
            "state['x'] > 0",
            "state['x'] >= 1",
            {"x": "finite_number"},
        )

    def test_unknown_domain(self):

        self.different(
            "state['x'] > 0",
            "not state['x'] <= 0",
            {},
        )

    def test_boolean_rules(self):

        for expr in [
            "not not state['b']",
            "state['b'] and state['b']",
            "state['b'] or state['b']",
        ]:

            self.same(
                "state['b']",
                expr,
                {"b": "bool"},
            )

    def test_numeric_truthiness_not_boolean(self):

        self.different(
            "state['x']",
            "not not state['x']",
            {"x": "finite_number"},
        )

    def test_string_equality(self):

        self.same(
            "state['s'] != 'a'",
            "not state['s'] == 'a'",
            {"s": "str"},
        )

    def test_mixed_types_not_normalized(self):

        self.different(
            "state['x'] > 0",
            "not state['x'] <= 0",
            {"x": "str"},
        )

    def test_domain_validation(self):

        domain = {
            "x": "finite_number",
        }

        for value in [
            0,
            -1,
            .5,
            10**100,
        ]:

            self.assertTrue(
                state_in_domain(
                    {"x": value},
                    domain,
                )
            )

        for value in [
            True,
            None,
            "1",
            float("nan"),
            float("inf"),
            -float("inf"),
        ]:

            self.assertFalse(
                state_in_domain(
                    {"x": value},
                    domain,
                )
            )

        self.assertFalse(
            state_in_domain({}, domain)
        )

        self.assertFalse(
            state_in_domain([], domain)
        )

        self.assertTrue(
            state_in_domain(
                {"x": 1, "extra": True},
                domain,
            )
        )

    def test_exact_boolean_and_string_types(self):

        domain = {
            "b": "bool",
            "s": "str",
        }

        self.assertTrue(
            state_in_domain(
                {"b": False, "s": ""},
                domain,
            )
        )

        self.assertFalse(
            state_in_domain(
                {"b": 0, "s": ""},
                domain,
            )
        )

        self.assertFalse(
            state_in_domain(
                {"b": True, "s": 1},
                domain,
            )
        )

    def test_domain_scoped_identity(self):

        code = model("state['x'] > 0")

        self.assertNotEqual(
            semantic_identity(
                code, {}
            ).fingerprint,

            semantic_identity(
                code,
                {"x": "finite_number"},
            ).fingerprint,
        )

        self.assertEqual(
            semantic_identity(
                code,
                {
                    "x": "finite_number",
                    "b": "bool",
                },
            ),

            semantic_identity(
                code,
                {
                    "b": "bool",
                    "x": "finite_number",
                },
            ),
        )

    def test_goal_preserved(self):

        self.assertNotEqual(
            semantic_identity(
                model("True"), {}
            ).fingerprint,

            semantic_identity(
                model("True", "True"), {}
            ).fingerprint,
        )

    def test_unsupported_shape_and_expression(self):

        for code in [
            model("True") + "\nextra = 1\n",
            model("state['x'] + 1 > 0"),
            model("danger()"),
        ]:

            result = semantic_identity(
                code,
                {"x": "finite_number"},
            )

            self.assertEqual(
                result.transformations,
                0,
            )

            self.assertIn(
                result.reason,
                (
                    "unsupported_shape",
                    "unsupported_expression",
                ),
            )

    def test_invalid_inputs_and_budgets(self):

        for kwargs in [
            {"max_source": 1},
            {"max_nodes": 1},
            {"max_nodes": 0},
            {"max_source": True},
        ]:

            with self.assertRaises(ValueError):

                semantic_identity(
                    model("True"),
                    {},
                    **kwargs,
                )

        with self.assertRaises(ValueError):

            semantic_identity(
                "def !",
                {},
            )

        with self.assertRaises(ValueError):

            semantic_identity(
                model("True"),
                {"x": "unknown"},
            )

        with self.assertRaises(ValueError):

            state_in_domain(
                {},
                {"": "bool"},
            )

    def test_deterministic_identity(self):

        code = model(
            "not state['x'] <= 0"
        )

        domain = {
            "x": "finite_number",
        }

        a = semantic_identity(
            code,
            domain,
        )

        self.assertEqual(
            a,
            semantic_identity(
                code,
                domain,
            ),
        )

        self.assertGreater(
            a.transformations,
            0,
        )

        self.assertEqual(
            a.reason,
            "normalized",
        )


# =========================================================
# V3.5.1 DOMAIN-AWARE REGRESSION TESTS
# =========================================================

class DomainAwareSemanticTests(unittest.TestCase):

    INTEGER = {
        "x": "integer",
    }

    POSITIVE = {
        "x": "positive_integer",
    }

    FINITE = {
        "x": "finite_number",
    }

    def same(self, a, b, domain):

        first = semantic_identity(
            model(a),
            domain,
        )

        second = semantic_identity(
            model(b),
            domain,
        )

        self.assertEqual(
            first.fingerprint,
            second.fingerprint,
        )

        self.assertNotEqual(
            first.structural_fingerprint,
            second.structural_fingerprint,
        )

    def different(self, a, b, domain):

        self.assertNotEqual(
            semantic_identity(
                model(a), domain
            ).fingerprint,

            semantic_identity(
                model(b), domain
            ).fingerprint,
        )

    # =====================================================
    # 01 — INTEGER DOMAIN
    # =====================================================

    def test_integer_acceptance(self):

        for value in [
            -100,
            -1,
            0,
            1,
            100,
            10**100,
        ]:

            with self.subTest(value=value):

                self.assertTrue(
                    state_in_domain(
                        {"x": value},
                        self.INTEGER,
                    )
                )

    # =====================================================
    # 02 — INTEGER REJECTION
    # =====================================================

    def test_integer_rejection(self):

        for value in [
            True,
            False,
            1.0,
            0.5,
            -0.5,
            None,
            "1",
            [],
            {},
            float("nan"),
            float("inf"),
            -float("inf"),
        ]:

            with self.subTest(value=value):

                self.assertFalse(
                    state_in_domain(
                        {"x": value},
                        self.INTEGER,
                    )
                )

    # =====================================================
    # 03 — POSITIVE INTEGER ACCEPTANCE
    # =====================================================

    def test_positive_integer_acceptance(self):

        for value in [
            1,
            2,
            100,
            10**100,
        ]:

            self.assertTrue(
                state_in_domain(
                    {"x": value},
                    self.POSITIVE,
                )
            )

    # =====================================================
    # 04 — POSITIVE INTEGER REJECTION
    # =====================================================

    def test_positive_integer_rejection(self):

        for value in [
            -100,
            -1,
            0,
            True,
            False,
            1.0,
            0.5,
            None,
            "1",
            float("nan"),
            float("inf"),
        ]:

            with self.subTest(value=value):

                self.assertFalse(
                    state_in_domain(
                        {"x": value},
                        self.POSITIVE,
                    )
                )

    # =====================================================
    # 05 — STRICT LOWER THRESHOLD
    # =====================================================

    def test_integer_lower_threshold(self):

        for threshold in [
            0,
            1,
            5,
            100,
            10**100,
        ]:

            self.same(
                f"state['x'] > {threshold}",
                f"state['x'] >= {threshold + 1}",
                self.INTEGER,
            )

    # =====================================================
    # 06 — STRICT UPPER THRESHOLD
    # =====================================================

    def test_integer_upper_threshold(self):

        for threshold in [
            1,
            2,
            10,
            100,
        ]:

            self.same(
                f"state['x'] < {threshold}",
                f"state['x'] <= {threshold - 1}",
                self.INTEGER,
            )

    # =====================================================
    # 07 — POSITIVE BOUNDARY EQUALITY
    # =====================================================

    def test_positive_integer_boundary_equality(self):

        self.same(
            "state['x'] <= 1",
            "state['x'] == 1",
            self.POSITIVE,
        )

    # =====================================================
    # 08 — POSITIVE STRICT BOUNDARY
    # =====================================================

    def test_positive_integer_strict_boundary(self):

        self.same(
            "state['x'] < 2",
            "state['x'] == 1",
            self.POSITIVE,
        )

    # =====================================================
    # 09 — POSITIVE BOUNDARY INEQUALITY
    # =====================================================

    def test_positive_integer_boundary_inequality(self):

        self.same(
            "state['x'] > 1",
            "state['x'] != 1",
            self.POSITIVE,
        )

        self.same(
            "state['x'] >= 2",
            "state['x'] != 1",
            self.POSITIVE,
        )

    # =====================================================
    # 10 — REVERSED OPERANDS
    # =====================================================

    def test_reversed_integer_comparison(self):

        self.same(
            "0 < state['x']",
            "state['x'] >= 1",
            self.INTEGER,
        )

        self.same(
            "1 >= state['x']",
            "state['x'] == 1",
            self.POSITIVE,
        )

    # =====================================================
    # 11 — INTEGER NEGATION
    # =====================================================

    def test_integer_negation_equivalence(self):

        self.same(
            "not (state['x'] <= 0)",
            "state['x'] >= 1",
            self.INTEGER,
        )

        self.same(
            "not (state['x'] > 1)",
            "state['x'] == 1",
            self.POSITIVE,
        )

    # =====================================================
    # 12 — COMPOUND BOOLEAN EQUIVALENCE
    # =====================================================

    def test_compound_domain_equivalence(self):

        domain = {
            "page": "positive_integer",
            "last_page": "positive_integer",
            "per_page": "positive_integer",
            "has_next": "bool",
        }

        first = preserving_model(
            "state['last_page'] != state['page'] "
            "or state['per_page'] == 1"
        )

        second = preserving_model(
            "state['last_page'] != state['page'] "
            "or state['per_page'] <= 1"
        )

        a = semantic_identity(
            first,
            domain,
        )

        b = semantic_identity(
            second,
            domain,
        )

        self.assertEqual(
            a.fingerprint,
            b.fingerprint,
        )

        self.assertNotEqual(
            a.structural_fingerprint,
            b.structural_fingerprint,
        )

    # =====================================================
    # 13 — FINITE-NUMBER UNSAFE MERGE PREVENTION
    # =====================================================

    def test_finite_number_unsafe_merge_prevention(self):

        self.different(
            "state['x'] > 0",
            "state['x'] >= 1",
            self.FINITE,
        )

        self.different(
            "state['x'] <= 1",
            "state['x'] == 1",
            self.FINITE,
        )

    # =====================================================
    # 14 — INTEGER UNSAFE MERGE PREVENTION
    # =====================================================

    def test_integer_unsafe_merge_prevention(self):

        self.different(
            "state['x'] <= 1",
            "state['x'] == 1",
            self.INTEGER,
        )

        self.different(
            "state['x'] > 1",
            "state['x'] != 1",
            self.INTEGER,
        )

    # =====================================================
    # 15 — DISTINCT POSITIVE RULES
    # =====================================================

    def test_distinct_positive_integer_rules(self):

        self.different(
            "state['x'] <= 2",
            "state['x'] == 2",
            self.POSITIVE,
        )

        self.different(
            "state['x'] > 2",
            "state['x'] != 2",
            self.POSITIVE,
        )

    # =====================================================
    # 16 — DOMAIN FINGERPRINT ISOLATION
    # =====================================================

    def test_new_domain_fingerprint_isolation(self):

        code = model(
            "state['x'] > 0"
        )

        identities = {
            semantic_identity(
                code, domain
            ).fingerprint

            for domain in [
                {},
                self.FINITE,
                self.INTEGER,
                self.POSITIVE,
            ]
        }

        self.assertEqual(
            len(identities),
            4,
        )

    # =====================================================
    # 17 — MIXED NUMERIC DOMAINS
    # =====================================================

    def test_mixed_numeric_domains(self):

        domain = {
            "x": "integer",
            "y": "finite_number",
        }

        self.same(
            "state['x'] > state['y']",
            "state['y'] < state['x']",
            domain,
        )

    # =====================================================
    # 18 — MISSING AND INVALID DOMAIN FIELDS
    # =====================================================

    def test_required_domain_fields(self):

        domain = {
            "x": "positive_integer",
            "y": "integer",
            "enabled": "bool",
        }

        self.assertTrue(
            state_in_domain(
                {
                    "x": 1,
                    "y": -10,
                    "enabled": True,
                    "extra": "allowed",
                },
                domain,
            )
        )

        self.assertFalse(
            state_in_domain(
                {
                    "x": 1,
                    "enabled": True,
                },
                domain,
            )
        )

        self.assertFalse(
            state_in_domain(
                {
                    "x": 0,
                    "y": -10,
                    "enabled": True,
                },
                domain,
            )
        )

    # =====================================================
    # 19 — REAL HYPOTHESIS POOL CONSOLIDATION
    # =====================================================

    def test_hypothesis_pool_semantic_consolidation(self):

        first = preserving_model(
            "state['x'] == 1"
        )

        second = preserving_model(
            "state['x'] <= 1"
        )

        history = [
            {
                "state": {"x": value},
                "action": "CHECK",
                "next_state": {
                    "x": value,
                    "decision": value == 1,
                },
            }

            for value in [
                1,
                2,
                3,
                100,
            ]
        ]

        original_history = copy.deepcopy(
            history
        )

        pool = HypothesisPool(
            max_hypotheses=8,
            max_seconds=30,
            semantic_domain=self.POSITIVE,
        )

        result = pool.update(
            [first, second],
            history,
        )

        self.assertEqual(
            result.reason,
            "complete",
        )

        self.assertEqual(
            len(result.accepted),
            1,
        )

        self.assertEqual(
            len(result.semantic_duplicates),
            1,
        )

        self.assertEqual(
            len(result.rejected),
            0,
        )

        self.assertEqual(
            len(result.unresolved),
            0,
        )

        self.assertEqual(
            len(pool.hypotheses),
            1,
        )

        self.assertEqual(
            history,
            original_history,
        )

        print(
            "\n  Semantic consolidation: "
            "2 hypotheses -> 1"
        )

    # =====================================================
    # 20 — INVALID DOMAIN EVIDENCE VETO
    # =====================================================

    def test_hypothesis_pool_domain_violation(self):

        candidate = preserving_model(
            "state['x'] == 1"
        )

        valid_history = [
            {
                "state": {"x": 1},
                "action": "CHECK",
                "next_state": {
                    "x": 1,
                    "decision": True,
                },
            },
        ]

        pool = HypothesisPool(
            max_hypotheses=8,
            max_seconds=30,
            semantic_domain=self.POSITIVE,
        )

        initial = pool.update(
            [candidate],
            valid_history,
        )

        self.assertEqual(
            initial.reason,
            "complete",
        )

        self.assertEqual(
            len(pool.hypotheses),
            1,
        )

        invalid_history = (
            copy.deepcopy(valid_history)
            + [
                {
                    "state": {"x": 0},
                    "action": "CHECK",
                    "next_state": {
                        "x": 0,
                        "decision": False,
                    },
                },
            ]
        )

        result = pool.update(
            [],
            invalid_history,
        )

        self.assertEqual(
            result.reason,
            "domain_violation",
        )

        self.assertEqual(
            len(result.accepted),
            0,
        )

        self.assertEqual(
            len(pool.hypotheses),
            0,
        )

        self.assertEqual(
            len(result.unresolved),
            1,
        )

        print(
            "\n  Domain violation: "
            "unsafe evidence blocked"
        )



# =========================================================
# V3.5.2 CONTEXTUAL SEMANTIC REGRESSION TESTS
# =========================================================

class ContextualSemanticTests(unittest.TestCase):
    DOMAIN = {k: "positive_integer" for k in ("x", "y", "z", "w")}
    X, Y, Z, W = (f"state[{k!r}]" for k in ("x", "y", "z", "w"))

    def equivalent(self, a, b, domain=None):
        domain = self.DOMAIN if domain is None else domain
        first = semantic_identity(model(a), domain)
        second = semantic_identity(model(b), domain)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertNotEqual(first.structural_fingerprint, second.structural_fingerprint)

    def distinct(self, a, b, domain=None):
        domain = self.DOMAIN if domain is None else domain
        self.assertNotEqual(semantic_identity(model(a), domain).fingerprint,
                            semantic_identity(model(b), domain).fingerprint)

    def test_or_inequality_guard(self):
        x, y, z = self.X, self.Y, self.Z
        self.equivalent(f"{x} != {y} or {x} > {z}", f"{x} != {y} or {y} > {z}")

    def test_and_equality_guard(self):
        x, y, z = self.X, self.Y, self.Z
        self.equivalent(f"{x} == {y} and {x} > {z}", f"{x} == {y} and {y} > {z}")

    def test_transitive_or(self):
        x, y, z, w = self.X, self.Y, self.Z, self.W
        self.equivalent(f"{x} != {y} or {y} != {z} or {x} > {w}",
                        f"{x} != {y} or {y} != {z} or {z} > {w}")

    def test_transitive_and(self):
        x, y, z, w = self.X, self.Y, self.Z, self.W
        self.equivalent(f"{x} == {y} and {y} == {z} and {x} > {w}",
                        f"{x} == {y} and {y} == {z} and {z} > {w}")

    def test_right_operand_substitution(self):
        x, y, z = self.X, self.Y, self.Z
        self.equivalent(f"{x} != {y} or {z} > {x}", f"{x} != {y} or {z} > {y}")

    def test_negated_guard(self):
        x, y, z = self.X, self.Y, self.Z
        self.equivalent(f"not ({x} == {y}) or {x} > {z}",
                        f"{x} != {y} or {y} > {z}")

    def test_wrong_or_guard(self):
        x, y, z = self.X, self.Y, self.Z
        self.distinct(f"{x} == {y} or {x} > {z}", f"{x} == {y} or {y} > {z}")

    def test_wrong_and_guard(self):
        x, y, z = self.X, self.Y, self.Z
        self.distinct(f"{x} != {y} and {x} > {z}", f"{x} != {y} and {y} > {z}")

    def test_no_backward_substitution(self):
        x, y, z = self.X, self.Y, self.Z
        # These are equivalent, but the conservative pass does not reason backwards.
        self.distinct(f"{x} > {z} or {x} != {y}", f"{y} > {z} or {x} != {y}")

    def test_nested_context_does_not_escape(self):
        x, y, z, w = self.X, self.Y, self.Z, self.W
        self.distinct(f"({x} == {y} and {z} > {w}) or {x} > {z}",
                      f"({x} == {y} and {z} > {w}) or {y} > {z}")

    def test_nested_local_equivalence(self):
        x, y, z, w = self.X, self.Y, self.Z, self.W
        self.equivalent(f"({x} != {y} or {x} > {z}) and {w} > {z}",
                        f"({x} != {y} or {y} > {z}) and {w} > {z}")

    def test_mixed_domain_conservative(self):
        x, y, z = self.X, self.Y, self.Z
        self.distinct(f"{x} != {y} or {x} > {z}", f"{x} != {y} or {y} > {z}",
                      {"x": "integer", "y": "positive_integer", "z": "integer"})

    def test_finite_domain_conservative(self):
        x, y, z = self.X, self.Y, self.Z
        self.distinct(f"{x} != {y} or {x} > {z}", f"{x} != {y} or {y} > {z}",
                      {k: "finite_number" for k in ("x", "y", "z")})

    def test_missing_domain_conservative(self):
        x, y, z = self.X, self.Y, self.Z
        self.distinct(f"{x} != {y} or {x} > {z}", f"{x} != {y} or {y} > {z}",
                      {"x": "positive_integer", "z": "positive_integer"})

    def test_bounded_truth_table(self):
        from itertools import product
        x, y, z, w = self.X, self.Y, self.Z, self.W
        pairs = [
            (f"{x} != {y} or {x} > {z}", f"{x} != {y} or {y} > {z}"),
            (f"{x} == {y} and {x} > {z}", f"{x} == {y} and {y} > {z}"),
            (f"{x} != {y} or {y} != {z} or {x} > {w}", f"{x} != {y} or {y} != {z} or {z} > {w}"),
            (f"{x} == {y} and {y} == {z} and {x} > {w}", f"{x} == {y} and {y} == {z} and {z} > {w}"),
        ]
        count = 0
        for a, b in pairs:
            self.equivalent(a, b)
            # Only fixed, test-authored expressions; never execute generated models.
            ca, cb = compile(a, "<test>", "eval"), compile(b, "<test>", "eval")
            for values in product(range(1, 5), repeat=4):
                state = dict(zip(("x", "y", "z", "w"), values))
                self.assertEqual(eval(ca, {"__builtins__": {}}, {"state": state}),
                                 eval(cb, {"__builtins__": {}}, {"state": state}))
                count += 1
        self.assertEqual(count, 1024)

    def test_contextual_pool_consolidation(self):
        x, y, z = self.X, self.Y, self.Z
        a = preserving_model(f"{x} != {y} or {x} > {z}")
        b = preserving_model(f"{x} != {y} or {y} > {z}")
        history = []
        for i, j, k in [(1, 1, 2), (3, 3, 2), (1, 2, 3), (2, 2, 2)]:
            state = dict(x=i, y=j, z=k, w=1)
            history.append(dict(state=state, action="CHECK",
                                next_state=dict(state, decision=i != j or i > k)))
        original = copy.deepcopy(history)
        pool = HypothesisPool(max_hypotheses=8, max_seconds=30, semantic_domain=self.DOMAIN)
        result = pool.update([a, b], history)
        self.assertEqual(result.reason, "complete")
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(len(result.semantic_duplicates), 1)
        self.assertFalse(result.rejected)
        self.assertFalse(result.unresolved)
        self.assertEqual(len(pool.hypotheses), 1)
        self.assertEqual(history, original)

# =========================================================
# TEST ENTRY POINT
# =========================================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2,
    )
