"""Offline regression tests for domain-scoped semantic identities."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.semantic_normalizer import semantic_identity, state_in_domain


def model(expr, goal='False'):
    return f"def predict_next_state(state, action):\n    return {{'decision': {expr}}}\n\ndef is_goal_reached(state):\n    return {goal}\n"


class SemanticNormalizerTests(unittest.TestCase):
    def same(self, a, b, domain):
        x, y = (semantic_identity(model(e), domain) for e in (a, b))
        self.assertEqual(x.fingerprint, y.fingerprint)
        self.assertNotEqual(x.structural_fingerprint, y.structural_fingerprint)

    def different(self, a, b, domain):
        self.assertNotEqual(semantic_identity(model(a), domain).fingerprint,
                            semantic_identity(model(b), domain).fingerprint)

    def test_threshold_complement(self):
        self.same("state['x'] > 0", "not state['x'] <= 0", {'x':'finite_number'})

    def test_all_ordered_complements(self):
        for op, inverse in [('>', '<='), ('>=', '<'), ('<', '>='), ('<=', '>')]:
            with self.subTest(op=op):
                self.same(f"state['x'] {op} 0", f"not (state['x'] {inverse} 0)", {'x':'finite_number'})

    def test_reversed_comparison(self):
        self.same("state['x'] > state['y']", "state['y'] < state['x']", {'x':'finite_number','y':'finite_number'})

    def test_distinct_rules(self):
        self.different("state['x'] > 0", "state['x'] >= 1", {'x':'finite_number'})

    def test_unknown_domain(self):
        self.different("state['x'] > 0", "not state['x'] <= 0", {})

    def test_boolean_rules(self):
        for expr in ["not not state['b']", "state['b'] and state['b']", "state['b'] or state['b']"]:
            self.same("state['b']", expr, {'b':'bool'})

    def test_numeric_truthiness_not_boolean(self):
        self.different("state['x']", "not not state['x']", {'x':'finite_number'})

    def test_string_equality(self):
        self.same("state['s'] != 'a'", "not state['s'] == 'a'", {'s':'str'})

    def test_mixed_types_not_normalized(self):
        self.different("state['x'] > 0", "not state['x'] <= 0", {'x':'str'})

    def test_domain_validation(self):
        d = {'x':'finite_number'}
        for value in [0, -1, .5, 10**100]:
            self.assertTrue(state_in_domain({'x':value}, d))
        for value in [True, None, '1', float('nan'), float('inf'), -float('inf')]:
            self.assertFalse(state_in_domain({'x':value}, d))
        self.assertFalse(state_in_domain({}, d))
        self.assertFalse(state_in_domain([], d))
        self.assertTrue(state_in_domain({'x':1,'extra':True}, d))

    def test_exact_boolean_and_string_types(self):
        d = {'b':'bool','s':'str'}
        self.assertTrue(state_in_domain({'b':False,'s':''}, d))
        self.assertFalse(state_in_domain({'b':0,'s':''}, d))
        self.assertFalse(state_in_domain({'b':True,'s':1}, d))

    def test_domain_scoped_identity(self):
        code = model("state['x'] > 0")
        self.assertNotEqual(semantic_identity(code, {}).fingerprint, semantic_identity(code, {'x':'finite_number'}).fingerprint)
        self.assertEqual(semantic_identity(code, {'x':'finite_number','b':'bool'}), semantic_identity(code, {'b':'bool','x':'finite_number'}))

    def test_goal_preserved(self):
        self.assertNotEqual(semantic_identity(model('True'), {}).fingerprint, semantic_identity(model('True','True'), {}).fingerprint)

    def test_unsupported_shape_and_expression(self):
        for code in [model('True')+'\nextra = 1\n', model("state['x'] + 1 > 0"), model("danger()")]:
            result = semantic_identity(code, {'x':'finite_number'})
            self.assertEqual(result.transformations, 0)
            self.assertIn(result.reason, ('unsupported_shape','unsupported_expression'))

    def test_invalid_inputs_and_budgets(self):
        for kwargs in [{'max_source':1}, {'max_nodes':1}, {'max_nodes':0}, {'max_source':True}]:
            with self.assertRaises(ValueError): semantic_identity(model('True'), {}, **kwargs)
        with self.assertRaises(ValueError): semantic_identity('def !', {})
        with self.assertRaises(ValueError): semantic_identity(model('True'), {'x':'unknown'})
        with self.assertRaises(ValueError): state_in_domain({}, {'':'bool'})

    def test_deterministic_identity(self):
        code = model("not state['x'] <= 0")
        a = semantic_identity(code, {'x':'finite_number'})
        self.assertEqual(a, semantic_identity(code, {'x':'finite_number'}))
        self.assertGreater(a.transformations, 0)
        self.assertEqual(a.reason, 'normalized')


if __name__ == '__main__':
    unittest.main(verbosity=2)
