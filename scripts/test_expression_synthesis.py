"""Offline V3.4.1 regression tests. Run from the DeltaCore repository.
No network, providers, controller changes or persistent model writes.
"""
from __future__ import annotations

import ast
import copy
import itertools
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.world_model.expression_synthesis import synthesize_hypotheses
from app.world_model.verifier import verify_model_code

INITIAL = '''def predict_next_state(state, action):
    return {**state, "decision": False}

def is_goal_reached(state):
    return False
'''


def rows(states, rule):
    return [{'state': dict(s), 'action': 'OBSERVE',
             'next_state': {**s, 'decision': rule(s)}} for s in states]


def strict(code, evidence):
    result = verify_model_code(code, evidence, timeout_sec=15.0)
    return (result.passed is True and not result.timed_out and
            result.passed_count == result.total_count == len(evidence))


class ExpressionSynthesisTests(unittest.TestCase):
    def discover(self, evidence):
        before = copy.deepcopy(evidence)
        result = synthesize_hypotheses(INITIAL, evidence)
        self.assertEqual(evidence, before)
        self.assertEqual(result.reason, 'verified', result.audit)
        self.assertIsNotNone(result.code)
        self.assertTrue(strict(result.code, evidence))
        self.assertEqual(result.tested, len(result.audit))
        self.assertLessEqual(result.tested, 32)
        self.assertTrue(result.audit[-1]['passed'])
        goal = lambda code: ast.dump(ast.parse(code).body[1], include_attributes=False)
        self.assertEqual(goal(INITIAL), goal(result.code))
        return result.code

    def test_boolean_composition(self):
        states = [{'ready': a, 'override': b} for a,b in itertools.product((False,True), repeat=2)]
        code = self.discover(rows(states, lambda s: s['ready'] or s['override']))
        self.assertTrue(any(isinstance(n, ast.BoolOp) for n in ast.walk(ast.parse(code))))
        print('  Boolean discovery:', ast.unparse(ast.parse(code).body[0].body[0].value.values[-1]))

    def test_arithmetic_and_unseen_values(self):
        rule = lambda s: s['load'] + s['reserve'] <= s['capacity']
        train = rows([dict(load=a,reserve=b,capacity=c) for a,b,c in itertools.product(range(4), repeat=3)], rule)
        code = self.discover(train)
        self.assertTrue(any(isinstance(n, ast.BinOp) for n in ast.walk(ast.parse(code))))
        holdout = rows([dict(load=a,reserve=b,capacity=c) for a,b,c in itertools.product((4,7,12), repeat=3)], rule)
        self.assertTrue(strict(code, holdout), 'Arithmetic rule did not generalize')

    def test_string_relation(self):
        states = [dict(requested=a, available=b) for a,b in itertools.product(('red','blue'), repeat=2)]
        code = self.discover(rows(states, lambda s: s['requested']==s['available']))
        self.assertTrue(strict(code, rows([dict(requested='green',available='green'),dict(requested='green',available='gold')], lambda s: s['requested']==s['available'])))

    def test_inconsistent_evidence(self):
        evidence = rows([{'signal': True}], lambda s: True) + rows([{'signal': True}], lambda s: False)
        result = synthesize_hypotheses(INITIAL,evidence)
        self.assertIsNone(result.code)
        self.assertEqual(result.tested,0)

    def test_strict_verifier_gate(self):
        evidence = rows([{'signal': False},{'signal': True}], lambda s:s['signal'])
        for timed_out,count,total in ((True,2,2),(False,1,2),(False,2,3)):
            with self.subTest(timed_out=timed_out,count=count,total=total):
                def reject(*args, **kwargs):
                    return SimpleNamespace(passed=True,timed_out=timed_out,passed_count=count,total_count=total,first_failure_diff='injected invalid verification')
                result = synthesize_hypotheses(INITIAL,evidence,max_candidates=1,verifier=reject)
                self.assertIsNone(result.code)
                self.assertEqual(result.reason,'candidate_budget')
                self.assertEqual(result.tested,1)
                self.assertFalse(result.audit[0]['passed'])

    def test_expression_budget(self):
        evidence = rows([{'a':False,'b':False},{'a':True,'b':False},{'a':False,'b':True}],lambda s:s['a'] or s['b'])
        result = synthesize_hypotheses(INITIAL,evidence,max_expressions=1)
        self.assertIsNone(result.code)
        self.assertEqual(result.reason,'expression_budget')

    def test_input_limits(self):
        self.assertEqual(synthesize_hypotheses(INITIAL,[]).reason,'no_evidence')
        evidence=rows([{'a':True}],lambda s:True)
        self.assertEqual(synthesize_hypotheses(INITIAL,evidence*257).reason,'input_limit')
        self.assertEqual(synthesize_hypotheses('invalid !',evidence).reason,'invalid_or_unsupported_input')
        unsupported=INITIAL.replace('    return {**state', '    x = 1\n    return {**state',1)
        self.assertEqual(synthesize_hypotheses(unsupported,evidence).reason,'unsupported_model_shape')
        for kwargs in ({'max_candidates':0},{'max_expressions':8193},{'max_seconds':float('nan')},{'sandbox_timeout_sec':0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                synthesize_hypotheses(INITIAL,evidence,**kwargs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
