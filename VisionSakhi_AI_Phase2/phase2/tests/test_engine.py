"""Checks for the engine. From the phase2 folder run:  python tests/test_engine.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import Rule, backward_chain, forward_chain, unify

R = [Rule(('eligible', '?x'), [('cie', '?x', '?c'), ('ge', '?c', 20)]),
     Rule(('see_pass', '?x'), [('see', '?x', '?s'), ('ge', '?s', 18)]),
     Rule(('pass', '?x'), [('eligible', '?x'), ('see_pass', '?x'), ('total', '?x', '?t'), ('ge', '?t', 40)])]
for i, r in enumerate(R, 1):
    r.name = 'R' + str(i)
F = [('cie', 'Ravi', 20), ('see', 'Ravi', 18), ('total', 'Ravi', 38),
     ('cie', 'Ananya', 22), ('see', 'Ananya', 19), ('total', 'Ananya', 41)]


def test_unify_variable():
    assert unify('?x', 'Ananya', {}) == {'?x': 'Ananya'}

def test_unify_tuple():
    assert unify(('cie', '?x', '?c'), ('cie', 'Ananya', 22), {}) == {'?x': 'Ananya', '?c': 22}

def test_unify_different_values():
    assert unify(('cie', '?x', 20), ('cie', 'Ananya', 22), {}) is None

def test_unify_different_length():
    assert unify(('a', '?x'), ('a', 1, 2), {}) is None

def test_unify_keeps_old_value():
    assert unify('?x', 'Ravi', {'?x': 'Ananya'}) is None

def test_unify_same_variable_twice():
    assert unify(('same', '?x', '?x'), ('same', 1, 2), {}) is None

def test_unify_does_not_change_input():
    s = {}
    unify('?x', 1, s)
    assert s == {}

def test_forward_yes():
    known, steps = forward_chain(F, R)
    assert ('pass', 'Ananya') in known and any(s['rule'] == 'R3' for s in steps)

def test_forward_no():
    assert ('pass', 'Ravi') not in forward_chain(F, R)[0]

def test_backward_fact():
    assert backward_chain(('cie', 'Ravi', 20), F, R)[0][1]['by'] == 'fact'

def test_backward_yes():
    s, proof = backward_chain(('pass', 'Ananya'), F, R)[0]
    assert proof['goal'] == ('pass', 'Ananya') and proof['by'] == 'R3' and len(proof['children']) == 4

def test_backward_no():
    assert backward_chain(('pass', 'Ravi'), F, R) == []

def test_backward_tries_next_person():      # Ravi comes first but fails, so it must try Ananya
    answers = backward_chain(('pass', '?who'), F, R)
    assert [p['goal'] for s, p in answers] == [('pass', 'Ananya')]


if __name__ == '__main__':
    passed = 0
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith('test_')]
    for name, f in tests:
        try:
            f()
            passed += 1
            print('PASS ', name)
        except NotImplementedError as e:
            print('TODO ', name, '-', e, 'is not written')
        except Exception as e:
            print('FAIL ', name, '-', type(e).__name__, e)
    print(passed, 'of', len(tests), 'passed')
