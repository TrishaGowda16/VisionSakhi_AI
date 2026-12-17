"""Checks resolution.py with the faculty's marks example. """
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import Rule
from resolution import explain, prove
from test_engine import F, R


def test_yes_reaches_empty_clause():
    ok, steps, log = prove(('pass', 'Ananya'), F, R)
    assert ok and steps[-1][3] == 'EMPTY CLAUSE'


def test_no_is_not_entailed():
    ok, steps, log = prove(('pass', 'Ravi'), F, R)
    assert not ok and log['failed'] and not log['limit']


def test_loop_stops():
    r = Rule(('a', '?x'), [('a', '?x')])
    r.name = 'R1'
    ok, steps, log = prove(('a', 1), [], [r])
    assert not ok and log['limit']


def test_clause_form():
    assert 'NOT cie(?x, ?c) OR NOT ge(?c, 20) OR eligible(?x)' in '\n'.join(explain(('pass', 'Ananya'), F, R))
