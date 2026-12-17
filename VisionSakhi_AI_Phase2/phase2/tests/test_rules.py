"""Checks the real rules with the real engine."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import knowledge_base as kb
from check_rules import check
from dialogue import Bot
from engine import Rule, ask, backward_chain, forward_chain, unify
from resolution import prove


def patient(**info):
    return kb.FACTS + [(k, 'patient', v) for k, v in info.items()]


def yes(goal, facts):
    """All three methods must give the same answer."""
    back = ask(goal, facts, kb.RULES)[0]
    assert back == (goal in forward_chain(facts, kb.RULES)[0]) == prove(goal, facts, kb.RULES)[0]
    return back


def test_no_mistakes_in_rules():
    assert check(kb.RULES) == [] and len(kb.RULES) >= 15
    assert len({r.name for r in kb.RULES}) == len(kb.RULES)


# expected answers written by hand from the ICO table, not copied from the rules
TIMES = {(0, 0): '1 to 2 years', (1, 0): '6 to 12 months', (2, 0): '3 to 6 months',
         (3, 0): 'less than 3 months', (4, 0): 'less than 1 month',
         (0, 1): 'about 3 months', (1, 1): 'about 3 months', (2, 1): 'about 3 months',
         (3, 1): 'less than 3 months', (4, 1): 'less than 1 month',
         (0, 2): 'about 1 month', (1, 2): 'about 1 month', (2, 2): 'about 1 month',
         (3, 2): 'about 1 month', (4, 2): 'less than 1 month'}


@pytest.mark.parametrize('pair', TIMES)
def test_every_pair_of_grades(pair):
    g, e = pair
    facts = patient(grade=g, edema=e)
    times = [s['?w'] for s, _ in backward_chain(('recheck', 'patient', '?w'), facts, kb.RULES)]
    assert times == [TIMES[pair]]
    assert yes(('needs_referral', 'patient'), facts) == (g >= 2 or e >= 1)
    assert yes(('sight_threatening', 'patient'), facts) == (g >= 3 or e == 2)


@pytest.mark.parametrize('info, due', [
    ({'diabetes_type': 2}, True), ({'diabetes_type': 1, 'years': 5}, True),
    ({'diabetes_type': 1, 'years': 4}, False)])
def test_screening(info, due):
    assert yes(('needs_screening', 'patient'), patient(**info)) == due


def test_image_and_features():
    assert yes(('result_usable', 'patient'), patient(image='clear'))
    assert not yes(('result_usable', 'patient'), patient(image='blurred'))
    assert yes(('retake_image', 'patient'), patient(image='blurred'))
    assert yes(('can_show', 'hard_exudate'), kb.FACTS)
    assert not yes(('sign_of_dr', 'optic_disc'), kb.FACTS)


def test_every_rule_can_fire():
    fired = set()
    for info in [dict(grade=g, edema=e) for g, e in TIMES] + [
            dict(diabetes_type=2), dict(diabetes_type=1, years=9), dict(image='clear'), dict(image='blurred')]:
        fired |= {s['rule'] for s in forward_chain(patient(**info), kb.RULES)[1]}
    assert fired == {r.name for r in kb.RULES}


def test_recursive_and_circular_rules():
    family = [('parent', 'A', 'B'), ('parent', 'B', 'C'), ('parent', 'C', 'D')]
    rules = [Rule(('older', '?x', '?y'), [('parent', '?x', '?y')], 'R1'),
             Rule(('older', '?x', '?z'), [('parent', '?x', '?y'), ('older', '?y', '?z')], 'R2')]
    assert ask(('older', 'A', 'D'), family, rules)[0]
    known, _ = forward_chain(family, rules)
    assert ('older', 'A', 'D') in known and len(known) == len(set(known))
    circle = [Rule(('a', '?x'), [('b', '?x')], 'R1'), Rule(('b', '?x'), [('a', '?x')], 'R2')]
    assert not ask(('a', 1), [], circle)[0]
    assert forward_chain([('a', 1)], circle)[0] == [('a', 1), ('b', 1)]


def test_nested_unify():
    assert unify(('f', ('g', '?x')), ('f', ('g', 3)), {}) == {'?x': 3}
    assert unify('?x', ('g', '?x'), {}) is None


def test_real_conversation():
    bot = Bot()
    assert 'small blood vessels' in bot.reply('What is diabetic retinopathy?')
    assert 'Grade 4' in bot.reply('What are its stages?')
    assert 'severe' in bot.reply('My screening result shows grade 3.')
    assert 'edema' in bot.reply('Do I need to see an eye doctor?')
    assert bot.reply('0').startswith('Yes')
    why = bot.reply('Why?')
    assert 'R6' in why and 'R1' in why and 'grade(patient, 3)' in why
    assert 'do not show that referral' in bot.reply('What about grade 1?')
    why = bot.reply('Why?')
    assert 'could not prove' in why and 'ge(1, 2)  FAILED' in why
    assert 'retake' in bot.reply('Can a blurry retinal image be analysed?')
    assert 'R18' in bot.reply('Why?')
    assert 'hard exudate' in bot.reply('Which signs of DR can the system show?')
