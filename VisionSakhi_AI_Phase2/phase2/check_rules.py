"""Run after editing your rules:  python check_rules.py   (finds typing mistakes, not wrong medicine)"""
from engine import is_test, is_var
from knowledge_base import FACTS, QUESTIONS, RULES

GOALS = {'needs_screening': 2, 'needs_referral': 2, 'sight_threatening': 2, 'result_usable': 2,
         'recheck': 3, 'sign_of_dr': 2}


def check(rules, facts=FACTS):
    bad = []
    known = {(f[0], len(f)) for f in facts} | {(q, 3) for q in QUESTIONS}
    known |= {(r.head[0], len(r.head)) for r in rules}
    seen = []
    for r in rules:
        bound = set()
        for g in r.body:
            if is_test(g):
                for a in g[1:]:
                    if is_var(a) and a not in bound:
                        bad.append('%s: %s is tested before it gets a value' % (r.name, a))
            else:
                if (g[0], len(g)) not in known:
                    bad.append('%s: no fact or rule gives %s with %d values' % (r.name, g[0], len(g) - 1))
                bound |= {a for a in g[1:] if is_var(a)}
        for a in r.head[1:]:
            if is_var(a) and a not in bound:
                bad.append('%s: head variable %s is not in the body' % (r.name, a))
        if not any(is_var(a) for g in [r.head] + r.body for a in g[1:]):
            bad.append('%s: has no variables' % r.name)
        if (r.head, r.body) in seen:
            bad.append('%s: duplicate rule' % r.name)
        seen.append((r.head, r.body))

    # a rule that depends on itself can make backward chaining run forever
    needs = {}
    for r in rules:
        needs.setdefault(r.head[0], set()).update(g[0] for g in r.body)
    for start in needs:
        todo, done = list(needs[start]), set()
        while todo:
            x = todo.pop()
            if x == start:
                bad.append('%s depends on itself (loop)' % start)
                break
            if x not in done:
                done.add(x)
                todo += needs.get(x, [])
    heads = {(r.head[0], len(r.head)) for r in rules}
    for g, n in GOALS.items():
        if (g, n) not in heads:
            bad.append('no rule yet for the goal ' + g)
    if len(rules) < 15:
        bad.append('only %d rules, you need at least 15' % len(rules))
    return bad


if __name__ == '__main__':
    problems = check(RULES)
    print('\n'.join(problems) if problems else 'All %d rules look fine.' % len(RULES))
