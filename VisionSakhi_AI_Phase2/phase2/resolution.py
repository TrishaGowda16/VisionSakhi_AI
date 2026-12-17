"""RESOLUTION PROOF BY CONTRADICTION.

1. Every rule  A AND B => C  becomes the clause  NOT A OR NOT B OR C   (CNF)
2. Add the OPPOSITE of the query.
3. Resolve two clauses at a time, using unify() from engine.py.
4. Empty clause reached  -> contradiction -> the query is PROVED.
   Nothing left to resolve -> the query does not follow from the knowledge base.

Every clause here has at most one positive literal (a Horn clause), so it is
enough to always resolve the newest clause with a rule or a fact.
"""
from engine import fill, is_test, rename, run_test, unify, variables

MAX_DEPTH = 30


def text(atom):
    words = [str(a) for a in atom[1:]]
    words = [w if len(w) < 50 else w[:47] + '...' for w in words]
    return atom[0] + '(' + ', '.join(words) + ')'


def clause_text(negatives, positive=None):
    parts = ['NOT ' + text(g) for g in negatives]
    if positive:
        parts.append(text(positive))
    return ' OR '.join(parts) or 'EMPTY CLAUSE'


def to_cnf(rule):
    """Return (negative literals, positive literal) of the rule's clause."""
    return list(rule.body), rule.head


def resolve(goals, facts, rules, steps, depth, log):
    """goals = the negative literals still left. Returns the steps, or None."""
    if not goals:
        return steps
    if depth > MAX_DEPTH:
        log['limit'] = True
        return None
    first, rest = goals[0], goals[1:]
    now = clause_text(goals)

    # a comparison such as ge(3, 2): if it is true, it counts as a fact
    if is_test(first):
        if variables(first) or not run_test(first):
            log['failed'].append(now + '   -> ' + text(first) + ' is not true')
            return None
        step = (now, text(first) + '   [true comparison]', {}, clause_text(rest))
        return resolve(rest, facts, rules, steps + [step], depth + 1, log)

    matched = False
    for f in facts:
        s = unify(first, f, {})
        if s is not None:
            matched = True
            new = [fill(g, s) for g in rest]
            step = (now, text(f) + '   [fact]', s, clause_text(new))
            done = resolve(new, facts, rules, steps + [step], depth + 1, log)
            if done is not None:
                return done
    for r in rules:
        head, body = rename(r.head, depth), [rename(g, depth) for g in r.body]
        s = unify(first, head, {})
        if s is not None:
            matched = True
            new = [fill(g, s) for g in body + rest]
            step = (now, clause_text(body, head) + '   [' + r.name + ']', s, clause_text(new))
            done = resolve(new, facts, rules, steps + [step], depth + 1, log)
            if done is not None:
                return done
    if not matched:
        log['failed'].append(now + '   -> no clause contains a matching ' + text(first))
    return None


def prove(goal, facts, rules):
    """Return (proved, steps, log)."""
    log = {'failed': [], 'limit': False}
    steps = resolve([goal], facts, rules, [], 1, log)
    return steps is not None, steps or [], log


def related(goal, facts, rules):
    """The rules and facts that can matter for this goal (to keep the print short)."""
    names, todo = set(), [goal[0]]
    while todo:
        n = todo.pop()
        if n not in names:
            names.add(n)
            for r in rules:
                if r.head[0] == n:
                    todo += [g[0] for g in r.body]
    return ([f for f in facts if f[0] in names], [r for r in rules if r.head[0] in names])


def explain(goal, facts, rules):
    """Full resolution proof as a list of lines."""
    few_facts, few_rules = related(goal, facts, rules)
    out, n = ['Clauses (CNF):'], 1
    for r in few_rules:
        out.append('  C%d  %s   [%s]' % (n, clause_text(*to_cnf(r)), r.name))
        n += 1
    for f in few_facts:
        out.append('  C%d  %s   [fact]' % (n, text(f)))
        n += 1
    out.append('  C%d  NOT %s   [opposite of the query]' % (n, text(goal)))
    ok, steps, log = prove(goal, facts, rules)
    if ok:
        out.append('Resolution steps:')
        for i, (a, b, s, new) in enumerate(steps, 1):
            sub = '{' + ', '.join('%s/%s' % (k, str(v)[:40]) for k, v in s.items()) + '}'
            out += ['  Step %d' % i, '     ' + a, '     with  ' + b, '     substitution ' + sub,
                    '     gives ' + new]
        out.append('The empty clause was reached, so %s is PROVED.' % text(goal))
    else:
        out.append('Attempted resolution, every branch ends here:')
        out += ['  ' + line for line in log['failed']] or ['  (no branch)']
        if log['limit']:
            out.append('The search stopped at the depth limit, so this result is not final.')
        else:
            out.append('No branch reached the empty clause, so %s is NOT ENTAILED by the '
                       'knowledge base. This does not mean that it is false.' % text(goal))
    return out
