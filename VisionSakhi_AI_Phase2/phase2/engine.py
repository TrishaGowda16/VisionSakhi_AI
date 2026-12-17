"""PART 3 - INFERENCE ENGINE: unification, forward chaining, backward chaining.

A fact is a tuple:      ('grade', 'patient', 3)
A variable starts with ?:  '?p'
A rule is:              Rule(head, body)   meaning  IF all of body THEN head
A substitution is a dictionary of variable values:  {'?p': 'patient'}
"""

MAX_DEPTH = 40      # safety limit for rules that call each other forever


class Rule:
    def __init__(self, head, body, name=''):
        self.head = head
        self.body = body
        self.name = name


def is_var(x):
    return isinstance(x, str) and x.startswith('?')


def is_test(goal):
    """ge, le and eq are calculated. They are not looked up as facts."""
    return goal[0] in ('ge', 'le', 'eq')


def run_test(goal):
    name, a, b = goal
    if is_var(a) or is_var(b):
        return False            # a value is still missing
    if name == 'ge':
        return a >= b
    if name == 'le':
        return a <= b
    return a == b


def value(x, s):
    """Follow a variable to its value. One variable can point to another."""
    while is_var(x) and x in s:
        x = s[x]
    return x


def fill(term, s):
    """Put the known values into a term."""
    term = value(term, s)
    if isinstance(term, tuple):
        return tuple(fill(x, s) for x in term)
    return term


def rename(term, n):
    """Give the variables new names, ?p -> ?p_5, so that two rules do not mix them."""
    if isinstance(term, tuple):
        return tuple(rename(x, n) for x in term)
    return term + '_' + str(n) if is_var(term) else term


def variables(term):
    if isinstance(term, tuple):
        return [v for x in term for v in variables(x)]
    return [term] if is_var(term) else []


# ---------------------------------------------------------------- 1. unification
def unify(a, b, s):
    """Find values that make a and b equal. Returns a substitution, or None if impossible."""
    a = value(a, s)
    b = value(b, s)
    if a == b:
        return s                        # already equal
    if is_var(a):
        if a in variables(fill(b, s)):
            return None                 # ?x cannot contain itself
        return {**s, a: b}              # a copy of s with one more value
    if is_var(b):
        return unify(b, a, s)
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        for x, y in zip(a, b):
            s = unify(x, y, s)
            if s is None:
                return None
        return s
    return None                         # two different constants


# ---------------------------------------------------------------- 2. backward chaining
def backward_chain(goal, facts, rules):
    """Start from the goal and work back to the facts. Returns a list of (subst, proof)."""
    answers = []
    for s, proof in prove_goal(goal, facts, rules, {}, [], [0]):
        subst = {v: fill(v, s) for v in variables(goal)}
        answers.append((subst, finish(proof, s)))
    return answers


def prove_goal(goal, facts, rules, s, path, count):
    """Give every way to prove one goal. path = goals we are already trying to prove."""
    goal = fill(goal, s)

    # way 1: a comparison
    if is_test(goal):
        if run_test(goal):
            yield s, {'goal': goal, 'by': 'test', 'subst': {}, 'children': []}
        return

    # way 2: a fact
    for fact in facts:
        s2 = unify(goal, fact, s)
        if s2 is not None:
            yield s2, {'goal': goal, 'by': 'fact', 'subst': {}, 'children': []}

    # stop if we are going round in a circle
    shape = tuple('?' if is_var(x) else x for x in goal)
    if shape in path or len(path) > MAX_DEPTH:
        return

    # way 3: a rule whose head matches the goal
    for rule in rules:
        count[0] += 1
        n = count[0]
        s2 = unify(goal, rename(rule.head, n), s)
        if s2 is None:
            continue
        body = [rename(g, n) for g in rule.body]
        names = dict.fromkeys(variables((rule.head,) + tuple(rule.body)))
        for s3, children in prove_all(body, facts, rules, s2, path + [shape], count):
            yield s3, {'goal': goal, 'by': rule.name,
                       'subst': {v: rename(v, n) for v in names}, 'children': children}


def prove_all(goals, facts, rules, s, path, count):
    """Prove a list of goals from left to right. If one fails, try the next answer (backtracking)."""
    if not goals:
        yield s, []
        return
    for s2, first in prove_goal(goals[0], facts, rules, s, path, count):
        for s3, rest in prove_all(goals[1:], facts, rules, s2, path, count):
            yield s3, [first] + rest


def finish(proof, s):
    """Put the final values into the whole proof tree."""
    return {'goal': fill(proof['goal'], s), 'by': proof['by'],
            'subst': {v: fill(x, s) for v, x in proof['subst'].items()},
            'children': [finish(c, s) for c in proof['children']]}


# ---------------------------------------------------------------- 3. forward chaining
def forward_chain(facts, rules):
    """Start from the facts and fire rules until nothing new appears. Returns (known, steps)."""
    known = list(facts)
    seen = set(known)
    steps = []
    changed = True
    while changed:
        changed = False
        for rule in rules:
            # no rules are passed here, so the body is checked against known facts only
            for s, _ in list(prove_all(rule.body, known, [], {}, [], [0])):
                new = fill(rule.head, s)
                if new not in seen and not variables(new):
                    seen.add(new)
                    known.append(new)
                    names = dict.fromkeys(variables((rule.head,) + tuple(rule.body)))
                    steps.append({'rule': rule.name, 'new': new, 'subst': {v: fill(v, s) for v in names}})
                    changed = True
    return known, steps


def ask(goal, facts, rules):
    """Used by the chatbot. Returns (proved, subst, proof) for the first answer."""
    answers = backward_chain(goal, facts, rules)
    if not answers:
        return False, {}, None
    return True, answers[0][0], answers[0][1]
