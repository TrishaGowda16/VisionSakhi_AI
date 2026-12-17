"""Proofs for your 3 report queries:  python show_trees.py
Prints them and saves one text file per query in the proofs folder."""
import os
import knowledge_base as kb
from project_facts import PROJECT_FACTS
from dialogue import failed_tree, show, show_subst, tree
from engine import ask, forward_chain
from resolution import explain

# (goal, patient facts)
QUERIES = [
    # 1. YES: severe NPDR, no edema risk. Does the patient need referral?
    (('needs_referral', 'patient'), [('grade', 'patient', 3), ('edema', 'patient', 0)]),
    # 2. NO: mild NPDR, no edema risk. Does the patient need referral?
    (('needs_referral', 'patient'), [('grade', 'patient', 1), ('edema', 'patient', 0)]),
    # 3. YES: can the system show hard exudates as a sign of DR?
    (('can_show', 'hard_exudate'), []),
]


def proofs(goal, extra):
    """Return {'forward': lines, 'backward': lines, 'resolution': lines}."""
    facts = kb.FACTS + PROJECT_FACTS + extra
    out = {}
    known, steps = forward_chain(facts, kb.RULES)
    lines = ['Facts given: ' + (', '.join(show(f) for f in extra) or 'only the knowledge base'),
             'Rules that fired:']
    for i, s in enumerate(steps, 1):
        lines.append('  %d. %s %s => %s' % (i, s['rule'], show_subst(s['subst']), show(s['new'])))
    lines.append('Conclusion: %s was %s.' % (show(goal), 'derived: YES' if goal in known else 'not derived: NO'))
    out['forward'] = lines

    ok, s, proof = ask(goal, facts, kb.RULES)
    if ok:
        out['backward'] = ['Goal: ' + show(goal)] + tree(proof) + ['PROVED: YES']
    else:
        out['backward'] = ['Goal: ' + show(goal)] + failed_tree(goal, facts, kb.RULES) + ['NOT PROVED: NO']
    out['resolution'] = explain(goal, facts, kb.RULES)
    return out


if __name__ == '__main__':
    os.makedirs('proofs', exist_ok=True)
    for n, (goal, extra) in enumerate(QUERIES, 1):
        lines = ['QUERY %d: %s' % (n, show(goal))]
        try:
            for name, part in proofs(goal, extra).items():
                lines += ['', name.upper() + (' CHAINING' if name != 'resolution' else ' PROOF'), '-' * 40] + part
        except NotImplementedError as e:
            print(e, 'is not written yet in engine.py')
            break
        print('\n'.join(lines) + '\n' + '=' * 70)
        with open('proofs/query%d.txt' % n, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    else:
        print('Saved in the proofs folder.')
