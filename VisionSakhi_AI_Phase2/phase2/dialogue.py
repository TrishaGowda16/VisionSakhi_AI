"""PART 4 - DIALOGUE: memory, missing-information questions and "Why?" answers."""
import os
import re
import engine
import knowledge_base as kb
from details import DETAILS, HELP, NEXT, STEPS
from project_facts import PROJECT_FACTS
from intents import FEATURES, find_intent, find_reason, find_topic, find_values, fix_spelling

P = 'patient'
NOTE = '\n(Educational prototype only. Please confirm with an ophthalmologist.)'
ALLOWED = {'diabetes_type': [1, 2], 'grade': [0, 1, 2, 3, 4], 'edema': [0, 1, 2],
           'image': ['clear', 'blurred'], 'years': range(0, 101)}

# For every patient question: goal, details needed, YES answer, NO answer
PATIENT = {
    'screening': (('needs_screening', P), ['diabetes_type', 'years'],
                  'Yes, a retinal screening examination is due.',
                  'My rules do not show that a first screening is due yet. Please ask your doctor for the right date.'),
    'referral': (('needs_referral', P), ['grade', 'edema'],
                 'Yes, referral to an ophthalmologist is needed.',
                 'My rules do not show that referral is needed. Regular eye checks must still continue.'),
    'sight': (('sight_threatening', P), ['grade', 'edema'],
              'Yes, these grades fall in the sight-threatening group.',
              'My rules do not place these grades in the sight-threatening group.'),
    'recheck': (('recheck', P, '?when'), ['grade', 'edema'],
                'The eye should be examined again in {when}.',
                'I cannot work out the next examination date from my rules.'),
    'usable': (('result_usable', P), ['image'],
               'Yes, the image quality is good enough to use the screening result.',
               'No, I cannot show that this result is usable. Please retake the image.'),
}


def read_meanings():
    """The plain-English meaning of every rule, from rule_meanings.txt."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_meanings.txt')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8-sig') as f:
        pairs = [line.split(':', 1) for line in f if ':' in line and not line.startswith('#')]
    return {name.strip(): text.strip() for name, text in pairs}


MEANING = read_meanings()


def block(title, items):
    """A heading with points under it. The page shows "- " lines as a list."""
    return '\n\n' + title + ':\n' + '\n'.join('- ' + x for x in items)


def question(key):
    """Our question for a missing detail, with the reason and the choices."""
    why, choices, _ = HELP[key]
    return kb.QUESTIONS[key] + '\n' + why + block('Choose one' if len(choices) > 1 else 'How to answer', choices)


def show(goal):
    """('grade','patient',3) -> grade(patient, 3)"""
    words = [str(a) for a in goal[1:]]
    words = [w if len(w) < 50 else w[:47] + '...' for w in words]
    return goal[0] + '(' + ', '.join(words) + ')'


def show_subst(s):
    return '{' + ', '.join(str(k) + '/' + str(v)[:40] for k, v in s.items()) + '}'


def show_rule(r):
    return r.name + ': IF ' + ' AND '.join(show(g) for g in r.body) + ' THEN ' + show(r.head)


def all_nodes(proof):
    """Every goal in the proof, children first (the order in which they were completed)."""
    out = []
    for child in proof.get('children', []):
        out += all_nodes(child)
    return out + [proof]


def tree(proof, level=0):
    """Turn a proof into indented text."""
    line = '   ' * level + '- ' + show(proof['goal']) + '  by ' + proof['by']
    if proof.get('subst'):
        line += '  ' + show_subst(proof['subst'])
    out = [line]
    for child in proof.get('children', []):
        out += tree(child, level + 1)
    return out


def failed_tree(goal, facts, rules):
    """For a goal that was not proved: show which condition stopped each rule."""
    out = []
    for r in rules:
        s = engine.unify(goal, r.head, {})
        if s is None:
            continue
        out.append('- %s: %s' % (r.name, show(goal)))
        for i, g in enumerate(r.body):
            found = list(engine.prove_all(r.body[:i + 1], facts, rules, s, [], [0]))
            if not found:
                out.append('   - ' + show(engine.fill(g, s)) + '  FAILED')
                break
            s = found[0][0]
            out.append('   - ' + show(engine.fill(g, s)) + '  ok')
    return out


class Bot:
    def __init__(self):
        self.reset()

    def reset(self):
        self.info = {}          # patient details told so far
        self.last = None        # last intent
        self.topic = None       # last topic
        self.waiting = None     # detail we have asked for
        self.result = None      # (goal, proved, proof) of the last answer
        self.others = []        # more proofs, when one answer needs several facts
        self.extra = []         # facts shown as key points
        self.question = ''      # the question that the last answer belongs to
        self.intent = None      # shown in the page for the demonstration

    def facts(self):
        return kb.FACTS + PROJECT_FACTS + DETAILS + [(k, P, v) for k, v in self.info.items()]

    def prove(self, goal):
        ok, s, proof = engine.ask(goal, self.facts(), kb.RULES)
        self.others, self.extra = [], []
        self.result = (goal, ok, proof)
        # read the answer from the proved goal, e.g. definition(edema, <text>)
        return ok, (proof['goal'] if ok else None)

    def add_detail(self, answer, kind, name):
        """Find all key points with backward chaining and put them under the answer."""
        found = engine.backward_chain(('detail', kind, name, '?text'), self.facts(), kb.RULES)
        self.extra = [proof['goal'] for _, proof in found]
        if 'is a sign of diabetic' in answer:       # already said in the answer
            self.extra = [g for g in self.extra if 'a sign of diabetic retinopathy' not in g[3]]
        points = [g[3] for g in self.extra]
        return answer + (block('Key points', points) if points else '')

    def next_questions(self):
        """Buttons for the page: the choices for a missing detail, or useful next questions."""
        if self.waiting:
            return HELP[self.waiting][2]
        key = self.last if self.intent == 'why' else self.intent
        asked = self.question.lower()
        return [q for q in NEXT.get(key, NEXT['other']) if q.lower() != asked
                and not (q == 'Why?' and self.intent == 'why')]

    def details_line(self, keys):
        """Example: Details used: DR grade 3, edema risk 0."""
        words = {'grade': 'DR grade', 'edema': 'edema risk', 'diabetes_type': 'diabetes type',
                 'years': 'years with diabetes', 'image': 'image'}
        return 'Details used: ' + ', '.join('%s %s' % (words[k], self.info[k]) for k in keys if k in self.info) + '.'

    def load(self, values):
        """Take details sent by Phase 1 (see INTEGRATION.md). Wrong values are ignored."""
        self.info.update({k: v for k, v in values.items() if k in ALLOWED and v in ALLOWED[k]})
        return self.info

    def reply(self, text):
        try:
            return self.answer(fix_spelling(text.strip()))
        except NotImplementedError as e:
            return 'engine.py: ' + str(e) + '() is not written yet.'

    def answer(self, text):
        values = find_values(text)

        # 1. the user is answering our question
        if self.waiting:
            key = self.waiting
            m = re.fullmatch(r'\D*(\d+)\D*', text)
            if key not in values and key != 'image' and m and not values and len(text.split()) <= 4:
                values = {key: int(m.group(1))}
            if key in values:
                self.intent = self.last
                return self.patient(self.last, values)

        intent, score = find_intent(text)
        self.intent = intent
        if intent != 'why':
            self.question = text

        if intent == 'why':
            # "why is hard exudate a sign of DR?" names its own question
            feature = find_topic(text, FEATURES)
            if feature and re.search(r'\b(signs?|lesions?|symptoms?)\b', text.lower()):
                self.waiting, self.last, self.topic, self.question = None, 'sign', feature, text
                self.prove(('sign_of_dr', feature))
            return self.why()
        if intent == 'reset':
            self.reset()
            self.intent = 'reset'
            return ('Okay, I have cleared the conversation.\nI no longer remember the earlier details.\n'
                    'You can ask a new question now.')
        if intent == 'hello':
            return ('Hello! I am the VisionSakhi AI assistant.\n'
                    'I answer questions about diabetic retinopathy screening, and I can show my reasoning.'
                    + block('You can ask me about', ['Diabetic retinopathy, its grades and macular edema',
                                                     'Retinal signs such as haemorrhages and exudates',
                                                     'Referral, next exam and image quality',
                                                     'How VisionSakhi and its models work']))
        if intent == 'treatment':
            self.waiting = self.result = None
            return ('I cannot give treatment advice. Please ask an ophthalmologist or your doctor.'
                    + block('What I can do', ['Explain a DR grade or an edema risk',
                                              'Say whether my rules recommend referral',
                                              'Say when my rules give the next exam']))

        # 2. follow-up such as "what about grade 1?" or "and the optic disc?"
        if re.match(r'(and|what about|how about|what if)\b', text.lower()) and self.last:
            if self.last in PATIENT and values:
                self.intent = self.last
                return self.patient(self.last, values)
            if self.last in ('define', 'sign', 'model') and find_topic(text):
                intent = self.last
        self.intent = intent
        # "is it a sign of DR?" uses the topic from the previous question
        topic = find_topic(text)
        feature = find_topic(text, FEATURES)
        if re.search(r'\b(it|they|them|that|this)\b', text.lower()) and not feature \
                and self.topic in FEATURES:
            swapped = re.sub(r'\b(it|they|them|that|this)\b',
                             self.topic.replace('_', ' '), text, count=1)
            new, _ = find_intent(swapped)
            if new in ('sign', 'model', 'define'):
                intent, topic, feature = new, self.topic, self.topic
                self.intent = intent

        if intent in PATIENT:
            return self.patient(intent, values)
        if intent is None:
            if self.waiting:
                return 'Sorry, I need this detail first. ' + question(self.waiting)
            self.result = None
            self.last = None
            return ('I cannot answer that from my knowledge base.\n'
                    'I only know about diabetic retinopathy screening and the VisionSakhi project.'
                    + block('You can ask, for example', ['What is diabetic retinopathy?', 'What does grade 2 mean?',
                                                         'Do I need to see an eye doctor?']))

        self.waiting = None
        self.last = intent
        if intent == 'reason':
            name = find_reason(text)
            ok, got = self.prove(('reason', name, '?text'))
            return self.add_detail(got[2], 'reason', name) if ok else 'I have no fact about that.'
        if intent == 'stages':
            self.topic = 'diabetic_retinopathy'
            rows, proofs = [], []
            for g in ALLOWED['grade']:
                ok, got = self.prove(('grade_name', g, '?name'))
                if ok:
                    rows.append('Grade %s: %s' % (g, got[2]))
                    proofs.append(self.result[2])
            if not rows:
                return 'I have no facts about the stages.'
            self.others = proofs[:-1]
            return ('Diabetic retinopathy is graded in %d stages. A higher grade means more damage to the retina.' % len(rows)
                    + block('The stages', rows) + '\n\nMy rules recommend referral from grade 2 onwards, or with any edema risk.')
        if intent == 'can_show':
            found, proofs = [], []
            for f in FEATURES:
                ok, got = self.prove(('can_show', f))
                if ok:
                    found.append(f.replace('_', ' '))
                    proofs.append(self.result[2])
            if not found:
                return 'I cannot prove that the system shows any sign of DR.'
            self.result = (proofs[-1]['goal'], True, proofs[-1])
            self.others = proofs[:-1]
            return ('The system can show %d signs of diabetic retinopathy.' % len(found)
                    + block('Signs', found) + '\n\nThere is a separate U-Net model for each of them. '
                    'The optic disc is also marked, but it is a normal structure.')
        if intent == 'grade_meaning':
            g = values['grade']
            if re.search(r'\bmy\b', text.lower()):
                self.load(values)           # the user told us, so do not ask again
            ok, got = self.prove(('grade_name', g, '?name'))
            if not ok:
                return 'That is not a DR grade.\nDR grades only go from 0 to 4.' + block('Grades', HELP['grade'][1])
            return self.add_detail('Grade %s means %s.' % (g, got[2]), 'grade_name', g)
        if intent == 'edema_meaning':
            g = values['edema']
            ok, got = self.prove(('edema_name', g, '?name'))
            if not ok:
                return 'That is not an edema risk grade.\nEdema risk grades only go from 0 to 2.' + block('Grades', HELP['edema'][1])
            return self.add_detail('Edema risk %s means %s.' % (g, got[2]), 'edema_name', g)
        if intent == 'define':
            self.topic = feature or topic
            ok, got = self.prove(('definition', self.topic, '?text'))
            return self.add_detail(got[2], 'definition', self.topic) if ok else 'I have no definition for that.'

        # sign / model need a retinal feature
        if not feature:
            self.result = None
            return 'Which retinal feature do you mean?' + block('Choose one', [f.replace('_', ' ') for f in FEATURES])
        self.topic = feature
        word = feature.replace('_', ' ')
        if intent == 'sign':
            ok, got = self.prove(('sign_of_dr', feature))
            answer = ('Yes, %s is a sign of diabetic retinopathy.' if ok else
                      'No, I cannot prove that %s is a sign of diabetic retinopathy.') % word
            main = self.result
            known, got = self.prove(('definition', feature, '?text'))
            self.result = main                              # the sign is the main result
            if known and got[0] == 'definition':
                answer = self.add_detail(answer + ' ' + got[2], 'definition', feature)
                self.extra.insert(0, got)
            return answer
        ok, got = self.prove(('model_for', feature, '?file'))
        if not ok:
            return 'I know no model for %s.' % word
        return 'The model for %s is %s.' % (word, got[2]) + block('Key points', [
            'It is a U-Net segmentation model from Phase 1.',
            'It was trained only for this retinal feature.',
            'It marks the predicted region on the retinal image.',
            'A marked region is a prediction, not a confirmed finding.'])

    def patient(self, intent, values):
        self.last = intent
        for key, v in values.items():
            if v not in ALLOWED[key]:
                self.waiting = key
                return 'That value is not valid. ' + question(key)
            self.info[key] = v
        goal, needs, yes, no = PATIENT[intent]
        for key in needs:
            if key == 'years' and self.info.get('diabetes_type') == 2:
                continue        # the first exam for type 2 does not depend on years
            if key not in self.info:
                self.waiting = key
                self.result = None
                return question(key)
        self.waiting = None
        ok, got = self.prove(goal)
        if not ok and intent == 'usable':
            retake, _ = self.prove(('retake_image', P))
            if not retake:
                self.prove(goal)        # keep the failed goal for "Why?"
        if ok and intent == 'recheck':
            yes = yes.format(when=got[2])
        if self.result[1]:      # the rule at the top of the proof gives the reason
            name = self.result[2]['by']
            reason = 'Rule %s: %s' % (name, MEANING.get(name, 'see "Show reasoning".'))
        else:
            tried = [r.name for r in kb.RULES if r.head[0] == goal[0]]
            reason = 'I checked %s, and no rule had all its conditions met.' % ', '.join(tried)
        return ((yes if ok else no) + block('Why this answer', [self.details_line(needs), reason])
                + block('What to do next', STEPS[intent][0 if ok else 1]) + '\n' + NOTE)

    def why(self):
        if self.waiting:
            return 'I asked because my rules need this detail. ' + question(self.waiting)
        if not self.result:
            return ('There is no answer to explain yet.\nAsk me a question first.\n'
                    'Then type "Why?" and I will show the facts and rules.')
        goal, ok, proof = self.result
        out = ['Question: ' + self.question]
        if ok:
            nodes = [n for p in self.others + [proof] for n in all_nodes(p)]
            used = [n['by'] for n in nodes]
            proved = [show(p['goal']) for p in self.others + [proof]]
            out.append('Conclusion: ' + ', '.join(proved) + (' are proved.' if self.others else ' is proved.'))
            facts = dict.fromkeys([show(n['goal']) for n in nodes if n['by'] == 'fact']     # no repeats
                                  + [show(g) for g in self.extra])
            out += ['', 'Facts used:'] + ['- ' + f for f in facts]
            rules = [show_rule(r) for r in kb.RULES if r.name in used]
            out += ['', 'Rules applied:'] + (['- ' + r for r in rules] or ['- none, the answer is a stored fact'])
            out += ['', 'Proof tree (goal first, {variable/value} = substitution):']
            for p in self.others + [proof]:
                out += tree(p)
        else:
            tried = [show_rule(r) for r in kb.RULES if r.head[0] == goal[0]]
            out.append('Conclusion: I could not prove ' + show(goal) + '.')
            if self.info and goal[1] == P:
                out += ['', 'Facts you gave me:'] + ['- ' + show((k, P, v)) for k, v in self.info.items()]
            out += ['', 'Rules I tried:'] + (['- ' + r for r in tried] or ['- none'])
            out += ['', 'Where each rule stopped:'] + (failed_tree(goal, self.facts(), kb.RULES) or ['- no rule matches'])
            out += ['', 'No rule had all its conditions satisfied. "Not proved" does not mean "false".']
        return '\n'.join(out)
