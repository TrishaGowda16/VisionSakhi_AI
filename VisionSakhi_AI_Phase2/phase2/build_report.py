"""Makes VisionSakhi_Phase2_Report.docx from the real project:  python build_report.py
Rules, code, proofs, test results and the comparison are read from your files.
Red [TO DO] marks show what is still missing. Run it again after every change."""
import csv
import inspect
import os
import subprocess
import sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
import engine
import knowledge_base as kb
from dialogue import Bot, show
from show_trees import QUERIES, proofs

FILE = 'VisionSakhi_Phase2_Report.docx'
todo = []
doc = Document()
num = {'h': 0, 'fig': 0, 'tab': 0}


# ---------- small helpers ----------
def setup():
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
    for name, size in [('Normal', 12), ('Heading 1', 16), ('Heading 2', 13), ('Title', 24), ('Caption', 11),
                       ('List Bullet', 12)]:
        st = doc.styles[name]
        st.font.name, st.font.size = 'Times New Roman', Pt(size)
        fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for k in list(fonts.attrib):
            if 'Theme' in k:
                del fonts.attrib[k]
        for k in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
            fonts.set(qn(k), 'Times New Roman')
        st.font.color.rgb = RGBColor(0, 0, 0)
    doc.styles['Normal'].paragraph_format.space_after = Pt(8)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.15
    doc.styles['Heading 1'].paragraph_format.space_before = Pt(18)
    f = s.footer.paragraphs[0]
    f.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(f, 'PAGE')


def field(p, code):
    for kind, text in [('begin', None), (None, code), ('end', None)]:
        r = p.add_run()
        if kind:
            el = OxmlElement('w:fldChar')
            el.set(qn('w:fldCharType'), kind)
        else:
            el = OxmlElement('w:instrText')
            el.set(qn('xml:space'), 'preserve')
            el.text = text
        r._r.append(el)


def missing(text, p=None):
    todo.append(text)
    r = (p or doc.add_paragraph()).add_run('[TO DO: ' + text + ']')
    r.font.color.rgb = RGBColor(0xC0, 0, 0)
    r.bold = True


def h(text):
    num['h'] += 1
    doc.add_heading('%d. %s' % (num['h'], text), 1)


def para(*texts):
    for t in texts:
        doc.add_paragraph(t).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def bullets(items):
    for t in items:
        doc.add_paragraph(t, 'List Bullet')


def code(text, size=9):
    for line in (text.splitlines() if isinstance(text, str) else text):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1
        r = p.add_run(line)
        r.font.name, r.font.size = 'Consolas', Pt(size)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def caption(kind, text):
    num[kind] += 1
    p = doc.add_paragraph('%s %d: %s' % ('Figure' if kind == 'fig' else 'Table', num[kind], text), 'Caption')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = kind == 'tab'


def table(head, rows, widths, size=10):
    t = doc.add_table(1, len(head), 'Table Grid')
    t.autofit = False
    for c, x in zip(t.rows[0].cells, head):
        c.text = ''
        c.paragraphs[0].add_run(x).bold = True
        sh = OxmlElement('w:shd')
        sh.set(qn('w:val'), 'clear')
        sh.set(qn('w:fill'), 'DCE9EC')
        c._tc.get_or_add_tcPr().append(sh)
    rep = OxmlElement('w:tblHeader')
    t.rows[0]._tr.get_or_add_trPr().append(rep)
    for row in rows:
        cells = t.add_row().cells
        for c, x in zip(cells, row):
            if x is None:
                r = c.paragraphs[0].add_run('[TO DO]')
                r.font.color.rgb = RGBColor(0xC0, 0, 0)
            else:
                c.text = str(x)
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for c, w in zip(row.cells, widths):
            c.width = Cm(w)
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1
                for r in p.runs:
                    r.font.size = Pt(size)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def figure(path, text, width=16):
    if os.path.exists(path):
        doc.add_picture(path, Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    else:
        missing('save your own screenshot as ' + path)
    caption('fig', text)


def read_pairs(path, mark):
    out = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8-sig') as f:
            for line in f:
                if mark in line and not line.startswith('#'):
                    k, v = line.split(mark, 1)
                    out[k.strip()] = v.strip()
    return out


def written(name):
    return 'NotImplementedError' not in inspect.getsource(getattr(engine, name))


def show_code(name):
    if written(name):
        code(inspect.getsource(getattr(engine, name)))
    else:
        missing('write %s() in engine.py' % name)


def fol(r):
    names = []
    for g in [r.head] + r.body:
        names += [a for a in g[1:] if engine.is_var(a) and a not in names]
    sign = {'ge': '≥', 'le': '≤', 'eq': '='}
    def lit(g):
        return '%s %s %s' % (g[1], sign[g[0]], g[2]) if g[0] in sign else show(g)
    return ('∀' + ', '.join(names) + ' ' + ' ∧ '.join(lit(g) for g in r.body) + ' → ' + lit(r.head)).replace('?', '')


# ---------- the report ----------
def title_page(d):
    for text, size in [('VisionSakhi AI', 26), ('Phase 2: Customized AI Chatbot', 20),
                       ('Explainable AI for Diabetic Retinopathy Screening in Rural India', 14)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(26)
        r = p.add_run(text)
        r.bold, r.font.size = True, Pt(size)
    p = doc.add_paragraph('Course: Artificial Intelligence (BCS515B)     Semester: V')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(40)
    for label in ['Student 1 name', 'Student 1 USN', 'Student 2 name', 'Student 2 USN',
                  'Section', 'Faculty', 'College', 'GitHub']:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(label + ': ').bold = True
        if d.get(label):
            p.add_run(d[label])
        else:
            missing(label + ', in report_details.txt', p)
    doc.add_page_break()


def results_rows():
    if not os.path.exists('results.csv'):
        return []
    with open('results.csv', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def build():
    setup()
    ready = all(written(n) for n in ('unify', 'forward_chain', 'backward_chain'))
    details = read_pairs('report_details.txt', '=')
    title_page(details)

    def own(label, hint):
        if details.get(label):
            para(details[label])
        else:
            missing(hint + ' ("%s" in report_details.txt)' % label)

    p = doc.add_paragraph()
    p.add_run('Contents').bold = True
    p = doc.add_paragraph()
    field(p, 'TOC \\o "1-1" \\h')
    p.add_run('  In Word, press Ctrl+A and then F9 to fill the contents.')
    doc.add_page_break()

    h('Introduction')
    para('Diabetic retinopathy (DR) is damage to the retina caused by diabetes. It can lead to loss of sight, and early screening helps to find it in time. In rural areas it can be difficult to reach an eye specialist.',
         'VisionSakhi AI is our academic prototype for DR screening. Phase 1 analyses retinal images with deep learning. Phase 2, described in this report, adds a chatbot that answers questions about screening by logical reasoning and shows how it reached each answer.',
         'The system is not clinically validated. It does not replace an ophthalmologist.')
    h('Problem Statement')
    para('Phase 1 gives a DR grade, an edema risk and segmentation maps, but a user may not know what these results mean or what to do next. A general chatbot can produce a fluent answer without a reason that can be checked. We need a chatbot for this domain that works offline, answers only from stated facts and rules, and explains every conclusion.')
    h('Objectives')
    bullets(['Recognise the intent of a question in natural language.',
             'Represent screening knowledge as facts and at least 15 first-order logic rules.',
             'Implement unification, forward chaining and backward chaining in Python.',
             'Keep the context of a conversation and ask for missing details.',
             'Explain each answer with the facts, rules and substitutions that were used.',
             'Prove three queries by forward chaining, backward chaining and resolution.',
             'Compare Phase 1 and Phase 2 on the same ten questions.'])
    h('Phase 1 Overview')
    para('Phase 1 is a Flask web application with login, patient registration, image upload, AI screening, screening history, PDF reports and a chatbot. Data is stored in SQLite.',
         'The classifier was trained on the IDRiD dataset (413 training and 103 test images). We also worked with the EyePACS dataset (28,086 training and 7,022 validation images).')
    caption('tab', 'Phase 1 models')
    table(['Model file', 'Purpose'], [
        ['Disease_Grading_finetuned_best.keras', 'DR grade (5 classes) and edema risk (3 classes), MobileNetV2 backbone'],
        ['MA_UNet_best.keras', 'Microaneurysms'], ['HE_UNet_best.keras', 'Haemorrhages'],
        ['OD_UNet_best.keras', 'Optic disc'], ['SE_UNet_v2_best.keras', 'Soft exudates'],
        ['EX_UNet_best.keras', 'Hard exudates']], [7.5, 8.5])
    caption('tab', 'Phase 1 classification results, recorded in separate experiments')
    table(['Experiment', 'Accuracy', 'Macro F1'], [
        ['EyePACS validation', '75.41%', '42.01%'], ['IDRiD experiment', '55.34%', '42.39%'],
        ['Older IDRiD experiment', '44.66%', '31.25%']], [8, 4, 4])
    para('These values come from different experiments and must not be read as one result. The macro F1 is much lower than the accuracy, which means that some classes are recognised poorly.')
    h('Phase 1 Architecture')
    para('The user selects a patient and uploads a fundus image. The image is resized to 224 x 224 x 3 for the classifier. MobileNetV2 extracts features, followed by global average pooling, dropout, a dense layer of 256 units and two output heads. The five U-Net models mark the retinal features. The application then shows separate overlays and one combined map, and saves the result.')
    h('Phase 2 Objectives')
    para('Phase 2 does not change any trained model. It adds an explainable reasoning layer for the same domain. The answer must follow from the knowledge base, and when it does not, the chatbot must say so.')
    h('Phase 2 Architecture')
    figure('docs/architecture.png', 'Architecture of the Phase 2 chatbot', 13)
    para('app.py receives the message. dialogue.py asks intents.py for the type of question and checks whether any patient detail is missing. It then gives a goal to engine.py, which tries to prove it from the facts and rules. The proof is stored, so that "Why?" can show it.')
    h('Intent Recognition')
    para('Four techniques are used together. Keywords find names such as "haemorrhage" or "U-Net". Regular expressions read values such as "grade 3" and recognise fixed forms such as "Why?". TF-IDF turns the remaining sentences into vectors, giving more weight to words that are rare in the example sentences. Cosine similarity compares the question with every example, and the intent of the closest example is selected.',
         'If the best similarity is below 0.35, the chatbot says that it cannot answer. Some intents also need a domain word, so "Should I invest in stocks?" is not taken as an eye question. Close spelling mistakes such as "retinopaty" are corrected first.')
    from intents import find_intent
    caption('tab', 'Intents found for sample questions (real output)')
    qs = ['What is diabetic retinopathy?', 'Why do you use U-Net?', 'Should I visit an ophthalmologist?',
          'Can a blurry retinal image be analysed?', 'What are its stages?', 'Who won the cricket world cup?']
    found = [find_intent(q) for q in qs]
    table(['Question', 'Intent', 'Score'], [[q, i or 'not understood', '%.2f' % s] for q, (i, s) in zip(qs, found)], [9, 4.5, 2.5])
    h('Knowledge-Base Design')
    para('Knowledge is stored as facts and rules. A fact is a tuple, for example (\'grade\', \'patient\', 3), which means grade(patient, 3). A rule has a head (the conclusion) and a body (the conditions, joined by AND). Names that begin with "?" are variables. The knowledge base contains %d stored facts. Details given by the user are added as facts during the conversation.' % len(kb.FACTS))
    names = {}
    for f in kb.FACTS:
        names[f[0]] = names.get(f[0], 0) + 1
    caption('tab', 'Facts in knowledge_base.py')
    table(['Predicate', 'Number of facts'], sorted(names.items()), [10, 6])
    h('First-Order Logic Rules')
    if len(kb.RULES) < 15:
        missing('knowledge_base.py has %d rules, at least 15 are needed' % len(kb.RULES))
    if kb.RULES:
        para('The rules follow the ICO 2017 guideline tables for high-resource settings (referral and time of the next examination), the ADA guidance (first eye examination) and the grade definitions of the IDRiD dataset. Some limits are our own cautious choices: severe NPDR is counted as sight-threatening, edema risk 2 is counted as sight-threatening, and the two edema risk grades use the ICO times for edema away from the centre and at the centre. These choices are marked P in knowledge_base.py.')
        mean = read_pairs('rule_meanings.txt', ':')
        for r in kb.RULES:
            if not mean.get(r.name):
                todo.append('meaning of %s in rule_meanings.txt' % r.name)
        caption('tab', 'Domain rules')
        table(['Rule', 'First-order logic', 'Meaning'], [[r.name, fol(r), mean.get(r.name) or None] for r in kb.RULES], [1.3, 8.7, 6])
    h('Unification')
    para('Unification finds values for variables that make two terms equal. The result is a substitution. For example, cie(x, c) and cie(Ananya, 22) unify with {x/Ananya, c/22}. If no such values exist, the function returns None.')
    show_code('unify')
    h('Forward Chaining')
    para('Forward chaining starts from the facts. It fires every rule whose conditions are true, adds the new fact, and repeats until a full round gives nothing new. It is data driven.')
    show_code('forward_chain')
    h('Backward Chaining')
    para('Backward chaining starts from the goal. It looks for a fact or a rule head that unifies with the goal, and then tries to prove each condition of that rule. It is goal driven, so it does not derive facts that the question does not need. The chatbot uses it to answer questions.')
    show_code('backward_chain')
    show_code('prove_goal')
    show_code('prove_all')
    h('Dialogue Management')
    para('The Bot class remembers the patient details, the last intent and the last topic. If a detail is missing, the chatbot asks for it and treats the next short reply as the answer. "What about grade 1?" changes one detail and keeps the rest. "What are its stages?" uses the previous topic. "Clear chat" removes everything.')
    h('Explanation Facility')
    para('After an answer, "Why?" or "Show reasoning" displays the question, conclusion, facts, rules, substitutions and proof tree. These come from the proof returned by the inference engine. They are not written separately. If the goal was not proved, the chatbot lists the rules that it tried.')
    if ready and kb.RULES:
        bot = Bot()
        chat = []
        for q in ['My screening result shows grade 3 and edema risk 1.', 'Do I need to see an eye doctor?', 'Why?']:
            chat += ['User: ' + q, 'Bot:  ' + bot.reply(q), '']
        para('Real conversation with the chatbot:')
        code('\n'.join(chat))
    else:
        missing('a sample conversation appears here when the engine and rules are finished')
    h('Flask Interface')
    para('The page has a list of saved chats on the left and the conversation on the right, with "New chat", "Show reasoning", "Clear chat" and a dark mode. The recognised intent is shown under every answer. Empty messages and invalid values are handled. Each chat has its own memory. Chats are saved only in the user\'s browser. When an old chat is opened, the chatbot rebuilds its memory from the saved questions, so follow-up questions still work.')
    figure('docs/screenshot_chat.png', 'Chatbot answering a question')
    figure('docs/screenshot_why.png', 'Reasoning shown for an answer')
    h('Integration of Phase 1 and Phase 2')
    para('The two applications run separately, Phase 1 on port 5000 and Phase 2 on port 5001. Phase 2 can be opened with the result in the address, for example http://127.0.0.1:5001/?grade=3&edema=1&image=clear. The chatbot checks the values and uses them as facts, so the user does not type them again. No patient name is sent, the Phase 1 database is not opened, and no model file is changed.')
    own('Phase 1 link', 'write whether you added the link to the Phase 1 page, see INTEGRATION.md')

    parts = []
    if ready and kb.RULES:
        parts = [(show(g) + (', given ' + ', '.join(show(f) for f in e) if e else ''), proofs(g, e)) for g, e in QUERIES]
    for title, key, intro in [
            ('Forward-Chaining Proofs', 'forward', 'The numbered lines show each rule that fired, with its substitution and the new fact.'),
            ('Backward-Chaining Proof Trees', 'backward', 'The goal is at the top. Each indented line is a condition needed by the line above it.'),
            ('Resolution Proofs', 'resolution', 'Each rule is changed to clause form (CNF), so A ∧ B → C becomes ¬A ∨ ¬B ∨ C. The opposite of the query is added. If resolution reaches the empty clause, there is a contradiction and the query is proved. If no clause can be resolved further, the query is not entailed by the knowledge base.')]:
        h(title)
        para(intro)
        if not parts:
            missing('appears here when the engine and rules are finished')
        for n, (g, p) in enumerate(parts, 1):
            doc.add_heading('Query %d: %s' % (n, g), 2)
            code(p[key], 8.5)

    h('Comparison of Phase 1 and Phase 2')
    rows = results_rows()
    if rows:
        keys = ['Phase 1 answer', 'Phase 1 Correct/Wrong', 'Phase 2 Correct/Wrong', 'Better (1/2/Same)', 'Why better']
        empty = sum(1 for r in rows for k in keys if not r.get(k))
        if empty:
            missing('%d empty boxes in results.csv (Phase 1 answers, Correct/Wrong, Better, Why better)' % empty)
        else:
            para('The same ten questions were asked in both systems. The answers and times were recorded in results.csv.')
        caption('tab', 'Answers of both systems')
        table(['No', 'Query', 'Correct answer', 'Phase 1 answer', 'Phase 2 answer'],
              [[r['No'], r['Query'], r['Correct answer'], r['Phase 1 answer'] or None,
                r['Phase 2 answer'].split('\n\n')[0]] for r in rows], [1, 3, 3.2, 4.4, 4.4], 9)
        caption('tab', 'Evaluation')
        table(['No', 'Kind', 'Phase 1', 'Seconds', 'Phase 2', 'Seconds', 'Better', 'Why'],
              [[r['No'], r['Kind'], r['Phase 1 Correct/Wrong'] or None, r.get('Phase 1 seconds') or None, r['Phase 2 Correct/Wrong'] or None,
                r['Phase 2 seconds'], r['Better (1/2/Same)'] or None, r.get('Why better') or None] for r in rows],
              [1, 2.8, 1.8, 1.7, 1.8, 1.7, 1.5, 3.7], 9)
    else:
        missing('run python run_queries.py, then fill in results.csv')
    own('Comparison conclusion', 'two or three sentences: what did you learn from the comparison?')
    h('Testing and Results')
    para('The tests check unification, both chaining methods, resolution, intents, dialogue and the web page. This is the output of the last run:')
    run = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--tb=no', '-p', 'no:cacheprovider'], capture_output=True, text=True)
    code([x for x in run.stdout.splitlines() if x.strip()][-15:] or ['pytest is not installed'])
    if run.returncode:
        missing('some tests do not pass yet')
    h('Limitations')
    bullets(['The chatbot knows only its stored facts and rules.',
             '"Not proved" does not mean "false", and it is not a medical all-clear.',
             'The chatbot does not see the image. It depends on the grades it receives.',
             'There is no automatic image-quality check. The user states whether the image is clear.',
             'The edema grade is a risk prediction, and segmentation maps are not confirmed lesions.',
             'Intent recognition covers English only and can miss unusual wording.',
             'The rules were not reviewed by an ophthalmologist.'])
    h('Conclusion')
    para('Phase 2 extends VisionSakhi AI with an offline chatbot based on first-order logic. Its answers follow from stated facts and rules, and the user can see the proof. Phase 1 recognises patterns in images, and Phase 2 reasons about the result in a way that can be checked. Future work includes expert review of the rules, support for Kannada, and a real image-quality check.')
    h('Use of AI Tools')
    own('AI use', 'state which parts were made with AI help, as your faculty requires')
    h('References')
    refs = ['S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, 4th ed., Pearson, 2020.',
            'T. Y. Wong et al., "Guidelines on Diabetic Eye Care: The International Council of Ophthalmology Recommendations for Screening, Follow-up, Referral, and Treatment Based on Resource Settings," Ophthalmology, vol. 125, no. 10, pp. 1608-1622, 2018.',
            'P. Porwal et al., "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research," Data, vol. 3, no. 3, 25, 2018.',
            'O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.',
            'M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR, 2018.',
            'American Diabetes Association Professional Practice Committee, "12. Retinopathy, Neuropathy, and Foot Care: Standards of Care in Diabetes-2026," Diabetes Care, vol. 49, suppl. 1, pp. S261-S276, 2025.',
            'International Council of Ophthalmology, ICO Guidelines for Diabetic Eye Care, updated 2017.',
            'F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.']
    for i, r in enumerate(refs, 1):
        para('[%d] %s' % (i, r))
    doc.save(FILE)


if __name__ == '__main__':
    build()
    print('Saved ' + FILE)
    print('\nStill to do (%d):' % len(todo) if todo else 'Nothing is missing.')
    for t in todo:
        print(' -', t)
