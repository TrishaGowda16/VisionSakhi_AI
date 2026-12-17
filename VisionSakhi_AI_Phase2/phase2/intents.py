"""PART 1 - INTENT RECOGNITION: regular expressions + TF-IDF with cosine similarity."""
import re
from difflib import get_close_matches
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Things the user can name, and the words they may use for them
FEATURES = {
    'microaneurysm': r'micro ?-?aneurysms?',
    'haemorrhage': r'ha?emorrhages?|bleeding',
    'hard_exudate': r'hard exudates?',
    'soft_exudate': r'soft exudates?|cotton[ -]wool( spots?)?',
    'optic_disc': r'optic dis[ck]s?',
}
TOPICS = dict(FEATURES, **{
    'edema': r'(diabetic )?(macular )?o?edema|\bdme\b',
    'fundus_photo': r'fundus (photo\w*|images?|cameras?)',
    'unet': r'\bu-?net( models?)?\b',
    'mobilenet': r'mobile ?net( ?v2)?',
    'image_quality': r'image quality',
    'limitations': r'limitations?( of (the )?(vision ?sakhi( ai)?|system|project))?',
    'workflow': r'(vision ?sakhi( ai)? )?work ?flow',
    'prevention': r'(prevent\w*|avoid)(?=.*(retinopathy|\bdr\b|blind|vision|eye))',
    'accuracy': r'accura\w+',
    'architecture': r'((vision ?sakhi( ai)?|project|system) )?architecture',
    'technology': r'technolog(y|ies)( stack)?|tech stack',
    'visionsakhi': r'vision ?sakhi( ai)?',
    'overlay': r'combined (segmentation )?(maps?|overlays?)|(combined )?(overlays?|segmentation maps?)',
    'segmentation': r'segmentation\b(?! model)',
    'diabetic_retinopathy': r'diabetic retinopathy|retinopathy|\bdr\b(?! grade)',
    'macula': r'\bmacula\b',
    'retina': r'\bretina\b',
    'diabetes': r'\bdiabetes\b',
})

# "Why" questions about the design. These have their own facts: reason(name, text)
REASONS = {
    'five_models': r'(why|purpose|reason).*(five|5|separate|many|multiple).*(model|u-?net)',
    'combined_map': r'(why|purpose|use of|reason|need).*(combined|overlay)',
    'unet': r'(why|purpose|reason).*u-?net',
    'mobilenet': r'(why|purpose|reason).*mobile ?net',
}
WHY = (r'(why|how come|explain why|how do you know|how did you)\b'
       r'|(which|what) (rules?|facts?) (was|were|did|is|are)\b.*(appl|us)')

# Words that users often spell wrongly
VOCAB = ['retinopathy', 'diabetic', 'diabetes', 'microaneurysm', 'microaneurysms', 'haemorrhage',
         'haemorrhages', 'hemorrhage', 'hemorrhages', 'exudate', 'exudates', 'macula', 'macular', 'edema',
         'segmentation', 'ophthalmologist', 'screening', 'referral', 'proliferative',
         'moderate', 'severe', 'blurred', 'blurry', 'visionsakhi', 'architecture', 'limitations']

# Example sentences for each intent. FEATURE / TOPIC stand for any name above.
EXAMPLES = {
    'define': ['what is TOPIC', 'define TOPIC', 'explain TOPIC', 'meaning of TOPIC',
               'tell me about TOPIC', 'what does TOPIC mean', 'what are TOPIC',
               'how does TOPIC work', 'what are the TOPIC', 'what TOPIC is used',
               'how can i TOPIC diabetic retinopathy', 'how to TOPIC dr', 'how TOPIC is the model',
               'what is the TOPIC of the model'],
    'grade_meaning': ['what does grade 3 mean', 'what is grade 2', 'meaning of dr grade 4',
                      'explain grade 1', 'name of grade 0'],
    'edema_meaning': ['what does edema risk 2 mean', 'what is edema grade 1',
                      'meaning of edema risk 0', 'explain edema risk grade 1'],
    'sign': ['is TOPIC a sign of diabetic retinopathy', 'does TOPIC indicate retinopathy',
             'is TOPIC a lesion', 'does TOPIC mean retinopathy', 'is TOPIC a symptom of dr', 'does TOPIC show disease'],
    'model': ['which model detects TOPIC', 'which model finds TOPIC', 'is TOPIC segmented',
              'can the system detect TOPIC', 'is there a model for TOPIC'],
    'screening': ['do i need eye screening', 'should i get my eyes checked',
                  'is a retinal screening needed', 'when should a diabetic have an eye exam',
                  'i have diabetes should i be screened'],
    'referral': ['do i need to see an eye doctor', 'does the patient need referral',
                 'should i visit an ophthalmologist', 'is a specialist needed',
                 'should the patient be referred', 'do i need a doctor',
                 'should i consult a specialist'],
    'sight': ['is this sight threatening', 'is my vision in danger', 'can i lose my sight',
              'is it dangerous for the eyes', 'is the patient at risk of vision loss',
              'can i go blind'],
    'recheck': ['when should i come back', 'when is the next check up',
                'how soon should the eye be examined again', 'when to repeat the exam',
                'how long until the next screening', 'when should i get checked again'],
    'usable': ['can i trust this result', 'is the image good enough', 'is the result reliable',
               'can a blurry retinal image be analysed', 'can a blurred image be used',
               'can this photo be used', 'is my photo okay to use', 'my image is blurred is the result usable'],
}

# The sentence must also contain one of these words, so that
# "should I invest in stocks?" is not taken as an eye question.
MUST_HAVE = {
    'screening': r'eye|retina|screen|exam|diabet',
    'referral': r'doctor|ophthalmologist|specialist|refer',
    'sight': r'sight|vision|blind|eye',
    'recheck': r'check|exam|screen|come back|visit|eye',
    'usable': r'image|photo|picture|result|scan',
}
# The bot never gives treatment advice
TREATMENT = r'\b(treat\w*|cure\w*|dos(e|age)|insulin|medicines?|tablets?|drops|surgery|laser|injections?)\b'

LIMIT = 0.35      # below this similarity the bot says it did not understand

names, lines = [], []
for name in EXAMPLES:
    for line in EXAMPLES[name]:
        names.append(name)
        lines.append(line.lower())
tfidf = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'\b\w+\b')
matrix = tfidf.fit_transform(lines)


def fix_spelling(text):
    """retinopaty -> retinopathy. Only long words that are very close are changed."""
    def fix(m):
        w = m.group(0)
        near = get_close_matches(w.lower(), VOCAB, 1, 0.85) if len(w) > 5 else []
        return near[0] if near and near[0] != w.lower() else w
    return re.sub(r'[A-Za-z]+', fix, text)


def find_reason(text):
    for name, pattern in REASONS.items():
        if re.search(pattern, text.lower()):
            return name
    return None


def find_topic(text, table=TOPICS):
    for name, pattern in table.items():
        if re.search(pattern, text.lower()):
            return name
    return None


def find_values(text):
    """Pull patient details out of a sentence, e.g. {'grade': 3, 'edema': 1}."""
    t = text.lower()
    out = {}
    m = re.search(r'type[ -]?([12])\b', t)
    if m:
        out['diabetes_type'] = int(m.group(1))
    m = re.search(r'(\d+) ?(years?|yrs?)', t)
    if m:
        out['years'] = int(m.group(1))

    m = re.search(r'o?edema( risk)?( grade)?( is| of|=|:)? ?(\d+)', t)
    if m:
        out['edema'] = int(m.group(4))
        t = t.replace(m.group(0), ' ')
    elif re.search(r'\bno (macular )?o?edema', t):
        out['edema'] = 0

    m = re.search(r'grade( is| of|=|:)? ?(\d+)', t)
    if m:
        out['grade'] = int(m.group(2))
    elif re.search(r'\bno (dr|retinopathy|diabetic retinopathy)\b', t):
        out['grade'] = 0
    elif re.search(r'\bmild\b', t):
        out['grade'] = 1
    elif re.search(r'\bmoderate\b', t):
        out['grade'] = 2
    elif re.search(r'\bsevere\b', t):
        out['grade'] = 3
    elif re.search(r'(?<!non)(?<!non[ -])proliferative|\bpdr\b', t):
        out['grade'] = 4

    if re.search(r'not (clear|sharp)|unclear|(?<!not )\bblur', t):
        out['image'] = 'blurred'
    elif re.search(r'not blur|\bclear\b|\bsharp\b', t):
        out['image'] = 'clear'
    return out


def find_intent(text):
    """Return (intent, score). The intent is None if nothing is close enough."""
    t = text.lower().strip()
    if find_reason(t):
        return 'reason', 1.0
    if re.match(WHY, t):
        return 'why', 1.0
    if re.search(r'\b(reset|start over|new patient|clear (the )?(chat|conversation))\b', t):
        return 'reset', 1.0
    if re.match(r'(hi|hello|hey|help|good (morning|afternoon|evening))\b', t):
        return 'hello', 1.0
    if re.search(TREATMENT, t):
        return 'treatment', 1.0

    if re.search(r'\b(which|what)\b.*\b(signs?|lesions?)\b.*\b(show|detect|find|mark|segment)', t):
        return 'can_show', 1.0
    if re.search(r'\b(stages?|grades|levels)\b', t) and not re.search(r'\d', t) \
            and re.search(r'\b(its|dr|npdr|retinopathy|disease)\b|^(what are|list|name|explain) (the )?(stages?|grades)\W*$', t):
        return 'stages', 1.0
    # "my screening result shows grade 3"
    if re.search(r'\bmy\b.*\b(result|report|grade|screening)\b', t) and 'grade' in find_values(t) \
            and re.search(r'\b(is|shows?|says?|got|was)\b', t) \
            and not re.search(r'\?|\b(should|do|does|can|when|need)\b', t):
        return 'grade_meaning', 1.0

    # replace the first named feature/topic by the word "topic"
    topic = find_topic(t)
    if topic:
        t = re.sub(TOPICS[topic], 'topic', t, count=1)
    scores = cosine_similarity(tfidf.transform([t]), matrix)[0]
    # also compare the original sentence and keep the better score
    scores2 = cosine_similarity(tfidf.transform([text.lower()]), matrix)[0]
    if scores2.max() > scores.max():
        scores = scores2
    best = scores.argmax()
    score = float(scores[best])
    intent = names[best]
    if score < LIMIT:
        return None, score
    if intent in MUST_HAVE and not re.search(MUST_HAVE[intent], text.lower()):
        return None, score
    # "grade 2" and "edema risk 2" look alike, so the value decides which one is meant
    if intent == 'edema_meaning' and 'edema' not in find_values(text) and 'grade' in find_values(text):
        return 'grade_meaning', score
    if intent == 'grade_meaning' and 'grade' not in find_values(text) and 'edema' in find_values(text):
        return 'edema_meaning', score
    if intent == 'define' and topic == 'edema' and 'edema' in find_values(text):
        return 'edema_meaning', score
    # "what is severe NPDR" is a question about a grade
    if intent == 'define' and not topic and 'grade' in find_values(text):
        return 'grade_meaning', score
    # these intents make no sense without a named topic or a number
    if intent in ('define', 'sign', 'model') and not topic:
        return None, score
    if intent == 'grade_meaning' and 'grade' not in find_values(text):
        return None, score
    if intent == 'edema_meaning' and 'edema' not in find_values(text):
        return None, score
    return intent, score
