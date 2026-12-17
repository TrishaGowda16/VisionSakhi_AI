"""Checks intents, dialogue and the Flask page. The engine is replaced by fixed
answers here, so these tests say nothing about engine.py or the rules."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import dialogue
import engine
from app import app
from intents import find_intent, find_values


@pytest.fixture
def answer(monkeypatch):
    """answer[0] is what the pretend engine returns: a proved goal, or None."""
    box = [None]

    def fake(goal, facts, rules):
        if box[0] is None:
            return False, {}, None
        return True, {}, {'goal': box[0], 'by': 'R1', 'subst': {'?p': 'patient'}, 'children': []}
    monkeypatch.setattr(engine, 'ask', fake)
    return box


@pytest.mark.parametrize('text, intent', [
    ('What is a microaneurysm?', 'define'),
    ('Could you explain what cotton wool spots are?', 'define'),
    ('How does U-Net work?', 'define'),
    ('What is MobileNetV2?', 'define'),
    ('What are the limitations of VisionSakhi?', 'define'),
    ('Explain the VisionSakhi workflow', 'define'),
    ('What does DR grade 3 mean?', 'grade_meaning'),
    ('What does edema risk 2 mean?', 'edema_meaning'),
    ('Is the optic disc a sign of diabetic retinopathy?', 'sign'),
    ('Which model detects haemorrhages?', 'model'),
    ('Do I need eye screening?', 'screening'),
    ('Do I need to consult an eye specialist?', 'referral'),
    ('Should I visit an ophthalmologist?', 'referral'),
    ('Can I go blind?', 'sight'),
    ('When should I get checked again?', 'recheck'),
    ('Is my photo okay to use?', 'usable'),
    ('What insulin dose should I take?', 'treatment'),
    ('Why?', 'why'),
    ('Who won the cricket world cup?', None),
    ('What is the capital of France?', None),
    ('Should I invest in stocks?', None),
])
def test_intent(text, intent):
    assert find_intent(text)[0] == intent


def test_values():
    assert find_values('type 1 for 7 years') == {'diabetes_type': 1, 'years': 7}
    assert find_values('grade is 3 and edema risk is 1') == {'grade': 3, 'edema': 1}
    assert find_values('the image is not blurred') == {'image': 'clear'}


def test_asks_for_missing_details_then_answers(answer):
    bot = dialogue.Bot()
    assert 'DR grade' in bot.reply('Do I need to see an eye doctor?')
    assert 'edema risk' in bot.reply('3')
    answer[0] = ('needs_referral', 'patient')
    assert bot.reply('1').startswith('Yes')
    assert bot.info == {'grade': 3, 'edema': 1}
    assert 'R1' in bot.reply('Why?')


def test_follow_up_keeps_context(answer):
    bot = dialogue.Bot()
    bot.reply('Do I need a doctor? My grade is 3 and edema risk is 1')
    bot.reply('what about grade 1?')
    assert bot.last == 'referral' and bot.info == {'grade': 1, 'edema': 1}


def test_wrong_value_is_asked_again():
    bot = dialogue.Bot()
    bot.reply('Do I need a doctor?')
    assert 'not valid' in bot.reply('grade 9')


def test_type_2_does_not_ask_years(answer):
    bot = dialogue.Bot()
    bot.reply('Do I need eye screening?')
    assert 'How many years' not in bot.reply('type 2')


def test_not_proved_explanation(answer):
    bot = dialogue.Bot()
    bot.reply('Is the optic disc a sign of DR?')
    assert 'could not prove' in bot.reply('Why?')


def test_web_page(answer):
    c = app.test_client()
    assert c.get('/').status_code == 200
    assert 'DR grade' in c.post('/chat', json={'message': 'Do I need a doctor?'}).get_json()['reply']
    assert 'type a question' in c.post('/chat', json={'message': ' '}).get_json()['reply']
    assert c.post('/chat', data='bad').status_code == 200


# ---- follow-ups, "why" questions, spelling and the Phase 1 link ----

@pytest.mark.parametrize('text, intent', [
    ('What are its stages?', 'stages'),
    ('How many stages of DR are there?', 'stages'),
    ('How many levels are in Mario?', None),
    ('My screening result shows grade 3.', 'grade_meaning'),
    ('Why do you use U-Net?', 'reason'),
    ('Why does the system need five segmentation models?', 'reason'),
    ('What is the purpose of the combined map?', 'reason'),
    ('Which rule was applied?', 'why'),
    ('How did you reach this conclusion?', 'why'),
    ('Can a blurry retinal image be analysed?', 'usable'),
    ('What is the project architecture?', 'define'),
    ('Good morning', 'hello'),
])
def test_more_intents(text, intent):
    assert find_intent(text)[0] == intent


def test_spelling():
    from intents import fix_spelling
    assert fix_spelling('what is retinopaty') == 'what is retinopathy'
    assert fix_spelling('What should Trisha do?') == 'What should Trisha do?'


def test_grade_is_remembered():
    bot = dialogue.Bot()
    bot.reply('My screening result shows grade 3.')
    assert 'edema' in bot.reply('Do I need a doctor?')       # it does not ask for the grade again


def test_why_shows_question_and_tree(answer):
    bot = dialogue.Bot()
    answer[0] = ('sign_of_dr', 'hard_exudate')
    bot.reply('Is hard exudate a sign of DR?')
    why = bot.reply('Why?')
    for part in ['Question: Is hard exudate', 'Conclusion:', 'Facts used:', 'Rules applied:', 'Proof tree']:
        assert part in why


def test_reset_forgets(answer):
    bot = dialogue.Bot()
    bot.reply('Do I need a doctor? My grade is 3')
    bot.reply('clear chat')
    assert bot.info == {} and bot.waiting is None


def test_details_from_phase_1():
    c = app.test_client()
    page = c.get('/?grade=3&edema=1&image=clear').get_data(as_text=True)
    assert '"grade": 3' in page and '"edema": 1' in page
    bad = c.get('/?grade=9&name=abc').get_data(as_text=True)
    assert 'const fromPhase1 = {};' in bad


def test_bad_requests():
    c = app.test_client()
    assert c.post('/chat', json=[1]).status_code == 200
    assert c.post('/chat', json={'message': None}).status_code == 200


def ask(c, text, chat, history=(), info=None):
    return c.post('/chat', json={'message': text, 'chat': chat, 'history': list(history), 'info': info}).get_json()


def test_chats_do_not_mix():
    c = app.test_client()
    ask(c, 'Do I need a doctor? My grade is 3', 'a')
    assert 'DR grade' in ask(c, 'Do I need a doctor?', 'b')['reply']        # chat b does not know the grade
    d = ask(c, '0', 'a')
    assert d['reply'].startswith('Yes') and 'R6' in d['why']


def test_old_chat_remembers_after_restart():
    """A new server has no Bot for the chat, so its memory comes from the saved questions."""
    d = ask(app.test_client(), 'What about grade 1?', 'old', ['Do I need a doctor? My grade is 3', '0'])
    assert 'do not show that referral' in d['reply']


def test_phase_1_details_are_used():
    d = ask(app.test_client(), 'Do I need a doctor?', 'p1', info={'grade': 3, 'edema': 1})
    assert d['reply'].startswith('Yes')


@pytest.mark.parametrize('text, intent', [
    ('What does grade %d mean?' % g, 'grade_meaning') for g in range(5)] + [
    ('What does edema risk %d mean?' % e, 'edema_meaning') for e in range(3)] + [
    ('What is grade 4?', 'grade_meaning'),
    ('What is diabetes?', 'define'),
    ('How can I prevent diabetic retinopathy?', 'define'),
    ('How accurate is the model?', 'define'),
    ('I have diabetes, should I be screened?', 'screening'),
    ('What is glaucoma?', None),
    ('How can I avoid traffic?', None),
])
def test_grades_and_common_questions(text, intent):
    assert find_intent(text)[0] == intent


def test_macula():
    assert 'central part' in dialogue.Bot().reply('What is the macula?')


def test_combined_map():
    assert 'all five' in dialogue.Bot().reply('What is the combined map?')
