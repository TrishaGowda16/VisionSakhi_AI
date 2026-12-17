"""Every answer must have at least 3 lines."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import knowledge_base as kb
from details import DETAILS
from dialogue import Bot
from project_facts import PROJECT_FACTS

SINGLE = ['Hi', 'clear chat', 'Why?', 'What medicine should I take?', 'Who won the cricket world cup?',
          'What are the stages of DR?', 'Which signs of DR can the system show?', 'What does grade 9 mean?',
          'Why do you use U-Net?', 'Why do you use MobileNetV2?', 'What is the purpose of the combined map?',
          'Why does the system need five segmentation models?', 'How accurate is the model?', 'Is it a sign of DR?',
          'What is the combined map?', 'What is the project architecture?', 'What technologies are used?', 'How can I prevent DR?'] + [
    'What does grade %d mean?' % g for g in range(5)] + [
    'What does edema risk %d mean?' % e for e in range(3)] + [
    q % f for f in ['microaneurysm', 'haemorrhage', 'hard exudate', 'soft exudate', 'optic disc']
    for q in ['What is a %s?', 'Is %s a sign of DR?', 'Which model detects %s?']]
CHATS = [['Do I need to see an eye doctor?', 'grade 9', '3', '0', 'Why?', 'What about grade 1?', 'Why?'],
         ['Do I need eye screening?', 'Why?', 'type 1', '3 years', 'Why?', 'What about 9 years?'],
         ['When should I get checked again?', 'grade 2', 'edema 0'], ['Can I go blind?', '4', '0'],
         ['Can I trust this result?', 'blurred'], ['Can I trust this result?', 'clear']]


@pytest.mark.parametrize('chat', [[q] for q in SINGLE] + CHATS)
def test_three_lines(chat):
    bot = Bot()
    for q in chat:
        a = bot.reply(q)
        assert len([x for x in a.splitlines() if x.strip()]) >= 3, (q, a)


def test_every_definition_has_three_lines():
    bot = Bot()
    for f in kb.FACTS + PROJECT_FACTS:
        if f[0] in ('definition', 'reason'):
            bot.prove(f)
            assert bot.add_detail(f[2], f[0], f[1]).count('\n- ') >= 3, f[1]


def test_why_shows_the_extra_fact_too():
    bot = Bot()
    bot.reply('What is the macula?')
    why = bot.reply('Why?')
    assert 'definition(macula' in why and 'detail(definition, macula' in why


def test_every_button_gets_an_answer():
    from details import HELP, NEXT
    for questions in NEXT.values():
        for q in questions:
            if q != 'Why?':
                assert 'cannot answer' not in Bot().reply(q), q
    start = {'grade': 'Do I need a doctor?', 'edema': 'Do I need a doctor? grade 1',
             'diabetes_type': 'Do I need eye screening?', 'image': 'Can I trust this result?'}
    for key, q in start.items():
        for choice in HELP[key][2]:
            bot = Bot()
            bot.reply(q)
            assert bot.waiting == key and bot.next_questions() == HELP[key][2]
            bot.reply(choice)
            assert key in bot.info, (key, choice)


def test_rule_in_the_answer_is_the_rule_in_the_proof():
    for g in range(5):
        for e in range(3):
            bot = Bot()
            a = bot.reply('Do I need a doctor? grade %d edema risk %d' % (g, e))
            if a.startswith('Yes'):
                assert 'Rule %s:' % bot.result[2]['by'] in a
