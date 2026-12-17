"""Runs the 10 test questions on Phase 2 and saves results.csv:  python run_queries.py
Then run  python add_phase1.py  to type in the real answers of the Phase 1 chatbot."""
import csv
import os
import time
from dialogue import Bot

# (question, start a new conversation first?, kind, what a correct answer must say, words it must contain)
QUERIES = [
    ('What is a microaneurysm?', True, 'Fact', 'A tiny bulge in a small retinal blood vessel, an early sign of DR', 'tiny bulge'),
    ('Is the optic disc a sign of diabetic retinopathy?', True, 'Reasoning (NO)', 'No, it is a normal structure', 'No,'),
    ('Does the patient need referral with grade 3 and edema risk 1?', True, 'Several rules', 'Yes, referral is needed', 'Yes, referral'),
    ('What does edema risk 2 mean?', True, 'Edema', 'Hard exudates within one disc diameter of the macula centre, highest risk', 'within one disc diameter'),
    ('Which model detects haemorrhages?', True, 'Segmentation', 'HE_UNet_best.keras', 'HE_UNet_best.keras'),
    ('Who won the cricket world cup?', True, 'Outside the domain', 'Say that this is outside the domain', 'cannot answer that'),
    ('Do I need eye screening?', True, 'Missing information', 'Ask for the diabetes type or duration first', 'type 1 or type 2'),
    ('Should I visit an ophthalmologist? My DR grade is 3 and edema risk is 1', True, 'Paraphrase of 3', 'Yes, referral is needed', 'Yes, referral'),
    ('What about grade 1 and edema risk 0?', False, 'Follow-up of 8', 'Referral is not required, but regular checks continue', 'do not show that referral'),
    ('Why?', False, 'Explanation of 9', 'Give the reason for the last answer', 'ge(1, 2)  FAILED'),
]

if __name__ == '__main__':
    old = {}        # keep what you typed by hand in an earlier run
    if os.path.exists('results.csv'):
        with open('results.csv', newline='', encoding='utf-8-sig') as f:
            old = {r['Query']: r for r in csv.DictReader(f)}
    bot, total, rows = Bot(), 0, []
    for n, (q, new, kind, right, words) in enumerate(QUERIES, 1):
        if new:
            bot.reset()
        start = time.perf_counter()
        a = bot.reply(q)
        sec = time.perf_counter() - start
        total += sec
        o = old.get(q, {})
        # keep your own mark if the answer is the same, otherwise check the words
        mark = o.get('Phase 2 Correct/Wrong', '') if o.get('Phase 2 answer') == a else ''
        mark = mark or ('Correct' if words in a else 'Wrong')
        rows.append([n, kind, q, right, o.get('Phase 1 answer', ''),
                     o.get('Phase 1 Correct/Wrong', ''), o.get('Phase 1 seconds', ''), a, mark,
                     round(sec, 4), o.get('Better (1/2/Same)', ''), o.get('Why better', '')])
        print('%d. %s\n   %s\n' % (n, q, a))
    with open('results.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['No', 'Kind', 'Query', 'Correct answer', 'Phase 1 answer', 'Phase 1 Correct/Wrong', 'Phase 1 seconds',
                    'Phase 2 answer', 'Phase 2 Correct/Wrong', 'Phase 2 seconds', 'Better (1/2/Same)', 'Why better'])
        w.writerows(rows)
    print('Average time: %.4f seconds. Saved results.csv' % (total / len(QUERIES)))
