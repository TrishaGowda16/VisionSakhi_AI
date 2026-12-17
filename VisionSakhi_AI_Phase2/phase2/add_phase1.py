"""Type the REAL answers of the Phase 1 chatbot into results.csv:  python add_phase1.py
Keep the Phase 1 app open beside this window. Press Enter to keep what is already there."""
import csv

FILE = 'results.csv'
with open(FILE, newline='', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))


def get(row, key, question):
    old = row[key]
    new = input('  %s%s: ' % (question, ' [%s]' % old[:40] if old else '')).strip()
    row[key] = new or old


for r in rows:
    print('\n%s. Ask Phase 1:  %s' % (r['No'], r['Query']))
    print('   Correct answer:', r['Correct answer'])
    print('   Phase 2 said:  ', r['Phase 2 answer'].split('\n\n')[0])
    get(r, 'Phase 1 answer', 'Phase 1 answer')
    get(r, 'Phase 1 seconds', 'Seconds it took')
    get(r, 'Phase 1 Correct/Wrong', 'Phase 1: Correct or Wrong')
    get(r, 'Phase 2 Correct/Wrong', 'Phase 2: Correct or Wrong')
    get(r, 'Better (1/2/Same)', 'Better: 1, 2 or Same')
    get(r, 'Why better', 'Why (a few words)')
    with open(FILE, 'w', newline='', encoding='utf-8-sig') as f:    # save after every question
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
print('\nSaved. Now run:  python build_report.py')
