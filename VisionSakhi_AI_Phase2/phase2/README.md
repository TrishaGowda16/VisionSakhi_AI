# VisionSakhi AI - Phase 2 Chatbot

Offline rule-based chatbot for diabetic retinopathy screening questions. It uses no AI API and no AI model.
It is an academic prototype, not a diagnostic system.

## How to run (Windows Command Prompt)

```
cd phase2
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5001. The internet is needed only for `pip install`.

## Files

| File | Purpose |
|---|---|
| `intents.py` | Intent recognition: regular expressions, TF-IDF, cosine similarity |
| `knowledge_base.py` | Facts and 20 first-order logic rules |
| `project_facts.py` | Facts about our own Phase 1 project |
| `engine.py` | `unify()`, `forward_chain()`, `backward_chain()` |
| `dialogue.py` | Memory, follow-up questions, "Why?" answers |
| `app.py`, `templates/index.html` | Flask user interface |
| `tests/test_engine.py` | Checks the three engine functions |
| `tests/test_chat.py` | Checks intents, dialogue and the web page, using fixed answers in place of the engine |
| `check_rules.py` | Finds typing mistakes in the rules |
| `run_queries.py` | Runs the 10 test queries and saves `results.csv` |
| `show_trees.py` | Saves forward, backward and resolution proofs in `proofs` |
| `resolution.py` | Clause form and resolution proof by contradiction |
| `build_report.py` | Makes the Word report from the real code, rules and results |
| `report_details.txt`, `rule_meanings.txt` | Your details and rule meanings for the report |
| `tests/test_resolution.py` | Checks `resolution.py` |
| `details.py` | Extra lines for the answers, and help texts for missing details |
| `add_phase1.py` | Asks for the real Phase 1 answers and saves them in `results.csv` |
| `tests/test_rules.py` | Checks the real rules with the real engine |
| `START_HERE.md`, `LEARN.md`, `INTEGRATION.md`, `VIVA.md` | Steps, code explanation, Phase 1 link, viva questions |

## Tests

```
python -m pytest -v
```

## How a question is answered

1. `intents.py` finds the type of question. If nothing is close enough, the bot says that it cannot answer.
2. `dialogue.py` checks which patient details are needed and asks for any that are missing.
3. `engine.py` tries to prove the goal from the facts and rules.
4. The bot answers. "Show reasoning" lists the rules, facts and substitutions that were used.

## Sample questions

- What is diabetic retinopathy? Then: What are its stages?
- My screening result shows grade 3. Then: Do I need to see an eye doctor?
- Why? / Which rule was applied?
- Why does the system need five segmentation models?
- Can a blurry retinal image be analysed?

## Limitations

- It knows only what is in its facts and rules.
- "Not proved" does not mean "false", and it is not a medical all-clear.
- It does not look at images. It uses the grades that the user types.
- The edema grade is a risk based on hard exudates, not a confirmed diagnosis.
