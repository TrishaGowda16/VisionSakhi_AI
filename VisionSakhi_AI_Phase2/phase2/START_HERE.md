# Start here

## 1. Run the chatbot (10 minutes)

1. Extract the zip to a new folder, for example `Downloads\VisionSakhi_Final`. Do not mix it with your old folder.
2. Open Command Prompt and type:

```
cd "C:\Users\Trisha Gowda\Downloads\VisionSakhi_Final\phase2"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

3. Open http://127.0.0.1:5001 in the browser. Press Ctrl+C in Command Prompt to stop it.

## 2. Add the real Phase 1 answers (30 minutes)

1. Start your Phase 1 app and open its chatbot.
2. In a second Command Prompt, go to the same folder, activate `venv` and run `python add_phase1.py`.
3. It shows one question at a time. Ask it in Phase 1, then type the answer, the seconds, Correct or Wrong, and which was better.

Type what Phase 1 really says, even if it is better than Phase 2.

## 3. Finish the report (20 minutes)

1. Open `report_details.txt` in Notepad. Fill in names, USN, section, faculty, college and GitHub.
2. Write two or three sentences after `Comparison conclusion =`. Say what you saw in step 2.
3. Close Word and run `python build_report.py`. It lists anything that is still missing.
4. Open the report in Word, press Ctrl+A then F9 (this fills the contents page), and save as PDF.

Each run replaces the Word file, so make changes by hand only at the end.

## 4. Demo for ma'am (3 minutes)

Type these in order:

| Type this | What it shows |
|---|---|
| `What is diabetic retinopathy?` | Knowledge base |
| `What are its stages?` | It remembers the topic |
| `My screening result shows grade 3` | It reads the value |
| `Do I need to see an eye doctor?` | It asks only for the missing detail |
| `0` | Answer by backward chaining |
| `Why?` | Facts, rules, substitutions and proof tree |
| `What about grade 1?` | Follow-up, and the answer changes to NO |
| `Why?` | Which condition failed |
| `Who won the cricket world cup?` | It refuses questions outside the domain |

Then show `python show_trees.py` for the three proofs and `python -m pytest -q` for the tests.

## 5. Before you submit

- Read `LEARN.md` and `VIVA.md` once. Both team members should be able to explain the code, because that is what you told ma'am.
- Check that edema 0, 1 and 2 mean the same in your Phase 1 training as in `knowledge_base.py`.
- Check the `reason` lines in `project_facts.py`. They give the usual reasons for choosing U-Net and MobileNetV2.
- Upload to GitHub without the `venv` folder.
