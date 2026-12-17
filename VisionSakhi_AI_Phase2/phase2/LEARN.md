# Understand the code in 20 minutes

## The idea

A **fact** is something we know: `('grade', 'patient', 3)`.
A **rule** says IF this THEN that. R7 says: IF the patient has an edema risk THEN the patient needs referral.
The **engine** joins facts and rules to answer a question.

## unify(a, b, s): can these two be made equal?

| a | b | Answer | Why |
|---|---|---|---|
| `22` | `22` | `{}` | already equal |
| `20` | `22` | `None` | two different values |
| `?c` | `22` | `{'?c': 22}` | put 22 in the empty box `?c` |
| `('cie','?x')` | `('cie','Ananya')` | `{'?x': 'Ananya'}` | compare position by position |

`{}` means success with nothing to fill. `None` means failure.

## backward_chain: start from the question

Question: does the patient need referral? Facts: grade 3, edema 0.

1. Goal `needs_referral(patient)`. It is not a fact. The head of R6 matches.
2. R6 needs `has_dr(patient)`, `grade(patient, ?g)` and `ge(?g, 2)`.
3. `has_dr(patient)`: R1 matches. It needs a grade of 1 or more. The grade is 3, so this is true.
4. `grade(patient, ?g)` matches the fact, so `?g` is 3.
5. `ge(3, 2)` is true. Everything is proved, so the answer is YES.

In the code, `prove_goal` tries three ways: a comparison, a fact, a rule. `prove_all` proves a list of goals.
If a later goal fails, the `for` loop tries the next answer. This is backtracking.

With grade 1, step 5 becomes `ge(1, 2)`, which is false. R7 also fails because the edema risk is 0. The answer is NO.

## forward_chain: start from the facts

Go through all the rules. If every condition of a rule is a known fact, add its conclusion. Repeat until a full round adds nothing.
Grade 3 gives `has_dr` (R1), then `needs_referral` (R6), then `sight_threatening` (R8), and so on.

## Resolution: assume the opposite

Assume `NOT needs_referral(patient)`. Combine it with the rules and facts. If nothing is left (the empty clause),
the assumption was impossible, so `needs_referral(patient)` is true.

## Follow one message through the files

`app.py` (web page) -> `dialogue.py` (memory) -> `intents.py` (what kind of question?) -> `engine.py` (prove it)
-> `knowledge_base.py` (facts and rules) -> the answer.

## Try it yourself

1. Change `3` to `1` in the first query of `show_trees.py`. Guess the result, then run it.
2. Delete rule R7, run `python -m pytest -q` and see which tests fail. Then put it back.
3. Trace `What about grade 2?` on paper and check it with "Why?" in the chat.
