# Viva preparation

**What does Phase 2 do?**
It is an offline chatbot for our DR screening project. It answers from facts and rules and can show the proof of its answer.

**Why not use ChatGPT or another API?**
A language model can give a fluent answer without a reason that we can check. Our chatbot can only say what follows from its rules, and it works without the internet.

**What happens when I type a question?**
`app.py` receives it, `intents.py` finds the type of question, `dialogue.py` checks for missing details, `engine.py` proves the goal, and the bot replies.

**What is TF-IDF?**
It turns a sentence into numbers. A word gets more weight if it is in this sentence but rare in the others.

**What is cosine similarity?**
It measures the angle between two sentence vectors. 1 means the same direction and 0 means no words in common. We take the closest example. Below 0.35 the bot says that it cannot answer.

**Fact, rule, variable?**
A fact is always true, such as grade(patient, 3). A rule says IF conditions THEN conclusion. A variable such as `?p` can stand for anyone.

**What is unification?**
Finding values that make two terms equal. cie(x, 22) and cie(Ananya, 22) give {x/Ananya}. `{}` means they match with no change needed. `None` means they cannot match.

**Forward or backward chaining?**
Forward goes from facts to everything that follows. Backward goes from the question to the facts it needs. The chat uses backward because it has one goal and its proof answers "Why?".

**Why rename the variables of a rule?**
Two rules may both use `?p` for different people. Without new names their values would mix.

**What is CNF?**
Clauses made of OR, joined by AND. A AND B => C becomes NOT A OR NOT B OR C.

**How does resolution prove something?**
Add the opposite of the query and combine clauses. The empty clause is a contradiction, so the query must be true.

**What happens for a NO query?**
Every branch ends without the empty clause. The query is not entailed. That does not mean that it is false.

**How does it remember the conversation?**
The `Bot` object keeps `info` (details), `last` (intent), `topic` and `waiting` (the detail that it asked for).

**How is the chat history saved?**
In the browser (localStorage), not on a server. When an old chat is opened after a restart, `app.py` sends the saved questions through a new `Bot`, so it remembers the details again.

**How does "Why?" work?**
The last proof is saved in `self.result`. "Why?" prints that proof. It is not a prepared text.

**How is it connected to Phase 1?**
Phase 1 can open the chatbot with the grades in the link. See `INTEGRATION.md`. Say honestly whether you have added this link.

**Can it diagnose a patient?**
No. It is a student prototype, is not clinically validated, and always tells the user to confirm with an ophthalmologist.

**How many rules are there, and where do they come from?**
There are 20. Referral and next-examination times follow the ICO 2017 guideline. The first eye exam follows the ADA. The grades follow IDRiD. Rules marked P are our own cautious choices.

**Why is severe NPDR in the sight-threatening group?**
Some sources count only proliferative DR and macular edema. We added severe NPDR to be careful, and we say so in the code.

**How do you know the rules do not conflict?**
The tests check all 15 pairs of DR grade and edema grade. Each pair gives exactly one time for the next examination, and forward chaining, backward chaining and resolution give the same answer.

**What is the weak point?**
It knows only its own rules, understands only English, and does not look at the image.

**What can Phase 1 do better?**
It reads images. Phase 2 cannot. It only reasons about the grades it is given.

**Did you use AI?**
Yes, with ma'am's permission, and it is stated in the report. Then explain the code. Practise `unify()` and one proof from `LEARN.md` on paper.
