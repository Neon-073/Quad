# ARZIFLOW: Presenter's Guide for the Judges

**Team QUAD:** Mohammed Abzar M (Team Leader, ML models) | Venkatesh V (inputs, integration, delivery) | Shahana L (data and evaluation) | Kriithi B (app, database, dashboard)

How to use this guide: read part 1 aloud as a team until everyone can say it without notes. Parts 2 to 4 are for the five-minute talk. Part 5 is the answer sheet for questions. Part 6 lists what you must never claim.

---

## 1. The pitch in 30 seconds

"In government grievance offices, clerks read every petition by hand, in Tamil, Hindi or English. They decide the department, guess the urgency, and rarely notice that the same complaint was filed last week. ARZIFLOW reads a petition in about 30 milliseconds. It picks the department, sets the urgency and gives the reason, writes a one-line summary, and flags repeat complaints, even across languages. If it is not sure, it does not guess: it hands the petition to a clerk. The system suggests, and a human always decides."

**One line to remember:** *Urgent first, repeats linked, a human in charge.*

---

## 2. The five-minute talk: who says what

| Time | Speaker | What to say and show |
|---|---|---|
| 0:00 to 0:30 | Venkatesh | The problem: slow routing, urgent cases buried, repeats unlinked, wrong departments. Say the 30-second pitch. |
| 0:30 to 1:15 | Mohammed | How it works, using the architecture slide: clean text, detect language, department model, urgency rules plus model, duplicate finder, confidence check. |
| 1:15 to 3:15 | Kriithi (drives) + Venkatesh (talks) | Live demo: type a Tanglish petition, show department, urgency with its reason, the repeat match, and the "needs review" flag. Then show the clerk dashboard. |
| 3:15 to 4:15 | Shahana | Results: 93% department accuracy, 89% urgent recall, by-language table. Then the honest limits. |
| 4:15 to 5:00 | Mohammed | Responsible AI, the roadmap, and the closing line. |

Have a recorded video ready in case the internet or the laptop fails. Rehearse with a timer at least twice, and keep the script in `docs/demo_script.md` open.

**Live demo example (tested):** the Tanglish petition "Gandhi Street la 5 naala thanni varala..." gives water, high urgency, a repeat match with an earlier petition at 0.96 similarity, and a "review" flag because confidence is only 0.39. This is a strong example because it shows three things in one petition: mixed language, duplicate detection, and the system admitting uncertainty.

---

## 3. Every component, explained in plain words

**3.1 The input and cleaning.** A petition is free text. We remove leading tags and extra spaces and normalise the characters, so Tamil, Hindi and English all look consistent to the models.

**3.2 Language detection.** The system decides whether the text is English, Tamil, Tanglish (Tamil typed in English letters, like "thanni varala"), Hindi or Telugu. This matters because we use a different model for different languages.

**3.3 Department model (the hybrid).** We trained two models: a TF-IDF character n-gram model with logistic regression, and a multilingual sentence-embedding model (MiniLM-L12-v2) with logistic regression. For English and Hindi we use the embedding model, which understands meaning. For Tamil, Tanglish and Telugu we use the TF-IDF model, because we found the embedding model treats unrelated Tamil sentences as nearly identical when they share a street name.
*Say this to the judges:* "We did not just pick one model. We measured where each fails and routed by language."

**3.4 Urgency.** Rules run first. They were written from a label guide: danger to life, an essential service gone four days or more, or children, elderly or sick people affected. They cover four languages including number words. If no rule fires, the average of the two models decides. Every urgent label has a written reason, such as "no water for 5 days and children are unwell". Rules give precision (1.000 alone) and models add recall.

**3.5 Duplicate finder.** Sentence embeddings find petitions that mean the same thing. We only compare petitions in the same ward and the same department, which removes most false matches. It works across languages: a Tamil complaint can match an English one.

**3.6 The safety net ("needs review").** Three triggers: department confidence below 0.50, an unknown ward, or the rules and the model disagreeing. Flagged petitions go to a human. In our test, 158 petitions were auto-routed and 83% were fully correct, while the 37 flagged ones were only 51% correct. The flag works, because it catches the hard cases.

**3.7 The application.** Two separate sign-in portals. Citizens file and track petitions. Clerks see a queue with urgent petitions first, limited to their own ward. Supervisors see all wards and an analytics page. A clerk confirms or overrules the model with one click, and every overrule is logged. Logged corrections are the data we would retrain on.

**3.8 Security basics.** Passwords are salted and hashed (PBKDF2, 200,000 rounds). Five wrong attempts lock an account for a minute. The login error never says whether a username exists. Staff sign-up is open in the demo, and we say openly that a real deployment would gate it.

**3.9 Database.** Our measured version ran on SQLite locally. We are moving to a hosted PostgreSQL on Supabase, with row-level security turned on so the public API cannot read the tables.

**3.10 Data.** 486 synthetic training petitions from our own seeded generator (24 issue types, English 40%, Tamil 25%, Tanglish 20%, Hindi 15%). Two held-out test sets: 195 hand-made petitions and 40 fresh Tamil and Tanglish petitions. No real personal data anywhere.

---

## 4. The numbers to know by heart

| What | Number |
|---|---|
| Department accuracy (195 test petitions) | **93.3%** |
| Urgent recall (urgent cases caught) | **88.7%** |
| Urgent precision | 75.9% |
| Urgency accuracy | 81.0% |
| Speed | about 30 ms per petition |
| English / Hindi / Tamil / Tanglish department accuracy | 98% / 93% / 90% / 92% |
| Fresh Tamil and Tanglish set (40) | department 90%, urgent recall 88% |
| Duplicates | precision 0.82, recall 0.86, cross-language recall 0.79 |
| Auto-routed vs flagged | 158 (83% correct) vs 37 (51% correct) |
| History | first version 77%, then 93% |

**The story behind the numbers (judges love this).** Our first version scored 77%. We ran a grouped cross-validation and found that no model swap fixed Tamil. The real cause was the data: one Tamil phrasing per issue. We added more phrasings and routed by language, and accuracy rose to 93%. Urgent recall went from 77.5% to 88.7% after we rewrote the urgency rules for each language.

---

## 5. Questions the judges may ask, with answers

**Q: Is the data real?**
A: No. It is synthetic, generated by our seeded script. The rules require open or synthetic data, and it keeps every citizen's privacy safe. We say plainly that real petitions will be messier.

**Q: 93% on synthetic data. Does it hold on real data?**
A: Not necessarily, and we do not claim it will. The test sets were written separately from the training generator and never used for training. Real data is the next step, and the clerk-correction log is how we would learn from it.

**Q: Did you tune on the test set?**
A: Yes, partly. We chose language routing, urgency averaging and rule wording after seeing test results, so the numbers are somewhat optimistic. That is why we also wrote a fresh 40-petition set, and why a clean third set is on our roadmap.

**Q: Why not just use a big language model?**
A: Three reasons: cost, privacy and speed. Our system runs locally in 30 ms with no external calls and no petition data leaving the machine. A government office cannot send citizen text to an outside service.

**Q: How do you handle Tamil and code-mixed text?**
A: Language detection first, then a model chosen per language. We found the embedding model fails on Tamil, so Tamil and Tanglish use character n-grams, which are robust to spelling variants.

**Q: What happens when the model is wrong?**
A: A missed urgent case is the worst error, so urgency rules run first and we tuned toward recall. Uncertain cases are flagged for a clerk. Of 71 urgent petitions, 8 were missed, and we show them in our error analysis.

**Q: Why is urgency your weakest part?**
A: Distinguishing mid from high urgency depends on subtle wording. Tamil urgency accuracy (71%) is the lowest. Native-speaker review and more examples are our next step.

**Q: Who decides? Could this replace clerks?**
A: No. It never closes or rejects a petition. It only suggests, and a human decides.

**Q: Is it fair? Could it discriminate?**
A: We classify the grievance, never the petitioner. There is no profiling or scoring of people.

**Q: How would this work in other states or countries?**
A: The engine is the same. Only the language pack and local rules change, such as department names and urgency priorities.

**Q: What would you do with another month?**
A: Real data under a data-sharing agreement, native-speaker review, a clean third test set, retraining from clerk corrections, gated staff sign-up, and voice input.

**Q: What did AI assistants do?**
A: Claude helped plan, draft code and slides. The team reviewed, ran and tested everything. The system itself makes no AI service calls at run time. All of this is recorded in `docs/tools_used.md`.

---

## 6. What you must NOT claim

- Do not say voice input, the intent check ("is this a real petition?"), translation, or the context classifier are working or measured, unless you have run them and have numbers. Say "on our roadmap".
- Do not quote slide 3's grievance statistics as certain. Cite the source (DARPG CPGRAMS and PIB) and say "reported".
- Do not say "real-time accuracy of 93% in production". Say "93% on our held-out test set".
- Do not say the Tamil and Hindi data are reviewed by native speakers. They are not yet.
- Do not say the login system is production-ready. It is demo-grade.
- Do not say "hand-written by the team" about a test set unless that is true for every row. If a part was written with AI help, say so.

---

## 7. Say these limits before the judges find them

1. Training data is synthetic with only 24 issue types.
2. Some model choices were made after seeing test results.
3. Urgency is our weakest call: 8 of 71 urgent petitions missed, about 20 false alarms.
4. Tamil, Hindi and Tanglish data still need native-speaker review.
5. Anyone can create a clerk account in the demo. A real system needs an invite code or approval.

Judges trust teams that name their own weaknesses, and the scoring rewards error analysis.

---

## 8. Pre-demo checklist

- [ ] Laptop charged, charger packed, the app tested one hour before.
- [ ] `.env` filled and the database reachable (or fall back to the local database).
- [ ] Demo accounts known: clerk and citizen logins are in `data/demo_credentials.txt`, never on a slide.
- [ ] Backup video on the desktop, plus the slides as a PDF.
- [ ] GitHub link works from a different device, and the README opens.
- [ ] Everyone knows their slot, and the order of the live demo steps.
- [ ] A one-page summary printed or ready to send.

**Closing line:** "ARZIFLOW does not replace the clerk. It gives every clerk a head start: urgent cases first, repeats linked, and a clear reason for every decision."
