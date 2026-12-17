# ARZIFLOW: what we built so far, in plain language

Read this once as a team. After it, each of you should be able to explain any part without guessing.
All numbers below come from `python eval/run_eval.py` and `python -m src.duplicates` (re-run them if you change anything).

## 1. The one-paragraph pitch

A government grievance office receives thousands of petitions, in English, Tamil, Hindi and mixed languages. A clerk
reads each one by hand, decides which department it belongs to, guesses how urgent it is, and rarely notices repeats.
ARZIFLOW reads a petition and returns: the **department**, the **urgency with a reason**, the **ward and the clerk
responsible**, **earlier petitions that look like repeats**, and a **flag if a human must look at it**. The clerk
confirms or corrects. The tool assists; a person decides.

## 2. What is in the project folder

| File or folder | What it is | Why it exists |
|---|---|---|
| `data/wards.csv`, `data/clerks.csv` | 6 fake wards with 3 streets each, one fake clerk per ward | Turns "Gandhi Street" into "Ward 5" and then into clerk "C-005" |
| `docs/label_guide.md` | One page of labelling rules (is a street light electricity or roads?) | Everyone labels the same way |
| `src/make_data.py` | Generates 486 synthetic petitions into `data/train.csv` | Training data with zero real personal data; seeded so everyone gets identical data |
| `data/duplicate_pairs.csv` | 36 planted duplicate pairs and 36 near-miss pairs | To measure the duplicate finder |
| `data/test_handmade.csv` | 195 petitions written by hand by the team | The exam paper. Models never see it during training |
| `src/text_utils.py` | Cleans text (removes `[Photo attached]` tags, extra spaces); makes the one-line issue summary | Tags say nothing about the problem and would confuse a model |
| `src/models.py` | Trains the department and urgency models, two families (TF-IDF baseline, embeddings) | The learning part |
| `src/embed.py`, `src/embclf.py` | Turns a sentence into numbers that capture its meaning (multilingual) | Lets the system understand Hindi and match across languages |
| `src/duplicates.py` | Finds earlier petitions that repeat the same complaint | Repeat complaints are a core problem in the brief |
| `src/triage.py` | The one function `triage(text)` everything else calls | The contract between all four team members |
| `src/db.py` | SQLite database: stores every petition with the model's answer and the clerk's final answer; logs every correction | The system's memory; also gives the duplicate finder a real database to search |
| `app/app.py` | Streamlit web app with three pages (see section 11) | The live demo |
| `scripts/seed_demo.py` | Fills the database with 45 demo petitions (2 planted repeats) | So the dashboard is never empty on stage |
| `eval/run_eval.py` | Scores every system on the hand-made test set; writes tables to `eval/results/` | Honest numbers and error analysis for the judges |

## 3. The data

**Training data (`train.csv`, 486 rows, made by a script).**
- 24 kinds of issue (for example "no water supply", "open manhole", "live wire", "garbage not collected"), each with
  two English phrasings, three Tamil, three Tanglish and one Hindi phrasing. The language mix is 40% English, 25% Tamil,
  20% Tanglish, 15% Hindi.
- Each petition randomly gets a language, a ward and street, a duration (1 to 7 days), sometimes "children and elderly
  are suffering", sometimes a typo, ALL CAPS, a greeting, a signature name, or a ward mention.
- The urgency label follows the label guide: danger means high; an essential service gone for 4+ days, or vulnerable
  people affected, also means high; ordinary disruption means mid; requests mean low.
- 36 duplicates are planted: the same issue and street reworded, two thirds in a different language.
- **Honest limits:** the Tamil, Hindi and Tanglish phrasings are drafts and need a native speaker to review. The
  data is repetitive (only 24 issue types, a handful of wordings each), so a model can score unrealistically well on it. That is why we do not
  trust any score measured on this file.

**Test data (`test_handmade.csv`, 195 rows, written by the team).**
- Not made by the generator, so it tests whether the model works on wording it has never seen.
- English 57, Tamil 49, Tanglish 49, Hindi 40; text 116, voice transcripts 37, image-tagged 42; all 6 departments;
  low 48, mid 76, high 71.
- **What we cleaned:** the file originally had 228 rows. 33 copied phrasing from the generator (some word for word),
  which would have inflated our scores, so they were removed. IDs were renamed `H001` to `H195`.
  The rule: a test set must not share wording with the training set.

## 4. How `triage()` decides, step by step

Example: `Gandhi Street பகுதியில் 6 நாட்களாக தண்ணீர் வரவில்லை, குழந்தைகள் சிரமப்படுகிறார்கள்` (no water for 6 days, children suffering)

1. **Clean the text:** drop tags like `[Photo attached]`, fix whitespace.
2. **Language:** detected from the writing system (Tamil, Devanagari, Telugu letters) or, for English letters, from
   common Tanglish words ("naala", "irukku", "varala"). Here: `ta`.
3. **Department:** the text is turned into an embedding (meaning vector) and a classifier gives a probability for each
   of the 6 departments. The highest wins, and its probability is the **confidence**. Here: water, 0.89.
4. **Urgency:** simple rules run first (danger words like "live wire" or "manhole"; 4+ days without water, power,
   sanitation or health service; children or elderly mentioned; request wording). A rule gives a readable **reason**,
   here "Essential issue with 6 days without service". If no rule fires, the trained urgency model decides and the
   reason says it was a model estimate.
5. **Ward and clerk:** the ward comes from the form, or is found by matching ward and street names in the text
   (Gandhi Street gives Ward 5, clerk C-005). If no ward is found, the petition is flagged.
6. **Repeat complaints:** earlier petitions that are in the **same ward**, the **same department**, and whose meaning is
   close enough (similarity at least 0.40). It works across languages: this Tamil petition matched an earlier Tamil one
   (0.85) and an English "no water supply" one (0.62).
7. **Needs review:** flagged if department confidence is below 0.50, the ward is unknown, or the rules and the model
   disagree about urgency. This is the safety net for human clerks.
8. **Output:** one fixed-shape result (the contract), including `model_version` so we always know which brain answered.

## 5. The models, in plain words

- **Baseline (TF-IDF + logistic regression):** the text is cut into overlapping 2 to 5 letter pieces ("wat", "ater",
  "thanni") weighted by how rare they are, and a simple classifier learns which pieces point to which department. It
  only knows pieces it saw in training, so new wording hurts it, but it works on Tamil written in English letters.
- **Embeddings + logistic regression:** a pretrained multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`,
  Apache-2.0) turns each sentence into 384 numbers that capture its meaning; the same simple classifier sits on top.
  Strong in English and Hindi, weak in Tamil, and it does not understand Tamil typed in English letters.
- **Final system, language-aware hybrid:** Tamil and Tanglish petitions go to the TF-IDF model, English and Hindi go to the
  embeddings model, for the **department**. For **urgency** we average the two models' probabilities. Rules still run
  first for urgency, as before.
- **Why we changed it (the story for judges):** the first version used embeddings for everything and was weak on Tamil
  and Tanglish (department accuracy 0.65 on both). We tried combining models first (grouped cross-validation on the
  training data only) and nothing helped, so the problem was the data: the generator had only **one** Tamil and
  **one** Tanglish wording per issue. We added two more wordings of each, and raised the Tamil and Tanglish share of the
  data. Then the TF-IDF model became strong on those languages and routing by language made sense.
- **Honesty about the process:** the hybrid and the urgency averaging were chosen after looking at test results (the
  hand-made set and our fresh set agreed with each other). So the scores below are good evidence but slightly optimistic.
  Say that out loud if asked. New training data must never copy test wording; we checked for overlap.

## 6. The results

Two test sets, both never used for training:
- `test_handmade.csv`: 195 petitions written by the team (the main set).
- `test_fresh.csv`: 40 new Tamil and Tanglish petitions (20 each) written before the Tamil fix, as a second check.
  **Caveat:** one person wrote both these and the extra training phrasings, and the Tamil needs a native speaker's review.

**Main test set (195 petitions)**

| System | Dept accuracy | Dept macro-F1 | Urgency accuracy | Urgency macro-F1 | "High" precision | "High" recall |
|---|---|---|---|---|---|---|
| Keyword rules only | 0.677 | 0.683 | 0.718 | 0.666 | 1.000 | 0.746 |
| TF-IDF + rules (baseline) | 0.851 | 0.854 | 0.774 | 0.786 | 0.713 | 0.873 |
| Embeddings + rules | 0.810 | 0.810 | 0.764 | 0.761 | 0.742 | 0.930 |
| **Final: hybrid + rules** | **0.933** | **0.937** | **0.810** | **0.818** | **0.759** | **0.887** |

**Department accuracy by language, final system:** English 0.98, Hindi 0.93, **Tamil 0.90, Tanglish 0.92**
(before the fix: Tamil 0.65, Tanglish 0.59 in the first embeddings version).
Urgency accuracy by language: English 0.88, Hindi 0.82, Tamil 0.71, Tanglish 0.82.

**Fresh set (40 Tamil and Tanglish petitions):** department accuracy **0.90** (Tamil 0.90, Tanglish 0.90), urgency accuracy 0.825,
"high" recall 0.88 (precision 0.75).

**Confidence routing (main set):** 158 petitions handled automatically, 83% with both labels right; 37 flagged for a
clerk, only 51% of those with both labels right. The flag sends the hard cases to people.

**Speed:** about 30 to 35 milliseconds per petition on a team laptop.

**Duplicate finder** (36 duplicate pairs and 36 hard near-miss pairs, `python -m src.duplicates`):

| Method | Best threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Meaning similarity only | 0.35 | 0.547 | 0.972 | 0.700 |
| + must be the same ward | 0.45 | 0.816 | 0.861 | 0.838 |
| + must be the same department (final) | 0.45 | 0.816 | 0.861 | 0.838 |

Recall on duplicates written in a different language: 0.79. This is measured on pairs, not a whole database, so
real-life precision will be lower (the app uses a stricter 0.55 cutoff for that reason).

### What the numbers mean
- **Accuracy:** share of petitions with the right label. **Macro-F1:** average quality across classes.
- **"High" recall 0.887:** of all truly urgent petitions we caught 88.7% (up from 77.5% before the rule upgrade).
  Missing an emergency is the worst error, so this is the number we care about most.
- **"High" precision 0.759:** of the petitions we called urgent, 76% really were. The rest are false alarms, which cost
  a clerk a little time but are much safer than misses.
- The keyword rules alone now have precision 1.000 and recall 0.746: they never cry wolf, and they catch three quarters of
  the emergencies. The trained models then add the rest, at the cost of some false alarms.

### How we raised urgent recall (the story)
- **Diagnosis:** the urgency rules were written mostly in English. They looked for "5 days" in digits and for English danger
  words, so "நான்கு நாட்களாக" (four days), "naalu naala", "चार दिन" or "தீப்பொறி" (sparks) were invisible to them.
- **Fix:** we rewrote the rules straight from the label guide (danger to life, an essential service gone 4+ days, children,
  elderly or sick people affected) in all four languages: number words and "a week" in every language, and danger and
  vulnerable-person words in Tamil, Tanglish, Hindi and English. We did **not** add any word because a particular test
  petition contained it.
- **Result:** urgent recall rose from 0.775 to 0.887 on the main set (0.706 to 0.882 on the fresh set), precision rose a
  little (0.733 to 0.759), and urgency accuracy rose from 0.769 to 0.810.
- **Caveat to say out loud:** we have now looked at these test sets many times, and the fresh set was written by one of us who
  also knew the rule vocabulary. The gain is real in direction, but the exact numbers are slightly optimistic. A clean
  third test set from a Tamil speaker is still on the to-do list.

### Error analysis (what fails and why)
- **Only 13 department errors out of 195** on the main set: Tamil 5, Tanglish 4, Hindi 3, English 1.
- **Typical mixups:** health labelled as electricity (4), roads as electricity (4), sanitation as roads (3).
- **Wrong department answers usually have low confidence:** median 0.31, and 77% are below the 0.50 review threshold.
- **Urgency is the weaker task:** 37 errors out of 195. Only **8 urgent petitions were missed** (Tamil 4, English 2, Tanglish 2),
  mostly cases with no rule trigger where the model guessed "mid", for example sewage overflowing near a school.
  There are about **20 false alarms** (mid or low petitions called high), mostly model guesses on Tamil and Hindi.
  The border between mid and high depends on judgement, and the label guide itself is a simplification.
- **Always read `eval/results/errors.csv`** and pick 3 to 5 real failures to show the judges.
- **Odd finding worth knowing:** the embeddings model scores two *unrelated* Tamil sentences as nearly identical (0.99)
  when they share a street name, because it does not understand Tamil well. That is exactly why Tamil goes to TF-IDF.

## 7. What is NOT done yet (do not claim these)

| Missing | Owner | Plan |
|---|---|---|
| Reduce urgency false alarms (about 20 on the main set) and the last 8 misses | Abzar (P2) | Review the model-guess cases; check on a **new** test set |
| A third, truly fresh test set written by a Tamil speaker | Shahana (P1) with everyone | Both test sets have now influenced our choices, so a clean one is needed for any further claim |
| Voice and image input | Venkatesh (P4) | Stretch goals |
| Native-speaker review of Tamil, Hindi and Tanglish training data | Shahana (P1) | Before trusting per-language numbers |
| Tools and AI-assistants list, one-page summary, architecture diagram | Venkatesh (P4) | Final delivery |

## 8. Questions judges may ask, and honest answers

- **How many emergencies do you miss?** On our main test set we catch 89% of the truly urgent petitions (8 of 71 missed).
  We deliberately accept some false alarms (precision 76%), because a wasted look is cheaper than a missed emergency, and
  every urgent decision shows the reason so a clerk can overrule it.
- **Is the test set separate from training?** Yes. The team wrote it by hand, and we removed 33 rows that shared wording
  with the generator.
- **Why two models?** The pretrained embeddings model is strong in English and Hindi but weak on Tamil, and does not
  understand Tamil typed in English letters. The simple TF-IDF model, given more Tamil examples, handles those. We route by language.
- **Did you tune on the test set?** Partly, and we say so: the language routing was chosen after seeing test results, though a
  second, separate test set agreed. Hyperparameters were fixed beforehand. A clean third set is on our to-do list.
- **Why synthetic data?** Privacy: no real citizen data. The cost is that real petitions will be messier, which is in
  our limitations.
- **What happens when the model is wrong?** Low confidence, an unknown ward, or rules and model disagreeing sends it
  to "needs review". The clerk confirms or corrects, and corrections are logged.
- **Why show an urgency reason?** Rules say exactly why (for example "6 days without service"), so the clerk can trust
  or overrule it. We never close or reject a petition automatically.
- **How do you find repeat complaints across languages?** Embeddings place sentences with the same meaning close together
  regardless of language; we also require the same ward and department so unrelated complaints are not linked.

## 9. Words you will be asked about

- **Precision / recall:** of what we flagged, how much was right (precision); of what was really there, how much we
  found (recall).
- **Confusion matrix:** a table of true label against predicted label; the diagonal is correct (`eval/results/confusion_department.csv`).
- **Baseline:** the simple version you must beat to prove the fancy version helps.
- **Embedding:** a list of numbers that captures the meaning of a sentence, so similar sentences in different languages
  end up close together.
- **Cosine similarity:** how close two embeddings are, from 0 (unrelated) to 1 (same meaning).
- **Overfitting to the test set:** adjusting the model until the exam score looks good. We avoid it by never tuning on
  `test_handmade.csv`.

## 10. Commands everyone should know

```powershell
python src/make_data.py        # regenerate synthetic training data (same every time)
python -m src.models           # train and save all models (first run downloads the embeddings model, about 470 MB)
python eval/run_eval.py test_fresh.csv   # same, on the 40-petition Tamil/Tanglish set
python -m src.duplicates       # evaluate the duplicate finder and save its threshold
python eval/run_eval.py        # score everything on the hand-made test set
python -m src.triage "No water for five days, children are unwell, Ward 12"
```

## 11. The app (what you will demo)

Run: `python scripts/seed_demo.py` then `python -m streamlit run app/app.py` (opens at http://localhost:8501).
Seeding also creates demo accounts. Their usernames and passwords are in `data/demo_credentials.txt` (not in git).

**Two separate doors.** The sidebar offers only two pages until you log in: **Citizen login** and **Staff login**.
Each accepts only its own kind of account; a clerk who tries the citizen page is told to use the other one.

| Who | What they see |
|---|---|
| **Citizen** (can sign up themselves) | Citizen portal: file a petition in any language and get a tracking ID; "My petitions" lists only their own petitions with status (New, In progress, Resolved) and any clerk note. They never see model scores or other people's petitions. |
| **Ward clerk** (can create their own account on the Staff login page, choosing their ward) | Clerk dashboard for their own ward only: four counters, a table sorted urgent first with "review" and "repeat" flags, and a detail panel with the model's department, confidence, urgency and reason, similar earlier petitions, and decision boxes. "Save decision" agrees with or overrules the model; overrules are logged. |
| **Supervisor** | The same dashboard across all wards (can filter by ward clerk) plus the Analytics page: charts, a hotspot map and the table of clerk corrections. |

**How logins are protected (say this if asked)**
- Passwords are never stored; only a salted PBKDF2-SHA256 hash is.
- Five wrong passwords lock that account for 60 seconds.
- Error messages do not reveal whether a username exists.
- Self-service staff accounts are always ward clerks, never supervisors.
- **Known gap, say it before the judges find it:** anyone can currently create a clerk account, so in a real deployment this
  must be gated. Planned improvement: an invite code or supervisor approval before a staff account becomes active.
- Clerks only ever query their own ward's petitions; citizens only their own.
- **Limits:** this is demo-grade. There is no password reset, no email check and no HTTPS; the database is one local file.

**Design decisions to mention if asked**
- **The clerk decides.** The model only suggests. Both answers are stored, so we can measure how often clerks agree.
- **Repeat detection in the database** needs the same ward and department and a similarity of at least 0.55. This is
  stricter than the 0.45 chosen on the small pair test, because a whole database has many more look-alikes. It is a
  judgement call, not something we tuned on the test set.
- **Corrections are training data.** They are real mistakes fixed by experts and could be used to retrain later. We do
  not retrain automatically; do not claim that we do.
- **Not done:** notifications are not sent to petitioners (they check the status themselves).

**Demo tip:** log in as a ward clerk for Ward 5 (the Gandhi Street repeat pair: one Tanglish and one English petition about
no water) and open the newest petition to show the repeat banner. Then log in as a citizen in another tab to show that
the citizen sees only their own petitions.
