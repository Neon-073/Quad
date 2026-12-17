# ARZIFLOW: Petition Triage Engine for Citizen Grievances

**Team QUAD** (VIT Chennai): Mohammed Abzar M (leader), Venkatesh V, Shahana L, Kriithi B ·
HackNorth: Polar Edition · Track 1 (AI & ML) · Problem 1.3

## The problem
Grievance offices receive thousands of petitions in English, Tamil, Hindi and mixed languages. Clerks read each one by hand,
decide the department, guess the urgency and rarely spot repeat complaints, so urgent cases wait and the same issue is handled
several times.

## What we built
A system that reads a petition and returns the **department**, the **urgency with a plain-language reason**, a one-line
summary, the **ward and responsible clerk**, and **earlier petitions that look like repeats**. Petitions it is unsure about
are flagged for review. The clerk confirms or corrects; every correction is logged. We never close or reject a petition
automatically.

It comes as two separate portals with their own logins: citizens file and track their own petitions; ward clerks work a
priority queue for their ward; a supervisor sees every ward plus analytics and a hotspot map.

## How it works
Text is cleaned, then routed by language: Tamil and Tanglish (Tamil in English letters) to a character-level TF-IDF classifier,
English and Hindi to a pretrained multilingual sentence-embeddings model (`paraphrase-multilingual-MiniLM-L12-v2`, Apache-2.0),
each with logistic regression, whose probability is the confidence. Urgency comes from rules written from a one-page label guide
(danger to life, an essential service gone 4+ days, children or elderly affected) in all four languages, with the model average
as a fallback. Repeat complaints need the same ward, the same department and similar meaning, so they are found across languages.
Everything runs on a laptop CPU, offline, in about 0.03 seconds per petition.

## Results (held-out, hand-made test petitions; the models never trained on them)
| | 195-petition main set | 40-petition fresh Tamil/Tanglish set |
|---|---|---|
| Department accuracy | 93.3% | 90.0% |
| Urgency accuracy | 81.0% | 82.5% |
| Truly urgent petitions caught | 88.7% | 88.2% |
| Repeat-complaint finder (pairs) | precision 0.82, recall 0.86 | |

By language, department accuracy: English 98%, Hindi 93%, Tamil 90%, Tanglish 92%. Confident petitions were right 83% of the
time; the 19% flagged for review were right only 51% of the time, so the flag does send the hard cases to a person.

## Honest limits
Training data is synthetic and repetitive (24 issue types) and needs native-speaker review. Some design choices were made after
seeing test results, so scores are slightly optimistic. Urgency (mid versus high) is the weakest task: 8 of 71 urgent petitions
were missed and about 20 others were over-flagged. Speech-to-text and OCR are not built. No notifications are sent to citizens.

## Data and AI use
Synthetic data only; no real personal data. One pretrained open model; standard open-source libraries (listed with licences in
`docs/tools_used.md`). Claude (Anthropic) was used as an AI assistant for planning, code drafts, synthetic wording,
documentation and slides. The system calls no external AI service at run time.

**Repository:** [add GitHub link] · **Demo video:** [add link]
