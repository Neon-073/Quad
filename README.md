# ARZIFLOW: Petition Triage Engine

**HackNorth: Polar Edition (17-18 Dec 2026) · Track 1 (AI & ML) · Problem 1.3, Petition Triage Engine for Citizen Grievances**
Team **QUAD**: Mohammed Abzar M (leader), Venkatesh V, Shahana L, Kriithi B. VIT Chennai.

ARZIFLOW reads a citizen petition written in English, Tamil, Hindi or a mix (including Tamil typed in English letters,
"Tanglish") and returns the **department**, the **urgency with a plain-language reason**, a one-line summary, the **ward and
responsible clerk**, and **earlier petitions that look like repeats**. Uncertain petitions are flagged for a human.
The clerk confirms or corrects; the tool never decides alone. **All data is synthetic. No real personal data is used.**

## How it works

```mermaid
flowchart LR
    P[Petition text] --> C[Clean text]
    C --> L{Language}
    L -- Tamil / Tanglish --> T[TF-IDF model]
    L -- English / Hindi --> E[Multilingual embeddings model]
    T --> D[Department + confidence]
    E --> D
    C --> U[Urgency rules + model average] --> R[Urgency + reason]
    C --> W[Ward finder] --> K[Clerk]
    C --> S[Repeat-complaint finder]
    D & R & K & S --> V{Needs review?}
    V --> DB[(SQLite)]
    DB --> CD[Clerk dashboard]
    DB --> CP[Citizen portal]
```

- **Department:** Tamil and Tanglish go to a character n-gram TF-IDF model; English and Hindi go to a pretrained multilingual
  sentence-embeddings model. Both sit under a logistic regression, whose probability is the confidence.
- **Urgency:** rules written from the label guide (danger, an essential service gone 4+ days, children or elderly affected),
  in all four languages, give a readable reason. If no rule fires, the average of the two models decides.
- **Needs review:** low department confidence, unknown ward, or rules and models disagreeing.
- **Repeats:** same ward, same department, and similar meaning (works across languages).
- **Two separate portals** with their own login pages: citizens file and track their own petitions; ward clerks work their
  own ward; a supervisor sees every ward plus analytics.

## Results (held-out, hand-made test petitions)

| | Main set (195 petitions) | Fresh Tamil/Tanglish set (40) |
|---|---|---|
| Department accuracy | **93.3%** | **90.0%** |
| Urgency accuracy | **81.0%** | **82.5%** |
| Truly urgent petitions caught | **88.7%** | **88.2%** |
| Of petitions called urgent, truly urgent | 75.9% | 75.0% |
| Time per petition (laptop CPU) | about 0.03 s | about 0.03 s |

Department accuracy by language on the main set: English 98%, Hindi 93%, Tamil 90%, Tanglish 92%.
Repeat-complaint finder (36 duplicate and 36 near-miss pairs): precision 0.82, recall 0.86.

**Honest limits.** Training data is synthetic and repetitive (24 issue types), and its Tamil, Hindi and Tanglish wording
still needs native-speaker review. Some design choices (language routing, urgency averaging, rule wording) were made after
seeing test results, so the numbers are slightly optimistic; the held-out sets were never used for training. Urgency is the
weaker task (mid vs high is a judgement call). Voice and image petitions are not processed by the system itself: the test data
contains voice transcripts and photo-tagged text, but speech-to-text and OCR are not built. Full detail, error analysis and
likely questions: [docs/project_explainer.md](docs/project_explainer.md).

## Quick start (Windows PowerShell, Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.models                 # trains the models; first run downloads a 470 MB embeddings model
python scripts/seed_demo.py          # demo database with 45 synthetic petitions and demo accounts
python -m streamlit run app/app.py   # open http://localhost:8501
```

Demo usernames and passwords are written to `data/demo_credentials.txt` (git-ignored) when you seed the data.
Citizens can create their own account on the Citizen login page. New ward clerks can create a staff account on the Staff login page (ward clerk only; supervisor accounts cannot be created this way). Requiring an invite code or supervisor approval for staff accounts is a planned improvement.

Try the engine without the app:

```powershell
python -m src.triage "No water for five days, children are unwell, Ward 12"
```

Reproduce the numbers:

```powershell
python eval/run_eval.py                    # main hand-made test set
python eval/run_eval.py test_fresh.csv     # fresh Tamil/Tanglish set
python -m src.duplicates                   # repeat-complaint finder
python src/make_data.py                    # regenerate the synthetic training data (seed 42)
```

Results are written to `eval/results/`.

## Repository layout

```
data/      train.csv (synthetic), test_handmade.csv, test_fresh.csv, duplicate_pairs.csv, wards.csv, clerks.csv
src/       make_data.py, text_utils.py, models.py, embed.py, embclf.py, duplicates.py, triage.py, db.py, auth.py
app/       app.py (Streamlit portals), style.py (look and feel)
scripts/   seed_demo.py
eval/      run_eval.py, compare_models.py, results/
docs/      project_explainer.md, label_guide.md, tools_used.md, one_page_summary.md, demo_script.md
.streamlit/config.toml   theme
```

## Data, tools, models and AI assistants

Listed with licences in [docs/tools_used.md](docs/tools_used.md). In short: synthetic data only; one pretrained model
(`paraphrase-multilingual-MiniLM-L12-v2`, Apache-2.0); standard open-source libraries; Claude (Anthropic) was used as an AI
assistant for planning, code drafts, synthetic wording, documentation and the slide deck.
