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
    C --> I{Intent check: clear petition?}
    I -- vague / fragment / not a petition --> Q[Ask the citizen a clarifying question]
    C --> U[Urgency model + guarded rule evidence] --> R[Urgency + reason]
    C --> W[Ward finder] --> K[Clerk]
    C --> S[Repeat-complaint finder]
    D & R & K & S --> V{Needs review?}
    V --> DB[(PostgreSQL / Supabase)]
    DB --> CD[Clerk dashboard]
    DB --> CP[Citizen portal]
```

- **Department:** Tamil and Tanglish go to a character n-gram TF-IDF model; English and Hindi go to a pretrained multilingual
  sentence-embeddings model. Both sit under a logistic regression, whose probability is the confidence.
- **Urgency:** the trained urgency model decides. Danger words, an essential service gone 4+ days, and children or elderly
  affected are only *evidence* added to the model's probabilities, never an override: a negated danger ("no fire, not
  dangerous") is ignored, and weak words (a hospital or fire station named as a landmark) count for little. If the rule
  hint and the model disagree, the petition is flagged for a clerk. Every urgency shows its reason.
- **Intent check:** an E5 + IndicBERT classifier stops "there is a zebra", "help" or "what is the weather" from being routed,
  and asks one clarifying question instead. It only blocks when it is clearly sure, so real complaints are never stopped by a borderline score.
- **Voice:** Whisper (faster-whisper, CPU) turns Tamil, Hindi, Telugu or English speech into text for the same pipeline.
- **Needs review:** low department confidence, unknown ward, or rules and models disagreeing.
- **Repeats:** same ward, same department, and similar meaning (works across languages).
- **Two separate portals** with their own login pages: citizens file and track their own petitions; ward clerks work their
  own ward; a supervisor sees every ward plus analytics.

## Results (held-out, hand-made test petitions)

| | Main set (195) | Fresh Tamil/Tanglish (40) | Keyword-trap probes (55) |
|---|---|---|---|
| Department accuracy | **92.3%** | **90.0%** | **90.9%** |
| Urgency accuracy | **78.5%** | **77.5%** | **74.5%** |
| Truly urgent petitions caught | **84.5%** | **88.2%** | 60.0% |
| Of petitions called urgent, truly urgent | 75.0% | 71.4% | 75.0% |
| Time per petition (laptop CPU) | about 0.1 s | about 0.1 s | about 0.1 s |

The keyword-trap set (`data/test_adversarial.csv`) holds negated danger words ("no fire, not serious"), misleading landmarks
(a water leak outside a hospital), requests that sound urgent, and urgent cases with no danger word. With the old override
rules, urgency on that set was **49%**; the model alone gets 74.5%, and the guarded rules keep that while still explaining the reason.
We lowered main-set urgent recall from 88.7% to 84.5% to get that robustness, and we think it is the right trade.
Intent check on 38 hand-written probes: 92% (35/38); it wrongly blocked **0 of 290** clear petitions.
Repeat-complaint finder (36 duplicate and 36 near-miss pairs): precision 0.82, recall 0.86.

**Honest limits.** Training data is synthetic and repetitive, and its Tamil, Hindi and Tanglish wording still needs
native-speaker review. The keyword-trap probes and the extra hard training examples were both written by one author (with AI help)
after we saw the first results, so some overlap exists and the numbers are somewhat optimistic; held-out sets were never used
for training. Urgency is the weaker task (mid vs high is a judgement call). Speech-to-text works but is not yet measured
(no word-error-rate test). Image petitions and OCR are not built. Full detail: [docs/project_explainer.md](docs/project_explainer.md).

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
