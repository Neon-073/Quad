# Five-minute demo script

Rule: the live demo is mandatory. Record a backup video of exactly this run-through in case Wi-Fi or the laptop misbehaves.

## Before you go on stage (do all of these)
1. `python -m src.models` and `python scripts/seed_demo.py` already run on the demo laptop. Run the app once beforehand so the
   language model is warm (the first citizen petition takes a few seconds).
2. Open `data/demo_credentials.txt` on a second screen, NOT on the projector.
3. Two browser windows ready: one on **Citizen login**, one on **Staff login**. Set the browser zoom to 110 to 125%.
4. Close Excel and any file that opens `data/*.csv`.

## Script (about 5 minutes)

| Time | Who | What to do and say |
|---|---|---|
| 0:00 | Leader | "Clerks read thousands of petitions by hand. ARZIFLOW reads each one and suggests the department and urgency, with a reason. The clerk decides." |
| 0:30 | Citizen | Log in as a demo citizen. File this live petition in Tanglish: *Gandhi Street la 5 naala thanni varala, kuzhandhaigal romba kashtapaduranga.* Show the tracking ID and "routed to water, urgent". (Checked on the demo data: it comes out as water, urgent, with a repeat match to an earlier petition, and it is flagged "Review" because department confidence is only 0.39 for Tanglish. That is a good moment to say the model knows when it is unsure.) |
| 1:15 | Clerk | Log in as the Ward 5 clerk in the other window. Point at the counters and the urgent-first queue. Open the new petition. Show the "needs review" notice, department, confidence, **the urgency reason ("5 days without service")** and the **repeat-complaint banner** (similar earlier petition written in Hindi or English). |
| 2:15 | Clerk | Open a petition marked "Review" (low confidence). Say: "when the model is unsure it says so." Change the department, save: "every correction is logged." |
| 3:00 | Clerk | Set the first petition to "In progress" with a note to the citizen. Switch to the citizen window, My petitions: status and note have changed. |
| 3:30 | Supervisor | Log in as the supervisor. Analytics: charts, hotspot map, corrections table. |
| 4:15 | Leader | Results slide: 93% department accuracy and 89% of urgent petitions caught on held-out hand-made petitions; weakest spot is urgency (mid vs high). "We tell you where it fails." |
| 4:45 | Leader | Close: all data synthetic, works offline, the clerk always decides. Questions. |

## If something goes wrong
- App will not start: `python -m streamlit run app/app.py` from the project folder; check nothing else uses port 8501.
- Wrong or missing data: `python scripts/seed_demo.py` (this also changes the demo passwords; re-read the credentials file).
- Live petition misrouted: that is the story. Say "this is exactly why the clerk confirms", then correct it on the dashboard.
- Total failure: play the backup video.

## Likely questions
Prepared answers are in `docs/project_explainer.md`, section 8.
