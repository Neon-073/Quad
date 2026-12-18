"""Fill the database with demo petitions so the dashboards are not empty.

    python scripts/seed_demo.py            # replaces all petitions with 240+ synthetic ones; keeps existing user accounts

Petitions come from the two held-out test files (data/test_handmade.csv and data/test_fresh.csv, all synthetic) plus a few
planted originals and repeats, so the "possible repeat" banner shows up. They are spread over the last two weeks with a
realistic mix of New / In progress / Resolved. The script classifies everything locally and writes in ONE transaction
(a hosted database costs about half a second per round trip). Fixed random seed, so every run gives the same demo.
"""
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import auth, db, models  # noqa: E402
from src.embed import embed  # noqa: E402
from src.triage import triage  # noqa: E402

ORIGINALS = [  # early petitions, planted so that the repeats below have something to match
    ("Gandhi Street la 5 naala thanni varala, rombha kashtam", "Ward 5", 330),
    ("Streetlight is not working near School Street, it is dark at night", "Ward 12", 300),
]
REPEATS = [  # rewordings (one in another language) that arrive later
    ("No drinking water supply on Gandhi Street for the past five days, please act", "Ward 5", 6),
    ("School Street la street light eriyala, iravu romba irutta irukku", "Ward 12", 4),
]
NOTES = ["Crew assigned, will be fixed within two days.", "Fixed. Please tell us if it happens again.",
         "Inspected on site; waiting for materials.", "Forwarded to the department head."]
COLS = ("id, created_at, text, language, petitioner, ward, issue, source, department, dept_confidence, urgency, urgency_reason, "
        'needs_review, review_reasons, "similar", duplicate_of, clerk_id, model_version, embedding, owner, status, note')


def main():
    rng = random.Random(42)
    rows = [r for r in models.read_rows("test_handmade.csv") + models.read_rows("test_fresh.csv") if r["ward"]]
    rng.shuffle(rows)
    now = datetime.now()
    items = [(r["text"], r["ward"], r.get("source") or "text", rng.randint(8, 330)) for r in rows]
    items += [(t, w, "text", h) for t, w, h in ORIGINALS + REPEATS]
    items.sort(key=lambda it: -it[3])  # oldest first, so tracking IDs run in time order

    print(f"classifying {len(items)} petitions locally ...", flush=True)
    results = [triage(t, ward=w, source=s) for t, w, s, _ in items]
    embs = embed([r["text"] for r in results])

    out = []
    for i, ((text, ward, source, hours), t, e) in enumerate(zip(items, results, embs)):
        loc = t["extracted"]["location"]
        similar = []
        if loc:
            for j in range(i):
                o = out[j]
                if o["ward"] == loc and o["dept"] == t["department"]:
                    score = float(embs[j] @ e)
                    if score >= db.min_repeat_score(t["language"], o["lang"]):
                        similar.append({"id": o["id"], "score": round(score, 2), "text": o["text"]})
        similar = sorted(similar, key=lambda x: -x["score"])[:3]
        when = now - timedelta(hours=hours)
        old = hours > 48
        status = rng.choices(["New", "In progress", "Resolved"], [0.2, 0.3, 0.5] if old else [0.8, 0.2, 0.0])[0]
        note = rng.choice(NOTES) if status != "New" and rng.random() < 0.6 else None
        out.append(dict(id=f"ARZ-{now.year}-{i + 1:04d}", ward=loc, dept=t["department"], text=t["text"], lang=t["language"], row=(
            f"ARZ-{now.year}-{i + 1:04d}", when.isoformat(timespec="seconds"), t["text"], t["language"], t["extracted"]["petitioner"],
            loc, t["extracted"]["issue"], source, t["department"], t["dept_confidence"], t["urgency"], t["urgency_reason"],
            int(t["needs_review"]), json.dumps(t["review_reasons"]), json.dumps(similar),
            similar[0]["id"] if similar else None, t["clerk_id"], t["model_version"],
            e.astype("float32").tobytes(), f"citizen{i % 3 + 1}", status, note)))

    db.init()
    with db.connect() as con:
        con.execute("TRUNCATE petitions, corrections")
        with con.cursor() as cur:
            cur.executemany(f"INSERT INTO petitions ({COLS}) VALUES ({','.join(['%s'] * 22)})", [o["row"] for o in out])
    if auth.user_count() == 0:  # keep accounts that already exist (people may have registered their own)
        auth.seed_demo_users()
    print(f"Done. {db.count()} petitions in the database ({db.DATABASE_URL.split('@')[-1].split('?')[0]})")
    print(f"Demo logins are in {auth.CREDENTIALS_FILE}")


if __name__ == "__main__":
    main()
