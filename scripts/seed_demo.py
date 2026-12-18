"""Fill the database with demo petitions so the dashboard is not empty.

    python scripts/seed_demo.py            # REPLACES the database with 45 demo petitions and fresh demo accounts

Uses petitions from data/test_handmade.csv (all synthetic) plus 2 planted originals and 2 repeats, so the duplicate banner shows up.
Dates are spread over the last 6 days so the list looks like a real week. Seeded with a fixed random seed.
"""
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import auth, db, models  # noqa: E402

ORIGINALS = [  # early petitions, planted so that the repeats below have something to match
    ("Gandhi Street la 5 naala thanni varala, rombha kashtam", "Ward 5", 130),
    ("Streetlight is not working near School Street, it is dark at night", "Ward 12", 120),
]
REPEATS = [  # rewordings (one in another language) that arrive later: the dashboard should flag them as repeats
    ("No drinking water supply on Gandhi Street for the past five days, please act", "Ward 5", 3),
    ("School Street la street light eriyala, iravu romba irutta irukku", "Ward 12", 2),
]


def main(n=41):
    rng = random.Random(42)
    rows = [r for r in models.read_rows("test_handmade.csv") if r["ward"]]
    rng.shuffle(rows)
    db.reset()
    auth.seed_demo_users()  # passwords go to data/demo_credentials.txt, not to the screen
    now = datetime.now()
    items = [(r["text"], r["ward"], r["source"], rng.randint(8, 125)) for r in rows[:n]]
    items += [(x, w, "text", h) for x, w, h in ORIGINALS + REPEATS]
    items.sort(key=lambda it: -it[3])  # oldest first, so tracking IDs run in time order
    for i, (text, ward, source, hours_ago) in enumerate(items):
        when = (now - timedelta(hours=hours_ago)).isoformat(timespec="seconds")
        db.submit(text, ward=ward, source=source, created_at=when, owner=f"citizen{i % 3 + 1}")
        print(f"\rseeded {i + 1}/{len(items)}", end="", flush=True)
    print(f"\nDone. {db.count()} petitions in PostgreSQL ({db.DATABASE_URL.split('@')[-1]})")
    print(f"Demo logins are in {auth.CREDENTIALS_FILE}")


if __name__ == "__main__":
    main()
