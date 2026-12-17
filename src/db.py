"""SQLite storage for petitions. One file (data/arziflow.db, git-ignored), no server needed.

    from src import db
    db.init()
    pid = db.submit("No water for 5 days on Gandhi Street", ward="Ward 5")   # runs triage() and saves the result
    db.list_petitions(status="New")
    db.correct(pid, department="roads", urgency="mid", by="C-005")           # clerk fixes the model; the fix is logged

Tables: petitions (one row per petition, with the model's answer AND the clerk's final answer) and
corrections (a log of every time a clerk overruled the model, which is exactly the data we would retrain on).
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "arziflow.db"
# Stricter than the 0.40 chosen on the pair test: with a whole database there are many more look-alikes to confuse
# the finder, so the dashboard only shows strong matches. (A judgement call, not tuned on the test set.)
DB_MIN_SCORE = 0.55
STATUSES = ["New", "In progress", "Resolved"]
URGENCY_ORDER = {"high": 0, "mid": 1, "low": 2}

SCHEMA = """
CREATE TABLE IF NOT EXISTS petitions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    text TEXT NOT NULL,
    language TEXT, petitioner TEXT, ward TEXT, issue TEXT, source TEXT,
    department TEXT, dept_confidence REAL, urgency TEXT, urgency_reason TEXT,
    needs_review INTEGER, review_reasons TEXT, similar TEXT, duplicate_of TEXT,
    clerk_id TEXT, model_version TEXT,
    owner TEXT,
    status TEXT NOT NULL DEFAULT 'New',
    final_department TEXT, final_urgency TEXT, confirmed_by TEXT, note TEXT,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, display_name TEXT, role TEXT NOT NULL,
    clerk_id TEXT, salt TEXT NOT NULL, password_hash TEXT NOT NULL,
    failed INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    petition_id TEXT NOT NULL, at TEXT NOT NULL, by TEXT,
    field TEXT, model_value TEXT, clerk_value TEXT
);
"""


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init():
    with connect() as con:
        con.executescript(SCHEMA)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(petitions)")}
        if "owner" not in cols:  # database made before logins existed
            con.execute("ALTER TABLE petitions ADD COLUMN owner TEXT")


def _next_id(con, year):
    n = con.execute("SELECT COUNT(*) FROM petitions").fetchone()[0] + 1
    return f"ARZ-{year}-{n:04d}"


def _db_duplicates(con, emb, ward, department, k=3, exclude_id=None):
    """Earlier petitions in the DB, same ward and department, whose meaning is close enough."""
    from .duplicates import threshold
    rows = con.execute("SELECT id, text, embedding FROM petitions WHERE ward = ? AND department = ? "
                       "AND embedding IS NOT NULL", (ward, department)).fetchall()
    out = []
    for r in rows:
        if r["id"] == exclude_id:
            continue
        score = float(np.frombuffer(r["embedding"], dtype="float32") @ emb)
        if score >= max(threshold(), DB_MIN_SCORE):
            out.append({"id": r["id"], "score": round(score, 2), "text": r["text"]})
    return sorted(out, key=lambda x: -x["score"])[:k]


def submit(text, ward=None, source="text", petitioner=None, created_at=None, owner=None):
    """Run triage() on a petition, store it, return its tracking ID. owner = username of the citizen who filed it."""
    from .embed import embed
    from .triage import triage
    init()
    t = triage(text, ward=ward, source=source)
    emb = embed([t["text"]])[0]
    when = created_at or datetime.now().isoformat(timespec="seconds")
    with connect() as con:
        similar = _db_duplicates(con, emb, t["extracted"]["location"], t["department"]) if t["extracted"]["location"] else []
        pid = _next_id(con, when[:4])
        con.execute(
            "INSERT INTO petitions (id, created_at, text, language, petitioner, ward, issue, source, department, "
            "dept_confidence, urgency, urgency_reason, needs_review, review_reasons, similar, duplicate_of, clerk_id, "
            "model_version, embedding, owner) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (pid, when, t["text"], t["language"], petitioner or t["extracted"]["petitioner"], t["extracted"]["location"],
             t["extracted"]["issue"], source, t["department"], t["dept_confidence"], t["urgency"], t["urgency_reason"],
             int(t["needs_review"]), json.dumps(t["review_reasons"]), json.dumps(similar),
             similar[0]["id"] if similar else None, t["clerk_id"], t["model_version"], emb.astype("float32").tobytes(), owner))
    return pid


def _row(r):
    d = dict(r)
    d.pop("embedding", None)
    d["review_reasons"] = json.loads(d["review_reasons"] or "[]")
    d["similar"] = json.loads(d["similar"] or "[]")
    d["needs_review"] = bool(d["needs_review"])
    return d


def get(pid):
    init()
    with connect() as con:
        r = con.execute("SELECT * FROM petitions WHERE id = ?", (pid.strip().upper(),)).fetchone()
    return _row(r) if r else None


def list_petitions(clerk_id=None, status=None, department=None, urgency=None, needs_review=None, owner=None):
    """Newest first, then urgent first. Filters are optional. Department and urgency use the clerk's final answer if set."""
    init()
    q, args = "SELECT * FROM petitions WHERE 1=1", []
    if clerk_id:
        q += " AND clerk_id = ?"; args.append(clerk_id)
    if owner:
        q += " AND owner = ?"; args.append(owner)
    if status:
        q += " AND status = ?"; args.append(status)
    if department:
        q += " AND COALESCE(final_department, department) = ?"; args.append(department)
    if urgency:
        q += " AND COALESCE(final_urgency, urgency) = ?"; args.append(urgency)
    if needs_review:
        q += " AND needs_review = 1 AND confirmed_by IS NULL"
    with connect() as con:
        rows = [_row(r) for r in con.execute(q + " ORDER BY created_at DESC", args).fetchall()]
    rows.sort(key=lambda d: URGENCY_ORDER.get(d["final_urgency"] or d["urgency"], 3))  # stable: urgent first, newest first within
    return rows


def set_status(pid, status, note=None):
    assert status in STATUSES
    with connect() as con:
        con.execute("UPDATE petitions SET status = ?, note = COALESCE(?, note) WHERE id = ?", (status, note, pid))


def confirm(pid, by):
    """Clerk agrees with the model's department and urgency."""
    with connect() as con:
        con.execute("UPDATE petitions SET confirmed_by = ?, final_department = department, final_urgency = urgency "
                    "WHERE id = ?", (by, pid))


def correct(pid, department=None, urgency=None, by=None):
    """Clerk overrules the model. Every change is logged in the corrections table."""
    now = datetime.now().isoformat(timespec="seconds")
    with connect() as con:
        r = con.execute("SELECT department, urgency FROM petitions WHERE id = ?", (pid,)).fetchone()
        for field, new in (("department", department), ("urgency", urgency)):
            if new is not None and new != r[field]:
                con.execute("INSERT INTO corrections (petition_id, at, by, field, model_value, clerk_value) "
                            "VALUES (?,?,?,?,?,?)", (pid, now, by, field, r[field], new))
        con.execute("UPDATE petitions SET final_department = ?, final_urgency = ?, confirmed_by = ? WHERE id = ?",
                    (department or r["department"], urgency or r["urgency"], by, pid))


def corrections():
    init()
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM corrections ORDER BY at DESC").fetchall()]


def count():
    init()
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM petitions").fetchone()[0]


def reset():
    """Delete everything (used by the demo seeding script)."""
    DB_PATH.unlink(missing_ok=True)
    init()
