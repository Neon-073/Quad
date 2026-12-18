"""PostgreSQL storage for petitions. Configured via DATABASE_URL (default: local PostgreSQL).

    from src import db
    db.init()
    pid = db.submit("No water for 5 days on Gandhi Street", ward="Ward 5")   # runs triage() and saves the result
    db.list_petitions(status="New")
    db.correct(pid, department="roads", urgency="mid", by="C-005")           # clerk fixes the model; the fix is logged

Tables: petitions (one row per petition, with the model's answer AND the clerk's final answer) and
corrections (a log of every time a clerk overruled the model, which is exactly the data we would retrain on).
"""
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/arziflow")
# Stricter than the 0.40 chosen on the pair test: with a whole database there are many more look-alikes to confuse
# the finder, so the dashboard only shows strong matches. (A judgement call, not tuned on the test set.)
DB_MIN_SCORE = 0.65
# The embedding model scores unrelated Tamil/Telugu sentences as near-identical when they share a street name, so a pair that
# involves those scripts (or Tanglish) must clear a higher bar. Real repeats score about 0.7 and above (cross-language ones ~0.95).
LANG_MIN_SCORE = {"ta": 0.85, "te": 0.85, "tanglish": 0.75}


def min_repeat_score(*langs):
    from .duplicates import threshold
    return max([threshold(), DB_MIN_SCORE] + [LANG_MIN_SCORE.get(l, 0.0) for l in langs])
STATUSES = ["New", "In progress", "Resolved"]
URGENCY_ORDER = {"high": 0, "mid": 1, "low": 2}

_initialized = False
# every column except the embedding blob: over a hosted database the blob made each list or lookup about 3 s slower
LIST_COLS = ('id, created_at, text, language, petitioner, ward, issue, source, department, dept_confidence, urgency, urgency_reason, '
             'needs_review, review_reasons, "similar", duplicate_of, clerk_id, model_version, owner, status, final_department, '
             'final_urgency, confirmed_by, note, original_text, processed_text, predicted_category, classification_status, '
             'clarification_question, clarification_response, manual_correction')

SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS petitions (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        text TEXT NOT NULL,
        language TEXT, petitioner TEXT, ward TEXT, issue TEXT, source TEXT,
        department TEXT, dept_confidence DOUBLE PRECISION, urgency TEXT, urgency_reason TEXT,
        needs_review INTEGER, review_reasons TEXT, "similar" TEXT, duplicate_of TEXT,
        clerk_id TEXT, model_version TEXT,
        owner TEXT,
        status TEXT NOT NULL DEFAULT 'New',
        final_department TEXT, final_urgency TEXT, confirmed_by TEXT, note TEXT,
        embedding BYTEA
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY, display_name TEXT, role TEXT NOT NULL,
        clerk_id TEXT, salt TEXT NOT NULL, password_hash TEXT NOT NULL,
        failed INTEGER NOT NULL DEFAULT 0, locked_until DOUBLE PRECISION NOT NULL DEFAULT 0
    )
    """,
    "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """
    CREATE TABLE IF NOT EXISTS corrections (
        id SERIAL PRIMARY KEY,
        petition_id TEXT NOT NULL, at TEXT NOT NULL, by TEXT,
        field TEXT, model_value TEXT, clerk_value TEXT
    )
    """,
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS owner TEXT",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS embedding BYTEA",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS original_text TEXT",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS processed_text TEXT",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS predicted_category TEXT",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS classification_status TEXT DEFAULT 'valid'",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS clarification_question TEXT",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS clarification_response TEXT",
    "ALTER TABLE petitions ADD COLUMN IF NOT EXISTS manual_correction INTEGER DEFAULT 0",
    "CREATE INDEX IF NOT EXISTS idx_petitions_ward_dept ON petitions(ward, department)",
    "CREATE INDEX IF NOT EXISTS idx_petitions_clerk ON petitions(clerk_id)",
    "CREATE INDEX IF NOT EXISTS idx_petitions_status ON petitions(classification_status)",
    # Supabase publishes every table in the public schema through its REST API. Row-level security with no policies
    # blocks that public route completely; this app connects as the database owner, which is not affected.
    "ALTER TABLE petitions ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE users ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE settings ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE corrections ENABLE ROW LEVEL SECURITY",
]


def _ensure_database():
    """Create the target PostgreSQL database if it does not exist yet."""
    params = conninfo_to_dict(DATABASE_URL)
    dbname = params.get("dbname")
    if not dbname or dbname in ("postgres", "template1"):
        return
    admin_conninfo = make_conninfo(**{**params, "dbname": "postgres"})
    with psycopg.connect(admin_conninfo, autocommit=True) as con:
        exists = con.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone()
        if not exists:
            con.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))


_shared = None
_last_used = 0.0
_lock = threading.RLock()
IDLE_PING_SECONDS = 45  # hosted databases drop idle connections; re-check one that has been quiet for a while


class _Session:
    """Reuses ONE connection per process. Opening a hosted (Supabase) connection costs about 3 s and every query is a
    network round trip, so connecting per call made each page take tens of seconds. Same usage as before:
    `with connect() as con:` commits on success and rolls back on error, but does not close the connection."""

    def __enter__(self):
        global _shared, _last_used
        _lock.acquire()
        try:
            if _shared is not None and not _shared.closed and time.time() - _last_used > IDLE_PING_SECONDS:
                try:
                    _shared.execute("SELECT 1")
                    _shared.commit()
                except Exception:
                    _shared = None
            if _shared is None or _shared.closed:
                _shared = psycopg.connect(DATABASE_URL, row_factory=dict_row)
            return _shared
        except BaseException:
            _lock.release()
            raise

    def __exit__(self, exc_type, exc, tb):
        global _shared, _last_used
        try:
            if exc_type is None:
                _shared.commit()
            else:
                _shared.rollback()
            _last_used = time.time()
        except Exception:
            try:
                _shared.close()
            except Exception:
                pass
            _shared = None
        finally:
            _lock.release()
        return False


def connect():
    return _Session()


def init():
    global _initialized
    if _initialized:
        return
    try:
        with connect() as con:
            con.execute(";\n".join(s.strip() for s in SCHEMA_STATEMENTS))  # one round trip, not 18
    except psycopg.OperationalError as exc:
        if "does not exist" not in str(exc):
            raise
        _ensure_database()
        with connect() as con:
            con.execute(";\n".join(s.strip() for s in SCHEMA_STATEMENTS))
    _initialized = True


def _next_id(con, year):
    n = con.execute("SELECT COUNT(*) AS cnt FROM petitions").fetchone()["cnt"] + 1
    return f"ARZ-{year}-{n:04d}"


def _db_duplicates(con, emb, ward, department, k=3, exclude_id=None, language=None):
    """Earlier petitions in the DB, same ward and department, whose meaning is close enough."""
    from .duplicates import threshold
    rows = con.execute(
        "SELECT id, text, embedding FROM petitions WHERE ward = %s AND department = %s "
        "AND embedding IS NOT NULL",
        (ward, department),
    ).fetchall()
    out = []
    for r in rows:
        if r["id"] == exclude_id:
            continue
        score = float(np.frombuffer(r["embedding"], dtype="float32") @ emb)
        if score >= min_repeat_score(language, r.get("language")):
            out.append({"id": r["id"], "score": round(score, 2), "text": r["text"]})
    return sorted(out, key=lambda x: -x["score"])[:k]


def save_classified_petition(
    classification: dict,
    source: str = "text",
    petitioner: str = None,
    owner: str = None,
    final_department: str = None,
    clarification_response: str = None,
) -> str:
    """Persist a context-classified petition (and any user correction) in a single PostgreSQL transaction."""
    from .embed import embed
    init()
    c = classification
    pred_dept = c["predicted_department"]
    confirmed_dept = final_department or pred_dept
    manual_corr = int(bool(final_department and pred_dept and final_department != pred_dept))
    text_for_emb = c.get("processed_text") or c.get("original_text") or ""
    emb = embed([text_for_emb])[0] if text_for_emb else None
    when = datetime.now().isoformat(timespec="seconds")
    needs_rev = int(bool(c.get("needs_confirmation") or not c.get("ward")))
    review_reasons = []
    if c.get("needs_confirmation"):
        review_reasons.append(f"confidence {c.get('confidence', 0):.0%} / semantic check")
    if not c.get("ward"):
        review_reasons.append("unknown ward")

    with connect() as con:
        similar = _db_duplicates(con, emb, c["ward"], confirmed_dept, language=c.get("language")) if (emb is not None and c.get("ward") and confirmed_dept) else []
        pid = _next_id(con, when[:4])
        con.execute(
            "INSERT INTO petitions (id, created_at, text, language, petitioner, ward, issue, source, department, "
            "dept_confidence, urgency, urgency_reason, needs_review, review_reasons, \"similar\", duplicate_of, clerk_id, "
            "model_version, embedding, owner, original_text, processed_text, predicted_category, classification_status, "
            "clarification_question, clarification_response, final_department, manual_correction) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                pid, when, text_for_emb, c["language"], petitioner or "", c.get("ward") or "",
                c.get("issue") or text_for_emb[:120], source, confirmed_dept, c.get("confidence", 0.0),
                c.get("urgency", "mid"), c.get("urgency_reason", ""), needs_rev, json.dumps(review_reasons),
                json.dumps(similar), similar[0]["id"] if similar else None, c.get("clerk_id"),
                c.get("model_version", "v4-indicbert+e5-context"),
                emb.astype("float32").tobytes() if emb is not None else None,
                owner, c.get("original_text", text_for_emb), text_for_emb,
                c.get("predicted_category"), c.get("classification_status", "valid"),
                c.get("clarification_question"), clarification_response,
                confirmed_dept, manual_corr,
            ),
        )
        if manual_corr:
            con.execute(
                "INSERT INTO corrections (petition_id, at, by, field, model_value, clerk_value) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (pid, when, owner or petitioner or "citizen", "department", pred_dept, confirmed_dept),
            )
    return pid


def submit(text, ward=None, source="text", petitioner=None, created_at=None, owner=None):
    """Run triage() on a petition, store it, return its tracking ID. owner = username of the citizen who filed it."""
    from .embed import embed
    from .triage import triage
    init()
    t = triage(text, ward=ward, source=source)
    emb = embed([t["text"]])[0]
    when = created_at or datetime.now().isoformat(timespec="seconds")
    with connect() as con:
        similar = _db_duplicates(con, emb, t["extracted"]["location"], t["department"], language=t["language"]) if t["extracted"]["location"] else []
        pid = _next_id(con, when[:4])
        con.execute(
            "INSERT INTO petitions (id, created_at, text, language, petitioner, ward, issue, source, department, "
            "dept_confidence, urgency, urgency_reason, needs_review, review_reasons, \"similar\", duplicate_of, clerk_id, "
            "model_version, embedding, owner) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                pid, when, t["text"], t["language"], petitioner or t["extracted"]["petitioner"],
                t["extracted"]["location"], t["extracted"]["issue"], source, t["department"],
                t["dept_confidence"], t["urgency"], t["urgency_reason"], int(t["needs_review"]),
                json.dumps(t["review_reasons"]), json.dumps(similar),
                similar[0]["id"] if similar else None, t["clerk_id"], t["model_version"],
                emb.astype("float32").tobytes(), owner,
            ),
        )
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
        r = con.execute(f"SELECT {LIST_COLS} FROM petitions WHERE id = %s", (pid.strip().upper(),)).fetchone()
    return _row(r) if r else None


def list_petitions(clerk_id=None, status=None, department=None, urgency=None, needs_review=None, owner=None):
    """Newest first, then urgent first. Filters are optional. Department and urgency use the clerk's final answer if set."""
    init()
    q, args = f"SELECT {LIST_COLS} FROM petitions WHERE 1=1", []
    if clerk_id:
        q += " AND clerk_id = %s"; args.append(clerk_id)
    if owner:
        q += " AND owner = %s"; args.append(owner)
    if status:
        q += " AND status = %s"; args.append(status)
    if department:
        q += " AND COALESCE(final_department, department) = %s"; args.append(department)
    if urgency:
        q += " AND COALESCE(final_urgency, urgency) = %s"; args.append(urgency)
    if needs_review:
        q += " AND needs_review = 1 AND confirmed_by IS NULL"
    with connect() as con:
        rows = [_row(r) for r in con.execute(q + " ORDER BY created_at DESC", args).fetchall()]
    rows.sort(key=lambda d: URGENCY_ORDER.get(d["final_urgency"] or d["urgency"], 3))  # stable: urgent first, newest first within
    return rows


def set_status(pid, status, note=None):
    assert status in STATUSES
    with connect() as con:
        con.execute("UPDATE petitions SET status = %s, note = COALESCE(%s, note) WHERE id = %s", (status, note, pid))


def confirm(pid, by):
    """Clerk agrees with the model's department and urgency."""
    with connect() as con:
        con.execute(
            "UPDATE petitions SET confirmed_by = %s, final_department = department, final_urgency = urgency "
            "WHERE id = %s",
            (by, pid),
        )


def correct(pid, department=None, urgency=None, by=None):
    """Clerk overrules the model. Every change is logged in the corrections table."""
    now = datetime.now().isoformat(timespec="seconds")
    with connect() as con:
        r = con.execute("SELECT department, urgency FROM petitions WHERE id = %s", (pid,)).fetchone()
        for field, new in (("department", department), ("urgency", urgency)):
            if new is not None and new != r[field]:
                con.execute(
                    "INSERT INTO corrections (petition_id, at, by, field, model_value, clerk_value) "
                    "VALUES (%s,%s,%s,%s,%s,%s)",
                    (pid, now, by, field, r[field], new),
                )
        con.execute(
            "UPDATE petitions SET final_department = %s, final_urgency = %s, confirmed_by = %s WHERE id = %s",
            (department or r["department"], urgency or r["urgency"], by, pid),
        )


def corrections():
    init()
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM corrections ORDER BY at DESC").fetchall()]


def count():
    init()
    with connect() as con:
        return con.execute("SELECT COUNT(*) AS cnt FROM petitions").fetchone()["cnt"]


def reset():
    """Delete everything (used by the demo seeding script)."""
    global _initialized
    with connect() as con:
        con.execute("DROP TABLE IF EXISTS corrections, petitions, users, settings CASCADE")
    _initialized = False
    init()
