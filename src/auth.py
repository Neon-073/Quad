"""Logins for the two portals. Demo-grade but done properly:

- passwords are never stored, only a salted PBKDF2-SHA256 hash;
- 5 wrong passwords lock that account for 60 seconds;
- roles: "citizen" (files and tracks their own petitions), "clerk" (works one ward), "supervisor" (all wards, analytics).

    auth.create_user("meena", "a-long-password", "citizen", "Meena")
    user = auth.login("meena", "a-long-password")     # -> dict, or raises LoginError
"""
import hashlib
import hmac
import secrets
import time

from . import db

ITERATIONS = 200_000
MAX_FAILED = 5
LOCK_SECONDS = 60
ROLES = ("citizen", "clerk", "supervisor")
CREDENTIALS_FILE = db.ROOT / "data" / "demo_credentials.txt"


class LoginError(Exception):
    pass


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS).hex()


def create_user(username, password, role, display_name="", clerk_id=None):
    username = username.strip().lower()
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if len(username) < 3 or not username.replace("-", "").replace("_", "").isalnum():
        raise LoginError("Username: at least 3 letters or digits (- and _ allowed).")
    if len(password) < 6:
        raise LoginError("Password: at least 6 characters.")
    db.init()
    salt = secrets.token_hex(16)
    with db.connect() as con:
        if con.execute("SELECT 1 FROM users WHERE username = %s", (username,)).fetchone():
            raise LoginError("That username is taken.")
        con.execute("INSERT INTO users (username, display_name, role, clerk_id, salt, password_hash) VALUES (%s,%s,%s,%s,%s,%s)",
                    (username, display_name or username, role, clerk_id, salt, _hash(password, salt)))


def login(username, password, allowed_roles=ROLES):
    """Return the user as a dict (no secrets). Raises LoginError with a message that is safe to show."""
    username = username.strip().lower()
    db.init()
    with db.connect() as con:
        u = con.execute("SELECT * FROM users WHERE username = %s", (username,)).fetchone()
        if u is None:
            _hash(password, "00" * 16)  # same work as a real check, so timing does not reveal valid usernames
            raise LoginError("Wrong username or password.")
        if u["locked_until"] > time.time():
            raise LoginError(f"Too many wrong attempts. Try again in {int(u['locked_until'] - time.time()) + 1} seconds.")
        if not hmac.compare_digest(_hash(password, u["salt"]), u["password_hash"]):
            failed = u["failed"] + 1
            lock = time.time() + LOCK_SECONDS if failed >= MAX_FAILED else 0
            con.execute("UPDATE users SET failed = %s, locked_until = %s WHERE username = %s",
                        (0 if lock else failed, lock, username))
            con.commit()  # raising below would otherwise roll this update back and the counter would never grow
            raise LoginError("Wrong username or password.")
        if u["role"] not in allowed_roles:  # right password, wrong door
            raise LoginError("This account belongs to the other portal. Use the other login page.")
        con.execute("UPDATE users SET failed = 0, locked_until = 0 WHERE username = %s", (username,))
    return {"username": u["username"], "display_name": u["display_name"], "role": u["role"], "clerk_id": u["clerk_id"]}


def create_staff_account(name, username, password, clerk_id):
    """Self-service ward-clerk account (demo only: anyone can create one). Supervisors can never be created this way.
    Planned improvement: require an invite code or supervisor approval before a staff account becomes active."""
    from .models import read_rows
    if clerk_id not in {c["clerk_id"] for c in read_rows("clerks.csv")}:
        raise LoginError("Choose your ward.")
    create_user(username, password, "clerk", name, clerk_id)


def user_count():
    db.init()
    with db.connect() as con:
        return con.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"]


def seed_demo_users():
    """Create one account per demo clerk, a supervisor and three citizens, with random passwords.
    The passwords are written to data/demo_credentials.txt (git-ignored); they are never printed or shown in the app."""
    from .models import read_rows
    lines = ["ARZIFLOW demo accounts (synthetic, local only, regenerated every time the demo data is seeded)", ""]
    accounts = [("supervisor", "supervisor", "Demo Supervisor", None)]
    accounts += [(c["clerk_id"].lower(), "clerk", c["name"], c["clerk_id"]) for c in read_rows("clerks.csv")]
    accounts += [(f"citizen{i}", "citizen", f"Demo Citizen {i}", None) for i in (1, 2, 3)]
    for username, role, name, clerk_id in accounts:
        pw = secrets.token_urlsafe(8)
        create_user(username, pw, role, name, clerk_id)
        lines.append(f"{role:11s} username: {username:12s} password: {pw}")
    CREDENTIALS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
