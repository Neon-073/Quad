"""ARZIFLOW web app: separate citizen and staff portals.

    python -m streamlit run app/app.py
"""
import sys
from datetime import datetime
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

import style  # noqa: E402
from src import auth, db, voice_api  # noqa: E402
from src.models import read_rows  # noqa: E402

_voice_recorder = components.declare_component(
    "voice_recorder",
    path=str(Path(__file__).resolve().parent / "voice_recorder"),
)

st.set_page_config(page_title="ARZIFLOW", page_icon="📄", layout="wide")
db.init()
if auth.user_count() == 0:  # first run without seeding: create demo accounts (passwords go to data/demo_credentials.txt)
    auth.seed_demo_users()

DEPTS = ["water", "roads", "electricity", "sanitation", "health", "police"]
URGS = ["high", "mid", "low"]
WARDS = read_rows("wards.csv")
WARD_NAMES = [w["ward"] for w in WARDS]
CLERKS = {c["clerk_id"]: c for c in read_rows("clerks.csv")}
BAR = "#0F4C5C"


@st.cache_resource(show_spinner="Loading the language model (first time only)...")
def warm_up():
    from src.triage import triage
    triage("warm up petition on Gandhi Street")
    return True


@st.cache_resource
def ensure_voice_api():
    return voice_api.start_background_server()


def final(p, key):
    return p.get("final_" + key) or p[key]


def age(iso):
    secs = (datetime.now() - datetime.fromisoformat(iso)).total_seconds()
    if secs < 3600:
        return f"{max(1, int(secs // 60))} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    return f"{int(secs // 86400)} d ago"


# ------------------------------------------------------------------ clerk / supervisor dashboard
def clerk_dashboard():
    style.apply(staff=True)
    me = st.session_state.user
    if me["role"] == "clerk":
        ward = CLERKS[me["clerk_id"]]["ward"]
        style.header(f"{ward} · ward clerk", "Petition queue", f"Signed in as {escape(me['display_name'])}. You see petitions for {escape(ward)} only.")
        clerk_id = me["clerk_id"]
    else:
        style.header("All wards · supervisor", "Petition queue", f"Signed in as {escape(me['display_name'])}. You see every ward.")
        clerk_id = None
    with st.sidebar:
        st.markdown("#### Filters")
        if me["role"] == "supervisor":
            pick = st.selectbox("Ward clerk", ["All wards"] + [f"{c['clerk_id']} · {c['ward']}" for c in CLERKS.values()])
            clerk_id = None if pick.startswith("All") else pick.split(" ")[0]
        status = st.selectbox("Status", ["Open (New + In progress)"] + db.STATUSES + ["Any"])
        dept = st.selectbox("Department", ["Any"] + DEPTS)
        urg = st.selectbox("Urgency", ["Any"] + URGS)
        only_review = st.checkbox("Only petitions that need my review")

    rows = db.list_petitions(clerk_id=clerk_id, status=status if status in db.STATUSES else None,
                             department=None if dept == "Any" else dept, urgency=None if urg == "Any" else urg,
                             needs_review=only_review)
    if status.startswith("Open"):
        rows = [r for r in rows if r["status"] != "Resolved"]

    everything = db.list_petitions(clerk_id=clerk_id)
    open_ = [r for r in everything if r["status"] != "Resolved"]
    style.kpis([("Open petitions", len(open_), False),
                ("Urgent and open", sum(final(r, "urgency") == "high" for r in open_), True),
                ("Need review", sum(r["needs_review"] and not r["confirmed_by"] for r in open_), False),
                ("Possible repeats", sum(bool(r["similar"]) for r in open_), False)])

    if not rows:
        st.info("No petitions match these filters." if everything else
                "No petitions yet. They will appear here as citizens file them.")
        return

    table = pd.DataFrame([{
        "ID": r["id"], "Urgency": final(r, "urgency").capitalize(), "Department": final(r, "department").capitalize(),
        "Ward": r["ward"] or "?", "Issue": r["issue"], "Status": r["status"], "When": age(r["created_at"]),
        "Flags": " · ".join(x for x in ("Review" if r["needs_review"] and not r["confirmed_by"] else "",
                                         "Repeat" if r["similar"] else "") if x),
    } for r in rows])
    st.caption(f"{len(rows)} petitions, most urgent first. Select a row to open it.")
    ev = st.dataframe(style.style_table(table), hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="single-row", height=min(420, 38 + 35 * len(table)))
    picked = ev.selection.rows
    if picked:
        detail(rows[picked[0]], me["username"])


def detail(p, me):
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"### {p['id']}")
    st.markdown(f'<div class="sub">{escape(p["ward"] or "Ward unknown")} · {escape(p["language"])} · received by {escape(p["source"])} · '
                f'{age(p["created_at"])}</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f'<div class="panel"><h4>Petition</h4><div class="quote">{escape(p["text"])}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="panel"><h4>One-line summary</h4>{escape(p["issue"])}'
                    + (f'<br><span style="color:#5E6B6F">Petitioner: {escape(p["petitioner"])}</span>' if p["petitioner"] else "")
                    + '</div>', unsafe_allow_html=True)
        if p["similar"]:
            items = "".join(f'<li><b>{escape(s["id"])}</b> · similarity {s["score"]}<br>'
                            f'<span style="color:#5E6B6F">{escape(s["text"][:150])}</span></li>' for s in p["similar"])
            style.notice(f"<b>Possible repeat complaint.</b> Same ward and department:<ul style='margin:.4rem 0 0 1rem'>{items}</ul>", "alert")
    with right:
        conf = p["dept_confidence"]
        card = (f'<div class="panel"><h4>What the model suggests</h4>'
                f'{style.chip(p["department"].capitalize(), "teal")} &nbsp;{style.urgency_chip(p["urgency"])}'
                f'{style.meter(conf)}<span style="color:#5E6B6F;font-size:.85rem">Department confidence {conf:.0%}</span>'
                f'<p style="margin:.8rem 0 0;font-size:.92rem"><b>Why this urgency:</b> {escape(p["urgency_reason"])}</p>'
                f'<p style="margin:.5rem 0 0;color:#5E6B6F;font-size:.8rem">Assigned to {escape(p["clerk_id"] or "nobody (ward unknown)")} · {escape(p["model_version"])}</p></div>')
        st.markdown(card, unsafe_allow_html=True)
        if p["needs_review"] and not p["confirmed_by"]:
            style.notice("<b>Needs a human look:</b> " + escape("; ".join(p["review_reasons"])), "danger")
        if p["confirmed_by"]:
            style.notice(f"Checked by {escape(p['confirmed_by'])}. Final answer: {escape(final(p, 'department'))} / {escape(final(p, 'urgency'))}", "good")

    st.markdown("#### Your decision")
    a, b, c = st.columns(3)
    new_dept = a.selectbox("Department", DEPTS, index=DEPTS.index(final(p, "department")), key=f"d{p['id']}")
    new_urg = b.selectbox("Urgency", URGS, index=URGS.index(final(p, "urgency")), key=f"u{p['id']}")
    new_status = c.selectbox("Status", db.STATUSES, index=db.STATUSES.index(p["status"]), key=f"s{p['id']}")
    note = st.text_input("Note to the citizen (optional)", value=p["note"] or "", key=f"n{p['id']}")
    changed = new_dept != p["department"] or new_urg != p["urgency"]
    if st.button("Save, overruling the model" if changed else "Save, agreeing with the model", type="primary", key=f"save{p['id']}"):
        if changed:
            db.correct(p["id"], department=new_dept, urgency=new_urg, by=me)
        else:
            db.confirm(p["id"], by=me)
        db.set_status(p["id"], new_status, note or None)
        st.rerun()


# ------------------------------------------------------------------ citizen portal
def citizen_home():
    style.apply()
    me = st.session_state.user
    style.header("Citizen portal", "Your petitions",
                 f"Signed in as {escape(me['display_name'])}. This demo uses synthetic data only: please do not enter real personal details.")
    tab_new, tab_mine = st.tabs(["File a petition", "My petitions"])
    with tab_new:
        api_url = ensure_voice_api()
        voice_res = _voice_recorder(api_url=api_url, key="voice_widget", default=None)
        if isinstance(voice_res, dict) and voice_res.get("nonce") and voice_res["nonce"] != st.session_state.get("_voice_nonce"):
            st.session_state["_voice_nonce"] = voice_res["nonce"]
            st.session_state["petition_text"] = voice_res.get("transcription", "")
            st.session_state["petition_source"] = "voice"
            st.session_state["voice_meta"] = voice_res

        if st.session_state.get("voice_meta"):
            vm = st.session_state["voice_meta"]
            lang_label = vm.get("language_name") or vm.get("detected_language") or "unknown"
            prob_pct = int(round((vm.get("language_probability") or 0) * 100))
            style.notice(
                f"<b>Voice transcribed</b> · Detected language: <b>{escape(str(lang_label))}</b> "
                f"({escape(str(vm.get('detected_language') or ''))}, {prob_pct}% confidence, {vm.get('processing_time')}s). "
                "Review or edit the text below before submitting.",
                "good",
            )

        with st.form("new"):
            text = st.text_area("Describe the problem (English, தமிழ், हिन्दी or a mix)", height=150,
                                key="petition_text",
                                placeholder="For example: No water supply on Gandhi Street for 5 days, children are suffering.")
            ward = st.selectbox("Ward", ["I don't know"] + WARD_NAMES)
            go = st.form_submit_button("Analyze & Submit petition", type="primary")

        if go:
            from src.context_classifier import classify_petition
            selected_ward = None if ward.startswith("I don't") else ward
            detected_lang = (st.session_state.get("voice_meta") or {}).get("detected_language")
            with st.spinner("Analyzing petition context..."):
                res = classify_petition(text, ward=selected_ward, detected_language=detected_lang)
            st.session_state["pending_cls"] = res
            st.session_state["pending_clar_text"] = None

        pending = st.session_state.get("pending_cls")
        if pending:
            st_code = pending["classification_status"]
            if st_code == "unrelated":
                style.notice(
                    f"<b>Cannot classify as a government petition.</b> {escape(pending['clarification_question'] or '')}",
                    "danger",
                )
            elif st_code in ("ambiguous", "insufficient_info"):
                style.notice(
                    f"<b>Petition clarification required</b><br>{escape(pending['clarification_question'] or '')}",
                    "alert",
                )
                opts = pending.get("clarification_options") or ["Something else"]
                picked_opt = st.radio("Select what best describes your issue:", opts, key="clar_radio")
                extra_info = st.text_input("Additional details (optional):", key="clar_extra")
                if st.button("Re-analyze with clarification", type="primary", key="btn_reanalyze"):
                    from src.context_classifier import classify_petition
                    clar_combined = f"{picked_opt}. {extra_info}".strip(". ")
                    detected_lang = (st.session_state.get("voice_meta") or {}).get("detected_language")
                    with st.spinner("Re-analyzing with your clarification..."):
                        res2 = classify_petition(
                            pending["original_text"],
                            ward=pending.get("ward") or None,
                            detected_language=detected_lang,
                            clarification_response=clar_combined,
                        )
                    st.session_state["pending_cls"] = res2
                    st.session_state["pending_clar_text"] = clar_combined
                    st.rerun()
            else:
                # valid or confirm_needed: show predicted category, department, confidence, and allow confirm/correct
                pred_dept = pending["predicted_department"]
                conf = pending["confidence"]
                cat = pending.get("predicted_category") or pred_dept.capitalize()
                badge_type = "alert" if st_code == "confirm_needed" else "good"
                msg_head = "Please confirm the department" if st_code == "confirm_needed" else "Classification ready"
                style.notice(
                    f"<b>{msg_head}</b> · Category: <b>{escape(cat)}</b> · "
                    f"Department: <b>{escape(pred_dept.capitalize())}</b> · Confidence: <b>{conf:.0%}</b>"
                    f"<br><span style='color:#5E6B6F'>Urgency: {escape(pending['urgency'].upper())} — {escape(pending['urgency_reason'])}</span>",
                    badge_type,
                )
                chosen_dept = st.selectbox(
                    "Confirm or correct department",
                    DEPTS,
                    index=DEPTS.index(pred_dept) if pred_dept in DEPTS else 0,
                    key="confirm_dept_select",
                )
                if st.button("Confirm & Save Petition", type="primary", key="btn_confirm_save"):
                    source = st.session_state.get("petition_source", "text")
                    pid = db.save_classified_petition(
                        pending,
                        source=source,
                        petitioner=me["display_name"],
                        owner=me["username"],
                        final_department=chosen_dept,
                        clarification_response=st.session_state.get("pending_clar_text"),
                    )
                    st.session_state["petition_source"] = "text"
                    st.session_state.pop("voice_meta", None)
                    st.session_state.pop("pending_cls", None)
                    st.session_state.pop("pending_clar_text", None)
                    p = db.get(pid)
                    style.notice(
                        f"<b>Petition saved!</b> Tracking ID: <b>{pid}</b>. Routed to <b>{escape(final(p, 'department'))}</b>"
                        + (f", {escape(p['ward'])}." if p["ward"] else ". Ward will be confirmed by a clerk."),
                        "good",
                    )
    with tab_mine:
        mine = db.list_petitions(owner=me["username"])
        mine.sort(key=lambda r: r["created_at"], reverse=True)
        if not mine:
            st.info("You have not filed any petitions yet.")
            return
        table = pd.DataFrame([{"ID": r["id"], "Filed": r["created_at"].replace("T", " ")[:16], "Issue": r["issue"],
                               "Department": final(r, "department").capitalize(), "Ward": r["ward"] or "Being confirmed",
                               "Status": r["status"]} for r in mine])
        ev = st.dataframe(style.style_table(table), hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row")
        if ev.selection.rows:
            p = mine[ev.selection.rows[0]]
            st.markdown(f"### {p['id']}")
            st.markdown(f'<div class="panel"><div class="quote">{escape(p["text"])}</div></div>', unsafe_allow_html=True)
            style.stepper(db.STATUSES, p["status"])
            if p["note"]:
                style.notice(f"<b>Note from the clerk:</b> {escape(p['note'])}", "good")


# ------------------------------------------------------------------ analytics (supervisor)
def analytics():
    style.apply(staff=True)
    style.header("All wards · supervisor", "Analytics", "What is being reported, where, and how the clerks have corrected the model.")
    rows = db.list_petitions()
    if not rows:
        st.info("No petitions yet.")
        return
    df = pd.DataFrame([{"department": final(r, "department"), "urgency": final(r, "urgency"), "ward": r["ward"] or "unknown",
                        "language": r["language"], "status": r["status"], "source": r["source"]} for r in rows])
    a, b = st.columns(2, gap="large")
    a.markdown("#### By department"); a.bar_chart(df["department"].value_counts(), color=BAR)
    b.markdown("#### By urgency"); b.bar_chart(df["urgency"].value_counts().reindex(URGS).fillna(0), color="#B23A2E")
    c, d = st.columns(2, gap="large")
    c.markdown("#### By language"); c.bar_chart(df["language"].value_counts(), color=BAR)
    d.markdown("#### By input type"); d.bar_chart(df["source"].value_counts(), color=BAR)

    st.markdown("#### Complaint hotspots by ward")
    counts = df[df.status != "Resolved"]["ward"].value_counts()
    geo = pd.DataFrame([{"lat": float(w["lat"]), "lon": float(w["lon"]), "size": 120 + 90 * int(counts.get(w["ward"], 0))}
                        for w in WARDS])
    st.map(geo, size="size", zoom=11, color="#B23A2E")
    st.caption("Bigger circle = more open petitions. Ward positions are fictional.")

    st.markdown("#### Where clerks overruled the model")
    corr = db.corrections()
    if corr:
        st.dataframe(pd.DataFrame(corr).drop(columns=["id"]), hide_index=True, width="stretch")
        st.caption("These corrections are the best training data we could collect: real mistakes, fixed by experts.")
    else:
        st.caption("None yet. Open a petition on the dashboard and change its department or urgency.")


# ------------------------------------------------------------------ login pages
def _logout():
    with st.sidebar:
        u = st.session_state.user
        st.markdown(f'<div style="margin-bottom:.6rem"><b>{escape(u["display_name"])}</b><br>'
                    f'<span style="color:#5E6B6F;font-size:.85rem">{escape(u["role"].capitalize())}</span></div>', unsafe_allow_html=True)
        if st.button("Log out"):
            st.session_state.user = None
            st.rerun()


def citizen_login():
    style.apply()
    left, right = st.columns([1, 1], gap="large")
    with left:
        style.brand_panel("citizen", "Say what is wrong. Watch it get fixed.",
                          ["Write in English, Tamil, Hindi or a mix",
                           "Get a tracking ID the moment you file",
                           "See each step as the ward clerk updates it"])
    with right:
        style.header("Citizen portal", "Sign in", "New here? Create a free account on the second tab.")
        tab_in, tab_up = st.tabs(["Log in", "Create an account"])
        with tab_in:
            with st.form("citizen_in"):
                user = st.text_input("Username")
                pw = st.text_input("Password", type="password")
                if st.form_submit_button("Log in", type="primary"):
                    try:
                        st.session_state.user = auth.login(user, pw, allowed_roles=("citizen",))
                        st.rerun()
                    except auth.LoginError as e:
                        st.error(str(e))
        with tab_up:
            with st.form("citizen_up"):
                name = st.text_input("Your name (use a made-up name in this demo)")
                user = st.text_input("Choose a username")
                pw = st.text_input("Choose a password (6+ characters)", type="password")
                if st.form_submit_button("Create account", type="primary"):
                    try:
                        auth.create_user(user, pw, "citizen", name)
                        st.session_state.user = auth.login(user, pw, allowed_roles=("citizen",))
                        st.rerun()
                    except auth.LoginError as e:
                        st.error(str(e))
        st.page_link(PAGE_STAFF_LOGIN, label="Ward clerk or supervisor? Go to staff login  →")


def staff_login():
    style.apply(staff=True)
    left, right = st.columns([1, 1], gap="large")
    with left:
        style.brand_panel("staff", "Every petition, sorted before you open it.",
                          ["Urgent petitions come first",
                           "Repeat complaints are flagged for you",
                           "The model suggests. You decide."])
    with right:
        style.header("Staff portal", "Sign in", "For ward clerks and supervisors. New clerk? Create an account on the second tab.")
        tab_in, tab_up = st.tabs(["Log in", "Create an account"])
        with tab_in:
            with st.form("staff_in"):
                user = st.text_input("Staff username")
                pw = st.text_input("Password", type="password")
                if st.form_submit_button("Log in", type="primary"):
                    try:
                        st.session_state.user = auth.login(user, pw, allowed_roles=("clerk", "supervisor"))
                        st.rerun()
                    except auth.LoginError as e:
                        st.error(str(e))
        with tab_up:
            with st.form("staff_up"):
                name = st.text_input("Your name (use a made-up name in this demo)")
                ward_pick = st.selectbox("Your ward", [f"{c['ward']} ({c['clerk_id']})" for c in CLERKS.values()])
                user = st.text_input("Choose a staff username")
                pw = st.text_input("Choose a password (6+ characters)", type="password")
                if st.form_submit_button("Create staff account", type="primary"):
                    try:
                        auth.create_staff_account(name, user, pw, ward_pick.split("(")[1].rstrip(")"))
                        st.session_state.user = auth.login(user, pw, allowed_roles=("clerk", "supervisor"))
                        st.rerun()
                    except auth.LoginError as e:
                        st.error(str(e))
            st.caption("New accounts are ward clerks and see only their own ward. Supervisor accounts are created by the project owners.")
        st.caption("Demo accounts are listed in data/demo_credentials.txt (created when you run scripts/seed_demo.py).")
        st.page_link(PAGE_CITIZEN_LOGIN, label="Citizen? Go to citizen login  →")


PAGE_CITIZEN_LOGIN = st.Page(citizen_login, title="Citizen login", url_path="citizen-login", default=True)
PAGE_STAFF_LOGIN = st.Page(staff_login, title="Staff login", url_path="staff-login")

st.session_state.setdefault("user", None)
user = st.session_state.user
if user is None:
    nav = st.navigation([PAGE_CITIZEN_LOGIN, PAGE_STAFF_LOGIN])
elif user["role"] == "citizen":
    nav = st.navigation([st.Page(citizen_home, title="My petitions", url_path="citizen", default=True)])
elif user["role"] == "clerk":
    nav = st.navigation([st.Page(clerk_dashboard, title="Petition queue", url_path="clerk", default=True)])
else:
    nav = st.navigation([st.Page(clerk_dashboard, title="Petition queue", url_path="supervisor", default=True),
                         st.Page(analytics, title="Analytics", url_path="analytics")])
if user:
    _logout()
nav.run()
