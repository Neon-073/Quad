"""Look and feel for the ARZIFLOW app: one place for colours, CSS and the small HTML pieces.

Palette (clean civic blue, white cards, soft sky background):
    ink #0B1F5C   primary #0B2F8F   accent #2F63E0   soft #EAF1FF   paper #F5F8FF   line #DCE5F7   muted #5B6B8C
    urgency: high #C0392B, mid #B7791F, low #2E7D4F
"""
from html import escape
from urllib.parse import quote

import streamlit as st

INK, PRIMARY, ACCENT, SOFT, LINE, MUTED = "#0B1F5C", "#0B2F8F", "#2F63E0", "#EAF1FF", "#DCE5F7", "#5B6B8C"
TONES = {  # chip colours: (background, text)
    "high": ("#FBE0DC", "#9B2A1E"), "mid": ("#FBEBCB", "#7A5410"), "low": ("#DDF0E3", "#26663F"),
    "neutral": ("#EAEFF9", "#34456E"), "teal": ("#E1EAFF", "#0B2F8F"), "alert": ("#FBEBCB", "#7A5410"),
}

LOGO_MARK = (
    '<svg width="38" height="38" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="40" height="40" rx="12" fill="#0B2F8F"/>'
    '<path d="M12 11h11l5 5v13a1 1 0 0 1-1 1H12a1 1 0 0 1-1-1V12a1 1 0 0 1 1-1z" fill="#fff"/>'
    '<path d="M23 11v5h5" fill="#CFE0FF"/>'
    '<path d="M15 21h10M15 25h6" stroke="#0B2F8F" stroke-width="2" stroke-linecap="round"/>'
    '<path d="M27 31l5-5m0 0h-4m4 0v4" stroke="#7FB0FF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    '</svg>')

# our own illustration of a civic building (not any government emblem or real building)
_BUILDING = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 900 440'>
<defs><linearGradient id='w' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#F4F8FF'/><stop offset='1' stop-color='#CFDDF8'/></linearGradient>
<linearGradient id='d' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#BCD0F6'/><stop offset='1' stop-color='#D9E5FB'/></linearGradient></defs>
<ellipse cx='450' cy='418' rx='430' ry='18' fill='#C9D8F5' opacity='.55'/>
<g fill='#B9CCF0'><circle cx='70' cy='350' r='46'/><circle cx='120' cy='372' r='34'/><circle cx='830' cy='350' r='46'/><circle cx='780' cy='372' r='34'/></g>
<g fill='#9FB6E6'><rect x='66' y='372' width='8' height='40'/><rect x='826' y='372' width='8' height='40'/></g>
<rect x='60' y='318' width='170' height='96' fill='url(#w)' stroke='#B7C9F0'/><rect x='670' y='318' width='170' height='96' fill='url(#w)' stroke='#B7C9F0'/>
<g fill='#9DB5E6'><rect x='84' y='340' width='20' height='34' rx='3'/><rect x='128' y='340' width='20' height='34' rx='3'/><rect x='172' y='340' width='20' height='34' rx='3'/>
<rect x='708' y='340' width='20' height='34' rx='3'/><rect x='752' y='340' width='20' height='34' rx='3'/><rect x='796' y='340' width='20' height='34' rx='3'/></g>
<rect x='170' y='396' width='560' height='18' fill='#DCE7FB' stroke='#B7C9F0'/><rect x='190' y='380' width='520' height='16' fill='#E5EDFC' stroke='#B7C9F0'/>
<rect x='215' y='262' width='470' height='118' fill='url(#w)' stroke='#B7C9F0'/>
<g fill='#FFFFFF' stroke='#C3D3F2'>
<rect x='238' y='272' width='20' height='108'/><rect x='288' y='272' width='20' height='108'/><rect x='338' y='272' width='20' height='108'/><rect x='388' y='272' width='20' height='108'/>
<rect x='492' y='272' width='20' height='108'/><rect x='542' y='272' width='20' height='108'/><rect x='592' y='272' width='20' height='108'/><rect x='642' y='272' width='20' height='108'/></g>
<rect x='424' y='300' width='52' height='80' rx='26' fill='#9DB5E6'/>
<polygon points='200,262 450,196 700,262' fill='#EEF4FF' stroke='#B7C9F0'/><polygon points='260,254 450,204 640,254' fill='none' stroke='#C9D8F5'/>
<rect x='370' y='150' width='160' height='52' fill='url(#w)' stroke='#B7C9F0'/>
<g fill='#9DB5E6'><rect x='388' y='162' width='14' height='30' rx='7'/><rect x='426' y='162' width='14' height='30' rx='7'/><rect x='460' y='162' width='14' height='30' rx='7'/><rect x='498' y='162' width='14' height='30' rx='7'/></g>
<path d='M380 150a70 70 0 0 1 140 0z' fill='url(#d)' stroke='#B0C4EE'/><path d='M450 80v70M418 90q32 -12 64 0M404 112q46 -18 92 0' stroke='#C3D3F2' fill='none'/>
<rect x='441' y='56' width='18' height='26' fill='#E8F0FF' stroke='#B0C4EE'/><path d='M450 56V28' stroke='#8FA9DD' stroke-width='3'/><path d='M450 30h24l-6 6 6 6h-24z' fill='#2F63E0'/>
<g stroke='#8FA9DD' stroke-width='2' fill='none' stroke-linecap='round'><path d='M170 120q6-7 12 0q6-7 12 0'/><path d='M730 90q6-7 12 0q6-7 12 0'/><path d='M640 140q5-6 10 0q5-6 10 0'/></g>
</svg>"""
_BUILDING_URI = "data:image/svg+xml;utf8," + quote(_BUILDING)

CSS = """
<style>
html, body, .stApp, input, textarea, button, [data-baseweb] {
    font-family: "Plus Jakarta Sans", "Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }
.stApp { background:
    radial-gradient(520px 520px at 100% 0%, rgba(120,160,235,.20), transparent 70%),
    radial-gradient(460px 460px at 0% 100%, rgba(120,160,235,.16), transparent 70%), #F5F8FF; color: #0B1F5C; }
h1, h2, h3 { font-weight: 800 !important; letter-spacing: -0.02em; color: #0B1F5C; }
h1 { font-size: 2.7rem !important; line-height: 1.1 !important; margin: .1rem 0 .5rem !important; padding: 0 !important; }
h3 { font-size: 1.35rem !important; }
.block-container { padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1240px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], footer, #MainMenu, .stDeployButton { display: none !important; }

/* sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #EEF3FF 0%, #E3ECFF 100%); border-right: 1px solid #DCE5F7;
    min-width: 270px !important; max-width: 270px !important; width: 270px !important; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
[data-testid="stSidebarNav"] a { border-radius: 12px; font-weight: 600; color: #34456E; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #FFFFFF; color: #0B2F8F; box-shadow: 0 2px 8px rgba(11,47,143,.10); }
.sb-brand { display: flex; align-items: center; gap: .7rem; margin-bottom: 2.2rem; }
.sb-brand b { font-size: 1.15rem; line-height: 1.15; color: #0B1F5C; font-weight: 700; }
.sb-user { font-weight: 800; font-size: 1.15rem; color: #0B1F5C; } .sb-role { color: #5B6B8C; font-size: .95rem; margin-bottom: .9rem; }

/* buttons: soft pills */
.stButton > button, .stFormSubmitButton > button, [data-testid^="stBaseButton"] {
    border-radius: 999px; padding: .62rem 1.9rem; font-weight: 700; letter-spacing: .005em;
    border: 1px solid #C9D6F2; background: #FFFFFF; color: #0B2F8F; box-shadow: 0 1px 2px rgba(11,31,92,.05);
    transition: all .15s ease; }
.stButton > button:hover, .stFormSubmitButton > button:hover { border-color: #2F63E0; color: #2F63E0; box-shadow: 0 6px 16px rgba(47,99,224,.18); transform: translateY(-1px); }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: #0B2F8F !important; color: #FFFFFF !important; border-color: #0B2F8F !important; box-shadow: 0 8px 20px rgba(11,47,143,.28); }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background: #082373 !important; color: #FFFFFF !important; }

/* inputs */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-baseweb="input"] {
    border-radius: 14px !important; background: #F4F7FD !important; border-color: #E1E8F5 !important; color: #0B1F5C; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color: #2F63E0 !important; box-shadow: 0 0 0 3px rgba(47,99,224,.16) !important; background: #FFFFFF !important; }
label, [data-testid="stWidgetLabel"] p { font-weight: 700; font-size: .92rem; color: #0B1F5C; }

/* cards: forms and bordered containers */
[data-testid="stForm"] { background: #FFFFFF; border: 1px solid #E3EAF8; border-radius: 26px; padding: 1.8rem 1.8rem 1.4rem;
    box-shadow: 0 14px 40px rgba(11,31,92,.07); }
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .signin-card) { background: #FFFFFF !important; border: 1px solid #E3EAF8 !important; border-radius: 28px !important;
    box-shadow: 0 22px 60px rgba(11,31,92,.14); padding: 1rem 1.2rem .6rem; }
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .signin-card) [data-testid="stForm"] { background: transparent; border: 0; box-shadow: none; padding: .6rem 0 .2rem; }
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .signin-card) .stFormSubmitButton, [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .signin-card) .stFormSubmitButton > button { width: 100% !important; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E3EAF8; }
.stTabs [data-baseweb="tab"] { padding: .6rem 1.1rem; font-weight: 700; color: #5B6B8C; }
.stTabs [aria-selected="true"] { color: #0B2F8F; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #0B2F8F; height: 3px; border-radius: 3px; }

/* tables, alerts */
[data-testid="stDataFrame"] { border: 1px solid #DCE5F7; border-radius: 18px; overflow: hidden; background: #fff; box-shadow: 0 6px 22px rgba(11,31,92,.05); }
[data-testid="stAlert"] { border-radius: 16px; }
hr { border-color: #DCE5F7 !important; }

/* custom pieces */
.eyebrow { display: flex; align-items: center; gap: .8rem; text-transform: uppercase; letter-spacing: .16em; font-size: .78rem; font-weight: 700; color: #4F7FE0; margin-bottom: .6rem; }
.eyebrow span { display: inline-block; width: 64px; height: 2px; background: #4F7FE0; border-radius: 2px; }
.sub { color: #5B6B8C; font-size: 1.02rem; margin: .1rem 0 1.5rem; max-width: 46rem; line-height: 1.55; }
.chip { display: inline-block; padding: .18rem .75rem; border-radius: 999px; font-size: .78rem; font-weight: 700; letter-spacing: .02em; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 1rem 0 1.5rem; }
.kpi { background: #FFFFFF; border: 1px solid #E3EAF8; border-radius: 20px; padding: 1.1rem 1.3rem; box-shadow: 0 8px 24px rgba(11,31,92,.05); }
.kpi .n { font-size: 2.4rem; font-weight: 800; line-height: 1.05; color: #0B1F5C; }
.kpi .l { font-size: .76rem; text-transform: uppercase; letter-spacing: .09em; color: #5B6B8C; font-weight: 700; margin-top: .2rem; }
.kpi.hot .n { color: #C0392B; }
.panel { background: #FFFFFF; border: 1px solid #E3EAF8; border-radius: 20px; padding: 1.3rem 1.5rem; margin-bottom: 1rem; box-shadow: 0 8px 24px rgba(11,31,92,.05); }
.panel h4 { margin: 0 0 .6rem; font-size: .74rem; text-transform: uppercase; letter-spacing: .1em; color: #5B6B8C; font-weight: 700; }
.quote { font-size: 1.06rem; line-height: 1.65; color: #0B1F5C; }
.notice { border-radius: 16px; padding: .85rem 1.1rem; margin: .6rem 0; font-size: .93rem; }
.notice.alert { background: #FFF3D6; color: #6B4A0E; } .notice.danger { background: #FBE0DC; color: #7E2519; }
.notice.good { background: #E1F2E8; color: #26663F; }
.meter { height: 8px; border-radius: 8px; background: #E3EAF8; overflow: hidden; margin: .35rem 0 .2rem; }
.meter > div { height: 100%; border-radius: 8px; background: #2F63E0; }
.steps { display: flex; align-items: center; gap: 0; margin: .6rem 0 .4rem; }
.step { display: flex; align-items: center; gap: .5rem; font-size: .88rem; font-weight: 700; color: #8A98B8; }
.step .d { width: 22px; height: 22px; border-radius: 50%; border: 2px solid #C9D6F2; background: #fff; }
.step.on { color: #0B2F8F; } .step.on .d { background: #0B2F8F; border-color: #0B2F8F; }
.bar { height: 2px; width: 46px; background: #C9D6F2; margin: 0 .6rem; } .bar.on { background: #0B2F8F; }

/* login pages */
.topbar { display: flex; align-items: center; justify-content: space-between; margin: -1rem 0 2.2rem; }
.topbar .logo { display: flex; align-items: center; gap: .75rem; }
.topbar .logo b { font-size: 1.5rem; font-weight: 800; color: #0B1F5C; letter-spacing: -0.02em; } .topbar .logo b i { color: #2F63E0; font-style: normal; }
.topbar .logo small { border-left: 1px solid #C9D6F2; padding-left: .8rem; color: #34456E; font-weight: 600; font-size: .95rem; }
.topbar nav { display: flex; align-items: center; gap: 1.8rem; }
.topbar nav a { color: #34456E !important; font-weight: 600; text-decoration: none !important; font-size: .95rem; }
.topbar nav a.on { color: #0B2F8F !important; border-bottom: 2px solid #0B2F8F; padding-bottom: 2px; }
.topbar nav a.btn { background: #0B2F8F; color: #fff !important; padding: .55rem 1.3rem; border-radius: 999px; border: 0; }
.hero h1 { font-size: 4.1rem !important; line-height: 1.04 !important; margin: .4rem 0 1.2rem !important; }
.hero h1 em { color: #2F63E0; font-style: normal; }
.hero p { color: #34456E; font-size: 1.12rem; line-height: 1.6; max-width: 31rem; }
.hero .cta { display: flex; gap: 1rem; margin-top: 1.8rem; flex-wrap: wrap; }
.hero .cta a { text-decoration: none !important; font-weight: 700; padding: .85rem 1.7rem; border-radius: 999px; }
.hero .cta .p { background: #0B2F8F; color: #fff !important; box-shadow: 0 10px 24px rgba(11,47,143,.3); }
.hero .cta .s { background: #fff; color: #0B2F8F !important; border: 1px solid #C9D6F2; }
.features { display: flex; gap: 2rem; background: rgba(255,255,255,.82); backdrop-filter: blur(6px); border: 1px solid #E3EAF8; border-radius: 22px;
    padding: 1.2rem 1.8rem; margin-top: 2.4rem; box-shadow: 0 10px 30px rgba(11,31,92,.06); }
.features > div { display: flex; gap: .9rem; align-items: center; flex: 1; font-weight: 700; color: #0B1F5C; font-size: .95rem; line-height: 1.3; }
.features small { display: block; font-weight: 500; color: #5B6B8C; font-size: .82rem; }
.features .ic { flex: none; width: 42px; height: 42px; border-radius: 50%; background: #E1EAFF; color: #0B2F8F; display: grid; place-items: center; font-size: 1.15rem; }
.signin-head { display: flex; flex-direction: column; align-items: center; text-align: center; margin: .6rem 0 .8rem; }
.signin-head .ic { width: 46px; height: 46px; border-radius: 50%; background: #E1EAFF; display: grid; place-items: center; font-size: 1.3rem; margin-bottom: .4rem; }
.signin-head b { font-size: 1.5rem; font-weight: 800; color: #0B1F5C; } .signin-head span { color: #5B6B8C; font-size: .92rem; }
</style>
"""

LOGIN_CSS = """
<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarNav"] { display: none !important; }
.stApp { background-image:
    url("__BUILDING__"), radial-gradient(520px 520px at 100% 0%, rgba(120,160,235,.22), transparent 70%),
    radial-gradient(520px 520px at 0% 100%, rgba(120,160,235,.18), transparent 70%), linear-gradient(180deg, #F7FAFF 0%, #E9F0FF 100%);
  background-repeat: no-repeat; background-position: 3% calc(100% - 118px), 0 0, 0 0, 0 0; background-size: min(46vw, 560px) auto, auto, auto, auto; background-attachment: fixed; }
.block-container { max-width: 1280px; padding-top: 1.6rem; }

/* loading screen: Streamlit's st.spinner becomes a centred card with a ring */
[data-testid="stSpinner"], div.stSpinner {
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 16px;
  min-height: 46vh; padding: 40px 24px; margin: 8px 0; text-align: center;
  background: #fff; border: 1px solid #E3EAF8; border-radius: 24px; box-shadow: 0 10px 30px rgba(11,31,92,.07);
  color: #0B1F5C; font-weight: 600; font-size: 1.02rem;
}
[data-testid="stSpinner"] > i, [data-testid="stSpinner"] svg, div.stSpinner > i, div.stSpinner svg { display: none !important; }
[data-testid="stSpinner"]::before, div.stSpinner::before {
  content: ""; width: 54px; height: 54px; border-radius: 50%;
  border: 5px solid #E1EAFF; border-top-color: #0B2F8F; animation: arz-spin .85s linear infinite;
}
[data-testid="stSpinner"]::after, div.stSpinner::after {
  content: "Please wait a moment"; font-weight: 400; font-size: .86rem; color: #5B6B8F; order: 3;
}
@keyframes arz-spin { to { transform: rotate(360deg); } }
</style>
"""


def apply(staff=False, login=False):
    """Call at the top of every page. login=True adds the building backdrop and hides the sidebar."""
    css = CSS
    if login:
        css += LOGIN_CSS.replace("__BUILDING__", _BUILDING_URI.replace('"', "%22"))
    st.markdown(css, unsafe_allow_html=True)


def chip(text, tone="neutral"):
    bg, fg = TONES[tone]
    return f'<span class="chip" style="background:{bg};color:{fg}">{escape(str(text))}</span>'


def urgency_chip(level):
    return chip(level.capitalize(), level)


def notice(text, kind="alert"):
    st.markdown(f'<div class="notice {kind}">{text}</div>', unsafe_allow_html=True)


def kpis(items):
    """items: list of (label, value, hot)"""
    cells = "".join(f'<div class="kpi{" hot" if hot else ""}"><div class="n">{v}</div><div class="l">{escape(l)}</div></div>'
                    for l, v, hot in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def meter(pct):
    return f'<div class="meter"><div style="width:{int(pct * 100)}%"></div></div>'


def stepper(statuses, current):
    i, parts = statuses.index(current), []
    for k, s in enumerate(statuses):
        parts.append(f'<div class="step{" on" if k <= i else ""}"><span class="d"></span>{escape(s)}</div>')
        if k < len(statuses) - 1:
            parts.append(f'<div class="bar{" on" if k < i else ""}"></div>')
    st.markdown(f'<div class="steps">{"".join(parts)}</div>', unsafe_allow_html=True)


def header(kicker, title, sub=""):
    st.markdown(f'<div class="eyebrow">{escape(kicker)}<span></span></div>', unsafe_allow_html=True)
    st.title(title)
    if sub:
        st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


def sidebar_brand(title, name, role):
    """Top of the sidebar after login: logo, portal name, who is signed in."""
    st.markdown(f'<div class="sb-brand">{LOGO_MARK}<b>{escape(title)}</b></div>'
                f'<div class="sb-user">{escape(name)}</div><div class="sb-role">{escape(role)}</div>', unsafe_allow_html=True)


def topbar(kind):
    """kind: 'citizen' or 'staff'. Real links to the two login pages."""
    label = "Citizen Grievance Portal" if kind == "citizen" else "Staff Portal"
    other_href, other_text = ("/staff-login", "Staff login") if kind == "citizen" else ("/", "Citizen login")
    st.markdown(
        f'<div class="topbar"><div class="logo">{LOGO_MARK}<b>arzi<i>Flow</i></b><small>{label}</small></div>'
        f'<nav><a class="on" href="#">Home</a><a href="#how">How it works</a>'
        f'<a class="btn" href="{other_href}" target="_self">{other_text} &rarr;</a></nav></div>', unsafe_allow_html=True)


HERO = {
    "citizen": ("A stronger governance, together", "Your Voice.<br><em>Our Priority.</em>",
                "Report a civic problem in English, Tamil, Hindi or a mix. Track every update and see it reach the right department.",
                [("#signin-card", "Raise a Complaint &rarr;", "p"), ("#how", "Learn more", "s")]),
    "staff": ("Ward clerks and supervisors", "Sorted before<br><em>you open it.</em>",
              "Urgent petitions come first, repeat complaints are linked, and every suggestion comes with a reason. You make the final call.",
              [("#signin-card", "Sign in to the queue &rarr;", "p"), ("#how", "How it helps", "s")]),
}
FEATURES = {
    "citizen": [("✍", "Write in your own language", "English, Tamil, Hindi or a mix"),
                ("\U0001F50E", "Track every step", "A tracking ID the moment you file"),
                ("✔", "Reviewed by a person", "The model suggests, a clerk decides")],
    "staff": [("⚡", "Urgent first", "High-priority petitions at the top"),
              ("\U0001F501", "Repeats flagged", "Same issue, same ward, any language"),
              ("✔", "You decide", "Confirm or overrule in one click")],
}


def hero(kind):
    eyebrow, h1, text, ctas = HERO[kind]
    btns = "".join(f'<a class="{c}" href="{h}">{t}</a>' for h, t, c in ctas)
    st.markdown(f'<div class="hero"><div class="eyebrow">{escape(eyebrow)}<span></span></div><h1>{h1}</h1><p>{escape(text)}</p>'
                f'<div class="cta">{btns}</div></div>', unsafe_allow_html=True)


def features(kind):
    cells = "".join(f'<div><span class="ic">{i}</span><span>{escape(t)}<small>{escape(s)}</small></span></div>' for i, t, s in FEATURES[kind])
    st.markdown(f'<div id="how" class="features">{cells}</div>', unsafe_allow_html=True)


def signin_head(sub_html):
    USER_ICON = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="#0B2F8F"><circle cx="12" cy="8" r="4.2"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7z"/></svg>')
    st.markdown(f'<div id="signin-card" class="signin-card"></div><div class="signin-head"><span class="ic">{USER_ICON}</span><b>Sign In</b>'
                f'<span>{sub_html}</span></div>', unsafe_allow_html=True)


def style_table(df):
    """Colour the Urgency / Status columns of a pandas table (works with st.dataframe selection)."""
    def paint(v):
        key = str(v).lower()
        if key in TONES:
            bg, fg = TONES[key]
            return f"background-color:{bg};color:{fg};font-weight:600"
        if key == "resolved":
            return f"background-color:{TONES['low'][0]};color:{TONES['low'][1]};font-weight:600"
        if key == "in progress":
            return f"background-color:{TONES['teal'][0]};color:{TONES['teal'][1]};font-weight:600"
        return ""
    cols = [c for c in ("Urgency", "Status") if c in df.columns]
    return df.style.map(paint, subset=cols)
