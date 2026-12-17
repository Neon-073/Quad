"""Look and feel for the ARZIFLOW app: one place for colours, CSS and the small HTML pieces.

Palette (paper, ink, deep teal; saffron only as a sparing accent):
    paper #F6F3EC   surface #FFFFFF   ink #1B2A2F   muted #5E6B6F   line #DDD6C8
    teal #0F4C5C (citizen / primary)   slate #1F2A33 (staff)   saffron #E09F3E
    urgency: high #B23A2E, mid #B7791F, low #3F7A52
"""
from html import escape

import streamlit as st

TEAL, SLATE, SAFFRON = "#0F4C5C", "#1F2A33", "#E09F3E"
TONES = {  # chip colours: (background, text)
    "high": ("#F6DAD5", "#8E2A20"), "mid": ("#F8E7C4", "#7A5410"), "low": ("#DCEBDD", "#2F5B3A"),
    "neutral": ("#E7E2D5", "#3C4A4F"), "teal": ("#D5E6EA", "#0B3A47"), "alert": ("#F8E7C4", "#7A5410"),
}

CSS = """
<style>
html, body, .stApp, input, textarea, button, [data-baseweb] { font-family: "Segoe UI", system-ui, -apple-system, "Helvetica Neue", sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }
h1, h2, h3, .serif { font-family: Georgia, "Times New Roman", serif !important; font-weight: 600 !important;
                     letter-spacing: -0.01em; color: #1B2A2F; }
h1 { font-size: 2.1rem !important; margin-bottom: .2rem !important; }
.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], footer, #MainMenu, .stDeployButton { display: none !important; }

/* sidebar */
section[data-testid="stSidebar"] { background: #EDE8DC; border-right: 1px solid #DDD6C8; min-width: 250px !important; max-width: 250px !important; width: 250px !important; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
[data-testid="stSidebarNav"] a { border-radius: 10px; font-weight: 500; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #FFFFFF; box-shadow: 0 1px 3px rgba(27,42,47,.10); }

/* buttons: soft pills */
.stButton > button, .stFormSubmitButton > button, [data-testid^="stBaseButton"] {
    border-radius: 999px; padding: .5rem 1.6rem; font-weight: 600; letter-spacing: .01em;
    border: 1px solid #CFC7B6; background: #FFFFFF; color: #1B2A2F;
    box-shadow: 0 1px 2px rgba(27,42,47,.06); transition: all .15s ease; }
.stButton > button:hover, .stFormSubmitButton > button:hover { border-color: #0F4C5C; color: #0F4C5C;
    box-shadow: 0 3px 10px rgba(15,76,92,.14); transform: translateY(-1px); }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: #0F4C5C !important; color: #FFFFFF !important; border-color: #0F4C5C !important; }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: #0B3A47 !important; color: #FFFFFF !important; }

/* inputs */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-baseweb="input"] {
    border-radius: 12px !important; background: #FFFFFF !important; border-color: #D8D0BF !important; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color: #0F4C5C !important;
    box-shadow: 0 0 0 3px rgba(15,76,92,.14) !important; }
label, [data-testid="stWidgetLabel"] p { font-weight: 600; font-size: .86rem; color: #3C4A4F; }

/* forms and tabs */
[data-testid="stForm"] { background: #FFFFFF; border: 1px solid #DDD6C8; border-radius: 18px; padding: 1.6rem 1.6rem 1.2rem;
    box-shadow: 0 8px 28px rgba(27,42,47,.06); }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #DDD6C8; }
.stTabs [data-baseweb="tab"] { padding: .55rem 1.1rem; font-weight: 600; color: #5E6B6F; }
.stTabs [aria-selected="true"] { color: #0F4C5C; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #0F4C5C; height: 3px; border-radius: 3px; }

/* tables, alerts */
[data-testid="stDataFrame"] { border: 1px solid #DDD6C8; border-radius: 14px; overflow: hidden; background: #fff; }
[data-testid="stAlert"] { border-radius: 14px; }
hr { border-color: #DDD6C8 !important; }

/* custom pieces */
.kicker { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; color: #B7791F; margin-bottom: .3rem; }
.sub { color: #5E6B6F; font-size: .98rem; margin: .1rem 0 1.4rem; }
.brand { border-radius: 22px; padding: 2.6rem 2.4rem; color: #F6F3EC; min-height: 470px;
         display: flex; flex-direction: column; justify-content: space-between; }
.brand.citizen { background: #0F4C5C; } .brand.staff { background: #1F2A33; }
.brand .mark { font-family: Georgia, serif; font-size: 1.5rem; letter-spacing: .02em; }
.brand .mark i { color: #E09F3E; font-style: normal; }
.brand h2 { color: #F6F3EC !important; font-size: 1.95rem !important; line-height: 1.2; margin: 1.2rem 0 1rem; }
.brand ul { list-style: none; padding: 0; margin: 0; }
.brand li { padding: .55rem 0; border-top: 1px solid rgba(246,243,236,.18); font-size: .95rem; color: #DCE6E8; }
.chip { display: inline-block; padding: .16rem .7rem; border-radius: 999px; font-size: .78rem; font-weight: 700; letter-spacing: .02em; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 1rem 0 1.4rem; }
.kpi { background: #FFFFFF; border: 1px solid #DDD6C8; border-radius: 16px; padding: 1rem 1.2rem; }
.kpi .n { font-family: Georgia, serif; font-size: 2.3rem; line-height: 1.05; color: #1B2A2F; }
.kpi .l { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #5E6B6F; font-weight: 600; }
.kpi.hot .n { color: #B23A2E; }
.panel { background: #FFFFFF; border: 1px solid #DDD6C8; border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 1rem; }
.panel h4 { margin: 0 0 .6rem; font-size: .74rem; text-transform: uppercase; letter-spacing: .1em; color: #5E6B6F; font-weight: 700; }
.quote { font-family: Georgia, serif; font-size: 1.08rem; line-height: 1.6; color: #1B2A2F; }
.notice { border-radius: 14px; padding: .8rem 1rem; margin: .6rem 0; font-size: .92rem; }
.notice.alert { background: #FBF0D5; color: #6B4A0E; } .notice.danger { background: #F6DAD5; color: #7E2519; }
.notice.good { background: #DCEBDD; color: #2F5B3A; }
.meter { height: 8px; border-radius: 8px; background: #E7E2D5; overflow: hidden; margin: .35rem 0 .2rem; }
.meter > div { height: 100%; border-radius: 8px; background: #0F4C5C; }
.steps { display: flex; align-items: center; gap: 0; margin: .6rem 0 .4rem; }
.step { display: flex; align-items: center; gap: .5rem; font-size: .88rem; font-weight: 600; color: #8A9497; }
.step .d { width: 22px; height: 22px; border-radius: 50%; border: 2px solid #CFC7B6; background: #fff; }
.step.on { color: #0F4C5C; } .step.on .d { background: #0F4C5C; border-color: #0F4C5C; }
.bar { height: 2px; width: 46px; background: #CFC7B6; margin: 0 .6rem; } .bar.on { background: #0F4C5C; }
</style>
"""


STAFF_CSS = """<style>
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] { background: #1F2A33 !important; border-color: #1F2A33 !important; }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background: #121A21 !important; }
.stTabs [aria-selected="true"] { color: #1F2A33; } .stTabs [data-baseweb="tab-highlight"] { background-color: #1F2A33; }
.meter > div { background: #1F2A33; }
</style>"""


def apply(staff=False):
    """Call at the top of every page. Staff pages use slate accents; citizen pages use teal."""
    st.markdown(CSS + (STAFF_CSS if staff else ""), unsafe_allow_html=True)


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


def brand_panel(kind, headline, points):
    li = "".join(f"<li>{escape(p)}</li>" for p in points)
    st.markdown(f'<div class="brand {kind}"><div><div class="mark">arzi<i>flow</i></div><h2>{escape(headline)}</h2></div>'
                f'<ul>{li}</ul></div>', unsafe_allow_html=True)


def header(kicker, title, sub=""):
    st.markdown(f'<div class="kicker">{escape(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    if sub:
        st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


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
