import html
import traceback

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from pipeline import run_research_pipeline
from tools import fmt_big, fmt_num, fmt_pct

from rag.document_manager import (
    ingest_pdf,
    list_documents,
    delete_document,
)
from rag.qa import answer_document_question


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="FinSight AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# CONSTANTS
# ============================================================================

PAGE_STOCK = "📈 Stock research"
PAGE_DOCS = "📄 Document research"

DOC_UPLOAD = "Upload"
DOC_LIBRARY = "Library"
DOC_ASK = "Ask questions"

STEPS = [
    ("Market", "Pulls prices and key ratios", "market", "📈"),
    ("News", "Headlines, sentiment, top article", "news", "📰"),
    ("Write", "Drafts the analyst note", "writer", "✍️"),
    ("Review", "Fact-checks it against the data", "critic", "🧐"),
]

EXAMPLES = ["Apple", "Reliance Industries", "NVIDIA"]

SUGGESTED_QUESTIONS = [
    "Summarise the key highlights",
    "What are the main risks mentioned?",
    "What were the major sources of revenue?",
    "What is management's outlook?",
]


# ============================================================================
# SESSION STATE
# ============================================================================

st.session_state.setdefault("theme", "dark")
st.session_state.setdefault("result", None)
st.session_state.setdefault("topic", "")
st.session_state.setdefault("history", [])
st.session_state.setdefault("topic_input", "")
st.session_state.setdefault("page", PAGE_STOCK)
st.session_state.setdefault("doc_view", DOC_UPLOAD)
st.session_state.setdefault("uploader_version", 0)
st.session_state.setdefault("flash", None)
st.session_state.setdefault("qa_last", None)
st.session_state.setdefault("doc_question", "")


def toggle_theme():
    st.session_state.theme = (
        "light" if st.session_state.theme == "dark" else "dark"
    )


def set_state(key, value):
    st.session_state[key] = value


def ask_suggested(question_text):
    st.session_state.doc_question = question_text
    st.session_state.run_suggested = True


# ============================================================================
# STYLING
# ============================================================================

THEMES = {
    "dark": """
:root {
  --bg: #07141A; --side: #0A1C24; --card: #0E242E; --card2: #0B1D26; --line: #1F3B47;
  --ink: #E8F5F3; --muted: #8FB0B5; --on: #06141A; --error: #FB7185;
  --c1: #2DD4BF; --c2: #38BDF8; --c3: #FB923C; --c4: #FACC15;
  --good: #34D399; --bad: #FB7185;
  --glow1: rgba(45,212,191,.18); --glow2: rgba(56,189,248,.12);
  --btn: linear-gradient(90deg, #0F766E, #0369A1);
}
""",
    "light": """
:root {
  --bg: #F2FAF8; --side: #E3F3F0; --card: #FFFFFF; --card2: #EAF6F3; --line: #C9E3DE;
  --ink: #0C2A30; --muted: #476A70; --on: #FFFFFF; --error: #E11D48;
  --c1: #0D9488; --c2: #0369A1; --c3: #EA580C; --c4: #B45309;
  --good: #15803D; --bad: #E11D48;
  --glow1: rgba(13,148,136,.14); --glow2: rgba(3,105,161,.10);
  --btn: linear-gradient(90deg, #0F766E, #0369A1);
}
""",
}


SHARED_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=DM+Sans:wght@400;500;700&display=swap');

.stApp {
  font-family: 'DM Sans', sans-serif; color: var(--ink);
  background:
    radial-gradient(900px 420px at 12% -8%, var(--glow1), transparent 60%),
    radial-gradient(760px 420px at 95% 0%, var(--glow2), transparent 60%),
    var(--bg);
}

.stApp p, .stApp li, .stApp label, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"] { color: var(--ink); }

[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
header[data-testid="stHeader"] { background: transparent; }

[data-testid="stToolbar"] *, [data-testid="stStatusWidget"] *,
[data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] * {
  color: var(--ink) !important;
}

[data-testid="stAppDeployButton"], .stDeployButton, #MainMenu, footer {
  display: none !important;
}

.block-container {
  max-width: 1180px;
  padding-top: 1.6rem;
  padding-bottom: 4rem;
}

hr { border-color: var(--line) !important; }

/* ---------- Header and navigation ---------- */

.brand {
  display: flex;
  align-items: center;
  gap: .7rem;
  font-family: 'Fraunces', serif;
  font-weight: 700;
  font-size: 1.35rem;
  color: var(--ink);
  line-height: 1.1;
}

.logo {
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  border-radius: 12px;
  background: var(--btn);
  font-size: 1.2rem;
  box-shadow: 0 10px 24px -12px var(--c2);
}

.brand small {
  display: block;
  font-family: 'DM Sans', sans-serif;
  font-weight: 500;
  font-size: .78rem;
  color: var(--muted);
  margin-top: 2px;
}

.hero-title {
  font-family: 'Fraunces', serif;
  font-weight: 700;
  font-size: 3.1rem;
  line-height: 1.08;
  letter-spacing: -0.02em;
  margin: 2.2rem 0 .8rem 0;
  max-width: 44rem;
  background: linear-gradient(90deg, var(--c2), var(--c1));
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  color: transparent;
}

.hero-title.compact {
  font-size: 1.9rem;
  margin: 1.6rem 0 .9rem 0;
}

.hero-sub {
  font-size: 1.08rem;
  color: var(--muted);
  max-width: 40rem;
  margin: 0 0 1.6rem 0;
  line-height: 1.55;
}

.try-label {
  color: var(--muted);
  font-size: .88rem;
  padding-top: .5rem;
}

/* ---------- Inputs ---------- */

[data-testid="stForm"] {
  border: none !important;
  padding: 0 !important;
  background: transparent !important;
}

[data-baseweb="input"],
[data-testid="stTextInputRootElement"] {
  background: var(--card) !important;
  border: 1.5px solid var(--line) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
  min-height: 3.5rem;
}

[data-baseweb="input"]:focus-within,
[data-testid="stTextInputRootElement"]:focus-within {
  border-color: var(--c2) !important;
  box-shadow: 0 0 0 4px color-mix(in srgb, var(--c2) 24%, transparent) !important;
}

[data-baseweb="base-input"] {
  background: transparent !important;
  border: none !important;
}

.stTextInput input {
  background: transparent !important;
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  font-size: 1.08rem !important;
  padding: 1rem 1.15rem !important;
}

.stTextInput input::placeholder {
  color: var(--muted) !important;
  -webkit-text-fill-color: var(--muted) !important;
  opacity: .8;
}

[data-testid="InputInstructions"] { display: none !important; }

[data-baseweb="select"] > div {
  background: var(--card) !important;
  border: 1.5px solid var(--line) !important;
  border-radius: 12px !important;
}

[data-baseweb="select"] * { color: var(--ink) !important; }
[data-baseweb="select"] svg { fill: var(--muted) !important; }

[data-baseweb="popover"] [data-baseweb="menu"],
[data-baseweb="popover"] ul {
  background: var(--card) !important;
}

[data-baseweb="popover"] li {
  color: var(--ink) !important;
  background: transparent !important;
}

[data-baseweb="popover"] li:hover { background: var(--card2) !important; }

[data-testid="stFileUploaderDropzone"] {
  background: var(--card2);
  border: 2px dashed var(--line);
  border-radius: 16px;
}

[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderFileName"] { color: var(--ink) !important; }

[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--muted) !important; }

/* ---------- Buttons ---------- */

.stApp button p { color: inherit !important; }

.stApp [data-testid="stBaseButton-primary"],
.stApp [data-testid="stBaseButton-secondary"] {
  min-height: 3rem;
}

[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stBaseButton-primary"] {
  background: var(--btn) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 12px !important;
  padding: .65rem 1.4rem !important;
  font-weight: 700 !important;
  box-shadow: 0 8px 24px -12px var(--c2);
}

[data-testid="stBaseButton-primaryFormSubmit"] { min-height: 3.5rem; }

[data-testid="stBaseButton-primaryFormSubmit"]:hover,
[data-testid="stBaseButton-primary"]:hover {
  filter: brightness(1.1);
}

[data-testid="stBaseButton-primary"]:disabled {
  opacity: .45;
  filter: grayscale(.4);
}

[data-testid="stBaseButton-secondary"],
[data-testid="stPopoverButton"] {
  background: var(--card) !important;
  color: var(--ink) !important;
  border: 1.5px solid var(--line) !important;
  border-radius: 999px !important;
  font-size: .9rem !important;
  font-weight: 500 !important;
}

[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stPopoverButton"]:hover {
  border-color: var(--c2) !important;
  color: var(--c2) !important;
}

[data-testid="stPopover"] { width: 100%; }
[data-testid="stPopover"] > div > button, [data-testid="stPopoverButton"] { width: 100%; }

[data-testid="stPopoverBody"] {
  background: var(--card) !important;
  border: 1.5px solid var(--line) !important;
  border-radius: 14px !important;
}

[data-testid="stPopoverBody"] p { color: var(--ink) !important; }

.stDownloadButton button {
  background: var(--btn) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 700 !important;
}

.st-key-suggest_row button {
  border-radius: 14px !important;
  text-align: left;
}

/* ---------- Pipeline stepper ---------- */

.stepper-card {
  background: var(--card);
  border: 1.5px solid var(--line);
  border-radius: 20px;
  padding: 1.5rem 1.6rem 1.3rem 1.6rem;
  margin: 1.6rem 0 1.4rem 0;
  box-shadow: 0 20px 50px -30px var(--glow1);
}

.stepper { display: grid; grid-template-columns: repeat(4, 1fr); }
.step { padding-right: 12px; }
.step-top { display: flex; align-items: center; margin-bottom: .75rem; }

.dot {
  flex: 0 0 46px;
  height: 46px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  font-size: 1.2rem;
  color: var(--c);
  background: color-mix(in srgb, var(--c) 14%, var(--card));
  border: 2px solid color-mix(in srgb, var(--c) 55%, transparent);
}

.line {
  flex: 1;
  height: 3px;
  border-radius: 3px;
  background: var(--line);
  margin: 0 10px;
}

.step.running .dot {
  background: var(--c);
  border-color: var(--c);
  color: var(--on);
  animation: pulse 1.4s ease-out infinite;
}

.step.done .dot {
  background: var(--c);
  border-color: var(--c);
  color: var(--on);
  font-weight: 700;
}

.step.done .line {
  background: linear-gradient(90deg, var(--c), var(--n));
}

.step.error .dot {
  background: var(--error);
  border-color: var(--error);
  color: #fff;
  font-weight: 700;
}

.step-name {
  font-weight: 700;
  font-size: 1.02rem;
  color: var(--ink);
}

.step.pending .step-name { color: var(--muted); }

.step-desc {
  font-size: .85rem;
  color: var(--muted);
  line-height: 1.35;
  margin-top: 2px;
}

.step-time {
  display: inline-block;
  margin-top: 6px;
  font-size: .82rem;
  font-weight: 700;
  color: var(--c);
}

@keyframes pulse {
  0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--c) 55%, transparent); }
  100% { box-shadow: 0 0 0 14px transparent; }
}

@media (prefers-reduced-motion: reduce) {
  .step.running .dot { animation: none; }
}

@media (max-width: 760px) {
  .stepper { grid-template-columns: 1fr; gap: 1.1rem; }
  .line { display: none; }
  .hero-title { font-size: 2.2rem; }
  .brand small { display: none; }
}

/* ---------- Result chips, tabs ---------- */

.chip {
  display: inline-flex;
  align-items: center;
  gap: .45rem;
  padding: .3rem .8rem;
  margin: 0 .4rem .5rem 0;
  border-radius: 999px;
  font-size: .82rem;
  font-weight: 500;
  color: var(--ink);
  border: 1.5px solid color-mix(in srgb, var(--c) 45%, transparent);
  background: color-mix(in srgb, var(--c) 12%, transparent);
}

.chip i {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--c);
}

.stTabs [data-baseweb="tab-list"] {
  gap: .4rem;
  border-bottom: 1.5px solid var(--line);
  background: transparent;
}

.stTabs [data-baseweb="tab"] {
  height: 46px;
  padding: 0 1rem;
  background: transparent;
}

.stTabs [data-baseweb="tab"] p {
  color: var(--muted) !important;
  font-weight: 500;
}

.stTabs [aria-selected="true"] p {
  color: var(--c2) !important;
  font-weight: 700;
}

.stTabs [data-baseweb="tab-highlight"] {
  background: linear-gradient(90deg, var(--c2), var(--c1)) !important;
  height: 3px;
}

.stTabs [data-baseweb="tab-border"] { display: none; }

.stTabs [data-baseweb="tab-panel"] {
  background: var(--card);
  border: 1.5px solid var(--line);
  border-radius: 16px;
  padding: 1.4rem 1.8rem;
  margin-top: 1rem;
  box-shadow: 0 20px 50px -34px var(--glow1);
}

.st-key-note_body [data-testid="stMarkdownContainer"] {
  font-family: 'Fraunces', serif;
  line-height: 1.75;
  font-size: 1.05rem;
  max-width: 52rem;
}

.stTabs [data-baseweb="tab-panel"] h1,
.stTabs [data-baseweb="tab-panel"] h2,
.stTabs [data-baseweb="tab-panel"] h3 {
  font-family: 'Fraunces', serif;
  letter-spacing: -0.01em;
}

.stTabs [data-baseweb="tab-panel"] a { color: var(--c2) !important; }

.stTabs [data-baseweb="tab-panel"] code {
  background: var(--card2);
  color: var(--c3);
  padding: .1rem .35rem;
  border-radius: 6px;
}

.stTabs [data-baseweb="tab-panel"] th { background: var(--card2); }

.stTabs [data-baseweb="tab-panel"] th,
.stTabs [data-baseweb="tab-panel"] td {
  border-color: var(--line) !important;
}

/* ---------- Alerts, expanders, code blocks ---------- */

[data-testid="stAlert"] {
  background: var(--card) !important;
  border: 1.5px solid var(--line);
  border-radius: 12px;
}

[data-testid="stAlert"] * { color: var(--ink) !important; }

[data-testid="stExpander"] details {
  background: var(--card);
  border: 1.5px solid var(--line);
  border-radius: 12px;
}

[data-testid="stExpander"] summary * { color: var(--ink) !important; }

[data-testid="stCode"], [data-testid="stCode"] pre {
  background: var(--card2) !important;
}

[data-testid="stCode"] * { color: var(--ink) !important; }

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {
  background: var(--side);
  border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] .side-title {
  font-family: 'Fraunces', serif;
  font-size: 1.3rem;
  font-weight: 700;
  color: var(--ink);
  margin-bottom: .2rem;
}

[data-testid="stSidebar"] .side-sub {
  color: var(--muted);
  font-size: .9rem;
  margin-bottom: 1.2rem;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  border-radius: 12px !important;
  justify-content: flex-start;
  text-align: left;
}

/* ---------- Cards, tags, empty states ---------- */

[class*="st-key-card_"] {
  background: var(--card);
  border: 1.5px solid var(--line);
  border-radius: 16px;
  padding: 1.2rem 1.4rem;
}

.section-title {
  font-family: 'Fraunces', serif;
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--ink);
  margin: 1.4rem 0 .2rem 0;
}

.section-sub {
  color: var(--muted);
  font-size: .95rem;
  margin-bottom: 1rem;
  max-width: 40rem;
}

.tag {
  display: inline-flex;
  align-items: center;
  padding: .16rem .6rem;
  margin: 0 .35rem .35rem 0;
  border-radius: 999px;
  font-size: .76rem;
  font-weight: 600;
  color: var(--ink);
  background: color-mix(in srgb, var(--c, var(--c2)) 14%, transparent);
  border: 1px solid color-mix(in srgb, var(--c, var(--c2)) 40%, transparent);
}

.doc-title {
  font-weight: 700;
  font-size: 1.05rem;
  color: var(--ink);
  margin-bottom: .45rem;
  word-break: break-word;
}

.doc-meta {
  color: var(--muted);
  font-size: .82rem;
}

.empty-state {
  text-align: center;
  padding: 2.4rem 1rem;
  border: 2px dashed var(--line);
  border-radius: 18px;
  background: var(--card);
  margin: .6rem 0 1rem 0;
}

.empty-state .big { font-size: 2.2rem; }

.empty-state .t {
  font-family: 'Fraunces', serif;
  font-weight: 700;
  font-size: 1.2rem;
  margin: .4rem 0 .2rem 0;
  color: var(--ink);
}

.empty-state .s { color: var(--muted); font-size: .95rem; }

.answer-meta {
  color: var(--muted);
  font-size: .85rem;
  margin-bottom: .6rem;
}

.answer-meta b { color: var(--ink); }

.footer-note {
  color: var(--muted);
  font-size: .82rem;
  text-align: center;
  margin-top: 1rem;
}
"""


EXTRA_CSS = """
.co-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: .7rem;
  margin: 1.6rem 0 .2rem 0;
}

.co-name {
  font-family: 'Fraunces', serif;
  font-size: 1.9rem;
  font-weight: 700;
  color: var(--ink);
}

.badge {
  padding: .2rem .65rem;
  border-radius: 999px;
  font-size: .85rem;
  font-weight: 700;
  color: #fff;
  background: var(--btn);
}

.co-sub {
  color: var(--muted);
  font-size: .9rem;
  margin-bottom: 1rem;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: .8rem;
  margin: 1rem 0 1.2rem 0;
}

.kpi {
  background: var(--card);
  border: 1.5px solid var(--line);
  border-radius: 14px;
  padding: .9rem 1rem;
}

.kpi-label {
  font-size: .78rem;
  color: var(--muted);
  font-weight: 500;
}

.kpi-value {
  font-family: 'Fraunces', serif;
  font-size: 1.4rem;
  font-weight: 600;
  color: var(--ink);
  margin: .15rem 0;
}

.kpi-sub {
  font-size: .8rem;
  color: var(--muted);
  font-weight: 500;
}

.kpi-sub.up { color: var(--good); }
.kpi-sub.down { color: var(--bad); }

.sent-head {
  font-family: 'Fraunces', serif;
  font-size: 1.2rem;
  font-weight: 700;
  margin: 1.2rem 0 .2rem 0;
  color: var(--ink);
}

.gauge {
  position: relative;
  height: 10px;
  border-radius: 99px;
  margin: 1rem 0 .3rem 0;
  background: linear-gradient(90deg, #F43F5E, #FBBF24, #22C55E);
}

.gauge i {
  position: absolute;
  top: -5px;
  width: 5px;
  height: 20px;
  border-radius: 3px;
  background: var(--ink);
  transform: translateX(-50%);
}

.gauge-labels {
  display: flex;
  justify-content: space-between;
  font-size: .78rem;
  color: var(--muted);
}

.mood {
  font-weight: 700;
  font-size: 1.05rem;
  color: var(--ink);
}

.news-row {
  display: flex;
  align-items: baseline;
  gap: .6rem;
  padding: .6rem 0;
  border-bottom: 1px solid var(--line);
}

.news-row a {
  flex: 1;
  text-decoration: none;
}

.news-date {
  font-size: .78rem;
  color: var(--muted);
  white-space: nowrap;
}

.sdot {
  flex: 0 0 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--muted);
}

.sdot.positive { background: var(--good); }
.sdot.negative { background: var(--bad); }
.sdot.neutral { background: var(--c4); }
"""


st.markdown(
    "<style>"
    + THEMES[st.session_state.theme]
    + SHARED_CSS
    + EXTRA_CSS
    + "</style>",
    unsafe_allow_html=True,
)


# ============================================================================
# SMALL HELPERS
# ============================================================================

def esc(x) -> str:
    return html.escape(str(x))


def tag(text, color="var(--c2)") -> str:
    return f'<span class="tag" style="--c:{color}">{esc(text)}</span>'


def empty_state(icon, title, subtitle) -> None:
    st.markdown(
        f'<div class="empty-state"><div class="big">{icon}</div>'
        f'<div class="t">{esc(title)}</div>'
        f'<div class="s">{esc(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def nav_pills(options, state_key, prefix, spacer=0) -> None:
    """Row of buttons that behave like tabs but keep their state across reruns."""
    weights = [1] * len(options) + ([spacer] if spacer else [])
    cols = st.columns(weights)

    for i, (col, option) in enumerate(zip(cols, options)):
        active = st.session_state[state_key] == option

        col.button(
            option,
            key=f"{prefix}_{i}",
            type="primary" if active else "secondary",
            width="stretch",
            on_click=set_state,
            args=(state_key, option),
        )


# ============================================================================
# STOCK RESEARCH HELPERS
# ============================================================================

def render_stepper(states, timings):
    items = []

    for i, (name, desc, key, emoji) in enumerate(STEPS):
        state = states[i]

        icon = (
            "✓" if state == "done"
            else "!" if state == "error"
            else emoji
        )

        timing = (
            f'<span class="step-time">{timings[key]:.1f}s</span>'
            if state == "done" and key in timings
            else ""
        )

        line = (
            '<div class="line"></div>'
            if i < len(STEPS) - 1
            else ""
        )

        nxt = min(i + 2, 4)

        items.append(
            f'<div class="step {state}" '
            f'style="--c:var(--c{i + 1});--n:var(--c{nxt})">'
            f'<div class="step-top">'
            f'<div class="dot">{icon}</div>{line}</div>'
            f'<div class="step-name">{name}</div>'
            f'<div class="step-desc">{desc}</div>{timing}</div>'
        )

    return (
        f'<div class="stepper-card">'
        f'<div class="stepper">{"".join(items)}</div>'
        f'</div>'
    )


def run_with_progress(query: str, stepper_ph) -> dict:
    keys = [step[2] for step in STEPS]
    states = ["pending"] * len(STEPS)
    timings = {}

    def show():
        stepper_ph.markdown(
            render_stepper(states, timings),
            unsafe_allow_html=True
        )

    def on_step(key, status, seconds=None):
        states[keys.index(key)] = status

        if seconds is not None:
            timings[key] = seconds

        show()

    show()

    return run_research_pipeline(query, on_step=on_step)


def kpi(label, value, sub="", cls=""):
    return (
        f'<div class="kpi">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub {cls}">{sub}</div>'
        f'</div>'
    )


def kpi_grid(m):
    cur = esc(m["currency"])
    chg = m["change_pct"] or 0

    high = m["high_52w"] or 0
    low = m["low_52w"] or 0
    price = m["price"] or 0

    span = (high - low) or 1
    pos = (price - low) / span * 100

    rsi = m["rsi"]

    rsi_tag = (
        "n/a" if rsi is None
        else "Overbought" if rsi > 70
        else "Oversold" if rsi < 30
        else "Neutral"
    )

    ret = m["ret_1y"]
    ret_up = (ret or 0) >= 0

    cards = [
        kpi(
            "Last close",
            f"{fmt_num(m['price'])} {cur}",
            f"{'▲' if chg >= 0 else '▼'} {fmt_pct(chg, 2, True)} today",
            "up" if chg >= 0 else "down"
        ),
        kpi("Market cap", fmt_big(m["market_cap"]), cur),
        kpi(
            "P/E (trailing)",
            fmt_num(m["pe"]),
            f"Forward {fmt_num(m['forward_pe'])}"
        ),
        kpi(
            "52-week range",
            f"{fmt_num(m['low_52w'], 0)} to {fmt_num(m['high_52w'], 0)}",
            f"{pos:.0f}% of range"
        ),
        kpi(
            "1-year return",
            fmt_pct(ret, 1, True),
            "",
            "up" if ret_up else "down"
        ),
        kpi("RSI (14)", fmt_num(rsi, 0), rsi_tag),
    ]

    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def price_chart(m, theme):
    history = m["history"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03
    )

    fig.add_trace(
        go.Candlestick(
            x=history.index,
            open=history["Open"],
            high=history["High"],
            low=history["Low"],
            close=history["Close"],
            name="Price",
            increasing_line_color="#22C55E",
            decreasing_line_color="#F43F5E"
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history["MA50"],
            name="50-day avg",
            line=dict(color="#FACC15", width=1.6)
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history["MA200"],
            name="200-day avg",
            line=dict(color="#38BDF8", width=1.6)
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Bar(
            x=history.index,
            y=history["Volume"],
            name="Volume",
            marker_color="rgba(45,212,191,.45)",
            showlegend=False
        ),
        row=2,
        col=1
    )

    fig.update_xaxes(
        rangebreaks=[dict(bounds=["sat", "mon"])]
    )

    fig.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=540,
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.04, x=0),
        hovermode="x unified",
        font=dict(family="DM Sans, sans-serif"),
    )

    return fig


def sentiment_block(headlines, score):
    pct = (score + 1) / 2 * 100

    mood = (
        "Positive" if score > 0.2
        else "Negative" if score < -0.2
        else "Mixed"
    )

    rows = "".join(
        f'<div class="news-row">'
        f'<span class="sdot {esc(h.get("sentiment", "neutral"))}"></span>'
        f'<a href="{esc(h["url"])}" target="_blank">'
        f'{esc(h["title"])}</a>'
        f'<span class="news-date">{esc(h["date"])}</span>'
        f'</div>'
        for h in headlines
    )

    return (
        f'<div class="sent-head">News sentiment</div>'
        f'<div class="mood">{mood}</div>'
        f'<div class="gauge"><i style="left:{pct:.0f}%"></i></div>'
        f'<div class="gauge-labels">'
        f'<span>Bearish</span><span>Bullish</span></div>'
        f'<div style="margin-top:1rem">'
        f'{rows or "No recent headlines found."}</div>'
    )


def render_results(result) -> None:
    market = result["market"]
    timings = result.get("timings", {})

    chips = "".join(
        f'<span class="chip" style="--c:var(--c{i + 1})">'
        f'<i></i>{name} {timings[key]:.1f}s</span>'
        for i, (name, _desc, key, _emoji) in enumerate(STEPS)
        if key in timings
    )

    chips += (
        f'<span class="chip" style="--c:var(--muted)">'
        f'<i></i>Total {sum(timings.values()):.0f}s</span>'
    )

    st.markdown(
        f'<div class="co-head">'
        f'<span class="co-name">{esc(market["name"])}</span>'
        f'<span class="badge">{esc(market["ticker"])}</span></div>'
        f'<div class="co-sub">'
        f'{esc(market["sector"])} · {esc(market["industry"])} · '
        f'prices as of {esc(market["as_of"])}</div>'
        + kpi_grid(market)
        + chips,
        unsafe_allow_html=True,
    )

    tab_over, tab_note, tab_check, tab_src = st.tabs(
        ["Overview", "Analyst note", "Fact-check", "News and sources"]
    )

    with tab_over:

        st.plotly_chart(
            price_chart(market, st.session_state.theme),
            width="stretch",
            config=dict(displaylogo=False),
        )

        st.markdown(
            sentiment_block(
                result["headlines"],
                result["sentiment_score"]
            ),
            unsafe_allow_html=True
        )

    with tab_note:

        with st.container(key="note_body"):
            st.markdown(result["report"])

        st.download_button(
            "Download note (.md)",
            data=result["report"],
            file_name=f"{market['ticker']}_research_note.md",
            mime="text/markdown",
            on_click="ignore",
        )

    with tab_check:
        st.markdown(result["feedback"])

    with tab_src:

        st.markdown(result["news_text"])

        with st.expander("Article text the analyst read"):
            st.text(result["article"])


# ============================================================================
# SIDEBAR: RESEARCH HISTORY
# ============================================================================

with st.sidebar:
    st.markdown(
        '<div class="side-title">Past analyses</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="side-sub">Kept until you close the tab.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        for i, (past_topic, past_result) in enumerate(
            reversed(st.session_state.history)
        ):

            if st.button(
                f"🕘 {past_topic}",
                key=f"hist_{i}",
                width="stretch",
            ):

                st.session_state.topic = past_topic
                st.session_state.topic_input = past_topic
                st.session_state.result = past_result
                st.session_state.page = PAGE_STOCK

                st.rerun()

        if st.button("Clear history", key="clear_hist", width="stretch"):

            st.session_state.history = []
            st.session_state.result = None

            st.rerun()

    else:
        st.caption("Nothing here yet. Analyse a company and it will be listed here.")


# ============================================================================
# MAIN HEADER AND NAVIGATION
# ============================================================================

head_left, head_mid, head_right = st.columns(
    [2.4, 3, 1.1],
    vertical_alignment="center",
)

with head_left:
    st.markdown(
        '<div class="brand"><span class="logo">📊</span>'
        '<span>FinSight AI<small>Research, fact-checked by AI agents</small></span>'
        '</div>',
        unsafe_allow_html=True
    )

with head_mid:
    nav_pills([PAGE_STOCK, PAGE_DOCS], "page", "nav")

with head_right:
    st.button(
        "☀️ Light" if st.session_state.theme == "dark" else "🌙 Dark",
        key="theme_btn",
        on_click=toggle_theme,
        width="stretch",
    )

st.divider()


# ============================================================================
# PAGE: STOCK RESEARCH
# ============================================================================

def page_stock() -> None:

    if st.session_state.result:
        st.markdown(
            '<div class="hero-title compact">Analyse another company</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="hero-title">Which company should we analyse?</div>'
            '<div class="hero-sub">'
            'Live market data, news sentiment, an analyst note and a '
            'fact-check, built by four agents. Enter a company name or a '
            'ticker such as AAPL or RELIANCE.NS.</div>',
            unsafe_allow_html=True,
        )

    form_box = st.container()
    chips_box = st.container()
    stepper_ph = st.empty()
    results_box = st.container()

    # Example companies (run before the form so a click can fill the input)

    example_clicked = None

    with chips_box:
        cols = st.columns(
            [1.3] + [1.5] * len(EXAMPLES) + [2],
            vertical_alignment="center",
        )

        with cols[0]:
            st.markdown(
                '<div class="try-label">Try an example:</div>',
                unsafe_allow_html=True
            )

        for col, example in zip(cols[1:], EXAMPLES):

            if col.button(example, key=f"ex_{example}", width="stretch"):
                st.session_state.topic_input = example
                example_clicked = example

    # Search form

    with form_box:
        with st.form("research_form", border=False):

            field_col, button_col = st.columns(
                [5, 1.3],
                vertical_alignment="center",
            )

            with field_col:
                topic_input = st.text_input(
                    "Company or ticker",
                    key="topic_input",
                    placeholder="e.g. Tesla, AAPL or RELIANCE.NS",
                    label_visibility="collapsed",
                )

            with button_col:
                submitted = st.form_submit_button(
                    "Analyse",
                    type="primary",
                    width="stretch",
                )

    # Run or restore

    query = None

    if example_clicked:
        query = example_clicked

    elif submitted:
        query = topic_input.strip()

        if not query:
            st.warning("Enter a company name or ticker to start.")

    if query:

        st.session_state.topic = query
        st.session_state.result = None

        try:

            result = run_with_progress(query, stepper_ph)

            st.session_state.result = result
            st.session_state.history.append((query, result))

        except Exception as error:

            st.error(
                f"The analysis stopped at the highlighted step: {error}"
            )

            with st.expander("Error details"):
                st.code(traceback.format_exc())

    elif st.session_state.result:

        stepper_ph.markdown(
            render_stepper(
                ["done"] * 4,
                st.session_state.result.get("timings", {})
            ),
            unsafe_allow_html=True
        )

    else:

        stepper_ph.markdown(
            render_stepper(["pending"] * 4, {}),
            unsafe_allow_html=True
        )

    # Results

    if st.session_state.result:
        with results_box:
            render_results(st.session_state.result)


# ============================================================================
# PAGE: DOCUMENT RESEARCH
# ============================================================================

def view_upload() -> None:

    with st.container(key="card_upload"):

        st.markdown(
            '<div class="section-title" style="margin-top:0">'
            'Upload financial documents</div>'
            '<div class="section-sub">Add annual reports, quarterly reports, '
            'financial statements or research papers. Text-based PDFs only; '
            'scanned files need OCR first.</div>',
            unsafe_allow_html=True,
        )

        col_type, col_period = st.columns(2)

        with col_type:
            document_type = st.selectbox(
                "Document type",
                options=[
                    "Annual Report",
                    "Quarterly Report",
                    "Financial Statement",
                    "Research Paper",
                    "Other",
                ],
                key="document_type",
            )

        with col_period:
            reporting_period = st.text_input(
                "Reporting period (optional)",
                placeholder="e.g. FY2025 or Q2 2026",
                key="reporting_period",
            )

        uploaded_pdfs = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"document_uploader_{st.session_state.uploader_version}",
            help="You can select several PDFs at once.",
        )

        if uploaded_pdfs:

            st.markdown(
                "".join(
                    tag(f"📄 {pdf.name} ({pdf.size / 1024:.0f} KB)", "var(--c1)")
                    for pdf in uploaded_pdfs
                ),
                unsafe_allow_html=True,
            )

        process_clicked = st.button(
            f"Index {len(uploaded_pdfs)} document(s)"
            if uploaded_pdfs else "Index documents",
            type="primary",
            key="process_documents_button",
            disabled=not uploaded_pdfs,
        )

    if not process_clicked:
        return

    successful_uploads = 0
    failed_uploads = 0

    for uploaded_pdf in uploaded_pdfs:

        try:

            with st.status(
                f"Indexing {uploaded_pdf.name}...",
                expanded=True
            ) as status:

                st.write(
                    "Extracting text, splitting it into chunks, creating "
                    "embeddings and saving everything to PostgreSQL."
                )

                outcome = ingest_pdf(
                    filename=uploaded_pdf.name,
                    pdf_bytes=uploaded_pdf.getvalue(),
                    document_type=document_type,
                    reporting_period=reporting_period.strip() or None,
                )

                status.update(
                    label=f"{uploaded_pdf.name} indexed",
                    state="complete",
                    expanded=False,
                )

            document_id = outcome.get("document_id")
            pages = outcome.get("pages")
            chunks = outcome.get("chunks")
            is_duplicate = bool(
                outcome.get("duplicate")
                or outcome.get("created") is False
            )

            if is_duplicate:
                details = []
                if pages is not None:
                    details.append(f"{pages} pages")
                if chunks is not None:
                    details.append(f"{chunks} chunks")
                detail_text = f" ({', '.join(details)})" if details else ""
                st.info(
                    f"**{uploaded_pdf.name}** is already in your library"
                    f"{detail_text}. Document ID: {document_id}."
                )
            else:
                details = []
                if pages is not None:
                    details.append(f"{pages} pages")
                if chunks is not None:
                    details.append(f"{chunks} chunks")
                detail_text = f": {', '.join(details)}" if details else ""
                st.success(
                    f"**{uploaded_pdf.name}** indexed{detail_text} "
                    f"(document ID {document_id})."
                )

            successful_uploads += 1

        except Exception as error:

            failed_uploads += 1

            st.error(
                f"Could not index {uploaded_pdf.name}: {error}"
            )

            with st.expander(f"Error details: {uploaded_pdf.name}"):
                st.code(traceback.format_exc())

    if successful_uploads and not failed_uploads:

        st.session_state.flash = (
            f"{successful_uploads} document(s) indexed. "
            "You can now ask questions about them."
        )
        st.session_state.uploader_version += 1
        st.session_state.doc_view = DOC_LIBRARY

        st.rerun()

    elif successful_uploads:
        st.info(
            f"{successful_uploads} file(s) were indexed and are in your "
            "library. Fix the errors above and upload the rest again."
        )


def view_library(documents) -> None:

    st.markdown(
        '<div class="section-title" style="margin-top:.4rem">'
        'Your document library</div>',
        unsafe_allow_html=True,
    )

    if not documents:
        empty_state(
            "📂",
            "No documents yet",
            "Upload a PDF to start asking questions about it.",
        )

        st.button(
            "Upload a document",
            type="primary",
            key="empty_upload_btn",
            on_click=set_state,
            args=("doc_view", DOC_UPLOAD),
        )
        return

    search = ""

    if len(documents) > 3:
        search = st.text_input(
            "Search library",
            placeholder="Search by file name or company",
            key="library_search",
            label_visibility="collapsed",
        ).strip().lower()

    def matches(document) -> bool:
        if not search:
            return True

        haystack = " ".join(
            str(document.get(k, ""))
            for k in ("filename", "company_name", "company_ticker", "document_type")
        ).lower()

        return search in haystack

    shown = [d for d in documents if matches(d)]

    st.caption(f"Showing {len(shown)} of {len(documents)} document(s).")

    if not shown:
        st.info("No documents match your search.")

    for document in shown:

        doc_id = document.get("id")

        with st.container(key=f"card_doc_{doc_id}"):

            left, right = st.columns([5, 1.4], vertical_alignment="center")

            with left:

                tags = []

                if document.get("document_type"):
                    tags.append(tag(document["document_type"], "var(--c2)"))

                if document.get("company_name") or document.get("company_ticker"):
                    label = document.get("company_name") or "Company"
                    if document.get("company_ticker"):
                        label += f" ({document['company_ticker']})"
                    tags.append(tag(label, "var(--c1)"))
                elif document.get("company_id"):
                    tags.append(tag(f"Company ID {document['company_id']}", "var(--c1)"))

                if document.get("reporting_period"):
                    tags.append(tag(document["reporting_period"], "var(--c4)"))

                tags.append(
                    tag(
                        f"{document.get('pages', 'N/A')} pages",
                        "var(--muted)"
                    )
                )
                tags.append(
                    tag(
                        f"{document.get('chunks', 'N/A')} chunks",
                        "var(--muted)"
                    )
                )

                meta = [f"ID {doc_id}"]

                if document.get("file_size_bytes") is not None:
                    size_mb = document["file_size_bytes"] / (1024 * 1024)
                    meta.append(f"{size_mb:.2f} MB")

                if document.get("created_at"):
                    meta.append(f"uploaded {document['created_at']}")

                st.markdown(
                    f'<div class="doc-title">📄 '
                    f'{esc(document.get("filename", "Untitled document"))}</div>'
                    f'<div>{"".join(tags)}</div>'
                    f'<div class="doc-meta">{esc(", ".join(meta))}</div>',
                    unsafe_allow_html=True,
                )

            with right:

                if document.get("file_exists", True):
                    st.markdown(tag("Available", "var(--good)"), unsafe_allow_html=True)
                else:
                    st.markdown(tag("File missing", "var(--c4)"), unsafe_allow_html=True)

                if document.get("storage_status"):
                    st.caption(document["storage_status"])

                with st.popover("🗑️ Delete"):

                    st.write(
                        "Delete this document and all of its indexed chunks? "
                        "This can't be undone."
                    )

                    if st.button(
                        "Yes, delete it",
                        key=f"confirm_delete_{doc_id}",
                        type="primary",
                    ):

                        try:

                            delete_document(doc_id)

                            st.session_state.pop("selected_document", None)

                            last = st.session_state.qa_last
                            if last and last.get("doc_id") == doc_id:
                                st.session_state.qa_last = None

                            st.session_state.flash = "Document deleted."

                            st.rerun()

                        except Exception as error:

                            st.error(f"Could not delete document: {error}")

                            with st.expander("Error details"):
                                st.code(traceback.format_exc())


def view_ask(documents) -> None:

    st.markdown(
        '<div class="section-title" style="margin-top:.4rem">'
        'Ask questions about a document</div>'
        '<div class="section-sub">Answers come only from the document you '
        'pick, with the supporting passages listed underneath.</div>',
        unsafe_allow_html=True,
    )

    if not documents:
        empty_state(
            "💬",
            "Nothing to ask yet",
            "Index a document first, then come back to ask questions.",
        )

        st.button(
            "Upload a document",
            type="primary",
            key="ask_empty_upload_btn",
            on_click=set_state,
            args=("doc_view", DOC_UPLOAD),
        )
        return

    doc_ids = [d["id"] for d in documents]
    doc_lookup = {d["id"]: d for d in documents}

    if st.session_state.get("selected_document") not in doc_ids:
        st.session_state.pop("selected_document", None)

    selected_id = st.selectbox(
        "Document",
        options=doc_ids,
        format_func=lambda doc_id: (
            f"{doc_lookup[doc_id].get('filename', 'Untitled document')} "
            f"({doc_lookup[doc_id].get('chunks', 0)} chunks)"
        ),
        key="selected_document",
    )

    selected_document = doc_lookup[selected_id]

    with st.expander("Advanced settings"):
        top_k = st.slider(
            "Passages to retrieve",
            min_value=3,
            max_value=10,
            value=5,
            key="top_k",
            help="More passages give broader context but can add noise.",
        )

    st.markdown(
        '<div class="doc-meta" style="margin:.6rem 0 .3rem 0">'
        'Not sure where to start? Try one of these.</div>',
        unsafe_allow_html=True,
    )

    with st.container(key="suggest_row"):
        suggestion_cols = st.columns(len(SUGGESTED_QUESTIONS))

        for i, (col, text) in enumerate(zip(suggestion_cols, SUGGESTED_QUESTIONS)):
            col.button(
                text,
                key=f"suggest_{i}",
                width="stretch",
                on_click=ask_suggested,
                args=(text,),
            )

    with st.form("document_question_form", border=False):

        field_col, button_col = st.columns(
            [5, 1.6],
            vertical_alignment="center",
        )

        with field_col:
            question = st.text_input(
                "Ask your question",
                key="doc_question",
                placeholder="e.g. What were the major sources of revenue in 2025?",
                label_visibility="collapsed",
            )

        with button_col:
            ask_clicked = st.form_submit_button(
                "Ask FinSight",
                type="primary",
                width="stretch",
            )

    suggested_run = st.session_state.pop("run_suggested", False)

    if ask_clicked or suggested_run:

        if not question.strip():

            st.warning("Type a question first.")

        else:

            try:

                with st.spinner(
                    "Searching the document and writing your answer..."
                ):

                    qa_result = answer_document_question(
                        question=question.strip(),
                        document_id=selected_id,
                        top_k=top_k,
                    )

                st.session_state.qa_last = {
                    "question": question.strip(),
                    "doc_id": selected_id,
                    "doc_name": selected_document.get("filename", "Uploaded document"),
                    "result": qa_result,
                }

            except Exception as error:

                st.error(f"Question answering failed: {error}")

                with st.expander("Error details"):
                    st.code(traceback.format_exc())

    last = st.session_state.qa_last

    if last:

        qa_result = last["result"]

        st.markdown(
            '<div class="section-title">Answer</div>',
            unsafe_allow_html=True,
        )

        with st.container(key="card_answer"):

            st.markdown(
                f'<div class="answer-meta"><b>Q:</b> {esc(last["question"])}'
                f' (from {esc(last["doc_name"])})</div>',
                unsafe_allow_html=True,
            )

            st.markdown(qa_result["answer"])

        st.markdown(
            '<div class="section-title" style="font-size:1.2rem">'
            'Supporting passages</div>',
            unsafe_allow_html=True,
        )

        if qa_result.get("sources"):

            for index, source in enumerate(qa_result["sources"], start=1):

                filename = source.get("filename", last["doc_name"])
                page_number = source.get("page_number", "Unknown")
                similarity = source.get("similarity")

                with st.expander(
                    f"Source {index}: {filename}, page {page_number}"
                ):

                    st.write(source["content"])

                    if similarity is not None:
                        st.caption(f"Similarity ranking score: {similarity}")

        else:
            st.info("No supporting passages were retrieved.")


def page_documents() -> None:

    flash = st.session_state.pop("flash", None)

    if flash:
        st.success(flash)

    st.markdown(
        '<div class="hero-title compact">Document research</div>'
        '<div class="hero-sub" style="margin-bottom:1rem">'
        'Upload reports from any company, index them once, then ask questions in plain '
        'English. Every answer is grounded in the document you select.</div>',
        unsafe_allow_html=True,
    )

    try:
        documents = list_documents()
    except Exception as error:
        documents = []
        st.error(f"Could not load documents from PostgreSQL: {error}")
        with st.expander("Error details"):
            st.code(traceback.format_exc())

    total_chunks = 0
    for document in documents:
        try:
            total_chunks += int(document.get("chunks") or 0)
        except (TypeError, ValueError):
            pass

    st.markdown(
        '<div class="kpi-grid">'
        + kpi("Documents", str(len(documents)), "in your library")
        + kpi("Indexed chunks", f"{total_chunks:,}", "searchable passages")
        + '</div>',
        unsafe_allow_html=True,
    )

    nav_pills(
        [DOC_UPLOAD, DOC_LIBRARY, DOC_ASK],
        "doc_view",
        "docnav",
        spacer=2,
    )

    st.write("")

    view = st.session_state.doc_view

    if view == DOC_UPLOAD:
        view_upload()
    elif view == DOC_LIBRARY:
        view_library(documents)
    else:
        view_ask(documents)


# ============================================================================
# ROUTER
# ============================================================================

if st.session_state.page == PAGE_STOCK:
    page_stock()
else:
    page_documents()


# ============================================================================
# FOOTER
# ============================================================================

st.divider()

st.markdown(
    '<div class="footer-note">'
    'FinSight AI is an educational research platform. Financial analysis is '
    'not investment advice, and market data may be delayed.</div>',
    unsafe_allow_html=True,
)