"""
app.py: AI Inventory & Replenishment Planner (Streamlit)

Left panel : inventory dashboard (KPIs, charts, table, product drill-down)
Right panel: Stock Pilot (AI inventory agent chat)

Files this app uses:
    inventory_model.py   - SMA / MAE / EOQ / ROP calculations (the embedded models)
    agent.py             - Gemini tool-calling agent + offline fallback
    knowledge.py         - document search (RAG) over the guide and uploaded documents
    data/products.csv    - 18 H&M products, with simulated current stock
    data/daily_sales.csv - one year of real H&M daily unit sales
    images/<id>.jpg      - product photo thumbnails

Run locally:   streamlit run app.py
"""

import base64
import importlib
import os
from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

import agent as agent_module
import inventory_model as model
import knowledge

# Streamlit Cloud reloads app.py after a deploy but can keep older copies of
# the helper modules in memory, which breaks the app. Reload them if stale.
if getattr(model, "MODEL_VERSION", None) != getattr(agent_module, "MODEL_VERSION", None) \
        or not hasattr(model, "ALLOWED_SMA_WINDOWS") \
        or not hasattr(agent_module.InventoryTools, "search_documents"):
    model = importlib.reload(model)
    knowledge = importlib.reload(knowledge)
    agent_module = importlib.reload(agent_module)

DEFAULT_MODEL = agent_module.DEFAULT_MODEL
GeminiAgent = agent_module.GeminiAgent
InventoryTools = agent_module.InventoryTools
OfflineAssistant = agent_module.OfflineAssistant
verify_numbers = agent_module.verify_numbers
transcribe_audio = agent_module.transcribe_audio

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Inventory Replenishment Planner",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================================
# 2. CLEAN WHITE DESIGN
# ==========================================================

# Colors come from .streamlit/config.toml (light theme, red accent).
# This CSS adds a minimal fashion-retail look: square edges, thin black
# lines, uppercase letter-spaced labels and generous white space.
# (H&M-inspired style only: no H&M logo or trademarked artwork is used.)
st.markdown("""
<style>
    /* Fonts: Playfair Display (elegant serif) for the main title,
       Montserrat (bold, modern retail style) for section headings,
       DM Sans (clean modern sans) for everything else. */
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Montserrat:wght@600;700;800&family=Syne:wght@700;800&family=Space+Grotesk:wght@600;700&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700&display=swap');
    html, body, .stApp, .stMarkdown, .stCaption, p, li, label, input, textarea, button,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-baseweb="tab"] {
        font-family: 'DM Sans', 'Helvetica Neue', Arial, sans-serif !important;
    }
    h1, h2, h3 {
        font-family: 'Montserrat', 'Helvetica Neue', Arial, sans-serif !important;
        font-weight: 800; letter-spacing: 0.02em; color: #111;
    }
    .block-container { max-width: 1800px; padding-top: 3.2rem;
                       padding-left: 2rem; padding-right: 2rem; }
    h2 { font-size: 1.45rem; text-transform: uppercase; letter-spacing: 0.06em; }

    /* Panel headings: each side has its own typeface */
    h2.panel-title { font-size: 2.1rem; line-height: 1.15; margin: 0.4rem 0 0.8rem 0;
                     text-transform: uppercase; color: #111; }
    h2.dash-title { font-family: 'Syne', 'Helvetica Neue', Arial, sans-serif !important;
                    font-weight: 800; letter-spacing: 0.03em; }
    h2.dash-title { text-shadow: 3px 3px 0 #c4c4c4; }  /* layered look: black type, light gray shadow */
    /* Stock Pilot mascot: a little knitted muffler in a pilot cap running back and forth, with snow */
    .assist-row { display: flex; align-items: center; gap: 14px; }
    .assist-row h2 { margin-bottom: 0.4rem !important; }
    .pilot-track { position: relative; width: 150px; height: 52px; flex: none; }
    .pilot { position: absolute; left: 0; bottom: 0; width: 44px; height: 50px;
             animation: pilot-run 5s linear infinite; }
    .pilot-body { animation: pilot-bob .3s ease-in-out infinite alternate; }
    .pilot .leg-a { animation: pilot-leg .3s ease-in-out infinite alternate; transform-origin: 18px 40px; }
    .pilot .leg-b { animation: pilot-leg .3s ease-in-out infinite alternate-reverse; transform-origin: 26px 40px; }
    .pilot .scarf { animation: pilot-scarf .3s ease-in-out infinite alternate; transform-origin: 14px 19px; }
    .pilot { overflow: visible; }
    .snow { position: absolute; top: -6px; width: 5px; height: 5px; border-radius: 50%; background: #b9c3cc;
            animation: pilot-snow 3.2s linear infinite; }
    .snow.s1 { left: 12px; } .snow.s2 { left: 52px; animation-delay: -1.1s; width: 4px; height: 4px; }
    .snow.s3 { left: 92px; animation-delay: -2.2s; } .snow.s4 { left: 134px; animation-delay: -0.6s; width: 4px; height: 4px; }
    @keyframes pilot-snow { 0% { transform: translate(0, 0); opacity: 0; } 15% { opacity: 1; }
        100% { transform: translate(6px, 56px); opacity: 0; } }
    @keyframes pilot-run { 0% { transform: translateX(0) scaleX(1); } 48% { transform: translateX(104px) scaleX(1); }
        50% { transform: translateX(104px) scaleX(-1); } 98% { transform: translateX(0) scaleX(-1); }
        100% { transform: translateX(0) scaleX(1); } }
    @keyframes pilot-bob { from { transform: translateY(0); } to { transform: translateY(-3px); } }
    @keyframes pilot-leg { from { transform: rotate(-25deg); } to { transform: rotate(25deg); } }
    @keyframes pilot-scarf { from { transform: rotate(-8deg); } to { transform: rotate(10deg); } }
    @media (prefers-reduced-motion: reduce) { .pilot, .pilot *, .snow { animation: none !important; } }
    h2.assist-title { font-family: 'Space Grotesk', 'Helvetica Neue', Arial, sans-serif !important;
                      font-weight: 700; letter-spacing: 0.01em; }

    /* Stock Pilot chat panel */
    .advisor-sub { color: #333; margin: -0.5rem 0 0.6rem 0; font-size: 0.95rem; }
    .st-key-advisor_chat { background: #faf9f6; border: 1px solid #111 !important;
                           border-radius: 0 !important; }
    [data-testid="stChatMessage"] { background: transparent; border: none; padding: 6px 2px;
                                    gap: 10px; border-radius: 0; }
    [data-testid="stChatMessageContent"] { background: #fff; border: 1px solid #e5e5e5;
                                           padding: 10px 14px; min-width: 0; overflow-wrap: anywhere; }
    /* Wide answers (tables) scroll inside their own bubble, never the whole chat. */
    .st-key-advisor_chat { overflow-x: hidden !important; }
.settings-changed { font-size: 0.95rem; color: #2b2b29; margin: 0.25rem 0 0.75rem; }   /* one scroll: the chat box only */
    [data-testid="stChatMessageContent"] table { display: block; max-width: 100%; overflow-x: auto;
                                                 font-size: 0.85rem; }
    [data-testid="stChatMessageContent"] th, [data-testid="stChatMessageContent"] td {
        padding: 4px 8px; overflow-wrap: normal; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
        [data-testid="stChatMessageContent"] { background: #111; border-color: #111;
                                               flex: 0 1 auto; max-width: 85%; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
        [data-testid="stChatMessageContent"] p { color: #fff; }
    [data-testid="stChatMessageAvatarAssistant"] { background: #111 !important; color: #fff !important;
                                                   border-radius: 0 !important; }
    [data-testid="stChatMessageAvatarUser"] { background: #d0021b !important; color: #fff !important;
                                              border-radius: 0 !important; }
    [class*="st-key-suggest_"] button, [class*="st-key-suggest_"] button p {
        text-transform: none !important; letter-spacing: 0 !important;
        font-weight: 500 !important; font-size: 0.85rem !important; }
    .try-label { font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
                 color: #333; margin: 0.6rem 0 0.2rem 0; }
    .stFormSubmitButton button[kind="primaryFormSubmit"] { background: #111; color: #fff; border-color: #111; }
    .stFormSubmitButton button[kind="primaryFormSubmit"]:hover { background: #d0021b; border-color: #d0021b; }

    /* Changed from default: two small lists */
    .chg-card { font-family: 'DM Sans', 'Helvetica Neue', Arial, sans-serif; display: grid;
                grid-template-columns: 1fr 1fr; gap: 0; border: 1px solid #111;
                background: #faf9f6; margin: 14px 0 6px 0; }
    .chg-col { padding: 12px 16px; }
    .chg-col + .chg-col { border-left: 1px solid #d6d6d2; }
    .chg-head { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase; color: #333;
                font-weight: 700; margin: 0 0 6px 0; }
    .chg-row { display: grid; grid-template-columns: 1fr auto auto auto; gap: 8px; align-items: baseline;
               padding: 5px 0; border-top: 1px solid #e8e8e4; font-size: 0.9rem; }
    .chg-name { color: #111; }
    .chg-old { color: #444; text-align: right; }
    .chg-arrow { color: #555; }
    .chg-new { color: #d0021b; font-weight: 700; text-align: right; min-width: 4.5em; }

    /* Darker gray text, so it shows on projectors */
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    .stCaption, .stCaption p { color: #3a3a38 !important; opacity: 1 !important; }
    [data-testid="stCaptionContainer"] { opacity: 1 !important; }
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small { color: #3a3a38 !important; }

    /* Compare scenarios table */
    .scn-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin: 8px 0 4px 0;
                 font-family: 'DM Sans', 'Helvetica Neue', Arial, sans-serif; background: #fff; }
    .scn-table th { text-align: left; font-weight: 600; color: #333; background: #f6f6f4;
                    border-bottom: 1px solid #111; padding: 8px 10px; }
    .scn-table td { border-bottom: 1px solid #e5e5e1; padding: 8px 10px; vertical-align: top; }
    .scn-table th:nth-child(n+3), .scn-table td:nth-child(n+3) { text-align: right; }
    .scn-table td.best { color: #d0021b; font-weight: 700; }
    .scn-key { font-size: 0.82rem; color: #2b2b29; margin: 2px 0; }
    .best-chip { color: #d0021b; font-weight: 700; }

    /* Use your own store's data */
    .files-title { font-size: 1.05rem; font-weight: 700; margin: 0; }
    .faq-title { margin-top: 1.2rem; }
    .files-step { font-size: 0.92rem; margin: 10px 0 6px 0; display: flex; gap: 10px; align-items: center; }
    .files-step span { background: #d0021b; color: #fff; font-weight: 700; width: 24px; height: 24px;
                       flex: 0 0 24px; display: inline-flex; align-items: center; justify-content: center;
                       font-size: 0.8rem; }
    .files-card { border: 1px solid #111; border-left: 4px solid #d0021b; background: #faf9f6;
                  padding: 12px 16px; margin: 14px 0 8px 0; }
    .files-head { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
                  color: #333; margin: 0 0 6px 0; font-weight: 700; }
    .files-row { font-size: 0.88rem; margin: 2px 0; color: #111; }
    [data-testid="stFileUploaderDropzone"] { border: 2px dashed #111 !important; border-radius: 0 !important;
                                             background: #faf9f6 !important; }
    .stFormSubmitButton button[kind="primaryFormSubmit"] p { color: #fff; }

    /* Number check under each answer */
    .verify { font-size: 0.78rem; padding: 3px 8px; margin: 4px 0 2px 0; display: inline-block;
              border: 1px solid; line-height: 1.4; }
    .verify-ok { color: #1d6b3a; background: #e7f6ec; border-color: #1d6b3a; }
    .verify-warn { color: #8a5a00; background: #fff4e0; border-color: #8a5a00; }

    /* Header band */
    .hero { background: #111; color: #fff; padding: 22px 28px; margin-bottom: 18px;
            border-bottom: 4px solid #d0021b; }
    .hero .eyebrow { font-size: 0.72rem; letter-spacing: 0.22em; text-transform: uppercase;
                     color: #bbb; margin: 0 0 6px 0; }
    .hero h1 { font-family: 'Playfair Display', Georgia, serif !important; color: #fff !important; font-size: 2.4rem; margin: 0; padding: 0;
               text-transform: none; font-weight: 700; letter-spacing: 0.01em; }
    .hero p { color: #ddd; margin: 6px 0 0 0; font-size: 0.92rem; }

    /* Metric cards: flat, square, thin border */
    [data-testid="stMetric"] {
        background: #fff; border: 1px solid #111; border-radius: 0; padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] p { color: #333; text-transform: uppercase;
                                      letter-spacing: 0.08em; font-size: 0.72rem; }
    [data-testid="stMetricValue"] { font-weight: 700; }

    /* Tabs: uppercase, letter-spaced */
    button[data-baseweb="tab"] p { text-transform: uppercase; letter-spacing: 0.08em;
                                   font-size: 0.8rem; font-weight: 600; }

    /* Form controls and buttons: square edges */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius: 0; }
    .stButton button, .stDownloadButton button, .stFormSubmitButton button {
        background: #fff; color: #111; border: 1px solid #111; border-radius: 0;
        text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.78rem; font-weight: 600;
    }
    .stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
        background: #111; color: #fff; border-color: #111;
    }

    /* Product cards (reorder strip) */
    .pcard { border: 1px solid #e5e5e5; background: #fff; padding: 8px; height: 100%; }
    .pcard img { width: 100%; aspect-ratio: 2 / 3; object-fit: cover; background: #f6f6f4; }
    .pcard .pname { font-weight: 600; font-size: 0.85rem; margin-top: 6px; line-height: 1.2; }
    .pcard .ptype { color: #333; font-size: 0.75rem; }
    .pcard .porder { color: #d0021b; font-weight: 700; font-size: 0.85rem; margin-top: 4px; }
    .pcard .pcover { color: #444; font-size: 0.75rem; }
    /* Stock runway: how long stock lasts (black) vs. the delivery lead time (tick).
       The red part is the gap: days with no stock before a new order arrives. */
    .runway { position: relative; height: 8px; background: #ecebe7; margin: 6px 0 3px 0; }
    .runway .rw-fill { position: absolute; left: 0; top: 0; bottom: 0; background: #111; }
    .runway .rw-gap { position: absolute; top: 0; bottom: 0; background: #d0021b; }
    .runway .rw-lead { position: absolute; top: -3px; bottom: -3px; width: 2px; background: #52514e; }
    .pcard .prisk { color: #d0021b; font-size: 0.72rem; font-weight: 600; }
    .pcard .psafe { color: #52514e; font-size: 0.72rem; }
    .scenario-note { font-size: 0.85rem; color: #2b2b29; margin: -0.2rem 0 0.6rem 0; }

    /* Chat messages */
    [data-testid="stChatMessage"] { background: #fff; border: 1px solid #e5e5e5;
                                    border-radius: 0; padding: 12px; }

    /* Mode badge in the chat header */
    .mode-badge { display: inline-block; padding: 3px 10px; border-radius: 0;
                  font-size: 0.75rem; font-weight: 600; letter-spacing: 0.04em; }
    .mode-llm { background: #e7f6ec; color: #1d6b3a; border: 1px solid #1d6b3a; }
    .mode-offline { background: #fff4e0; color: #8a5a00; border: 1px solid #8a5a00; }

    hr { border-color: #e5e5e5; }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. LOAD DATA AND SET UP SESSION STATE
# ==========================================================

@st.cache_data
def load_data(version):
    """Products + forecasts (SMA and MAE for every window) and daily sales.
    `version` is only here so a new deploy never reuses an old cache."""
    return model.load_base_data(), model.load_sales()


@st.cache_data
def photo_uri(product_id):
    """Product photo as a data URI, so tables and chat can show it."""
    try:
        with open(model.image_path(product_id), "rb") as f:
            return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
    except OSError:
        return None


try:
    base_df, sales_df = load_data(model.MODEL_VERSION)
except Exception as error:
    st.error("Unable to load inventory data.")
    st.code(str(error))
    st.stop()

# Example upload files (also in data/example_upload/), offered for download.
def _read_example(name):
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "data", "example_upload", name), "rb") as f:
            return f.read()
    except OSError:
        return b""


SAMPLE_SALES_CSV = _read_example("example_sales.csv")
SAMPLE_STOCK_CSV = _read_example("example_stock.csv")

# The user may replace the H&M sample with their own sales (Settings tab).
custom = st.session_state.get("custom_data")
if custom and custom.get("version") != model.MODEL_VERSION:
    custom = st.session_state.custom_data = None   # uploaded under an older app version
USING_SAMPLE = not custom
if custom:
    base_df, sales_df = custom["base"], custom["sales"]
    DATA_NOTE = (f"The user uploaded their own data ({custom['label']}): "
                 f"{len(base_df)} products, daily sales from {sales_df.index.min():%Y-%m-%d} "
                 f"to {sales_df.index.max():%Y-%m-%d}. " + custom["stock_note"])
else:
    DATA_NOTE = None
# Documents Stock Pilot can search (RAG): the built-in guide plus the user's uploads.
USER_DOCS = st.session_state.setdefault("user_docs", {})      # {file name: text}
_kb_key = (tuple(USER_DOCS), USING_SAMPLE, os.path.getmtime(knowledge.GUIDE_PATH))
if st.session_state.get("kb_key") != _kb_key:
    st.session_state.kb = knowledge.build_knowledge_base(USER_DOCS, include_sample_sections=USING_SAMPLE)
    st.session_state.kb_key = _kb_key
KNOWLEDGE = st.session_state.kb
ID_LABEL = "H&M article ID" if USING_SAMPLE else "Product ID"
N_PRODUCTS = len(base_df)

# Current model inputs. Shared by the dashboard and the chatbot.
# Reset them if they come from an older version of the app.
if not isinstance(st.session_state.get("assumptions"), model.Assumptions):
    st.session_state.assumptions = model.DEFAULT_ASSUMPTIONS

if USING_SAMPLE:
    _who = ("for 18 H&M products, from basics like the *Brit Baby Tee* "
            "to the *Pluto RW slacks*")
else:
    _who = (f"for your {N_PRODUCTS} uploaded products, such as "
            f"*{base_df['Name'].iloc[0]}*")
GREETING = (
    f"Hello! I'm Stock Pilot, your AI inventory agent {_who}. I can tell "
    "you which products to reorder, how many units to order, why, and what "
    "happens if demand, lead time, costs or the forecast window change.\n\n"
    "For what-if questions I'll ask you for the new value (for example "
    "*demand +20%* or *lead time 14 days*). What would you like to know?"
)
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]
# Keep the greeting current if the app was updated while this chat was open.
if (st.session_state.messages and st.session_state.messages[0]["role"] == "assistant"
        and st.session_state.messages[0]["content"] != GREETING
        and st.session_state.messages[0]["content"].startswith("Hello! I'm")):
    st.session_state.messages[0] = {"role": "assistant", "content": GREETING}


def get_secret(name):
    """Read a setting from Streamlit secrets, then environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass  # no secrets.toml file, which is normal when running locally
    return os.environ.get(name)


API_KEY = get_secret("GEMINI_API_KEY")
MODEL_NAME = get_secret("GEMINI_MODEL") or DEFAULT_MODEL
AI_ENABLED = bool(API_KEY)

# Recalculate the plan for the current assumptions.
assumptions = st.session_state.assumptions
plan = model.calculate_plan(base_df, assumptions)

# ==========================================================
# 3b. CHARTS (Altair, built into Streamlit)
# ==========================================================
# Status colors are reserved for status only: red = Reorder, green = OK.
# Every chart also has a legend or label, so meaning never relies on color alone.

STATUS_COLORS = alt.Scale(domain=["Reorder", "Sufficient Stock"],
                          range=["#d03b3b", "#0ca30c"])
INK = "#52514e"        # neutral dark gray for reference marks (ROP, lead time)
ORDER_BLUE = "#111111"  # single-series color for order quantities (black, retail style)
GRID = "#e1e0d9"


def _style(chart, height):
    """Shared look: light gray grid, readable labels, no chart border."""
    return (chart.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domainColor="#c3c2b7",
                            labelColor="#202b43", titleColor="#52514e",
                            labelFontSize=12, titleFontSize=12, labelLimit=260)
            .configure_legend(orient="top", title=None, labelFontSize=12))


def stock_vs_rop_chart(data):
    """Horizontal bars = current stock (colored by status); dark tick = ROP.
    A bar that ends at or before its tick needs reordering."""
    base = alt.Chart(data).encode(
        y=alt.Y("Name:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
        tooltip=[
            alt.Tooltip("Name", title="Product"), alt.Tooltip("Product_ID", title=ID_LABEL),
            alt.Tooltip("Current_Stock", title="Current stock"),
            alt.Tooltip("ROP", title="Reorder point"),
            alt.Tooltip("Status"),
            alt.Tooltip("Order_Quantity", title="Order now"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=alt.X("Current_Stock:Q", title="Units"),
        color=alt.Color("Status:N", scale=STATUS_COLORS),
    )
    rop_tick = base.mark_tick(color=INK, thickness=3, size=18).encode(x="ROP:Q")
    return _style(bars + rop_tick, height=max(160, 24 * len(data)))


def days_of_cover_chart(data, lead_time):
    """How many days current stock lasts at forecast demand, compared with
    the supplier lead time (dashed line). Bars left of the line run out
    before a new order could arrive."""
    covered = data.dropna(subset=["Days_of_Cover"]).sort_values("Days_of_Cover")
    base = alt.Chart(covered).encode(
        y=alt.Y("Name:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)))
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=alt.X("Days_of_Cover:Q", title="Days of stock left at forecast demand"),
        color=alt.Color("Status:N", scale=STATUS_COLORS),
        tooltip=[alt.Tooltip("Name", title="Product"), alt.Tooltip("Product_ID", title=ID_LABEL),
                 alt.Tooltip("Days_of_Cover", title="Days of cover"),
                 alt.Tooltip("Status")],
    )
    line_data = pd.DataFrame({"x": [lead_time],
                              "label": [f"Lead time: {lead_time:g} days"]})
    rule = alt.Chart(line_data).mark_rule(color=INK, strokeDash=[6, 4],
                                          strokeWidth=2).encode(x="x:Q")
    label = alt.Chart(line_data).mark_text(
        align="left", dx=6, dy=-6, color=INK, fontSize=12, fontWeight="bold"
    ).encode(x="x:Q", y=alt.value(0), text="label:N")
    return _style(bars + rule + label, height=max(160, 24 * len(covered)))


def order_quantity_chart(data):
    """Recommended order units, largest first, with the value at each bar end."""
    top = data[data["Order_Quantity"] > 0].nlargest(10, "Order_Quantity")
    # Leave ~15% room past the longest bar so its value label is never cut off.
    x_max = float(top["Order_Quantity"].max() or 1) * 1.15
    base = alt.Chart(top).encode(
        y=alt.Y("Name:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)))
    bars = base.mark_bar(color=ORDER_BLUE, cornerRadiusEnd=4,
                         height={"band": 0.7}).encode(
        x=alt.X("Order_Quantity:Q", title="Units to order (EOQ)",
                scale=alt.Scale(domain=[0, x_max]), axis=alt.Axis(tickCount=6)),
        tooltip=[alt.Tooltip("Name", title="Product"), alt.Tooltip("Product_ID", title=ID_LABEL),
                 alt.Tooltip("Order_Quantity", title="Units to order")],
    )
    values = base.mark_text(align="left", dx=4, color="#202b43", fontSize=12).encode(
        x="Order_Quantity:Q", text=alt.Text("Order_Quantity:Q", format=","))
    return _style(bars + values, height=max(120, 28 * len(top)))


SCENARIOS = {
    # label: (change from the defaults, tooltip)
    "Holiday rush": ({"demand_change_pct": 30}, "Demand 30% higher than the forecast."),
    "Supplier delay": ({"lead_time_days": 14}, "Deliveries take 14 days instead of 7."),
    "Cheaper ordering": ({"ordering_cost": 25}, "Each order costs $25 instead of $50."),
    "Play it safe": ({"service_level": 95}, "Add safety stock for a 95% service level."),
}


def describe_changes(a):
    """Plain-text list of the settings that differ from the defaults."""
    d = model.DEFAULT_ASSUMPTIONS
    fields = [("Ordering cost", d.ordering_cost, a.ordering_cost, "${:g}"),
              ("Holding cost", d.holding_cost, a.holding_cost, "${:g}"),
              ("Lead time", d.lead_time_days, a.lead_time_days, "{:g} days"),
              ("Demand", d.demand_change_pct, a.demand_change_pct, "{:+g}%"),
              ("Service level", d.service_level, a.service_level, "{:g}%"),
              ("Forecast window", d.sma_window, a.sma_window, "{:g} days")]
    out = [f"{name} {fmt.format(new)}" for name, old, new, fmt in fields if old != new]
    if d.forecast_model != a.forecast_model:
        out.append(model.FORECAST_MODEL_NAMES[a.forecast_model])
    return out


def runway_html(days_left, lead_time, units_at_risk):
    """Small bar for a product card: stock runway vs. lead time, plus the
    sales at risk if an order placed today arrives after the lead time."""
    if pd.isna(days_left):
        return '<div class="pcover">No forecast demand</div>'
    scale = max(lead_time * 1.5, float(days_left), 1.0)
    fill = min(days_left, scale) / scale * 100
    lead_pos = lead_time / scale * 100
    gap = max(lead_pos - fill, 0)
    bar = (f'<div class="runway"><div class="rw-fill" style="width:{fill:.1f}%"></div>'
           f'<div class="rw-gap" style="left:{fill:.1f}%;width:{gap:.1f}%"></div>'
           f'<div class="rw-lead" style="left:{lead_pos:.1f}%"></div></div>')
    text = f'<div class="pcover">Runs out in {days_left:g} days</div>'
    if units_at_risk > 0:
        text += (f'<div class="prisk">{lead_time - days_left:.1f} days short · '
                 f'{units_at_risk:,} units of sales at risk</div>')
    else:
        text += '<div class="psafe">Lasts until a new order arrives</div>'
    return bar + text


def cost_curve_chart(curve, eoq, name):
    """EOQ trade-off: ordering cost falls and holding cost rises with order
    size; the total is lowest at the EOQ, where the two meet."""
    long = curve.rename(columns={"Ordering_Cost": "Ordering cost", "Holding_Cost": "Holding cost",
                                 "Total_Cost": "Total cost"}).melt(
        "Order_Size", var_name="Cost", value_name="Dollars")
    colors = alt.Scale(domain=["Total cost", "Ordering cost", "Holding cost"],
                       range=["#111111", "#8a8984", "#8a8984"])
    dashes = alt.Scale(domain=["Total cost", "Ordering cost", "Holding cost"],
                       range=[[1, 0], [6, 4], [2, 3]])
    lines = alt.Chart(long).mark_line(strokeWidth=2.2).encode(
        x=alt.X("Order_Size:Q", title=f"Order size (units) · {name}"),
        y=alt.Y("Dollars:Q", title="Cost per year ($)", axis=alt.Axis(format="$,.0f")),
        color=alt.Color("Cost:N", scale=colors, legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("Cost:N", scale=dashes, legend=None),
        tooltip=[alt.Tooltip("Cost:N"), alt.Tooltip("Order_Size:Q", title="Order size", format=",.0f"),
                 alt.Tooltip("Dollars:Q", title="Cost per year", format="$,.2f")])
    mark =pd.DataFrame({"x": [eoq], "label": [f"EOQ {eoq:,} units"]})
    rule = alt.Chart(mark).mark_rule(color="#d0021b", strokeWidth=2).encode(x="x:Q")
    label = alt.Chart(mark).mark_text(align="left", dx=6, dy=-6, color="#d0021b",
                                      fontSize=12, fontWeight="bold").encode(
        x="x:Q", y=alt.value(0), text="label:N")
    return _style(lines + rule + label, height=280)


def safety_tradeoff_chart(table):
    """Yearly holding cost of the safety stock at each service level."""
    data = table[table["Service_Level"] > 0].copy()
    data["Level"] = data["Service_Level"].map(lambda v: f"{v:g}%")
    base = alt.Chart(data).encode(
        x=alt.X("Level:N", sort=None, title="Chance of not running out during the lead time",
                axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(color="#111111", cornerRadiusEnd=4, size=46).encode(
        y=alt.Y("Extra_Holding_Cost:Q", title="Extra holding cost per year ($)",
                axis=alt.Axis(format="$,.0f"), scale=alt.Scale(domainMax=float(data["Extra_Holding_Cost"].max()) * 1.15)),
        tooltip=[alt.Tooltip("Level:N", title="Service level"),
                 alt.Tooltip("Safety_Stock_Units:Q", title="Safety stock (units)", format=","),
                 alt.Tooltip("Extra_Holding_Cost:Q", title="Extra cost per year", format="$,.2f"),
                 alt.Tooltip("Need_Reorder:Q", title="Products to reorder")])
    values = base.mark_text(dy=-8, color="#202b43", fontSize=12).encode(
        y="Extra_Holding_Cost:Q", text=alt.Text("Extra_Holding_Cost:Q", format="$,.0f"))
    return _style(bars + values, height=260)


def sales_history_chart(daily_sales, window, alpha, uses_ses, days=90):
    """Actual daily units sold (bars) vs. both one-day-ahead forecasts (lines)
    for the last `days` days. The model in use is drawn solid and black; the
    other one dashed and grey, for comparison."""
    y = daily_sales.reset_index(drop=True)
    sma_name = f"{window}-day moving average"
    ses_name = f"Exponential smoothing (alpha {alpha:g})"
    frame = pd.DataFrame({"Date": daily_sales.index, "Actual units sold": daily_sales.values,
                          sma_name: model.sma_backtest(y, window).values,
                          ses_name: model.ses_backtest(y, alpha)}).tail(days)
    long = frame.melt("Date", var_name="Series", value_name="Units")
    used, other = (ses_name, sma_name) if uses_ses else (sma_name, ses_name)
    colors = alt.Scale(domain=["Actual units sold", used, other],
                       range=["#cfcfcb", "#111111", "#8a8984"])
    tips = [alt.Tooltip("Date:T"), alt.Tooltip("Series:N"), alt.Tooltip("Units:Q", format=".1f")]
    bars = alt.Chart(long[long["Series"] == "Actual units sold"]).mark_bar(width={"band": 0.8}).encode(
        x=alt.X("Date:T", title=None), y=alt.Y("Units:Q", title="Units per day"),
        color=alt.Color("Series:N", scale=colors, legend=alt.Legend(orient="top", title=None, labelLimit=0)),
        tooltip=tips)
    other_line = alt.Chart(long[long["Series"] == other]).mark_line(
        strokeWidth=1.8, strokeDash=[5, 4]).encode(
        x="Date:T", y="Units:Q", color=alt.Color("Series:N", scale=colors), tooltip=tips)
    used_line = alt.Chart(long[long["Series"] == used]).mark_line(strokeWidth=2.5).encode(
        x="Date:T", y="Units:Q", color=alt.Color("Series:N", scale=colors), tooltip=tips)
    return _style(bars + other_line + used_line, height=260)

# ==========================================================
# 4. HEADER
# ==========================================================

st.markdown(
    '<div class="hero"><h1>AI Inventory Replenishment Planner</h1></div>',
    unsafe_allow_html=True,
)

dashboard_col, chat_col = st.columns([1.8, 1], gap="large")

# ==========================================================
# 5. LEFT PANEL: DASHBOARD
# ==========================================================

with dashboard_col:

    st.markdown('<h2 class="panel-title dash-title">Inventory Dashboard</h2>', unsafe_allow_html=True)

    # ------------------------------------------------------
    # 5a. FILTERS + KPI CARDS (shared by all tabs)
    # ------------------------------------------------------
    f1, f2 = st.columns(2)
    status_filter = f1.selectbox("Inventory status", ["All", "Reorder", "Sufficient Stock"])
    product_search = f2.text_input("Search product", placeholder="e.g. tee, slacks, socks")

    filtered = plan.copy()
    if status_filter != "All":
        filtered = filtered[filtered["Status"] == status_filter]
    if product_search:
        # Match the product name, its type (e.g. 'socks') or its H&M article ID.
        term = product_search.strip()
        filtered = filtered[
            filtered["Name"].str.contains(term, case=False, regex=False)
            | filtered["Product_Type"].str.contains(term, case=False, regex=False)
            | filtered["Product_ID"].str.contains(term, case=False, regex=False)]

    summary = model.summarize(filtered)
    st.caption(f"Showing {summary['products']} of {len(plan)} products")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Need Reorder", summary["need_reorder"])
    k2.metric("Sufficient Stock", summary["sufficient_stock"])
    k3.metric("Units to Order", f"{summary['recommended_order_units']:,}")
    k4.metric("Annual Cost", f"${summary['total_annual_policy_cost']:,.0f}",
              help="Yearly ordering + holding cost of the EOQ policy for the products shown "
                   "(uses the assumed ordering and holding costs).")

    # A key keeps the open tab across reruns, so Recalculate stays on Settings.
    tab_overview, tab_products, tab_details, tab_settings, tab_data = st.tabs(
        ["Overview", "Products", "Product Details", "Settings", "Your Data"],
        key="main_tabs", on_change="rerun")

    # ------------------------------------------------------
    # 5b. OVERVIEW TAB: charts
    # ------------------------------------------------------
    with tab_overview:
        if filtered.empty:
            st.info("No products match your filters.")
        else:
            # "Reorder now" strip: product photos, most urgent first.
            urgent = model.prioritize(filtered).head(6)
            if not urgent.empty:
                st.markdown("**REORDER NOW** · most urgent first")
                cards = st.columns(6)
                lead = float(assumptions.lead_time_days)
                for col, (_, r) in zip(cards, urgent.iterrows()):
                    img = photo_uri(r["Product_ID"]) or ""
                    col.markdown(
                        f'<div class="pcard"><img src="{img}" alt="{r["Name"]}">'
                        f'<div class="pname">{r["Name"]}</div>'
                        f'<div class="ptype">{r["Product_Type"]} · {r["Colour"]}</div>'
                        f'<div class="porder">Order {int(r["Order_Quantity"]):,}</div>'
                        + runway_html(r["Days_of_Cover"], lead, int(r["Units_At_Risk"]))
                        + '</div>',
                        unsafe_allow_html=True)
                st.caption(f"Bar = days of stock left. Gray tick = a new order arrives "
                           f"({lead:g}-day lead time). Red = days with no stock before it arrives.")
                st.write("")

            view = st.segmented_control(
                "Chart", ["Stock vs. Reorder Point", "Days of Cover", "Recommended Orders"],
                default="Stock vs. Reorder Point", label_visibility="collapsed",
                key="chart_view") or "Stock vs. Reorder Point"

            if view == "Stock vs. Reorder Point":
                st.caption("Bar = current stock · dark tick = reorder point (ROP). "
                           "A bar that ends at or before its tick needs reordering.")
                chart = stock_vs_rop_chart(filtered)
            elif view == "Days of Cover":
                st.caption("How long current stock lasts at forecast demand. Products left "
                           "of the dashed line run out before a new order could arrive. "
                           "Products with zero forecast demand are not shown.")
                chart = days_of_cover_chart(filtered, assumptions.lead_time_days)
            else:
                chart = None
                if (filtered["Order_Quantity"] > 0).any():
                    st.caption("Largest recommended orders (EOQ), up to 10 products.")
                    chart = order_quantity_chart(filtered)
                else:
                    st.info("No products in this selection need an order.")
            if chart is not None:
                st.altair_chart(chart, width="stretch", height=chart.height)

    # ------------------------------------------------------
    # 5c. PRODUCTS TAB: table with photos + download
    # ------------------------------------------------------
    with tab_products:
        # Status shown as a text label, so meaning never depends on color.
        table = filtered.copy()
        table["Status"] = table["Status"].map(
            {"Reorder": "Reorder", "Sufficient Stock": "Sufficient"})
        table["Photo"] = table["Product_ID"].map(photo_uri)
        table_cols = ["Photo", "Name", "Product_Type", "Status", "Current_Stock", "ROP",
                      "Order_Quantity", "EOQ", "Days_of_Cover", "Daily_Demand", "Forecast_Model", "MAE",
                      "Annual_Demand", "Annual_Cost", "Safety_Stock", "Product_ID"]
        st.dataframe(
            table[table_cols],
            width="stretch", hide_index=True, height=560, row_height=56,
            column_config={
                "Photo": st.column_config.ImageColumn("Photo", width="small"),
                "Name": st.column_config.TextColumn("Product"),
                "Product_Type": st.column_config.TextColumn("Type"),
                "Product_ID": st.column_config.TextColumn(ID_LABEL),
                "MAE": st.column_config.NumberColumn(
                    "Forecast MAE", format="%.2f",
                    help="Average forecast error of the moving average, units/day (back-tested over the year)"),
                "Current_Stock": st.column_config.NumberColumn("Stock", help="Units on hand (simulated)"),
                "ROP": st.column_config.NumberColumn("Reorder Point", help="Reorder when stock ≤ this"),
                "Order_Quantity": st.column_config.NumberColumn("Order Now", help="Units to order (EOQ if reordering)"),
                "EOQ": st.column_config.NumberColumn("EOQ", help="Economic order quantity"),
                "Days_of_Cover": st.column_config.NumberColumn("Days of Cover", format="%.1f",
                                                               help="Stock ÷ forecast daily demand"),
                "Daily_Demand": st.column_config.NumberColumn("Daily Demand", format="%.2f"),
                "Forecast_Model": st.column_config.TextColumn("Forecast Model"),
                "Annual_Demand": st.column_config.NumberColumn("Annual Demand", format="%.0f"),
                "Annual_Cost": st.column_config.NumberColumn(
                    "Annual Cost", format="$%.0f",
                    help="Yearly ordering + holding cost when ordering EOQ units each time"),
                "Safety_Stock": st.column_config.NumberColumn("Safety Stock", format="%.1f"),
            },
        )
        download_cols = ["Product_ID", "Name", "Product_Type", "Colour", "Current_Stock", "SMA",
                         "MAE", "Daily_Demand", "Annual_Demand", "EOQ", "Safety_Stock", "ROP",
                         "Days_of_Cover", "Status", "Order_Quantity", "Annual_Cost"]
        st.download_button(
            "Download Inventory Results",
            data=filtered[download_cols].to_csv(index=False).encode("utf-8"),
            file_name="inventory_results_filtered.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------
    # 5d. PRODUCT DETAILS TAB: each calculation step
    # ------------------------------------------------------
    with tab_details:
        names = dict(zip(plan["Product_ID"], plan["Name"]))
        chosen = st.selectbox("Choose a product", plan["Product_ID"].tolist(),
                              format_func=lambda pid: names[pid])
        detail = InventoryTools(base_df, assumptions, DATA_NOTE).get_product_details(chosen)

        pic_col, info_col = st.columns([1, 3])
        with pic_col:
            if os.path.exists(model.image_path(chosen)):
                st.image(model.image_path(chosen), width="stretch")
        with info_col:
            st.markdown(" · ".join(f"**{detail['name']}**" if i == 0 else v for i, v in
                                   enumerate([detail["name"], detail["product_type"], detail["colour"]]) if v))
            if detail["description"]:
                st.caption(detail["description"])
            if USING_SAMPLE:
                st.caption(f"H&M article ID {detail['product_id']}")
            st.markdown(f"**{detail['status']}** · stock {detail['current_stock']} units · "
                        f"{detail['days_of_cover']} days of cover")

        # Full-width row so the numbers are never cut off.
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Forecast (units/day)", f"{detail['daily_demand_forecast']:.2f}")
        d2.metric("Reorder Point", detail["reorder_point"])
        d3.metric("EOQ", detail["eoq"])
        d4.metric("Order Now", detail["recommended_order_units"])

        steps = detail["calculation_steps"]
        cmp = detail["model_comparison_on_holdout"]
        uses_ses = detail["forecast_model"].startswith("Exponential")
        how = (f"exponential smoothing (alpha {cmp['exponential_smoothing_alpha']:g})"
               if uses_ses else f"average of the last {detail['sma_window_days']} days of sales")
        st.markdown(
            f"1. **Forecast:** {how} = "
            f"`{detail['sma_forecast_units_per_day']} units/day`\n"
            f"2. **Annual demand:** `{steps['annual_demand']}`\n"
            f"3. **EOQ:** `{steps['eoq']}`\n"
            f"4. **Reorder point:** `{steps['reorder_point']}`\n"
            f"5. **Decision:** `{steps['decision_rule']}`\n"
            f"6. **Annual cost:** `{steps['annual_cost']}`"
        )

        sma_hold = cmp[f"{detail['sma_window_days']}_day_moving_average_mae"]
        st.markdown(f"**Sales history vs. forecast (last 90 days)**: forecast accuracy "
                    f"(MAE over the year) = **{detail['forecast_mae_units_per_day']:.2f} units/day**")
        st.caption(
            f"Model comparison on the last 4 months (not used to fit either model): "
            f"moving average error {sma_hold:.2f}, exponential smoothing error "
            f"{cmp['exponential_smoothing_mae']:.2f} units/day, so "
            f"**{cmp['more_accurate_model']}** is more accurate for this product. "
            f"Forecast model in use: {detail['forecast_model']}.")
        chart = sales_history_chart(sales_df[chosen], assumptions.sma_window,
                                    cmp["exponential_smoothing_alpha"], uses_ses)
        st.altair_chart(chart, width="stretch", height=chart.height)

    # ------------------------------------------------------
    # 5e. SETTINGS TAB: model inputs (user can revise and rerun)
    # ------------------------------------------------------
    with tab_settings:
        st.caption(
            ("The H&M data has real sales but no costs, lead times or stock levels, "
             "so these are labelled assumptions. " if USING_SAMPLE else
             "Costs and lead time are assumptions you can change. ")
            + "Change them and click **Recalculate**; "
            "every tab and the assistant use the new values."
        )
        # One-click scenarios: each starts from the defaults and changes one input.
        st.markdown("**Quick scenarios**")
        st.markdown('<p class="scenario-note">One click applies a scenario to every tab. '
                    'Reset to defaults goes back.</p>', unsafe_allow_html=True)
        q_cols = st.columns(len(SCENARIOS))
        for q_col, (label, (change, tip)) in zip(q_cols, SCENARIOS.items()):
            if q_col.button(label, help=tip, width="stretch", key=f"scenario_{label}"):
                st.session_state.assumptions = model.validate_assumptions(
                    **{**model.DEFAULT_ASSUMPTIONS.to_dict(), **change})
                st.rerun()

        with st.form("assumptions_form"):
            c1, c2, c3 = st.columns(3)
            ordering_cost = c1.number_input(
                "Ordering cost S ($/order)", value=float(assumptions.ordering_cost), step=5.0)
            holding_cost = c2.number_input(
                "Holding cost H ($/unit/year)", value=float(assumptions.holding_cost), step=0.5)
            lead_time = c3.number_input(
                "Lead time L (days)", value=float(assumptions.lead_time_days), step=1.0)

            c4, c5, c6 = st.columns(3)
            demand_change = c4.number_input(
                "Demand change (%)", value=float(assumptions.demand_change_pct), step=5.0,
                help="Scenario: +20 means every product sells 20% more than the SMA forecast.")
            service_level = c5.selectbox(
                "Safety stock service level",
                model.ALLOWED_SERVICE_LEVELS,
                index=model.ALLOWED_SERVICE_LEVELS.index(assumptions.service_level),
                format_func=lambda v: "None" if v == 0 else f"{v:g}%",
                help="Safety stock = z × 1.25 × MAE × √L",
            )
            sma_window = c6.selectbox(
                "Forecast window (days)",
                model.ALLOWED_SMA_WINDOWS,
                index=model.ALLOWED_SMA_WINDOWS.index(assumptions.sma_window),
                help="How many recent days the moving-average forecast averages.",
            )

            c7, _, _ = st.columns(3)
            forecast_model = c7.selectbox(
                "Forecast model",
                model.ALLOWED_FORECAST_MODELS,
                index=model.ALLOWED_FORECAST_MODELS.index(assumptions.forecast_model),
                format_func=lambda k: model.FORECAST_MODEL_NAMES[k],
                help="Moving average, exponential smoothing, or the more accurate of the two "
                     "for each product (judged on the last 4 months of sales).",
            )

            b1, b2 = st.columns(2)
            recalc = b1.form_submit_button("Recalculate", width="stretch")
            reset = b2.form_submit_button("Reset to defaults", width="stretch")

        if recalc:
            try:
                st.session_state.assumptions = model.validate_assumptions(
                    ordering_cost=ordering_cost, holding_cost=holding_cost,
                    lead_time_days=lead_time, demand_change_pct=demand_change,
                    service_level=service_level, sma_window=sma_window,
                    forecast_model=forecast_model,
                )
                st.rerun()
            except model.InputError as err:
                # Invalid input: explain and keep the previous values.
                st.error(f"Please fix the inputs: {err}")
        if reset:
            st.session_state.assumptions = model.DEFAULT_ASSUMPTIONS
            st.rerun()

        # What the changed settings do, compared with the defaults, in one line.
        # (The totals themselves are in the cards at the top, the list in Overview.)
        all_summary = model.summarize(plan)
        if assumptions != model.DEFAULT_ASSUMPTIONS:
            d = model.DEFAULT_ASSUMPTIONS
            base_summary = model.summarize(model.calculate_plan(base_df, d))
            fields = [
                ("Ordering cost", d.ordering_cost, assumptions.ordering_cost, "${:g}"),
                ("Holding cost", d.holding_cost, assumptions.holding_cost, "${:g}"),
                ("Lead time", d.lead_time_days, assumptions.lead_time_days, "{:g} days"),
                ("Demand change", d.demand_change_pct, assumptions.demand_change_pct, "{:+g}%"),
                ("Safety stock", d.service_level, assumptions.service_level, "{:g}%"),
                ("Forecast window", d.sma_window, assumptions.sma_window, "{:g} days"),
            ]
            if d.forecast_model != assumptions.forecast_model:
                fields.append(("Forecast model", model.FORECAST_MODEL_NAMES[d.forecast_model],
                               model.FORECAST_MODEL_NAMES[assumptions.forecast_model], "{}"))
            def _rows(items):
                return "".join(
                    f'<div class="chg-row"><span class="chg-name">{name}</span>'
                    f'<span class="chg-old">{fmt.format(old)}</span><span class="chg-arrow">→</span>'
                    f'<span class="chg-new">{fmt.format(new)}</span></div>'
                    for name, old, new, fmt in items if old != new or items is results)
            results = [
                ("Products to reorder", base_summary["need_reorder"], all_summary["need_reorder"], "{:,}"),
                ("Units to order", base_summary["recommended_order_units"],
                 all_summary["recommended_order_units"], "{:,}"),
                ("Annual cost", base_summary["total_annual_policy_cost"],
                 all_summary["total_annual_policy_cost"], "${:,.0f}"),
            ]
            st.markdown(
                '<div class="chg-card">'
                '<div class="chg-col"><p class="chg-head">What you changed</p>' + _rows(fields) + '</div>'
                '<div class="chg-col"><p class="chg-head">What it does</p>' + _rows(results) + '</div>'
                '</div>', unsafe_allow_html=True)
            st.caption("The cards at the top and every tab use these settings. "
                       "Click **Reset to defaults** to go back.")

        # Explore: interactive views of the same models.
        st.divider()
        st.markdown("**Explore the models**")
        explore = st.segmented_control(
            "Explore", ["EOQ cost curve", "Safety stock", "Compare scenarios"],
            default="EOQ cost curve", label_visibility="collapsed",
            key="explore_view") or "EOQ cost curve"

        if explore == "EOQ cost curve":
            st.caption("Bigger orders mean fewer orders (ordering cost falls) but more stock on "
                       "the shelf (holding cost rises). The total is lowest where the two meet: "
                       "that order size is the EOQ.")
            with_demand = plan[plan["Annual_Demand"] > 0]
            pick = st.selectbox("Product", with_demand["Name"].tolist(), key="curve_product")
            r = with_demand[with_demand["Name"] == pick].iloc[0]
            curve = model.cost_curve(float(r["Annual_Demand"]), assumptions.ordering_cost,
                                     assumptions.holding_cost)
            chart = cost_curve_chart(curve, int(r["EOQ"]), pick)
            st.altair_chart(chart, width="stretch", height=chart.height)
            c_ord = r["Annual_Demand"] / r["EOQ"] * assumptions.ordering_cost
            c_hold = r["EOQ"] / 2 * assumptions.holding_cost
            st.caption(f"At the EOQ of {int(r['EOQ']):,} units: ordering ${c_ord:,.2f} + holding "
                       f"${c_hold:,.2f} = ${r['Annual_Cost']:,.2f} a year. Change the ordering or "
                       "holding cost above and the curve moves. To compare costs, save each "
                       "setting in **Compare scenarios**.")

        elif explore == "Safety stock":
            st.caption("Safety stock is extra stock for days when sales are higher than the "
                       "forecast. A higher service level means less risk of running out, but "
                       "more stock to pay for.")
            trade = model.safety_stock_tradeoff(base_df, assumptions)
            chart = safety_tradeoff_chart(trade)
            st.altair_chart(chart, width="stretch", height=chart.height)
            st.dataframe(
                trade, hide_index=True, width="stretch",
                column_config={
                    "Service_Level": st.column_config.NumberColumn("Service level (%)", format="%g"),
                    "Safety_Stock_Units": st.column_config.NumberColumn("Safety stock (units)",
                                                                        format="localized"),
                    "Extra_Holding_Cost": st.column_config.NumberColumn("Extra cost per year",
                                                                        format="dollar"),
                    "Need_Reorder": "Products to reorder",
                })
            st.caption("Uses the current lead time and holding cost. To use a service level, "
                       "pick it in the form above and click **Recalculate**. To compare service "
                       "levels, save each one in **Compare scenarios**.")

        else:
            st.markdown("A **scenario** is a snapshot of all the settings and their results. "
                        "Save up to 4 scenarios (A, B, C and D) and compare them in one table.")
            st.markdown(
                '<p class="files-step"><span>1</span>Change the settings: with a Quick scenario, '
                'or in the form above (then click Recalculate).</p>'
                '<p class="files-step"><span>2</span>Click <b>Save this scenario</b>.</p>'
                '<p class="files-step"><span>3</span>Change a setting again and save again.</p>',
                unsafe_allow_html=True)
            st.caption("Settings you can change: ordering cost, holding cost, lead time, demand "
                       "change, safety stock service level, forecast window and forecast model. "
                       "Units to order come from the EOQ, so changing a cost changes them; the "
                       "safety stock columns change with the service level.")
            saved = st.session_state.setdefault("saved_scenarios", [])
            b_save, b_clear = st.columns(2)
            if b_save.button(f"Save this scenario ({len(saved)} of 4 saved)", width="stretch",
                             disabled=len(saved) >= 4):
                safety_units = float(plan["Safety_Stock"].sum())
                saved.append({
                    "Scenario": "ABCD"[len(saved)],
                    "Changed": ", ".join(describe_changes(assumptions)) or "Nothing (default settings)",
                    "Reorder": all_summary["need_reorder"],
                    "Units to order": all_summary["recommended_order_units"],
                    "Annual cost": all_summary["total_annual_policy_cost"],
                    "Safety stock": round(safety_units),
                    "Safety stock cost": round(safety_units * assumptions.holding_cost, 2),
                    "Sales at risk": int(plan["Units_At_Risk"].sum()),
                    "_settings": assumptions,
                })
                st.rerun()
            if b_clear.button("Clear saved scenarios", width="stretch", disabled=not saved):
                saved.clear()
                st.rerun()
            if saved:
                # Total yearly cost = ordering + holding (EOQ) + safety stock holding.
                rows = [{**r, "Total cost": r["Annual cost"] + r.get("Safety stock cost", 0)}
                        for r in saved]
                cheapest = min(r["Total cost"] for r in rows)
                safest = min(r.get("Sales at risk", 0) for r in rows)
                cols = [("Scenario", "{}"), ("Changed", "{}"), ("Reorder", "{:,}"),
                        ("Units to order", "{:,}"), ("Total cost", "${:,.0f}"),
                        ("Safety stock", "{:,}"), ("Sales at risk", "{:,}")]
                head = "".join(f"<th>{c}</th>" for c, _ in cols)
                body = ""
                for r in rows:
                    cells = ""
                    for c, fmt in cols:
                        v = r.get(c, "")
                        txt = fmt.format(v) if v != "" else ""
                        if c == "Changed":
                            txt = "<br>".join(t.strip() for t in str(v).split(","))
                        best = ((c == "Total cost" and r["Total cost"] == cheapest and len(rows) > 1)
                                or (c == "Sales at risk" and v == safest and len(rows) > 1))
                        cells += f'<td class="{"best" if best else ""}">{txt}</td>'
                    body += f"<tr>{cells}</tr>"
                st.markdown(f'<table class="scn-table"><tr>{head}</tr>{body}</table>',
                            unsafe_allow_html=True)
                st.markdown(
                    '<p class="scn-key"><span class="best-chip">Red</span> = the lowest number in '
                    'that column (lowest total cost, fewest sales at risk). It marks each column '
                    'only; it does not pick a winner.</p>', unsafe_allow_html=True)
                st.caption("Total cost = yearly ordering + holding cost of the orders, plus the "
                           "cost of holding the safety stock. Reorder = products to reorder. "
                           "Safety stock and sales at risk are in units. Sales at risk = demand "
                           "before the next delivery that current stock cannot cover.")
                use_cols = st.columns(len(rows))
                for col, r in zip(use_cols, rows):
                    if "_settings" in r and col.button(f"Use {r['Scenario']}", width="stretch",
                                                       key=f"use_scn_{r['Scenario']}",
                                                       help="Apply this scenario's settings to the dashboard"):
                        st.session_state.assumptions = r["_settings"]
                        st.rerun()
                st.markdown(
                    "**How to choose:** there is no single best scenario. It is a trade-off "
                    "between **cost** and **risk**: a cheaper scenario can leave more sales at "
                    "risk, and a safer one costs more.\n\n"
                    "Compare two scenarios and ask: *is the extra cost worth the sales it "
                    "protects?* For example, if B costs \\$2,000 more a year than A but has 200 "
                    "fewer units at risk, B is worth it only if losing those 200 sales would cost "
                    "you more than \\$2,000 (about \\$10 of profit per unit).\n\n"
                    "When you have decided, click **Use** under that scenario: the dashboard "
                    "switches to it, and the Overview tab shows what to order, product by product.")
            else:
                st.info("No saved scenarios yet. Click **Save this scenario** to save the current settings as A.")

    # Your Data tab: use your own store's data. ONE upload for sales, stock and documents.
    with tab_data:
        st.markdown('<p class="files-title">Use your own store\'s data</p>', unsafe_allow_html=True)
        st.caption("The app starts with example data from H&M. To plan for your own store, "
                   "follow these 3 steps.")

        st.markdown('<p class="files-step"><span>1</span>Download the templates and fill them in '
                    'with your store\'s numbers.</p>', unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        t1.download_button("Sales template", SAMPLE_SALES_CSV, "sales_template.csv",
                           "text/csv", width="stretch")
        t2.download_button("Stock template", SAMPLE_STOCK_CSV, "stock_template.csv",
                           "text/csv", width="stretch")

        st.markdown('<p class="files-step"><span>2</span>Upload your files: your sales file, '
                    'your stock file and, if you like, documents such as supplier terms.</p>',
                    unsafe_allow_html=True)
        with st.form("upload_form", border=False, clear_on_submit=True):
            store_files = st.file_uploader(
                "Your files", type=["csv", "zip", *knowledge.ALLOWED_TYPES],
                accept_multiple_files=True, label_visibility="collapsed")
            st.markdown('<p class="files-step"><span>3</span>Load them into the app.</p>',
                        unsafe_allow_html=True)
            use_upload = st.form_submit_button("Load my files", width="stretch", type="primary")

        uploads = []
        if use_upload:
            uploads = [(f.name, f.getvalue()) for f in (store_files or [])]
            if not uploads:
                st.error("Please choose your files in step 2 first.")
        if uploads:
            found = knowledge.sort_store_files(uploads)
            for msg in found["problems"]:
                st.error(msg)
            if found["stock"] is not None and found["sales"] is None:
                st.error("Please upload your sales file together with your stock file.")
            elif not found["problems"]:
                if found["sales"] is not None:
                    sales_name, sales_raw = found["sales"]
                    stock_raw = found["stock"][1] if found["stock"] else None
                    try:
                        new_base, new_sales, notes = model.prepare_uploaded_data(sales_raw, stock_raw)
                    except model.InputError as err:
                        st.error(str(err))
                        found = None
                    except Exception as err:   # unreadable values, wrong encoding, ...
                        st.error(f"Could not read the file: {err}")
                        found = None
                    else:
                        label = (uploads[0][0] if len(uploads) == 1
                                 and uploads[0][0].lower().endswith(".zip") else sales_name)
                        st.session_state.custom_data = {
                            "base": new_base, "sales": new_sales, "notes": notes,
                            "label": label, "version": model.MODEL_VERSION,
                            "stock_note": ("Current stock comes from the user's stock file."
                                           if stock_raw is not None else
                                           "No stock file: stock is estimated as 10 days of "
                                           "recent sales, not real stock."),
                        }
                        st.session_state.assumptions = model.DEFAULT_ASSUMPTIONS
                        st.session_state.pop("messages", None)   # new products, new chat
                if found is not None:
                    if len(USER_DOCS) + len(set(found["documents"]) - set(USER_DOCS)) > knowledge.MAX_DOCUMENTS:
                        st.error(f"You can keep up to {knowledge.MAX_DOCUMENTS} documents. "
                                 "Remove one first.")
                    else:
                        USER_DOCS.update(found["documents"])
                        st.rerun()

        # What the app is using right now, in plain words.
        if USING_SAMPLE:
            sales_line = "Example data from H&M (18 products, 1 year)"
            stock_line = "Example data (made up, because H&M does not publish stock)"
        else:
            sales_line = f"Your file: {custom['label']} ({N_PRODUCTS} products, {len(sales_df)} days)"
            stock_line = ("Your stock file" if "No stock file" not in custom["stock_note"]
                          else "Estimated as 10 days of recent sales (no stock file)")
        docs_line = (", ".join(USER_DOCS) if USER_DOCS else "None yet")
        st.markdown(
            '<div class="files-card"><p class="files-head">The app is using now</p>'
            f'<p class="files-row"><b>Sales:</b> {sales_line}</p>'
            f'<p class="files-row"><b>Stock:</b> {stock_line}</p>'
            f'<p class="files-row"><b>Your documents:</b> {docs_line}</p>'
            '</div>', unsafe_allow_html=True)

        for name in list(USER_DOCS):
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.caption(f"Document: {name}")
            if c2.button("Remove", key=f"rm_doc_{name}", width="stretch"):
                USER_DOCS.pop(name, None)
                st.rerun()
        if any(name.startswith("example_") for name in USER_DOCS):
            st.caption("The example document is invented for testing. It is not real H&M terms.")
        if not USING_SAMPLE:
            for note in custom["notes"]:
                st.caption(note)
            if st.button("Go back to the H&M example data", width="stretch"):
                st.session_state.custom_data = None
                st.session_state.assumptions = model.DEFAULT_ASSUMPTIONS
                st.session_state.pop("messages", None)
                st.rerun()

        # Frequently asked questions for a new user.
        st.markdown('<p class="files-title faq-title">Frequently asked questions</p>',
                    unsafe_allow_html=True)
        with st.expander("Which files do I need?"):
            st.markdown("- **Sales file (needed):** how many units of each product you sold each day.\n"
                        "- **Stock file (optional):** how many units of each product you have now. "
                        "Without it, the app estimates stock as 10 days of recent sales.\n"
                        "- **Documents (optional):** supplier terms, contracts or store policies. "
                        "Stock Pilot can answer questions from them.")
        with st.expander("What should my sales file look like?"):
            st.markdown("A CSV file (you can save one from Excel) with one row per product per "
                        "day and at least 60 days of sales. It needs three columns: the date, "
                        "the product and the units sold.")
            st.dataframe(pd.DataFrame({"date": ["2020-05-26", "2020-05-26", "2020-05-27"],
                                       "product": ["Brit Baby Tee", "Lucy blouse", "Brit Baby Tee"],
                                       "units": [28, 3, 20]}),
                         hide_index=True, width="stretch")
            st.caption("Column names like item, sku, quantity or qty also work, and extra columns "
                       "are ignored.")
        with st.expander("What should my stock file look like?"):
            st.markdown("A CSV file with one row per product and two columns: the product and "
                        "the units in stock now (`current_stock`).")
            st.dataframe(pd.DataFrame({"product": ["Brit Baby Tee", "Lucy blouse"],
                                       "current_stock": [65, 180]}),
                         hide_index=True, width="stretch")
        with st.expander("What documents can I add, and what does Stock Pilot do with them?"):
            st.markdown(f"Text files (.txt, .md) or PDFs, up to {knowledge.MAX_DOCUMENTS} documents "
                        "of 2 MB each, for example supplier terms or store policies. When you ask "
                        "a question such as *What is the supplier's minimum order?*, Stock Pilot "
                        "finds the matching part of your documents, answers from it and names the "
                        "document. Documents do not change the order calculations by themselves.\n\n"
                        "You can add documents on their own, even while using the H&M example data.")
        with st.expander("Can I upload all my files at once?"):
            st.markdown("Yes. In step 2, select all your files together. You can also put them in "
                        "one .zip file and upload just that. The app works out which file is "
                        "which: the file with dates is sales, the file with stock is stock, and "
                        "text or PDF files are documents.")
        with st.expander("Is my data saved or shared?"):
            st.markdown("No. Your files stay only in your open browser session. They are not "
                        "saved, not shared and not sent to GitHub. They are cleared when you "
                        "reload or close the page, so keep your files (or one .zip) to load them "
                        "again next time.")
        with st.expander("How do I go back to the H&M example data?"):
            st.markdown("Click **Go back to the H&M example data** above, or reload the page.")

    if USING_SAMPLE:
        st.caption(
            f"Data: H&M sales (Kaggle), {sales_df.index.min():%b %Y} to {sales_df.index.max():%b %Y} · "
            "Stock is simulated · Not affiliated with H&M"
        )
    else:
        st.caption(f"Data: your upload ({custom['label']}), {sales_df.index.min():%b %d %Y} to "
                   f"{sales_df.index.max():%b %d %Y} · {N_PRODUCTS} products")

# ==========================================================
# 6. RIGHT PANEL: RESTOCK ADVISOR (the AI chat)
# ==========================================================

with chat_col:

    st.markdown(
        '<div class="advisor-head">'
        '<div class="assist-row"><h2 class="panel-title assist-title">Stock Pilot</h2>'
        '<div class="pilot-track" aria-hidden="true"><svg class="pilot" viewBox="0 0 44 50"><line class="leg-a" x1="18" y1="40" x2="18" y2="49" stroke="#111" stroke-width="3" stroke-linecap="round"/><line class="leg-b" x1="26" y1="40" x2="26" y2="49" stroke="#111" stroke-width="3" stroke-linecap="round"/><g class="pilot-body"><g class="scarf"><path d="M14 16 Q6 14 1 19 L3 24 Q8 20 14 22 Z" fill="#d0021b" stroke="#111" stroke-width="1.5" stroke-linejoin="round"/><path d="M8 17 L9.5 22" stroke="#fff" stroke-width="2"/><path d="M1 19 L-2 18 M2 21.5 L-1.5 21.5 M3 24 L0 25.5" stroke="#111" stroke-width="1.3" stroke-linecap="round"/></g><rect x="12" y="11" width="22" height="30" rx="9" fill="#d0021b" stroke="#111" stroke-width="2"/><rect x="13" y="17" width="20" height="3" fill="#fff"/><rect x="13" y="33" width="20" height="3" fill="#fff"/><path d="M15 12 Q23 1 31 12 Q23 9 15 12 Z" fill="#111"/><rect x="13.5" y="7.6" width="19" height="2.4" rx="1.2" fill="#111"/><rect x="15.2" y="5.6" width="6.6" height="5.2" rx="2.4" fill="#BFD9E6" stroke="#111" stroke-width="1.4"/><rect x="24.2" y="5.6" width="6.6" height="5.2" rx="2.4" fill="#BFD9E6" stroke="#111" stroke-width="1.4"/><path d="M17 7.2 L19 6.8 M26 7.2 L28 6.8" stroke="#FFFFFF" stroke-width="1" stroke-linecap="round"/><circle cx="23" cy="25" r="2.8" fill="#fff"/><circle cx="29.5" cy="25" r="2.8" fill="#fff"/><circle cx="23.8" cy="25.3" r="1.4" fill="#111"/><circle cx="30.3" cy="25.3" r="1.4" fill="#111"/><path d="M23.5 29.5 Q26.5 32 29.5 29.5" stroke="#fff" stroke-width="1.8" fill="none" stroke-linecap="round"/></g></svg><span class="snow s1"></span><span class="snow s2"></span><span class="snow s3"></span><span class="snow s4"></span></div></div>'
        '<p class="advisor-sub">Your AI inventory agent: ask what to reorder, how much and why.</p></div>',
        unsafe_allow_html=True)

    if AI_ENABLED:
        st.markdown(
            f'<span class="mode-badge mode-llm">● AI agent: Gemini ({MODEL_NAME})</span>',
            unsafe_allow_html=True)
        st.caption("The model chooses a tool, Python runs the calculation, "
                   "the model explains the result.")
    else:
        st.markdown(
            '<span class="mode-badge mode-offline">● Offline mode: rule-based, no AI</span>',
            unsafe_allow_html=True)
        st.caption("No GEMINI_API_KEY is configured, so answers come from simple "
                   "keyword rules. Add a key in Streamlit secrets to enable the AI agent.")

    # Conversation, with the tools behind each answer shown for transparency.
    # The key gives the box a CSS class (st-key-advisor_chat) for its styling.
    chat_box = st.container(height=560, border=True, key="advisor_chat", autoscroll=True)
    with chat_box:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                # Escape "$" so money amounts never turn into math formatting.
                st.markdown(msg["content"].replace("$", "\\$"))
                # Show the photo of any product the advisor looked up.
                shown = {res.get("product_id") for name, _, res in msg.get("tool_calls", [])
                         if name == "get_product_details" and isinstance(res, dict)}
                for pid in sorted(p for p in shown if p):
                    if os.path.exists(model.image_path(pid)):
                        st.image(model.image_path(pid), width=110)
                # Name the documents an answer was based on (RAG sources).
                cited = list(dict.fromkeys(
                    f"{p['source']} ({p['section']})"
                    for name, _, res in msg.get("tool_calls", [])
                    if name == "search_documents" and isinstance(res, dict)
                    for p in res.get("passages", [])))
                if cited:
                    st.caption("Sources: " + "; ".join(cited))
                if msg.get("tool_calls"):
                    with st.expander(f"Tools used ({len(msg['tool_calls'])})"):
                        for name, args, result in msg["tool_calls"]:
                            st.markdown(f"**{name}**(`{args}`)")
                            st.json(result, expanded=False)
                # Proof that the AI did not invent numbers (see agent.verify_numbers).
                check = msg.get("check")
                if check:
                    n = check["checked"]
                    if not check["unmatched"]:
                        used_docs = any(c[0] == "search_documents" for c in msg.get("tool_calls", []))
                        where = ("the model's calculations or the documents" if used_docs
                                 else "the model's calculations")
                        label = ((f"✓ Numbers checked: all {n} come from {where}" if n > 1
                                  else f"✓ Number checked: it comes from {where}")
                                 if n else "✓ No calculated numbers in this answer")
                        if check.get("examples"):
                            label += f" ({', '.join(check['examples'])} were suggested examples)"
                        st.markdown(f'<span class="verify verify-ok">{label}</span>',
                                    unsafe_allow_html=True)
                    else:
                        bad = ", ".join(check["unmatched"])
                        st.markdown(
                            f'<span class="verify verify-warn">Check: {len(check["unmatched"])} of {n} '
                            f"numbers were not found in the model's calculations ({bad})</span>",
                            unsafe_allow_html=True)
                if msg.get("note"):
                    st.caption(msg["note"])

    # Suggested questions (useful for demos).
    example = "Lucy blouse" if USING_SAMPLE else model.prioritize(plan)["Name"].head(1).tolist()
    example = example if isinstance(example, str) else (example[0] if example else base_df["Name"].iloc[0])
    suggestions = ["Which products should I prioritize?",
                   "What if demand increases by 20%?",
                   f"Why does {example} need replenishment?"]
    if USER_DOCS:
        suggestions.append("What do my documents say about the minimum order?")
    picked = None
    st.markdown('<p class="try-label">Try asking</p>', unsafe_allow_html=True)
    for text in suggestions:   # stacked so the full question is always readable
        if st.button(text, width="stretch", key=f"suggest_{text}"):
            picked = text

    # A form keeps the input inside the right column.
    with st.form("chat_form", clear_on_submit=True, border=False):
        in_col, send_col = st.columns([3, 1], vertical_alignment="bottom")
        typed = in_col.text_input("Your question", placeholder="Ask Stock Pilot...",
                                  label_visibility="collapsed")
        sent = send_col.form_submit_button("Ask", width="stretch", type="primary")

    # Ask by voice: record a question; Gemini writes it down, then it is asked
    # exactly like a typed question (the answer still comes from the Python tools).
    voice_key = f"voice_{st.session_state.setdefault('voice_n', 0)}"
    spoken = st.audio_input(
        "Or ask by voice: click the microphone, speak, then click stop",
        key=voice_key, disabled=not AI_ENABLED,
        help=None if AI_ENABLED else "Voice questions need the AI agent (a Gemini API key).")
    voice_question = ""
    if spoken is not None and AI_ENABLED:
        with st.spinner("Listening..."):
            try:
                voice_question = transcribe_audio(spoken.getvalue(), API_KEY, MODEL_NAME,
                                                  getattr(spoken, "type", None) or "audio/wav")
            except Exception as err:
                st.warning(f"Could not understand the recording ({type(err).__name__}). "
                           "Please try again or type the question.")
        st.session_state.voice_n += 1   # fresh recorder next time
        if not voice_question:
            st.info("No words were heard. Please try again or type the question.")

    if st.button("Clear conversation", key="clear_chat", type="tertiary"):
        st.session_state.messages = [{"role": "assistant", "content": GREETING}]
        st.rerun()

    question = picked or (typed.strip() if sent else "") or voice_question

    if question:
        history = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": question})

        tools = InventoryTools(base_df, st.session_state.assumptions, DATA_NOTE, KNOWLEDGE)
        note = None

        with st.spinner("Thinking..."):
            if AI_ENABLED:
                try:
                    reply = GeminiAgent(API_KEY, MODEL_NAME, data_note=DATA_NOTE).ask(question, history, tools)
                except Exception as err:
                    # Never fail silently: say Gemini failed and answer offline.
                    reply = OfflineAssistant().ask(question, history, tools)
                    note = (f"Gemini request failed ({type(err).__name__}: {str(err)[:150]}). "
                            "This answer came from offline mode.")
            else:
                reply = OfflineAssistant().ask(question, history, tools)

        # If the agent changed the assumptions, the dashboard follows.
        st.session_state.assumptions = tools.assumptions

        # Check every number in the answer against the model's results
        # (this answer's tool calls plus earlier ones in the conversation).
        earlier = [c for m in st.session_state.messages for c in m.get("tool_calls", [])]
        # (Offline help text with no tool calls only lists example questions.)
        check = (verify_numbers(reply.text, reply.tool_calls, question, earlier,
                                product_names=list(base_df["Name"]))
                 if reply.tool_calls or reply.mode == "llm" else None)

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply.text,
            "tool_calls": reply.tool_calls,
            "check": check,
            "note": note,
        })
        st.rerun()
