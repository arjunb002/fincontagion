"""
================================================================================
  FINCONTAGION AI — GLOBAL MULTIPLEX CONTAGION PLATFORM
  Agentic AI · Region-Aware · EVT · SIR · Portfolio Rebalancing
================================================================================
  pip install streamlit yfinance pandas numpy scipy networkx plotly cvxpy
  streamlit run fincontagion_ai.py
================================================================================
"""

import os, sys, io, time, logging, warnings, json, traceback
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import minimize
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from streamlit import session_state as ss

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinContagion AI · Global",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  LUXURY DARK THEME CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Instrument+Serif:ital@0;1&display=swap');

:root {
    --obsidian:     #080c10;
    --void:         #0d1117;
    --carbon:       #111820;
    --graphite:     #161d27;
    --slate:        #1c2535;
    --steel:        #222f42;
    --mist:         #2a3a52;
    --border-dim:   rgba(99,130,170,0.15);
    --border-glow:  rgba(99,130,170,0.30);
    --gold:         #c9a84c;
    --gold-pale:    #e8d08a;
    --gold-dim:     rgba(201,168,76,0.15);
    --gold-glow:    rgba(201,168,76,0.08);
    --cyan:         #4fc3f7;
    --cyan-dim:     rgba(79,195,247,0.12);
    --coral:        #ff6b6b;
    --coral-dim:    rgba(255,107,107,0.12);
    --emerald:      #4ade80;
    --emerald-dim:  rgba(74,222,128,0.10);
    --violet:       #a78bfa;
    --violet-dim:   rgba(167,139,250,0.10);
    --amber:        #fb923c;
    --text-bright:  #f0f4f8;
    --text-mid:     #94a3b8;
    --text-dim:     #4a5568;
    --shadow-gold:  0 0 40px rgba(201,168,76,0.06);
    --font-display: 'Syne', sans-serif;
    --font-mono:    'Space Mono', monospace;
    --font-serif:   'Instrument Serif', serif;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body, [class*="css"] {
    font-family: var(--font-display) !important;
    background-color: var(--void) !important;
    color: var(--text-bright) !important;
}

.stApp {
    background: var(--void) !important;
    background-image:
        radial-gradient(ellipse 120% 60% at 15% -10%, rgba(201,168,76,0.04) 0%, transparent 50%),
        radial-gradient(ellipse 80% 50% at 90% 110%, rgba(79,195,247,0.03) 0%, transparent 50%),
        repeating-linear-gradient(
            0deg,
            transparent,
            transparent 80px,
            rgba(99,130,170,0.015) 80px,
            rgba(99,130,170,0.015) 81px
        ) !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--carbon) !important;
    border-right: 1px solid var(--border-dim) !important;
}
section[data-testid="stSidebar"] .stMarkdown { color: var(--text-mid) !important; }

/* ── HEADER ── */
.hero {
    position: relative;
    padding: 44px 52px 40px;
    margin-bottom: 32px;
    background: linear-gradient(135deg, var(--graphite) 0%, var(--carbon) 60%, var(--slate) 100%);
    border: 1px solid var(--border-dim);
    border-radius: 20px;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background:
        radial-gradient(ellipse 50% 120% at 85% 50%, rgba(201,168,76,0.06) 0%, transparent 60%),
        radial-gradient(ellipse 40% 80% at 5% 50%, rgba(79,195,247,0.04) 0%, transparent 60%);
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent 0%, var(--gold) 40%, var(--cyan) 70%, transparent 100%);
    opacity: 0.4;
}
.hero-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.58rem;
    color: var(--gold);
    letter-spacing: 5px;
    text-transform: uppercase;
    margin-bottom: 14px;
    opacity: 0.9;
}
.hero-title {
    font-family: var(--font-display);
    font-size: 3.8rem;
    font-weight: 800;
    color: var(--text-bright);
    letter-spacing: -1px;
    line-height: 1;
    margin-bottom: 6px;
}
.hero-title span { color: var(--gold); }
.hero-subtitle {
    font-family: var(--font-serif);
    font-size: 1.05rem;
    font-style: italic;
    color: var(--text-mid);
    margin-bottom: 22px;
}
.hero-tags {
    display: flex; gap: 8px; flex-wrap: wrap;
}
.tag {
    font-family: var(--font-mono);
    font-size: 0.55rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 4px;
    border: 1px solid;
}
.tag-gold   { border-color: rgba(201,168,76,0.4);  color: var(--gold);    background: var(--gold-dim); }
.tag-cyan   { border-color: rgba(79,195,247,0.3);  color: var(--cyan);    background: var(--cyan-dim); }
.tag-violet { border-color: rgba(167,139,250,0.3); color: var(--violet);  background: var(--violet-dim); }
.tag-emerald{ border-color: rgba(74,222,128,0.3);  color: var(--emerald); background: var(--emerald-dim); }
.tag-coral  { border-color: rgba(255,107,107,0.3); color: var(--coral);   background: var(--coral-dim); }
.hero-geo {
    position: absolute; right: 48px; top: 50%;
    transform: translateY(-50%);
    font-family: var(--font-mono);
    font-size: 4.5rem;
    color: rgba(201,168,76,0.08);
    letter-spacing: -3px;
    user-select: none;
    pointer-events: none;
}

/* ── Section Header ── */
.sec-hdr {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 32px 0 20px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border-dim);
}
.sec-hdr-num {
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--gold);
    background: var(--gold-dim);
    border: 1px solid rgba(201,168,76,0.3);
    border-radius: 4px;
    padding: 3px 8px;
    letter-spacing: 2px;
}
.sec-hdr-title {
    font-family: var(--font-display);
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text-bright);
    letter-spacing: 0.5px;
}

/* ── Metric Cards ── */
.m-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(148px, 1fr));
    gap: 12px;
    margin: 20px 0 28px;
}
.m-card {
    background: var(--graphite);
    border: 1px solid var(--border-dim);
    border-radius: 12px;
    padding: 20px 16px 16px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.m-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: var(--accent-color, var(--gold));
    opacity: 0.5;
}
.m-card:hover {
    border-color: var(--border-glow);
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
.m-val {
    font-family: var(--font-mono);
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text-bright);
    line-height: 1;
    margin-bottom: 8px;
}
.m-val.gold    { color: var(--gold); --accent-color: var(--gold); }
.m-val.cyan    { color: var(--cyan); --accent-color: var(--cyan); }
.m-val.coral   { color: var(--coral); --accent-color: var(--coral); }
.m-val.emerald { color: var(--emerald); --accent-color: var(--emerald); }
.m-val.violet  { color: var(--violet); --accent-color: var(--violet); }
.m-val.amber   { color: var(--amber); --accent-color: var(--amber); }
.m-lbl {
    font-family: var(--font-mono);
    font-size: 0.55rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 2px;
}

/* ── Agent Log ── */
.alog {
    background: var(--carbon);
    border: 1px solid var(--border-dim);
    border-radius: 10px;
    padding: 14px 16px;
    font-family: var(--font-mono);
    font-size: 0.6rem;
    color: var(--text-mid);
    max-height: 280px;
    overflow-y: auto;
    line-height: 2.2;
    scrollbar-width: thin;
    scrollbar-color: var(--border-glow) transparent;
}
.alog .ts    { color: var(--text-dim); }
.alog .ag    { color: var(--gold); font-weight: 700; }
.alog .ok    { color: var(--emerald); }
.alog .warn  { color: var(--amber); }
.alog .err   { color: var(--coral); }
.alog .info  { color: var(--cyan); }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #c9a84c 0%, #a07830 100%) !important;
    color: #080c10 !important;
    font-family: var(--font-mono) !important;
    font-weight: 700 !important;
    font-size: 0.72rem !important;
    letter-spacing: 3px !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 14px 32px !important;
    box-shadow: 0 4px 20px rgba(201,168,76,0.25) !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    box-shadow: 0 6px 32px rgba(201,168,76,0.40) !important;
    transform: translateY(-1px) !important;
}

/* ── Inputs / Sliders / Selects ── */
label, .stSlider label, .stSelectbox label, .stMultiSelect label,
.stDateInput label, .stNumberInput label {
    color: var(--text-mid) !important;
    font-size: 0.62rem !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    font-family: var(--font-mono) !important;
}
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--gold) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--carbon) !important;
    border: 1px solid var(--border-dim) !important;
    border-radius: 10px !important;
    padding: 5px !important;
    gap: 3px !important;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-mono) !important;
    font-size: 0.62rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    color: var(--text-dim) !important;
    border-radius: 7px !important;
    padding: 10px 20px !important;
    transition: all 0.2s !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(201,168,76,0.2), rgba(201,168,76,0.08)) !important;
    color: var(--gold) !important;
    border: 1px solid rgba(201,168,76,0.3) !important;
}

/* ── Data frames ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-dim) !important;
    border-radius: 10px !important;
    background: var(--graphite) !important;
}

/* ── Info / Warning ── */
.stAlert { border-radius: 10px !important; }

/* ── Sidebar section ── */
.sb-sect {
    background: var(--graphite);
    border: 1px solid var(--border-dim);
    border-radius: 10px;
    padding: 14px;
    margin: 10px 0;
}
.sb-lbl {
    font-family: var(--font-mono);
    font-size: 0.52rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 3px;
    margin-bottom: 10px;
}

/* ── Region badge ── */
.rbadge {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.52rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding: 3px 8px;
    border-radius: 4px;
    margin: 2px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--void); }
::-webkit-scrollbar-thumb { background: var(--border-glow); border-radius: 4px; }

/* ── Input containers ── */
.stTextInput input, .stNumberInput input {
    background: var(--graphite) !important;
    border: 1px solid var(--border-dim) !important;
    color: var(--text-bright) !important;
    font-family: var(--font-mono) !important;
    border-radius: 8px !important;
}
div[data-baseweb="select"] { background: var(--graphite) !important; }
div[data-baseweb="select"] > div {
    background: var(--graphite) !important;
    border-color: var(--border-dim) !important;
    color: var(--text-bright) !important;
}

/* ── Step indicator ── */
.step-row {
    display: flex; align-items: center; gap: 12px;
    padding: 10px 14px; border-radius: 8px;
    background: var(--graphite); border: 1px solid var(--border-dim);
    margin-bottom: 8px;
    font-family: var(--font-mono); font-size: 0.68rem; color: var(--text-mid);
}
.step-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--gold); flex-shrink: 0;
    box-shadow: 0 0 8px rgba(201,168,76,0.5);
    animation: pulse 1.5s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
.step-dot.done { background: var(--emerald); box-shadow: 0 0 8px rgba(74,222,128,0.4); animation: none; }
.step-dot.err  { background: var(--coral); box-shadow: 0 0 8px rgba(255,107,107,0.4); animation: none; }

/* ── Info box ── */
.info-box {
    background: var(--graphite);
    border: 1px solid var(--border-dim);
    border-left: 3px solid var(--gold);
    border-radius: 8px;
    padding: 14px 18px;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--text-mid);
    line-height: 2;
    margin: 12px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────────
class AgentLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        if "agent_logs" not in ss:
            ss.agent_logs = []

    def emit(self, record):
        ts  = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        msg = self.format(record)
        lvl = record.levelname
        cls = "warn" if lvl == "WARNING" else ("err" if lvl == "ERROR" else "ok" if "✓" in msg or "complete" in msg.lower() else "info")
        ag_cls = "ag"
        entry = (
            f'<span class="ts">[{ts}]</span> '
            f'<span class="{ag_cls}">[{record.name}]</span> '
            f'<span class="{cls}">{msg}</span>'
        )
        if "agent_logs" in ss:
            ss.agent_logs.append(entry)
            if len(ss.agent_logs) > 400:
                ss.agent_logs = ss.agent_logs[-400:]

_alh = AgentLogHandler()
_alh.setFormatter(logging.Formatter("%(message)s"))
_root = logging.getLogger()
_root.setLevel(logging.INFO)
for _h in list(_root.handlers):
    if isinstance(_h, AgentLogHandler):
        _root.removeHandler(_h)
_root.addHandler(_alh)

# ─────────────────────────────────────────────────────────────
#  GLOBAL UNIVERSE
# ─────────────────────────────────────────────────────────────

REGION_COLORS = {
    "USA":          "#c9a84c",
    "India":        "#4fc3f7",
    "UK":           "#a78bfa",
    "Europe":       "#4ade80",
    "Japan":        "#fb923c",
    "China":        "#ff6b6b",
    "AsiaPacific":  "#38bdf8",
    "LatAm":        "#f472b6",
}

SECTOR_COLORS = {
    "Technology":   "#c9a84c",
    "Finance":      "#4fc3f7",
    "Energy":       "#fb923c",
    "Healthcare":   "#4ade80",
    "Consumer":     "#a78bfa",
    "Industrial":   "#f472b6",
    "Telecom":      "#38bdf8",
    "Materials":    "#fbbf24",
    "RealEstate":   "#34d399",
    "Utilities":    "#94a3b8",
}

GLOBAL_UNIVERSE = {
    # ── USA ──────────────────────────────────────────────────
    "AAPL":   {"region": "USA", "sector": "Technology"},
    "MSFT":   {"region": "USA", "sector": "Technology"},
    "GOOGL":  {"region": "USA", "sector": "Technology"},
    "META":   {"region": "USA", "sector": "Technology"},
    "NVDA":   {"region": "USA", "sector": "Technology"},
    "AMZN":   {"region": "USA", "sector": "Consumer"},
    "TSLA":   {"region": "USA", "sector": "Consumer"},
    "JPM":    {"region": "USA", "sector": "Finance"},
    "BAC":    {"region": "USA", "sector": "Finance"},
    "GS":     {"region": "USA", "sector": "Finance"},
    "WFC":    {"region": "USA", "sector": "Finance"},
    "MS":     {"region": "USA", "sector": "Finance"},
    "XOM":    {"region": "USA", "sector": "Energy"},
    "CVX":    {"region": "USA", "sector": "Energy"},
    "COP":    {"region": "USA", "sector": "Energy"},
    "JNJ":    {"region": "USA", "sector": "Healthcare"},
    "PFE":    {"region": "USA", "sector": "Healthcare"},
    "UNH":    {"region": "USA", "sector": "Healthcare"},
    "ABBV":   {"region": "USA", "sector": "Healthcare"},
    "MRK":    {"region": "USA", "sector": "Healthcare"},
    "WMT":    {"region": "USA", "sector": "Consumer"},
    "HD":     {"region": "USA", "sector": "Consumer"},
    "KO":     {"region": "USA", "sector": "Consumer"},
    "PEP":    {"region": "USA", "sector": "Consumer"},
    "MCD":    {"region": "USA", "sector": "Consumer"},
    "BA":     {"region": "USA", "sector": "Industrial"},
    "GE":     {"region": "USA", "sector": "Industrial"},
    "CAT":    {"region": "USA", "sector": "Industrial"},
    "LMT":    {"region": "USA", "sector": "Industrial"},
    "T":      {"region": "USA", "sector": "Telecom"},
    "VZ":     {"region": "USA", "sector": "Telecom"},
    "NEE":    {"region": "USA", "sector": "Utilities"},
    "AMT":    {"region": "USA", "sector": "RealEstate"},
    # ── India ─────────────────────────────────────────────────
    "RELIANCE.NS":   {"region": "India", "sector": "Energy"},
    "TCS.NS":        {"region": "India", "sector": "Technology"},
    "HDFCBANK.NS":   {"region": "India", "sector": "Finance"},
    "INFY.NS":       {"region": "India", "sector": "Technology"},
    "ICICIBANK.NS":  {"region": "India", "sector": "Finance"},
    "HINDUNILVR.NS": {"region": "India", "sector": "Consumer"},
    "ITC.NS":        {"region": "India", "sector": "Consumer"},
    "SBIN.NS":       {"region": "India", "sector": "Finance"},
    "BAJFINANCE.NS": {"region": "India", "sector": "Finance"},
    "BHARTIARTL.NS": {"region": "India", "sector": "Telecom"},
    "WIPRO.NS":      {"region": "India", "sector": "Technology"},
    "AXISBANK.NS":   {"region": "India", "sector": "Finance"},
    "SUNPHARMA.NS":  {"region": "India", "sector": "Healthcare"},
    "TITAN.NS":      {"region": "India", "sector": "Consumer"},
    "LT.NS":         {"region": "India", "sector": "Industrial"},
    "MARUTI.NS":     {"region": "India", "sector": "Consumer"},
    "NTPC.NS":       {"region": "India", "sector": "Utilities"},
    "TATASTEEL.NS":  {"region": "India", "sector": "Materials"},
    "DRREDDY.NS":    {"region": "India", "sector": "Healthcare"},
    "CIPLA.NS":      {"region": "India", "sector": "Healthcare"},
    # ── UK ────────────────────────────────────────────────────
    "SHEL.L":  {"region": "UK", "sector": "Energy"},
    "AZN.L":   {"region": "UK", "sector": "Healthcare"},
    "HSBA.L":  {"region": "UK", "sector": "Finance"},
    "GSK.L":   {"region": "UK", "sector": "Healthcare"},
    "ULVR.L":  {"region": "UK", "sector": "Consumer"},
    "BP.L":    {"region": "UK", "sector": "Energy"},
    "LLOY.L":  {"region": "UK", "sector": "Finance"},
    "VOD.L":   {"region": "UK", "sector": "Telecom"},
    "RIO.L":   {"region": "UK", "sector": "Materials"},
    "BA.L":    {"region": "UK", "sector": "Industrial"},
    # ── Europe ────────────────────────────────────────────────
    "ASML":    {"region": "Europe", "sector": "Technology"},
    "SAP":     {"region": "Europe", "sector": "Technology"},
    "NESN.SW": {"region": "Europe", "sector": "Consumer"},
    "NOVN.SW": {"region": "Europe", "sector": "Healthcare"},
    "ROG.SW":  {"region": "Europe", "sector": "Healthcare"},
    "MC.PA":   {"region": "Europe", "sector": "Consumer"},
    "SIE.DE":  {"region": "Europe", "sector": "Industrial"},
    "ALV.DE":  {"region": "Europe", "sector": "Finance"},
    "TTE.PA":  {"region": "Europe", "sector": "Energy"},
    "AIR.PA":  {"region": "Europe", "sector": "Industrial"},
    # ── Japan ─────────────────────────────────────────────────
    "7203.T":  {"region": "Japan", "sector": "Consumer"},
    "6758.T":  {"region": "Japan", "sector": "Technology"},
    "9984.T":  {"region": "Japan", "sector": "Telecom"},
    "8306.T":  {"region": "Japan", "sector": "Finance"},
    "6861.T":  {"region": "Japan", "sector": "Technology"},
    "7974.T":  {"region": "Japan", "sector": "Consumer"},
    "4063.T":  {"region": "Japan", "sector": "Materials"},
    "9432.T":  {"region": "Japan", "sector": "Telecom"},
    # ── China ─────────────────────────────────────────────────
    "BABA":    {"region": "China", "sector": "Consumer"},
    "TCEHY":   {"region": "China", "sector": "Technology"},
    "BIDU":    {"region": "China", "sector": "Technology"},
    "JD":      {"region": "China", "sector": "Consumer"},
    "NIO":     {"region": "China", "sector": "Consumer"},
    "PDD":     {"region": "China", "sector": "Consumer"},
    # ── AsiaPacific ───────────────────────────────────────────
    "TSM":     {"region": "AsiaPacific", "sector": "Technology"},
    "005930.KS":{"region":"AsiaPacific","sector": "Technology"},
    "000660.KS":{"region":"AsiaPacific","sector": "Technology"},
    "BHP.AX":  {"region": "AsiaPacific", "sector": "Materials"},
    "CBA.AX":  {"region": "AsiaPacific", "sector": "Finance"},
}

DEFAULT_TICKERS = [
    "AAPL","MSFT","GOOGL","META","NVDA","AMZN","JPM","BAC","XOM","JNJ",
    "TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS","RELIANCE.NS",
    "SBIN.NS","SUNPHARMA.NS","WIPRO.NS",
    "SHEL.L","AZN.L","HSBA.L","GSK.L","BP.L",
    "ASML","SAP","NESN.SW","NOVN.SW","MC.PA","SIE.DE",
    "7203.T","6758.T","9984.T",
    "BABA","TSM","BHP.AX",
]

# =============================================================================
#  HELPER: yfinance extract
# =============================================================================
def _extract_close(raw: pd.DataFrame, tickers: list) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        for field in ["Close", "Adj Close"]:
            if field in lvl0:
                prices = raw[field].copy()
                break
        else:
            prices = raw[lvl0[0]].copy()
    else:
        if "Close" in raw.columns:
            prices = raw[["Close"]].copy()
        elif "Adj Close" in raw.columns:
            prices = raw[["Adj Close"]].copy()
        else:
            prices = raw.copy()
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    present = [t for t in tickers if t in prices.columns]
    return prices[present] if present else prices

# =============================================================================
#  AGENT BASE
# =============================================================================
class BaseAgent:
    def __init__(self, name: str):
        self.name   = name
        self.logger = logging.getLogger(name)

    def _log(self, msg, level="info"):
        if level == "info":    self.logger.info(msg)
        elif level == "warn":  self.logger.warning(msg)
        elif level == "error": self.logger.error(msg)

    def run(self, *a, **kw): raise NotImplementedError

# =============================================================================
#  AGENT 1 — DataAgent
# =============================================================================
class DataAgent(BaseAgent):
    def __init__(self):
        super().__init__("DataAgent")

    def run(self, tickers: list, start: str, end: str) -> dict:
        self._log(f"⬡ Fetching {len(tickers)} tickers across global regions [{start} → {end}]")
        raw = yf.download(
            tickers, start=start, end=end,
            progress=False, auto_adjust=True, threads=True,
        )
        prices = _extract_close(raw, tickers)
        if prices.empty:
            raise ValueError("No price data returned.")

        miss  = prices.isnull().mean()
        valid = miss[miss < 0.25].index.tolist()
        if not valid:
            raise ValueError("All tickers >25% missing.")

        prices = prices[valid].ffill().bfill().dropna(how="all")
        logret = np.log(prices / prices.shift(1)).dropna()

        region_map = {t: GLOBAL_UNIVERSE.get(t, {}).get("region", "Other") for t in valid}
        sector_map = {t: GLOBAL_UNIVERSE.get(t, {}).get("sector", "Other")  for t in valid}

        region_counts = {}
        for r in region_map.values():
            region_counts[r] = region_counts.get(r, 0) + 1

        self._log(f"✓ Clean universe: {len(valid)} firms | {len(prices)} trading days")
        for r, cnt in sorted(region_counts.items(), key=lambda x: -x[1]):
            self._log(f"  [{r}] {cnt} firms")

        return {
            "prices":     prices,
            "log_returns": logret,
            "tickers":    valid,
            "regions":    region_map,
            "sectors":    sector_map,
            "region_counts": region_counts,
        }

# =============================================================================
#  AGENT 2 — InfectionAgent
# =============================================================================
class InfectionAgent(BaseAgent):
    def __init__(self):
        super().__init__("InfectionAgent")

    def run(self, log_returns: pd.DataFrame, vol_window: int, vol_pct: float, recovery: int = 5) -> dict:
        self._log(f"⬡ Computing volatility-driven SIR states [window={vol_window}d, pct={vol_pct}%]")
        rv   = log_returns.rolling(vol_window).std() * np.sqrt(252)
        rr   = log_returns.rolling(vol_window).mean()
        thr  = rv.quantile(vol_pct / 100, axis=0)
        inf  = ((rv > thr) & (rr < 0)).astype("int8")

        sir = self._sir_states(inf, recovery)
        rate = inf.mean(axis=1)
        peak_date = rate.idxmax()
        self._log(f"✓ Peak infection: {rate.max():.1%} on {peak_date.date()}")
        self._log(f"✓ Mean infection: {rate.mean():.1%} | Std: {rate.std():.1%}")
        return {
            "rolling_vol":     rv,
            "rolling_ret":     rr,
            "infected":        inf,
            "sir_states":      sir,
            "infection_rate":  rate,
            "vol_threshold":   thr,
        }

    @staticmethod
    def _sir_states(infected: pd.DataFrame, recovery: int) -> pd.DataFrame:
        arr = infected.values.astype("int8")
        T, N = arr.shape
        sir  = np.zeros((T, N), dtype="int8")
        k    = np.ones(recovery, dtype="float32")
        for col in range(N):
            x   = arr[:, col].astype("float32")
            run = np.convolve(x, k, mode="full")[:T]
            st  = np.zeros(T, dtype="int8")
            for t in range(T):
                if t > 0 and st[t - 1] == 2:
                    st[t] = 2
                elif x[t] == 1:
                    st[t] = 2 if run[t] >= recovery else 1
                else:
                    st[t] = 0
            sir[:, col] = st
        return pd.DataFrame(sir, index=infected.index, columns=infected.columns)

# =============================================================================
#  AGENT 3 — EVTAgent
# =============================================================================
class EVTAgent(BaseAgent):
    def __init__(self):
        super().__init__("EVTAgent")

    def run(self, log_returns: pd.DataFrame, tail_pct: float) -> np.ndarray:
        self._log(f"⬡ Computing tail dependence matrix (EVT) [tail={tail_pct}%]")
        losses = -log_returns.values.astype("float64")
        T, N   = losses.shape

        ranks = np.argsort(np.argsort(losses, axis=0), axis=0).astype("float64") + 1
        ranks = ranks / (T + 1)
        thr   = tail_pct / 100
        ext   = (ranks > thr).astype("float32")

        joint  = ext.T @ ext
        j_marg = ext.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(j_marg[:, None] > 0, joint / j_marg[:, None], 0.0)

        lam = (lam + lam.T) / 2
        np.fill_diagonal(lam, 0.0)
        lam = lam.astype("float32")

        self._log(f"✓ Tail dependence: mean={lam.mean():.4f} | max={lam.max():.4f}")
        return lam

# =============================================================================
#  AGENT 4 — NetworkAgent (5-layer multiplex)
# =============================================================================
class NetworkAgent(BaseAgent):
    def __init__(self):
        super().__init__("NetworkAgent")

    def run(self, tickers: list, regions: dict, sectors: dict, lam: np.ndarray, pmfg_frac: float) -> dict:
        self._log("⬡ Building 5-layer multiplex network [Tail|Sector|Region|Geo-Bloc|Global]")
        n = len(tickers)
        layers = {
            "tail_dependence": self._tail_layer(lam, pmfg_frac),
            "sector":          self._cat_layer(tickers, sectors),
            "region":          self._cat_layer(tickers, regions),
            "geo_bloc":        self._geobloc_layer(tickers, regions),
            "global":          (np.ones((n, n), "float32") - np.eye(n, dtype="float32")) * 0.05,
        }
        for nm, mat in layers.items():
            e = int(np.sum(mat > 0) // 2)
            self._log(f"  → Layer '{nm}': {e} edges")
        return {"layers": layers, "n_firms": n}

    def _tail_layer(self, lam: np.ndarray, frac: float) -> np.ndarray:
        mat = lam.copy()
        np.fill_diagonal(mat, 0)
        pos = mat[mat > 0]
        if not len(pos):
            return mat.astype("float32")
        thr = np.percentile(pos, 100 * (1 - frac))
        return np.where(mat >= thr, mat, 0.0).astype("float32")

    def _cat_layer(self, tickers: list, mapping: dict) -> np.ndarray:
        n      = len(tickers)
        labels = np.array([mapping.get(t, "") for t in tickers])
        mat    = (labels[:, None] == labels[None, :]).astype("float32")
        empty  = labels == ""
        mat[empty, :] = 0; mat[:, empty] = 0
        np.fill_diagonal(mat, 0)
        return mat

    def _geobloc_layer(self, tickers: list, regions: dict) -> np.ndarray:
        BLOCS = {
            "USA": "Americas", "LatAm": "Americas",
            "UK": "Europe", "Europe": "Europe",
            "India": "AsiaEM", "China": "AsiaEM", "AsiaPacific": "AsiaEM", "Japan": "AsiaDM",
        }
        blocs  = np.array([BLOCS.get(regions.get(t, ""), "") for t in tickers])
        mat    = (blocs[:, None] == blocs[None, :]).astype("float32")
        empty  = blocs == ""
        mat[empty, :] = 0; mat[:, empty] = 0
        np.fill_diagonal(mat, 0)
        return mat * 0.5

# =============================================================================
#  AGENT 5 — EstimationAgent (MLE)
# =============================================================================
class EstimationAgent(BaseAgent):
    def __init__(self):
        super().__init__("EstimationAgent")

    def run(self, sir_states: pd.DataFrame, layers: dict, start_idx: int, end_idx: int) -> dict:
        self._log(f"⬡ MLE calibration [window {start_idx}:{end_idx}, {end_idx-start_idx} days]")
        names = list(layers.keys())
        nl    = len(names)
        arrs  = [layers[k] for k in names]
        window = sir_states.iloc[start_idx:end_idx].values.astype("int8")
        T, N   = window.shape

        def neg_ll(params):
            ba = np.clip(params[:nl], 1e-6, 1.0)
            gm = np.clip(params[nl],  1e-6, 1.0)
            combined = sum(float(ba[i]) * arrs[i] for i in range(nl))
            combined = np.clip(combined, 0.0, 0.9999)
            ll = 0.0
            for t in range(1, T):
                prev, curr = window[t-1], window[t]
                im = prev == 1; sm = prev == 0
                if im.any() and sm.any():
                    sub   = combined[np.ix_(np.where(sm)[0], np.where(im)[0])]
                    p_inf = 1.0 - np.exp(np.log1p(-np.clip(sub, 0, 0.9999)).sum(axis=1))
                    b     = curr[sm] == 1
                    ll   += np.log(np.where(b, np.clip(p_inf,1e-10,1.), np.clip(1-p_inf,1e-10,1.))).sum()
                if im.any():
                    rec = curr[im] == 2
                    ll += np.log(np.where(rec, gm, 1.-gm) + 1e-10).sum()
            return -ll

        x0     = [0.05]*nl + [0.1]
        bounds = [(1e-5, 0.5)]*nl + [(1e-5, 0.5)]
        res    = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 200, "ftol": 1e-7})
        betas  = {names[i]: float(res.x[i]) for i in range(nl)}
        gamma  = float(res.x[nl])
        self._log(f"✓ MLE converged={res.success} | γ={gamma:.4f}")
        for k, v in betas.items():
            self._log(f"  β[{k}]={v:.5f}")
        return {"betas": betas, "gamma": gamma, "success": bool(res.success)}

# =============================================================================
#  AGENT 6 — SIRAgent (Monte Carlo)
# =============================================================================
def _monte_carlo_sir(layers_arr, betas_arr, gamma, init_states, n_days, n_runs, seed=42):
    rng = np.random.default_rng(seed)
    n   = len(init_states)
    all_S = np.zeros((n_runs, n_days), "float32")
    all_I = np.zeros_like(all_S)
    all_R = np.zeros_like(all_S)

    combined = np.zeros_like(layers_arr[0])
    for li, la in enumerate(layers_arr):
        combined += float(betas_arr[li]) * la
    combined = np.clip(combined, 0., 0.9999)

    for run in range(n_runs):
        states = init_states.astype(int).copy()
        for t in range(n_days):
            inf_m = states == 1; susc_m = states == 0
            if inf_m.any() and susc_m.any():
                si = np.where(susc_m)[0]; ii = np.where(inf_m)[0]
                sub = combined[np.ix_(si, ii)]
                p   = 1. - np.exp(np.log1p(-np.clip(sub,0,0.9999)).sum(axis=1))
                states[si[rng.random(len(si)) < p]] = 1
            if inf_m.any():
                ii = np.where(inf_m)[0]
                states[ii[rng.random(len(ii)) < gamma]] = 2
            all_S[run,t] = (states==0).sum()/n
            all_I[run,t] = (states==1).sum()/n
            all_R[run,t] = (states==2).sum()/n
    return all_S, all_I, all_R

class SIRAgent(BaseAgent):
    def __init__(self):
        super().__init__("SIRAgent")

    def simulate(self, layers, init_states, betas, gamma, n_days, n_runs=300):
        self._log(f"⬡ Monte Carlo SIR [{n_runs} runs × {n_days} days]")
        names  = list(layers.keys())
        arrays = [layers[k] for k in names]
        betas_arr = np.array([betas.get(k, 0.) for k in names], "float32")
        S, I, R = _monte_carlo_sir(arrays, betas_arr, gamma, init_states.copy(), n_days, n_runs)
        self._log(f"✓ Simulation done | Peak I_mean={I.mean(0).max():.3f}")
        return {
            "S_mean": S.mean(0), "I_mean": I.mean(0), "R_mean": R.mean(0),
            "S_std":  S.std(0),  "I_std":  I.std(0),  "R_std":  R.std(0),
            "I_all":  I,
        }

# =============================================================================
#  AGENT 7 — PredictionAgent
# =============================================================================
class PredictionAgent(BaseAgent):
    def __init__(self):
        super().__init__("PredictionAgent")

    def run(self, sir_states, layers, crises, est_window=252, pred_window=30, mc_runs=300):
        self._log(f"⬡ Crisis prediction [{len(crises)} periods]")
        sir_a  = SIRAgent()
        est_a  = EstimationAgent()
        results = {}
        dates   = sir_states.index

        for cname, (cs, ce) in crises.items():
            self._log(f"  → Fitting: {cname}")
            try:
                cs_ts = pd.Timestamp(cs); ce_ts = pd.Timestamp(ce)
                cand_s = dates[dates >= cs_ts]; cand_e = dates[dates <= ce_ts]
                if len(cand_s) == 0 or len(cand_e) == 0:
                    self._log(f"  ⚠ {cname} out of date range", "warn"); continue
                si = dates.get_loc(cand_s[0])
                ei = dates.get_loc(cand_e[-1])
            except Exception as exc:
                self._log(f"  ⚠ {cname}: {exc}", "warn"); continue

            es = max(0, si - est_window)
            if si - es < 50:
                self._log(f"  ⚠ {cname}: insufficient history", "warn"); continue

            params = est_a.run(sir_states, layers, es, si)
            init   = sir_states.iloc[si].values.astype(int)
            n_fwd  = min(ei - si, pred_window)
            if n_fwd < 5: continue

            sim    = sir_a.simulate(layers, init, params["betas"], params["gamma"], n_fwd, mc_runs)
            actual = (sir_states.iloc[si:si+n_fwd] == 1).mean(axis=1).values
            n_min  = min(len(sim["I_mean"]), len(actual))
            pred   = sim["I_mean"][:n_min]
            act    = actual[:n_min]

            mae  = float(np.mean(np.abs(pred - act)))
            corr = float(np.corrcoef(pred, act)[0,1]) if n_min > 2 else float("nan")

            results[cname] = {
                "predicted_I":     pred,
                "predicted_I_std": sim["I_std"][:n_min],
                "actual_I":        act,
                "betas":           params["betas"],
                "gamma":           params["gamma"],
                "mae":             mae,
                "correlation":     corr,
                "dates":           dates[si:si+n_min],
            }
            self._log(f"  ✓ {cname} | MAE={mae:.4f} | ρ={corr:.4f}")
        return results

# =============================================================================
#  AGENT 8 — RebalancingAgent (Portfolio Weights)
# =============================================================================
class RebalancingAgent(BaseAgent):
    def __init__(self):
        super().__init__("RebalancingAgent")

    def run(
        self,
        log_returns: pd.DataFrame,
        tickers: list,
        regions: dict,
        sectors: dict,
        sir_states: pd.DataFrame,
        infection_rate: pd.Series,
        lam: np.ndarray,
        cfg: dict,
    ) -> dict:
        self._log("⬡ Portfolio rebalancing via contagion-adjusted optimization")

        lr = log_returns.copy()
        # ── Risk scores from infection + tail dependence ──
        last_inf = (sir_states == 1).mean(axis=0)  # current infection fraction per firm
        avg_lam  = lam.mean(axis=1)                # avg tail dependence per firm

        # Contagion risk = 60% infection + 40% tail linkage
        raw_risk = 0.6 * last_inf.values + 0.4 * (avg_lam / (avg_lam.max() + 1e-9))
        risk_ser = pd.Series(raw_risk, index=tickers)

        # ── Momentum signal ──
        n_lookback = min(cfg.get("lookback", 60), len(lr) - 1)
        recent = lr.iloc[-n_lookback:]
        mom    = recent.mean() / (recent.std() + 1e-9)  # Sharpe-like

        # ── Region diversification scores ──
        region_counts = {}
        for t in tickers:
            r = regions.get(t, "Other")
            region_counts[r] = region_counts.get(r, 0) + 1
        region_weights_target = {}
        n_regions = len(region_counts)
        for r, cnt in region_counts.items():
            region_weights_target[r] = 1.0 / n_regions  # equal-region target

        # ── Covariance ──
        cov = lr.iloc[-min(252, len(lr)):].cov().values * 252
        n   = len(tickers)

        # ── Score = momentum - risk ──
        score = mom - cfg.get("risk_aversion", 2.0) * risk_ser
        score = (score - score.min()) / (score.max() - score.min() + 1e-9)  # normalize [0,1]

        max_w   = cfg.get("max_weight", 0.08)
        min_w   = cfg.get("min_weight", 0.005)
        max_reg = cfg.get("max_region", 0.40)

        if HAS_CVXPY:
            w = cp.Variable(n)
            port_var = cp.quad_form(w, cov)
            obj = cp.Minimize(port_var - score.values @ w)
            constraints = [
                cp.sum(w) == 1,
                w >= min_w,
                w <= max_w,
            ]
            # Region cap
            for reg in set(regions.values()):
                idx = [i for i, t in enumerate(tickers) if regions.get(t) == reg]
                if idx:
                    constraints.append(cp.sum(w[idx]) <= max_reg)
            prob = cp.Problem(obj, constraints)
            try:
                prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
                if w.value is not None:
                    raw_w = np.clip(w.value, min_w, max_w)
                else:
                    raise ValueError("CVXPY returned None")
            except Exception as exc:
                self._log(f"  ⚠ CVXPY: {exc} — fallback", "warn")
                raw_w = self._fallback_weights(score.values, n, min_w, max_w)
        else:
            raw_w = self._fallback_weights(score.values, n, min_w, max_w)

        raw_w = raw_w / raw_w.sum()
        weights = pd.Series(raw_w, index=tickers)

        # ── Rebalancing schedule ──
        n_periods = len(log_returns)
        rebal_events = []
        freq   = cfg.get("rebal_freq", 21)
        te_thr = cfg.get("te_trigger", 0.015)

        port_ret = log_returns @ weights
        bench_ret = log_returns.mean(axis=1)
        active   = (port_ret - bench_ret).rolling(21).std() * np.sqrt(252)

        for i in range(0, n_periods, freq):
            date = log_returns.index[i] if i < n_periods else log_returns.index[-1]
            te   = float(active.iloc[i]) if i < len(active) else 0.0
            triggered_te = te > te_thr
            rebal_events.append({
                "date": date, "type": "Scheduled" if not triggered_te else "TE-Triggered",
                "tracking_error": te,
            })

        # Extra TE-triggered events
        te_breach = active[active > te_thr]
        for date, te_val in te_breach.items():
            already = any(abs((e["date"] - date).days) < freq//2 for e in rebal_events)
            if not already:
                rebal_events.append({"date": date, "type": "TE-Triggered", "tracking_error": float(te_val)})

        rebal_events.sort(key=lambda x: x["date"])

        # ── Region & Sector allocation breakdown ──
        region_alloc = {}
        for t, w_val in weights.items():
            r = regions.get(t, "Other")
            region_alloc[r] = region_alloc.get(r, 0.0) + float(w_val)

        sector_alloc = {}
        for t, w_val in weights.items():
            sec = sectors.get(t, "Other")
            sector_alloc[sec] = sector_alloc.get(sec, 0.0) + float(w_val)

        self._log(f"✓ Portfolio: {n} firms | {len(rebal_events)} rebalance events")
        self._log(f"  Top holding: {weights.idxmax()} ({weights.max()*100:.2f}%)")
        for r, alloc in sorted(region_alloc.items(), key=lambda x: -x[1]):
            self._log(f"  [{r}] allocation={alloc*100:.1f}%")

        # ── Backtest P&L ──
        port_series  = (1 + port_ret).cumprod() * 1_000_000
        bench_series = (1 + bench_ret).cumprod() * 1_000_000

        ann = 252
        plr = port_ret.dropna()
        blr = bench_ret.dropna()
        tr_p = float(port_series.iloc[-1] / port_series.iloc[0] - 1)
        ar_p = float((1 + tr_p)**(ann / max(len(plr),1)) - 1)
        ar_b = float((1 + float(bench_series.iloc[-1]/bench_series.iloc[0]-1))**(ann/max(len(blr),1))-1)
        vp   = float(plr.std() * np.sqrt(ann))
        vb   = float(blr.std() * np.sqrt(ann))
        act2 = plr - blr.reindex(plr.index).fillna(0)
        te_r = float(act2.std() * np.sqrt(ann))
        sh   = ar_p / (vp + 1e-9)
        ir   = float(act2.mean() * ann) / (te_r + 1e-9)
        rm   = port_series.cummax()
        mdd  = float(((port_series - rm)/(rm+1e-12)).min())

        return {
            "weights":      weights,
            "risk_scores":  risk_ser,
            "signal_scores": score,
            "region_alloc": region_alloc,
            "sector_alloc": sector_alloc,
            "rebal_events": rebal_events,
            "port_series":  port_series,
            "bench_series": bench_series,
            "te_series":    active,
            "summary": {
                "ann_return":       ar_p,
                "ann_return_bench": ar_b,
                "ann_vol":          vp,
                "bench_vol":        vb,
                "tracking_error":   te_r,
                "sharpe":           sh,
                "info_ratio":       ir,
                "max_drawdown":     mdd,
                "n_rebalances":     len(rebal_events),
            },
        }

    @staticmethod
    def _fallback_weights(scores, n, min_w, max_w):
        w = np.clip(scores, 0, None) + min_w
        w = np.clip(w / w.sum(), min_w, max_w)
        return w / w.sum()

# =============================================================================
#  PLOTLY THEME
# =============================================================================
_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.6)",
    font=dict(family="Space Mono, monospace", color="#94a3b8", size=10),
    xaxis=dict(
        gridcolor="rgba(99,130,170,0.08)",
        zerolinecolor="rgba(99,130,170,0.15)",
        linecolor="rgba(99,130,170,0.15)",
        tickfont=dict(color="#4a5568", size=9),
    ),
    yaxis=dict(
        gridcolor="rgba(99,130,170,0.08)",
        zerolinecolor="rgba(99,130,170,0.15)",
        linecolor="rgba(99,130,170,0.15)",
        tickfont=dict(color="#4a5568", size=9),
    ),
    margin=dict(l=55, r=25, t=65, b=45),
    legend=dict(
        bgcolor="rgba(22,29,39,0.9)",
        bordercolor="rgba(99,130,170,0.2)",
        borderwidth=1,
        font=dict(size=9, color="#94a3b8"),
    ),
)

def _al(fig, **kw):
    fig.update_layout(**{**_LAYOUT, **kw})
    return fig

GOLD_SCALE = [[0,"#080c10"],[0.25,"#2a1e05"],[0.5,"#7a5a18"],[0.75,"#c9a84c"],[1,"#f0d080"]]
CYAN_SCALE  = [[0,"#080c10"],[0.5,"#0d3a52"],[1,"#4fc3f7"]]

# =============================================================================
#  VISUALIZATION FUNCTIONS
# =============================================================================
def fig_infection_timeline(rate, crises, region_rates=None):
    ma10 = rate.rolling(10).mean()
    fig  = go.Figure()
    fig.add_trace(go.Scatter(
        x=rate.index, y=rate.values,
        fill="tozeroy", fillcolor="rgba(201,168,76,0.06)",
        line=dict(color="rgba(201,168,76,0.3)", width=1),
        name="Daily Rate",
    ))
    fig.add_trace(go.Scatter(
        x=ma10.index, y=ma10.values,
        line=dict(color="#c9a84c", width=2.5),
        name="10-Day MA",
    ))

    crisis_colors = ["rgba(255,107,107,0.08)","rgba(79,195,247,0.07)",
                     "rgba(167,139,250,0.07)","rgba(251,146,60,0.07)"]
    for (nm, (s, e)), c in zip(crises.items(), crisis_colors):
        try:
            fig.add_vrect(
                x0=pd.Timestamp(s), x1=pd.Timestamp(e),
                fillcolor=c, layer="below", line_width=0,
                annotation_text=nm.replace("_","<br>"),
                annotation_position="top left",
                annotation_font=dict(size=8, color="#4a5568"),
            )
        except: pass

    return _al(fig,
        title=dict(text="Global Infection Rate Timeline", font=dict(size=14, color="#f0f4f8")),
        yaxis_title="Fraction Infected", height=420,
        xaxis_title="Date",
    )


def fig_region_infection_heatmap(sir_states, tickers, regions):
    all_regions = sorted(set(regions.values()))
    all_dates   = sir_states.index

    # Monthly resample for readability
    monthly = []
    for start in pd.date_range(all_dates[0], all_dates[-1], freq="MS"):
        end = start + pd.offsets.MonthEnd(0)
        chunk = sir_states.loc[start:end]
        if chunk.empty: continue
        row = {"date": start}
        for reg in all_regions:
            cols = [t for t in tickers if regions.get(t) == reg and t in chunk.columns]
            row[reg] = float((chunk[cols] == 1).mean().mean()) if cols else 0.0
        monthly.append(row)

    df = pd.DataFrame(monthly).set_index("date")
    z  = df[all_regions].values.T

    fig = go.Figure(go.Heatmap(
        z=z, x=[str(d.date()) for d in df.index], y=all_regions,
        colorscale=GOLD_SCALE,
        colorbar=dict(
            title=dict(text="Inf Rate", font=dict(color="#94a3b8", size=10)),
            tickfont=dict(color="#94a3b8"),
        ),
        hovertemplate="Region: %{y}<br>Month: %{x}<br>Rate: %{z:.3f}<extra></extra>",
    ))
    return _al(fig,
        title=dict(text="Regional Infection Rate Heatmap (Monthly)", font=dict(size=14, color="#f0f4f8")),
        height=380,
    )


def fig_tail_heatmap(tickers, lam, sectors):
    order = sorted(range(len(tickers)), key=lambda i: sectors.get(tickers[i], "ZZ"))
    st_   = [tickers[i] for i in order]
    sl    = lam[np.ix_(order, order)].copy().astype("float64")
    np.fill_diagonal(sl, np.nan)
    show  = len(st_) <= 80

    fig = go.Figure(go.Heatmap(
        z=sl, x=st_ if show else None, y=st_ if show else None,
        colorscale=GOLD_SCALE,
        colorbar=dict(
            title=dict(text="λ", font=dict(color="#94a3b8", size=12, family="Space Mono")),
            tickfont=dict(color="#94a3b8"),
        ),
        hoverongaps=False,
        hovertemplate="i=%{y}<br>j=%{x}<br>λ=%{z:.4f}<extra></extra>",
    ))
    return _al(fig,
        title=dict(text="Pairwise Tail Dependence Matrix (EVT)", font=dict(size=14, color="#f0f4f8")),
        height=620,
    )


def fig_network(tickers, mat, title, regions, sectors):
    G = nx.from_numpy_array(mat)
    G.remove_nodes_from(list(nx.isolates(G)))
    if not G.nodes:
        return _al(go.Figure(), title=title, height=520)

    pos   = nx.spring_layout(G, seed=42, k=1.8/max(np.sqrt(len(G)),1))
    ex, ey = [], []
    for u, v in G.edges():
        x0,y0=pos[u]; x1,y1=pos[v]
        ex+=[x0,x1,None]; ey+=[y0,y1,None]

    nl    = list(G.nodes)
    nc    = [REGION_COLORS.get(regions.get(tickers[n],"") if n<len(tickers) else "","#94a3b8") for n in nl]
    nt    = [tickers[n] if n<len(tickers) else str(n) for n in nl]
    sizes = [8 + G.degree(n)*1.1 for n in nl]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ex, y=ey, mode="lines",
        line=dict(color="rgba(99,130,170,0.12)", width=0.6),
        hoverinfo="none",
    ))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nl], y=[pos[n][1] for n in nl],
        mode="markers+text" if len(nl)<=60 else "markers",
        text=nt, textposition="top center",
        textfont=dict(size=7, color="#4a5568"),
        marker=dict(color=nc, size=sizes, line=dict(width=1, color="rgba(255,255,255,0.15)"), opacity=0.92),
        hovertext=[f"{t} | {regions.get(t,'?')} | {sectors.get(t,'?')}" for t in nt],
        hoverinfo="text",
    ))
    xax = dict(**_LAYOUT["xaxis"], showgrid=False, zeroline=False, showticklabels=False)
    yax = dict(**_LAYOUT["yaxis"], showgrid=False, zeroline=False, showticklabels=False)
    return _al(fig,
        title=dict(text=title.replace("_"," ").title(), font=dict(size=14, color="#f0f4f8")),
        showlegend=False, height=520, xaxis=xax, yaxis=yax,
    )


def fig_region_network(tickers, mat, regions):
    """Aggregate network by region with bubble sizes."""
    all_reg = sorted(set(regions.values()))
    reg_idx = {r: i for i, r in enumerate(all_reg)}
    n_reg   = len(all_reg)
    reg_mat = np.zeros((n_reg, n_reg), "float32")

    for i, ti in enumerate(tickers):
        for j, tj in enumerate(tickers):
            if i >= j: continue
            ri = reg_idx.get(regions.get(ti,""), None)
            rj = reg_idx.get(regions.get(tj,""), None)
            if ri is not None and rj is not None and ri != rj:
                reg_mat[ri, rj] += mat[i, j]
                reg_mat[rj, ri] += mat[i, j]

    G   = nx.from_numpy_array(reg_mat)
    pos = nx.circular_layout(G)
    ex, ey = [], []
    ew = []
    for u, v, d in G.edges(data=True):
        x0,y0=pos[u]; x1,y1=pos[v]
        ex+=[x0,x1,None]; ey+=[y0,y1,None]
        ew.append(d.get("weight",0))

    node_labels = all_reg
    nc    = [REGION_COLORS.get(r, "#94a3b8") for r in all_reg]
    sizes = [15 + G.degree(i)*4 for i in range(n_reg)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ex, y=ey, mode="lines",
        line=dict(color="rgba(201,168,76,0.2)", width=1.5),
        hoverinfo="none",
    ))
    fig.add_trace(go.Scatter(
        x=[pos[i][0] for i in range(n_reg)],
        y=[pos[i][1] for i in range(n_reg)],
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        textfont=dict(size=9, color="#f0f4f8", family="Space Mono"),
        marker=dict(color=nc, size=sizes, line=dict(width=2, color="rgba(255,255,255,0.2)")),
        hovertext=[f"{r}: {G.degree(reg_idx[r])} connections" for r in all_reg],
        hoverinfo="text",
    ))
    xax = dict(**_LAYOUT["xaxis"], showgrid=False, zeroline=False, showticklabels=False)
    yax = dict(**_LAYOUT["yaxis"], showgrid=False, zeroline=False, showticklabels=False)
    return _al(fig,
        title=dict(text="Region-Level Contagion Network", font=dict(size=14, color="#f0f4f8")),
        showlegend=False, height=480, xaxis=xax, yaxis=yax,
    )


def fig_crisis_predictions(results):
    n = len(results)
    if not n: return None
    fig = make_subplots(rows=n, cols=1,
        subplot_titles=list(results.keys()), vertical_spacing=0.06)
    for i, (cname, res) in enumerate(results.items(), 1):
        dl = [str(x.date()) for x in res["dates"]]
        p  = res["predicted_I"]; ps = res["predicted_I_std"]; a = res["actual_I"]
        fig.add_trace(go.Scatter(x=dl,y=(p+2*ps).tolist(),fill=None,
            line=dict(color="rgba(0,0,0,0)"),showlegend=False),row=i,col=1)
        fig.add_trace(go.Scatter(x=dl,y=(p-2*ps).tolist(),fill="tonexty",
            fillcolor="rgba(201,168,76,0.08)",line=dict(color="rgba(0,0,0,0)"),
            name="95% CI",showlegend=(i==1)),row=i,col=1)
        fig.add_trace(go.Scatter(x=dl,y=p.tolist(),
            line=dict(color="#c9a84c",width=2.5),
            name="Predicted",showlegend=(i==1)),row=i,col=1)
        fig.add_trace(go.Scatter(x=dl,y=a.tolist(),
            line=dict(color="#ff6b6b",width=2.5,dash="dot"),
            name="Actual",showlegend=(i==1)),row=i,col=1)
    return _al(fig,
        title=dict(text="SIR Multiplex — Crisis Predictions vs Actual",font=dict(size=14,color="#f0f4f8")),
        height=380*n,
    )


def fig_weights_bar(weights, regions, sectors):
    top = weights.sort_values(ascending=False).head(25)
    colors = [REGION_COLORS.get(regions.get(t,""),"#94a3b8") for t in top.index]
    fig = go.Figure(go.Bar(
        x=top.values*100, y=top.index, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="%{y}: %{x:.3f}%<extra></extra>",
    ))
    return _al(fig,
        title=dict(text="Optimal Portfolio Weights — Top 25 Holdings", font=dict(size=14,color="#f0f4f8")),
        xaxis_title="Weight (%)",
        yaxis=dict(**_LAYOUT["yaxis"], autorange="reversed"),
        height=580,
    )


def fig_region_alloc_donut(region_alloc):
    labels = list(region_alloc.keys())
    values = [region_alloc[l]*100 for l in labels]
    colors = [REGION_COLORS.get(l,"#94a3b8") for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#0d1117", width=2)),
        textfont=dict(family="Space Mono", size=9, color="#f0f4f8"),
        hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
    ))
    fig.add_annotation(text="Region<br>Mix", x=0.5, y=0.5,
        font=dict(size=11, color="#c9a84c", family="Space Mono"), showarrow=False)
    return _al(fig, title=dict(text="Regional Allocation", font=dict(size=14,color="#f0f4f8")),
        height=380, showlegend=True,
        legend=dict(bgcolor="rgba(22,29,39,0.9)", bordercolor="rgba(99,130,170,0.2)", borderwidth=1),
    )


def fig_sector_alloc_donut(sector_alloc):
    labels = list(sector_alloc.keys())
    values = [sector_alloc[l]*100 for l in labels]
    colors = [SECTOR_COLORS.get(l,"#94a3b8") for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.55,
        marker=dict(colors=colors, line=dict(color="#0d1117", width=2)),
        textfont=dict(family="Space Mono", size=9, color="#f0f4f8"),
        hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
    ))
    fig.add_annotation(text="Sector<br>Mix", x=0.5, y=0.5,
        font=dict(size=11, color="#4fc3f7", family="Space Mono"), showarrow=False)
    return _al(fig, title=dict(text="Sector Allocation", font=dict(size=14,color="#f0f4f8")),
        height=380, showlegend=True,
    )


def fig_portfolio_perf(rb_res):
    ps = rb_res["port_series"] / rb_res["port_series"].iloc[0]
    bs = rb_res["bench_series"] / rb_res["bench_series"].iloc[0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.65,0.35], vertical_spacing=0.03)
    fig.add_trace(go.Scatter(x=ps.index,y=ps.values,
        line=dict(color="#c9a84c",width=2.5), name="Contagion-Adjusted Portfolio"), row=1,col=1)
    fig.add_trace(go.Scatter(x=bs.index,y=bs.values,
        line=dict(color="#4fc3f7",width=1.5,dash="dot"), name="Equal-Weight Benchmark"), row=1,col=1)
    act    = ps - bs
    colors = ["#4ade80" if v>=0 else "#ff6b6b" for v in act.values]
    fig.add_trace(go.Bar(x=act.index,y=act.values,
        marker_color=colors, opacity=0.7, name="Active Return"), row=2,col=1)
    _al(fig,
        title=dict(text="Portfolio Performance vs Benchmark",font=dict(size=14,color="#f0f4f8")),
        height=560,
    )
    fig.update_yaxes(title_text="Normalised NAV",row=1,col=1,
        title_font=dict(size=9,color="#94a3b8"))
    fig.update_yaxes(title_text="Active Return",row=2,col=1,
        title_font=dict(size=9,color="#94a3b8"))
    return fig


def fig_te_rebalance(rb_res, te_thr):
    te  = rb_res["te_series"].rolling(5).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=te.index, y=te.values*100,
        fill="tozeroy", fillcolor="rgba(79,195,247,0.07)",
        line=dict(color="#4fc3f7",width=2.2), name="Tracking Error",
        hovertemplate="Date: %{x|%Y-%m-%d}<br>TE: %{y:.3f}%<extra></extra>",
    ))
    for ev in rb_res["rebal_events"]:
        col = "#c9a84c" if ev["type"]=="Scheduled" else "#ff6b6b"
        fig.add_vline(x=str(ev["date"]),line=dict(color=col,width=0.8,dash="dot"))
    fig.add_hline(y=te_thr*100,line=dict(color="#ff6b6b",width=1.5,dash="dash"),
        annotation_text=f"TE Trigger {te_thr*100:.1f}%",
        annotation_font=dict(color="#ff6b6b",size=9))
    return _al(fig,
        title=dict(text="Tracking Error + Rebalance Events",font=dict(size=14,color="#f0f4f8")),
        yaxis_title="TE Annualised (%)", height=380,
    )


def fig_drawdown(rb_res):
    ps   = rb_res["port_series"]
    bs   = rb_res["bench_series"]
    p_dd = (ps - ps.cummax())/(ps.cummax()+1e-12)*100
    b_dd = (bs - bs.cummax())/(bs.cummax()+1e-12)*100
    fig  = go.Figure()
    fig.add_trace(go.Scatter(x=p_dd.index,y=p_dd.values,fill="tozeroy",
        fillcolor="rgba(255,107,107,0.07)",
        line=dict(color="#ff6b6b",width=2),name="Portfolio"))
    fig.add_trace(go.Scatter(x=b_dd.index,y=b_dd.values,fill="tozeroy",
        fillcolor="rgba(79,195,247,0.05)",
        line=dict(color="#4fc3f7",width=1.5,dash="dot"),name="Benchmark"))
    return _al(fig,
        title=dict(text="Drawdown Comparison",font=dict(size=14,color="#f0f4f8")),
        yaxis_title="Drawdown (%)", height=380,
    )


def fig_risk_scores(risk_scores, regions, top_n=30):
    top = risk_scores.sort_values(ascending=False).head(top_n)
    colors = [REGION_COLORS.get(regions.get(t,""),"#94a3b8") for t in top.index]
    fig = go.Figure(go.Bar(
        x=top.index, y=top.values,
        marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="%{x}: risk=%{y:.4f}<extra></extra>",
    ))
    return _al(fig,
        title=dict(text=f"Top {top_n} Contagion Risk Scores (by Firm)",font=dict(size=14,color="#f0f4f8")),
        yaxis_title="Risk Score", height=400,
    )


def fig_sector_infection_bar(sir_states, tickers, sectors, crises):
    rows = []
    for cname, (cs, ce) in crises.items():
        try:
            chunk = sir_states.loc[cs:ce]
            if chunk.empty: continue
            for sec in set(sectors.values()):
                cols = [t for t in tickers if sectors.get(t)==sec and t in chunk.columns]
                if cols:
                    rows.append({"crisis":cname,"sector":sec,
                                 "infection":(chunk[cols]==1).mean().mean()})
        except: pass
    if not rows: return None
    df  = pd.DataFrame(rows)
    fig = px.bar(df, x="sector", y="infection", color="crisis",
        barmode="group",
        color_discrete_sequence=["#c9a84c","#4fc3f7","#a78bfa","#ff6b6b"],
    )
    return _al(fig,
        title=dict(text="Sector Infection Rate by Crisis Period",font=dict(size=14,color="#f0f4f8")),
        yaxis_title="Mean Infection Rate", height=420,
    )


def fig_rolling_correlation_matrix(log_returns, regions, n_top=15):
    """Rolling 60-day avg correlation by region pair."""
    recent = log_returns.iloc[-252:]
    corr   = recent.corr()
    all_reg = sorted(set(regions.values()))
    n_reg   = len(all_reg)
    reg_corr = np.zeros((n_reg, n_reg))
    for i, ri in enumerate(all_reg):
        for j, rj in enumerate(all_reg):
            ci = [t for t in recent.columns if regions.get(t)==ri]
            cj = [t for t in recent.columns if regions.get(t)==rj]
            if ci and cj:
                sub = corr.loc[ci, cj].values
                reg_corr[i,j] = sub.mean()

    fig = go.Figure(go.Heatmap(
        z=reg_corr, x=all_reg, y=all_reg,
        colorscale=GOLD_SCALE,
        colorbar=dict(
            title=dict(text="ρ", font=dict(color="#94a3b8",size=12)),
            tickfont=dict(color="#94a3b8"),
        ),
        hovertemplate="i=%{y}<br>j=%{x}<br>ρ=%{z:.3f}<extra></extra>",
    ))
    return _al(fig,
        title=dict(text="Cross-Region Correlation Matrix (1-Year)",font=dict(size=14,color="#f0f4f8")),
        height=440,
    )


# =============================================================================
#  UI HELPERS
# =============================================================================
def render_hero():
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">⬡ Global Agentic AI Platform · v3.0</div>
        <div class="hero-title">Fin<span>Contagion</span> AI</div>
        <div class="hero-subtitle">Multiplex SIR · EVT Tail Dependence · Global Region Network · Autonomous Portfolio Rebalancing</div>
        <div class="hero-tags">
            <span class="tag tag-gold">Multiplex SIR</span>
            <span class="tag tag-cyan">EVT Tail Dep</span>
            <span class="tag tag-violet">MLE Estimation</span>
            <span class="tag tag-emerald">Monte Carlo</span>
            <span class="tag tag-coral">Contagion Rebalancing</span>
            <span class="tag tag-gold">8 Autonomous Agents</span>
            <span class="tag tag-cyan">Global Universe</span>
        </div>
        <div class="hero-geo">⬡ ⬡ ⬡</div>
    </div>
    """, unsafe_allow_html=True)


def sec(num, title):
    st.markdown(f"""
    <div class="sec-hdr">
        <span class="sec-hdr-num">{num}</span>
        <span class="sec-hdr-title">{title}</span>
    </div>
    """, unsafe_allow_html=True)


def mcard(label, val, color=""):
    return (f'<div class="m-card">'
            f'<div class="m-val {color}">{val}</div>'
            f'<div class="m-lbl">{label}</div>'
            f'</div>')


def render_log():
    if "agent_logs" in ss and ss.agent_logs:
        html = "<br>".join(ss.agent_logs[-100:])
        st.markdown(f'<div class="alog">{html}</div>', unsafe_allow_html=True)


# =============================================================================
#  TABS
# =============================================================================

# ── TAB 1: INPUTS ────────────────────────────────────────────
def tab_inputs():
    sec("01", "Universe & Pipeline Configuration")

    st.markdown("""
    <div class="info-box">
        Configure the global universe, date range, contagion parameters, and portfolio constraints.
        All settings feed directly into the 8 autonomous agents in the pipeline.
    </div>
    """, unsafe_allow_html=True)

    # ── Region selector ──
    st.markdown('<div class="sec-hdr-title" style="margin:20px 0 10px;color:#c9a84c;">① Select Regions</div>', unsafe_allow_html=True)
    all_regions = sorted(set(v["region"] for v in GLOBAL_UNIVERSE.values()))
    sel_regions = st.multiselect(
        "Regions to include in the universe",
        all_regions,
        default=["USA","India","UK","Europe","Japan","China","AsiaPacific"],
        key="sel_regions",
    )

    # Show region badge breakdown
    badges = ""
    for r in all_regions:
        cnt  = sum(1 for v in GLOBAL_UNIVERSE.values() if v["region"]==r)
        col  = REGION_COLORS.get(r,"#94a3b8")
        sel  = r in sel_regions
        badges += (f'<span class="rbadge" style="background:{col}22;border:1px solid {col}55;'
                   f'color:{col if sel else "#4a5568"};">'
                   f'{r} ({cnt})</span>')
    st.markdown(f'<div style="margin:8px 0;">{badges}</div>', unsafe_allow_html=True)

    # ── Ticker picker ──
    available = [t for t, v in GLOBAL_UNIVERSE.items() if v["region"] in sel_regions]
    default_sel = [t for t in DEFAULT_TICKERS if t in available]

    sel_tickers = st.multiselect(
        "Fine-tune ticker selection (auto-filtered by region)",
        available,
        default=default_sel,
        key="sel_tickers",
    )
    st.caption(f"{len(sel_tickers)} tickers selected from {len(sel_regions)} regions")

    st.divider()

    # ── Date & Data ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-hdr-title" style="margin:0 0 12px;color:#c9a84c;">② Date Range</div>', unsafe_allow_html=True)
        start_date = st.date_input("Start Date", value=datetime(2015,1,1), key="p_start")
        end_date   = st.date_input("End Date",   value=datetime(2024,12,31), key="p_end")
        mc_runs    = st.slider("Monte Carlo Runs", 100, 1000, 300, 50, key="mc_runs")
        pred_win   = st.slider("Prediction Window (days)", 15, 90, 30, 5, key="pred_win")

    with col2:
        st.markdown('<div class="sec-hdr-title" style="margin:0 0 12px;color:#c9a84c;">③ Contagion Parameters</div>', unsafe_allow_html=True)
        vol_window = st.slider("Volatility Window (days)",    5,  60, 21, key="vol_win")
        vol_pct    = st.slider("Infection Vol Percentile",   70,  98, 90, key="vol_pct")
        tail_pct   = st.slider("EVT Tail Percentile",        80,  98, 95, key="tail_pct")
        pmfg_frac  = st.slider("PMFG Network Density",     0.05, 0.50, 0.15, key="pmfg_frac")

    st.divider()

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="sec-hdr-title" style="margin:0 0 12px;color:#c9a84c;">④ Portfolio Constraints</div>', unsafe_allow_html=True)
        max_weight  = st.slider("Max Single-Stock Weight (%)", 1, 20, 8, key="max_w") / 100
        min_weight  = st.slider("Min Single-Stock Weight (%)", 0.1, 2.0, 0.5, key="min_w") / 100
        max_region  = st.slider("Max Regional Allocation (%)", 10, 80, 40, key="max_reg") / 100
        risk_av     = st.slider("Risk Aversion λ", 0.5, 5.0, 2.0, 0.1, key="risk_av")

    with col4:
        st.markdown('<div class="sec-hdr-title" style="margin:0 0 12px;color:#c9a84c;">⑤ Rebalancing Rules</div>', unsafe_allow_html=True)
        te_trigger = st.slider("TE Trigger (%)", 0.5, 5.0, 1.5, 0.1, key="te_trig") / 100
        rebal_freq = st.selectbox("Scheduled Rebalance Frequency",
                                  {"Monthly (21d)":21,"Quarterly (63d)":63,"Semi-Annual (126d)":126},
                                  key="rebal_freq")
        freq_map   = {"Monthly (21d)":21,"Quarterly (63d)":63,"Semi-Annual (126d)":126}
        lookback   = st.slider("Optimization Lookback (days)", 30, 252, 60, key="lookback")

    st.divider()

    col5, _ = st.columns([2,1])
    with col5:
        st.markdown('<div class="sec-hdr-title" style="margin:0 0 12px;color:#c9a84c;">⑥ Crisis Periods</div>', unsafe_allow_html=True)
        ALL_CRISES = {
            "GFC_2008":           ("2008-09-01","2009-06-30"),
            "EuroDebt_2011":      ("2011-07-01","2012-06-30"),
            "ChinaShock_2015":    ("2015-06-01","2016-02-29"),
            "COVID_2020":         ("2020-02-20","2020-05-31"),
            "RussiaUkraine_2022": ("2022-02-20","2022-06-30"),
            "Inflation_2022":     ("2022-06-01","2022-12-31"),
        }
        sel_crises = st.multiselect("Select crises to fit & predict",
                                    list(ALL_CRISES.keys()),
                                    default=["COVID_2020","GFC_2008","RussiaUkraine_2022"],
                                    key="sel_crises")

    # Save config to session state
    ss.pipeline_cfg = {
        "tickers":    sel_tickers,
        "start":      str(start_date),
        "end":        str(end_date),
        "mc_runs":    mc_runs,
        "pred_win":   pred_win,
        "vol_window": vol_window,
        "vol_pct":    float(vol_pct),
        "tail_pct":   float(tail_pct),
        "pmfg_frac":  pmfg_frac,
        "max_weight": max_weight,
        "min_weight": min_weight,
        "max_region": max_region,
        "risk_aversion": risk_av,
        "te_trigger": te_trigger,
        "rebal_freq": freq_map.get(rebal_freq, 21),
        "lookback":   lookback,
        "crises":     {k: ALL_CRISES[k] for k in sel_crises},
    }

    st.success(f"✓ Configuration saved — {len(sel_tickers)} tickers | {len(sel_crises)} crises | Ready to run.")


# ── TAB 2: PIPELINE ──────────────────────────────────────────
def tab_pipeline():
    sec("02", "Agentic AI Pipeline Execution")

    if "pipeline_cfg" not in ss:
        st.warning("Configure the pipeline in the **Inputs** tab first.")
        return

    cfg = ss.pipeline_cfg
    if len(cfg.get("tickers",[])) < 5:
        st.error("Select at least 5 tickers.")
        return

    col_l, col_r = st.columns([1,2])
    with col_l:
        st.markdown(f"""
        <div class="info-box">
            <strong style="color:#c9a84c;">Current Config</strong><br>
            Tickers: {len(cfg['tickers'])}<br>
            Date range: {cfg['start']} → {cfg['end']}<br>
            Monte Carlo: {cfg['mc_runs']} runs<br>
            Crises: {len(cfg['crises'])} periods
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        run = st.button("⬡  EXECUTE ALL 8 AGENTS", use_container_width=True, key="run_pipeline")

    if not run and "pipeline_res" not in ss:
        st.markdown("""
        <div class="info-box">
        Click <strong style="color:#c9a84c;">EXECUTE ALL 8 AGENTS</strong> to launch the full autonomous pipeline.
        All agents log their activity in real time in the sidebar.
        </div>
        """, unsafe_allow_html=True)
        return

    if run:
        if "agent_logs" not in ss: ss.agent_logs = []
        ss.agent_logs = []

        steps = [
            ("Agent 1 · DataAgent",        "Downloading global price data"),
            ("Agent 2 · InfectionAgent",    "Computing rolling SIR states"),
            ("Agent 3 · EVTAgent",          "Building tail dependence matrix"),
            ("Agent 4 · NetworkAgent",      "Constructing 5-layer multiplex"),
            ("Agent 5 · EstimationAgent",   "MLE calibration (per crisis)"),
            ("Agent 6 · SIRAgent",          "Monte Carlo forward simulation"),
            ("Agent 7 · PredictionAgent",   "Crisis-period trajectory fitting"),
            ("Agent 8 · RebalancingAgent",  "Contagion-adjusted optimization"),
        ]
        placeholders = []
        for s, d in steps:
            ph = st.empty()
            ph.markdown(
                f'<div class="step-row"><span class="step-dot"></span>'
                f'<strong style="color:#c9a84c;">{s}</strong> — <span>{d}</span></div>',
                unsafe_allow_html=True,
            )
            placeholders.append((ph, s, d))

        def mark(i, state="done"):
            s, d = placeholders[i][1], placeholders[i][2]
            dot  = f'step-dot {"done" if state=="done" else "err"}'
            placeholders[i][0].markdown(
                f'<div class="step-row"><span class="{dot}"></span>'
                f'<strong style="color:#c9a84c;">{s}</strong> — <span style="color:#4ade80;">{d} ✓</span></div>',
                unsafe_allow_html=True,
            )

        try:
            # Agent 1
            data = DataAgent().run(cfg["tickers"], cfg["start"], cfg["end"])
            mark(0)

            # Agent 2
            inf_data = InfectionAgent().run(data["log_returns"], cfg["vol_window"], cfg["vol_pct"])
            mark(1)

            # Agent 3
            lam = EVTAgent().run(data["log_returns"], cfg["tail_pct"])
            mark(2)

            # Agent 4
            net_data = NetworkAgent().run(
                data["tickers"], data["regions"], data["sectors"], lam, cfg["pmfg_frac"]
            )
            mark(3)

            # Agents 5–7 (inside PredictionAgent)
            mark(4)  # Estimation
            mark(5)  # SIR
            preds = PredictionAgent().run(
                inf_data["sir_states"], net_data["layers"],
                cfg["crises"], pred_window=cfg["pred_win"], mc_runs=cfg["mc_runs"]
            )
            mark(6)

            # Agent 8
            rb_res = RebalancingAgent().run(
                log_returns=data["log_returns"],
                tickers=data["tickers"],
                regions=data["regions"],
                sectors=data["sectors"],
                sir_states=inf_data["sir_states"],
                infection_rate=inf_data["infection_rate"],
                lam=lam,
                cfg={
                    "max_weight":    cfg["max_weight"],
                    "min_weight":    cfg["min_weight"],
                    "max_region":    cfg["max_region"],
                    "risk_aversion": cfg["risk_aversion"],
                    "te_trigger":    cfg["te_trigger"],
                    "rebal_freq":    cfg["rebal_freq"],
                    "lookback":      cfg["lookback"],
                },
            )
            mark(7)

            ss.pipeline_res = {
                "data": data, "inf_data": inf_data, "lam": lam,
                "net_data": net_data, "preds": preds, "rb_res": rb_res,
                "cfg": cfg,
            }
            st.success("⬡ All 8 agents completed successfully. Switch to result tabs.")

        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.code(traceback.format_exc())

    if "pipeline_res" in ss:
        res = ss.pipeline_res
        s   = res["rb_res"]["summary"]
        data = res["data"]

        st.markdown("---")
        sec("KPI", "Key Performance Indicators")
        rc  = "emerald" if s["ann_return"]>0 else "coral"
        irc = "emerald" if s["info_ratio"]>0  else "coral"
        cards = [
            mcard("Firms in Universe",   str(len(data["tickers"])),          "gold"),
            mcard("Trading Days",        str(len(data["prices"])),            "cyan"),
            mcard("Regions Covered",     str(len(data["region_counts"])),     "violet"),
            mcard("Ann Return (Port)",   f"{s['ann_return']*100:+.2f}%",      rc),
            mcard("Ann Return (Bench)",  f"{s['ann_return_bench']*100:+.2f}%",""),
            mcard("Tracking Error",      f"{s['tracking_error']*100:.3f}%",  "cyan"),
            mcard("Sharpe Ratio",        f"{s['sharpe']:.3f}",               "gold"),
            mcard("Info Ratio",          f"{s['info_ratio']:.3f}",           irc),
            mcard("Max Drawdown",        f"{s['max_drawdown']*100:.2f}%",    "coral"),
            mcard("Rebalance Events",    str(s["n_rebalances"]),              "violet"),
        ]
        st.markdown('<div class="m-grid">'+"".join(cards)+"</div>", unsafe_allow_html=True)


# ── TAB 3: CONTAGION ─────────────────────────────────────────
def tab_contagion():
    sec("03", "Financial Contagion Analysis")

    if "pipeline_res" not in ss:
        st.info("Run the pipeline first (Agent Pipeline tab).")
        return

    res     = ss.pipeline_res
    data    = res["data"]
    inf     = res["inf_data"]
    lam     = res["lam"]
    net     = res["net_data"]
    preds   = res["preds"]
    cfg     = res["cfg"]
    tickers = data["tickers"]
    regions = data["regions"]
    sectors = data["sectors"]

    t1, t2, t3, t4, t5 = st.tabs([
        "Infection Timeline",
        "Regional Heatmap",
        "Cross-Region Correlation",
        "Sector Breakdown",
        "Crisis Predictions",
    ])

    with t1:
        st.plotly_chart(fig_infection_timeline(inf["infection_rate"], cfg["crises"]),
                        use_container_width=True)

    with t2:
        st.plotly_chart(fig_region_infection_heatmap(inf["sir_states"], tickers, regions),
                        use_container_width=True)

    with t3:
        st.plotly_chart(fig_rolling_correlation_matrix(data["log_returns"], regions),
                        use_container_width=True)

    with t4:
        f = fig_sector_infection_bar(inf["sir_states"], tickers, sectors, cfg["crises"])
        if f: st.plotly_chart(f, use_container_width=True)
        else: st.info("Select crisis periods in the Inputs tab.")

    with t5:
        if preds:
            fp = fig_crisis_predictions(preds)
            if fp: st.plotly_chart(fp, use_container_width=True)
            rows = [{
                "Crisis":      cn,
                "MAE":         f"{r['mae']:.4f}",
                "Correlation": f"{r['correlation']:.4f}",
                "Gamma":       f"{r['gamma']:.4f}",
                **{f"β_{k}":f"{v:.5f}" for k,v in r["betas"].items()},
            } for cn,r in preds.items()]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No crisis predictions — check date range vs crisis periods.")


# ── TAB 4: NETWORK ───────────────────────────────────────────
def tab_network():
    sec("04", "Multiplex Network Visualization")

    if "pipeline_res" not in ss:
        st.info("Run the pipeline first.")
        return

    res     = ss.pipeline_res
    data    = res["data"]
    lam     = res["lam"]
    net     = res["net_data"]
    tickers = data["tickers"]
    regions = data["regions"]
    sectors = data["sectors"]

    c1, c2 = st.columns([2, 1])
    with c1:
        t1, t2, t3 = st.tabs(["Firm-Level Network","Region-Level Network","Tail Heatmap"])
        with t1:
            layer_sel = st.selectbox("Layer", list(net["layers"].keys()), key="net_layer")
            st.plotly_chart(
                fig_network(tickers, net["layers"][layer_sel], layer_sel, regions, sectors),
                use_container_width=True,
            )
        with t2:
            st.plotly_chart(
                fig_region_network(tickers, net["layers"]["tail_dependence"], regions),
                use_container_width=True,
            )
        with t3:
            st.plotly_chart(fig_tail_heatmap(tickers, lam, sectors), use_container_width=True)

    with c2:
        sec("", "Region Legend")
        for r, c in REGION_COLORS.items():
            cnt = data["region_counts"].get(r, 0)
            if cnt:
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
                    f'<span style="width:10px;height:10px;border-radius:50%;background:{c};flex-shrink:0;"></span>'
                    f'<span style="font-family:Space Mono;font-size:0.65rem;color:#94a3b8;">{r}</span>'
                    f'<span style="font-family:Space Mono;font-size:0.6rem;color:#4a5568;margin-left:auto;">{cnt}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        sec("", "Sector Legend")
        for s, c in SECTOR_COLORS.items():
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
                f'<span style="width:8px;height:8px;border-radius:2px;background:{c};flex-shrink:0;"></span>'
                f'<span style="font-family:Space Mono;font-size:0.62rem;color:#94a3b8;">{s}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ── TAB 5: PORTFOLIO ─────────────────────────────────────────
def tab_portfolio():
    sec("05", "Contagion-Adjusted Portfolio & Rebalancing")

    if "pipeline_res" not in ss:
        st.info("Run the pipeline first.")
        return

    res     = ss.pipeline_res
    rb_res  = res["rb_res"]
    data    = res["data"]
    regions = data["regions"]
    sectors = data["sectors"]
    cfg     = res["cfg"]

    t1, t2, t3, t4, t5 = st.tabs([
        "Portfolio Weights",
        "Allocation Mix",
        "Performance",
        "Tracking Error",
        "Drawdown",
    ])

    with t1:
        sec("", "Optimal Holdings")
        st.plotly_chart(fig_weights_bar(rb_res["weights"], regions, sectors),
                        use_container_width=True)

        sec("", "Full Weight Table")
        wdf = rb_res["weights"].sort_values(ascending=False).reset_index()
        wdf.columns = ["Ticker","Weight"]
        wdf["Region"] = wdf["Ticker"].map(regions)
        wdf["Sector"] = wdf["Ticker"].map(sectors)
        wdf["Risk Score"] = wdf["Ticker"].map(rb_res["risk_scores"]).round(4)
        wdf["Signal"]     = wdf["Ticker"].map(rb_res["signal_scores"]).round(4)
        wdf["Weight"]     = wdf["Weight"].map(lambda x: f"{x*100:.3f}%")
        st.dataframe(wdf, use_container_width=True, hide_index=True)

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig_region_alloc_donut(rb_res["region_alloc"]),
                            use_container_width=True)
        with c2:
            st.plotly_chart(fig_sector_alloc_donut(rb_res["sector_alloc"]),
                            use_container_width=True)

        sec("", "Regional Risk Scores")
        st.plotly_chart(fig_risk_scores(rb_res["risk_scores"], regions),
                        use_container_width=True)

    with t3:
        st.plotly_chart(fig_portfolio_perf(rb_res), use_container_width=True)

    with t4:
        st.plotly_chart(fig_te_rebalance(rb_res, cfg["te_trigger"]),
                        use_container_width=True)

        if rb_res["rebal_events"]:
            sec("", "Rebalance Event Log")
            rev_df = pd.DataFrame(rb_res["rebal_events"])
            rev_df["date"] = rev_df["date"].astype(str)
            rev_df["tracking_error"] = rev_df["tracking_error"].map(lambda x: f"{x*100:.3f}%")
            st.dataframe(rev_df, use_container_width=True, hide_index=True)

    with t5:
        st.plotly_chart(fig_drawdown(rb_res), use_container_width=True)


# ── TAB 6: ABOUT ─────────────────────────────────────────────
def tab_about():
    sec("06", "Architecture & Methodology")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="background:#161d27;border:1px solid rgba(99,130,170,0.15);border-radius:14px;padding:24px;margin-bottom:16px;">
            <div style="font-family:Syne,sans-serif;font-weight:800;color:#c9a84c;font-size:0.95rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:14px;">⬡ 8-Agent Pipeline</div>
            <div style="font-family:Space Mono,monospace;font-size:0.68rem;color:#94a3b8;line-height:2.4;">
                <span style="color:#c9a84c;">Agent 1</span> · DataAgent — Global yfinance price feed<br>
                <span style="color:#c9a84c;">Agent 2</span> · InfectionAgent — Rolling vol SIR states<br>
                <span style="color:#c9a84c;">Agent 3</span> · EVTAgent — Extreme Value tail dependence<br>
                <span style="color:#c9a84c;">Agent 4</span> · NetworkAgent — 5-layer multiplex graph<br>
                <span style="color:#c9a84c;">Agent 5</span> · EstimationAgent — Batch MLE calibration<br>
                <span style="color:#c9a84c;">Agent 6</span> · SIRAgent — Vectorised Monte Carlo SIR<br>
                <span style="color:#c9a84c;">Agent 7</span> · PredictionAgent — Crisis trajectory fit<br>
                <span style="color:#c9a84c;">Agent 8</span> · RebalancingAgent — QP portfolio optimizer
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background:#161d27;border:1px solid rgba(99,130,170,0.15);border-radius:14px;padding:24px;margin-bottom:16px;">
            <div style="font-family:Syne,sans-serif;font-weight:800;color:#4fc3f7;font-size:0.95rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:14px;">⬡ Global Universe</div>
            <div style="font-family:Space Mono,monospace;font-size:0.68rem;color:#94a3b8;line-height:2.4;">
                🇺🇸 USA — 33 firms (Tech, Finance, Energy...)<br>
                🇮🇳 India — 20 firms (NSE-listed Nifty50)<br>
                🇬🇧 UK — 10 firms (LSE-listed)<br>
                🇪🇺 Europe — 10 firms (XETRA, SIX, Euronext)<br>
                🇯🇵 Japan — 8 firms (TSE-listed)<br>
                🇨🇳 China — 6 firms (ADR-listed)<br>
                🌏 AsiaPacific — 5 firms (KRX, ASX)
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:#161d27;border:1px solid rgba(99,130,170,0.15);border-radius:14px;padding:24px;margin-bottom:16px;">
            <div style="font-family:Syne,sans-serif;font-weight:800;color:#4ade80;font-size:0.95rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:14px;">⬡ Contagion Model</div>
            <div style="font-family:Space Mono,monospace;font-size:0.68rem;color:#94a3b8;line-height:2.4;">
                <strong style="color:#f0f4f8;">SIR States</strong> — Firm is S/I/R based on rolling<br>
                &nbsp;&nbsp;volatility exceeding a dynamic threshold.<br><br>
                <strong style="color:#f0f4f8;">EVT Tail Dependence</strong> — λ(i,j) = joint exceedance<br>
                &nbsp;&nbsp;probability above the {tail_pct}th percentile.<br><br>
                <strong style="color:#f0f4f8;">Multiplex Network</strong> — 5 layers capture different<br>
                &nbsp;&nbsp;contagion channels: tail, sector, region, geo-bloc, global.<br><br>
                <strong style="color:#f0f4f8;">MLE Calibration</strong> — L-BFGS-B optimises β per layer<br>
                &nbsp;&nbsp;and γ recovery rate from observed SIR transitions.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background:#161d27;border:1px solid rgba(99,130,170,0.15);border-radius:14px;padding:24px;margin-bottom:16px;">
            <div style="font-family:Syne,sans-serif;font-weight:800;color:#a78bfa;font-size:0.95rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:14px;">⬡ Installation</div>
            <div style="font-family:Space Mono,monospace;font-size:0.62rem;color:#94a3b8;line-height:2.4;background:#0d1117;border-radius:8px;padding:14px;">
                pip install streamlit yfinance<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;pandas numpy scipy<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;networkx plotly cvxpy<br><br>
                streamlit run fincontagion_ai.py
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
#  MAIN
# =============================================================================
def main():
    if "agent_logs" not in ss: ss.agent_logs = []

    render_hero()

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:10px 0 16px;border-bottom:1px solid rgba(99,130,170,0.15);margin-bottom:14px;">
            <div style="font-family:Space Mono,monospace;font-size:0.52rem;color:#4a5568;letter-spacing:4px;text-transform:uppercase;">Control Deck</div>
            <div style="font-family:Syne,sans-serif;font-weight:800;font-size:1.1rem;color:#c9a84c;margin-top:4px;">FinContagion AI</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="sb-sect">
            <div class="sb-lbl">Environment</div>
            <div style="font-family:Space Mono,monospace;font-size:0.62rem;color:#94a3b8;line-height:2.4;">
                cvxpy:  {'<span style="color:#4ade80;">✓ available</span>' if HAS_CVXPY else '<span style="color:#fb923c;">⚠ fallback</span>'}<br>
                pandas: <span style="color:#c9a84c;">{pd.__version__}</span><br>
                numpy:  <span style="color:#c9a84c;">{np.__version__}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if "pipeline_res" in ss:
            res = ss.pipeline_res
            st.markdown(f"""
            <div class="sb-sect">
                <div class="sb-lbl">Last Run</div>
                <div style="font-family:Space Mono,monospace;font-size:0.62rem;color:#94a3b8;line-height:2.4;">
                    Tickers: <span style="color:#c9a84c;">{len(res['data']['tickers'])}</span><br>
                    Regions: <span style="color:#4fc3f7;">{len(res['data']['region_counts'])}</span><br>
                    Crises:  <span style="color:#a78bfa;">{len(res['preds'])}</span><br>
                    Sharpe:  <span style="color:#4ade80;">{res['rb_res']['summary']['sharpe']:.3f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div style="font-family:Space Mono,monospace;font-size:0.52rem;color:#4a5568;text-transform:uppercase;letter-spacing:3px;margin:14px 0 8px;">
            Agent Log
        </div>
        """, unsafe_allow_html=True)
        render_log()

        if st.button("Clear Log", use_container_width=True):
            ss.agent_logs = []

    # ── Main Tabs ──
    t1, t2, t3, t4, t5, t6 = st.tabs([
        "⬡  Inputs",
        "⬡  Agent Pipeline",
        "⬡  Contagion",
        "⬡  Network",
        "⬡  Portfolio",
        "⬡  About",
    ])

    with t1: tab_inputs()
    with t2: tab_pipeline()
    with t3: tab_contagion()
    with t4: tab_network()
    with t5: tab_portfolio()
    with t6: tab_about()


if __name__ == "__main__":
    main()
