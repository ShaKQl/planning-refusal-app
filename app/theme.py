from __future__ import annotations

import html
from typing import Iterable

import matplotlib as mpl
import streamlit as st

INK, PAPER, SAND, MUTED, VERM, GREEN = "#1c1b19", "#ffffff", "#eef1ef", "#6b655b", "#c2410c", "#2f5d50"
BLUE, TEAL, WARM, GREY = GREEN, "#7a9a8e", VERM, "#b7ad9c"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,500;0,9..144,650;1,9..144,400&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --ink:#1c1b19; --paper:#ffffff; --sand:#eef1ef; --muted:#6b655b; --rule:rgba(28,27,25,.14); --verm:#c2410c; --green:#2f5d50;
        --serif:"Fraunces", "Iowan Old Style", "Palatino Linotype", Georgia, serif; --sans:"IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
        --mono:"IBM Plex Mono", "SFMono-Regular", Consolas, monospace; }
.stApp { background: var(--paper); color: var(--ink); }
.stApp, .stApp :where(p, li, label, input, textarea, button, td, th, a, small, [data-baseweb]) { font-family: var(--sans); }
.stApp :where(h1, h2, h3, h4) { font-family: var(--serif); color: var(--ink); letter-spacing: -.012em; font-weight: 500; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
a { color: var(--verm); }


@keyframes rise { from { opacity: 0; transform: translateY(10px) } to { opacity: 1; transform: none } }
@keyframes draw { from { transform: scaleX(0) } to { transform: scaleX(1) } }
@keyframes grow { from { width: 0 } }
@keyframes slide { from { left: 0 } }
@keyframes wipe { from { clip-path: inset(0 100% 0 0) } to { clip-path: inset(0 0 0 0) } }
[data-testid="stElementContainer"] { animation: rise .5s ease both; }
[data-testid="stElementContainer"]:nth-child(2) { animation-delay: .05s } [data-testid="stElementContainer"]:nth-child(3) { animation-delay: .1s }
[data-testid="stElementContainer"]:nth-child(4) { animation-delay: .15s } [data-testid="stElementContainer"]:nth-child(n+5) { animation-delay: .2s }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }


.masthead { border-top: 3px solid var(--ink); padding-top: 14px; margin-bottom: 26px; position: relative; }
.masthead::after { content: ""; position: absolute; left: 0; right: 0; bottom: -14px; border-bottom: 1px solid var(--rule); transform-origin: left; animation: draw .9s .15s cubic-bezier(.2,.7,.2,1) both; }
.eyebrow { font-family: var(--mono); font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.masthead h1 { font-family: var(--serif); font-weight: 450; font-size: clamp(2rem, 4.2vw, 3.1rem); line-height: 1.06; margin: .35rem 0 .7rem; padding: 0; max-width: 18em; font-variation-settings: "opsz" 144; }
.standfirst { font-size: 1.12rem; line-height: 1.55; max-width: 44em; color: #3c423f; margin: 0; }
.meta { font-family: var(--mono); font-size: .74rem; color: var(--muted); margin-top: 14px; letter-spacing: .02em; }
.meta span + span::before { content: "/"; margin: 0 10px; opacity: .5; }
.meta .live { color: var(--green); font-weight: 500; }


.ledger { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); border-top: 1px solid var(--ink); border-bottom: 1px solid var(--rule); margin: 8px 0 6px; }
.fig { padding: 14px 20px 14px 0; margin-right: 20px; border-right: 1px solid var(--rule); }
.fig:last-child { border-right: 0; margin-right: 0; }
.fig .label { font-family: var(--mono); font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.fig .value { font-family: var(--serif); font-size: 2.7rem; font-weight: 400; line-height: 1.05; margin: 6px 0 4px; font-variant-numeric: lining-nums tabular-nums; font-variation-settings: "opsz" 144; animation: wipe .9s cubic-bezier(.2,.7,.2,1) both; animation-delay: var(--delay, 0s); }
.fig .value small { font-size: 1.1rem; margin-left: 3px; color: var(--muted); }
.fig.accent .value { color: var(--verm); }
.fig .note { font-size: .8rem; color: var(--muted); line-height: 1.35; }


.section { display: grid; grid-template-columns: 2.2rem 1fr; align-items: baseline; border-top: 1px solid var(--rule); padding-top: 10px; margin: 34px 0 12px; }
.section .no { font-family: var(--mono); font-size: .74rem; color: var(--verm); }
.section h3 { font-family: var(--serif); font-size: 1.5rem; font-weight: 500; margin: 0; padding: 0; line-height: 1.2; }
.section small { grid-column: 2; color: var(--muted); font-size: .9rem; }
.note { margin: 12px 0; padding: 10px 0 0; border-top: 1px solid var(--rule); max-width: 46em; font-size: 1rem; line-height: 1.55; font-family: var(--serif); font-style: italic; font-weight: 400; color: #333a37; }
.note::before { content: attr(data-label); display: block; font-family: var(--mono); font-style: normal; font-size: .68rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
.note.caution::before { color: var(--verm); }


.bars { margin: 6px 0 14px; }
.bars .title { font-family: var(--mono); font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); padding-bottom: 6px; border-bottom: 1px solid var(--ink); margin-bottom: 4px; }
.bar-row { display: grid; grid-template-columns: minmax(110px, 200px) 1fr 58px; align-items: center; gap: 14px; padding: 5px 0; font-size: .88rem; border-bottom: 1px dotted var(--rule); }
.bar-row .name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bar-track { height: 6px; position: relative; }
.bar-fill { height: 6px; background: var(--ink); animation: grow 1s cubic-bezier(.2,.7,.2,1) both; animation-delay: var(--d, 0s); }
.bar-fill.warm { background: var(--verm); }
.bar-row .num { text-align: right; font-family: var(--mono); font-size: .8rem; font-variant-numeric: tabular-nums; }
.bar-row:hover .name { color: var(--verm); }
.bars .ref { font-family: var(--mono); font-size: .7rem; color: var(--muted); margin-top: 6px; }


.meter { margin: 10px 0 18px; padding: 16px 0 6px; border-top: 3px solid var(--ink); }
.meter .headline { font-family: var(--serif); font-size: 2.3rem; line-height: 1.1; font-weight: 400; margin: 0 0 4px; font-variation-settings: "opsz" 144; }
.meter .headline em { color: var(--verm); font-style: normal; }
.meter .verdict { font-family: var(--mono); font-size: .76rem; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); }
.scale { position: relative; height: 54px; margin: 22px 0 6px; }
.scale .axis { position: absolute; left: 0; right: 0; top: 26px; height: 1px; background: var(--ink); transform-origin: left; animation: draw .8s ease both; }
.scale .tick { position: absolute; top: 20px; width: 1px; height: 13px; background: var(--ink); }
.scale .tick span { position: absolute; top: 17px; left: -10px; font-family: var(--mono); font-size: .66rem; color: var(--muted); }
.scale .thr { position: absolute; top: 6px; width: 0; border-left: 1px dashed var(--verm); height: 40px; }
.scale .thr span { position: absolute; top: -4px; left: 6px; font-family: var(--mono); font-size: .66rem; color: var(--verm); white-space: nowrap; }
.scale .pin { position: absolute; top: 18px; width: 14px; height: 14px; margin-left: -7px; background: var(--ink); transform: rotate(45deg); animation: slide 1.2s cubic-bezier(.2,.7,.2,1) both; }
.scale .pin.high { background: var(--verm); }


[data-testid="stMetric"] { background: transparent; border-top: 1px solid var(--ink); padding: 8px 0 0; border-radius: 0; }
[data-testid="stMetricValue"] { font-family: var(--serif) !important; font-weight: 400 !important; }
[data-testid="stMetricLabel"] p { font-family: var(--mono) !important; font-size: .72rem !important; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }
.stTabs [data-baseweb="tab-list"] { gap: 26px; border-bottom: 1px solid var(--rule); }
.stTabs [data-baseweb="tab"] { padding: 6px 0; height: auto; background: transparent; color: var(--muted); font-weight: 500; }
.stTabs [data-baseweb="tab"]:hover { color: var(--ink); background: transparent; }
.stTabs [aria-selected="true"] { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--verm); height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 2px; border: 1px solid var(--ink); background: transparent; color: var(--ink); font-family: var(--mono); font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; padding: .55rem 1.2rem; transition: background .18s, color .18s, border-color .18s; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover { background: var(--verm); border-color: var(--verm); color: #fff; }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] { background: var(--ink); color: var(--paper); }
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover { background: var(--verm); border-color: var(--verm); color: #fff; }
[data-testid="stForm"] { border: 0; border-top: 3px solid var(--ink); border-radius: 0; background: transparent; padding: 14px 0 0; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 0; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--rule); border-radius: 0; }
[data-baseweb="select"] > div, [data-baseweb="input"], textarea, [data-baseweb="textarea"] { border-radius: 2px !important; background: #f8faf9 !important; }
.stAlert { border-radius: 2px; }
[data-testid="stCaptionContainer"] { color: var(--muted); font-size: .84rem; }
hr { border-color: var(--rule); }


[data-testid="stSidebar"] { background: var(--sand); border-right: 1px solid var(--rule); }
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a { border-radius: 0; margin: 0; padding: 7px 14px; border-bottom: 1px solid var(--rule); transition: padding .18s, color .18s; }
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover { padding-left: 20px; color: var(--verm); }
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] { background: transparent; font-weight: 600; color: var(--verm); }
.brand { padding: 4px 14px 10px; font-family: var(--serif); font-size: 1.15rem; line-height: 1.2; }
.brand span { display: block; font-family: var(--mono); font-size: .66rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); margin-top: 4px; }
.side-note { font-size: .78rem; color: var(--muted); line-height: 1.5; padding: 0 14px; }
</style>
"""


def setup() -> None:
    st.set_page_config(page_title="Planning refusal register", page_icon=":material/domain:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": INK, "axes.labelcolor": MUTED,
                         "axes.titleweight": "regular", "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titlepad": 10,
                         "font.family": "serif", "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#e2e6e4", "grid.linewidth": .7, "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
                         "legend.frameon": False, "axes.prop_cycle": mpl.cycler(color=[INK, VERM, GREEN, "#a08a5b", GREY, "#5b6b7f"]),
                         "ytick.left": False})


def hero(title: str, subtitle: str, chips: Iterable[str] = (), eyebrow: str = "Irish planning applications · 2023–2025", live: str = "") -> None:
    meta = "".join(f"<span>{html.escape(c)}</span>" for c in chips)
    if live:
        meta = f'<span class="live">{html.escape(live)}</span>' + meta
    st.markdown(f'<div class="masthead"><div class="eyebrow">{html.escape(eyebrow)}</div><h1>{html.escape(title)}</h1>'
                f'<p class="standfirst">{html.escape(subtitle)}</p><div class="meta">{meta}</div></div>', unsafe_allow_html=True)


def section(title: str, sub: str = "", no: str = "") -> None:
    st.markdown(f'<div class="section"><div class="no">{html.escape(no)}</div><h3>{html.escape(title)}</h3>'
                f'{f"<small>{html.escape(sub)}</small>" if sub else ""}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "") -> None:
    label = "Caution" if kind == "warn" else "Note"
    st.markdown(f'<div class="note {"caution" if kind == "warn" else ""}" data-label="{label}">{text}</div>', unsafe_allow_html=True)


def _format(value: float, decimals: int, unit: str) -> str:
    text = f"{value:,.{decimals}f}"
    return f"{text}<small>{html.escape(unit.strip())}</small>" if unit.strip() else text


def kpis(items: list[dict]) -> None:
    cells = []
    for n, it in enumerate(items):
        cells.append(f'<div class="fig {"accent" if it.get("warm") else ""}" style="--delay:{n * 0.1:.1f}s"><div class="label">{html.escape(it["label"])}</div>'
                     f'<div class="value">{_format(float(it["value"]), it.get("decimals", 0), it.get("unit", ""))}</div>'
                     f'<div class="note">{html.escape(it.get("note", ""))}</div></div>')
    st.markdown('<div class="ledger">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def bars(title: str, values, suffix: str = "%", fmt: str = "{:.1f}", warm_above: float | None = None, limit: int | None = None,
         reference: float | None = None, sort: bool = True) -> None:
    series = values.dropna()
    series = series.sort_values(ascending=False) if sort else series
    if limit:
        series = series.head(limit)
    top = float(series.max()) if len(series) else 1.0
    rows = []
    for n, (name, v) in enumerate(series.items()):
        width = 0 if top == 0 else max(1.5, float(v) / top * 100)
        warm = " warm" if warm_above is not None and v >= warm_above else ""
        rows.append(f'<div class="bar-row" title="{html.escape(str(name))}: {fmt.format(v)}{suffix}"><div class="name">{html.escape(str(name))}</div>'
                    f'<div class="bar-track"><div class="bar-fill{warm}" style="width:{width:.1f}%;--d:{min(n * 0.04, 1.0):.2f}s"></div></div>'
                    f'<div class="num">{fmt.format(v)}{suffix}</div></div>')
    note = f'<div class="ref">Overall: {fmt.format(reference)}{suffix}</div>' if reference is not None else ""
    st.markdown(f'<div class="bars"><div class="title">{html.escape(title)}</div>{"".join(rows)}{note}</div>', unsafe_allow_html=True)


def gauge(probability: float, threshold: float, caption: str) -> None:
    top = 0.6
    pos = lambda x: min(100.0, max(0.0, x / top * 100))
    high = probability >= threshold
    ticks = "".join(f'<div class="tick" style="left:{pos(v):.1f}%"><span>{int(v * 100)}%</span></div>' for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
    verdict = "Above the flag threshold" if high else "Below the flag threshold"
    st.markdown(f'<div class="meter"><div class="verdict">{verdict}</div>'
                f'<div class="headline">Estimated refusal probability <em>{probability * 100:.1f}%</em></div>'
                f'<div class="scale"><div class="axis"></div>{ticks}<div class="thr" style="left:{pos(threshold):.1f}%"><span>flag at {threshold:.1%}</span></div>'
                f'<div class="pin {"high" if high else ""}" style="left:{pos(probability):.1f}%"></div></div>'
                f'<p class="standfirst" style="font-size:1rem">{caption}</p></div>', unsafe_allow_html=True)


def sidebar_footer(final_model: str, pr_auc: float) -> None:
    st.sidebar.markdown('<div class="brand">Planning refusal register<span>MLDA coursework 2026/27 · student 00021976</span></div>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="side-note">Model: <b>{html.escape(final_model)}</b>, test PR AUC {pr_auc:.3f}.<br>Data: National Planning Applications, '
                        'Department of Housing, Local Government and Heritage, CC BY 4.0.<br>A screening aid, not a decision.</div>', unsafe_allow_html=True)
