"""Shared look for the app: CSS, page header, stat-group table views, small formatting helpers.

Kept separate from app.py so every page renders headers, tables and badges the same way.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

PROJ, ACT, MUTED = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, LINE, SURF = "#1d1d1b", "#5f5e5a", "#e4e3dd", "#f7f7f4"

CSS = """
<style>
.block-container {padding-top: 4.6rem; padding-bottom: 3rem; padding-left: 2.2rem; padding-right: 2.2rem; max-width: 1640px;}
h1 {font-size: 1.85rem !important; font-weight: 700 !important; letter-spacing: -0.01em; margin-bottom: 0 !important;}
h2 {font-size: 1.25rem !important; font-weight: 650 !important;}
h3 {font-size: 1.05rem !important; font-weight: 650 !important;}
[data-testid="stSidebarNav"] span {font-size: 0.92rem;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #e4e3dd; border-radius: 10px; padding: 10px 14px;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; color: #5f5e5a; text-transform: uppercase; letter-spacing: .04em;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important; height:auto !important;}
.hdr {display:flex; align-items:flex-end; justify-content:space-between; gap:16px; border-bottom:1px solid #e4e3dd;
      padding-bottom:10px; margin-bottom:14px;}
.hdr .kicker {line-height:1.4; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:#2a78d6; font-weight:650;}
.hdr .ttl {font-size:1.8rem; font-weight:700; color:#1d1d1b; line-height:1.15;}
.hdr .sub {font-size:.9rem; color:#5f5e5a; margin-top:2px;}
.hdr .meta {text-align:right; font-size:.8rem; color:#5f5e5a; white-space:nowrap;}
.pill {display:inline-block; padding:2px 9px; border-radius:999px; font-size:.75rem; font-weight:600;
       background:#eef4fc; color:#1f5fae; margin-right:6px; border:1px solid #d6e5f8;}
.pill.grey {background:#f2f2ef; color:#5f5e5a; border-color:#e4e3dd;}
.pill.green {background:#eaf6ee; color:#1e7a3c; border-color:#cfe9d7;}
.pill.amber {background:#fdf4e6; color:#94600d; border-color:#f3e0bd;}
.cards {display:grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap:10px; margin: 4px 0 12px;}
.card {border:1px solid #e4e3dd; border-radius:10px; padding:10px 12px; background:#fff;}
.card .t {display:flex; justify-content:space-between; font-weight:650; color:#1d1d1b; font-size:.95rem;}
.card .s {font-size:.78rem; color:#5f5e5a; margin-top:2px;}
.card table {width:100%; border-collapse:collapse; margin-top:6px; font-size:.82rem;}
.card td {padding:2px 0; color:#1d1d1b;} .card td.r {text-align:right; font-variant-numeric: tabular-nums;}
.card td.m {color:#5f5e5a;}
.note {font-size:.8rem; color:#5f5e5a;}
.cards.games {grid-auto-rows: 1fr;}
.cards.games .card {display:flex; flex-direction:column;}
.card table.gl {table-layout:fixed; margin-top:auto; padding-top:6px;}
.card table.gl col.tm {width:13%;} .card table.gl col.w {width:auto;} .card table.gl col.n {width:12%;} .card table.gl col.ml {width:14%;}
.card table.gl td.gk {color:#5f5e5a;}
.card table.gl td {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:3px 0 3px 4px;}
.card table.gl td:first-child {padding-left:0;}
.card table.gl tr.h td {font-size:.74rem; overflow:visible; text-overflow:clip; border-bottom:1px solid #efeee9;}
.leaders {display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap:12px; margin: 6px 0 16px;}
.lcard {border:1px solid #e4e3dd; border-radius:12px; background:#fff; padding:14px 14px 12px; text-align:center;}
.lcard .rk {font-size:.7rem; font-weight:650; color:#2a78d6; letter-spacing:.08em; text-transform:uppercase;}
.lcard .nm {font-size:1.02rem; font-weight:650; color:#1d1d1b; margin-top:2px; line-height:1.25;}
.lcard .mt {font-size:.8rem; color:#5f5e5a; margin-top:1px;}
.lcard .big {font-size:2.1rem; font-weight:700; color:#1d1d1b; line-height:1.1; margin-top:8px; font-variant-numeric: tabular-nums;}
.lcard .unit {font-size:.78rem; color:#5f5e5a; text-transform:uppercase; letter-spacing:.05em;}
.lcard .lines {display:flex; justify-content:center; gap:6px; margin-top:10px; flex-wrap:wrap;}
.lcard .ln {background:#f5f5f2; border-radius:8px; padding:4px 8px; min-width:54px;}
.lcard .ln .k {display:block; font-size:.68rem; color:#5f5e5a;}
.lcard .ln .v {display:block; font-size:.9rem; font-weight:650; color:#1d1d1b; font-variant-numeric: tabular-nums;}
.lcard .ft {font-size:.76rem; color:#5f5e5a; margin-top:9px; border-top:1px solid #efeee9; padding-top:7px;}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, sub: str = "", kicker: str = "", meta: str = ""):
    st.markdown(
        f'<div class="hdr"><div>{f"<div class=kicker>{html.escape(kicker)}</div>" if kicker else ""}'
        f'<div class="ttl">{html.escape(title)}</div>{f"<div class=sub>{sub}</div>" if sub else ""}</div>'
        f'<div class="meta">{meta}</div></div>', unsafe_allow_html=True)


def leader_cards(cards: list[dict]):
    """Centred leader cards: rank, name, matchup, big number + unit, a row of line chances, a footer.
    cards: {rank, name, meta, value, unit, lines: [(label, value)], foot}."""
    out = []
    for c in cards:
        ln = "".join(f'<div class="ln"><span class="k">{html.escape(k)}</span><span class="v">{html.escape(v)}</span></div>'
                     for k, v in c.get("lines", []))
        out.append(f'<div class="lcard"><div class="rk">{html.escape(c.get("rank", ""))}</div>'
                   f'<div class="nm">{html.escape(c["name"])}</div><div class="mt">{html.escape(c.get("meta", ""))}</div>'
                   f'<div class="big">{html.escape(c["value"])}</div><div class="unit">{html.escape(c.get("unit", ""))}</div>'
                   f'<div class="lines">{ln}</div><div class="ft">{html.escape(c.get("foot", ""))}</div></div>')
    st.markdown(f'<div class="leaders">{"".join(out)}</div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "") -> str:
    return f'<span class="pill {kind}">{html.escape(str(text))}</span>'


def fresh(built_at: str) -> str:
    """'Updated 2h ago' badge for the page header."""
    try:
        age = pd.Timestamp.now() - pd.Timestamp(built_at)
        h = age.total_seconds() / 3600
        txt = f"{int(age.total_seconds() // 60)} min ago" if h < 1 else (f"{h:.0f}h ago" if h < 48 else f"{h / 24:.0f} days ago")
        kind = "green" if h < 8 else ("amber" if h < 30 else "grey")
        return pill(f"Updated {txt}", kind)
    except Exception:
        return ""


def et(ts, fmt="%a %b %d · %I:%M %p ET") -> str:
    try:
        return pd.Timestamp(ts).tz_convert("America/New_York").strftime(fmt).replace(" 0", " ")
    except Exception:
        return ""


def fit_height(n: int, row: int = 35) -> int:
    return row * (n + 1) + 3


# stat-group views for the projection tables: (label, columns shown after the identity columns)
VIEWS = {
    "Overview": ["TOI", "SOG", "PTS", "Hits", "Blocks", "FOW", "o0.5 PTS", "o2.5 SOG"],
    "Scoring": ["TOI", "G", "A", "PTS", "PPP", "o0.5 PTS", "o1.5 PTS", "o0.5 G", "o1.5 G", "o0.5 A", "o1.5 A",
                "o0.5 PP PTS"],
    "Shots": ["TOI", "SOG", "o1.5 SOG", "o2.5 SOG", "o3.5 SOG", "o4.5 SOG"],
    "Physical & faceoffs": ["Hits", "o2.5 Hits", "o3.5 Hits", "Blocks", "o1.5 Blk", "o2.5 Blk", "FO%", "FOW",
                            "o6.5 FOW", "o9.5 FOW", "o12.5 FOW"],
}
