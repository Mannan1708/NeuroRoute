"""Reusable enterprise light-theme CSS and UI components for NeuroRoute."""

from __future__ import annotations

import html
from typing import Any, Dict

import streamlit as st

APP_NAME = "NeuroRoute"
APP_SUBTITLE = "Adaptive AI Inference Engine"
APP_VERSION = "1.0.0"

PALETTE = {
    "bg_primary": "#FFFFFF",
    "bg_secondary": "#F8FAFC",
    "text_primary": "#172033",
    "text_secondary": "#64748B",
    "accent": "#2563EB",
    "accent_soft": "#EFF6FF",
    "success": "#16A34A",
    "success_soft": "#F0FDF4",
    "warning": "#D97706",
    "warning_soft": "#FFFBEB",
    "error": "#DC2626",
    "error_soft": "#FEF2F2",
    "border": "#E2E8F0",
    "purple": "#4F46E5",
    "purple_soft": "#EEF2FF",
}

ROUTE_COLORS: Dict[str, str] = {
    "FAST": "#16A34A",
    "KNOWLEDGE": "#4F46E5",
    "ADVANCED": "#2563EB",
}

PLOTLY_LIGHT_LAYOUT: Dict[str, Any] = {
    "template": "plotly_white",
    "paper_bgcolor": "#FFFFFF",
    "plot_bgcolor": "#FFFFFF",
    "font": {
        "color": "#172033",
        "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "size": 12,
    },
    "margin": {"t": 36, "b": 24, "l": 16, "r": 16},
    "xaxis": {"gridcolor": "#F1F5F9", "zerolinecolor": "#E2E8F0", "linecolor": "#E2E8F0"},
    "yaxis": {"gridcolor": "#F1F5F9", "zerolinecolor": "#E2E8F0", "linecolor": "#E2E8F0"},
}


def apply_light_chart(fig: Any, title: str | None = None) -> Any:
    """Apply the shared light chart layout to a Plotly figure (in place) and return it."""
    fig.update_layout(**{k: v for k, v in PLOTLY_LIGHT_LAYOUT.items() if k != "margin"})
    if title:
        fig.update_layout(title={"text": title, "x": 0.01, "font": {"size": 14, "color": "#172033"}})
    return fig


def inject_global_css() -> None:
    """Inject clean Linear/Stripe/Vercel-inspired light-theme CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --nr-bg: #FFFFFF;
            --nr-bg-alt: #F8FAFC;
            --nr-text: #172033;
            --nr-text-2: #64748B;
            --nr-accent: #2563EB;
            --nr-accent-soft: #EFF6FF;
            --nr-border: #E2E8F0;
        }

        html, body, .stApp, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background-color: var(--nr-bg);
            color: var(--nr-text);
        }
        .block-container {
            padding-top: 2.25rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        h1, h2, h3, h4 {
            color: var(--nr-text) !important;
            letter-spacing: -0.02em;
            font-weight: 700 !important;
        }
        p, span, label, .stCaption {
            color: #475569;
        }
        a { color: var(--nr-accent); }

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {
            background-color: #FBFCFE;
            border-right: 1px solid var(--nr-border);
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.5rem;
        }
        .nr-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 4px 2px 14px 2px;
        }
        .nr-brand-logo {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 0.95rem;
            flex: 0 0 auto;
        }
        .nr-brand-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--nr-text);
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .nr-brand-sub {
            font-size: 0.72rem;
            color: var(--nr-text-2);
            letter-spacing: 0.01em;
        }

        /* Nav buttons */
        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 9px;
            padding: 9px 12px;
            font-weight: 500;
            font-size: 0.9rem;
            color: #334155;
            margin-bottom: 2px;
            transition: background-color 0.12s ease;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background-color: #F1F5F9;
            color: #0F172A;
            border-color: transparent;
        }
        section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-secondary"] {
            focus: none;
        }
        .nr-nav-active button, .nr-nav-active > button {
            background-color: var(--nr-accent-soft) !important;
            color: var(--nr-accent) !important;
            border: 1px solid #DBEAFE !important;
            font-weight: 600 !important;
        }

        .nr-sidebar-footer {
            border-top: 1px solid var(--nr-border);
            margin-top: 1.25rem;
            padding-top: 0.9rem;
            font-size: 0.78rem;
        }
        .nr-status-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 5px 0;
            color: var(--nr-text-2);
        }
        .nr-status-row b { color: #334155; font-weight: 600; }
        .nr-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 6px;
        }
        .nr-dot-green { background: #16A34A; box-shadow: 0 0 0 3px rgba(22,163,74,0.15); }
        .nr-dot-amber { background: #D97706; box-shadow: 0 0 0 3px rgba(217,119,6,0.15); }
        .nr-dot-red { background: #DC2626; box-shadow: 0 0 0 3px rgba(220,38,38,0.15); }

        /* ---------- Cards & sections ---------- */
        div[data-testid="stExpander"] {
            background-color: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        div[data-testid="stForm"] {
            background-color: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            padding: 1.25rem;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            overflow: hidden;
        }

        /* ---------- Buttons ---------- */
        .stButton > button[kind="primary"] {
            background-color: var(--nr-accent);
            color: #FFFFFF;
            border: 1px solid var(--nr-accent);
            border-radius: 9px;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }
        .stButton > button[kind="secondary"] {
            background-color: var(--nr-bg);
            color: var(--nr-text);
            border: 1px solid var(--nr-border);
            border-radius: 9px;
            font-weight: 500;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: var(--nr-bg-alt);
            border-color: #CBD5E1;
        }
        .stButton > button[kind="secondary"]:focus {
            box-shadow: none;
        }

        /* ---------- Chat ---------- */
        div[data-testid="stChatMessage"] {
            background-color: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        div[data-testid="stChatInput"] textarea {
            font-size: 0.95rem;
        }

        /* ---------- Custom SaaS components ---------- */
        .nr-page-header {
            margin-bottom: 1.75rem;
            padding-bottom: 1.1rem;
            border-bottom: 1px solid var(--nr-border);
        }
        .nr-page-title {
            font-size: 1.8rem;
            font-weight: 700;
            color: var(--nr-text);
            margin: 0;
            letter-spacing: -0.03em;
        }
        .nr-page-subtitle {
            font-size: 0.95rem;
            color: var(--nr-text-2);
            margin-top: 0.35rem;
        }
        .nr-kpi-card {
            background: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
        }
        .nr-kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .nr-kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--nr-text-2);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .nr-kpi-icon {
            width: 30px;
            height: 30px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: var(--nr-accent);
            background: var(--nr-accent-soft);
            border: 1px solid #DBEAFE;
            border-radius: 8px;
            font-size: 0.85rem;
        }
        .nr-kpi-value {
            font-size: 1.7rem;
            font-weight: 700;
            color: var(--nr-text);
            line-height: 1.2;
            letter-spacing: -0.02em;
        }
        .nr-kpi-sub {
            font-size: 0.78rem;
            color: var(--nr-text-2);
            margin-top: 0.4rem;
        }
        .nr-section-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--nr-text);
            margin-bottom: 0.25rem;
        }
        .nr-section-sub {
            font-size: 0.83rem;
            color: var(--nr-text-2);
            margin-bottom: 0.75rem;
        }
        .nr-card {
            background: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .nr-empty-state {
            background: var(--nr-bg-alt);
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 2.5rem 1.5rem;
            text-align: center;
            color: var(--nr-text-2);
        }
        .nr-empty-state .nr-empty-icon {
            font-size: 1.4rem;
            margin-bottom: 0.5rem;
            color: #94A3B8;
        }
        .nr-empty-state .nr-empty-title {
            font-weight: 600;
            color: #334155;
            margin-bottom: 0.25rem;
        }
        .nr-badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            border: 1px solid;
            white-space: nowrap;
        }
        .nr-stat-chip {
            display: flex;
            flex-direction: column;
            background: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 10px;
            padding: 9px 12px;
        }
        .nr-stat-chip .nr-chip-label {
            font-size: 0.68rem;
            font-weight: 600;
            color: var(--nr-text-2);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .nr-stat-chip .nr-chip-value {
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--nr-text);
            margin-top: 2px;
            overflow-wrap: anywhere;
        }

        /* ---------- Pipeline steps ---------- */
        .nr-pipeline {
            display: flex;
            align-items: stretch;
            gap: 0;
            flex-wrap: wrap;
        }
        .nr-step {
            flex: 1 1 130px;
            min-width: 125px;
            background: var(--nr-bg);
            border: 1px solid var(--nr-border);
            border-radius: 11px;
            padding: 0.85rem 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .nr-step .nr-step-title {
            font-size: 0.7rem;
            font-weight: 600;
            color: var(--nr-text-2);
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .nr-step .nr-step-value {
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--nr-text);
            margin-top: 4px;
            overflow-wrap: anywhere;
        }
        .nr-step .nr-step-meta {
            font-size: 0.72rem;
            color: var(--nr-text-2);
            margin-top: 3px;
        }
        .nr-step-accent {
            border-color: #BFDBFE;
            background: var(--nr-accent-soft);
        }
        .nr-step-accent .nr-step-value { color: var(--nr-accent); }
        .nr-step-success { border-color: #BBF7D0; }
        .nr-step-fail { border-color: #FECACA; background: var(--nr-bg); }
        .nr-step-arrow {
            display: flex;
            align-items: center;
            justify-content: center;
            color: #CBD5E1;
            font-size: 1rem;
            padding: 0 4px;
            flex: 0 0 auto;
        }
        @media (max-width: 900px) { .nr-step-arrow { display: none; } }

        /* ---------- Info panel ---------- */
        .nr-info-panel {
            background: var(--nr-bg-alt);
            border: 1px solid var(--nr-border);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
        }
        .nr-info-panel .nr-info-title {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--nr-text-2);
            margin-bottom: 0.4rem;
        }

        /* ---------- Misc ---------- */
        .nr-citation {
            border-left: 3px solid var(--nr-accent);
            background: var(--nr-bg-alt);
            border-radius: 0 8px 8px 0;
            padding: 0.6rem 0.85rem;
            margin-bottom: 0.5rem;
        }
        .nr-citation b { color: var(--nr-text); font-size: 0.85rem; }
        .nr-citation .nr-cite-meta {
            font-size: 0.73rem;
            color: var(--nr-text-2);
        }
        .nr-demo-banner {
            background: var(--nr-warning-soft, #FFFBEB);
            border: 1px solid #FDE68A;
            color: #92400E;
            border-radius: 10px;
            padding: 0.55rem 0.9rem;
            font-size: 0.82rem;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 4px; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            font-weight: 500;
        }
        .stTabs [aria-selected="true"] {
            color: var(--nr-accent) !important;
        }
        hr { border-color: var(--nr-border); }
        ::-webkit-scrollbar { width: 9px; height: 9px; }
        ::-webkit-scrollbar-thumb { background: #D4DAE3; border-radius: 5px; }
        ::-webkit-scrollbar-track { background: transparent; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _esc(text: str) -> str:
    """Escape HTML but keep ampersands readable (titles like 'Benchmark & Evaluation')."""
    return html.escape(text).replace("&amp;", "&")


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise page header."""
    st.markdown(
        f"""
        <div class="nr-page-header">
            <div class="nr-page-title">{_esc(title)}</div>
            <div class="nr-page-subtitle">{_esc(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, icon: str = "&#9679;") -> None:
    """Render a crisp SaaS KPI card."""
    st.markdown(
        f"""
        <div class="nr-kpi-card">
            <div class="nr-kpi-top">
                <span class="nr-kpi-label">{html.escape(label)}</span>
                <span class="nr-kpi-icon">{icon}</span>
            </div>
            <div class="nr-kpi-value">{html.escape(value)}</div>
            <div class="nr-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_chips(items: list[tuple[str, str]]) -> None:
    """Render a row of compact label/value chips (execution summary)."""
    cells = "".join(
        f'<div class="nr-stat-chip"><span class="nr-chip-label">{html.escape(l)}</span>'
        f'<span class="nr-chip-value">{html.escape(v)}</span></div>'
        for l, v in items
    )
    st.markdown(
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;">{cells}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, icon: str = "&#128172;") -> None:
    """Render a professional empty state."""
    st.markdown(
        f"""
        <div class="nr-empty-state">
            <div class="nr-empty-icon">{icon}</div>
            <div class="nr-empty-title">{html.escape(title)}</div>
            <div>{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str, subtitle: str | None = None) -> None:
    """Render a section heading inside a page."""
    sub = f'<div class="nr-section-sub">{_esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div style="margin-top:1.6rem;margin-bottom:0.75rem;">'
        f'<div class="nr-section-title">{_esc(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def badge_html(label: str, tone: str = "neutral") -> str:
    """Return an HTML status pill badge using the light-theme palette."""
    tones = {
        "blue": ("#2563EB", "#EFF6FF", "#BFDBFE"),
        "green": ("#16A34A", "#F0FDF4", "#BBF7D0"),
        "amber": ("#D97706", "#FFFBEB", "#FDE68A"),
        "red": ("#DC2626", "#FEF2F2", "#FECACA"),
        "purple": ("#4F46E5", "#EEF2FF", "#C7D2FE"),
        "neutral": ("#475569", "#F8FAFC", "#E2E8F0"),
    }
    fg, bg, border = tones.get(tone, tones["neutral"])
    return (
        f'<span class="nr-badge" style="color:{fg};background:{bg};border-color:{border};">'
        f"{html.escape(label)}</span>"
    )


def route_tone(route: str) -> str:
    """Map route name to semantic badge tone."""
    r = (route or "").upper()
    if r == "FAST":
        return "green"
    if r == "KNOWLEDGE":
        return "purple"
    if r == "ADVANCED":
        return "blue"
    return "neutral"


def verification_tone(status: str, passed: bool | None = None) -> str:
    """Map verification status to a badge tone."""
    s = (status or "").upper()
    if passed is True or s in ("PASS", "PASSED", "PASS_BASIC", "VERIFIED", "OK"):
        return "green"
    if s in ("FAILED", "FAIL", "ERROR"):
        return "red"
    if "RETRY" in s or "INSUFFICIENT" in s or "PARTIAL" in s:
        return "amber"
    if "ABSTAINED" in s or "SKIPPED" in s:
        return "neutral"
    return "neutral"


def complexity_tone(complexity: str) -> str:
    c = (complexity or "").upper()
    if c == "LOW":
        return "green"
    if c == "MEDIUM":
        return "amber"
    if c == "HIGH":
        return "red"
    return "neutral"


def render_pipeline(steps: list[dict]) -> None:
    """Render a horizontal pipeline of stages.

    Each step dict: {title, value, meta?, accent?(bool), tone?('success'|'fail'|None)}
    """
    cards: list[str] = []
    for i, s in enumerate(steps):
        cls = "nr-step"
        if s.get("accent"):
            cls += " nr-step-accent"
        elif s.get("tone") == "success":
            cls += " nr-step-success"
        elif s.get("tone") == "fail":
            cls += " nr-step-fail"
        meta = f'<div class="nr-step-meta">{html.escape(s["meta"])}</div>' if s.get("meta") else ""
        card = (
            f'<div class="{cls}">'
            f'<div class="nr-step-title">{html.escape(s["title"])}</div>'
            f'<div class="nr-step-value">{html.escape(s["value"])}</div>{meta}</div>'
        )
        cards.append(card)
        if i < len(steps) - 1:
            cards.append('<div class="nr-step-arrow">&#10132;</div>')
    st.markdown(
        f'<div class="nr-pipeline" style="margin-bottom:1rem;">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_info_panel(title: str, body_html: str) -> None:
    """Render a highlighted information panel."""
    st.markdown(
        f'<div class="nr-info-panel"><div class="nr-info-title">{html.escape(title)}</div>'
        f"<div>{body_html}</div></div>",
        unsafe_allow_html=True,
    )
