"""NeuroRoute Lite — Adaptive AI Inference Routing Engine (Streamlit Entrypoint)."""

from __future__ import annotations

import streamlit as st

from config import AppConfig, get_config
from core.classifier import ComplexityClassifier
from core.execution_engine import ExecutionEngine
from core.router import HybridRouter
from engines.llm_engine import LLMEngine
from engines.rag_engine import RAGEngine
from monitoring.database import DatabaseManager
from monitoring.logger import MetricsLogger
from monitoring.metrics import MetricsAggregator
from ui.benchmark_page import render_benchmark_page
from ui.dashboard import render_dashboard
from ui.inspector import render_inspector
from ui.playground import render_playground
from ui.settings_page import render_settings_page
from ui.styles import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    inject_global_css,
)
from utils.logging_config import setup_logging

st.set_page_config(
    page_title="NeuroRoute Lite | Adaptive AI Inference Router",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "AI Playground",
    "System Overview",
    "Routing Inspector",
    "Benchmark & Evaluation",
    "Settings",
]
NAV_ICONS = {
    "AI Playground": "&#128172;",
    "System Overview": "&#9636;",
    "Routing Inspector": "&#8605;",
    "Benchmark & Evaluation": "&#9889;",
    "Settings": "&#9881;",
}


def _init_runtime() -> None:
    """Initialize singleton backend components in Streamlit session_state."""
    if "app_config" not in st.session_state:
        setup_logging()
        cfg = get_config()
        classifier = ComplexityClassifier(cfg)
        classifier.ensure_loaded()
        rag_engine = RAGEngine(cfg, persist=True)
        db = DatabaseManager(cfg.sqlite_db_path)
        metrics_logger = MetricsLogger(db)
        aggregator = MetricsAggregator(db)
        router = HybridRouter(cfg, classifier)
        llm_engine = LLMEngine(cfg)
        engine = ExecutionEngine(
            config=cfg,
            rag_engine=rag_engine,
            router=router,
            llm_engine=llm_engine,
            metrics_logger=metrics_logger,
        )

        st.session_state.app_config = cfg
        st.session_state.classifier = classifier
        st.session_state.aggregator = aggregator
        st.session_state.execution_engine = engine


def _select_nav(page: str) -> None:
    st.session_state.nav_selection = page


def _render_sidebar(cfg: AppConfig, engine: ExecutionEngine, aggregator: MetricsAggregator) -> str:
    """Render the professional navigation sidebar; return the selected page."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="nr-brand">
                <div class="nr-brand-logo">NR</div>
                <div>
                    <div class="nr-brand-name">{APP_NAME}</div>
                    <div class="nr-brand-sub">{APP_SUBTITLE}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.session_state.get("nav_selection", "System Overview")
        for page in NAV_PAGES:
            if st.button(
                f"{NAV_ICONS[page]}  {page}",
                key=f"nav_{page}",
                type="primary" if page == selected else "secondary",
                use_container_width=True,
                on_click=_select_nav,
                args=(page,),
            ):
                selected = page

        st.markdown("---")
        summary = aggregator.get_summary()

        live = not cfg.is_demo_mode()
        dot = "nr-dot-green" if live else "nr-dot-amber"
        env = "Live" if live else "Demo"
        status = (
            "Connected"
            if live
            else "No API keys"
        )
        st.markdown(
            f"""
            <div class="nr-sidebar-footer">
                <div class="nr-status-row">
                    <span><span class="nr-dot {dot}"></span>API Status</span>
                    <b>{status}</b>
                </div>
                <div class="nr-status-row">
                    <span>Environment</span>
                    <b>{env}</b>
                </div>
                <div class="nr-status-row">
                    <span>Version</span>
                    <b>v{APP_VERSION}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Queries logged: {summary.total_queries} · KB docs: {len(engine.rag_engine.list_documents())}"
        )
    return st.session_state.get("nav_selection", "System Overview")


def main() -> None:
    inject_global_css()
    _init_runtime()
    cfg: AppConfig = st.session_state.app_config
    engine: ExecutionEngine = st.session_state.execution_engine
    aggregator: MetricsAggregator = st.session_state.aggregator
    classifier: ComplexityClassifier = st.session_state.classifier

    page = _render_sidebar(cfg, engine, aggregator)

    if page == "AI Playground":
        render_playground(engine)
    elif page == "System Overview":
        render_dashboard(aggregator)
    elif page == "Routing Inspector":
        render_inspector(aggregator)
    elif page == "Benchmark & Evaluation":
        render_benchmark_page(cfg)
    elif page == "Settings":
        render_settings_page(cfg, classifier, engine.llm_engine)


if __name__ == "__main__":
    main()
