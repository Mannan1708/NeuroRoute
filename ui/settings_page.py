"""Settings — Providers, models, routing thresholds, RAG parameters, and pricing."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import AppConfig
from core.classifier import ComplexityClassifier
from engines.llm_engine import LLMEngine
from ui.styles import (
    render_page_header,
    render_section,
    render_stat_chips,
)


def render_settings_page(
    config: AppConfig,
    classifier: ComplexityClassifier,
    llm_engine: LLMEngine | None = None,
) -> None:
    """Render the Settings page."""
    render_page_header(
        "Settings",
        "Configure providers, models, routing thresholds, and retrieval parameters. "
        "API keys are loaded from environment variables and never displayed.",
    )

    # ---- API Connection Status ----
    render_section("API Connection Status", "Live provider credential state and execution environment.")
    render_stat_chips(
        [
            ("Environment", "Demo" if config.is_demo_mode() else "Live API"),
            ("Groq Key", "Configured" if config.has_provider_key("groq") else "Not set"),
            ("Gemini Key", "Configured" if config.has_provider_key("gemini") else "Not set"),
            ("Fallback", "Enabled" if config.enable_provider_fallback else "Disabled"),
            ("Fast Model", config.active_fast_model()),
            ("Advanced Model", config.active_advanced_model()),
        ]
    )

    # ---- Provider & Model Configuration ----
    render_section("LLM Provider & Model Configuration", "Per-route providers and configurable model identifiers.")
    provider_opts = ["groq", "gemini", "demo"]

    with st.form("provider_settings_form"):
        st.markdown("**Per-Route Provider Assignment**")
        p1, p2, p3 = st.columns(3)
        fast_prov = p1.selectbox(
            "Fast Route Provider",
            options=provider_opts,
            index=provider_opts.index(
                config.fast_route_provider if config.fast_route_provider in provider_opts else "groq"
            ),
        )
        know_prov = p2.selectbox(
            "Knowledge Route Provider",
            options=provider_opts,
            index=provider_opts.index(
                config.knowledge_route_provider
                if config.knowledge_route_provider in provider_opts
                else "groq"
            ),
        )
        adv_prov = p3.selectbox(
            "Advanced Route Provider",
            options=provider_opts,
            index=provider_opts.index(
                config.advanced_route_provider
                if config.advanced_route_provider in provider_opts
                else "gemini"
            ),
        )

        st.markdown("**Model Identifiers** (set per provider, never hardcoded)")
        m1, m2 = st.columns(2)
        groq_fast = m1.text_input("Groq Fast Model (`GROQ_FAST_MODEL`)", value=config.groq_fast_model)
        groq_adv = m2.text_input("Groq Advanced Model (`GROQ_ADVANCED_MODEL`)", value=config.groq_advanced_model)

        m3, m4 = st.columns(2)
        gem_fast = m3.text_input("Gemini Fast Model (`GEMINI_FAST_MODEL`)", value=config.gemini_fast_model)
        gem_adv = m4.text_input("Gemini Advanced Model (`GEMINI_ADVANCED_MODEL`)", value=config.gemini_advanced_model)

        st.markdown("**Provider Behavior**")
        f1, f2, f3 = st.columns(3)
        demo_forced = f1.checkbox("Force Demo Mode (`DEMO_MODE`)", value=config.demo_mode_forced)
        fallback_en = f2.checkbox("Enable Cross-Provider Fallback", value=config.enable_provider_fallback)
        rl_retries = f3.number_input(
            "Rate-Limit Retries (HTTP 429)", min_value=0, max_value=5, value=int(config.rate_limit_max_retries)
        )

        st.markdown("**Routing & Verification Thresholds**")
        t1, t2, t3 = st.columns(3)
        min_ret = t1.slider("Min Retrieval Similarity", 0.05, 0.60, float(config.min_retrieval_score), 0.01)
        low_conf = t2.slider("Low Confidence Threshold", 0.20, 0.85, float(config.low_confidence_threshold), 0.05)
        max_ret = t3.number_input("Max Advanced Retries", min_value=0, max_value=3, value=int(config.max_advanced_retries))

        st.markdown("**RAG Chunking & Retrieval**")
        r1, r2, r3 = st.columns(3)
        chunk_size = r1.number_input("Chunk Size (chars)", min_value=150, max_value=2000, value=int(config.chunk_size), step=50)
        chunk_overlap = r2.number_input("Chunk Overlap (chars)", min_value=0, max_value=400, value=int(config.chunk_overlap), step=10)
        top_k = r3.number_input("Top-K Chunks", min_value=1, max_value=10, value=int(config.top_k))

        saved = st.form_submit_button("Save Configuration", type="primary")
        if saved:
            config.fast_route_provider = fast_prov
            config.knowledge_route_provider = know_prov
            config.advanced_route_provider = adv_prov
            config.groq_fast_model = groq_fast.strip()
            config.groq_advanced_model = groq_adv.strip()
            config.gemini_fast_model = gem_fast.strip()
            config.gemini_advanced_model = gem_adv.strip()
            config.demo_mode_forced = bool(demo_forced)
            config.enable_provider_fallback = bool(fallback_en)
            config.rate_limit_max_retries = int(rl_retries)
            config.min_retrieval_score = float(min_ret)
            config.low_confidence_threshold = float(low_conf)
            config.max_advanced_retries = int(max_ret)
            config.chunk_size = int(chunk_size)
            config.chunk_overlap = int(chunk_overlap)
            config.top_k = int(top_k)
            st.success("Configuration validated and applied for the current session.")
            st.rerun()

    # ---- Model validation ----
    render_section("Model Availability Validation", "Check configured route models against provider APIs.")
    if llm_engine is not None and st.button("Validate Configured Route Models", type="secondary"):
        with st.spinner("Validating configured models against provider APIs…"):
            val_results = llm_engine.validate_route_models()
        for route_name, res in val_results.items():
            if res.available:
                st.success(f"**{route_name}** (`{res.provider}` / `{res.model}`): {res.message}")
            else:
                st.warning(f"**{route_name}** (`{res.provider}` / `{res.model}`): {res.message}")

    # ---- Cost configuration ----
    render_section("Cost Configuration", "Per-1M-token USD pricing used for cost estimation.")
    pricing_rows = [
        {"Model": m, "Input ($/1M)": p.input_per_1m, "Output ($/1M)": p.output_per_1m}
        for m, p in config.pricing.items()
    ]
    st.dataframe(pd.DataFrame(pricing_rows), use_container_width=True, hide_index=True)

    # ---- ML classifier ----
    render_section("ML Complexity Classifier", "Local TF-IDF + Logistic Regression routing model metrics.")
    classifier.ensure_loaded()
    metrics = classifier.metrics
    if metrics:
        render_stat_chips(
            [
                ("Training Samples", f"{metrics.get('total_samples', 0):,}"),
                ("Holdout Accuracy", f"{metrics.get('holdout_accuracy', 0):.2%}"),
                ("Weighted F1", f"{metrics.get('holdout_f1_weighted', 0):.2%}"),
                ("5-Fold CV Acc", f"{metrics.get('cv_5fold_accuracy', 0):.2%}"),
            ]
        )
        st.caption(metrics.get("note", ""))

    if st.button("Retrain Local Classifier", type="secondary"):
        with st.spinner("Training TF-IDF + Logistic Regression classifier…"):
            new_metrics = classifier.train(save=True)
        st.success(f"Retrained classifier (5-fold CV accuracy: {new_metrics['cv_5fold_accuracy']:.2%}).")
        st.rerun()
