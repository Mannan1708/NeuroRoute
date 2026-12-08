"""Benchmark & Evaluation — Always Fast vs Always Advanced vs NeuroRoute."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import AppConfig
from evaluation.benchmark import load_benchmark_queries
from evaluation.evaluate import run_benchmark_evaluation
from ui.styles import (
    apply_light_chart,
    badge_html,
    render_empty_state,
    render_page_header,
    render_section,
)

STRATEGY_COLORS = {"Always Fast": "#16A34A", "Always Advanced": "#2563EB", "NeuroRoute": "#4F46E5"}


def render_benchmark_page(config: AppConfig) -> None:
    """Render the Benchmark & Evaluation page."""
    render_page_header(
        "Benchmark & Evaluation",
        "Compare Always Fast, Always Advanced, and NeuroRoute on the benchmark query suite.",
    )

    items = load_benchmark_queries(config.benchmark_csv_path)

    c_info, c_run = st.columns([3, 2])
    with c_info:
        st.markdown(
            f"""
            <div class="nr-card">
                <div class="nr-section-title">Benchmark Dataset</div>
                <div style="font-size:0.85rem;color:#64748B;">
                    {len(items)} evaluation queries loaded from
                    <code style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:1px 5px;font-size:0.78rem;">evaluation/test_queries.csv</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_run:
        sample_size = st.slider(
            "Queries to evaluate",
            min_value=12,
            max_value=len(items),
            value=min(30, len(items)),
            step=6,
        )
        run_btn = st.button("Run Evaluation", type="primary", use_container_width=True)

    if config.is_demo_mode():
        st.markdown(
            '<div class="nr-demo-banner"><b>Demo mode active</b> — no live LLM API key configured. '
            "Results will be labeled as <b>simulated</b> and must not be treated as real API measurements.</div>",
            unsafe_allow_html=True,
        )

    if run_btn:
        with st.spinner(f"Running 3 strategies across {sample_size} benchmark queries…"):
            eval_out = run_benchmark_evaluation(config=config, max_queries=sample_size)
        st.session_state.last_benchmark = eval_out

    eval_out = st.session_state.get("last_benchmark")
    if not eval_out:
        render_empty_state(
            "No evaluation results yet",
            "Click Run Evaluation to execute all three routing strategies on the benchmark suite.",
            icon="&#9889;",
        )
        with st.expander(f"Benchmark Dataset Preview ({len(items)} Queries)"):
            df_bench = pd.DataFrame([i.__dict__ for i in items])
            st.dataframe(df_bench, use_container_width=True, hide_index=True)
        return

    if eval_out["is_simulated"]:
        st.markdown(
            '<div class="nr-demo-banner">These benchmark results are <b>simulated (demo mode)</b> '
            "and do not reflect live API performance.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            badge_html("Live API Evaluation", "green") + " Results measured against the configured live providers.",
            unsafe_allow_html=True,
        )

    summary_df = eval_out["summary_df"]

    render_section("Strategy Comparison", "Aggregated performance, cost, and quality across all strategies.")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_lat = px.bar(
            summary_df,
            x="strategy",
            y="avg_latency_ms",
            color="strategy",
            color_discrete_map=STRATEGY_COLORS,
            labels={"strategy": "Strategy", "avg_latency_ms": "Average latency (ms)"},
        )
        apply_light_chart(fig_lat, "Average Latency by Strategy")
        fig_lat.update_layout(showlegend=False)
        fig_lat.update_traces(marker_line_width=0)
        st.plotly_chart(fig_lat, use_container_width=True, config={"displayModeBar": False})

    with col_b:
        fig_cost = px.bar(
            summary_df,
            x="strategy",
            y="total_cost_usd",
            color="strategy",
            color_discrete_map=STRATEGY_COLORS,
            labels={"strategy": "Strategy", "total_cost_usd": "Total estimated cost (USD)"},
        )
        apply_light_chart(fig_cost, "Estimated Cost by Strategy")
        fig_cost.update_layout(showlegend=False)
        fig_cost.update_traces(marker_line_width=0)
        st.plotly_chart(fig_cost, use_container_width=True, config={"displayModeBar": False})

    render_section("Answer Quality & Verification", "Task alignment and verification pass rates per strategy.")
    fig_qual = px.bar(
        summary_df.melt(
            id_vars="strategy",
            value_vars=["task_alignment_rate", "verification_pass_rate"],
            var_name="Metric",
            value_name="Percentage",
        ),
        x="strategy",
        y="Percentage",
        color="Metric",
        barmode="group",
        color_discrete_map={
            "task_alignment_rate": "#2563EB",
            "verification_pass_rate": "#16A34A",
        },
        labels={"strategy": "Strategy", "Percentage": "Rate (%)"},
    )
    apply_light_chart(fig_qual)
    st.plotly_chart(fig_qual, use_container_width=True, config={"displayModeBar": False})

    render_section("Evaluation Limitations")
    st.markdown(
        f'<div class="nr-info-panel" style="font-size:0.84rem;">{eval_out["limitations"]}</div>',
        unsafe_allow_html=True,
    )

    with st.expander(f"Benchmark Dataset ({len(items)} Queries)"):
        df_bench = pd.DataFrame([i.__dict__ for i in items])
        st.dataframe(df_bench, use_container_width=True, hide_index=True)
