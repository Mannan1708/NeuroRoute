"""Routing Inspector — Deep-dive feature, ML, policy, and verification trace."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from monitoring.metrics import MetricsAggregator
from ui.styles import (
    apply_light_chart,
    badge_html,
    complexity_tone,
    render_empty_state,
    render_info_panel,
    render_page_header,
    render_pipeline,
    render_section,
    route_tone,
    verification_tone,
)

COMPLEXITY_COLORS = {"LOW": "#16A34A", "MEDIUM": "#D97706", "HIGH": "#DC2626"}


def _render_pipeline_diagram(record: dict) -> None:
    """Render the execution pipeline with the selected route highlighted in blue."""
    route = record["selected_route"]
    ver_status = record["verification_status"]
    final_status = record["final_status"]

    steps = [
        {"title": "User Query", "value": f"{len(record['query_text'])} chars", "meta": "Query received"},
        {"title": "Feature Extraction", "value": "Features extracted", "meta": "Heuristic signals"},
        {"title": "ML Classifier", "value": record["predicted_complexity"], "meta": "Complexity prediction"},
        {
            "title": "Intelligent Router",
            "value": f"→ {route}",
            "meta": record.get("routing_explanation", "")[:60],
            "accent": True,
        },
        {
            "title": "Execution Route",
            "value": f"{route} · {record['selected_model']}",
            "meta": f"Task: {record['detected_task_type']}",
            "accent": True,
        },
        {
            "title": "Verification",
            "value": ver_status,
            "tone": "success" if record["verification_passed"] else "fail",
        },
        {
            "title": "Final Response",
            "value": final_status,
            "tone": "success" if final_status == "SUCCESS" else "fail",
        },
    ]
    render_pipeline(steps)

    st.markdown(
        badge_html(route, route_tone(route))
        + badge_html(record["predicted_complexity"], complexity_tone(record["predicted_complexity"]))
        + badge_html(
            ver_status, verification_tone(ver_status, bool(record["verification_passed"]))
        )
        + badge_html(f"Latency {float(record['latency_ms']):.0f} ms", "neutral")
        + badge_html(f"Cost ${float(record['estimated_cost_usd']):.6f}", "neutral"),
        unsafe_allow_html=True,
    )


def render_inspector(aggregator: MetricsAggregator) -> None:
    """Render the Routing Inspector page."""
    render_page_header(
        "Routing Inspector",
        "Trace how NeuroRoute processes a query: features, ML classification, routing policy, and verification.",
    )

    records = aggregator.get_all_records(limit=100)
    if not records:
        render_empty_state(
            "No queries recorded yet",
            "Submit a query in the AI Playground, then return here to inspect its full execution trace.",
            icon="&#8605;",
        )
        return

    options = {
        f"{r['query_id']} · [{r['selected_route']}] {r['query_text'][:60]}": r for r in records
    }
    selected_label = st.selectbox("Select a recorded query to inspect", list(options.keys()))
    rec = options[selected_label]
    details = rec.get("details", {})

    render_section("Execution Pipeline")
    st.markdown(
        f'<div style="font-size:0.86rem;margin-bottom:0.75rem;"><b>Query:</b> '
        f'<code style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:2px 6px;'
        f'font-size:0.8rem;">{rec["query_text"][:300]}</code></div>',
        unsafe_allow_html=True,
    )
    _render_pipeline_diagram(rec)

    probs = details.get("complexity_probabilities", {})
    top_prob = max(probs.values()) if probs else None
    render_info_panel(
        "Routing Explanation",
        f"<b>ML prediction:</b> {rec['predicted_complexity']}"
        + (f" (top probability {top_prob:.2f})" if top_prob is not None else "")
        + f"<br><b>Decision:</b> {rec['routing_explanation']}",
    )

    render_section("Classification & Policy Analysis")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="nr-section-sub">ML Complexity Probabilities</div>', unsafe_allow_html=True)
        if probs:
            prob_df = pd.DataFrame(
                {"Complexity": list(probs.keys()), "Probability": list(probs.values())}
            )
            fig = px.bar(
                prob_df,
                x="Complexity",
                y="Probability",
                color="Complexity",
                range_y=[0, 1],
                color_discrete_map=COMPLEXITY_COLORS,
            )
            apply_light_chart(fig)
            fig.update_layout(showlegend=False)
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown('<div class="nr-section-sub">Policy & Risk Assessment</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="nr-card" style="font-size:0.86rem;line-height:1.75;">
                <b>Detected task type:</b> {rec['detected_task_type']}<br>
                <b>Retrieval required:</b> {bool(rec['retrieval_required'])}<br>
                <b>Risk level:</b> {rec['risk_level']}<br>
                <b>Final route:</b> {rec['selected_route']}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if rec.get("policy_disagreement"):
            st.warning(f"Policy Override: {details.get('disagreement_note', '')}")

    with col_right:
        st.markdown('<div class="nr-section-sub">Extracted Query Features</div>', unsafe_allow_html=True)
        feats = details.get("features", {})
        if feats:
            feat_df = pd.DataFrame([{"Feature": k, "Value": str(v)} for k, v in feats.items()])
            st.dataframe(feat_df, use_container_width=True, hide_index=True, height=280)
        else:
            render_empty_state("No feature data", "Feature details were not stored for this record.", icon="&#128269;")

    render_section("Execution Stages & Verification")
    stage_items = "".join(f"<li>{s}</li>" for s in details.get("execution_stages", []))
    st.markdown(
        f"""
        <div class="nr-card" style="font-size:0.84rem;">
            <ul style="margin:0;padding-left:1.1rem;">{stage_items}</ul>
            <div style="margin-top:0.6rem;">
                {badge_html(rec['verification_status'], verification_tone(rec['verification_status'], bool(rec['verification_passed'])))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if details.get("verification_details"):
        st.caption(details["verification_details"])
    for iss in details.get("verification_issues", []):
        st.error(iss)

    render_section("All Recorded Queries")
    df = pd.DataFrame(
        [
            {
                "Query ID": r["query_id"],
                "Query": r["query_text"][:60],
                "Route": r["selected_route"],
                "Complexity": r["predicted_complexity"],
                "Latency (ms)": round(float(r["latency_ms"]), 1),
                "Verification": r["verification_status"],
            }
            for r in records[:30]
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
