"""System Overview — Live telemetry KPIs, performance analytics, and activity."""

from __future__ import annotations

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from monitoring.metrics import MetricsAggregator
from ui.styles import (
    ROUTE_COLORS,
    apply_light_chart,
    badge_html,
    complexity_tone,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section,
    route_tone,
    verification_tone,
)


def _performance_analytics(df: pd.DataFrame) -> None:
    """Query volume, latency, and cost trend charts from real logged data."""
    trends = df.copy()
    trends["ts"] = pd.to_datetime(trends["timestamp"], errors="coerce")
    trends = trends.dropna(subset=["ts"]).sort_values("ts")
    if trends.empty:
        render_empty_state(
            "Not enough timestamped data",
            "Performance trends appear once queries have been executed.",
            icon="&#128200;",
        )
        return
    trends["time_bucket"] = trends["ts"].dt.floor("5min")
    agg = (
        trends.groupby("time_bucket")
        .agg(
            queries=("query_id", "count"),
            avg_latency_ms=("latency_ms", "mean"),
            total_cost_usd=("estimated_cost_usd", "sum"),
        )
        .reset_index()
    )

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(
            agg,
            x="time_bucket",
            y="queries",
            markers=True,
            labels={"time_bucket": "Time", "queries": "Queries"},
        )
        fig.update_traces(line_color="#2563EB", marker_size=6)
        apply_light_chart(fig, "Query Volume Over Time")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        fig = px.line(
            agg,
            x="time_bucket",
            y="avg_latency_ms",
            markers=True,
            labels={"time_bucket": "Time", "avg_latency_ms": "Avg latency (ms)"},
        )
        fig.update_traces(line_color="#16A34A", marker_size=6)
        apply_light_chart(fig, "Average Latency Trend")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with c2:
        fig = px.area(
            agg,
            x="time_bucket",
            y="total_cost_usd",
            labels={"time_bucket": "Time", "total_cost_usd": "Est. cost (USD)"},
        )
        fig.update_traces(line_color="#2563EB", fillcolor="rgba(37,99,235,0.10)")
        apply_light_chart(fig, "Estimated Cost Trend")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        fig = px.box(
            trends,
            x="selected_route",
            y="latency_ms",
            color="selected_route",
            color_discrete_map=ROUTE_COLORS,
            labels={"selected_route": "Route", "latency_ms": "Latency (ms)"},
        )
        apply_light_chart(fig, "Latency Distribution by Route")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _routing_distribution(summary) -> None:
    """Donut chart of Fast / Knowledge / Advanced routing shares."""
    dist = pd.DataFrame(
        {
            "Route": ["Fast Route", "Knowledge Route", "Advanced Route"],
            "Count": [summary.fast_count, summary.knowledge_count, summary.advanced_count],
        }
    )
    fig = px.pie(
        dist,
        names="Route",
        values="Count",
        hole=0.62,
        color="Route",
        color_discrete_map={
            "Fast Route": ROUTE_COLORS["FAST"],
            "Knowledge Route": ROUTE_COLORS["KNOWLEDGE"],
            "Advanced Route": ROUTE_COLORS["ADVANCED"],
        },
    )
    apply_light_chart(fig, "Routing Distribution")
    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        marker=dict(line=dict(color="#FFFFFF", width=3)),
    )
    fig.update_layout(legend={"orientation": "h", "y": -0.08})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown(
        f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:0.5rem;">
          <div class="nr-stat-chip"><span class="nr-chip-label">Fast</span>
            <span class="nr-chip-value" style="color:{ROUTE_COLORS['FAST']};">{summary.fast_count} · {summary.fast_pct:.1f}%</span></div>
          <div class="nr-stat-chip"><span class="nr-chip-label">Knowledge</span>
            <span class="nr-chip-value" style="color:{ROUTE_COLORS['KNOWLEDGE']};">{summary.knowledge_count} · {summary.knowledge_pct:.1f}%</span></div>
          <div class="nr-stat-chip"><span class="nr-chip-label">Advanced</span>
            <span class="nr-chip-value" style="color:{ROUTE_COLORS['ADVANCED']};">{summary.advanced_count} · {summary.advanced_pct:.1f}%</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _recent_activity(df: pd.DataFrame) -> None:
    """Professional recent activity table with status badges."""
    rows_html = []
    for _, r in df.head(25).iterrows():
        qtext = str(r.get("query_text", ""))
        summary_text = (qtext[:90] + "…") if len(qtext) > 90 else qtext
        route = str(r.get("selected_route", ""))
        complexity = str(r.get("predicted_complexity", ""))
        ver_status = str(r.get("verification_status", ""))
        ver_passed = r.get("verification_status", "")
        route_badge = badge_html(route, route_tone(route)) if route else ""
        comp_badge = badge_html(complexity, complexity_tone(complexity)) if complexity else ""
        ok = "PASS" in ver_status.upper() or "VERIFIED" in ver_status.upper() or ver_passed is True
        ver_badge = badge_html("Verified" if ok else (ver_status or "—"), verification_tone(ver_status, ok))
        rows_html.append(
            f"""
            <tr>
              <td style="font-family:ui-monospace,monospace;font-size:0.74rem;color:#64748B;">{html.escape(str(r.get('query_id', ''))[:13])}</td>
              <td style="max-width:320px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{html.escape(summary_text)}</td>
              <td>{route_badge}</td>
              <td>{comp_badge}</td>
              <td style="font-variant-numeric:tabular-nums;">{float(r.get('latency_ms', 0)):.0f} ms</td>
              <td>${float(r.get('estimated_cost_usd', 0)):.6f}</td>
              <td>{ver_badge}</td>
            </tr>
            """
        )
    st.markdown(
        f"""
        <div style="border:1px solid #E2E8F0;border-radius:12px;overflow:auto;background:#FFFFFF;">
        <table style="width:100%;border-collapse:collapse;font-size:0.84rem;">
          <thead>
            <tr style="background:#F8FAFC;text-align:left;">
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Query ID</th>
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Query</th>
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Route</th>
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Complexity</th>
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Latency</th>
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Cost</th>
              <th style="padding:10px 14px;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Verification</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(aggregator: MetricsAggregator) -> None:
    """Render the System Overview landing page."""
    render_page_header(
        "System Overview",
        "Monitor intelligent inference routing, execution performance, and resource efficiency.",
    )

    summary = aggregator.get_summary()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Queries",
            f"{summary.total_queries:,}",
            "Queries executed and logged in SQLite",
            icon="&#9636;",
        )
    with k2:
        render_kpi_card(
            "Average Latency",
            f"{summary.avg_latency_ms:.0f} ms",
            "Mean end-to-end execution time",
            icon="&#9201;",
        )
    with k3:
        render_kpi_card(
            "Est. Cost per Query",
            f"${summary.avg_cost_usd:.6f}",
            f"Total: ${summary.total_cost_usd:.6f} across all queries",
            icon="&#36;",
        )
    with k4:
        render_kpi_card(
            "Verification Success",
            f"{summary.verification_success_rate:.1f}%",
            f"Retry rate {summary.retry_rate:.1f}% · API error rate {summary.api_failure_rate:.1f}%",
            icon="&#10003;",
        )

    if summary.total_queries == 0:
        render_section("Recent Activity")
        render_empty_state(
            "No queries logged yet",
            "Run a few queries in the AI Playground to populate routing and performance telemetry.",
            icon="&#128172;",
        )
        return

    df = aggregator.get_recent_dataframe(limit=200)

    render_section("Performance Analytics", "Volume, latency, and cost trends from logged executions.")
    _performance_analytics(df)

    render_section("Routing Distribution", "Share of queries across the three execution routes.")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        _routing_distribution(summary)
    with c2:
        counts = df["selected_route"].value_counts()
        bar_df = pd.DataFrame(
            {
                "Route": [f"{r.title() if r != 'KNOWLEDGE' else 'Knowledge'}" for r in counts.index],
                "Queries": counts.values,
            }
        )
        fig = px.bar(
            bar_df,
            x="Queries",
            y="Route",
            orientation="h",
            color="Route",
            color_discrete_sequence=[ROUTE_COLORS.get(r.upper().split()[0], "#2563EB") for r in bar_df["Route"]],
        )
        apply_light_chart(fig, "Queries by Route")
        fig.update_layout(showlegend=False)
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    render_section("Recent Activity", "Most recent query executions with routing and verification status.")
    _recent_activity(df)

    with st.expander("Maintenance"):
        st.caption(
            f"Total cumulative estimated cost: **${summary.total_cost_usd:.6f}** · "
            f"Retry rate: **{summary.retry_rate:.1f}%**"
        )
        if st.button("Clear Execution History", type="secondary"):
            aggregator.db.clear_logs()
            st.success("SQLite query logs cleared.")
            st.rerun()
