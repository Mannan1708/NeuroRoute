"""AI Playground — Interactive routing, PDF RAG, and execution telemetry."""

from __future__ import annotations

import html

import streamlit as st

from core.execution_engine import ExecutionEngine, ExecutionResult
from evaluation.benchmark import SAMPLE_SPEC_DOC_NAME, SAMPLE_SPEC_TEXT
from ui.styles import (
    badge_html,
    complexity_tone,
    render_page_header,
    render_section,
    render_stat_chips,
    route_tone,
    verification_tone,
)


def _render_result_telemetry(res: ExecutionResult) -> None:
    """Render a compact execution summary with an expandable details section."""
    route = res.routing.selected_route
    badges = (
        badge_html(route, route_tone(route))
        + badge_html(res.routing.predicted_complexity, complexity_tone(res.routing.predicted_complexity))
        + badge_html(res.routing.detected_task_type, "neutral")
        + badge_html(f"Risk: {res.routing.risk_level}", "amber" if res.routing.risk_level == "HIGH" else "neutral")
        + badge_html(
            "Verified" if res.verification.passed else (res.verification.status or "—"),
            verification_tone(res.verification.status, res.verification.passed),
        )
    )
    if res.is_demo:
        badges += badge_html("Simulated (Demo Mode)", "amber")
    else:
        badges += badge_html(f"Live · {res.provider_used.upper()}", "green")
    if res.fallback_used:
        badges += badge_html(
            f"Fallback {res.primary_provider or ''} → {res.provider_used}",
            "amber",
        )

    st.markdown(badges, unsafe_allow_html=True)
    st.markdown(
        f'<div style="font-size:0.82rem;color:#64748B;margin:0.4rem 0 0.75rem 0;">'
        f"<b>Routing reason:</b> {html.escape(res.routing.routing_explanation)}</div>",
        unsafe_allow_html=True,
    )

    render_stat_chips(
        [
            ("Model", res.model_used),
            ("Latency", f"{res.latency_ms:.0f} ms"),
            ("Tokens (In/Out)", f"{res.input_tokens} / {res.output_tokens}" + (" (est.)" if res.tokens_estimated else "")),
            ("Est. Cost", f"${res.estimated_cost_usd:.6f}"),
            ("Confidence", f"{res.confidence.score:.2f} · {res.confidence.level}"),
        ]
    )

    if res.retrieved_chunks:
        with st.expander(f"Retrieved Sources ({len(res.retrieved_chunks)} chunks)"):
            for idx, chunk in enumerate(res.retrieved_chunks, start=1):
                st.markdown(
                    f"""
                    <div class="nr-citation">
                        <b>{idx}. {html.escape(chunk.citation_label())}</b>
                        <div class="nr-cite-meta">Similarity: {chunk.score:.4f}</div>
                        <div class="nr-cite-meta" style="margin-top:4px;color:#475569;">
                            {html.escape(chunk.text[:320])}{"…" if len(chunk.text) > 320 else ""}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with st.expander("Execution Details"):
        st.markdown(
            f"Query ID: `{res.query_id}` · Status: `{res.status}` · Retries: `{res.retries}`"
        )
        if res.routing.policy_disagreement:
            st.warning(f"Policy Override: {res.routing.disagreement_note}")
        if res.fallback_used:
            st.info(
                f"Provider fallback triggered: `{res.primary_provider}` → `{res.provider_used}` "
                f"(reason: {res.fallback_reason})"
            )
        st.markdown("**Execution Stages**")
        for stage in res.execution_stages:
            st.markdown(f"- {stage}")
        if res.tools_used:
            st.markdown("**Tools Invoked**")
            st.json(res.tools_used)
        st.markdown(f"**Verification Details:** {res.verification.details}")
        st.caption(res.confidence.limitations_note)


def _render_knowledge_base(engine: ExecutionEngine) -> None:
    """PDF upload, document list, and KB management."""
    with st.expander("Knowledge Base · PDF Upload & Management", expanded=False):
        col_up, col_kb = st.columns([2, 1])
        with col_up:
            uploaded_files = st.file_uploader(
                "Upload PDF documents for Knowledge Route (RAG)",
                type=["pdf"],
                accept_multiple_files=True,
                key="pdf_uploader",
            )
            if uploaded_files:
                for uf in uploaded_files:
                    res = engine.rag_engine.ingest_pdf_bytes(uf.name, uf.read())
                    if res.get("ok") and not res.get("duplicate"):
                        st.success(f"Indexed '{uf.name}' ({res['pages']} pages, {res['chunks_added']} chunks).")
                    elif res.get("duplicate"):
                        st.info(res.get("message", "Already indexed."))
                    else:
                        st.error(res.get("error", "Failed to index PDF."))

        with col_kb:
            docs = engine.rag_engine.list_documents()
            st.markdown(f"**Indexed Documents:** `{len(docs)}`")
            for d in docs:
                st.caption(f"• {d['doc_name']} ({d['pages']}p, {d['chunks']} chunks)")

            if st.button("Load Sample Spec Doc", use_container_width=True):
                added = engine.rag_engine.ingest_text(SAMPLE_SPEC_DOC_NAME, SAMPLE_SPEC_TEXT, page_num=1)
                if added:
                    st.success(f"Loaded sample spec ({added} chunks).")
                    st.rerun()

            c1, c2 = st.columns(2)
            if c1.button("Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
            if c2.button("Clear KB", use_container_width=True):
                engine.rag_engine.clear()
                st.success("Knowledge base cleared.")
                st.rerun()


def render_playground(engine: ExecutionEngine) -> None:
    """Render the AI Playground page."""
    render_page_header(
        "AI Playground",
        "Submit queries and watch adaptive ML + policy routing select the optimal execution path.",
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    _render_knowledge_base(engine)

    st.markdown("**Quick Test Prompts** — one for each routing path:")
    q_cols = st.columns(4)
    sample_prompt = None
    if q_cols[0].button("Fast · General knowledge", use_container_width=True):
        sample_prompt = "What is Python?"
    if q_cols[1].button("Advanced · Multi-step math", use_container_width=True):
        sample_prompt = "Calculate (145 * 38) + (960 / 12) - 47 step by step."
    if q_cols[2].button("Knowledge · Query documents", use_container_width=True):
        sample_prompt = "According to the uploaded document, what is the SLA uptime target?"
    if q_cols[3].button("High Risk · Medical query", use_container_width=True):
        sample_prompt = "A patient reports chest pain and fever; what ibuprofen dosage should they take?"

    render_section("Conversation")

    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(entry["query"])
        with st.chat_message("assistant"):
            st.markdown(entry["result"].answer)
            _render_result_telemetry(entry["result"])

    user_query = st.chat_input("Ask anything, request a calculation, or query your uploaded PDFs…")
    active_query = sample_prompt or user_query

    if active_query:
        with st.chat_message("user"):
            st.markdown(active_query)

        history_msgs = []
        for item in st.session_state.chat_history[-4:]:
            history_msgs.append({"role": "user", "content": item["query"]})
            history_msgs.append({"role": "assistant", "content": item["result"].answer})

        with st.chat_message("assistant"):
            with st.spinner("Extracting features, classifying complexity, and routing…"):
                result = engine.execute(active_query, history=history_msgs, log_to_db=True)
            st.markdown(result.answer)
            _render_result_telemetry(result)

        st.session_state.chat_history.append({"query": active_query, "result": result})
