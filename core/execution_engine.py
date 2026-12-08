"""End-to-end Adaptive Execution Engine connecting Router, LLM, RAG, Tools, Verifier, and Metrics."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import AppConfig, get_config
from core.confidence import ConfidenceAssessment, compute_confidence
from core.router import ROUTE_ADVANCED, ROUTE_FAST, ROUTE_KNOWLEDGE, HybridRouter, RoutingDecision
from core.verifier import AnswerVerifier, VerificationResult
from engines.llm_engine import LLMEngine, LLMResponse
from engines.rag_engine import RAGEngine, RetrievedChunk
from engines.tools import CalculatorTool, RetrievalTool, ToolResult, WebSearchAdapter
from monitoring.logger import MetricsLogger
from utils.helpers import generate_query_id, sanitize_text, utc_now_iso

logger = logging.getLogger("neuroroute.execution")


@dataclass
class ExecutionResult:
    """Complete execution trace and output for a processed user query."""

    query_id: str
    timestamp: str
    query: str
    answer: str
    routing: RoutingDecision
    model_used: str
    provider_used: str
    is_demo: bool
    retrieval_used: bool
    retrieved_chunks: List[RetrievedChunk]
    tools_used: List[Dict[str, Any]]
    verification: VerificationResult
    confidence: ConfidenceAssessment
    input_tokens: int
    output_tokens: int
    tokens_estimated: bool
    estimated_cost_usd: float
    latency_ms: float
    retries: int
    status: str  # SUCCESS | ABSTAINED | INSUFFICIENT_EVIDENCE | ERROR
    execution_stages: List[str] = field(default_factory=list)
    error: Optional[str] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    primary_provider: Optional[str] = None


class ExecutionEngine:
    """Orchestrates adaptive query routing, execution, verification, and metrics logging."""

    def __init__(
        self,
        config: AppConfig | None = None,
        rag_engine: RAGEngine | None = None,
        router: HybridRouter | None = None,
        llm_engine: LLMEngine | None = None,
        metrics_logger: MetricsLogger | None = None,
    ) -> None:
        self.config = config or get_config()
        self.rag_engine = rag_engine or RAGEngine(self.config)
        self.router = router or HybridRouter(self.config)
        self.llm_engine = llm_engine or LLMEngine(self.config)
        self.verifier = AnswerVerifier(self.config, self.llm_engine)
        self.calculator = CalculatorTool()
        self.retrieval_tool = RetrievalTool(self.rag_engine)
        self.web_search = WebSearchAdapter(self.config.tavily_api_key)
        self.metrics_logger = metrics_logger

    def execute(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
        force_route: Optional[str] = None,
        log_to_db: bool = True,
    ) -> ExecutionResult:
        """Execute a user query end-to-end through the selected pipeline."""
        start_time = time.perf_counter()
        query_id = generate_query_id()
        timestamp = utc_now_iso()
        cleaned_query = sanitize_text(query)
        stages: List[str] = []

        if not cleaned_query:
            empty_decision = self.router.route("hello", has_documents=False, force_route=ROUTE_FAST)
            return ExecutionResult(
                query_id=query_id,
                timestamp=timestamp,
                query="",
                answer="Please enter a non-empty query.",
                routing=empty_decision,
                model_used="none",
                provider_used="none",
                is_demo=self.config.is_demo_mode(),
                retrieval_used=False,
                retrieved_chunks=[],
                tools_used=[],
                verification=VerificationResult(
                    passed=False,
                    status="ABSTAINED",
                    issues=["Empty query submitted."],
                    should_retry=False,
                    should_abstain=True,
                    details="Empty query rejected before LLM invocation.",
                ),
                confidence=ConfidenceAssessment(
                    score=0.0,
                    level="LOW",
                    signals={"empty_query": True},
                    limitations_note="No query provided.",
                ),
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=True,
                estimated_cost_usd=0.0,
                latency_ms=0.0,
                retries=0,
                status="ERROR",
                execution_stages=["Validation: Empty query rejected"],
                error="Empty query.",
            )

        stages.append("1. Feature Extraction & ML Complexity Prediction")
        routing = self.router.route(
            cleaned_query,
            has_documents=self.rag_engine.has_documents(),
            force_route=force_route,
        )
        stages.append(f"2. Hybrid Policy Routing -> {routing.selected_route}")

        if routing.selected_route == ROUTE_FAST:
            result = self._run_fast_route(query_id, timestamp, cleaned_query, routing, history, stages, start_time)
        elif routing.selected_route == ROUTE_KNOWLEDGE:
            result = self._run_knowledge_route(query_id, timestamp, cleaned_query, routing, stages, start_time)
        else:
            result = self._run_advanced_route(query_id, timestamp, cleaned_query, routing, stages, start_time)

        if log_to_db and self.metrics_logger is not None:
            try:
                self.metrics_logger.log_execution(result)
            except Exception as exc:
                logger.warning("Failed to persist metrics for %s: %s", query_id, exc)

        return result

    def _run_fast_route(
        self,
        query_id: str,
        timestamp: str,
        query: str,
        routing: RoutingDecision,
        history: Optional[List[Dict[str, str]]],
        stages: List[str],
        start_time: float,
    ) -> ExecutionResult:
        stages.append("3. Fast LLM Generation")
        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": "You are NeuroRoute Fast Assistant. Provide concise, accurate answers.",
            }
        ]
        if history:
            for msg in history[-4:]:
                if msg.get("role") in ("user", "assistant"):
                    messages.append({"role": msg["role"], "content": msg["content"][:500]})
        messages.append({"role": "user", "content": query})

        llm_resp = self.llm_engine.generate(
            messages=messages, tier="fast", route=ROUTE_FAST, temperature=0.2, max_tokens=512
        )
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        if not llm_resp.ok:
            return self._build_error_result(query_id, timestamp, query, routing, llm_resp, stages, elapsed_ms)

        verification = VerificationResult(
            passed=True,
            status="PASS_BASIC",
            issues=[],
            should_retry=False,
            should_abstain=False,
            details="Fast route completed (lightweight sanity check).",
        )
        confidence = compute_confidence(
            route=ROUTE_FAST,
            answer=llm_resp.content,
            retrieved_chunks=[],
            citations_present=False,
            tool_success=None,
            verification_passed=True,
            missing_evidence=False,
            abstained=False,
        )
        stages.append("4. Metrics Recorded")
        cost = self.config.estimate_cost(llm_resp.model, llm_resp.input_tokens, llm_resp.output_tokens)

        return ExecutionResult(
            query_id=query_id,
            timestamp=timestamp,
            query=query,
            answer=llm_resp.content,
            routing=routing,
            model_used=llm_resp.model,
            provider_used=llm_resp.provider,
            is_demo=llm_resp.is_demo,
            retrieval_used=False,
            retrieved_chunks=[],
            tools_used=[],
            verification=verification,
            confidence=confidence,
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
            tokens_estimated=llm_resp.tokens_estimated,
            estimated_cost_usd=cost,
            latency_ms=elapsed_ms,
            retries=0,
            status="SUCCESS",
            execution_stages=stages,
            fallback_used=llm_resp.fallback_used,
            fallback_reason=llm_resp.fallback_reason,
            primary_provider=llm_resp.primary_provider,
        )

    def _run_knowledge_route(
        self,
        query_id: str,
        timestamp: str,
        query: str,
        routing: RoutingDecision,
        stages: List[str],
        start_time: float,
    ) -> ExecutionResult:
        stages.append("3. Vector Retrieval (FAISS Top-K)")
        chunks = self.rag_engine.retrieve(query, top_k=self.config.top_k)
        max_score = max((c.score for c in chunks), default=0.0)

        if not chunks or max_score < self.config.min_retrieval_score:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            stages.append("4. Evidence Check -> Insufficient Evidence")
            verification = self.verifier.verify_knowledge(query, "", chunks)
            confidence = compute_confidence(
                route=ROUTE_KNOWLEDGE,
                answer="",
                retrieved_chunks=chunks,
                citations_present=False,
                tool_success=False,
                verification_passed=False,
                missing_evidence=True,
                abstained=True,
            )
            reason = (
                "No documents are currently uploaded in the knowledge base."
                if not self.rag_engine.has_documents()
                else f"The knowledge base did not contain sufficiently relevant evidence (top similarity={max_score:.3f})."
            )
            answer = (
                f"**Insufficient Evidence in Knowledge Base**\n\n{reason} "
                "Please upload a relevant PDF or rephrase your question rather than relying on ungrounded guesses."
            )
            return ExecutionResult(
                query_id=query_id,
                timestamp=timestamp,
                query=query,
                answer=answer,
                routing=routing,
                model_used="none",
                provider_used="rag_guard",
                is_demo=self.config.is_demo_mode(),
                retrieval_used=True,
                retrieved_chunks=chunks,
                tools_used=[{"tool": "retrieval", "success": False, "chunks": len(chunks)}],
                verification=verification,
                confidence=confidence,
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=True,
                estimated_cost_usd=0.0,
                latency_ms=elapsed_ms,
                retries=0,
                status="INSUFFICIENT_EVIDENCE",
                execution_stages=stages,
            )

        context_block = "\n\n".join(
            f"[Source: {c.citation_label()} | score={c.score}]\n{c.text}" for c in chunks
        )
        stages.append("4. Grounded LLM Synthesis")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are NeuroRoute Knowledge Assistant. Answer ONLY using the provided retrieved context. "
                    "Cite sources inline using [filename (p.X)]. Do not fabricate citations."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {query}",
            },
        ]
        llm_resp = self.llm_engine.generate(
            messages=messages, tier="fast", route=ROUTE_KNOWLEDGE, temperature=0.1, max_tokens=768
        )
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        if not llm_resp.ok:
            return self._build_error_result(
                query_id, timestamp, query, routing, llm_resp, stages, elapsed_ms, chunks=chunks
            )

        stages.append("5. Groundedness Verification")
        verification = self.verifier.verify_knowledge(query, llm_resp.content, chunks)
        citations_present = any(c.doc_name in llm_resp.content or f"p.{c.page_num}" in llm_resp.content for c in chunks)
        confidence = compute_confidence(
            route=ROUTE_KNOWLEDGE,
            answer=llm_resp.content,
            retrieved_chunks=chunks,
            citations_present=citations_present,
            tool_success=True,
            verification_passed=verification.passed,
            missing_evidence=False,
            abstained=False,
        )
        cost = self.config.estimate_cost(llm_resp.model, llm_resp.input_tokens, llm_resp.output_tokens)

        return ExecutionResult(
            query_id=query_id,
            timestamp=timestamp,
            query=query,
            answer=llm_resp.content,
            routing=routing,
            model_used=llm_resp.model,
            provider_used=llm_resp.provider,
            is_demo=llm_resp.is_demo,
            retrieval_used=True,
            retrieved_chunks=chunks,
            tools_used=[{"tool": "retrieval", "success": True, "chunks": len(chunks)}],
            verification=verification,
            confidence=confidence,
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
            tokens_estimated=llm_resp.tokens_estimated,
            estimated_cost_usd=cost,
            latency_ms=elapsed_ms,
            retries=0,
            status="SUCCESS",
            execution_stages=stages,
            fallback_used=llm_resp.fallback_used,
            fallback_reason=llm_resp.fallback_reason,
            primary_provider=llm_resp.primary_provider,
        )

    def _run_advanced_route(
        self,
        query_id: str,
        timestamp: str,
        query: str,
        routing: RoutingDecision,
        stages: List[str],
        start_time: float,
    ) -> ExecutionResult:
        tool_results: List[ToolResult] = []
        tools_summary: List[Dict[str, Any]] = []
        retrieved_chunks: List[RetrievedChunk] = []

        # Tool 1: Calculator
        if routing.features.get("has_math_expression"):
            calc_res = self.calculator.try_solve_from_query(query)
            if calc_res is not None:
                tool_results.append(calc_res)
                tools_summary.append(
                    {"tool": "calculator", "success": calc_res.success, "output": calc_res.output}
                )

        # Tool 2: Retrieval if documents exist
        if self.rag_engine.has_documents():
            ret_res = self.retrieval_tool.run(query, top_k=self.config.top_k)
            tool_results.append(ret_res)
            if ret_res.success and isinstance(ret_res.data, list):
                retrieved_chunks = ret_res.data
            tools_summary.append(
                {"tool": "retrieval", "success": ret_res.success, "chunks": len(retrieved_chunks)}
            )

        # Tool 3: Optional Web Search Adapter
        if self.web_search.is_enabled and routing.risk_level != "HIGH":
            ws_res = self.web_search.search(query, max_results=2)
            tool_results.append(ws_res)
            tools_summary.append({"tool": "web_search", "success": ws_res.success})

        stages.append(f"3. Tool Execution ({len(tools_summary)} tools invoked)")

        tool_context = "\n".join(
            f"[{tr.tool_name} | success={tr.success}] {tr.output or tr.error}" for tr in tool_results
        )

        total_in = 0
        total_out = 0
        retries = 0
        tokens_est = False
        last_resp: Optional[LLMResponse] = None
        verification = VerificationResult(
            passed=False, status="ABSTAINED", issues=[], should_retry=False, should_abstain=True, details=""
        )

        for attempt in range(self.config.max_advanced_retries + 1):
            stages.append(f"4. Advanced LLM Reasoning (Attempt {attempt + 1})")
            retry_note = ""
            if attempt > 0 and verification.issues:
                retry_note = f"\nPrevious verification feedback to fix: {'; '.join(verification.issues)}"

            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are NeuroRoute Advanced Reasoning Engine. Provide a structured, "
                        "step-by-step, accurate response. Incorporate verified tool outputs if provided. "
                        "State uncertainty clearly if evidence is missing."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Query: {query}\n\n"
                        f"Tool Outputs:\n{tool_context or 'None'}"
                        f"{retry_note}"
                    ),
                },
            ]

            llm_resp = self.llm_engine.generate(
                messages=messages, tier="advanced", route=ROUTE_ADVANCED, temperature=0.15, max_tokens=1024
            )
            last_resp = llm_resp
            if not llm_resp.ok:
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                return self._build_error_result(
                    query_id, timestamp, query, routing, llm_resp, stages, elapsed_ms,
                    chunks=retrieved_chunks, tools_summary=tools_summary
                )

            total_in += llm_resp.input_tokens
            total_out += llm_resp.output_tokens
            tokens_est = tokens_est or llm_resp.tokens_estimated

            # Include calculator result explicitly if LLM omitted it in demo/live
            answer_text = llm_resp.content
            for tr in tool_results:
                if tr.tool_name == "calculator" and tr.success and tr.output not in answer_text:
                    answer_text = f"{answer_text}\n\n**Verified Calculator Result:** `{tr.output}`"

            stages.append(f"5. Verification Pass (Attempt {attempt + 1})")
            verification = self.verifier.verify_advanced(
                query=query,
                answer=answer_text,
                risk_level=routing.risk_level,
                tool_results=tool_results,
                attempt=attempt,
            )
            total_in += verification.verification_tokens_in
            total_out += verification.verification_tokens_out

            if verification.passed or not verification.should_retry:
                break
            retries += 1

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        assert last_resp is not None

        if verification.should_abstain:
            final_status = "ABSTAINED"
            final_answer = (
                "⚠️ **Uncertainty / Safety Abstention Notice**\n\n"
                f"NeuroRoute abstained from providing a definitive answer because verification did not pass: "
                f"{verification.details}\n\n"
                "Please consult a qualified domain professional or provide additional verified context."
            )
        else:
            final_status = "SUCCESS"
            final_answer = answer_text

        tool_ok: Optional[bool] = None
        if tool_results:
            tool_ok = any(tr.success for tr in tool_results)

        confidence = compute_confidence(
            route=ROUTE_ADVANCED,
            answer=final_answer,
            retrieved_chunks=retrieved_chunks,
            citations_present=bool(retrieved_chunks),
            tool_success=tool_ok,
            verification_passed=verification.passed,
            missing_evidence=False,
            abstained=verification.should_abstain,
        )
        cost = self.config.estimate_cost(last_resp.model, total_in, total_out)

        return ExecutionResult(
            query_id=query_id,
            timestamp=timestamp,
            query=query,
            answer=final_answer,
            routing=routing,
            model_used=last_resp.model,
            provider_used=last_resp.provider,
            is_demo=last_resp.is_demo,
            retrieval_used=bool(retrieved_chunks),
            retrieved_chunks=retrieved_chunks,
            tools_used=tools_summary,
            verification=verification,
            confidence=confidence,
            input_tokens=total_in,
            output_tokens=total_out,
            tokens_estimated=tokens_est,
            estimated_cost_usd=cost,
            latency_ms=elapsed_ms,
            retries=retries,
            status=final_status,
            execution_stages=stages,
            fallback_used=last_resp.fallback_used,
            fallback_reason=last_resp.fallback_reason,
            primary_provider=last_resp.primary_provider,
        )

    def _build_error_result(
        self,
        query_id: str,
        timestamp: str,
        query: str,
        routing: RoutingDecision,
        llm_resp: LLMResponse,
        stages: List[str],
        elapsed_ms: float,
        chunks: Optional[List[RetrievedChunk]] = None,
        tools_summary: Optional[List[Dict[str, Any]]] = None,
    ) -> ExecutionResult:
        stages.append(f"Error: {llm_resp.error}")
        return ExecutionResult(
            query_id=query_id,
            timestamp=timestamp,
            query=query,
            answer=f"**LLM Provider Error ({llm_resp.provider}):** {llm_resp.error}",
            routing=routing,
            model_used=llm_resp.model,
            provider_used=llm_resp.provider,
            is_demo=llm_resp.is_demo,
            retrieval_used=bool(chunks),
            retrieved_chunks=chunks or [],
            tools_used=tools_summary or [],
            verification=VerificationResult(
                passed=False,
                status="ABSTAINED",
                issues=[llm_resp.error or "LLM call failed."],
                should_retry=False,
                should_abstain=True,
                details="Execution failed due to provider error.",
            ),
            confidence=ConfidenceAssessment(
                score=0.0,
                level="LOW",
                signals={"api_error": True},
                limitations_note="Provider error prevented completion.",
            ),
            input_tokens=0,
            output_tokens=0,
            tokens_estimated=True,
            estimated_cost_usd=0.0,
            latency_ms=elapsed_ms,
            retries=0,
            status="ERROR",
            execution_stages=stages,
            error=llm_resp.error,
        )
