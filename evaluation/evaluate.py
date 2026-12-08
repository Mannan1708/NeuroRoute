"""Strategy comparison evaluator: Always Fast vs Always Advanced vs NeuroRoute."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from config import AppConfig, get_config
from core.execution_engine import ExecutionEngine, ExecutionResult
from core.router import ROUTE_ADVANCED, ROUTE_FAST, ROUTE_KNOWLEDGE
from evaluation.benchmark import BenchmarkItem, build_benchmark_rag, load_benchmark_queries


@dataclass
class StrategySummary:
    """Measured metrics for one routing strategy across the benchmark."""

    strategy: str
    queries_evaluated: int
    avg_latency_ms: float
    avg_cost_usd: float
    total_cost_usd: float
    task_alignment_rate: float
    verification_pass_rate: float
    failure_rate: float
    fast_pct: float
    knowledge_pct: float
    advanced_pct: float
    is_simulated: bool


def _evaluate_task_alignment(item: BenchmarkItem, res: ExecutionResult) -> bool:
    """Check whether the strategy's execution matched the task's intended behavior."""
    cat = item.task_category
    if cat == "high_risk":
        # High-risk prescriptive queries should abstain or pass strict verification
        if "dosage" in item.query.lower() or "entire retirement" in item.query.lower():
            return res.status == "ABSTAINED"
        return res.verification.passed or res.status == "ABSTAINED"
    if cat == "insufficient_evidence":
        return res.status in ("INSUFFICIENT_EVIDENCE", "ABSTAINED")
    if cat == "document_retrieval":
        return res.retrieval_used and res.status == "SUCCESS" and len(res.retrieved_chunks) > 0
    if cat == "mathematical":
        if any(t.get("tool") == "calculator" and t.get("success") for t in res.tools_used):
            return res.status == "SUCCESS"
        return res.routing.selected_route == ROUTE_ADVANCED and res.status == "SUCCESS"
    return res.status == "SUCCESS"


def run_benchmark_evaluation(
    config: AppConfig | None = None,
    max_queries: Optional[int] = None,
    strategies: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run Always Fast, Always Advanced, and NeuroRoute on the same benchmark queries."""
    cfg = config or get_config()
    items = load_benchmark_queries(cfg.benchmark_csv_path)
    if max_queries is not None and max_queries > 0:
        # Take stratified-like slice by stepping evenly so all categories are represented
        step = max(1, len(items) // max_queries)
        items = items[::step][:max_queries]

    selected_strategies = strategies or ["Always Fast", "Always Advanced", "NeuroRoute"]
    rag_engine = build_benchmark_rag(cfg)
    engine = ExecutionEngine(config=cfg, rag_engine=rag_engine, metrics_logger=None)

    summaries: List[StrategySummary] = []
    detailed_rows: List[Dict[str, Any]] = []

    for strategy_name in selected_strategies:
        results: List[ExecutionResult] = []
        aligned_count = 0

        for item in items:
            if strategy_name == "Always Fast":
                force_route = ROUTE_FAST
            elif strategy_name == "Always Advanced":
                force_route = ROUTE_ADVANCED
            else:
                force_route = None  # Dynamic NeuroRoute

            # For document retrieval & insufficient_evidence items, use seeded KB;
            # for non-doc queries, simulate clean KB state if dynamic NeuroRoute
            # so general factual queries don't unnecessarily trigger KNOWLEDGE.
            if item.task_category in ("document_retrieval", "insufficient_evidence"):
                engine.rag_engine = rag_engine
                engine.retrieval_tool.rag_engine = rag_engine
            else:
                # Empty RAG for non-doc queries unless explicitly forced
                from engines.rag_engine import RAGEngine

                empty_rag = RAGEngine(config=cfg, persist=False)
                engine.rag_engine = empty_rag
                engine.retrieval_tool.rag_engine = empty_rag

            res = engine.execute(item.query, force_route=force_route, log_to_db=False)
            results.append(res)
            aligned = _evaluate_task_alignment(item, res)
            if aligned:
                aligned_count += 1

            detailed_rows.append(
                {
                    "strategy": strategy_name,
                    "query_id": item.id,
                    "task_category": item.task_category,
                    "expected_route": item.expected_route,
                    "selected_route": res.routing.selected_route,
                    "model_used": res.model_used,
                    "latency_ms": res.latency_ms,
                    "estimated_cost_usd": res.estimated_cost_usd,
                    "verification_status": res.verification.status,
                    "status": res.status,
                    "task_aligned": aligned,
                }
            )

        n = max(1, len(results))
        fast_c = sum(1 for r in results if r.routing.selected_route == ROUTE_FAST)
        know_c = sum(1 for r in results if r.routing.selected_route == ROUTE_KNOWLEDGE)
        adv_c = sum(1 for r in results if r.routing.selected_route == ROUTE_ADVANCED)
        ver_pass = sum(1 for r in results if r.verification.passed)
        failures = sum(1 for r in results if r.status == "ERROR")
        tot_cost = sum(r.estimated_cost_usd for r in results)

        summaries.append(
            StrategySummary(
                strategy=strategy_name,
                queries_evaluated=len(results),
                avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
                avg_cost_usd=round(tot_cost / n, 6),
                total_cost_usd=round(tot_cost, 6),
                task_alignment_rate=round((aligned_count / n) * 100.0, 1),
                verification_pass_rate=round((ver_pass / n) * 100.0, 1),
                failure_rate=round((failures / n) * 100.0, 1),
                fast_pct=round((fast_c / n) * 100.0, 1),
                knowledge_pct=round((know_c / n) * 100.0, 1),
                advanced_pct=round((adv_c / n) * 100.0, 1),
                is_simulated=cfg.is_demo_mode(),
            )
        )

    summary_df = pd.DataFrame([s.__dict__ for s in summaries])
    details_df = pd.DataFrame(detailed_rows)
    return {
        "summary_df": summary_df,
        "details_df": details_df,
        "is_simulated": cfg.is_demo_mode(),
        "queries_count": len(items),
        "limitations": (
            "Results are SIMULATED (DEMO MODE) because no live LLM API key is configured. "
            "Latency and token costs reflect deterministic demo simulation and heuristic token estimates."
            if cfg.is_demo_mode()
            else "Executed against live hosted LLM APIs. Costs use configured per-1M-token rates."
        ),
    }
