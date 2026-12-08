"""Execution metrics logger bridging ExecutionResult and SQLite storage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from monitoring.database import DatabaseManager

if TYPE_CHECKING:
    from core.execution_engine import ExecutionResult


class MetricsLogger:
    """Persists execution telemetry for every processed query."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def log_execution(self, result: "ExecutionResult") -> None:
        """Convert ExecutionResult to a flat telemetry record and store it."""
        details: Dict[str, Any] = {
            "features": result.routing.features,
            "complexity_probabilities": result.routing.complexity_probabilities,
            "disagreement_note": result.routing.disagreement_note,
            "execution_stages": result.execution_stages,
            "tools_used": result.tools_used,
            "verification_issues": result.verification.issues,
            "verification_details": result.verification.details,
            "confidence_signals": result.confidence.signals,
            "retrieved_chunks": [
                {
                    "doc_name": c.doc_name,
                    "page_num": c.page_num,
                    "score": c.score,
                    "text": c.text[:250],
                }
                for c in result.retrieved_chunks
            ],
            "answer_preview": result.answer[:500],
            "error": result.error,
            "fallback_used": result.fallback_used,
            "fallback_reason": result.fallback_reason,
            "primary_provider": result.primary_provider,
        }

        record = {
            "query_id": result.query_id,
            "timestamp": result.timestamp,
            "query_text": result.query,
            "predicted_complexity": result.routing.predicted_complexity,
            "detected_task_type": result.routing.detected_task_type,
            "retrieval_required": result.routing.retrieval_required,
            "risk_level": result.routing.risk_level,
            "selected_route": result.routing.selected_route,
            "selected_model": result.model_used,
            "provider": result.provider_used,
            "is_demo": result.is_demo,
            "retrieval_used": result.retrieval_used,
            "verification_status": result.verification.status,
            "verification_passed": result.verification.passed,
            "confidence_score": result.confidence.score,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "tokens_estimated": result.tokens_estimated,
            "estimated_cost_usd": result.estimated_cost_usd,
            "latency_ms": result.latency_ms,
            "retries": result.retries,
            "final_status": result.status,
            "routing_explanation": result.routing.routing_explanation,
            "policy_disagreement": result.routing.policy_disagreement,
            "details": details,
        }
        self.db.insert_log(record)
