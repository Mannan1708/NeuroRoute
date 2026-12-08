"""Aggregation and KPI calculation over recorded SQLite execution telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd

from monitoring.database import DatabaseManager


@dataclass
class SystemMetricsSummary:
    """Aggregated system performance and routing KPIs."""

    total_queries: int
    avg_latency_ms: float
    avg_cost_usd: float
    total_cost_usd: float
    fast_count: int
    knowledge_count: int
    advanced_count: int
    fast_pct: float
    knowledge_pct: float
    advanced_pct: float
    verification_success_rate: float
    retry_rate: float
    api_failure_rate: float


class MetricsAggregator:
    """Computes summary KPIs and recent history DataFrames from SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get_summary(self) -> SystemMetricsSummary:
        rows = self.db.fetch_all()
        total = len(rows)
        if total == 0:
            return SystemMetricsSummary(
                total_queries=0,
                avg_latency_ms=0.0,
                avg_cost_usd=0.0,
                total_cost_usd=0.0,
                fast_count=0,
                knowledge_count=0,
                advanced_count=0,
                fast_pct=0.0,
                knowledge_pct=0.0,
                advanced_pct=0.0,
                verification_success_rate=0.0,
                retry_rate=0.0,
                api_failure_rate=0.0,
            )

        fast_c = sum(1 for r in rows if r["selected_route"] == "FAST")
        know_c = sum(1 for r in rows if r["selected_route"] == "KNOWLEDGE")
        adv_c = sum(1 for r in rows if r["selected_route"] == "ADVANCED")

        avg_lat = sum(float(r["latency_ms"]) for r in rows) / total
        tot_cost = sum(float(r["estimated_cost_usd"]) for r in rows)
        avg_cost = tot_cost / total

        ver_passed = sum(1 for r in rows if int(r["verification_passed"]) == 1)
        retried = sum(1 for r in rows if int(r["retries"]) > 0)
        errors = sum(1 for r in rows if r["final_status"] == "ERROR")

        return SystemMetricsSummary(
            total_queries=total,
            avg_latency_ms=round(avg_lat, 2),
            avg_cost_usd=round(avg_cost, 6),
            total_cost_usd=round(tot_cost, 6),
            fast_count=fast_c,
            knowledge_count=know_c,
            advanced_count=adv_c,
            fast_pct=round((fast_c / total) * 100.0, 1),
            knowledge_pct=round((know_c / total) * 100.0, 1),
            advanced_pct=round((adv_c / total) * 100.0, 1),
            verification_success_rate=round((ver_passed / total) * 100.0, 1),
            retry_rate=round((retried / total) * 100.0, 1),
            api_failure_rate=round((errors / total) * 100.0, 1),
        )

    def get_recent_dataframe(self, limit: int = 100) -> pd.DataFrame:
        """Return recent query logs as a clean pandas DataFrame."""
        rows = self.db.fetch_all(limit=limit)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        cols = [
            "query_id",
            "timestamp",
            "query_text",
            "predicted_complexity",
            "detected_task_type",
            "selected_route",
            "selected_model",
            "verification_status",
            "confidence_score",
            "input_tokens",
            "output_tokens",
            "estimated_cost_usd",
            "latency_ms",
            "retries",
            "final_status",
        ]
        available = [c for c in cols if c in df.columns]
        return df[available]

    def get_all_records(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Return full records including details_json for the Routing Inspector."""
        return self.db.fetch_all(limit=limit)
