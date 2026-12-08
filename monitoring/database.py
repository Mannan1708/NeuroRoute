"""SQLite database manager for persistent query execution telemetry."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class DatabaseManager:
    """Lightweight SQLite store for NeuroRoute query execution logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    predicted_complexity TEXT NOT NULL,
                    detected_task_type TEXT NOT NULL,
                    retrieval_required INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    selected_route TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    is_demo INTEGER NOT NULL,
                    retrieval_used INTEGER NOT NULL,
                    verification_status TEXT NOT NULL,
                    verification_passed INTEGER NOT NULL,
                    confidence_score REAL NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    tokens_estimated INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    retries INTEGER NOT NULL,
                    final_status TEXT NOT NULL,
                    routing_explanation TEXT NOT NULL,
                    policy_disagreement INTEGER NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def insert_log(self, record: Dict[str, Any]) -> None:
        """Insert a single query execution record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_logs (
                    query_id, timestamp, query_text, predicted_complexity,
                    detected_task_type, retrieval_required, risk_level,
                    selected_route, selected_model, provider, is_demo,
                    retrieval_used, verification_status, verification_passed,
                    confidence_score, input_tokens, output_tokens, tokens_estimated,
                    estimated_cost_usd, latency_ms, retries, final_status,
                    routing_explanation, policy_disagreement, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["query_id"],
                    record["timestamp"],
                    record["query_text"],
                    record["predicted_complexity"],
                    record["detected_task_type"],
                    int(record["retrieval_required"]),
                    record["risk_level"],
                    record["selected_route"],
                    record["selected_model"],
                    record["provider"],
                    int(record["is_demo"]),
                    int(record["retrieval_used"]),
                    record["verification_status"],
                    int(record["verification_passed"]),
                    float(record["confidence_score"]),
                    int(record["input_tokens"]),
                    int(record["output_tokens"]),
                    int(record["tokens_estimated"]),
                    float(record["estimated_cost_usd"]),
                    float(record["latency_ms"]),
                    int(record["retries"]),
                    record["final_status"],
                    record["routing_explanation"],
                    int(record["policy_disagreement"]),
                    json.dumps(record.get("details", {})),
                ),
            )
            conn.commit()

    def fetch_all(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fetch query logs ordered from newest to oldest."""
        sql = "SELECT * FROM query_logs ORDER BY id DESC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(item.get("details_json") or "{}")
            except json.JSONDecodeError:
                item["details"] = {}
            results.append(item)
        return results

    def clear_logs(self) -> None:
        """Delete all recorded query logs."""
        with self._connect() as conn:
            conn.execute("DELETE FROM query_logs")
            conn.commit()
