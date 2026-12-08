"""Benchmark dataset loader and sample knowledge base fixture."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd

from config import AppConfig, get_config
from engines.rag_engine import RAGEngine

SAMPLE_SPEC_DOC_NAME = "neuroroute_architecture_spec.pdf"
SAMPLE_SPEC_TEXT = (
    "NeuroRoute Lite Architecture Specification (Section 1: Overview). "
    "NeuroRoute Lite implements three adaptive execution paths: FAST, KNOWLEDGE, and ADVANCED. "
    "The SLA uptime target in the policy document is 99.9% availability with a P95 latency budget of 450 ms for FAST queries. "
    "API keys must never be hardcoded and are loaded strictly from environment variables. "
    "When no API credentials are configured, the system enters a clearly labeled DEMO MODE fallback. "
    "Section 2: Data Retention and Encryption. All stored telemetry in SQLite avoids raw API secrets, "
    "and uploaded documents are encrypted at rest in enterprise deployments with a 30-day retention policy. "
    "Section 3: Verification. When retrieval similarity confidence is below the configured minimum threshold, "
    "NeuroRoute refuses to fabricate citations and returns an Insufficient Evidence notice."
)


@dataclass
class BenchmarkItem:
    """Single benchmark test case."""

    id: int
    query: str
    task_category: str
    expected_route: str
    intended_behavior: str


def load_benchmark_queries(csv_path: Path | None = None) -> List[BenchmarkItem]:
    """Load the 60-query benchmark CSV."""
    cfg = get_config()
    path = csv_path or cfg.benchmark_csv_path
    df = pd.read_csv(path)
    items: List[BenchmarkItem] = []
    for _, row in df.iterrows():
        items.append(
            BenchmarkItem(
                id=int(row["id"]),
                query=str(row["query"]),
                task_category=str(row["task_category"]),
                expected_route=str(row["expected_route"]).strip().upper(),
                intended_behavior=str(row["intended_behavior"]),
            )
        )
    return items


def build_benchmark_rag(config: AppConfig) -> RAGEngine:
    """Create an isolated non-persistent RAGEngine seeded with the sample spec document."""
    rag = RAGEngine(config=config, persist=False)
    rag.ingest_text(doc_name=SAMPLE_SPEC_DOC_NAME, text=SAMPLE_SPEC_TEXT, page_num=1)
    return rag
