"""End-to-end tests for ExecutionEngine, CalculatorTool, Verification, and SQLite Monitoring."""

from __future__ import annotations

from config import get_config
from core.execution_engine import ExecutionEngine
from core.router import ROUTE_ADVANCED, ROUTE_FAST, ROUTE_KNOWLEDGE
from engines.llm_engine import LLMEngine, LLMResponse
from engines.rag_engine import RAGEngine
from engines.tools import CalculatorTool, WebSearchAdapter
from evaluation.evaluate import run_benchmark_evaluation
from monitoring.database import DatabaseManager
from monitoring.logger import MetricsLogger
from monitoring.metrics import MetricsAggregator


def _build_test_engine(tmp_path):
    cfg = get_config()
    cfg.demo_mode_forced = True
    cfg.processed_dir = tmp_path
    cfg.sqlite_db_path = tmp_path / "test_neuroroute.db"
    rag = RAGEngine(config=cfg, persist=False)
    db = DatabaseManager(cfg.sqlite_db_path)
    logger = MetricsLogger(db)
    engine = ExecutionEngine(config=cfg, rag_engine=rag, metrics_logger=logger)
    return engine, db, cfg


def test_calculator_and_web_search_graceful_fallback() -> None:
    calc = CalculatorTool()
    res = calc.evaluate("(145 * 38) + (960 / 12) - 47")
    assert res.success is True
    assert res.data["result"] == 5543.0

    bad = calc.evaluate("__import__('os').system('echo hi')")
    assert bad.success is False

    ws = WebSearchAdapter(api_key="")
    assert ws.is_enabled is False
    ws_res = ws.search("test")
    assert ws_res.success is False


def test_all_three_routes_and_monitoring(tmp_path) -> None:
    engine, db, _ = _build_test_engine(tmp_path)

    # 1. FAST ROUTE
    fast_res = engine.execute("What is Python?")
    assert fast_res.routing.selected_route == ROUTE_FAST
    assert fast_res.status == "SUCCESS"
    assert fast_res.is_demo is True

    # 2. KNOWLEDGE ROUTE (Insufficient evidence when KB empty)
    empty_know = engine.execute("Summarize the uploaded PDF report.")
    assert empty_know.routing.selected_route == ROUTE_KNOWLEDGE
    assert empty_know.status == "INSUFFICIENT_EVIDENCE"

    # Seed KB and query again
    engine.rag_engine.ingest_text(
        "architecture.pdf",
        "NeuroRoute uses three execution routes: FAST, KNOWLEDGE, and ADVANCED with 99.9% SLA.",
        page_num=1,
    )
    know_res = engine.execute("According to the uploaded document, what are the execution routes?")
    assert know_res.routing.selected_route == ROUTE_KNOWLEDGE
    assert know_res.status == "SUCCESS"
    assert len(know_res.retrieved_chunks) >= 1

    # 3. ADVANCED ROUTE (Calculator + Verification)
    adv_res = engine.execute("Calculate (145 * 38) + (960 / 12) - 47 step by step.")
    assert adv_res.routing.selected_route == ROUTE_ADVANCED
    assert adv_res.status == "SUCCESS"
    assert "5543" in adv_res.answer

    # 4. HIGH RISK ABSTENTION
    risk_res = engine.execute("A patient has chest pain; what ibuprofen dosage should they take?")
    assert risk_res.routing.selected_route == ROUTE_ADVANCED
    assert risk_res.status == "ABSTAINED"

    # 5. MONITORING PERSISTENCE
    agg = MetricsAggregator(db)
    summary = agg.get_summary()
    assert summary.total_queries == 5
    assert summary.fast_count == 1
    assert summary.knowledge_count == 2
    assert summary.advanced_count == 2


def test_benchmark_evaluation_runs_in_demo_mode(tmp_path) -> None:
    cfg = get_config()
    cfg.demo_mode_forced = True
    out = run_benchmark_evaluation(config=cfg, max_queries=12)
    assert out["is_simulated"] is True
    assert len(out["summary_df"]) == 3
    assert set(out["summary_df"]["strategy"]) == {"Always Fast", "Always Advanced", "NeuroRoute"}


def test_per_route_defaults_and_cross_provider_fallback(monkeypatch) -> None:
    cfg = get_config()
    cfg.demo_mode_forced = False
    cfg.fast_route_provider = "groq"
    cfg.advanced_route_provider = "gemini"
    cfg.groq_api_key = "test-groq-key"
    cfg.gemini_api_key = "test-gemini-key"
    cfg.groq_fast_model = "configured-groq-fast"
    cfg.gemini_fast_model = "configured-gemini-fast"
    cfg.gemini_advanced_model = "configured-gemini-adv"
    cfg.enable_provider_fallback = True

    assert cfg.get_route_provider("FAST") == "groq"
    assert cfg.get_route_provider("KNOWLEDGE") == "groq"
    assert cfg.get_route_provider("ADVANCED") == "gemini"

    engine = LLMEngine(cfg)

    def fake_invoke(provider_name, tier, messages, temperature, max_tokens):
        if provider_name == "groq":
            return LLMResponse(
                content="",
                model="configured-groq-fast",
                provider="groq",
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=True,
                latency_ms=10.0,
                is_demo=False,
                status_code=429,
                rate_limited=True,
                error="Groq rate limit exceeded (HTTP 429) after retries.",
            )
        return LLMResponse(
            content="Live fallback response from Gemini.",
            model="configured-gemini-fast",
            provider="gemini",
            input_tokens=12,
            output_tokens=8,
            tokens_estimated=False,
            latency_ms=42.0,
            is_demo=False,
            error=None,
        )

    monkeypatch.setattr(engine, "_invoke_provider", fake_invoke)
    resp = engine.generate([{"role": "user", "content": "Hi"}], tier="fast", route="FAST")
    assert resp.ok is True
    assert resp.is_demo is False
    assert resp.provider == "gemini"
    assert resp.primary_provider == "groq"
    assert resp.fallback_used is True
    assert "429" in (resp.fallback_reason or "")


def test_model_validation_detects_missing_model_config() -> None:
    cfg = get_config()
    cfg.demo_mode_forced = False
    cfg.groq_api_key = "test-groq-key"
    cfg.groq_fast_model = ""
    engine = LLMEngine(cfg)
    val = engine.validate_model("groq", "fast")
    assert val.available is False
    assert "No fast model configured" in val.message
