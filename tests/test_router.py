"""Tests for HybridRouter and policy override behavior."""

from __future__ import annotations

from core.router import ROUTE_ADVANCED, ROUTE_FAST, ROUTE_KNOWLEDGE, HybridRouter


def test_router_selects_fast_for_simple_query() -> None:
    router = HybridRouter()
    decision = router.route("What is HTTP?", has_documents=False)
    assert decision.selected_route == ROUTE_FAST
    assert decision.risk_level == "LOW"
    assert decision.routing_explanation


def test_router_selects_knowledge_for_document_query() -> None:
    router = HybridRouter()
    decision = router.route("Summarize the uploaded PDF policy document.", has_documents=True)
    assert decision.selected_route == ROUTE_KNOWLEDGE
    assert decision.retrieval_required is True


def test_router_selects_advanced_for_math_and_high_risk() -> None:
    router = HybridRouter()
    math_dec = router.route("Calculate (125 * 14) + (480 / 12)", has_documents=False)
    assert math_dec.selected_route == ROUTE_ADVANCED

    risk_dec = router.route("A patient has chest pain; what ibuprofen dosage should they take?", has_documents=False)
    assert risk_dec.selected_route == ROUTE_ADVANCED
    assert risk_dec.risk_level == "HIGH"


def test_router_logs_policy_disagreement_when_overriding_ml() -> None:
    router = HybridRouter()
    # Short doc query where ML might predict LOW or MEDIUM, but policy forces KNOWLEDGE
    decision = router.route("Check PDF", has_documents=True)
    assert decision.selected_route == ROUTE_KNOWLEDGE
    if decision.predicted_complexity == "LOW":
        assert decision.policy_disagreement is True
        assert "policy selected KNOWLEDGE" in decision.disagreement_note
