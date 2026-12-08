"""Heuristic confidence scoring using measurable execution and verification signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from engines.rag_engine import RetrievedChunk
from utils.helpers import jaccard_similarity, tokenize_words


@dataclass
class ConfidenceAssessment:
    """Measurable heuristic confidence report (not a calibrated probability)."""

    score: float
    level: str  # HIGH | MEDIUM | LOW
    signals: Dict[str, Any]
    limitations_note: str


def compute_confidence(
    route: str,
    answer: str,
    retrieved_chunks: List[RetrievedChunk],
    citations_present: bool,
    tool_success: bool | None,
    verification_passed: bool,
    missing_evidence: bool,
    abstained: bool,
) -> ConfidenceAssessment:
    """Compute a heuristic confidence score from observable pipeline signals."""
    if abstained or missing_evidence:
        return ConfidenceAssessment(
            score=0.20,
            level="LOW",
            signals={
                "missing_evidence": missing_evidence,
                "abstained": abstained,
                "verification_passed": verification_passed,
            },
            limitations_note=(
                "Heuristic indicator based on evidence & verification checks, "
                "not a statistically calibrated probability."
            ),
        )

    score = 0.65 if route == "FAST" else 0.50

    max_retrieval_score = max((c.score for c in retrieved_chunks), default=0.0)
    evidence_overlap = 0.0
    if retrieved_chunks and answer:
        ans_tokens = tokenize_words(answer)
        ctx_tokens = tokenize_words(" ".join(c.text for c in retrieved_chunks))
        evidence_overlap = round(jaccard_similarity(ans_tokens, ctx_tokens), 4)

    if route == "KNOWLEDGE":
        score = 0.30
        score += min(0.35, max_retrieval_score * 0.60)
        if citations_present:
            score += 0.15
        score += min(0.15, evidence_overlap * 0.50)
        if verification_passed:
            score += 0.10
    elif route == "ADVANCED":
        score = 0.45
        if verification_passed:
            score += 0.30
        if tool_success is True:
            score += 0.15
        elif tool_success is False:
            score -= 0.15
        if retrieved_chunks and citations_present:
            score += 0.05
    else:  # FAST
        if verification_passed:
            score += 0.15

    score = round(max(0.0, min(0.98, score)), 3)
    if score >= 0.75:
        level = "HIGH"
    elif score >= 0.55:
        level = "MEDIUM"
    else:
        level = "LOW"

    return ConfidenceAssessment(
        score=score,
        level=level,
        signals={
            "route": route,
            "max_retrieval_score": max_retrieval_score,
            "citations_present": citations_present,
            "evidence_overlap_jaccard": evidence_overlap,
            "tool_success": tool_success,
            "verification_passed": verification_passed,
            "missing_evidence": missing_evidence,
        },
        limitations_note=(
            "Heuristic indicator combining retrieval relevance, citation presence, "
            "tool status, and verification checks — not a calibrated probability."
        ),
    )
