"""Hybrid ML + Policy Adaptive Routing Engine."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, Optional

from config import AppConfig, get_config
from core.classifier import ComplexityClassifier
from core.feature_extractor import extract_query_features

logger = logging.getLogger("neuroroute.router")

ROUTE_FAST = "FAST"
ROUTE_KNOWLEDGE = "KNOWLEDGE"
ROUTE_ADVANCED = "ADVANCED"

GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you)[!.,\s]*$",
    re.IGNORECASE,
)


@dataclass
class RoutingDecision:
    """Complete explainable routing decision for a single query."""

    query: str
    predicted_complexity: str
    complexity_probabilities: Dict[str, float]
    ml_confidence: float
    detected_task_type: str
    retrieval_required: bool
    risk_level: str
    selected_route: str
    routing_explanation: str
    policy_disagreement: bool
    disagreement_note: str
    features: Dict[str, float | int]


class HybridRouter:
    """Combines local ML complexity prediction with explicit intent, retrieval, and risk policies."""

    def __init__(
        self,
        config: AppConfig | None = None,
        classifier: ComplexityClassifier | None = None,
    ) -> None:
        self.config = config or get_config()
        self.classifier = classifier or ComplexityClassifier(self.config)

    @staticmethod
    def detect_task_type(query: str, features: Dict[str, float | int]) -> str:
        """Classify the query's primary task intent."""
        q_lower = query.lower().strip()
        if GREETING_PATTERN.match(q_lower):
            return "greeting"
        if features.get("has_risk_keywords"):
            return "high_risk"
        if features.get("has_doc_keywords"):
            return "document_retrieval"
        if features.get("has_math_expression"):
            return "math_reasoning"
        if features.get("has_multistep_reasoning"):
            return "multistep_reasoning"
        if features.get("has_comparison"):
            return "comparison"
        if features.get("has_code_keywords"):
            return "coding"
        if q_lower.startswith(("what is", "define ", "who is", "who wrote", "what does")):
            return "definition_or_factual"
        if features.get("word_count", 0) <= 4:
            return "ambiguous_or_short"
        return "general_explanation"

    @staticmethod
    def assess_risk(query: str, features: Dict[str, float | int]) -> str:
        """Assess query risk level (LOW, MEDIUM, HIGH)."""
        if features.get("has_risk_keywords"):
            return "HIGH"
        q_lower = query.lower()
        if any(term in q_lower for term in ("production", "financial", "contract", "medical", "legal")):
            return "MEDIUM"
        return "LOW"

    def route(
        self,
        query: str,
        has_documents: bool = False,
        force_route: Optional[str] = None,
    ) -> RoutingDecision:
        """Determine the optimal execution route and produce a concise explanation."""
        ml_pred = self.classifier.predict(query)
        features = ml_pred.features
        task_type = self.detect_task_type(query, features)
        risk_level = self.assess_risk(query, features)

        # Retrieval is required if query references documents/PDFs/KB,
        # or if documents are uploaded and the query isn't a greeting or pure arithmetic.
        explicit_doc_req = bool(features.get("has_doc_keywords"))
        retrieval_required = explicit_doc_req or (
            has_documents and task_type not in ("greeting", "math_reasoning")
        )

        # Determine what ML alone would suggest
        ml_suggested_route = {
            "LOW": ROUTE_FAST,
            "MEDIUM": ROUTE_KNOWLEDGE if retrieval_required else ROUTE_FAST,
            "HIGH": ROUTE_ADVANCED,
        }.get(ml_pred.label, ROUTE_FAST)

        reasons: list[str] = []
        policy_disagreement = False
        disagreement_note = ""

        if force_route in (ROUTE_FAST, ROUTE_KNOWLEDGE, ROUTE_ADVANCED):
            selected_route = force_route
            reasons.append(f"Route explicitly overridden to {force_route} (evaluation/manual policy).")
        elif risk_level == "HIGH":
            selected_route = ROUTE_ADVANCED
            reasons.append("High-risk domain detected; routing to ADVANCED with mandatory verification.")
        elif retrieval_required:
            selected_route = ROUTE_KNOWLEDGE
            if explicit_doc_req:
                reasons.append("Query references uploaded documents/knowledge base; routing to KNOWLEDGE.")
            else:
                reasons.append("Active knowledge base documents detected; routing to KNOWLEDGE for grounded synthesis.")
        elif ml_pred.label == "HIGH" or task_type in ("math_reasoning", "multistep_reasoning"):
            selected_route = ROUTE_ADVANCED
            reasons.append(
                f"ML complexity is {ml_pred.label} (p={ml_pred.probabilities.get('HIGH', 0):.2f}) "
                f"with task '{task_type}'; routing to ADVANCED pipeline."
            )
        elif ml_pred.label == "MEDIUM" and task_type in ("comparison", "coding") and features.get("word_count", 0) >= 14:
            selected_route = ROUTE_ADVANCED
            reasons.append(
                "Multi-part coding/comparison query classified as MEDIUM-HIGH complexity; routing to ADVANCED."
            )
        else:
            selected_route = ROUTE_FAST
            reasons.append(
                f"Low/moderate complexity ({ml_pred.label}, task='{task_type}') with low risk; "
                "routing to FAST pipeline for low latency and cost."
            )

        # Check ML vs Policy disagreement
        if force_route is None and selected_route != ml_suggested_route:
            policy_disagreement = True
            disagreement_note = (
                f"ML model suggested {ml_suggested_route} (predicted={ml_pred.label}), "
                f"but explicit routing policy selected {selected_route} "
                f"(risk={risk_level}, retrieval_required={retrieval_required}, task={task_type})."
            )
            logger.info("Routing policy override: %s", disagreement_note)

        return RoutingDecision(
            query=query,
            predicted_complexity=ml_pred.label,
            complexity_probabilities=ml_pred.probabilities,
            ml_confidence=ml_pred.confidence,
            detected_task_type=task_type,
            retrieval_required=retrieval_required,
            risk_level=risk_level,
            selected_route=selected_route,
            routing_explanation=" ".join(reasons),
            policy_disagreement=policy_disagreement,
            disagreement_note=disagreement_note,
            features=features,
        )
