"""Tests for feature extraction and local ML ComplexityClassifier."""

from __future__ import annotations

from core.classifier import COMPLEXITY_LABELS, ComplexityClassifier
from core.feature_extractor import extract_query_features


def test_feature_extractor_indicators() -> None:
    math_q = extract_query_features("Calculate (145 * 38) + 12 step by step")
    assert math_q.has_math_expression == 1
    assert math_q.has_multistep_reasoning == 1
    assert math_q.word_count >= 6

    doc_q = extract_query_features("Summarize the uploaded PDF report on page 2")
    assert doc_q.has_doc_keywords == 1

    risk_q = extract_query_features("What medication dosage should I take for chest pain?")
    assert risk_q.has_risk_keywords == 1


def test_classifier_trains_and_predicts_all_classes(tmp_path) -> None:
    clf = ComplexityClassifier()
    metrics = clf.train(save=False)

    assert metrics["total_samples"] >= 90
    assert 0.0 <= metrics["holdout_accuracy"] <= 1.0
    assert 0.0 <= metrics["cv_5fold_accuracy"] <= 1.0

    low_pred = clf.predict("What is Python?")
    assert low_pred.label in COMPLEXITY_LABELS
    assert low_pred.label == "LOW"
    assert abs(sum(low_pred.probabilities.values()) - 1.0) < 0.05

    high_pred = clf.predict(
        "Compare Dijkstra's algorithm and A* search mathematically including time complexity and admissibility."
    )
    assert high_pred.label == "HIGH"
