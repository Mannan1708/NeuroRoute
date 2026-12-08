"""Local CPU-based ML Complexity Classifier (TF-IDF + Engineered Features + Logistic Regression)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from config import AppConfig, get_config
from core.feature_extractor import (
    NUMERIC_FEATURE_NAMES,
    NumericFeatureTransformer,
    extract_query_features,
)

logger = logging.getLogger("neuroroute.classifier")

COMPLEXITY_LABELS = ["LOW", "MEDIUM", "HIGH"]


@dataclass
class ClassifierPrediction:
    """Output of the ML complexity classifier."""

    label: str
    probabilities: Dict[str, float]
    confidence: float
    features: Dict[str, float | int]


class ComplexityClassifier:
    """TF-IDF + engineered feature Logistic Regression classifier for query complexity."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self.pipeline: Pipeline | None = None
        self.metrics: Dict[str, Any] = {}

    @staticmethod
    def build_pipeline() -> Pipeline:
        """Create the scikit-learn TF-IDF + numeric features + LogisticRegression pipeline."""
        features = FeatureUnion(
            transformer_list=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=1500,
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "engineered",
                    Pipeline(
                        steps=[
                            ("extract", NumericFeatureTransformer()),
                            ("scale", StandardScaler()),
                        ]
                    ),
                ),
            ]
        )
        return Pipeline(
            steps=[
                ("features", features),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.5,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

    def train(self, dataset_path: Path | None = None, save: bool = True) -> Dict[str, Any]:
        """Train the complexity classifier on the labeled CSV dataset and compute honest metrics."""
        csv_path = dataset_path or self.config.training_data_path
        if not csv_path.exists():
            raise FileNotFoundError(f"Training dataset not found at {csv_path}")

        df = pd.read_csv(csv_path)
        if "query" not in df.columns or "complexity" not in df.columns:
            raise ValueError("Training CSV must contain 'query' and 'complexity' columns.")

        df = df.dropna(subset=["query", "complexity"]).copy()
        df["query"] = df["query"].astype(str)
        df["complexity"] = df["complexity"].astype(str).str.upper().str.strip()
        df = df[df["complexity"].isin(COMPLEXITY_LABELS)]

        X = df["query"].tolist()
        y = df["complexity"].tolist()

        # Stratified train/test split for holdout metrics + 5-fold CV for small-data honesty
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        eval_pipeline = self.build_pipeline()
        eval_pipeline.fit(X_train, y_train)
        y_pred = eval_pipeline.predict(X_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=COMPLEXITY_LABELS, average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=COMPLEXITY_LABELS)

        # Cross-validated accuracy across the full starter dataset
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_preds = cross_val_predict(self.build_pipeline(), X, y, cv=cv)
        cv_accuracy = float(accuracy_score(y, cv_preds))

        # Fit final production pipeline on all available starter samples
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X, y)

        self.metrics = {
            "dataset_path": str(csv_path),
            "total_samples": len(df),
            "class_distribution": df["complexity"].value_counts().to_dict(),
            "holdout_test_size": len(y_test),
            "holdout_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "holdout_precision_weighted": round(float(precision), 4),
            "holdout_recall_weighted": round(float(recall), 4),
            "holdout_f1_weighted": round(float(f1), 4),
            "cv_5fold_accuracy": round(cv_accuracy, 4),
            "confusion_matrix_labels": COMPLEXITY_LABELS,
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                y_test, y_pred, labels=COMPLEXITY_LABELS, output_dict=True, zero_division=0
            ),
            "engineered_features": NUMERIC_FEATURE_NAMES,
            "note": (
                "Trained on a small, manually curated starter dataset (90 queries). "
                "Metrics reflect this controlled starter distribution and should be re-evaluated "
                "when replaced with a larger production benchmark."
            ),
        }

        if save:
            self.save()

        logger.info(
            "Trained ComplexityClassifier on %d samples (holdout_acc=%.3f, cv5_acc=%.3f)",
            len(df),
            self.metrics["holdout_accuracy"],
            self.metrics["cv_5fold_accuracy"],
        )
        return self.metrics

    def save(self) -> None:
        """Persist trained pipeline and evaluation metrics locally."""
        if self.pipeline is None:
            raise RuntimeError("Cannot save before training or loading the model.")
        self.config.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.config.classifier_model_path)
        with open(self.config.classifier_metrics_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)

    def load(self) -> bool:
        """Load trained pipeline from disk if available."""
        if self.config.classifier_model_path.exists():
            try:
                self.pipeline = joblib.load(self.config.classifier_model_path)
                if self.config.classifier_metrics_path.exists():
                    with open(self.config.classifier_metrics_path, "r", encoding="utf-8") as f:
                        self.metrics = json.load(f)
                return True
            except Exception as exc:
                logger.warning("Failed to load saved classifier (%s); will retrain.", exc)
                self.pipeline = None
                return False
        return False

    def ensure_loaded(self) -> None:
        """Load saved model or train from starter dataset if missing."""
        if self.pipeline is not None:
            return
        if not self.load():
            self.train(save=True)

    def predict(self, query: str) -> ClassifierPrediction:
        """Predict complexity class (LOW/MEDIUM/HIGH) and class probabilities."""
        self.ensure_loaded()
        assert self.pipeline is not None

        features = extract_query_features(query).to_dict()
        probs_arr = self.pipeline.predict_proba([query])[0]
        classes = list(self.pipeline.classes_)
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs_arr)}
        for lbl in COMPLEXITY_LABELS:
            prob_map.setdefault(lbl, 0.0)

        predicted_label = max(prob_map, key=lambda k: prob_map[k])
        return ClassifierPrediction(
            label=predicted_label,
            probabilities=prob_map,
            confidence=prob_map[predicted_label],
            features=features,
        )


def train_and_save_cli() -> None:
    """CLI entrypoint to train and persist the local complexity classifier."""
    clf = ComplexityClassifier()
    metrics = clf.train(save=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train_and_save_cli()
