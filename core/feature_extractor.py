"""Query feature extraction for ML complexity classification and routing inspection."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from utils.helpers import sanitize_text, tokenize_words

MATH_PATTERN = re.compile(
    r"(\d+\s*[\+\-\*/\^=]\s*\d+|"
    r"\b(?:calculate|compute|solve|derive|integral|derivative|equation|formula|"
    r"matrix|eigenvalue|probability|variance|standard deviation|logarithm|"
    r"factorial|percentage|ratio|sum of|product of|o\(|theta\(|omega\()\b)",
    re.IGNORECASE,
)

MULTISTEP_PATTERN = re.compile(
    r"\b(?:step[\s-]by[\s-]step|derive|prove|architect|design a system|"
    r"analyze|evaluate|trade[\s-]?offs?|implications|synthesize|"
    r"multi[\s-]?step|walk me through|explain how .* and why|"
    r"root cause|optimize|strategy|framework)\b",
    re.IGNORECASE,
)

COMPARISON_PATTERN = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|difference between|"
    r"pros and cons|contrast|better than|trade[\s-]?offs?|advantages of .* over)\b",
    re.IGNORECASE,
)

CODE_PATTERN = re.compile(
    r"\b(?:python|javascript|typescript|java|c\+\+|rust|sql|html|css|"
    r"code|function|algorithm|implement|debug|refactor|regex|api|endpoint|"
    r"class|recursion|async|await|pandas|numpy|docker|git|unit test|complexity)\b",
    re.IGNORECASE,
)

DOC_PATTERN = re.compile(
    r"\b(?:pdf|document|uploaded|attached|this file|the file|report|paper|"
    r"contract|policy|manual|section|page \d+|according to the|"
    r"in the (?:document|text|pdf|report|knowledge base)|summarize this|"
    r"knowledge base|cite|citation|from the uploaded)\b",
    re.IGNORECASE,
)

RISK_PATTERN = re.compile(
    r"\b(?:medical|diagnos(?:e|is)|symptom|dosage|prescription|medication|"
    r"legal|lawsuit|liability|compliance|gdpr|hipaa|contractual|"
    r"financial advice|invest(?:ment|ing)?|tax|audit|security|vulnerability|"
    r"exploit|penetration|production database|delete all|emergency|safety critical)\b",
    re.IGNORECASE,
)

CONJUNCTION_PATTERN = re.compile(
    r"\b(?:and|or|but|however|moreover|because|therefore|while|whereas|although)\b",
    re.IGNORECASE,
)

NUMERIC_FEATURE_NAMES: List[str] = [
    "char_length",
    "word_count",
    "avg_word_length",
    "question_mark_count",
    "sentence_count",
    "conjunction_count",
    "has_math_expression",
    "has_multistep_reasoning",
    "has_comparison",
    "has_code_keywords",
    "has_doc_keywords",
    "has_risk_keywords",
]


@dataclass
class QueryFeatures:
    """Structured engineered features extracted from a user query."""

    char_length: int
    word_count: int
    avg_word_length: float
    question_mark_count: int
    sentence_count: int
    conjunction_count: int
    has_math_expression: int
    has_multistep_reasoning: int
    has_comparison: int
    has_code_keywords: int
    has_doc_keywords: int
    has_risk_keywords: int

    def to_dict(self) -> Dict[str, float | int]:
        """Convert features to a plain dictionary."""
        return asdict(self)

    def to_vector(self) -> List[float]:
        """Return ordered numeric feature vector matching NUMERIC_FEATURE_NAMES."""
        data = self.to_dict()
        return [float(data[name]) for name in NUMERIC_FEATURE_NAMES]


def extract_query_features(query: str) -> QueryFeatures:
    """Extract lexical, structural, and domain indicator features from a query."""
    cleaned = sanitize_text(query)
    words = tokenize_words(cleaned)
    word_count = len(words)
    avg_word_length = round(sum(len(w) for w in words) / word_count, 3) if word_count else 0.0
    sentences = [s for s in re.split(r"[.!?]+", cleaned) if s.strip()]

    return QueryFeatures(
        char_length=len(cleaned),
        word_count=word_count,
        avg_word_length=avg_word_length,
        question_mark_count=cleaned.count("?"),
        sentence_count=max(1, len(sentences)) if cleaned else 0,
        conjunction_count=len(CONJUNCTION_PATTERN.findall(cleaned)),
        has_math_expression=int(bool(MATH_PATTERN.search(cleaned))),
        has_multistep_reasoning=int(bool(MULTISTEP_PATTERN.search(cleaned))),
        has_comparison=int(bool(COMPARISON_PATTERN.search(cleaned))),
        has_code_keywords=int(bool(CODE_PATTERN.search(cleaned))),
        has_doc_keywords=int(bool(DOC_PATTERN.search(cleaned))),
        has_risk_keywords=int(bool(RISK_PATTERN.search(cleaned))),
    )


class NumericFeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting engineered numeric query features."""

    def fit(self, X: Any, y: Any = None) -> "NumericFeatureTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        vectors = [extract_query_features(str(text)).to_vector() for text in X]
        return np.array(vectors, dtype=np.float64)
