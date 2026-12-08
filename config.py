"""Centralized configuration for NeuroRoute Lite."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class ProviderPricing:
    """Configurable per-1M-token USD pricing for supported models."""

    input_per_1m: float
    output_per_1m: float


def load_pricing_table(pricing_path: Path) -> Dict[str, ProviderPricing]:
    """Load configurable model pricing from JSON without hardcoding model IDs in code."""
    if not pricing_path.exists():
        return {}
    try:
        with open(pricing_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {
            model: ProviderPricing(
                input_per_1m=float(rates.get("input_per_1m", 0.25)),
                output_per_1m=float(rates.get("output_per_1m", 0.60)),
            )
            for model, rates in raw.items()
        }
    except Exception:
        return {}


@dataclass
class AppConfig:
    """Central runtime configuration loaded from environment with UI override support."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    training_data_path: Path = BASE_DIR / "data" / "training" / "complexity_starter_dataset.csv"
    pricing_config_path: Path = BASE_DIR / "data" / "model_pricing.json"
    documents_dir: Path = BASE_DIR / "data" / "documents"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    models_dir: Path = BASE_DIR / "models"
    classifier_model_path: Path = BASE_DIR / "models" / "complexity_classifier.joblib"
    classifier_metrics_path: Path = BASE_DIR / "models" / "classifier_metrics.json"
    sqlite_db_path: Path = field(
        default_factory=lambda: BASE_DIR / os.getenv("SQLITE_DB_PATH", "data/processed/neuroroute.db")
    )
    benchmark_csv_path: Path = BASE_DIR / "evaluation" / "test_queries.csv"

    # Per-route provider routing (Groq default for Fast/Knowledge, Gemini default for Advanced)
    demo_mode_forced: bool = field(
        default_factory=lambda: os.getenv("DEMO_MODE", "false").strip().lower() == "true"
    )
    fast_route_provider: str = field(
        default_factory=lambda: os.getenv("FAST_ROUTE_PROVIDER", "groq").strip().lower()
    )
    knowledge_route_provider: str = field(
        default_factory=lambda: os.getenv("KNOWLEDGE_ROUTE_PROVIDER", "groq").strip().lower()
    )
    advanced_route_provider: str = field(
        default_factory=lambda: os.getenv("ADVANCED_ROUTE_PROVIDER", "gemini").strip().lower()
    )
    enable_provider_fallback: bool = field(
        default_factory=lambda: os.getenv("ENABLE_PROVIDER_FALLBACK", "true").strip().lower() == "true"
    )
    rate_limit_max_retries: int = field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_MAX_RETRIES", "2"))
    )
    rate_limit_base_delay: float = field(
        default_factory=lambda: float(os.getenv("RATE_LIMIT_BASE_DELAY", "1.0"))
    )

    # Provider credentials & configurable model identifiers (never hardcoded)
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_fast_model: str = field(default_factory=lambda: os.getenv("GROQ_FAST_MODEL", ""))
    groq_advanced_model: str = field(default_factory=lambda: os.getenv("GROQ_ADVANCED_MODEL", ""))

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_fast_model: str = field(default_factory=lambda: os.getenv("GEMINI_FAST_MODEL", ""))
    gemini_advanced_model: str = field(default_factory=lambda: os.getenv("GEMINI_ADVANCED_MODEL", ""))

    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    llm_timeout_seconds: int = field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "30")))

    # RAG settings
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "80")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    min_retrieval_score: float = field(default_factory=lambda: float(os.getenv("MIN_RETRIEVAL_SCORE", "0.18")))

    # Routing & Verification settings
    low_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.55"))
    )
    max_advanced_retries: int = field(default_factory=lambda: int(os.getenv("MAX_ADVANCED_RETRIES", "1")))
    ml_high_prob_threshold: float = 0.50
    ml_low_prob_threshold: float = 0.55

    # Pricing map loaded from JSON
    pricing: Dict[str, ProviderPricing] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pricing:
            self.pricing = load_pricing_table(self.pricing_config_path)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.training_data_path.parent,
            self.documents_dir,
            self.processed_dir,
            self.models_dir,
            self.sqlite_db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def has_provider_key(self, provider: str) -> bool:
        """Return True if an API key is configured for the given provider."""
        p = provider.lower()
        if p == "groq":
            return bool(self.groq_api_key.strip())
        if p == "gemini":
            return bool(self.gemini_api_key.strip())
        return False

    def get_model_for_provider(self, provider: str, tier: str) -> str:
        """Return the configured model identifier for a provider and tier ('fast'|'advanced')."""
        p = provider.lower()
        if p == "demo":
            return "demo-advanced" if tier == "advanced" else "demo-fast"
        if p == "groq":
            return self.groq_advanced_model.strip() if tier == "advanced" else self.groq_fast_model.strip()
        if p == "gemini":
            return self.gemini_advanced_model.strip() if tier == "advanced" else self.gemini_fast_model.strip()
        return ""

    def get_route_provider(self, route: str) -> str:
        """Return the configured primary provider for FAST, KNOWLEDGE, or ADVANCED."""
        if self.demo_mode_forced:
            return "demo"
        r = route.upper()
        if r == "ADVANCED":
            return self.advanced_route_provider
        if r == "KNOWLEDGE":
            return self.knowledge_route_provider
        return self.fast_route_provider

    def get_fallback_provider(self, primary_provider: str) -> Optional[str]:
        """Return an alternate live provider if fallback is enabled and alternate key exists."""
        if not self.enable_provider_fallback or self.demo_mode_forced:
            return None
        p = primary_provider.lower()
        alternate = "gemini" if p == "groq" else "groq" if p == "gemini" else None
        if alternate and self.has_provider_key(alternate):
            return alternate
        return None

    def is_demo_mode(self, route: Optional[str] = None) -> bool:
        """Return True if forced into demo mode or no live credentials exist for the target/all routes."""
        if self.demo_mode_forced:
            return True
        if route is not None:
            primary = self.get_route_provider(route)
            if primary == "demo":
                return True
            if self.has_provider_key(primary):
                return False
            fb = self.get_fallback_provider(primary)
            return fb is None
        return not (self.has_provider_key("groq") or self.has_provider_key("gemini"))

    def active_fast_model(self) -> str:
        """Return the configured fast model identifier (or demo identifier)."""
        if self.is_demo_mode("FAST"):
            return "demo-fast"
        provider = self.get_route_provider("FAST")
        if not self.has_provider_key(provider):
            provider = self.get_fallback_provider(provider) or "demo"
        return self.get_model_for_provider(provider, "fast") or "unconfigured"

    def active_advanced_model(self) -> str:
        """Return the configured advanced model identifier (or demo identifier)."""
        if self.is_demo_mode("ADVANCED"):
            return "demo-advanced"
        provider = self.get_route_provider("ADVANCED")
        if not self.has_provider_key(provider):
            provider = self.get_fallback_provider(provider) or "demo"
        return self.get_model_for_provider(provider, "advanced") or "unconfigured"

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Estimate USD cost for a model call given token counts."""
        rate = self.pricing.get(model)
        if rate is None:
            rate = ProviderPricing(input_per_1m=0.25, output_per_1m=0.60)
        return round(
            (max(0, input_tokens) / 1_000_000.0) * rate.input_per_1m
            + (max(0, output_tokens) / 1_000_000.0) * rate.output_per_1m,
            8,
        )


def get_config() -> AppConfig:
    """Create and initialize an AppConfig instance."""
    cfg = AppConfig()
    cfg.ensure_directories()
    return cfg
