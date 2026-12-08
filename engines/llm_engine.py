"""Hosted LLM provider abstraction with per-route selection, fallback, validation, and Demo Mode."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

from config import AppConfig, get_config
from utils.helpers import estimate_tokens

logger = logging.getLogger("neuroroute.llm")


@dataclass
class ModelValidationResult:
    """Availability validation status for a configured provider/model pair."""

    provider: str
    model: str
    available: bool
    message: str


@dataclass
class LLMResponse:
    """Standardized response returned by any LLM provider."""

    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    tokens_estimated: bool
    latency_ms: float
    is_demo: bool = False
    error: Optional[str] = None
    status_code: Optional[int] = None
    rate_limited: bool = False
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    primary_provider: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


class BaseLLMProvider(ABC):
    """Abstract base class for hosted LLM providers."""

    name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: int = 30,
        max_retries: int = 2,
        base_delay: float = 1.0,
    ) -> LLMResponse:
        """Generate a completion from chat messages."""

    @abstractmethod
    def validate_model(self, model: str, timeout: int = 10) -> ModelValidationResult:
        """Check whether the given model identifier is configured and available."""


class DemoLLMProvider(BaseLLMProvider):
    """Deterministic mock LLM provider used when no live API credentials are configured."""

    name = "demo"

    def validate_model(self, model: str, timeout: int = 10) -> ModelValidationResult:
        return ModelValidationResult(
            provider="demo",
            model=model,
            available=True,
            message="Demo Mode active (simulated deterministic responses).",
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: int = 30,
        max_retries: int = 0,
        base_delay: float = 0.0,
    ) -> LLMResponse:
        start = time.perf_counter()
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        prompt_text = "\n".join(m["content"] for m in messages)
        in_tokens = estimate_tokens(prompt_text)

        if "verifier" in system_msg.lower() or "verify" in system_msg.lower():
            time.sleep(0.02)
            content = (
                "VERIFICATION_STATUS: PASS\n"
                "ISSUES: None detected in structured reasoning or tool outputs.\n"
                "SUMMARY: [DEMO MODE] Verification pass completed without unsupported claims."
            )
        elif "retrieved context" in system_msg.lower() or "context:" in user_msg.lower():
            time.sleep(0.03)
            import re

            sources = re.findall(r"\[Source:\s*([^\]]+)\]", user_msg)
            citation_str = ", ".join(f"[{s}]" for s in dict.fromkeys(sources[:3])) if sources else "[No matching source]"
            content = (
                f"[DEMO MODE - Grounded Synthesis]\n"
                f"Based on the retrieved knowledge base excerpts {citation_str}, "
                f"the relevant evidence directly addresses your query. "
                f"Please refer to the cited source snippets below for exact wording."
            )
        elif "advanced" in system_msg.lower() or "step-by-step" in system_msg.lower():
            time.sleep(0.05)
            content = (
                "[DEMO MODE - Advanced Reasoning Pipeline]\n"
                "1. **Problem Decomposition**: Identified key constraints, variables, and risk factors in the query.\n"
                "2. **Analysis & Tool Integration**: Evaluated quantitative/structural components using available tools.\n"
                "3. **Conclusion**: Provide a live Groq or Gemini API key in `.env` to generate full live model reasoning."
            )
        else:
            time.sleep(0.015)
            content = (
                f"[DEMO MODE - Fast Route]\n"
                f"Quick simulated response for: \"{user_msg[:120]}\". "
                f"Configure `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env` for live LLM generation."
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        out_tokens = estimate_tokens(content)
        return LLMResponse(
            content=content,
            model=model,
            provider="demo",
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            tokens_estimated=True,
            latency_ms=round(elapsed_ms, 2),
            is_demo=True,
            error=None,
        )


class LLMEngine:
    """Unified LLM execution facade with per-route providers, fallback, and validation."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self._demo = DemoLLMProvider()

    def _build_provider(self, provider_name: str) -> BaseLLMProvider:
        p = provider_name.lower()
        if p == "gemini" and self.config.has_provider_key("gemini"):
            from engines.gemini_provider import GeminiProvider

            return GeminiProvider(api_key=self.config.gemini_api_key)
        if p == "groq" and self.config.has_provider_key("groq"):
            from engines.groq_provider import GroqProvider

            return GroqProvider(api_key=self.config.groq_api_key)
        return self._demo

    def _invoke_provider(
        self,
        provider_name: str,
        tier: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        model = self.config.get_model_for_provider(provider_name, tier)
        if not model:
            return LLMResponse(
                content="",
                model="unconfigured",
                provider=provider_name,
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=True,
                latency_ms=0.0,
                is_demo=False,
                error=f"No {tier} model configured for provider '{provider_name}' in environment.",
            )
        provider = self._build_provider(provider_name)
        return provider.generate(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=self.config.llm_timeout_seconds,
            max_retries=self.config.rate_limit_max_retries,
            base_delay=self.config.rate_limit_base_delay,
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        tier: str = "fast",
        route: str = "FAST",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Execute an LLM call using the route's primary provider with cross-provider fallback."""
        primary = self.config.get_route_provider(route)

        # Explicit or forced Demo Mode
        if primary == "demo" or self.config.demo_mode_forced:
            demo_model = self.config.get_model_for_provider("demo", tier)
            resp = self._demo.generate(messages=messages, model=demo_model, temperature=temperature, max_tokens=max_tokens)
            resp.primary_provider = primary
            return resp

        # Neither live provider has a key -> Demo Mode
        if not (self.config.has_provider_key("groq") or self.config.has_provider_key("gemini")):
            demo_model = self.config.get_model_for_provider("demo", tier)
            resp = self._demo.generate(messages=messages, model=demo_model, temperature=temperature, max_tokens=max_tokens)
            resp.primary_provider = primary
            return resp

        # Try primary provider if key is available
        primary_error: Optional[str] = None
        if self.config.has_provider_key(primary):
            resp = self._invoke_provider(primary, tier, messages, temperature, max_tokens)
            resp.primary_provider = primary
            if resp.ok:
                return resp
            primary_error = resp.error
            logger.warning("Primary provider '%s' failed (%s).", primary, primary_error)
        else:
            primary_error = f"API key for primary provider '{primary}' is not configured."

        # Cross-provider fallback if enabled and alternate live provider has a key
        fallback = self.config.get_fallback_provider(primary)
        if fallback:
            logger.info("Falling back from '%s' to '%s' for route=%s.", primary, fallback, route)
            fb_resp = self._invoke_provider(fallback, tier, messages, temperature, max_tokens)
            fb_resp.primary_provider = primary
            fb_resp.fallback_used = True
            fb_resp.fallback_reason = primary_error
            if fb_resp.ok:
                return fb_resp
            return LLMResponse(
                content="",
                model=fb_resp.model,
                provider=fb_resp.provider,
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=True,
                latency_ms=fb_resp.latency_ms,
                is_demo=False,
                error=f"Primary ({primary}) failed: {primary_error} | Fallback ({fallback}) failed: {fb_resp.error}",
                fallback_used=True,
                fallback_reason=primary_error,
                primary_provider=primary,
            )

        return LLMResponse(
            content="",
            model=self.config.get_model_for_provider(primary, tier) or "unconfigured",
            provider=primary,
            input_tokens=0,
            output_tokens=0,
            tokens_estimated=True,
            latency_ms=0.0,
            is_demo=False,
            error=primary_error or f"Provider '{primary}' failed.",
            primary_provider=primary,
        )

    def validate_model(self, provider_name: str, tier: str) -> ModelValidationResult:
        """Validate a single provider + tier model against the provider API."""
        p = provider_name.lower()
        if p == "demo" or self.config.demo_mode_forced:
            return self._demo.validate_model(self.config.get_model_for_provider("demo", tier))
        if not self.config.has_provider_key(p):
            return ModelValidationResult(
                provider=p,
                model=self.config.get_model_for_provider(p, tier) or "unconfigured",
                available=False,
                message=f"{p.upper()} API key not configured.",
            )
        model = self.config.get_model_for_provider(p, tier)
        if not model:
            return ModelValidationResult(
                provider=p,
                model="unconfigured",
                available=False,
                message=f"No {tier} model configured for {p.upper()} in environment.",
            )
        provider = self._build_provider(p)
        return provider.validate_model(model=model, timeout=min(10, self.config.llm_timeout_seconds))

    def validate_route_models(self) -> Dict[str, ModelValidationResult]:
        """Validate configured models for FAST, KNOWLEDGE, and ADVANCED routes."""
        return {
            "FAST": self.validate_model(self.config.get_route_provider("FAST"), "fast"),
            "KNOWLEDGE": self.validate_model(self.config.get_route_provider("KNOWLEDGE"), "fast"),
            "ADVANCED": self.validate_model(self.config.get_route_provider("ADVANCED"), "advanced"),
        }
