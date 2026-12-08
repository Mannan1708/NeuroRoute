"""Groq hosted LLM provider with rate-limit retry and model availability validation."""

from __future__ import annotations

import logging
import time
from typing import Dict, List

import httpx

from engines.llm_engine import BaseLLMProvider, LLMResponse, ModelValidationResult
from utils.helpers import estimate_tokens

logger = logging.getLogger("neuroroute.groq")

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"


class GroqProvider(BaseLLMProvider):
    """Groq OpenAI-compatible chat completions provider."""

    name = "groq"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key.strip()

    def validate_model(self, model: str, timeout: int = 10) -> ModelValidationResult:
        if not self.api_key:
            return ModelValidationResult(self.name, model, False, "Groq API key is missing.")
        if not model.strip():
            return ModelValidationResult(self.name, "unconfigured", False, "Groq model identifier is empty.")
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(
                    GROQ_MODELS_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
            if resp.status_code in (401, 403):
                return ModelValidationResult(self.name, model, False, "Groq authentication failed (invalid API key).")
            if resp.status_code != 200:
                return ModelValidationResult(self.name, model, False, f"Groq model check failed (HTTP {resp.status_code}).")
            models_data = resp.json().get("data", [])
            available_ids = {m.get("id") for m in models_data if m.get("id")}
            if model in available_ids:
                return ModelValidationResult(self.name, model, True, f"Model '{model}' is available on Groq.")
            return ModelValidationResult(
                self.name, model, False, f"Model '{model}' was not found in Groq's active model list."
            )
        except httpx.TimeoutException:
            return ModelValidationResult(self.name, model, False, "Groq model validation timed out.")
        except httpx.RequestError as exc:
            return ModelValidationResult(self.name, model, False, f"Groq network error during validation: {type(exc).__name__}")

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
        start = time.perf_counter()
        prompt_text = "\n".join(m.get("content", "") for m in messages)

        if not self.api_key:
            return LLMResponse(
                content="",
                model=model,
                provider=self.name,
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=True,
                latency_ms=0.0,
                error="Groq API key is missing.",
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        rate_limited = False
        for attempt in range(max_retries + 1):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(GROQ_API_URL, headers=headers, json=payload)

                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

                if resp.status_code == 429:
                    rate_limited = True
                    if attempt < max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        wait_s = min(5.0, float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(5.0, base_delay * (2 ** attempt))
                        logger.warning("Groq rate limit (429); retrying in %.2fs (attempt %d/%d)", wait_s, attempt + 1, max_retries)
                        time.sleep(wait_s)
                        continue
                    return LLMResponse(
                        content="",
                        model=model,
                        provider=self.name,
                        input_tokens=0,
                        output_tokens=0,
                        tokens_estimated=True,
                        latency_ms=elapsed_ms,
                        status_code=429,
                        rate_limited=True,
                        error="Groq rate limit exceeded (HTTP 429) after retries.",
                    )

                if resp.status_code in (401, 403):
                    return LLMResponse(
                        content="",
                        model=model,
                        provider=self.name,
                        input_tokens=0,
                        output_tokens=0,
                        tokens_estimated=True,
                        latency_ms=elapsed_ms,
                        status_code=resp.status_code,
                        error="Groq authentication failed (invalid or unauthorized API key).",
                    )
                if resp.status_code == 404:
                    return LLMResponse(
                        content="",
                        model=model,
                        provider=self.name,
                        input_tokens=0,
                        output_tokens=0,
                        tokens_estimated=True,
                        latency_ms=elapsed_ms,
                        status_code=404,
                        error=f"Groq model '{model}' was not found or is unavailable.",
                    )
                if resp.status_code >= 500 and attempt < max_retries:
                    time.sleep(min(3.0, base_delay * (2 ** attempt)))
                    continue
                if resp.status_code >= 400:
                    return LLMResponse(
                        content="",
                        model=model,
                        provider=self.name,
                        input_tokens=0,
                        output_tokens=0,
                        tokens_estimated=True,
                        latency_ms=elapsed_ms,
                        status_code=resp.status_code,
                        error=f"Groq API error (HTTP {resp.status_code}).",
                    )

                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                in_tokens = usage.get("prompt_tokens")
                out_tokens = usage.get("completion_tokens")
                estimated = in_tokens is None or out_tokens is None
                if in_tokens is None:
                    in_tokens = estimate_tokens(prompt_text)
                if out_tokens is None:
                    out_tokens = estimate_tokens(content)

                return LLMResponse(
                    content=content,
                    model=model,
                    provider=self.name,
                    input_tokens=int(in_tokens),
                    output_tokens=int(out_tokens),
                    tokens_estimated=estimated,
                    latency_ms=elapsed_ms,
                    is_demo=False,
                    status_code=resp.status_code,
                    rate_limited=rate_limited,
                    error=None,
                )

            except httpx.TimeoutException:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                logger.warning("Groq request timed out after %ss", timeout)
                return LLMResponse(
                    content="",
                    model=model,
                    provider=self.name,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_estimated=True,
                    latency_ms=elapsed_ms,
                    error=f"Groq request timed out after {timeout}s.",
                )
            except httpx.RequestError as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                logger.error("Groq network error: %s", type(exc).__name__)
                return LLMResponse(
                    content="",
                    model=model,
                    provider=self.name,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_estimated=True,
                    latency_ms=elapsed_ms,
                    error=f"Groq network error: {type(exc).__name__}",
                )
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                logger.exception("Unexpected Groq error")
                return LLMResponse(
                    content="",
                    model=model,
                    provider=self.name,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_estimated=True,
                    latency_ms=elapsed_ms,
                    error=f"Unexpected Groq error: {type(exc).__name__}",
                )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return LLMResponse(
            content="",
            model=model,
            provider=self.name,
            input_tokens=0,
            output_tokens=0,
            tokens_estimated=True,
            latency_ms=elapsed_ms,
            rate_limited=rate_limited,
            error="Groq request failed after retries.",
        )
