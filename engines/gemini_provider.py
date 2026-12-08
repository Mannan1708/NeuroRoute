"""Google Gemini hosted LLM provider with rate-limit retry and model validation."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import httpx

from engines.llm_engine import BaseLLMProvider, LLMResponse, ModelValidationResult
from utils.helpers import estimate_tokens

logger = logging.getLogger("neuroroute.gemini")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API provider (uses x-goog-api-key header to keep URLs secret-free)."""

    name = "gemini"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key.strip()

    def _headers(self) -> Dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def validate_model(self, model: str, timeout: int = 10) -> ModelValidationResult:
        if not self.api_key:
            return ModelValidationResult(self.name, model, False, "Gemini API key is missing.")
        if not model.strip():
            return ModelValidationResult(self.name, "unconfigured", False, "Gemini model identifier is empty.")
        url = f"{GEMINI_BASE_URL}/{model}"
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(url, headers=self._headers())
            if resp.status_code in (401, 403):
                return ModelValidationResult(self.name, model, False, "Gemini authentication failed (invalid API key).")
            if resp.status_code == 404:
                return ModelValidationResult(self.name, model, False, f"Gemini model '{model}' was not found.")
            if resp.status_code != 200:
                return ModelValidationResult(self.name, model, False, f"Gemini model check failed (HTTP {resp.status_code}).")
            return ModelValidationResult(self.name, model, True, f"Model '{model}' is available on Gemini.")
        except httpx.TimeoutException:
            return ModelValidationResult(self.name, model, False, "Gemini model validation timed out.")
        except httpx.RequestError as exc:
            return ModelValidationResult(self.name, model, False, f"Gemini network error during validation: {type(exc).__name__}")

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
                error="Gemini API key is missing.",
            )

        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": m.get("content", "")}]})

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}

        url = f"{GEMINI_BASE_URL}/{model}:generateContent"
        rate_limited = False

        for attempt in range(max_retries + 1):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, headers=self._headers(), json=payload)

                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

                if resp.status_code == 429:
                    rate_limited = True
                    if attempt < max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        wait_s = min(5.0, float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(5.0, base_delay * (2 ** attempt))
                        logger.warning("Gemini rate limit (429); retrying in %.2fs (attempt %d/%d)", wait_s, attempt + 1, max_retries)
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
                        error="Gemini rate limit exceeded (HTTP 429) after retries.",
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
                        error="Gemini authentication failed (invalid or unauthorized API key).",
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
                        error=f"Gemini model '{model}' was not found or is unavailable.",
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
                        error=f"Gemini API error (HTTP {resp.status_code}).",
                    )

                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    return LLMResponse(
                        content="",
                        model=model,
                        provider=self.name,
                        input_tokens=0,
                        output_tokens=0,
                        tokens_estimated=True,
                        latency_ms=elapsed_ms,
                        status_code=resp.status_code,
                        error="Gemini returned no candidate responses.",
                    )

                parts = candidates[0].get("content", {}).get("parts", [])
                content = "".join(p.get("text", "") for p in parts)

                usage = data.get("usageMetadata") or {}
                in_tokens = usage.get("promptTokenCount")
                out_tokens = usage.get("candidatesTokenCount")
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
                return LLMResponse(
                    content="",
                    model=model,
                    provider=self.name,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_estimated=True,
                    latency_ms=elapsed_ms,
                    error=f"Gemini request timed out after {timeout}s.",
                )
            except httpx.RequestError as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                logger.error("Gemini network error: %s", type(exc).__name__)
                return LLMResponse(
                    content="",
                    model=model,
                    provider=self.name,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_estimated=True,
                    latency_ms=elapsed_ms,
                    error=f"Gemini network error: {type(exc).__name__}",
                )
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                logger.exception("Unexpected Gemini error")
                return LLMResponse(
                    content="",
                    model=model,
                    provider=self.name,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_estimated=True,
                    latency_ms=elapsed_ms,
                    error=f"Unexpected Gemini error: {type(exc).__name__}",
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
            error="Gemini request failed after retries.",
        )
