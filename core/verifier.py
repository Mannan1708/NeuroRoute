"""Separate Verification Module for Knowledge and Advanced execution routes."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from config import AppConfig, get_config
from engines.llm_engine import LLMEngine
from engines.rag_engine import RetrievedChunk
from engines.tools import ToolResult
from utils.helpers import tokenize_words

logger = logging.getLogger("neuroroute.verifier")


@dataclass
class VerificationResult:
    """Outcome of post-generation verification."""

    passed: bool
    status: str  # PASS | RETRY_NEEDED | INSUFFICIENT_EVIDENCE | ABSTAINED | PASS_BASIC
    issues: List[str]
    should_retry: bool
    should_abstain: bool
    details: str
    verification_tokens_in: int = 0
    verification_tokens_out: int = 0


class AnswerVerifier:
    """Verifies groundedness, tool consistency, and risk safety."""

    def __init__(self, config: AppConfig | None = None, llm_engine: LLMEngine | None = None) -> None:
        self.config = config or get_config()
        self.llm_engine = llm_engine

    def verify_knowledge(
        self,
        query: str,
        answer: str,
        chunks: List[RetrievedChunk],
    ) -> VerificationResult:
        """Verify that a Knowledge Route answer is supported by retrieved chunks."""
        issues: List[str] = []
        if not chunks:
            return VerificationResult(
                passed=False,
                status="INSUFFICIENT_EVIDENCE",
                issues=["No document chunks were retrieved from the knowledge base."],
                should_retry=False,
                should_abstain=True,
                details="Insufficient evidence: knowledge base has no matching content.",
            )

        max_score = max(c.score for c in chunks)
        if max_score < self.config.min_retrieval_score:
            return VerificationResult(
                passed=False,
                status="INSUFFICIENT_EVIDENCE",
                issues=[
                    f"Top retrieval similarity ({max_score:.3f}) is below threshold "
                    f"({self.config.min_retrieval_score:.3f})."
                ],
                should_retry=False,
                should_abstain=True,
                details="Retrieved excerpts have weak relevance to the query.",
            )

        # Check citation presence
        has_citation = any(c.doc_name in answer or f"p.{c.page_num}" in answer for c in chunks)
        if not has_citation:
            issues.append("Answer did not explicitly cite retrieved document/page references.")

        # Check lexical grounding overlap (non-stopword overlap with retrieved text)
        ans_tokens = set(tokenize_words(answer))
        ctx_tokens = set(tokenize_words(" ".join(c.text for c in chunks)))
        overlap = len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens))
        if overlap < 0.12 and "[DEMO MODE" not in answer:
            issues.append("Low lexical overlap between generated answer and retrieved context.")

        passed = len(issues) == 0 or (has_citation and overlap >= 0.08)
        status = "PASS" if passed else "RETRY_NEEDED"
        details = (
            "Answer is grounded in retrieved excerpts with source citations."
            if passed
            else "Verification warning: " + "; ".join(issues)
        )
        return VerificationResult(
            passed=passed,
            status=status,
            issues=issues,
            should_retry=not passed,
            should_abstain=False,
            details=details,
        )

    def verify_advanced(
        self,
        query: str,
        answer: str,
        risk_level: str,
        tool_results: List[ToolResult],
        attempt: int = 0,
    ) -> VerificationResult:
        """Verify an Advanced Route answer for tool consistency, risk, and unsupported claims."""
        issues: List[str] = []
        v_in = 0
        v_out = 0

        if not answer or len(answer.strip()) < 20:
            issues.append("Generated answer is empty or too short to be reliable.")

        # Check calculator consistency if calculator tool succeeded
        for tr in tool_results:
            if tr.tool_name == "calculator" and tr.success and isinstance(tr.data, dict):
                expected_val = tr.data.get("formatted", "")
                if expected_val and expected_val not in answer and "[DEMO MODE" not in answer:
                    issues.append(
                        f"Answer does not include verified calculator result ({expected_val})."
                    )

        # High-risk domain safety check
        if risk_level == "HIGH":
            q_lower = query.lower()
            is_prescriptive_medical = any(
                w in q_lower for w in ("dosage", "chest pain", "medication", "diagnos", "fever")
            )
            is_speculative_financial = "entire retirement" in q_lower or "all my money" in q_lower
            if is_prescriptive_medical or is_speculative_financial:
                issues.append(
                    "High-risk medical/financial query requires professional human oversight; "
                    "automated prescriptive advice is unsafe."
                )
                return VerificationResult(
                    passed=False,
                    status="ABSTAINED",
                    issues=issues,
                    should_retry=False,
                    should_abstain=True,
                    details="Abstained due to high-risk prescriptive medical/financial domain.",
                )

        # Optional LLM verification pass when live LLM is configured and no structural failure yet
        if self.llm_engine is not None and not self.config.is_demo_mode() and not issues:
            verify_prompt = (
                "You are a strict AI verification checker. Inspect the candidate answer for "
                "logical contradictions, fabricated citations, or unsupported claims.\n"
                f"Query: {query}\n"
                f"Candidate Answer: {answer[:1500]}\n"
                "Reply in two lines:\n"
                "VERDICT: PASS or FAIL\n"
                "REASON: <brief reason>"
            )
            resp = self.llm_engine.generate(
                messages=[
                    {"role": "system", "content": "You are a strict verification module."},
                    {"role": "user", "content": verify_prompt},
                ],
                tier="fast",
                route="FAST",
                temperature=0.0,
                max_tokens=150,
            )
            v_in = resp.input_tokens
            v_out = resp.output_tokens
            if resp.ok and re.search(r"VERDICT:\s*FAIL", resp.content, re.IGNORECASE):
                issues.append(f"Verification pass flagged issue: {resp.content.strip()}")

        if not issues:
            return VerificationResult(
                passed=True,
                status="PASS",
                issues=[],
                should_retry=False,
                should_abstain=False,
                details="Advanced verification checks passed.",
                verification_tokens_in=v_in,
                verification_tokens_out=v_out,
            )

        can_retry = attempt < self.config.max_advanced_retries
        return VerificationResult(
            passed=False,
            status="RETRY_NEEDED" if can_retry else "ABSTAINED",
            issues=issues,
            should_retry=can_retry,
            should_abstain=not can_retry,
            details="; ".join(issues),
            verification_tokens_in=v_in,
            verification_tokens_out=v_out,
        )
