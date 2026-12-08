"""Execution tools for Advanced Route: safe Calculator, Retrieval, and optional Web Search."""

from __future__ import annotations

import ast
import logging
import math
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import httpx

from engines.rag_engine import RAGEngine, RetrievedChunk

logger = logging.getLogger("neuroroute.tools")

_ALLOWED_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: Dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
}

_ALLOWED_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


@dataclass
class ToolResult:
    """Standardized tool execution output."""

    tool_name: str
    success: bool
    output: str
    data: Any = None
    error: Optional[str] = None


class CalculatorTool:
    """Safe AST-based mathematical expression evaluator (no eval/exec)."""

    EXPR_EXTRACT_PATTERN = re.compile(
        r"([0-9\.\(\)\s\+\-\*/\^%]+(?:[\+\-\*/\^%][0-9\.\(\)\s\+\-\*/\^%]+)+)"
    )

    @staticmethod
    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return CalculatorTool._eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = CalculatorTool._eval_node(node.left)
            right = CalculatorTool._eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large.")
            return float(_ALLOWED_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return float(_ALLOWED_UNARYOPS[type(node.op)](CalculatorTool._eval_node(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name not in _ALLOWED_FUNCS:
                raise ValueError(f"Unsupported function: {func_name}")
            args = [CalculatorTool._eval_node(arg) for arg in node.args]
            return float(_ALLOWED_FUNCS[func_name](*args))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    def evaluate(self, expression: str) -> ToolResult:
        """Safely evaluate a mathematical expression string."""
        cleaned = expression.strip().replace("^", "**")
        if not cleaned:
            return ToolResult(
                tool_name="calculator",
                success=False,
                output="",
                error="Empty mathematical expression.",
            )
        try:
            tree = ast.parse(cleaned, mode="eval")
            result = self._eval_node(tree)
            if math.isinf(result) or math.isnan(result):
                raise ValueError("Result is not finite.")
            formatted = str(int(result)) if result.is_integer() else f"{result:.6g}"
            return ToolResult(
                tool_name="calculator",
                success=True,
                output=f"{expression.strip()} = {formatted}",
                data={"expression": expression.strip(), "result": result, "formatted": formatted},
            )
        except Exception as exc:
            return ToolResult(
                tool_name="calculator",
                success=False,
                output="",
                error=f"Calculator error: {exc}",
            )

    def try_solve_from_query(self, query: str) -> Optional[ToolResult]:
        """Extract and evaluate arithmetic expressions embedded in a natural-language query."""
        matches = self.EXPR_EXTRACT_PATTERN.findall(query)
        if not matches:
            return None
        # Evaluate the longest candidate expression
        candidate = max(matches, key=len).strip()
        if not any(op in candidate for op in "+-*/^%"):
            return None
        return self.evaluate(candidate)


class RetrievalTool:
    """Document retrieval tool wrapping RAGEngine."""

    def __init__(self, rag_engine: RAGEngine) -> None:
        self.rag_engine = rag_engine

    def run(self, query: str, top_k: int = 4) -> ToolResult:
        if not self.rag_engine.has_documents():
            return ToolResult(
                tool_name="retrieval",
                success=False,
                output="No documents are currently uploaded in the knowledge base.",
                data=[],
                error="Knowledge base is empty.",
            )
        chunks: List[RetrievedChunk] = self.rag_engine.retrieve(query, top_k=top_k)
        if not chunks:
            return ToolResult(
                tool_name="retrieval",
                success=False,
                output="No matching chunks found.",
                data=[],
                error="No retrieval matches.",
            )
        formatted = "\n".join(
            f"[Source: {c.citation_label()} | score={c.score}] {c.text}" for c in chunks
        )
        return ToolResult(
            tool_name="retrieval",
            success=True,
            output=formatted,
            data=chunks,
        )


class WebSearchAdapter:
    """Optional web search adapter (Tavily) that disables gracefully when unconfigured."""

    def __init__(self, api_key: str = "") -> None:
        self.api_key = api_key.strip()

    @property
    def is_enabled(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str, max_results: int = 3, timeout: int = 10) -> ToolResult:
        if not self.is_enabled:
            return ToolResult(
                tool_name="web_search",
                success=False,
                output="Web search is disabled (TAVILY_API_KEY is not configured).",
                error="Web search API not configured.",
            )
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.api_key,
                        "query": query,
                        "max_results": max_results,
                        "include_answer": False,
                    },
                )
            if resp.status_code != 200:
                return ToolResult(
                    tool_name="web_search",
                    success=False,
                    output="",
                    error=f"Web search API error (HTTP {resp.status_code}).",
                )
            results = resp.json().get("results", [])
            summary = "\n".join(
                f"- {r.get('title', 'Result')} ({r.get('url', '')}): {r.get('content', '')[:240]}"
                for r in results
            )
            return ToolResult(
                tool_name="web_search",
                success=True,
                output=summary or "No web results returned.",
                data=results,
            )
        except Exception as exc:
            logger.warning("Web search failed: %s", exc)
            return ToolResult(
                tool_name="web_search",
                success=False,
                output="",
                error=f"Web search failed: {exc}",
            )
