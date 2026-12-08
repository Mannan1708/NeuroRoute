"""Tests for PDF extraction, chunking, FAISS indexing, and retrieval."""

from __future__ import annotations

import pymupdf as fitz

from config import get_config
from engines.rag_engine import RAGEngine


def _make_sample_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_rag_pdf_ingestion_and_retrieval(tmp_path) -> None:
    cfg = get_config()
    cfg.processed_dir = tmp_path
    rag = RAGEngine(config=cfg, persist=False)

    pdf_bytes = _make_sample_pdf_bytes(
        "NeuroRoute SLA uptime guarantee is 99.9 percent with a 450 ms fast route latency budget."
    )
    ingest_res = rag.ingest_pdf_bytes("sla_policy.pdf", pdf_bytes)
    assert ingest_res["ok"] is True
    assert ingest_res["pages"] == 1
    assert ingest_res["chunks_added"] >= 1

    chunks = rag.retrieve("What is the SLA uptime guarantee?", top_k=2)
    assert len(chunks) >= 1
    assert chunks[0].doc_name == "sla_policy.pdf"
    assert chunks[0].page_num == 1
    assert chunks[0].score > 0.1


def test_rag_rejects_invalid_or_empty_pdf(tmp_path) -> None:
    cfg = get_config()
    cfg.processed_dir = tmp_path
    rag = RAGEngine(config=cfg, persist=False)

    res_ext = rag.ingest_pdf_bytes("notes.txt", b"hello")
    assert res_ext["ok"] is False

    res_empty = rag.ingest_pdf_bytes("empty.pdf", b"")
    assert res_empty["ok"] is False
