"""Lightweight CPU RAG engine using PyMuPDF, TF-IDF embeddings, and FAISS IndexFlatIP."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import pymupdf as fitz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from config import AppConfig, get_config
from utils.helpers import content_hash, sanitize_text

logger = logging.getLogger("neuroroute.rag")

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


@dataclass
class DocumentChunk:
    """A single indexed text chunk with source metadata."""

    chunk_id: str
    doc_name: str
    page_num: int
    text: str


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its similarity score."""

    chunk_id: str
    doc_name: str
    page_num: int
    text: str
    score: float

    def citation_label(self) -> str:
        return f"{self.doc_name} (p.{self.page_num})"


class RAGEngine:
    """Manages PDF ingestion, chunking, FAISS indexing, and top-k retrieval."""

    def __init__(self, config: AppConfig | None = None, persist: bool = True) -> None:
        self.config = config or get_config()
        self.persist = persist
        self.chunks_path: Path = self.config.processed_dir / "rag_chunks.json"
        self.chunks: List[DocumentChunk] = []
        self.ingested_hashes: set[str] = set()
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.index: Optional[faiss.IndexFlatIP] = None

        if self.persist:
            self._load_persisted_chunks()

    def _load_persisted_chunks(self) -> None:
        """Reload previously ingested chunks from disk if present."""
        if not self.chunks_path.exists():
            return
        try:
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.chunks = [DocumentChunk(**item) for item in payload.get("chunks", [])]
            self.ingested_hashes = set(payload.get("hashes", []))
            if self.chunks:
                self._rebuild_index()
        except Exception as exc:
            logger.warning("Failed to load persisted RAG chunks: %s", exc)
            self.chunks = []
            self.ingested_hashes = set()

    def _save_persisted_chunks(self) -> None:
        """Persist chunks and document hashes to disk."""
        if not self.persist:
            return
        self.config.processed_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "hashes": sorted(self.ingested_hashes),
            "chunks": [asdict(c) for c in self.chunks],
        }
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _chunk_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Split text into overlapping character chunks with clean word boundaries."""
        cleaned = sanitize_text(text)
        if not cleaned:
            return []

        chunk_size = max(100, chunk_size)
        overlap = max(0, min(overlap, chunk_size // 2))

        chunks: List[str] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                # Try to break at a space so we don't split words in half
                space_idx = cleaned.rfind(" ", start + chunk_size // 2, end)
                if space_idx != -1:
                    end = space_idx

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= text_len:
                break
            start = max(end - overlap, start + 1)

        return chunks

    def _rebuild_index(self) -> None:
        """Fit TF-IDF vectorizer on all chunks and build normalized FAISS IndexFlatIP."""
        if not self.chunks:
            self.vectorizer = None
            self.index = None
            return

        texts = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2048,
            sublinear_tf=True,
            stop_words="english" if len(texts) > 3 else None,
        )
        try:
            matrix = self.vectorizer.fit_transform(texts)
        except ValueError:
            # Fallback if all tokens were stop-words in a tiny document
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 1), max_features=2048)
            matrix = self.vectorizer.fit_transform(texts)

        dense = matrix.toarray().astype(np.float32)
        dense = normalize(dense, norm="l2", axis=1).astype(np.float32)
        dim = dense.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(dense)

    def ingest_pdf_bytes(self, filename: str, data: bytes) -> Dict[str, Any]:
        """Validate, extract text, chunk, and index an uploaded PDF."""
        if not filename.lower().endswith(".pdf"):
            return {"ok": False, "error": f"'{filename}' is not a PDF file."}
        if not data:
            return {"ok": False, "error": f"'{filename}' is empty."}
        if len(data) > MAX_PDF_BYTES:
            return {"ok": False, "error": f"'{filename}' exceeds the 25 MB size limit."}

        doc_hash = content_hash(data)
        if doc_hash in self.ingested_hashes:
            return {
                "ok": True,
                "duplicate": True,
                "filename": filename,
                "pages": 0,
                "chunks_added": 0,
                "message": f"'{filename}' is already indexed in the knowledge base.",
            }

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            return {"ok": False, "error": f"Failed to parse PDF '{filename}': {exc}"}

        if doc.needs_pass:
            doc.close()
            return {"ok": False, "error": f"PDF '{filename}' is password-protected."}

        new_chunks: List[DocumentChunk] = []
        page_count = len(doc)

        try:
            for page_idx in range(page_count):
                page = doc[page_idx]
                page_text = page.get_text("text") or ""
                page_chunks = self._chunk_text(
                    page_text,
                    chunk_size=self.config.chunk_size,
                    overlap=self.config.chunk_overlap,
                )
                for chunk_idx, chunk_text in enumerate(page_chunks):
                    cid = f"{doc_hash[:8]}_p{page_idx + 1}_c{chunk_idx + 1}"
                    new_chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            doc_name=filename,
                            page_num=page_idx + 1,
                            text=chunk_text,
                        )
                    )
        finally:
            doc.close()

        if not new_chunks:
            return {
                "ok": False,
                "error": f"No extractable text found in '{filename}' (it may be a scanned image PDF).",
            }

        self.chunks.extend(new_chunks)
        self.ingested_hashes.add(doc_hash)
        self._rebuild_index()
        self._save_persisted_chunks()

        logger.info("Indexed PDF '%s': %d pages, %d chunks", filename, page_count, len(new_chunks))
        return {
            "ok": True,
            "duplicate": False,
            "filename": filename,
            "pages": page_count,
            "chunks_added": len(new_chunks),
            "total_chunks": len(self.chunks),
        }

    def ingest_text(self, doc_name: str, text: str, page_num: int = 1) -> int:
        """Ingest raw text directly (useful for testing or sample knowledge bases)."""
        pieces = self._chunk_text(
            text,
            chunk_size=self.config.chunk_size,
            overlap=self.config.chunk_overlap,
        )
        added = 0
        for idx, piece in enumerate(pieces):
            cid = f"txt_{len(self.chunks) + idx + 1}_p{page_num}"
            self.chunks.append(
                DocumentChunk(chunk_id=cid, doc_name=doc_name, page_num=page_num, text=piece)
            )
            added += 1
        if added:
            self._rebuild_index()
            self._save_persisted_chunks()
        return added

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        """Retrieve top-k relevant chunks with cosine similarity scores."""
        if not self.chunks or self.index is None or self.vectorizer is None:
            return []

        k = min(top_k or self.config.top_k, len(self.chunks))
        if k <= 0:
            return []

        q_vec = self.vectorizer.transform([sanitize_text(query)]).toarray().astype(np.float32)
        q_vec = normalize(q_vec, norm="l2", axis=1).astype(np.float32)

        scores, indices = self.index.search(q_vec, k)
        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    page_num=chunk.page_num,
                    text=chunk.text,
                    score=round(float(score), 4),
                )
            )
        return results

    def has_documents(self) -> bool:
        """Return True if at least one chunk is indexed."""
        return len(self.chunks) > 0

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return summary of indexed documents and chunk counts."""
        summary: Dict[str, Dict[str, Any]] = {}
        for chunk in self.chunks:
            entry = summary.setdefault(
                chunk.doc_name, {"doc_name": chunk.doc_name, "chunks": 0, "pages": set()}
            )
            entry["chunks"] += 1
            entry["pages"].add(chunk.page_num)
        return [
            {"doc_name": k, "chunks": v["chunks"], "pages": len(v["pages"])}
            for k, v in summary.items()
        ]

    def clear(self) -> None:
        """Clear all indexed chunks from memory and disk."""
        self.chunks = []
        self.ingested_hashes = set()
        self.vectorizer = None
        self.index = None
        if self.persist and self.chunks_path.exists():
            self.chunks_path.unlink()
        logger.info("Cleared RAG knowledge base.")
