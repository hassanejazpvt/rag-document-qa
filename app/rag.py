"""Document ingestion, chunking, and retrieval.

Supports two retrieval backends behind one interface:
  * vector search via cosine similarity over OpenAI embeddings (real mode), and
  * a lightweight TF-IDF keyword search (demo mode).
"""
from __future__ import annotations

import io
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from pypdf import PdfReader

from .llm import embed_texts

_WORD_RE = re.compile(r"[a-z0-9]+")


def extract_text(filename: str, data: bytes) -> str:
    """Extract plain text from a PDF or text/markdown upload."""
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return data.decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split text into overlapping word windows that fit a model context."""
    words = text.split()
    if not words:
        return []
    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


@dataclass
class DocumentStore:
    """In-memory store of chunks with pluggable retrieval."""

    chunks: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    embeddings: np.ndarray | None = None
    _df: Counter = field(default_factory=Counter)  # document frequency for TF-IDF

    def add_document(self, filename: str, data: bytes) -> int:
        text = extract_text(filename, data)
        new_chunks = chunk_text(text)
        if not new_chunks:
            return 0
        self.chunks.extend(new_chunks)
        self.sources.extend([filename] * len(new_chunks))
        for ch in new_chunks:
            for term in set(_tokenize(ch)):
                self._df[term] += 1
        vecs = embed_texts(new_chunks)
        if vecs is not None:
            self.embeddings = vecs if self.embeddings is None else np.vstack([self.embeddings, vecs])
        return len(new_chunks)

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def search(self, query: str, k: int = 4) -> List[Tuple[str, str, float]]:
        """Return up to k (chunk, source, score) tuples ranked by relevance."""
        if self.is_empty:
            return []
        if self.embeddings is not None:
            order, scores = self._vector_search(query)
        else:
            order, scores = self._keyword_search(query)
        results = [(self.chunks[i], self.sources[i], float(scores[i])) for i in order[:k]]
        return [r for r in results if r[2] > 0]

    def _vector_search(self, query: str):
        q = embed_texts([query])[0]
        mat = self.embeddings
        denom = (np.linalg.norm(mat, axis=1) * np.linalg.norm(q)) + 1e-9
        sims = (mat @ q) / denom
        return np.argsort(-sims), sims

    def _keyword_search(self, query: str):
        n = len(self.chunks)
        q_terms = _tokenize(query)
        scores = np.zeros(n, dtype=np.float32)
        for i, ch in enumerate(self.chunks):
            tf = Counter(_tokenize(ch))
            length = sum(tf.values()) or 1
            score = 0.0
            for term in q_terms:
                if term in tf:
                    idf = math.log((n + 1) / (self._df[term] + 1)) + 1
                    score += (tf[term] / length) * idf
            scores[i] = score
        return np.argsort(-scores), scores
