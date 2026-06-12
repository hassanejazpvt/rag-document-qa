"""LLM + embedding access with a transparent demo-mode fallback.

When ``OPENAI_API_KEY`` is set the app uses real OpenAI embeddings and chat
completions. When it is absent the app runs in DEMO MODE: retrieval falls back
to local keyword scoring and answers are stitched from the retrieved context,
so the project is fully runnable (and screenshot-able) with zero credentials.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Optional

import numpy as np

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def is_demo() -> bool:
    """True when no API key is configured."""
    return not bool(os.getenv("OPENAI_API_KEY"))


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI()


def embed_texts(texts: List[str]) -> Optional[np.ndarray]:
    """Return an (n, dim) embedding matrix, or None in demo mode."""
    if is_demo() or not texts:
        return None
    resp = _client().embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([d.embedding for d in resp.data], dtype=np.float32)


def generate_answer(question: str, context_chunks: List[str]) -> str:
    """Answer a question grounded in the retrieved context chunks."""
    context = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no context found)"

    if is_demo():
        return _demo_answer(question, context_chunks)

    system = (
        "You are a precise assistant. Answer the user's question using ONLY the "
        "provided context. If the answer is not in the context, say you don't "
        "know. Quote the relevant snippet when helpful."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    resp = _client().chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content.strip()


def _demo_answer(question: str, context_chunks: List[str]) -> str:
    if not context_chunks:
        return (
            "DEMO MODE: I couldn't find anything relevant in the uploaded "
            "document for that question. (Add an OPENAI_API_KEY to enable "
            "full GPT-generated answers.)"
        )
    top = context_chunks[0].strip()
    snippet = (top[:500] + "…") if len(top) > 500 else top
    return (
        "DEMO MODE (no API key) — here is the most relevant passage I found "
        f"for \u201c{question}\u201d:\n\n\u201c{snippet}\u201d\n\n"
        "Set OPENAI_API_KEY to get a synthesized, cited answer instead of the raw passage."
    )
