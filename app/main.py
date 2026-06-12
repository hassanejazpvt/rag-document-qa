"""RAG Document Q&A — FastAPI service.

Upload PDFs/text, then ask questions answered from the documents with cited
source passages. Runs in demo mode with no API key.
"""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .llm import generate_answer, is_demo
from .rag import DocumentStore

load_dotenv()

app = FastAPI(title="RAG Document Q&A", version="1.0.0")
store = DocumentStore()

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


class Source(BaseModel):
    source: str
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    demo_mode: bool


@app.get("/health")
def health():
    return {"status": "ok", "demo_mode": is_demo(), "chunks_indexed": len(store.chunks)}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = file.filename or "document"
    if not name.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(400, "Only .pdf, .txt and .md files are supported.")
    data = await file.read()
    added = store.add_document(name, data)
    if added == 0:
        raise HTTPException(422, "Could not extract any text from this file.")
    return {"filename": name, "chunks_added": added, "total_chunks": len(store.chunks)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if store.is_empty:
        raise HTTPException(400, "Upload a document before asking questions.")
    if not req.question.strip():
        raise HTTPException(400, "Question must not be empty.")
    hits = store.search(req.question, k=req.top_k)
    answer = generate_answer(req.question, [h[0] for h in hits])
    sources = [
        Source(source=src, score=round(score, 4), excerpt=(chunk[:240] + "…") if len(chunk) > 240 else chunk)
        for chunk, src, score in hits
    ]
    return AskResponse(answer=answer, sources=sources, demo_mode=is_demo())


@app.delete("/reset")
def reset():
    global store
    store = DocumentStore()
    return {"status": "cleared"}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
