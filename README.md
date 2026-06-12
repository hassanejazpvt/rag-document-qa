# 📄 RAG Document Q&A — "Chat with your PDFs"

Upload documents (PDF / TXT / Markdown) and ask questions answered **only** from
their contents, with the source passages cited. A classic Retrieval-Augmented
Generation pipeline: ingest → chunk → embed → retrieve → answer.

## Features
- PDF / text ingestion with overlapping chunking
- **Vector search** over OpenAI embeddings (cosine similarity)
- **Demo mode** with local TF-IDF retrieval — runs with **no API key**
- Cited source excerpts with relevance scores
- Clean web UI + full Swagger docs at `/docs`

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # optional: add OPENAI_API_KEY for live mode
uvicorn app.main:app --reload
# open http://localhost:8000
```

Or with Docker:

```bash
docker compose up --build
```

## How it works
1. `POST /upload` — text is extracted (`pypdf`), split into ~900-word overlapping
   chunks, and embedded. Vectors are kept in an in-memory store.
2. `POST /ask` — the question is embedded, the top-k most similar chunks are
   retrieved by cosine similarity, and an LLM answers using only that context.
3. Without an API key, retrieval uses a TF-IDF keyword ranker and the answer
   returns the most relevant passage — so the whole flow is demonstrable offline.

## API
| Method | Path | Purpose |
|--------|------|---------|
| POST | `/upload` | Index a document |
| POST | `/ask` | Ask a question (returns answer + cited sources) |
| DELETE | `/reset` | Clear the index |
| GET | `/health` | Status + demo-mode flag |
