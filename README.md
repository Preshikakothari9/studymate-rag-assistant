---
title: StudyMate
emoji: 📚
colorFrom: yellow
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# StudyMate — RAG-based Document Q&A Assistant

A full-stack retrieval-augmented generation app: upload your own documents
(PDF/TXT/MD), ask questions in plain English, and get answers grounded in
those documents — with every claim traceable back to the exact passage and
similarity score that produced it.

**Live demo:** _add your deployed URL here once live_

## Why this project

Most RAG tutorials stop at "call an embedding API, call an LLM, done." This
implementation makes a few deliberate engineering choices instead:

- **Custom sentence-aware chunking** (`backend/rag/chunking.py`) — packs
  complete sentences into overlapping chunks instead of naively splitting
  every N characters, so retrieval never hands the model half a sentence.
- **`fastembed` instead of `sentence-transformers`** — ONNX-runtime based
  embeddings with no ~2GB PyTorch dependency, since this service only needs
  to embed text, not train anything. Smaller image, faster cold start.
- **Citation-transparent UI** — every answer shows exactly which chunks
  were retrieved, from which document, with a relevance score. This is the
  actual point of RAG (grounding, not just "chat with a vibe"), and the UI
  makes that verifiable instead of hidden.
- **Graceful degradation without an API key** — if `ANTHROPIC_API_KEY`
  isn't set, the app still runs in "extractive" mode, returning the top
  retrieved passage directly instead of failing. Useful for local dev,
  demos, or anyone cloning this without paying for API access.

## Architecture

```
frontend/index.html        single-file UI: upload, document library, chat
backend/app.py              Flask routes (upload / query / list / delete)
backend/rag/chunking.py     sentence-aware text chunker
backend/rag/extract.py      PDF/text extraction
backend/rag/store.py        fastembed embeddings + ChromaDB vector store
backend/rag/generate.py     Anthropic API call + extractive fallback
```

**Flow:** upload → extract text → chunk → embed → store in Chroma
→ (on query) embed question → retrieve top-k chunks → build grounded
prompt → generate answer → return answer + sources + scores.

## Run locally

```bash
git clone <your-repo-url>
cd rag-assistant
cp .env.example .env        # add your ANTHROPIC_API_KEY (optional)
./start.sh                  # or start.bat on Windows
```

Open http://localhost:7860.

## Deploy (Hugging Face Spaces)

1. Create a new Space at huggingface.co/new-space, SDK = **Docker**
2. Push this repo to it — the `Dockerfile` and the metadata block at the
   top of this README are already configured for Spaces
3. In your Space's **Settings → Repository secrets**, add
   `ANTHROPIC_API_KEY` to enable LLM-generated answers

## API

| Method | Route | Description |
|---|---|---|
| `GET` | `/api/health` | Health check + whether LLM mode is active |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents` | Upload + index a document (`multipart/form-data`, field `file`) |
| `DELETE` | `/api/documents/<id>` | Remove a document and its chunks |
| `POST` | `/api/query` | `{"question": "...", "top_k": 4}` → answer + sources |

## Known limitations

- Scanned/image-only PDFs won't extract text (no OCR step) — the upload
  endpoint returns a clear error in that case rather than a silent empty index.
- Single-process, in-memory training state and thread lock on the model
  cache — fine for a demo/portfolio project, not multi-tenant production
  scale as-is. A production version would move Chroma to a managed
  instance and add per-user document scoping.
- Free-tier HF Spaces sleep after inactivity — first request after idle
  takes ~20-30s to wake up.
