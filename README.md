# rag-docqa
# Document Intelligence and Question Answering using RAG and LLMs

Local RAG Document Intelligence & QA API using FastAPI, SentenceTransformers (all-MiniLM-L6-v2), NumPy (vectors.npz + metadata.json), and Ollama (llama3.2:1b).

## Run
- Start API: .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
- Eval: .venv\Scripts\python.exe -m eval.run_eval
- Tests: .venv\Scripts\python.exe -m pytest -v


Upload PDF, TXT or Markdown files, ask questions in plain English, and get answers **grounded in your documents** with page citations. If the answer isn't in the document, it says so instead of guessing. Runs fully locally with no API keys.

## Features

- Semantic search over PDF, TXT and MD files (sentence embeddings + cosine similarity)
- Answers cite `[file p.N]`
- Abstains with "I couldn't find this in the document." below a similarity threshold
- SHA-256 duplicate detection and optional per-document filtering (`doc_id`)
- Retrieved text treated as untrusted data (prompt-injection resistance)
- FastAPI backend, Streamlit UI, evaluation harness (Hit Rate@K, MRR, abstention accuracy)

## How It Works

Upload → extract text per page → chunk with overlap → embed → store.
Question → embed → top-K search → threshold check → prompt with context → LLM answer with citations, or abstain.

## Tech Stack

Python 3.11 · FastAPI · Streamlit · pypdf · sentence-transformers (`all-MiniLM-L6-v2`) · NumPy vector store · Ollama (`llama3.2:1b`) · pytest

## Setup

```bash
git clone https://github.com/<your-username>/rag-docqa.git
cd rag-docqa
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:1b
```

## Run

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000   
streamlit run ui.py                                            
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Status |
| POST | `/upload` | Upload and index a file |
| POST | `/ask` | Ask a question (optional `doc_id`) |

## Evaluate and Test

```bash
python -m eval.run_eval   # Hit Rate@K, MRR@K, abstention accuracy, latency
pytest -v
```

| Configuration | Hit Rate@K | MRR@K | Abstention acc. |
|---|---|---|---|
| Baseline | _x%_ | _x_ | _x%_ |
| After tuning | _x%_ | _x_ | _x%_ |

## Design Note

ChromaDB was replaced with a NumPy vector store after Windows Application Control blocked its gRPC dependency (`cygrpc`). The `add_document` / `search` interface stayed the same, so the rest of the code didn't change. For scale, use pgvector or Qdrant.

## Limitations and Roadmap

No authentication, no OCR for scanned PDFs, fixed-size chunking, no conversation memory.
Next: sentence-aware chunking, hybrid search with reranking, delete endpoint, auth, Docker/AWS deployment.

## Author

**Shivani Bhandwalkar** · 

