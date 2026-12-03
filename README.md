# rag-docqa

Local RAG Document Intelligence & QA API using FastAPI, SentenceTransformers (all-MiniLM-L6-v2), NumPy (vectors.npz + metadata.json), and Ollama (llama3.2:1b).

## Run
- Start API: .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
- Eval: .venv\Scripts\python.exe -m eval.run_eval
- Tests: .venv\Scripts\python.exe -m pytest -v
