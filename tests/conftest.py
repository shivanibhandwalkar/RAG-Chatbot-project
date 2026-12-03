import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.config as cfg
import app.main as main_mod
import app.rag as rag_mod
import app.store as store_mod


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    uploads_dir = tmp_path / "uploads"
    db_dir = tmp_path / "chroma"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cfg, "DATA_DIR", uploads_dir)
    monkeypatch.setattr(cfg, "DB_DIR", db_dir)
    monkeypatch.setattr(main_mod, "DATA_DIR", uploads_dir)
    monkeypatch.setattr(store_mod, "_INDEX_FILE", db_dir / "vectors.npz")
    monkeypatch.setattr(store_mod, "_META_FILE", db_dir / "metadata.json")

    def fake_encode(texts, normalize_embeddings=True):
        rows = []
        for idx, text in enumerate(texts):
            vec = np.zeros(384, dtype=np.float32)
            seed = sum((i + 1) * ord(ch) for i, ch in enumerate(text[:120])) + idx
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(384).astype(np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(v)
                if norm > 0:
                    v = v / norm
            rows.append(v)
        return np.vstack(rows)

    monkeypatch.setattr(store_mod._model, "encode", fake_encode)

    def fake_answer(question: str, doc_id: str | None = None):
        hits = store_mod.search(question, k=cfg.TOP_K, doc_id=doc_id)
        if not hits or max(h["score"] for h in hits) < cfg.MIN_SCORE:
            return {"answer": "I couldn't find this in the document.", "sources": []}
        return {
            "answer": f"Grounded answer for: {question}",
            "sources": [
                {
                    "source": h["source"],
                    "page": h["page"],
                    "score": round(h["score"], 4),
                }
                for h in hits
            ],
        }

    monkeypatch.setattr(main_mod, "answer", fake_answer)
    monkeypatch.setattr(rag_mod, "answer", fake_answer)

    return TestClient(main_mod.app)