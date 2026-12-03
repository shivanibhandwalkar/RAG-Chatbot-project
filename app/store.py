import hashlib
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DB_DIR,
    EMBED_MODEL,
    TOP_K,
)
from .ingest import chunk_text, load_pages

_model = SentenceTransformer(EMBED_MODEL)
_INDEX_FILE = DB_DIR / "vectors.npz"
_META_FILE = DB_DIR / "metadata.json"


def _load_index():
    if _INDEX_FILE.exists() and _META_FILE.exists():
        data = np.load(_INDEX_FILE)
        embs = data["embeddings"]
        records = json.loads(_META_FILE.read_text(encoding="utf-8"))
        return embs, records
    return np.zeros((0, 384), dtype=np.float32), []


def _save_index(embs: np.ndarray, records: list[dict]):
    np.savez(_INDEX_FILE, embeddings=embs)
    _META_FILE.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def add_document(path: Path, display_name: str):
    doc_id = file_hash(path)
    embs, records = _load_index()
    if any(r["doc_id"] == doc_id for r in records):
        return doc_id, 0

    new_records = []
    texts = []
    for page, text in load_pages(path):
        for n, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            new_records.append(
                {
                    "id": f"{doc_id}-{page}-{n}",
                    "doc_id": doc_id,
                    "source": display_name,
                    "page": page,
                    "text": chunk,
                }
            )
            texts.append(chunk)

    if not texts:
        raise ValueError("No extractable text found (scanned PDF? Needs OCR).")

    new_embs = _model.encode(texts, normalize_embeddings=True).astype(np.float32)
    merged_embs = new_embs if len(records) == 0 else np.vstack([embs, new_embs])
    _save_index(merged_embs, records + new_records)
    return doc_id, len(texts)


def search(query: str, k: int = TOP_K, doc_id: str | None = None):
    embs, records = _load_index()
    if not records:
        return []

    candidate_indices = [
        i for i, r in enumerate(records) if doc_id is None or r["doc_id"] == doc_id
    ]
    if not candidate_indices:
        return []

    q_emb = _model.encode([query], normalize_embeddings=True).astype(np.float32)[0]
    sub_embs = embs[candidate_indices]
    # Both query and stored chunk embeddings are normalized, so dot product == cosine similarity
    scores = sub_embs @ q_emb

    top_order = np.argsort(-scores)[:k]
    hits = []
    for idx_pos in top_order:
        rec = records[candidate_indices[int(idx_pos)]]
        hits.append(
            {
                "text": rec["text"],
                "source": rec["source"],
                "page": rec["page"],
                "score": float(scores[int(idx_pos)]),
            }
        )
    return hits