from app.store import file_hash


def test_health(isolated_env):
    client = isolated_env
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_upload_and_duplicate_detection(isolated_env, tmp_path):
    client = isolated_env
    sample = tmp_path / "notes.txt"
    sample.write_text(
        "FastAPI powers the backend API and numpy stores embeddings locally. " * 25,
        encoding="utf-8",
    )

    with open(sample, "rb") as f:
        r1 = client.post("/upload", files={"file": ("notes.txt", f, "text/plain")})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["doc_id"] == file_hash(sample)
    assert body1["chunks_added"] > 0

    with open(sample, "rb") as f:
        r2 = client.post("/upload", files={"file": ("notes.txt", f, "text/plain")})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["doc_id"] == body1["doc_id"]
    assert body2["chunks_added"] == 0


def test_upload_rejects_bad_extension_and_empty_file(isolated_env):
    client = isolated_env

    bad = client.post("/upload", files={"file": ("malware.exe", b"abc", "application/octet-stream")})
    assert bad.status_code == 400

    empty = client.post("/upload", files={"file": ("empty.txt", b"", "text/plain")})
    assert empty.status_code in (400, 422)


def test_upload_rejects_oversized_file(isolated_env, monkeypatch):
    client = isolated_env
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "MAX_UPLOAD_MB", 1)
    big_bytes = b"x" * (2 * 1024 * 1024)
    res = client.post("/upload", files={"file": ("big.txt", big_bytes, "text/plain")})
    assert res.status_code == 413


def test_ask_validation_and_doc_scoping(isolated_env):
    client = isolated_env

    short_q = client.post("/ask", json={"question": "hi", "doc_id": None})
    assert short_q.status_code == 422

    r_doc1 = client.post(
        "/upload",
        files={"file": ("doc1.md", b"# Alpha\nProject Alpha uses Python and FastAPI.", "text/markdown")},
    )
    assert r_doc1.status_code == 200
    doc1_id = r_doc1.json()["doc_id"]

    r_doc2 = client.post(
        "/upload",
        files={"file": ("doc2.md", b"# Beta\nProject Beta focuses on batch analytics.", "text/markdown")},
    )
    assert r_doc2.status_code == 200

    scoped = client.post("/ask", json={"question": "What does Project Alpha use?", "doc_id": doc1_id})
    assert scoped.status_code == 200
    data = scoped.json()
    assert "answer" in data
    assert all(src["source"] == "doc1.md" for src in data["sources"])