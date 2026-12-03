from pathlib import Path
import uuid
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from .config import ALLOWED_EXT, DATA_DIR, MAX_UPLOAD_MB
from .rag import answer
from .store import add_document

app = FastAPI(title="RAG Document QA")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    doc_id: str | None = None


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "").name
    ext = "." + safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Allowed types: {sorted(ALLOWED_EXT)}")

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(400, "Uploaded file is empty")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, "File too large")

    safe_path = DATA_DIR / f"{uuid.uuid4().hex}{ext}"
    safe_path.write_bytes(data)
    try:
        doc_id, n = add_document(safe_path, safe_name)
    except ValueError as e:
        safe_path.unlink(missing_ok=True)
        raise HTTPException(422, str(e))

    return {"doc_id": doc_id, "chunks_added": n}


@app.post("/ask")
def ask(body: Ask):
    return answer(body.question.strip(), body.doc_id)