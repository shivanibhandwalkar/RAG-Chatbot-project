import csv
import json
import re
from pathlib import Path
from pypdf import PdfReader


def _format_ipynb(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    parts = []
    for idx, cell in enumerate(nb.get("cells", []), start=1):
        cell_type = cell.get("cell_type", "unknown")
        src = cell.get("source", [])
        text = "".join(src) if isinstance(src, list) else str(src)
        text = text.strip()
        if text:
            parts.append(f"[{cell_type.upper()} CELL {idx}]\n{text}")
    return "\n\n".join(parts)


def _format_csv(path: Path) -> str:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        for r_idx, row in enumerate(reader):
            cleaned_row = [c.strip() for c in row if c is not None]
            if any(cleaned_row):
                prefix = "Headers" if r_idx == 0 else f"Row {r_idx}"
                rows.append(f"{prefix}: " + " | ".join(cleaned_row))
    return "\n".join(rows)


def load_pages(path: Path):
    """Yield (page_number, text). PDFs yield 1-based pages; other types count as page 1."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                yield i, text
    elif ext in {".txt", ".md"}:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        if content:
            yield 1, content
    elif ext == ".csv":
        content = _format_csv(path).strip()
        if content:
            yield 1, content
    elif ext == ".ipynb":
        content = _format_ipynb(path).strip()
        if content:
            yield 1, content
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text: str, size: int, overlap: int):
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    step = size - overlap
    chunks = []
    for i in range(0, len(cleaned), step):
        piece = cleaned[i : i + size].strip()
        if piece:
            chunks.append(piece)
    return chunks