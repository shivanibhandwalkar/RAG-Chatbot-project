from pathlib import Path
from pathlib import Path #LLM MODEL

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "uploads"
DB_DIR = BASE_DIR / "data" / "chroma"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2:1b"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
MIN_SCORE = 0.30
MAX_UPLOAD_MB = 20
ALLOWED_EXT = {".pdf", ".txt", ".md"}#llm model ends

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "uploads"
DB_DIR = BASE_DIR / "data" / "chroma"

DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".pdf", ".txt", ".md", ".csv", ".ipynb"}
MAX_UPLOAD_MB = 25

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 4
MIN_SCORE = 0.25

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"