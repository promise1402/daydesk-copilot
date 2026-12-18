import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTES_DIR = os.getenv("NOTES_DIR", "data/notes/")


def resolve_project_path(path: str | Path) -> Path:
    configured_path = Path(path).expanduser()
    if not configured_path.is_absolute():
        configured_path = PROJECT_ROOT / configured_path
    return configured_path.resolve()


def resolve_notes_dir(path: str | Path | None = None) -> Path:
    configured_path = NOTES_DIR if path is None else path
    if not str(configured_path).strip():
        raise ValueError("NOTES_DIR must not be empty or whitespace")
    return resolve_project_path(configured_path)


EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "data/index/")
VECTOR_STORE_COLLECTION = os.getenv("VECTOR_STORE_COLLECTION", "daydesk_chunks")
EMBEDDING_CACHE_PATH = PROJECT_ROOT / "data" / "models"
LOCAL_EMBEDDING_MODEL_PATH = (
    PROJECT_ROOT / "data" / "models" / "bge-small-en-v1.5"
)
LLM_MODEL_PATH = os.getenv(
    "LLM_MODEL_PATH",
    "data/models/qwen3-1.7b-gguf/Qwen3-1.7B-Q8_0.gguf",
)
