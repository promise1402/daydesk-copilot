import os

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "data/index/")
VECTOR_STORE_COLLECTION = os.getenv("VECTOR_STORE_COLLECTION", "daydesk_chunks")
LLM_MODEL_PATH = os.getenv(
    "LLM_MODEL_PATH",
    "data/models/qwen3-1.7b-gguf/Qwen3-1.7B-Q8_0.gguf",
)
