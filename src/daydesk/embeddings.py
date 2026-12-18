from sentence_transformers import SentenceTransformer

from daydesk.config import (
    EMBEDDING_CACHE_PATH,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    LOCAL_EMBEDDING_MODEL_PATH,
)
from daydesk.schemas import EmbeddedChunk, NoteChunk


def load_embedding_model() -> SentenceTransformer:
    if EMBEDDING_DEVICE.strip().lower() != "cpu":
        raise ValueError("Only CPU embedding inference is supported")

    model_path = (
        str(LOCAL_EMBEDDING_MODEL_PATH)
        if EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
        and LOCAL_EMBEDDING_MODEL_PATH.is_dir()
        else EMBEDDING_MODEL
    )
    try:
        return SentenceTransformer(
            model_path,
            device="cpu",
            cache_folder=str(EMBEDDING_CACHE_PATH),
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Could not load embedding model '{EMBEDDING_MODEL}' on device "
            f"'{EMBEDDING_DEVICE}'. Check the model name, network access for "
            "the first download, and device availability."
        ) from error


def embed_chunks(
    chunks: list[NoteChunk],
    model: SentenceTransformer,
) -> list[EmbeddedChunk]:
    if not chunks:
        return []

    vectors = model.encode(
        [chunk.text for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if len(vectors) != len(chunks):
        raise ValueError(
            f"Expected {len(chunks)} embeddings but received {len(vectors)}"
        )

    return [
        EmbeddedChunk(
            chunk=chunk,
            embedding=[float(value) for value in vector],
        )
        for chunk, vector in zip(chunks, vectors)
    ]
