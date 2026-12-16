from sentence_transformers import SentenceTransformer

from daydesk.config import EMBEDDING_DEVICE, EMBEDDING_MODEL
from daydesk.schemas import EmbeddedChunk, NoteChunk


def load_embedding_model() -> SentenceTransformer:
    try:
        return SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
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
