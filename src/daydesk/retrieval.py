from sentence_transformers import SentenceTransformer

from daydesk.schemas import RetrievedChunk, SearchQuery
from daydesk.vector_store import VectorStore


def retrieve_chunks(
    question: str,
    model: SentenceTransformer,
    vector_store: VectorStore,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Embed a question and return its most similar stored note chunks."""
    search_query = SearchQuery(query=question, top_k=top_k)

    try:
        query_embedding = model.encode(
            search_query.query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "Could not generate an embedding for the search question"
        ) from error

    return vector_store.search(query_embedding, top_k=search_query.top_k)
