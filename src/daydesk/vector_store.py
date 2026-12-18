import math
from collections.abc import Iterable, Sequence
from numbers import Real
from pathlib import Path

import chromadb

from daydesk.config import VECTOR_STORE_COLLECTION, VECTOR_STORE_PATH
from daydesk.schemas import EmbeddedChunk, RetrievedChunk

_RESERVED_METADATA_KEYS = {"source", "chunk_index"}


class VectorStore:
    """Persist embedded note chunks locally and search them by cosine similarity."""

    def __init__(
        self,
        path: str | Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        configured_path = Path(VECTOR_STORE_PATH if path is None else path).expanduser()
        self.path = configured_path.resolve()

        self.collection_name = (
            VECTOR_STORE_COLLECTION if collection_name is None else collection_name
        )
        if not self.collection_name.strip():
            raise ValueError("collection_name must not be empty")

        self._client = chromadb.PersistentClient(path=str(self.path))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Add embedded chunks or replace stored records with the same source and index."""
        if not chunks:
            return

        records: dict[
            str,
            tuple[EmbeddedChunk, list[float], dict[str, str | int | float | bool]],
        ] = {}
        dimensions: set[int] = set()

        for embedded_chunk in chunks:
            vector = _validated_vector(
                embedded_chunk.embedding,
                name="chunk embedding",
            )
            dimensions.add(len(vector))
            metadata = _chunk_metadata(embedded_chunk)
            record_id = _record_id(embedded_chunk)
            records[record_id] = (embedded_chunk, vector, metadata)

        if len(dimensions) > 1:
            raise ValueError("All chunk embeddings in one upsert must have the same size")

        record_ids = list(records)
        self._collection.upsert(
            ids=record_ids,
            embeddings=[records[record_id][1] for record_id in record_ids],
            documents=[records[record_id][0].chunk.text for record_id in record_ids],
            metadatas=[records[record_id][2] for record_id in record_ids],
        )

    def list_sources(self) -> set[str]:
        """Return all distinct sources represented in the collection."""
        if self._collection.count() == 0:
            return set()

        matches = self._collection.get(include=["metadatas"])
        metadatas = matches.get("metadatas") or []
        sources: set[str] = set()
        for metadata in metadatas:
            if metadata is None:
                continue
            source = metadata.get("source")
            if isinstance(source, str) and source:
                sources.add(source)
        return sources

    def delete_source(self, source: str) -> None:
        """Delete every indexed chunk belonging to one source."""
        _validated_source(source)
        self._collection.delete(where={"source": source})

    def reconcile_source(
        self,
        source: str,
        chunks: Sequence[EmbeddedChunk],
    ) -> None:
        """Synchronize one source with its current chunks."""
        _validated_source(source)

        if any(chunk.chunk.source != source for chunk in chunks):
            raise ValueError(
                f"All reconciled chunks must belong to source '{source}'"
            )

        existing = self._collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        existing_ids = set(existing.get("ids") or [])

        if chunks:
            current_ids = {_record_id(chunk) for chunk in chunks}
            self.upsert_chunks(chunks)
            stale_ids = existing_ids - current_ids
        else:
            stale_ids = existing_ids

        if stale_ids:
            self._collection.delete(ids=sorted(stale_ids))

    def search(
        self,
        query_embedding: Iterable[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the closest chunks; score is cosine similarity (1 minus distance)."""
        query_vector = _validated_vector(query_embedding, name="query embedding")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if self._collection.count() == 0:
            return []

        matches = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = matches["documents"][0]
        metadatas = matches["metadatas"][0]
        distances = matches["distances"][0]

        results: list[RetrievedChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            if document is None or metadata is None or distance is None:
                raise ValueError("ChromaDB returned an incomplete search result")
            if "source" not in metadata or "chunk_index" not in metadata:
                raise ValueError("ChromaDB search result is missing required chunk metadata")
            results.append(
                RetrievedChunk(
                    text=document,
                    source=metadata["source"],
                    chunk_index=metadata["chunk_index"],
                    score=1.0 - distance,
                )
            )
        return results


def _record_id(embedded_chunk: EmbeddedChunk) -> str:
    chunk = embedded_chunk.chunk
    return f"{chunk.source}::{chunk.chunk_index}"


def _validated_source(source: str) -> None:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")


def _chunk_metadata(
    embedded_chunk: EmbeddedChunk,
) -> dict[str, str | int | float | bool]:
    chunk = embedded_chunk.chunk
    metadata: dict[str, str | int | float | bool] = {
        "source": chunk.source,
        "chunk_index": chunk.chunk_index,
    }

    for key, value in chunk.metadata.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Custom metadata keys must be non-empty strings")
        if key in _RESERVED_METADATA_KEYS:
            raise ValueError(f"Custom metadata key '{key}' is reserved")
        if type(value) not in (str, int, float, bool):
            raise ValueError(
                f"Custom metadata value for '{key}' must be a string, integer, "
                "finite float, or boolean"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Custom metadata value for '{key}' must be finite")
        metadata[key] = value
    return metadata


def _validated_vector(values: Iterable[float], name: str) -> list[float]:
    try:
        components = list(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a one-dimensional sequence") from error
    if not components:
        raise ValueError(f"{name} must not be empty")

    vector: list[float] = []
    for index, value in enumerate(components):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} value at index {index} must be a number")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{name} value at index {index} must be finite")
        vector.append(numeric_value)
    return vector
