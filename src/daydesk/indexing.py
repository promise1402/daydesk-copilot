import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from daydesk.chunker import chunk_document
from daydesk.config import PROJECT_ROOT, resolve_notes_dir
from daydesk.embeddings import embed_chunks, load_embedding_model
from daydesk.note_loader import load_notes
from daydesk.schemas import EmbeddedChunk, NoteChunk, NoteDocument
from daydesk.vector_store import VectorStore


@dataclass(frozen=True)
class IndexSummary:
    notes_found: int
    chunks_indexed: int
    sources_reconciled: int
    sources_removed: int


def index_notes(
    notes_dir: str | Path | None = None,
    *,
    prune_empty: bool = False,
) -> IndexSummary:
    """Prepare a complete notes inventory, then reconcile its managed sources.

    An empty inventory is a no-op unless ``prune_empty`` is explicitly enabled.
    Persistent mutations happen only after note and embedding preparation
    succeeds; mutations across sources are not transactional.
    """
    if type(prune_empty) is not bool:
        raise TypeError("prune_empty must be a bool")

    notes_root = resolve_notes_dir(notes_dir)
    notes = load_notes(notes_root)
    documents = _canonicalize_notes(notes, notes_root)

    if not documents:
        if not prune_empty:
            return IndexSummary(0, 0, 0, 0)
        store = VectorStore()
        stale_sources = sorted(
            source
            for source in store.list_sources()
            if _is_managed_source(source, notes_root)
        )
        for source in stale_sources:
            store.delete_source(source)
        return IndexSummary(0, 0, 0, len(stale_sources))

    chunks_by_source: dict[str, list[NoteChunk]] = {}
    all_chunks: list[NoteChunk] = []
    for document in documents:
        chunks = chunk_document(document)
        _validate_chunks(document.source, chunks, notes_root)
        chunks_by_source[document.source] = chunks
        all_chunks.extend(chunks)

    if all_chunks:
        model = load_embedding_model()
        embedded_chunks = embed_chunks(all_chunks, model)
        _validate_embeddings(all_chunks, embedded_chunks, notes_root)
    else:
        embedded_chunks = []

    embedded_by_source: dict[str, list[EmbeddedChunk]] = {
        source: [] for source in chunks_by_source
    }
    for embedded_chunk in embedded_chunks:
        embedded_by_source[embedded_chunk.chunk.source].append(embedded_chunk)

    store = VectorStore()
    existing_sources = store.list_sources()
    current_sources = set(chunks_by_source)
    stale_sources = sorted(
        source
        for source in existing_sources - current_sources
        if _is_managed_source(source, notes_root)
    )

    for source in sorted(current_sources):
        store.reconcile_source(source, embedded_by_source[source])

    for source in stale_sources:
        store.delete_source(source)

    return IndexSummary(
        notes_found=len(documents),
        chunks_indexed=len(embedded_chunks),
        sources_reconciled=len(current_sources),
        sources_removed=len(stale_sources),
    )


def _canonicalize_notes(
    notes: Sequence[NoteDocument],
    notes_root: Path,
) -> list[NoteDocument]:
    documents: list[NoteDocument] = []
    seen_sources: set[str] = set()

    for note in notes:
        resolved_source = Path(note.source).resolve(strict=True)
        if not resolved_source.is_relative_to(notes_root):
            raise ValueError(
                f"Note resolves outside the configured notes directory: "
                f"{note.source}"
            )
        source = _project_relative_source(resolved_source)
        if not _is_managed_source(source, notes_root):
            raise ValueError(f"Invalid managed note source path: {source}")
        if source in seen_sources:
            raise ValueError(
                f"Multiple note paths resolve to the same source: {source}"
            )
        seen_sources.add(source)
        documents.append(NoteDocument(source=source, content=note.content))

    return documents


def _project_relative_source(path: Path) -> str:
    return PurePosixPath(os.path.relpath(path, PROJECT_ROOT)).as_posix()


def _is_managed_source(source: str, notes_root: Path) -> bool:
    if not source:
        return False

    source_path = PurePosixPath(source)
    windows_path = PureWindowsPath(source)
    if (
        source_path.is_absolute()
        or windows_path.drive
        or source_path.as_posix() != source
    ):
        return False

    try:
        candidate = (PROJECT_ROOT / Path(*source_path.parts)).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return (
        candidate != notes_root
        and candidate.is_relative_to(notes_root)
        and _project_relative_source(candidate) == source
    )


def _validate_chunks(
    source: str,
    chunks: Sequence[NoteChunk],
    notes_root: Path,
) -> None:
    chunk_indexes: set[int] = set()
    for chunk in chunks:
        if chunk.source != source or not _is_managed_source(chunk.source, notes_root):
            raise ValueError(f"Chunk has an invalid managed source: {chunk.source}")
        if chunk.chunk_index in chunk_indexes:
            raise ValueError(
                f"Duplicate chunk index {chunk.chunk_index} for source {source}"
            )
        chunk_indexes.add(chunk.chunk_index)


def _validate_embeddings(
    chunks: Sequence[NoteChunk],
    embedded_chunks: Sequence[EmbeddedChunk],
    notes_root: Path,
) -> None:
    if len(embedded_chunks) != len(chunks):
        raise ValueError(
            f"Expected {len(chunks)} embeddings but received {len(embedded_chunks)}"
        )

    dimensions: set[int] = set()
    for chunk, embedded_chunk in zip(chunks, embedded_chunks):
        if embedded_chunk.chunk != chunk:
            raise ValueError("Embedded chunks do not match the prepared note chunks")
        if not _is_managed_source(embedded_chunk.chunk.source, notes_root):
            raise ValueError(
                f"Embedding has an invalid managed source: "
                f"{embedded_chunk.chunk.source}"
            )
        dimensions.add(len(embedded_chunk.embedding))

    if len(dimensions) > 1:
        raise ValueError("All note embeddings must have the same size")
