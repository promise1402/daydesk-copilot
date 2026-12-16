from daydesk.schemas import NoteChunk, NoteDocument


def chunk_document(
    document: NoteDocument,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[NoteChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    content = document.content
    if not content:
        return []

    chunks: list[NoteChunk] = []
    start = 0
    while start < len(content):
        end = min(start + chunk_size, len(content))
        chunks.append(
            NoteChunk(
                source=document.source,
                text=content[start:end],
                chunk_index=len(chunks),
            )
        )
        if end == len(content):
            break
        start = end - overlap

    return chunks
