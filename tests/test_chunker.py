import unittest

from pydantic import ValidationError

from daydesk.chunker import chunk_document
from daydesk.schemas import NoteChunk, NoteDocument


class ChunkDocumentTests(unittest.TestCase):
    def test_short_note_produces_one_chunk(self) -> None:
        content = "  A short note.  "
        document = NoteDocument(source="notes/short.md", content=content)

        chunks = chunk_document(document, chunk_size=50, overlap=5)

        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], NoteChunk)
        self.assertEqual(chunks[0].text, content)

    def test_long_note_produces_multiple_chunks_with_sequential_indexes(self) -> None:
        document = NoteDocument(
            source=" notes/long.txt ",
            content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        )

        chunks = chunk_document(document, chunk_size=10, overlap=3)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 10 for chunk in chunks))
        self.assertEqual([chunk.chunk_index for chunk in chunks], [0, 1, 2, 3])
        self.assertTrue(all(chunk.source == document.source for chunk in chunks))

    def test_overlap_is_preserved_between_chunks(self) -> None:
        document = NoteDocument(source="notes/overlap.md", content="0123456789abcdef")
        overlap = 4

        chunks = chunk_document(document, chunk_size=8, overlap=overlap)

        for previous, following in zip(chunks, chunks[1:]):
            self.assertEqual(previous.text[-overlap:], following.text[:overlap])

    def test_exact_chunk_size_boundary_produces_one_chunk(self) -> None:
        content = "12345678"
        document = NoteDocument(source="boundary.md", content=content)

        chunks = chunk_document(document, chunk_size=len(content), overlap=2)

        self.assertEqual([chunk.text for chunk in chunks], [content])

    def test_empty_content_produces_no_chunks(self) -> None:
        document = NoteDocument(source="empty.md", content="")

        self.assertEqual(chunk_document(document), [])

    def test_whitespace_only_content_is_preserved(self) -> None:
        content = " \t\n \t"
        document = NoteDocument(source="whitespace.md", content=content)

        chunks = chunk_document(document)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, content)

    def test_note_chunk_rejects_empty_text(self) -> None:
        with self.assertRaises(ValidationError):
            NoteChunk(text="", source="notes/note.md", chunk_index=0)

    def test_note_chunk_rejects_empty_source(self) -> None:
        with self.assertRaises(ValidationError):
            NoteChunk(text="note text", source="", chunk_index=0)

    def test_note_chunk_preserves_whitespace_only_text_and_source(self) -> None:
        text = " \t\n "
        source = "\t  "

        chunk = NoteChunk(text=text, source=source, chunk_index=0)

        self.assertEqual(chunk.text, text)
        self.assertEqual(chunk.source, source)

    def test_zero_chunk_size_is_invalid(self) -> None:
        document = NoteDocument(source="note.md", content="content")

        with self.assertRaisesRegex(ValueError, "chunk_size must be greater than zero"):
            chunk_document(document, chunk_size=0)

    def test_negative_overlap_is_invalid(self) -> None:
        document = NoteDocument(source="note.md", content="content")

        with self.assertRaisesRegex(ValueError, "overlap must be non-negative"):
            chunk_document(document, overlap=-1)

    def test_overlap_must_be_less_than_chunk_size(self) -> None:
        document = NoteDocument(source="note.md", content="content")

        for overlap in (4, 5):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(
                    ValueError,
                    "overlap must be smaller than chunk_size",
                ):
                    chunk_document(document, chunk_size=4, overlap=overlap)

    def test_unicode_text_is_chunked_by_characters(self) -> None:
        content = "Aé🌿中🙂B"
        document = NoteDocument(source="notes/unicode.md", content=content)

        chunks = chunk_document(document, chunk_size=3, overlap=1)

        self.assertEqual([chunk.text for chunk in chunks], ["Aé🌿", "🌿中🙂", "🙂B"])
        self.assertTrue(all(len(chunk.text) <= 3 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
