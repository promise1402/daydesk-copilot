import tempfile
import unittest
from pathlib import Path

import numpy as np

from daydesk.schemas import EmbeddedChunk, NoteChunk, RetrievedChunk
from daydesk.vector_store import VectorStore


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.index_path = Path(temporary_directory.name) / "index"
        self.store = VectorStore(self.index_path, collection_name="test_chunks")

    @staticmethod
    def make_chunk(
        text: str,
        source: str,
        chunk_index: int,
        embedding: list[float],
        metadata: dict[str, object] | None = None,
    ) -> EmbeddedChunk:
        return EmbeddedChunk(
            chunk=NoteChunk(
                text=text,
                source=source,
                chunk_index=chunk_index,
                metadata=metadata or {},
            ),
            embedding=embedding,
        )

    def test_creates_collection_and_empty_search_returns_no_results(self) -> None:
        results = self.store.search([1.0, 0.0])

        self.assertEqual(results, [])

    def test_empty_upsert_is_a_no_op(self) -> None:
        self.store.upsert_chunks([])

        self.assertEqual(self.store.search([1.0, 0.0]), [])

    def test_upsert_and_search_preserve_chunk_fields_and_similarity(self) -> None:
        first = self.make_chunk(
            "First note",
            "notes/first.md",
            2,
            [1.0, 0.0],
            {"topic": "work", "priority": 2, "pinned": True},
        )
        second = self.make_chunk("Second note", "notes/second.md", 4, [0.0, 1.0])

        self.store.upsert_chunks([first, second])
        results = self.store.search([1.0, 0.0], top_k=2)

        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], RetrievedChunk)
        self.assertEqual(results[0].text, "First note")
        self.assertEqual(results[0].source, "notes/first.md")
        self.assertEqual(results[0].chunk_index, 2)
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertGreater(results[0].score, results[1].score)

        stored = self.store._collection.get(
            ids=["notes/first.md::2"],
            include=["metadatas"],
        )
        self.assertEqual(
            stored["metadatas"][0],
            {
                "source": "notes/first.md",
                "chunk_index": 2,
                "topic": "work",
                "priority": 2,
                "pinned": True,
            },
        )

    def test_search_accepts_a_model_style_numpy_embedding(self) -> None:
        chunk = self.make_chunk("Note", "notes/numpy.md", 0, [1.0, 0.0])
        self.store.upsert_chunks([chunk])

        results = self.store.search(np.array([1.0, 0.0], dtype=np.float32))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Note")

    def test_upsert_updates_an_existing_source_and_index(self) -> None:
        original = self.make_chunk("Old text", "notes/same.md", 0, [1.0, 0.0])
        updated = self.make_chunk("Updated text", "notes/same.md", 0, [0.0, 1.0])

        self.store.upsert_chunks([original])
        self.store.upsert_chunks([updated])

        results = self.store.search([0.0, 1.0], top_k=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Updated text")
        self.assertEqual(results[0].source, "notes/same.md")
        self.assertEqual(results[0].chunk_index, 0)

    def test_persists_chunks_after_reopening_store(self) -> None:
        chunk = self.make_chunk("Persistent note", "notes/persistent.md", 1, [1.0, 0.0])
        self.store.upsert_chunks([chunk])

        reopened_store = VectorStore(self.index_path, collection_name="test_chunks")
        results = reopened_store.search([1.0, 0.0])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "Persistent note")

    def test_rejects_unsupported_custom_metadata(self) -> None:
        chunk = self.make_chunk(
            "Note",
            "notes/metadata.md",
            0,
            [1.0, 0.0],
            {"details": {"nested": "value"}},
        )

        with self.assertRaisesRegex(ValueError, "must be a string, integer"):
            self.store.upsert_chunks([chunk])

    def test_rejects_reserved_custom_metadata(self) -> None:
        chunk = self.make_chunk(
            "Note",
            "notes/metadata.md",
            0,
            [1.0, 0.0],
            {"source": "overridden.md"},
        )

        with self.assertRaisesRegex(ValueError, "key 'source' is reserved"):
            self.store.upsert_chunks([chunk])

    def test_rejects_non_finite_custom_metadata(self) -> None:
        chunk = self.make_chunk(
            "Note",
            "notes/metadata.md",
            0,
            [1.0, 0.0],
            {"weight": float("inf")},
        )

        with self.assertRaisesRegex(ValueError, "must be finite"):
            self.store.upsert_chunks([chunk])

    def test_rejects_invalid_query_vectors_and_top_k(self) -> None:
        for query_embedding in ([], [float("nan")], [True]):
            with self.subTest(query_embedding=query_embedding):
                with self.assertRaises(ValueError):
                    self.store.search(query_embedding)

        for top_k in (0, -1):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "top_k must be a positive integer"):
                    self.store.search([1.0, 0.0], top_k=top_k)

    def test_rejects_invalid_chunk_vectors(self) -> None:
        chunk = NoteChunk(text="Bad vector", source="notes/bad.md", chunk_index=0)
        invalid = EmbeddedChunk.model_construct(chunk=chunk, embedding=[])

        with self.assertRaisesRegex(ValueError, "chunk embedding must not be empty"):
            self.store.upsert_chunks([invalid])

    def test_rejects_mixed_embedding_dimensions_in_one_upsert(self) -> None:
        chunks = [
            self.make_chunk("One", "notes/one.md", 0, [1.0, 0.0]),
            self.make_chunk("Two", "notes/two.md", 0, [1.0, 0.0, 0.0]),
        ]

        with self.assertRaisesRegex(ValueError, "same size"):
            self.store.upsert_chunks(chunks)


if __name__ == "__main__":
    unittest.main()
