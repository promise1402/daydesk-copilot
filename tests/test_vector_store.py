import os
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import daydesk.vector_store as vector_store_module
from daydesk.config import PROJECT_ROOT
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

    def make_source_chunks(
        self,
        source: str,
        count: int,
        text_prefix: str = "Chunk",
    ) -> list[EmbeddedChunk]:
        return [
            self.make_chunk(
                f"{text_prefix} {index}",
                source,
                index,
                [1.0, 0.0],
            )
            for index in range(count)
        ]

    def ids_for_source(self, source: str) -> set[str]:
        matches = self.store._collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        return set(matches["ids"])

    def records_for_source(
        self,
        source: str,
    ) -> dict[str, tuple[str | None, dict[str, object] | None]]:
        matches = self.store._collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )
        return {
            record_id: (document, metadata)
            for record_id, document, metadata in zip(
                matches["ids"],
                matches["documents"],
                matches["metadatas"],
            )
        }

    def test_relative_paths_resolve_from_project_root_outside_project_cwd(self) -> None:
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as working_directory:
            try:
                os.chdir(working_directory)
                client = Mock()
                with (
                    patch.object(
                        vector_store_module,
                        "VECTOR_STORE_PATH",
                        "data/index/",
                    ),
                    patch.object(
                        vector_store_module.chromadb,
                        "PersistentClient",
                        return_value=client,
                    ) as client_factory,
                ):
                    store = VectorStore()
            finally:
                os.chdir(original_directory)

        expected_path = (PROJECT_ROOT / "data" / "index").resolve()
        self.assertEqual(store.path, expected_path)
        client_factory.assert_called_once_with(path=str(expected_path))

    def test_explicit_absolute_vector_store_path_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            absolute_path = Path(directory) / "index"
            client = Mock()
            with patch.object(
                vector_store_module.chromadb,
                "PersistentClient",
                return_value=client,
            ) as client_factory:
                store = VectorStore(path=absolute_path)

        self.assertEqual(store.path, absolute_path.resolve())
        client_factory.assert_called_once_with(path=str(absolute_path.resolve()))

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

    def test_lists_distinct_sources(self) -> None:
        self.store.upsert_chunks(
            [
                *self.make_source_chunks("notes/first.md", 2),
                *self.make_source_chunks("notes/second.md", 2),
            ]
        )

        self.assertEqual(
            self.store.list_sources(),
            {"notes/first.md", "notes/second.md"},
        )

    def test_lists_sources_from_empty_collection(self) -> None:
        self.assertEqual(self.store.list_sources(), set())

    def test_deletes_one_source(self) -> None:
        self.store.upsert_chunks(
            [
                *self.make_source_chunks("notes/delete.md", 3),
                *self.make_source_chunks("notes/keep.md", 2),
            ]
        )

        self.store.delete_source("notes/delete.md")

        self.assertEqual(self.ids_for_source("notes/delete.md"), set())
        self.assertEqual(
            self.ids_for_source("notes/keep.md"),
            {
                "notes/keep.md::0",
                "notes/keep.md::1",
            },
        )

    def test_deleting_source_that_does_not_exist_is_safe(self) -> None:
        self.store.upsert_chunks(self.make_source_chunks("notes/keep.md", 1))

        self.store.delete_source("notes/missing.md")

        self.assertEqual(
            self.ids_for_source("notes/keep.md"),
            {"notes/keep.md::0"},
        )

    def test_repeated_reconciliation_has_no_duplicates(self) -> None:
        chunks = self.make_source_chunks("notes/repeated.md", 10)
        self.store.reconcile_source("notes/repeated.md", chunks)
        self.store.reconcile_source("notes/repeated.md", chunks)

        self.assertEqual(
            len(self.ids_for_source("notes/repeated.md")),
            10,
        )

    def test_reconcile_shortens_note_and_deletes_stale_chunks(self) -> None:
        original = self.make_source_chunks("notes/short.md", 10, "Original")
        shortened = self.make_source_chunks("notes/short.md", 6, "Current")
        self.store.upsert_chunks(original)

        self.store.reconcile_source("notes/short.md", shortened)

        records = self.records_for_source("notes/short.md")
        expected_ids = {f"notes/short.md::{index}" for index in range(6)}
        self.assertEqual(set(records), expected_ids)
        self.assertEqual(len(records), 6)
        self.assertEqual(
            {record_id: document for record_id, (document, _) in records.items()},
            {
                f"notes/short.md::{index}": f"Current {index}"
                for index in range(6)
            },
        )
        self.assertFalse(
            any(f"notes/short.md::{index}" in records for index in range(6, 10))
        )

    def test_reconcile_extends_note_and_preserves_existing_ids(self) -> None:
        original = self.make_source_chunks("notes/long.md", 6, "Original")
        extended = self.make_source_chunks("notes/long.md", 10, "Current")
        self.store.upsert_chunks(original)

        self.store.reconcile_source("notes/long.md", extended)

        records = self.records_for_source("notes/long.md")
        expected_ids = {f"notes/long.md::{index}" for index in range(10)}
        self.assertEqual(set(records), expected_ids)
        self.assertEqual(len(records), 10)
        self.assertEqual(
            {record_id: document for record_id, (document, _) in records.items()},
            {
                f"notes/long.md::{index}": f"Current {index}"
                for index in range(10)
            },
        )
        self.assertTrue(
            all(f"notes/long.md::{index}" in records for index in range(6, 10))
        )

    def test_reconcile_empty_chunk_list_removes_source(self) -> None:
        self.store.upsert_chunks(
            [
                *self.make_source_chunks("notes/empty.md", 4),
                self.make_chunk(
                    "Keep document 0",
                    "notes/keep.md",
                    0,
                    [0.0, 1.0],
                    {"category": "protected"},
                ),
                self.make_chunk(
                    "Keep document 1",
                    "notes/keep.md",
                    1,
                    [0.0, 1.0],
                    {"category": "protected"},
                ),
            ]
        )
        unrelated_before = self.records_for_source("notes/keep.md")

        self.store.reconcile_source("notes/empty.md", [])

        self.assertEqual(self.ids_for_source("notes/empty.md"), set())
        self.assertEqual(
            self.records_for_source("notes/keep.md"),
            unrelated_before,
        )

    def test_reconcile_rejects_chunks_from_another_source(self) -> None:
        chunks = self.make_source_chunks("notes/other.md", 2)

        with self.assertRaisesRegex(ValueError, "belong to source"):
            self.store.reconcile_source("notes/target.md", chunks)

        self.assertEqual(self.ids_for_source("notes/target.md"), set())

    def test_reconcile_preserves_unrelated_sources(self) -> None:
        self.store.upsert_chunks(
            [
                *self.make_source_chunks("notes/change.md", 4),
                *self.make_source_chunks("notes/keep.md", 3),
            ]
        )

        self.store.reconcile_source(
            "notes/change.md",
            self.make_source_chunks("notes/change.md", 2),
        )

        self.assertEqual(
            self.ids_for_source("notes/change.md"),
            {"notes/change.md::0", "notes/change.md::1"},
        )
        self.assertEqual(
            self.ids_for_source("notes/keep.md"),
            {
                "notes/keep.md::0",
                "notes/keep.md::1",
                "notes/keep.md::2",
            },
        )

    def test_deleted_chunks_are_not_returned_by_search(self) -> None:
        self.store.upsert_chunks(self.make_source_chunks("notes/short.md", 10))
        self.store.reconcile_source(
            "notes/short.md",
            self.make_source_chunks("notes/short.md", 6),
        )

        results = self.store.search([1.0, 0.0], top_k=20)

        self.assertEqual(len(results), 6)
        self.assertTrue(
            all(result.source == "notes/short.md" for result in results)
        )

    def test_failed_upsert_does_not_delete_stale_chunks(self) -> None:
        self.store.upsert_chunks(self.make_source_chunks("notes/source.md", 10))
        original_ids = self.ids_for_source("notes/source.md")
        upsert_error = RuntimeError("upsert failed before writing")

        with (
            patch.object(
                self.store,
                "upsert_chunks",
                side_effect=upsert_error,
            ),
            patch.object(self.store._collection, "delete") as delete,
            self.assertRaises(RuntimeError) as caught,
        ):
            self.store.reconcile_source(
                "notes/source.md",
                self.make_source_chunks("notes/source.md", 6),
            )

        self.assertIs(caught.exception, upsert_error)
        delete.assert_not_called()
        self.assertEqual(self.ids_for_source("notes/source.md"), original_ids)

    def test_partial_upsert_exception_does_not_attempt_stale_deletion(self) -> None:
        self.store.upsert_chunks(self.make_source_chunks("notes/source.md", 10))
        partial_error = RuntimeError("partial upsert failed")

        def partial_upsert(_chunks: Sequence[EmbeddedChunk]) -> None:
            self.store._collection.upsert(
                ids=["notes/source.md::0"],
                embeddings=[[1.0, 0.0]],
                documents=["Partially written chunk"],
                metadatas=[
                    {
                        "source": "notes/source.md",
                        "chunk_index": 0,
                    }
                ],
            )
            raise partial_error

        with (
            patch.object(
                self.store,
                "upsert_chunks",
                side_effect=partial_upsert,
            ),
            patch.object(self.store._collection, "delete") as delete,
            self.assertRaises(RuntimeError) as caught,
        ):
            self.store.reconcile_source(
                "notes/source.md",
                self.make_source_chunks("notes/source.md", 6),
            )

        self.assertIs(caught.exception, partial_error)
        delete.assert_not_called()
        records = self.records_for_source("notes/source.md")
        self.assertEqual(len(records), 10)
        self.assertEqual(
            records["notes/source.md::0"][0],
            "Partially written chunk",
        )
        self.assertIn("notes/source.md::9", records)

    def test_stale_deletion_failure_preserves_error(self) -> None:
        self.store.upsert_chunks(self.make_source_chunks("notes/source.md", 10))
        deletion_error = RuntimeError("stale deletion failed")

        with (
            patch.object(
                self.store._collection,
                "delete",
                side_effect=deletion_error,
            ),
            self.assertRaises(RuntimeError) as caught,
        ):
            self.store.reconcile_source(
                "notes/source.md",
                self.make_source_chunks("notes/source.md", 6),
            )

        self.assertIs(caught.exception, deletion_error)

    def test_validate_delete_source_rejects_empty_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.store.delete_source(" \t ")

    def test_existing_upsert_chunks_behavior_remains_compatible(self) -> None:
        chunks = self.make_source_chunks("notes/compatible.md", 2)

        self.store.upsert_chunks(chunks)

        self.assertEqual(
            self.ids_for_source("notes/compatible.md"),
            {
                "notes/compatible.md::0",
                "notes/compatible.md::1",
            },
        )


if __name__ == "__main__":
    unittest.main()
