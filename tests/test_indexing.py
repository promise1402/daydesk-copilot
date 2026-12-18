import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import daydesk.config as config
import daydesk.indexing as indexing
from daydesk.config import PROJECT_ROOT
from daydesk.schemas import EmbeddedChunk, NoteChunk, NoteDocument
from daydesk.vector_store import VectorStore


class IndexNotesTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name).resolve()
        self.notes_dir = self.root / "notes"
        self.notes_dir.mkdir()
        self.store = VectorStore(self.root / "index", collection_name="indexing_test")

        model = Mock()
        model.encode.side_effect = lambda texts, **_kwargs: [
            [1.0, 0.0] for _ in texts
        ]
        self.model = model

        self.store_factory = patch.object(
            indexing,
            "VectorStore",
            return_value=self.store,
        )
        self.store_factory_mock = self.store_factory.start()
        self.addCleanup(self.store_factory.stop)

        self.model_loader = patch.object(
            indexing,
            "load_embedding_model",
            return_value=self.model,
        )
        self.model_loader_mock = self.model_loader.start()
        self.addCleanup(self.model_loader.stop)

    def source_for(self, path: Path) -> str:
        return Path(os.path.relpath(path.resolve(), PROJECT_ROOT)).as_posix()

    def make_embedded_chunk(
        self,
        source: str,
        text: str,
        *,
        chunk_index: int = 0,
        metadata: dict[str, object] | None = None,
    ) -> EmbeddedChunk:
        return EmbeddedChunk(
            chunk=NoteChunk(
                text=text,
                source=source,
                chunk_index=chunk_index,
                metadata=metadata or {},
            ),
            embedding=[1.0, 0.0],
        )

    def records_for(self, source: str) -> dict[str, tuple[str, dict[str, object]]]:
        return self.records_for_store(source, self.store)

    @staticmethod
    def records_for_store(
        source: str,
        store: VectorStore,
    ) -> dict[str, tuple[str, dict[str, object]]]:
        matches = store._collection.get(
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

    @staticmethod
    def all_records(store: VectorStore) -> dict[str, tuple[str, dict[str, object]]]:
        matches = store._collection.get(include=["documents", "metadatas"])
        return {
            record_id: (document, metadata)
            for record_id, document, metadata in zip(
                matches["ids"],
                matches["documents"],
                matches["metadatas"],
            )
        }

    def reopen_store(self) -> VectorStore:
        return VectorStore(self.root / "index", collection_name="indexing_test")

    def test_relative_and_absolute_paths_reconcile_to_one_source(self) -> None:
        note_path = self.notes_dir / "example.md"
        note_path.write_text("First text.", encoding="utf-8")
        relative_notes_dir = os.path.relpath(self.notes_dir, PROJECT_ROOT)
        original_directory = Path.cwd()

        with tempfile.TemporaryDirectory() as working_directory:
            try:
                os.chdir(working_directory)
                with patch.object(config, "NOTES_DIR", relative_notes_dir):
                    first_result = indexing.index_notes()
            finally:
                os.chdir(original_directory)

        note_path.write_text("Updated text.", encoding="utf-8")
        second_result = indexing.index_notes(self.notes_dir)
        source = self.source_for(note_path)

        self.assertEqual(first_result.sources_reconciled, 1)
        self.assertEqual(second_result.sources_reconciled, 1)
        self.assertEqual(self.store.list_sources(), {source})
        records = self.records_for(source)
        self.assertEqual(set(records), {f"{source}::0"})
        self.assertEqual(records[f"{source}::0"][0], "Updated text.")
        self.assertEqual(self.model_loader_mock.call_count, 2)

    def test_no_notes_and_empty_store_do_not_open_store_or_load_model(self) -> None:
        result = indexing.index_notes(self.notes_dir)

        self.assertEqual(result.notes_found, 0)
        self.assertEqual(result.chunks_indexed, 0)
        self.assertEqual(result.sources_reconciled, 0)
        self.assertEqual(result.sources_removed, 0)
        self.store_factory_mock.assert_not_called()
        self.model_loader_mock.assert_not_called()

    def test_empty_inventory_requires_opt_in_and_only_prunes_managed_sources(
        self,
    ) -> None:
        managed_file = self.notes_dir / "removed.md"
        managed_source = self.source_for(managed_file)
        external_source = self.source_for(self.root / "outside.md")
        legacy_source = str(self.notes_dir / "legacy.md")
        unknown_source = "other/unknown.md"
        initial_chunks = [
            self.make_embedded_chunk(managed_source, "Managed old note"),
            self.make_embedded_chunk(external_source, "External note"),
            self.make_embedded_chunk(legacy_source, "Legacy absolute source"),
            self.make_embedded_chunk(unknown_source, "Unknown note"),
        ]
        self.store.upsert_chunks(initial_chunks)
        external_before = self.records_for(external_source)
        legacy_before = self.records_for(legacy_source)
        unknown_before = self.records_for(unknown_source)

        no_op_result = indexing.index_notes(self.notes_dir, prune_empty=False)

        self.assertEqual(no_op_result.sources_removed, 0)
        self.store_factory_mock.assert_not_called()
        self.assertEqual(
            self.records_for(managed_source),
            {
                f"{managed_source}::0": (
                    "Managed old note",
                    {"source": managed_source, "chunk_index": 0},
                ),
            },
        )

        self.store_factory_mock.reset_mock()
        pruned_result = indexing.index_notes(self.notes_dir, prune_empty=True)

        self.assertEqual(pruned_result.sources_removed, 1)
        self.assertEqual(self.records_for(managed_source), {})
        self.assertEqual(self.records_for(external_source), external_before)
        self.assertEqual(self.records_for(legacy_source), legacy_before)
        self.assertEqual(self.records_for(unknown_source), unknown_before)
        self.model_loader_mock.assert_not_called()

    def test_invalid_notes_dir_configuration_preserves_persisted_records(self) -> None:
        source = self.source_for(self.notes_dir / "existing.md")
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(
                    source,
                    "Persisted note",
                    metadata={"owner": "existing"},
                )
            ]
        )
        records_before = self.all_records(self.store)

        for invalid_notes_dir in ("", "   "):
            with self.subTest(notes_dir=repr(invalid_notes_dir)):
                with (
                    patch.object(config, "NOTES_DIR", invalid_notes_dir),
                    self.assertRaisesRegex(ValueError, "NOTES_DIR"),
                ):
                    indexing.index_notes()

                reopened = self.reopen_store()
                self.assertEqual(self.all_records(reopened), records_before)

        self.store_factory_mock.assert_not_called()

    def test_invalid_prune_empty_values_do_not_delete_records(self) -> None:
        source = self.source_for(self.notes_dir / "existing.md")
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(
                    source,
                    "Persisted note",
                    metadata={"owner": "existing"},
                )
            ]
        )
        records_before = self.all_records(self.store)

        for invalid_value in ("false", "true", 1, None):
            with self.subTest(prune_empty=invalid_value):
                with self.assertRaisesRegex(TypeError, "prune_empty must be a bool"):
                    indexing.index_notes(
                        self.notes_dir,
                        prune_empty=invalid_value,
                    )

                reopened = self.reopen_store()
                self.assertEqual(self.all_records(reopened), records_before)

        self.store_factory_mock.assert_not_called()

    def test_empty_supported_document_removes_only_its_chunks(self) -> None:
        empty_note = self.notes_dir / "empty.md"
        empty_note.write_text("", encoding="utf-8")
        managed_source = self.source_for(empty_note)
        external_source = self.source_for(self.root / "outside.md")
        unknown_source = "legacy/unknown.md"
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(managed_source, "Previously indexed"),
                self.make_embedded_chunk(external_source, "Keep external"),
                self.make_embedded_chunk(
                    unknown_source,
                    "Keep unknown",
                    metadata={"owner": "other"},
                ),
            ]
        )
        external_before = self.records_for(external_source)
        unknown_before = self.records_for(unknown_source)

        result = indexing.index_notes(self.notes_dir)

        self.assertEqual(result.notes_found, 1)
        self.assertEqual(result.chunks_indexed, 0)
        self.assertEqual(self.records_for(managed_source), {})
        self.assertEqual(self.records_for(external_source), external_before)
        self.assertEqual(self.records_for(unknown_source), unknown_before)
        self.model_loader_mock.assert_not_called()

    def test_unresolvable_legacy_source_is_preserved(self) -> None:
        note_path = self.notes_dir / "current.md"
        note_path.write_text("Current note.", encoding="utf-8")
        source = self.source_for(note_path)
        malformed_source = f"{source}\x00invalid"

        with (
            patch.object(
                self.store,
                "list_sources",
                return_value={malformed_source},
            ),
            patch.object(self.store, "delete_source") as delete_source,
        ):
            result = indexing.index_notes(self.notes_dir)

        self.assertEqual(result.sources_removed, 0)
        delete_source.assert_not_called()
        self.assertEqual(self.records_for(source)[f"{source}::0"][0], "Current note.")

    def test_windows_absolute_legacy_source_is_not_managed(self) -> None:
        self.assertFalse(
            indexing._is_managed_source("C:/Users/Example/note.md", PROJECT_ROOT)
        )
        self.assertFalse(
            indexing._is_managed_source(r"C:\Users\Example\note.md", PROJECT_ROOT)
        )

    def test_reconciles_current_note_and_removes_only_deleted_managed_note(
        self,
    ) -> None:
        current_note = self.notes_dir / "current.md"
        current_note.write_text("Current note.", encoding="utf-8")
        deleted_source = self.source_for(self.notes_dir / "deleted.md")
        external_source = self.source_for(self.root / "outside.md")
        legacy_source = str(self.notes_dir / "legacy.md")
        unknown_source = "legacy/unknown.md"
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(
                    self.source_for(current_note),
                    "Old current text",
                    metadata={"kind": "note"},
                ),
                self.make_embedded_chunk(deleted_source, "Deleted managed note"),
                self.make_embedded_chunk(external_source, "External note"),
                self.make_embedded_chunk(legacy_source, "Legacy source"),
                self.make_embedded_chunk(unknown_source, "Unknown source"),
            ]
        )
        external_before = self.records_for(external_source)
        legacy_before = self.records_for(legacy_source)
        unknown_before = self.records_for(unknown_source)

        result = indexing.index_notes(self.notes_dir)

        current_source = self.source_for(current_note)
        self.assertEqual(result.sources_reconciled, 1)
        self.assertEqual(result.sources_removed, 1)
        self.assertEqual(
            self.records_for(current_source)[f"{current_source}::0"][0],
            "Current note.",
        )
        self.assertEqual(self.records_for(deleted_source), {})
        self.assertEqual(self.records_for(external_source), external_before)
        self.assertEqual(self.records_for(legacy_source), legacy_before)
        self.assertEqual(self.records_for(unknown_source), unknown_before)

    def test_rejects_note_symlink_outside_directory_before_opening_store(self) -> None:
        with tempfile.TemporaryDirectory() as external_directory:
            external_note = Path(external_directory) / "outside.md"
            external_note.write_text("Outside.", encoding="utf-8")
            try:
                (self.notes_dir / "linked.md").symlink_to(external_note)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"Symlinks are unavailable: {error}")

            with self.assertRaisesRegex(ValueError, "outside the notes directory"):
                indexing.index_notes(self.notes_dir)

        self.store_factory_mock.assert_not_called()
        self.model_loader_mock.assert_not_called()

    def test_preparation_failures_do_not_open_or_mutate_vector_store(self) -> None:
        note_path = self.notes_dir / "prepared.md"
        note_path.write_text("Prepared note.", encoding="utf-8")
        source = self.source_for(note_path)
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(
                    source,
                    "Existing persisted note",
                    metadata={"revision": "before"},
                )
            ]
        )
        records_before = self.all_records(self.store)

        def assert_existing_records_unchanged() -> None:
            reopened = self.reopen_store()
            self.assertEqual(self.all_records(reopened), records_before)

        note = NoteDocument(source=str(note_path), content="Prepared note.")

        load_error = OSError("note read failed")
        with (
            patch.object(indexing, "load_notes", side_effect=load_error),
            self.assertRaisesRegex(OSError, "note read failed"),
        ):
            indexing.index_notes(self.notes_dir)
        self.store_factory_mock.assert_not_called()
        assert_existing_records_unchanged()

        chunk_error = ValueError("chunking failed")
        with (
            patch.object(indexing, "load_notes", return_value=[note]),
            patch.object(indexing, "chunk_document", side_effect=chunk_error),
            self.assertRaisesRegex(ValueError, "chunking failed"),
        ):
            indexing.index_notes(self.notes_dir)
        self.store_factory_mock.assert_not_called()
        self.model_loader_mock.assert_not_called()
        assert_existing_records_unchanged()

        model_error = RuntimeError("model loading failed")
        with (
            patch.object(indexing, "load_notes", return_value=[note]),
            patch.object(indexing, "load_embedding_model", side_effect=model_error),
            self.assertRaisesRegex(RuntimeError, "model loading failed"),
        ):
            indexing.index_notes(self.notes_dir)
        self.store_factory_mock.assert_not_called()
        assert_existing_records_unchanged()

        embed_error = RuntimeError("embedding failed")
        with (
            patch.object(indexing, "load_notes", return_value=[note]),
            patch.object(indexing, "embed_chunks", side_effect=embed_error),
            self.assertRaisesRegex(RuntimeError, "embedding failed"),
        ):
            indexing.index_notes(self.notes_dir)
        self.store_factory_mock.assert_not_called()
        assert_existing_records_unchanged()

    def test_inconsistent_embedding_dimensions_fail_before_store_open(self) -> None:
        first = self.notes_dir / "first.md"
        second = self.notes_dir / "second.md"
        first.write_text("First.", encoding="utf-8")
        second.write_text("Second.", encoding="utf-8")
        chunks = [
            NoteChunk(
                text="First.",
                source=self.source_for(first),
                chunk_index=0,
            ),
            NoteChunk(
                text="Second.",
                source=self.source_for(second),
                chunk_index=0,
            ),
        ]
        embedded = [
            EmbeddedChunk(chunk=chunks[0], embedding=[1.0, 0.0]),
            EmbeddedChunk(chunk=chunks[1], embedding=[1.0, 0.0, 0.0]),
        ]
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(
                    chunks[0].source,
                    "Existing first",
                    metadata={"revision": "before"},
                ),
                self.make_embedded_chunk(
                    chunks[1].source,
                    "Existing second",
                    metadata={"revision": "before"},
                ),
            ]
        )
        records_before = self.all_records(self.store)

        with (
            patch.object(indexing, "embed_chunks", return_value=embedded),
            self.assertRaisesRegex(ValueError, "same size"),
        ):
            indexing.index_notes(self.notes_dir)

        self.store_factory_mock.assert_not_called()
        reopened = self.reopen_store()
        self.assertEqual(self.all_records(reopened), records_before)

    def test_persistent_failure_propagates_without_rolling_back_prior_source(
        self,
    ) -> None:
        first_note = self.notes_dir / "a-first.md"
        second_note = self.notes_dir / "b-second.md"
        stale_source = self.source_for(self.notes_dir / "c-stale.md")
        first_note.write_text("Updated first.", encoding="utf-8")
        second_note.write_text("Updated second.", encoding="utf-8")
        first_source = self.source_for(first_note)
        second_source = self.source_for(second_note)
        self.store.upsert_chunks(
            [
                self.make_embedded_chunk(
                    first_source,
                    "Old first.",
                    metadata={"revision": "before"},
                ),
                self.make_embedded_chunk(
                    second_source,
                    "Old second.",
                    metadata={"revision": "before"},
                ),
                self.make_embedded_chunk(
                    stale_source,
                    "Old stale note.",
                    metadata={"revision": "before"},
                ),
            ]
        )
        original_reconcile = self.store.reconcile_source
        mutation_error = RuntimeError("second source mutation failed")

        def fail_on_second_source(
            source: str,
            chunks: list[EmbeddedChunk],
        ) -> None:
            if source == second_source:
                raise mutation_error
            original_reconcile(source, chunks)

        with (
            patch.object(
                self.store,
                "reconcile_source",
                side_effect=fail_on_second_source,
            ),
            patch.object(self.store, "delete_source") as delete_source,
            self.assertRaises(RuntimeError) as caught,
        ):
            indexing.index_notes(self.notes_dir)

        self.assertIs(caught.exception, mutation_error)
        delete_source.assert_not_called()
        reopened = self.reopen_store()
        reopened_records = self.all_records(reopened)
        self.assertEqual(
            reopened_records[f"{first_source}::0"][0],
            "Updated first.",
        )
        self.assertEqual(
            reopened_records[f"{second_source}::0"][0],
            "Old second.",
        )
        self.assertEqual(
            reopened_records[f"{stale_source}::0"][0],
            "Old stale note.",
        )


if __name__ == "__main__":
    unittest.main()
