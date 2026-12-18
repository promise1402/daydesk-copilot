import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from daydesk.note_loader import load_note, load_notes
from daydesk.schemas import NoteDocument


class NoteLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.notes_dir = Path(temporary_directory.name)

    def test_loads_markdown_file(self) -> None:
        note_path = self.notes_dir / "note.md"
        note_path.write_text("# A note\nMarkdown content.", encoding="utf-8")

        note = load_note(note_path)

        self.assertIsInstance(note, NoteDocument)
        self.assertEqual(note.source, str(note_path))
        self.assertEqual(note.content, "# A note\nMarkdown content.")

    def test_loads_txt_file(self) -> None:
        note_path = self.notes_dir / "note.txt"
        note_path.write_text("Plain text content.", encoding="utf-8")

        note = load_note(note_path)

        self.assertEqual(note.content, "Plain text content.")

    def test_loads_multiple_supported_notes_and_ignores_others(self) -> None:
        (self.notes_dir / "one.md").write_text("First note.", encoding="utf-8")
        (self.notes_dir / "two.txt").write_text("Second note.", encoding="utf-8")
        (self.notes_dir / "ignored.json").write_text("Not a note.", encoding="utf-8")
        nested_dir = self.notes_dir / "nested"
        nested_dir.mkdir()
        (nested_dir / "nested.md").write_text("Nested note.", encoding="utf-8")

        notes = load_notes(self.notes_dir)

        self.assertEqual([note.content for note in notes], ["First note.", "Second note."])

    def test_sorts_notes_by_filename(self) -> None:
        (self.notes_dir / "z-last.txt").write_text("Last.", encoding="utf-8")
        (self.notes_dir / "a-first.md").write_text("First.", encoding="utf-8")

        notes = load_notes(self.notes_dir)

        self.assertEqual(
            [Path(note.source).name for note in notes],
            ["a-first.md", "z-last.txt"],
        )

    def test_missing_file_raises_clear_error(self) -> None:
        missing_path = self.notes_dir / "missing.md"

        with self.assertRaisesRegex(FileNotFoundError, "Note file does not exist"):
            load_note(missing_path)

    def test_missing_directory_raises_clear_error(self) -> None:
        missing_dir = self.notes_dir / "missing"

        with self.assertRaisesRegex(FileNotFoundError, "Notes directory does not exist"):
            load_notes(missing_dir)

    def test_unsupported_extension_raises_clear_error(self) -> None:
        unsupported_path = self.notes_dir / "note.json"
        unsupported_path.write_text("Not a supported note.", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unsupported note file extension"):
            load_note(unsupported_path)

    def test_reads_utf8_content(self) -> None:
        note_path = self.notes_dir / "utf8.md"
        content = "A café reminder — 🌿"
        note_path.write_text(content, encoding="utf-8")

        self.assertEqual(load_note(note_path).content, content)

    def test_rejects_supported_symlink_that_resolves_outside_directory(self) -> None:
        with tempfile.TemporaryDirectory() as external_directory:
            external_note = Path(external_directory) / "external.md"
            external_note.write_text("External note.", encoding="utf-8")
            linked_note = self.notes_dir / "external.md"
            try:
                linked_note.symlink_to(external_note)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"Symlinks are unavailable: {error}")

            read_paths: list[Path] = []
            original_read_text = Path.read_text

            def record_read(
                path: Path,
                *args: object,
                **kwargs: object,
            ) -> str:
                read_paths.append(path)
                return original_read_text(path, *args, **kwargs)

            with (
                patch.object(Path, "read_text", new=record_read),
                self.assertRaisesRegex(ValueError, "outside the notes directory"),
            ):
                load_notes(self.notes_dir)
            self.assertNotIn(external_note.resolve(), read_paths)

    def test_loads_supported_symlink_whose_target_is_inside_directory(self) -> None:
        nested_directory = self.notes_dir / "nested"
        nested_directory.mkdir()
        target = nested_directory / "target.txt"
        target.write_text("Inside note.", encoding="utf-8")
        linked_path = self.notes_dir / "linked.md"
        try:
            linked_path.symlink_to(target)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symlinks are unavailable: {error}")

        read_paths: list[Path] = []
        original_read_text = Path.read_text

        def record_read(
            path: Path,
            *args: object,
            **kwargs: object,
        ) -> str:
            read_paths.append(path)
            return original_read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", new=record_read):
            notes = load_notes(self.notes_dir)

        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].source, str(linked_path))
        self.assertEqual(notes[0].content, "Inside note.")
        self.assertEqual(read_paths, [target.resolve()])


if __name__ == "__main__":
    unittest.main()
