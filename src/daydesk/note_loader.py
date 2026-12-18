from pathlib import Path

from daydesk.schemas import NoteDocument

SUPPORTED_EXTENSIONS = {".md", ".txt"}


def load_note(path: str | Path) -> NoteDocument:
    note_path = Path(path)
    if not note_path.exists():
        raise FileNotFoundError(f"Note file does not exist: {note_path}")

    if note_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported note file extension: {note_path.suffix or '(none)'}")

    return NoteDocument(
        source=str(note_path),
        content=note_path.read_text(encoding="utf-8"),
    )


def load_notes(notes_dir: str | Path) -> list[NoteDocument]:
    directory = Path(notes_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Notes directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Notes path is not a directory: {directory}")

    resolved_directory = directory.resolve()
    note_paths = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.name,
    )
    notes: list[NoteDocument] = []
    for path in note_paths:
        resolved_path = path.resolve()
        if not resolved_path.is_relative_to(resolved_directory):
            raise ValueError(
                f"Note file resolves outside the notes directory: {path}"
            )
        notes.append(
            NoteDocument(
                source=str(path),
                content=resolved_path.read_text(encoding="utf-8"),
            )
        )
    return notes
