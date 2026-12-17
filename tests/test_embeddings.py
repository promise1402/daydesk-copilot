import importlib
import os
import unittest
from unittest.mock import Mock, patch

import daydesk.config as config
import daydesk.embeddings as embeddings
from pydantic import ValidationError
from daydesk.embeddings import embed_chunks, load_embedding_model
from daydesk.schemas import EmbeddedChunk, NoteChunk


class EmbeddingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk = NoteChunk(text="note", source="note.md", chunk_index=0)

    def test_default_configuration(self) -> None:
        original_model = config.EMBEDDING_MODEL
        original_device = config.EMBEDDING_DEVICE
        original_vector_store_path = config.VECTOR_STORE_PATH
        original_vector_store_collection = config.VECTOR_STORE_COLLECTION
        original_llm_model_path = config.LLM_MODEL_PATH
        original_load_dotenv = config.load_dotenv
        try:
            with patch.dict(os.environ, {}, clear=True), patch("dotenv.load_dotenv"):
                importlib.reload(config)
            self.assertEqual(config.EMBEDDING_MODEL, "BAAI/bge-small-en-v1.5")
            self.assertEqual(config.EMBEDDING_DEVICE, "cpu")
            self.assertEqual(config.VECTOR_STORE_PATH, "data/index/")
            self.assertEqual(config.VECTOR_STORE_COLLECTION, "daydesk_chunks")
            self.assertEqual(
                config.LLM_MODEL_PATH,
                "data/models/qwen3-1.7b-gguf/Qwen3-1.7B-Q8_0.gguf",
            )
        finally:
            config.EMBEDDING_MODEL = original_model
            config.EMBEDDING_DEVICE = original_device
            config.VECTOR_STORE_PATH = original_vector_store_path
            config.VECTOR_STORE_COLLECTION = original_vector_store_collection
            config.LLM_MODEL_PATH = original_llm_model_path
            config.load_dotenv = original_load_dotenv

    def test_loads_configured_model_with_configured_device(self) -> None:
        model = Mock()
        with patch.object(embeddings, "SentenceTransformer", return_value=model) as loader:
            loaded_model = load_embedding_model()

        self.assertIs(loaded_model, model)
        loader.assert_called_once_with(
            embeddings.EMBEDDING_MODEL,
            device=embeddings.EMBEDDING_DEVICE,
        )

    def test_loads_custom_model_and_device(self) -> None:
        model = Mock()
        with (
            patch.multiple(
                embeddings,
                EMBEDDING_MODEL="local/custom-model",
                EMBEDDING_DEVICE="cuda",
            ),
            patch.object(embeddings, "SentenceTransformer", return_value=model) as loader,
        ):
            loaded_model = load_embedding_model()

        self.assertIs(loaded_model, model)
        loader.assert_called_once_with("local/custom-model", device="cuda")

    def test_empty_input_does_not_call_model(self) -> None:
        model = Mock()

        self.assertEqual(embed_chunks([], model), [])

        model.encode.assert_not_called()

    def test_embedded_chunk_rejects_empty_embedding(self) -> None:
        with self.assertRaises(ValidationError):
            EmbeddedChunk(chunk=self.chunk, embedding=[])

    def test_embedded_chunk_rejects_nan(self) -> None:
        with self.assertRaises(ValidationError):
            EmbeddedChunk(chunk=self.chunk, embedding=[float("nan")])

    def test_embedded_chunk_rejects_positive_infinity(self) -> None:
        with self.assertRaises(ValidationError):
            EmbeddedChunk(chunk=self.chunk, embedding=[float("inf")])

    def test_embedded_chunk_rejects_negative_infinity(self) -> None:
        with self.assertRaises(ValidationError):
            EmbeddedChunk(chunk=self.chunk, embedding=[float("-inf")])

    def test_embedded_chunk_accepts_finite_embedding_as_python_floats(self) -> None:
        result = EmbeddedChunk(chunk=self.chunk, embedding=[0.25, 1])

        self.assertEqual(result.embedding, [0.25, 1.0])
        self.assertTrue(all(type(value) is float for value in result.embedding))

    def test_one_chunk_produces_one_normalized_embedding(self) -> None:
        chunk = NoteChunk(text="A short note.", source="note.md", chunk_index=0)
        model = Mock()
        model.encode.return_value = [[0.25, 0.75]]

        embedded_chunks = embed_chunks([chunk], model)

        self.assertEqual(len(embedded_chunks), 1)
        self.assertIsInstance(embedded_chunks[0], EmbeddedChunk)
        self.assertIs(embedded_chunks[0].chunk, chunk)
        self.assertEqual(embedded_chunks[0].embedding, [0.25, 0.75])
        self.assertTrue(all(type(value) is float for value in embedded_chunks[0].embedding))
        model.encode.assert_called_once_with(
            ["A short note."],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def test_multiple_embeddings_remain_aligned_and_preserve_chunks(self) -> None:
        chunks = [
            NoteChunk(
                text="First note.",
                source="first.md",
                chunk_index=2,
                metadata={"topic": "one"},
            ),
            NoteChunk(
                text="Second note.",
                source="second.md",
                chunk_index=3,
                metadata={"topic": "two"},
            ),
        ]
        model = Mock()
        model.encode.return_value = [[1, 2], [3.5, 4.5]]

        embedded_chunks = embed_chunks(chunks, model)

        self.assertEqual(len(embedded_chunks), 2)
        for result, original in zip(embedded_chunks, chunks):
            self.assertIs(result.chunk, original)
            self.assertEqual(result.chunk.source, original.source)
            self.assertEqual(result.chunk.text, original.text)
            self.assertEqual(result.chunk.chunk_index, original.chunk_index)
            self.assertEqual(result.chunk.metadata, original.metadata)
            self.assertTrue(all(type(value) is float for value in result.embedding))
        self.assertEqual(
            [result.embedding for result in embedded_chunks],
            [[1.0, 2.0], [3.5, 4.5]],
        )
        model.encode.assert_called_once_with(
            ["First note.", "Second note."],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def test_model_output_count_mismatch_raises_value_error(self) -> None:
        chunks = [
            NoteChunk(text="First note.", source="first.md", chunk_index=0),
            NoteChunk(text="Second note.", source="second.md", chunk_index=1),
        ]
        model = Mock()
        model.encode.return_value = [[0.1, 0.2]]

        with self.assertRaisesRegex(
            ValueError,
            "Expected 2 embeddings but received 1",
        ):
            embed_chunks(chunks, model)

        model.encode.assert_called_once_with(
            ["First note.", "Second note."],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def test_model_loading_failure_has_context(self) -> None:
        with patch.object(
            embeddings,
            "SentenceTransformer",
            side_effect=OSError("model files unavailable"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Could not load embedding model .* on device",
            ) as error:
                load_embedding_model()

        self.assertIsInstance(error.exception.__cause__, OSError)

    def test_module_import_does_not_load_model(self) -> None:
        with patch("sentence_transformers.SentenceTransformer") as loader:
            importlib.reload(embeddings)
            loader.assert_not_called()
        importlib.reload(embeddings)


if __name__ == "__main__":
    unittest.main()
