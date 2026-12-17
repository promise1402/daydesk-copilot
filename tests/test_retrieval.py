import unittest
from unittest.mock import Mock

import numpy as np
from pydantic import ValidationError

from daydesk.retrieval import retrieve_chunks
from daydesk.schemas import RetrievedChunk
from daydesk.vector_store import VectorStore


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = Mock()
        self.vector_store = Mock(spec=VectorStore)

    def test_embeds_question_and_forwards_vector_and_top_k(self) -> None:
        question = "What did I decide about the project?"
        query_embedding = np.array([0.25, 0.75], dtype=np.float32)
        retrieved = [
            RetrievedChunk(
                text="Project decision",
                source="notes/project.md",
                chunk_index=2,
                score=0.91,
            )
        ]
        self.model.encode.return_value = query_embedding
        self.vector_store.search.return_value = retrieved

        results = retrieve_chunks(
            question,
            self.model,
            self.vector_store,
            top_k=3,
        )

        self.model.encode.assert_called_once_with(
            question,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.vector_store.search.assert_called_once_with(query_embedding, top_k=3)
        self.assertIs(results, retrieved)

    def test_returns_empty_search_results_unchanged(self) -> None:
        self.model.encode.return_value = [0.25, 0.75]
        empty_results: list[RetrievedChunk] = []
        self.vector_store.search.return_value = empty_results

        results = retrieve_chunks("A question", self.model, self.vector_store)

        self.assertIs(results, empty_results)

    def test_rejects_blank_question_before_embedding(self) -> None:
        with self.assertRaises(ValidationError):
            retrieve_chunks(" \t ", self.model, self.vector_store)

        self.model.encode.assert_not_called()
        self.vector_store.search.assert_not_called()

    def test_rejects_invalid_top_k_before_embedding(self) -> None:
        with self.assertRaises(ValidationError):
            retrieve_chunks("A question", self.model, self.vector_store, top_k=0)

        self.model.encode.assert_not_called()
        self.vector_store.search.assert_not_called()

    def test_wraps_embedding_errors_with_context(self) -> None:
        model_error = RuntimeError("model unavailable")
        self.model.encode.side_effect = model_error

        with self.assertRaisesRegex(
            RuntimeError,
            "Could not generate an embedding for the search question",
        ) as error:
            retrieve_chunks("A question", self.model, self.vector_store)

        self.assertIs(error.exception.__cause__, model_error)
        self.vector_store.search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
