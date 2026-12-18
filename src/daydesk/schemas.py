from typing import Annotated, Any

from pydantic import BaseModel, Field, FiniteFloat, StringConstraints

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class NoteDocument(BaseModel):
    source: str
    content: str


class NoteChunk(BaseModel):
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmbeddedChunk(BaseModel):
    chunk: NoteChunk
    embedding: list[FiniteFloat] = Field(min_length=1)


class SearchQuery(BaseModel):
    query: NonEmptyString
    top_k: int = Field(default=5, ge=1)


class RetrievedChunk(BaseModel):
    text: NonEmptyString
    source: NonEmptyString
    chunk_index: int = Field(ge=0)
    score: float = Field(allow_inf_nan=False)


class AnswerCitation(BaseModel):
    reference_id: str = Field(pattern=r"^[1-9]\d*$")
    source: NonEmptyString
    chunk_index: int = Field(ge=0)


class GeneratedAnswer(BaseModel):
    answer: NonEmptyString
    citations: list[AnswerCitation] = Field(default_factory=list)
    invalid_reference_ids: list[str] = Field(default_factory=list)
