# daydesk-copilot

## CPU-only local embeddings

For CPU-only installations, install the tested PyTorch CPU wheel before the
project requirements. Sentence Transformers 5.7.0 requires `torch>=1.11.0`;
the verified `torch==2.15.0+cpu` build satisfies that requirement.

```bash
if [ ! -x .venv/bin/python ]; then
  python3.12 -m venv .venv
fi

.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.15.0+cpu"
.venv/bin/python -m pip install -r requirements.txt
```

The second command leaves the already-satisfied CPU PyTorch dependency in place.
To use a GPU, install a PyTorch build compatible with that GPU and set
`EMBEDDING_DEVICE=cuda`.

## Local persistent vector store

DayDesk stores embedded note chunks in a local ChromaDB collection for semantic
similarity search. ChromaDB persists its index on disk; by default it uses
`data/index/` relative to the working directory. Set `VECTOR_STORE_PATH` or
`VECTOR_STORE_COLLECTION` in `.env` to change the location or collection name.

Pass existing `EmbeddedChunk` objects to `upsert_chunks`; the store saves their
text, vectors, and metadata without generating embeddings. Search takes an
already-generated query embedding and returns `RetrievedChunk` results:

```python
from daydesk.vector_store import VectorStore

store = VectorStore()
store.upsert_chunks(embedded_chunks)
results = store.search(query_embedding, top_k=5)
```

## Local note retrieval

`retrieve_chunks` validates a natural-language question, encodes it with the
already-loaded embedding model using normalized embeddings, and asks the
already-open ChromaDB vector store for the top matches. Reuse the same model
and store across questions. Each result includes the note source and a cosine
similarity score.

```python
from daydesk.embeddings import load_embedding_model
from daydesk.retrieval import retrieve_chunks
from daydesk.vector_store import VectorStore

model = load_embedding_model()
store = VectorStore()
results = retrieve_chunks("What did I decide about the project?", model, store)
```

## Local CPU LLM

Load the configured local GGUF model explicitly with `load_llm()`. The model
runs on the CPU without GPU offloading; keep and reuse the returned instance
instead of loading it for every question.

```python
from daydesk.llm import load_llm

llm = load_llm()
```

## Grounded local answers

`generate_answer` takes a question, already-retrieved note chunks, and the
already-loaded Qwen3 instance. It does not retrieve notes or load models. It
asks the local model to answer only from the excerpts, use `/no_think`, and cite
temporary numeric references. The returned answer retains valid markers, while
structured citations map each marker to the original source filename and chunk
index. Unrecognized reference markers are reported and are not trusted as
citations.

The model has a 4096-token context with 256 tokens reserved for generation.
Prompt sizing uses the model tokenizer and reserves additional room for the
chat template. Retrieved excerpts are considered in their original order and
included whole; if the next excerpt does not fit, later excerpts are omitted.
If even the first excerpt cannot fit, `generate_answer` raises `ValueError`.
An empty retrieval returns a deterministic insufficient-context answer without
calling the model.

```python
from daydesk.answer_generation import generate_answer
from daydesk.embeddings import load_embedding_model
from daydesk.llm import load_llm
from daydesk.retrieval import retrieve_chunks
from daydesk.vector_store import VectorStore

question = "What did I decide about the project?"
embedding_model = load_embedding_model()
store = VectorStore()
llm = load_llm()
chunks = retrieve_chunks(question, embedding_model, store)
result = generate_answer(question, chunks, llm)

print(result.answer)
for citation in result.citations:
    print(
        citation.reference_id,
        citation.source,
        citation.chunk_index,
    )
```
