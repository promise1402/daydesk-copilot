# daydesk-copilot

DayDesk does not yet provide `index` or `ask` CLI commands. Its current CLI
entry point only prints a welcome message.

The indexing service resolves its configured `NOTES_DIR` from the project
root, independent of the current working directory. Relative vector-store and
model paths also resolve from the project root. Direct `load_note()` and
`load_notes()` calls retain the supplied path semantics; relative arguments
are relative to the process working directory. Explicit absolute notes and
vector-store paths remain absolute; the LLM loader restricts model files to
`data/models/`.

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
Embedding and LLM inference use the CPU. `EMBEDDING_DEVICE` is retained for
configuration compatibility but rejects values other than `cpu`.

The default model remains `BAAI/bge-small-en-v1.5`. If the local model is
available at `data/models/bge-small-en-v1.5/`, DayDesk loads it directly.
Otherwise, Sentence Transformers uses `data/models/` as its cache directory.
The model loader is lazy; importing the module does not load or download model
weights. The complete `data/models/` directory is ignored by Git.

## Local persistent vector store

DayDesk stores embedded note chunks in a local ChromaDB collection for semantic
similarity search. ChromaDB persists its index on disk; by default it uses
`data/index/` relative to the project root. Set `VECTOR_STORE_PATH` or
`VECTOR_STORE_COLLECTION` in `.env` to change the location or collection name.
Relative configured paths are also resolved from the project root; explicit
absolute paths are preserved.

Existing notes or indexes created at paths relative to another working
directory are not automatically discovered or migrated. Set `NOTES_DIR` or
`VECTOR_STORE_PATH` to the existing absolute location if it must remain in use.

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

## Safe note-index preparation

`index_notes()` prepares all supported notes, chunks, and embeddings before
opening the vector store for mutation. Notes are loaded non-recursively from
`NOTES_DIR`, which defaults to `data/notes/`. Each managed source is stored as a
project-root-relative POSIX path, so relative and absolute ways of naming the
same note produce the same source identity.

An empty supported-note inventory is a no-op by default. Passing
`prune_empty=True` explicitly permits removing previously indexed sources that
are demonstrably under the configured notes directory. Empty supported files
are reconciled to zero chunks, removing only their own old chunks. Unknown and
legacy non-canonical sources are preserved. Source-level mutations are not
transactional; a failure during reconciliation can leave partial changes.
An empty or whitespace-only `NOTES_DIR` is rejected before scanning or opening
the vector store.

```python
from daydesk.indexing import index_notes

summary = index_notes()
print(summary)
```

This is an application service, not a CLI command. Directory indexing and
question answering are not yet exposed through `daydesk.cli`.

## Local CPU LLM

Load the configured local GGUF model explicitly with `load_llm()`. The model
runs on the CPU without GPU offloading; keep and reuse the returned instance
instead of loading it for every question.

```python
from daydesk.llm import load_llm

llm = load_llm()
```

## Grounded local answers

`generate_answer` takes a question, already-retrieved note chunks, and an
already-loaded Qwen3 instance when chunks are present. It does not retrieve
notes or load models. For empty retrieval, the model argument may be `None` and
the function returns its deterministic abstention. It asks the local model to
answer only from the excerpts, use `/no_think`, and cite temporary numeric
references. The returned answer retains valid markers, while structured
citations map each marker to the original source filename and chunk index.
Unrecognized reference markers are reported and are not trusted as citations.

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
chunks = retrieve_chunks(question, embedding_model, store)
llm = load_llm() if chunks else None
result = generate_answer(question, chunks, llm)

print(result.answer)
for citation in result.citations:
    print(
        citation.reference_id,
        citation.source,
        citation.chunk_index,
    )
```
