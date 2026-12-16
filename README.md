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