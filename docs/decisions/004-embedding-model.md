# 004: Embedding model and backend

> **Superseded in part by [010](010-gpu-support.md):** PyTorch is now installed
> from PyPI (CUDA-capable) and the device is chosen at run time.

## Context

R3.1 needs chunks embedded into vectors for semantic search. The spec asks
for a local sentence-transformers model by default, behind an `Embedder`
interface, so a hosted model can be swapped in later. The whole system must
run for free on a laptop CPU.

## Decision

- **Backend:** `sentence-transformers`, behind an `Embedder` protocol with two
  methods: `embed_documents` and `embed_query`. Vectors are normalized to unit
  length, so cosine similarity is a dot product.
- **Default model:** `BAAI/bge-small-en-v1.5`, named only in `rag.toml`.
  - 384 dimensions, about 33M parameters, fast on a CPU.
  - Reads up to 512 tokens, comfortably more than a 1,000-character chunk.
  - MIT licence.
- **Query instruction:** BGE models are trained with an instruction in front of
  queries, not documents. It lives in `rag.toml` as `query_instruction`, which
  is why documents and queries have separate methods.
- **CPU-only PyTorch:** `pyproject.toml` installs PyTorch from its CPU package
  index on Linux and Windows (macOS wheels are CPU-only already). That's about
  200 MB instead of several GB of CUDA libraries.
- **Lazy import:** PyTorch is imported only when an embedder is created, so
  `rag --help` and BM25-only searches don't pay its start-up cost. A test
  guards this.

## Alternatives considered

- **`all-MiniLM-L6-v2`:** the classic default, slightly smaller. It reads only
  256 tokens before truncating, and it scores lower than BGE-small on the MTEB
  retrieval benchmarks.
- **`bge-base` or `bge-large`:** better quality, but 2–10× slower on a CPU.
  Easy to try later, since only `rag.toml` changes and R3.2 forces a re-embed.
- **`e5-small-v2`:** similar quality, with `query:` and `passage:` prefixes.
  Either fits the same interface.
- **Hosted embeddings (OpenAI, Voyage, Cohere):** strong quality, but they cost
  money, need network access and a key, and the spec wants a free local
  default. The `Embedder` protocol leaves room for one.
- **Full PyTorch with CUDA:** faster on a GPU, but a multi-gigabyte install for
  a corpus that embeds in seconds on a CPU.

## Consequences

- The first run downloads the model, about 130 MB, from Hugging Face into its
  usual cache. After that it works offline.
- Tests never load the real model. They use a deterministic bag-of-words
  `FakeEmbedder`. One opt-in test (`uv run pytest -m model`) checks the real
  model.
- Changing `model` in `rag.toml` makes every stored vector invalid. R3.2
  handles that by recording the model in the index.
