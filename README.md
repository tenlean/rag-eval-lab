# rag-eval-lab

A retrieval-augmented generation (RAG) system that answers questions over documents with citations, measures retrieval quality with and without reranking, and shows exactly where and why it fails.

> **Status:** in development. See [SPEC.md](SPEC.md) for the requirements and milestones.

## What it will do

- **Retrieve** with vector search, BM25 keyword search, or a hybrid of both
- **Rerank** candidates with a cross-encoder, and measure whether it helps
- **Answer** using only the retrieved text, citing sources, and saying "not found" instead of guessing
- **Run for free** on a local model, or with Claude, and compare the two on the same tests
- **Evaluate** against a hand-labelled question set: recall@k, MRR, nDCG, faithfulness, abstention accuracy
- **Show failures**: every wrong answer is classified (retrieval miss, ranking miss, unsupported claim, invalid citation, false answer, false abstain) in an HTML report

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python version for you.

```bash
uv sync                               # install dependencies
uv run rag ingest tests/fixtures/docs # load and chunk the sample documents
uv run rag ingest tests/fixtures/docs # run again: every file is skipped as unchanged
```

Chunks are written to `index/chunks.jsonl`, one JSON object per line, with a stable ID such as `guide.md#1`, the source file, heading path and character offsets. Settings live in [`rag.toml`](rag.toml), and every setting can be overridden by a flag (see `uv run rag ingest --help`). Add `--verbose` to see how long each stage takes.

## Development

```bash
uv run pytest                                                     # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy src  # lint and types
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## License

[MIT](LICENSE)
