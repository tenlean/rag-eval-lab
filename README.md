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
uv sync                                   # install dependencies (CPU-only PyTorch)
uv run rag ingest tests/fixtures/docs     # load, chunk and embed the sample documents
uv run rag ask "how do I remove a widget?" --explain
```

The first `ingest` downloads the embedding model (about 130 MB) from Hugging Face. After that everything runs offline, and re-running `ingest` skips unchanged files and chunks.

`ask` shows the chunks most relevant to the question. Choose how they're found with `--mode`:

| Mode | How it ranks chunks | Good at |
| :- | :- | :- |
| `vector` | Cosine similarity between embeddings | Meaning, paraphrases ("remove" finds "delete") |
| `bm25` | Keyword matching with BM25 | Exact terms, names, codes (`WIDGET_HOME`) |
| `hybrid` (default) | Both, merged with reciprocal rank fusion | Usually the best of both |

`--explain` adds each chunk's score, its full text and, in hybrid mode, the rank each retriever gave it. `-k` sets how many chunks to return.

The index lives in `index/`: chunks in `chunks.jsonl` (each with a stable ID such as `guide.md#1`, its source file, heading path and character offsets), and vectors in `vectors.npy` with the embedding model recorded in `vectors.json`. Settings live in [`rag.toml`](rag.toml), and every setting can be overridden by a flag (see `uv run rag ask --help`). Add `--verbose` to see how long each stage takes.

## Evaluation

The evaluation set is 60 questions about the [uv documentation](data/README.md): 48 answerable ones, labelled with every chunk that contains the answer, and 12 that the docs can't answer.

```bash
uv run rag ingest data/corpus/uv-docs   # index the corpus (803 chunks)
uv run rag eval                         # recall@k, MRR and nDCG@10 for each retrieval mode
uv run rag review                       # check the labels by hand, one question at a time
```

Each `eval` run is saved to `runs/` with its settings, git commit and timestamp, so runs can be compared.

First results, without reranking (48 answerable questions; the labels haven't all been checked by hand yet, so treat these as provisional):

| Mode | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | ms/query |
| :- | -: | -: | -: | -: | -: | -: | -: |
| vector | 0.552 | 0.788 | 0.845 | 0.903 | 0.828 | 0.817 | 18 |
| bm25 | 0.552 | 0.741 | 0.812 | 0.858 | 0.799 | 0.785 | 1 |
| **hybrid** | **0.587** | **0.804** | **0.847** | **0.917** | **0.836** | **0.842** | 19 |

- **Hybrid is best on every metric**, though only narrowly: with 48 questions, one question is worth about 0.02.
- **Question types differ.** Vector search is best on factual questions (recall@5 1.000 vs 0.875 for BM25), BM25 on paraphrases (0.762 vs 0.667), and all three modes find exact keywords (0.96–0.98). Answers spread over several chunks are hardest (0.54–0.71).
- **Putting the heading path in front of each chunk helps a little.** Turning it off lowers hybrid nDCG@10 from 0.842 to 0.814 and recall@10 from 0.917 to 0.889.
- **Caveat:** labels were completed by looking at what these retrievers found, which can favour them. The `rag review` pass shows unlabelled results to correct for that.

## Development

```bash
uv run pytest                                                     # tests (offline, fake models)
uv run pytest -m model                                            # only the real-model check (downloads it)
uv run ruff check . && uv run ruff format --check . && uv run mypy src  # lint and types
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## License

[MIT](LICENSE)
