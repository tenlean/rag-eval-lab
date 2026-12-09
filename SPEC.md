# rag-eval-lab — Specification

A retrieval-augmented generation (RAG) system that answers questions over a document set with citations, measures how well retrieval works, and makes every failure visible and explainable.

The point of the project is not just a working pipeline. It's **evidence**: numbers for each stage, a before/after comparison for reranking, and a report that shows exactly where and why the system gets things wrong.

## 1. Scope

**In scope:** ingestion, chunking, embeddings, vector search, keyword search, hybrid fusion, reranking, cited answer generation with abstention, a labelled evaluation set, retrieval and answer metrics, failure classification, an HTML failure report.

**Out of scope:** a web UI for chatting, multi-user hosting, fine-tuning models, streaming answers.

## 2. Stack

| Concern | Choice | Notes |
| :- | :- | :- |
| Language | Python 3.12+ | Managed with `uv` |
| CLI | Typer | |
| Data models | Pydantic v2 | Every stage's input and output is a typed model |
| Embeddings | Local sentence-transformers model by default | Behind an `Embedder` interface so a hosted model can be swapped in |
| Vector store | Embedded, no server | Behind a `VectorStore` interface. Pick the library in M2 and record why in `docs/decisions/` |
| Keyword search | BM25 | |
| Reranker | Local cross-encoder | Behind a `Reranker` interface; can be turned off |
| Generation model | Claude via the Anthropic Python SDK, or a local model served by Ollama | Behind a `ChatModel` interface (R11); provider and model name in config, never hard-coded |
| Tests / lint | pytest, ruff, mypy (strict on `src/`) | |

The whole system runs for free with a local model, and every benchmark in this project is run locally. Claude is a supported, tested provider but is not benchmarked here; `ANTHROPIC_API_KEY` is only needed when the provider is set to `anthropic`.

## 3. Functional requirements

### R1 Ingestion
- R1.1 Load `.md`, `.txt`, `.pdf` and `.html` files from a directory.
- R1.2 Extract clean text, keeping headings as structure.
- R1.3 Re-running ingest skips files whose content hash hasn't changed.

### R2 Chunking
- R2.1 Split by structure (headings, paragraphs) first, then by size. Chunk size and overlap come from config.
- R2.2 Each chunk has a stable ID (derived from source path and position), its source file, heading path and character offsets.
- R2.3 Chunking is deterministic: the same input always gives the same chunks and IDs.

### R3 Embedding and indexing
- R3.1 Embed chunks in batches and store vectors with chunk metadata.
- R3.2 Record the embedding model name and dimension in the index; refuse to query an index built with a different model.

### R4 Retrieval
- R4.1 Vector search returns the top-k chunks with scores.
- R4.2 BM25 keyword search returns the top-k chunks with scores.
- R4.3 Hybrid mode merges both with reciprocal rank fusion.
- R4.4 Mode (`vector`, `bm25`, `hybrid`) and k come from config or CLI flags.

### R5 Reranking
- R5.1 A cross-encoder rescores the top-N retrieved candidates and returns the top-k.
- R5.2 Reranking can be switched off, so its effect is measurable.

### R6 Answer generation
- R6.1 The configured model answers using **only** the final chunks, citing chunk IDs inline, e.g. `[c:guide.md#12]`.
- R6.2 If the chunks don't contain the answer, the system returns an explicit "not found in the documents" answer instead of guessing.
- R6.3 Every citation is checked after generation: it must refer to a chunk that was actually provided. Invalid citations are flagged, not silently dropped.
- R6.4 Each answer records the provider, model, token usage, latency and the exact chunks it saw.

### R7 Evaluation set
- R7.1 A public, permissively licensed corpus is chosen in M3, with its source and licence recorded in `data/README.md`.
- R7.2 At least 50 questions, each labelled with the chunk IDs that contain the answer and a short reference answer.
- R7.3 At least 10 questions are deliberately unanswerable from the corpus.
- R7.4 Questions may be drafted with an LLM, but every label is checked by hand. The README says so.
- R7.5 Stored as a versioned JSONL file; labels reference stable chunk IDs (R2.2).

### R8 Metrics
- R8.1 Retrieval: recall@k (k = 1, 3, 5, 10), MRR, nDCG@10, for each retrieval mode, with and without reranking.
- R8.2 Answers: citation validity, faithfulness (is each claim supported by its cited chunk — LLM-judged, with the judge prompt in the repo), abstention precision and recall.
- R8.3 Cost and latency per question and in total.
- R8.4 Each eval run writes a results file with the config, git commit and timestamp, so runs can be compared.
- R8.5 `eval --compare <config-a> <config-b>` runs the same question set under two configurations (for example two local models, or reranking on and off) and reports every metric and failure count side by side.

### R9 Failure showcase
- R9.1 Every failed question gets exactly one primary failure type:

  | Type | Meaning |
  | :- | :- |
  | `retrieval_miss` | No correct chunk in the candidates at all |
  | `ranking_miss` | A correct chunk was retrieved but ranked below the cut-off |
  | `unsupported_claim` | The answer states something its cited chunks don't support |
  | `invalid_citation` | The answer cites a chunk it was never given |
  | `false_answer` | The question is unanswerable but the system answered |
  | `false_abstain` | The answer was in the chunks but the system said "not found" |

- R9.2 `report` generates a self-contained HTML page: a summary table, a count per failure type, the reranking before/after comparison, and for each failure the question, expected chunks, retrieved chunks with ranks and scores, the answer, and why it was classified that way.
- R9.3 The README embeds the headline numbers and links one worked example of each failure type.

### R10 CLI
- `ingest <dir>` · `ask "<question>"` (prints answer, citations, and with `--explain` the retrieved chunks and scores) · `eval` · `report <results-file>`.
- `ask` and `eval` accept `--provider` and `--model` to override the config.

### R11 Model providers
- R11.1 All model calls go through one `ChatModel` interface with two implementations: `anthropic` (Claude) and `ollama` (a local model). Nothing outside the provider modules imports a provider SDK.
- R11.2 Switching provider or model is a config change or CLI flag, never a code change.
- R11.3 Results record the provider, model, tokens, latency and cost (zero for local models) of every call.
- R11.4 The LLM judge (R8.2) has its own provider and model setting, independent of the answer model. Reports state which judge was used, because a weaker judge makes faithfulness scores less trustworthy.
- R11.5 A clear error explains what to do when the selected provider isn't available (no API key set, or Ollama not running or the model not pulled).

## 4. Non-functional requirements
- N1 One-command setup: `uv sync`, then a documented quick start that works on a fresh clone.
- N2 All configuration in one file (`rag.toml`), overridable by CLI flags. Secrets only from the environment; `.env.example` lists them.
- N3 Tests cover chunking determinism, every metric (against hand-computed values), failure classification, and the CLI. Tests never call paid APIs; the model client is faked.
- N4 `ruff check`, `ruff format --check`, `mypy` and `pytest` pass on every commit to `main`. CI runs them on every pull request.
- N5 Structured logging; `--verbose` shows each stage's timing.

## 5. Milestones

Each milestone is one branch and one pull request, merged only when its acceptance checks pass.

| # | Milestone | Done when |
| :- | :- | :- |
| M1 | Project skeleton, ingestion, chunking | `ingest` produces deterministic chunks; CI green |
| M2 | Embeddings, vector store, BM25, hybrid retrieval | `ask --explain` shows ranked chunks for all three modes |
| M3 | Corpus and labelled evaluation set, retrieval metrics | `eval` prints recall@k / MRR / nDCG for each mode |
| M4 | Reranking | `eval` shows a with/without reranking comparison |
| M5 | Model providers (local and Claude), cited answer generation with abstention and citation checks | `ask` gives cited answers and abstains on unanswerable questions, with either provider |
| M6 | Answer metrics, failure classification, model comparison | Every failed question has a failure type; `eval --compare` reports two configurations side by side |
| M7 | HTML failure report and README write-up | `report` builds the page; README shows two local configurations side by side and one example per failure type |
