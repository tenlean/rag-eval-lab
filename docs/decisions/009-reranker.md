# 009: Reranking with a cross-encoder

## Context

R5 asks for a cross-encoder that re-scores the top-N retrieved candidates and
returns the top k, and for reranking to be switchable so its effect can be
measured (R8.1). M3's per-type results showed where first-stage retrieval is
weakest: paraphrased questions and answers spread over several chunks.

## Decision

- **Two stages.** The first-stage retriever (vector, BM25 or hybrid) returns
  N candidates. A cross-encoder scores each `(question, chunk)` pair, and the
  best k are kept. Embeddings encode the question and the chunk separately,
  so they can be pre-computed and searched in milliseconds. A cross-encoder
  reads them together, which is more accurate but has to run per query and
  per candidate. Two stages get most of the accuracy for a fraction of the
  cost.
- **Default model `cross-encoder/ms-marco-MiniLM-L6-v2`** (Apache-2.0, 91 MB),
  named only in `rag.toml`. Three other models were measured against it on
  this corpus (below).
- **N = 30 candidates.** Enough to bring up chunks that the first stage ranked
  well below the top 10, small enough to keep reranking to tens of
  milliseconds per query. Config refuses an N smaller than any k used.
- **Same text as the first stage.** The reranker scores `indexed_text()`
  (heading path, then chunk text), so every stage sees the same chunk.
- **Deterministic ties.** Equal reranker scores keep their first-stage order.
- **Nothing is thrown away.** Each reranked hit keeps its first-stage rank
  and score, so `ask --explain` can show "was hybrid #7", and M6 can tell a
  `ranking_miss` from a `retrieval_miss`.
- **Switchable (R5.2).** `[rerank] enabled` and `--rerank`/`--no-rerank` set
  whether `ask` reranks. `eval` compares every mode with and without
  reranking whenever a model is configured.
- **Same loading rules as the embedder:** loaded lazily, cache first, on the
  GPU when available (decision 010).

## Measured comparison

Hybrid retrieval, top 30 candidates reranked, 49 answerable questions, on an
NVIDIA RTX 2070 SUPER:

| Reranker | MRR | nDCG@10 | recall@5 | Added ms/query |
| :- | -: | -: | -: | -: |
| none | 0.839 | 0.844 | 0.850 | |
| MiniLM-L6 (23M) | 0.932 | 0.884 | 0.879 | +61 |
| mxbai-rerank-xsmall (71M) | 0.916 | 0.892 | 0.886 | +90 |
| bge-reranker-base (278M) | 0.884 | 0.851 | 0.872 | +386 |
| bge-reranker-v2-m3 (568M) | 0.915 | 0.891 | 0.903 | +1,234 |

The largest model is 20× slower than MiniLM for gains within one question's
worth (about 0.02), and none of the larger models improves MRR. MiniLM stays
the default.

## Alternatives considered

- **No reranker, a better embedding model instead:** cheaper per query, but
  it doesn't read question and chunk together, which is the point.
- **An LLM as reranker** (ask the generation model to rank chunks): strong,
  but slow and costly per query, and it mixes retrieval quality with the
  model being evaluated in M5 and M6.
- **Larger cross-encoders** (`bge-reranker-base`, `bge-reranker-v2-m3`) and
  `mxbai-rerank-xsmall-v1`: measured above. Not worth their cost here.
- **ColBERT-style late interaction:** a middle ground in cost, but a separate
  index and library.

## Consequences

- Reranking can only re-order what the first stage found. The eval reports
  **candidate recall@N** as the ceiling, so a gap between it and the
  reranked recall is a ranking problem, and a gap below it is a retrieval
  problem.
- Query latency grows by the reranker's cost, which `eval` reports per
  variant along with the device.
- MiniLM was trained on web search queries (MS MARCO); documentation
  questions are a related but different domain.
