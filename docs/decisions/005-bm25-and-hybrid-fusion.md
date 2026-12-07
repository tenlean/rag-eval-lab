# 005: BM25 keyword search and hybrid fusion

## Context

Vector search finds chunks with similar *meaning*, but it can miss exact
terms: an error code, a function name, a setting like `WIDGET_HOME`. R4.2 asks
for BM25 keyword search to cover that, and R4.3 for a hybrid mode that merges
the two with reciprocal rank fusion.

## Decision: BM25

- **Hand-written, about 60 lines** (`bm25.py`), as an in-memory inverted index
  (word → chunks containing it, with counts). It's built from `chunks.jsonl`
  each time the index is loaded, which takes milliseconds for this corpus, so
  it can never be stale relative to the chunks.
- **Okapi BM25 scoring with Lucene's IDF**, `ln(1 + (N − n + 0.5) / (n + 0.5))`.
  Robertson's original IDF goes negative for words in more than half the
  documents, which happens easily in a small corpus.
- **Parameters `k1 = 1.2`, `b = 0.75`** (Lucene's defaults), in `rag.toml`.
- **Tokenizer:** lowercase `\w+` runs, which keeps words, numbers and
  identifiers like `widget_home`. No stemming, no stop-word removal.
- **Each distinct query word counts once,** so repeating a word in the query
  doesn't change the ranking.
- **Chunks with no matching word are left out** rather than returned with a
  score of 0, so BM25 can return fewer than k results. A zero-score "match"
  would otherwise get rank credit in hybrid fusion.
- **The indexed text is the same as for embeddings** (`indexed_text()`, with the
  heading path in front by default), so both retrievers see the same chunk.

## Alternatives considered (BM25)

- **`rank-bm25`:** the common small library, but unmaintained, it scores every
  document for every query, and it keeps zero-score documents.
- **`bm25s`:** fast (sparse matrices), maintained, with stemming support. A
  good choice for a large corpus, but it adds a dependency, and its internals
  are less direct to explain than the formula itself.
- **A search engine (Elasticsearch, OpenSearch, Tantivy):** production-grade,
  but a server or a compiled dependency for a few thousand chunks.
- **Stemming (e.g. Snowball):** would let `cats` match `cat`. It adds a
  dependency and can over-merge words. Vector search already covers
  morphological variants, so this waits for M3's numbers.

## Consequences (BM25)

- Scores are tested against hand-computed values.
- `cats` doesn't match `cat`, and `install` doesn't match `installing`. This is
  a known gap that hybrid mode is meant to cover.
- Building the index on every load is linear in corpus size. Persisting it
  would only be worth doing for a much larger corpus.

## Decision: hybrid fusion

- **Reciprocal rank fusion (RRF):** each chunk scores `Σ 1 / (rrf_k + rank)`
  over the rankings it appears in, with `rrf_k = 60`, the value from Cormack,
  Clarke and Büttcher (2009). Results are sorted by that score, with ties
  broken by chunk ID.
- **Ranks only, never raw scores.** Cosine similarities (about −1 to 1) and
  BM25 scores (0 upwards, unbounded, corpus-dependent) are on different scales,
  and combining them would need tuning per corpus. RRF needs none.
- **Candidates:** each retriever contributes its top `hybrid_candidates`
  (default 50) before fusion, and the best `k` fused results are returned.
  Config refuses `hybrid_candidates < k`.
- **Explainability:** each hybrid hit records its rank in each retriever
  (`component_ranks`), so `ask --explain` can show *why* a chunk was chosen,
  for example "vector #3, bm25 #1".
- **Default mode is `hybrid`** in `rag.toml`. M3 will measure whether that's
  right for the chosen corpus.

## Alternatives considered (fusion)

- **Weighted sum of normalized scores** (e.g. `0.5 · cosine + 0.5 · min-max(BM25)`):
  can beat RRF when tuned, but the weights and normalization depend on the
  corpus and query, and min-max normalization is distorted by a single
  outlier score.
- **Running one retriever, then the other only as a fallback:** simple, but it
  throws away the signal of a chunk being found by both.
- **A learned fusion or reranker step:** that's M4's cross-encoder, which sees
  the query and chunk together. RRF gives it a good candidate list.

## Consequences (fusion)

- A chunk found by only one retriever can still rank highly if it's near the
  top of that list. Two moderate ranks usually beat one top rank (e.g.
  `1/62 + 1/62 > 1/61`).
- RRF scores are small and only meaningful for ordering, so `--explain` shows
  the component ranks alongside them.
- `rrf_k` and `hybrid_candidates` are in config, so M3 can test their effect.
