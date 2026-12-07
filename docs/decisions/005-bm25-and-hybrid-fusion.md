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
