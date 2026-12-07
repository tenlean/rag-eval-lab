# 003: Vector store

## Context

Vector search (R4.1) needs somewhere to keep chunk vectors and a way to find
the nearest ones to a query. The spec asks for an embedded store (no server)
behind a `VectorStore` interface, and R3.2 asks for the embedding model name
and dimension to be recorded so a mismatched index is refused.

This is an evaluation project: its job is to measure retrieval quality and
explain failures. The corpus will be hundreds to a few thousand chunks.

## Decision

Use **plain NumPy with exact search**, behind a `VectorStore` protocol.

- Vectors are a float32 matrix with one unit-length row per chunk. A search is
  one matrix–vector product (`vectors @ query`), which gives the cosine
  similarity with every chunk. Results are sorted by score, with ties broken by
  chunk ID so they're deterministic.
- On disk: `index/vectors.npy` holds the matrix and `index/vectors.json` holds
  the model name, the dimension and the chunk ID of each row. Both are written
  atomically.
- Loading checks that the two files agree, and uses `allow_pickle=False`, so a
  tampered `.npy` file can't run code.
- `require_model()` refuses an index built with a different embedding model
  and says to re-run `rag ingest` (R3.2).

## Alternatives considered

- **LanceDB:** embedded, columnar, with approximate (ANN) and exact search and
  metadata filtering. A good fit for larger corpora, but it brings pyarrow and
  its own storage format for something NumPy does in a dozen lines.
- **Chroma:** easy to start with, but heavy, and it prefers to own the
  embedding step, which this project wants to control and measure.
- **FAISS:** very fast, with many index types. It's a compiled library,
  metadata has to be stored separately, and its flat index does the same exact
  search as NumPy.
- **sqlite-vec or hnswlib:** small and embedded. sqlite-vec is still young;
  hnswlib is approximate only.

## Why exact search matters here

Approximate nearest-neighbour indexes trade a little recall for speed. In an
evaluation project that recall loss would mix into the retrieval metrics: a
`retrieval_miss` (R9.1) could be caused by the index rather than by the
embeddings or chunking being measured. Exact search keeps the index out of
the picture. At this corpus size it costs milliseconds per query.

## Consequences

- Search time grows linearly with the number of chunks. That's fine to around
  100,000 chunks; beyond that, an ANN store (LanceDB or FAISS HNSW) behind the
  same protocol would be the next step.
- The whole matrix is loaded into memory: about 1.5 KB per chunk at 384
  dimensions, so a few MB for this corpus.
- There's no metadata filtering in the store. Filtering, if ever needed, would
  happen on chunk metadata after the search.
