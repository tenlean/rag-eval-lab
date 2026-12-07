# 008: Retrieval metrics

## Context

R8.1 asks for recall@k (k = 1, 3, 5, 10), MRR and nDCG@10 for each retrieval
mode. Each has more than one common definition, and the choice changes the
numbers, so this records exactly what is computed.

## Decision

For each answerable question, take the top 10 retrieved chunk IDs (the
largest k) and the set of chunk IDs labelled as containing the answer.

- **Relevance is binary.** A chunk contains the answer or it doesn't. Graded
  labels ("fully" vs "partly" answers) would make hand-checking much slower
  and less consistent.
- **recall@k** = relevant chunks in the top k ÷ all relevant chunks. With one
  relevant chunk it's 0 or 1. With several, finding some of them earns partial
  credit.
- **MRR** = the mean of 1 ÷ rank of the first relevant chunk, counting 0 when
  none is in the top 10. Strictly that's MRR@10; ranks past 10 aren't looked at.
- **nDCG@10** = Σ 1/log₂(rank + 1) over relevant chunks in the top 10, divided
  by the same sum for a perfect ranking (all relevant chunks first, capped at
  10).
- **Run scores are macro-averages:** the plain mean over questions, so every
  question counts equally.
- **Unanswerable questions are left out** of these metrics. They have no
  relevant chunks, so recall and nDCG are undefined. They're counted
  separately and scored by the abstention metrics in M6.

## Alternatives considered

- **Hit rate@k** ("is *any* relevant chunk in the top k?"): simpler, and often
  called recall@k in RAG write-ups. It overstates retrieval when an answer
  needs several chunks. It's easy to add later; the spec names recall.
- **Micro-averaging** (pooling all relevant chunks across questions): lets
  questions with many relevant chunks dominate.
- **Graded relevance:** more informative for nDCG, but too costly to label by
  hand reliably.
- **Library implementations** (`ranx`, `pytrec_eval`, scikit-learn's
  `ndcg_score`): well tested, but the definitions differ in small ways
  (ties, cut-offs, empty results). Five small functions tested against
  hand-computed values are easier to explain and to trust.

## Consequences

- recall@10 can be below 1.0 even when the first result is right, if the
  answer is spread over more chunks than were found.
- Missing labels (a chunk that does contain the answer but wasn't labelled)
  push every metric down. The labelling process searches for those
  deliberately, and `rag review` shows unlabelled top results to the reviewer.
