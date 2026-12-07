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

## License

[MIT](LICENSE)
