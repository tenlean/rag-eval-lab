# Data

## Corpus: uv documentation

| | |
| :- | :- |
| **What** | The documentation of [uv](https://github.com/astral-sh/uv), the Python package and project manager |
| **Version** | Release tag `0.13.13`, commit `f213d1e48907decaf429002021f5f8a0c282c074` |
| **Files** | The 81 Markdown files under `docs/` (hidden folders excluded), in `corpus/uv-docs/` with their paths unchanged |
| **Licence** | Dual-licensed under MIT or Apache-2.0, at your option. Both licence texts are included: [`LICENSE-MIT`](corpus/uv-docs/LICENSE-MIT), [`LICENSE-APACHE`](corpus/uv-docs/LICENSE-APACHE). Copyright Astral Software Inc. and contributors. |
| **Changes** | None. The files are exactly as published at the tag. |

The corpus is committed rather than downloaded, so chunk IDs, and the evaluation labels that point at them, never change under us. See [`docs/decisions/006-evaluation-corpus.md`](../docs/decisions/006-evaluation-corpus.md).

To rebuild it from source:

```bash
git clone --depth 1 --branch 0.13.13 https://github.com/astral-sh/uv.git /tmp/uv
cd /tmp/uv/docs && find . -name '*.md' -not -path '*/.*' -exec cp --parents {} <repo>/data/corpus/uv-docs/ \;
cp /tmp/uv/LICENSE-MIT /tmp/uv/LICENSE-APACHE <repo>/data/corpus/uv-docs/
```

To index it:

```bash
uv run rag ingest data/corpus/uv-docs
```

With the default chunk settings (1,000 characters, 150 overlap) this gives 803 chunks.

## Evaluation set: `eval/uv-docs-v1.jsonl`

60 questions about the corpus, one per line, with [`uv-docs-v1.meta.json`](eval/uv-docs-v1.meta.json) recording the corpus version and the chunk settings (1,000 characters, 150 overlap) that the chunk IDs refer to. The format is described in [`docs/decisions/007-eval-set-format.md`](../docs/decisions/007-eval-set-format.md).

| Type | Count | What it tests |
| :- | -: | :- |
| `keyword` | 14 | Hinges on an exact term: a flag, environment variable or file name |
| `paraphrase` | 14 | Asked in different words from the docs |
| `factual` | 12 | A direct question about one passage, in the docs' own words |
| `multi_chunk` | 9 | The answer is spread over two or more chunks |
| `unanswerable` | 11 | The docs don't contain the answer (R7.3) |

Each answerable question lists **every** chunk that contains the answer, or part of it, so 49 answerable questions carry 80 labels. A chunk that answers the question but isn't labelled would wrongly count as a retrieval miss.

Unanswerable questions are plausible uv questions that these docs don't answer: none of their key terms appear in the corpus, or they appear only in an unrelated context. Their reference answer is "Not found in the documents."

### How it was made (R7.4)

1. **Drafted with an LLM.** The questions, labels and reference answers were drafted by Claude, an AI model, working from the chunked corpus text. Each label was read against its chunk's full text.
2. **Searched for missing labels.** For every answerable question, the top 5 results from both vector and BM25 search were read, and any chunk that also contained the answer was added (24 labels added to 16 questions). Unanswerable questions were checked by searching the whole corpus for their key terms.
3. **Checked by hand.** A person checked every question against the full text of each labelled chunk and the top 5 unlabelled results, which is what `uv run rag review` shows. All 60 are marked `"checked": true`. The review changed 5 questions:
   - **Removed a label** that didn't contain the answer: q007 and q019.
   - **Rewrote the reference answer** to match the docs: q021 and q025.
   - **Converted q050 from unanswerable to answerable.** The docs do cover it, so it was reworded to ask about publishing attestations and labelled with the two chunks that answer it. The step-2 corpus search had matched those chunks, but they were overlooked.

   To re-check after changing labels, run `uv run rag review`. It starts at the first question whose `checked` is false, so set that field back to false on any question you edit by hand.
