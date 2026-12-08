# 007: Evaluation set format and labelling

## Context

R7.2–R7.5 ask for at least 50 questions (10 or more unanswerable), each
labelled with the chunk IDs containing the answer and a short reference
answer. Questions may be drafted with an LLM, but every label must be checked
by hand. The set is a versioned JSONL file whose labels reference stable
chunk IDs.

## Decision

- **Two files per version:** `uv-docs-v1.jsonl` (one question per line) and
  `uv-docs-v1.meta.json` (corpus version, corpus folder, and the chunk
  settings the IDs were made with). A new version of the set gets a new file
  name.
- **Each label is a chunk ID plus a SHA-256 of that chunk's text.** IDs are
  positions, so if the corpus or chunking changed, an ID could point at
  different text. `eval` checks every hash and the chunk settings, and refuses
  to run on a mismatch rather than report quietly wrong metrics.
- **A `type` per question** (`factual`, `keyword`, `paraphrase`,
  `multi_chunk`, `unanswerable`), so results can show where BM25 and vector
  search each win.
- **A `checked` flag per question,** false until a person has reviewed it with
  `rag review` (R7.4). `eval` reports how many are checked.
- **Validation in the models:** unanswerable means no chunks, answerable means
  at least one, and IDs are unique.

## Alternatives considered

- **IDs only, no hashes:** simpler, but stale labels would go unnoticed.
- **Storing the expected chunk text in each label:** self-explanatory, but
  bloats the file and duplicates the corpus. A hash detects the same problem.
- **One JSON file, or CSV:** JSONL diffs line by line in review and is easy
  to rewrite one question at a time. CSV handles lists of chunk IDs badly.
- **Graded relevance:** see decision 008.

## Consequences

- Changing chunk settings or the corpus requires relabelling (or a new
  dataset version). That's deliberate.
- The file is written atomically after each reviewed question, so a review
  can stop and resume safely.
