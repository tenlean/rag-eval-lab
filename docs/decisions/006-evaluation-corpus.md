# 006: Evaluation corpus

## Context

R7.1 asks for a public, permissively licensed corpus to evaluate against. It
has to be:

- **small enough** that every evaluation label can be checked by hand (R7.4);
- **large and varied enough** that retrieval is genuinely hard;
- **in a format the loaders handle well:** M1 found that PDFs get only
  page-level structure, so Markdown or HTML is better.

The labels point at chunk IDs (R7.5), which are positions in the text, so the
corpus must never change underneath them.

## Decision

Use **the uv documentation at release `0.13.13`** (81 Markdown files, about
550 KB, 803 chunks), **committed to the repository** under
`data/corpus/uv-docs/` with both licence files.

- **Licence:** dual MIT / Apache-2.0, permissive, so redistribution with the
  licence text is allowed.
- **Real heading structure:** pages are organised with headings, which the
  structure-first chunker uses.
- **A mix of exact terms and prose:** command-line flags, environment
  variables and file names (where BM25 should shine) alongside conceptual
  explanations (where embeddings should). That makes the mode comparison
  informative.
- **Committed, not downloaded:** reproducible offline, immune to the upstream
  repository changing, and it lets a test check every label against the real
  chunks.

The pages use MkDocs Material syntax (admonitions and content tabs), so the
Markdown loader was taught to read it as prose (see the `feat(ingest)` commit).

## Alternatives considered

- **Pydantic docs** (MIT, 91 files): similar size, but heavier use of MkDocs
  macros and code-include markers that would need resolving.
- **FastAPI docs** (MIT): about 1,700 files including translations, full of
  `{* … *}` code includes.
- **PostgreSQL docs** (PostgreSQL licence, HTML): excellent quality, but over a
  thousand pages with navigation text repeated on each one.
- **Wikipedia subsets:** CC BY-SA, which comes with share-alike obligations,
  and articles are less structured.
- **Downloading at evaluation time (pinned by commit):** keeps the repository
  smaller, but `eval` and the tests would need the network, and a deleted tag
  or repository would break the labels.

## Consequences

- The repository grows by about 750 KB.
- uv is well known, so language models may "know" some answers. That matters
  for abstention in M5 and M6: unanswerable questions must be ones these docs
  really don't answer, not ones a model can't answer.
- Changing the corpus version means relabelling. The evaluation set records
  the corpus version and the chunk settings it was labelled with.
