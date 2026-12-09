# 015: Comparing configurations

## Context

R8.5 asks for `eval --compare <config-a> <config-b>`: the same questions
under two configurations, every metric and failure count side by side. All
benchmarks in this project run on local models, so the useful comparisons
are reranking on vs off, one local model vs another, or a different k. Claude
stays a supported provider, so a local vs Claude comparison must still work.

## Decision

- **Config files can extend another file**: `extends = "../rag.toml"`, then
  only the settings that differ. Tables are merged key by key, the path is
  relative to the file that contains it, chains are allowed and loops are an
  error. `configs/no-rerank.toml` and `configs/claude.toml` are three-line
  variants of `rag.toml`.
- **Both sides answer the same questions:** `--dataset` if given, otherwise
  config A's `eval.dataset` for both. Each side's index is still checked
  against the labels, so a variant with different chunking fails clearly.
- **Every model is created before either side runs**, so a missing API key
  for B is reported at once, not after A's run.
- **The table lines up**:
  - the retrieval metrics of the retrieval each side's answers used;
  - the answer metrics;
  - each failure type;
  - latency, tokens and cost.

  It has columns A, B and B−A, and is followed by both pipelines and the
  judge.
- **The judge is called out.** If both sides used the same judge, the report
  says so (and which side's answers it also wrote). If not, it warns that the
  faithfulness scores aren't directly comparable.
- **Flags that would change one side** (`--provider`, `--model`, `--mode`,
  `--rerank`, `--retrieval-only`) are refused with `--compare`: every setting
  comes from the files, so the output describes exactly what ran.
- **One results file** holds both full runs and the two config paths, for
  M7's report.

## Alternatives considered

- **Full copies of rag.toml for each variant.** No new feature, but two
  100-line files that drift apart, where a reader has to diff them to see
  what is being compared.
- **Comparing with flags** (`--compare-flag rerank.enabled=false`). Shorter
  for one-off runs, but the comparison then isn't reproducible from files.
- **Comparing two saved run files** instead of running both. Cheap to
  re-print, but nothing guarantees the runs used the same questions, code and
  judge. This could be added later on top of the saved results files.

## Consequences

- A compare run takes twice as long as one `eval`: with a local model about
  10 seconds a question per side on an 8 GB GPU.
- `extends` applies to every command, not just `eval --compare`.
- The comparison is only as fair as its judge: if the judge is one of the two
  answer models, its own side may be scored more kindly.
