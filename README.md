# rag-eval-lab

A retrieval-augmented generation (RAG) system that answers questions over documents with citations, measures retrieval quality with and without reranking, and shows exactly where and why it fails.

**Project site:** [tenlean.github.io/rag-eval-lab](https://tenlean.github.io/rag-eval-lab/), with the example failure report and the worked failure examples.

> **Status:** every milestone in [SPEC.md](SPEC.md) is built. The numbers below come from local models on one 8 GB GPU; no paid API was used.

**Results at a glance**, on 60 hand-checked questions about the uv documentation (49 answerable, 11 not):

| | `qwen3:8b` answers | `llama3.1:8b` answers |
| :- | -: | -: |
| share of labelled chunks in the top 5 (recall@5) | 0.879 | 0.879 |
| how high the first labelled chunk ranks (MRR, 1 = always first) | 0.932 | 0.932 |
| questions passed | **51** of 60 | 43 of 60 |
| claims supported by the cited chunks (faithfulness) | **0.954** | 0.725 |
| unanswerable questions caught (abstention recall) | **1.000** | 0.818 |
| "not found" replies that were right (abstention precision) | 0.733 | **1.000** |

Both are judged by `qwen3:8b`, with hybrid retrieval and reranking, at temperature 0. Every failed question is classified and shown in the **[failure report](https://tenlean.github.io/rag-eval-lab/examples/report.html)**, and [failure-examples.md](docs/failure-examples.md) walks through one example of each failure type. [Comparing models](#comparing-models) explains the gap.

## What it does

- **Retrieve** with vector search, BM25 keyword search, or a hybrid of both
- **Rerank** candidates with a cross-encoder, and measure whether it helps
- **Answer** using only the retrieved text, citing sources, and saying "not found" instead of guessing
- **Run for free** on local models through Ollama; Claude is supported too
- **Compare** any two configurations on the same questions, side by side
- **Evaluate** against a hand-labelled question set: recall@k, MRR, nDCG, faithfulness, abstention accuracy
- **Show failures**: every wrong answer is classified (retrieval miss, ranking miss, unsupported claim, invalid citation, false answer, false abstain) in an HTML report

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python version for you, and, to generate answers for free, [Ollama](https://ollama.com/download) with a local model.

```bash
uv sync                                   # install dependencies (PyTorch with CUDA support)
ollama pull qwen3:8b                      # the default local model (about 5 GB)
uv run rag ingest tests/fixtures/docs     # load, chunk and embed the sample documents
uv run rag ask "how do I remove a widget?"
```

The first run downloads the embedding model (about 130 MB) and the reranker (about 90 MB) from Hugging Face. After that everything runs offline, and re-running `ingest` skips unchanged files and chunks. Models run on an NVIDIA GPU when one is usable and on the CPU otherwise (`[compute] device` in `rag.toml`). On Linux the install is about 5.6 GB, because PyTorch includes the CUDA libraries.

### Asking questions

`ask` finds the most relevant chunks, then has a model answer **using only those chunks**, citing each one inline:

```text
$ uv run rag ask "How do I upgrade uv itself to the latest version?"
To upgrade uv itself to the latest version, use the command $ uv self update. [...] If you
installed uv via a package manager, use the package manager's upgrade method instead, such as
$ pip install --upgrade uv [c:getting-started/installation.md#11].

Sources:
  [c:getting-started/installation.md#11] Installing uv > Upgrading uv

qwen3:8b via ollama | 1,268 tokens in, 85 out | 10.9 s | $0.0000
```

If the chunks don't contain the answer, it says so instead of guessing:

```text
$ uv run rag ask "How do I install uv with Nix?"
Not found in the documents.
The documents do not cover how to install uv with Nix.
```

Every citation is checked: an answer that cites a chunk it was never given, or cites nothing, gets a warning. `--json` prints the full record of an answer: the chunks the model saw, the provider, model, tokens, latency and cost.

**Choosing a model.** Answers come from a local model through Ollama (`qwen3:8b` by default, free), set in `rag.toml` or per question with `--model`. Claude is supported as well, through `--provider anthropic` or [`configs/claude.toml`](configs/claude.toml) (`claude-sonnet-5-5`, needs `ANTHROPIC_API_KEY`, see `.env.example`). Every benchmark in this README is run locally; there are no Claude numbers here.

```bash
uv run rag ask "..." --model llama3.1:8b       # another local model
uv run rag ask "..." --provider anthropic      # Claude
```

If a provider isn't ready, `ask` says what to do: start Ollama, pull the model, or set the API key.

### Retrieval options

Choose how chunks are found with `--mode`:

| Mode | How it ranks chunks | Good at |
| :- | :- | :- |
| `vector` | Cosine similarity between embeddings | Meaning, paraphrases ("remove" finds "delete") |
| `bm25` | Keyword matching with BM25 | Exact terms, names, codes (`WIDGET_HOME`) |
| `hybrid` (default) | Both, merged with reciprocal rank fusion | Usually the best of both |

By default `ask` also **reranks**: a cross-encoder re-scores the top 30 candidates and keeps the best k. `--no-rerank` turns it off.

`--explain` shows the retrieved chunks before the answer: each chunk's score, its full text, the rank the first stage gave it before reranking, and in hybrid mode the rank each retriever gave it. `-k` sets how many chunks the model gets. `--retrieve-only` shows the chunks without calling a model.

The index lives in `index/`: chunks in `chunks.jsonl` (each with a stable ID such as `guide.md#1`, its source file, heading path and character offsets), and vectors in `vectors.npy` with the embedding model recorded in `vectors.json`. Settings live in [`rag.toml`](rag.toml), and every setting can be overridden by a flag (see `uv run rag ask --help`). Add `--verbose` to see how long each stage takes.

## Evaluation

The evaluation set is 60 questions about the [uv documentation](data/README.md): 49 answerable ones, labelled with every chunk that contains the answer, and 11 that the docs can't answer. Questions were drafted with an LLM, and every label was then checked by hand.

```bash
uv run rag ingest data/corpus/uv-docs   # index the corpus (803 chunks)
uv run rag eval                         # retrieval and answer metrics (about 12 minutes)
uv run rag eval --retrieval-only        # retrieval metrics only, in seconds
uv run rag review                       # check labels by hand, one question at a time
```

Each `eval` run is saved to `runs/` with its settings, git commit and timestamp, and every question's chunks, answer, judgement and failure type.

### Retrieval

Results on 49 answerable questions, with and without reranking the top 30 candidates (`cross-encoder/ms-marco-MiniLM-L6-v2`). Both models ran on an NVIDIA RTX 2070 SUPER.

| Mode | recall@1 | recall@3 | recall@5 | recall@10 | MRR | nDCG@10 | ms/query |
| :- | -: | -: | -: | -: | -: | -: | -: |
| vector | 0.551 | 0.796 | 0.845 | 0.905 | 0.829 | 0.818 | 8 |
| vector + rerank | 0.660 | 0.806 | 0.879 | 0.905 | 0.923 | 0.866 | 67 |
| bm25 | 0.554 | 0.743 | 0.816 | 0.861 | 0.803 | 0.787 | 1 |
| bm25 + rerank | 0.660 | 0.793 | 0.845 | 0.867 | 0.911 | 0.850 | 61 |
| hybrid | 0.585 | 0.811 | 0.850 | 0.918 | 0.839 | 0.844 | 9 |
| **hybrid + rerank** | **0.670** | **0.823** | **0.879** | **0.929** | **0.932** | **0.884** | 69 |

- **Reranking helps in every mode.** It adds about +0.09 to +0.11 to MRR: the right chunk moves to first place much more often. Hybrid + rerank is the best combination.
- **The ceiling is high.** Hybrid's top 30 candidates already contain 96.9% of the relevant chunks, so most remaining misses are ranking problems, not retrieval problems.
- **Without reranking, hybrid is best**, though narrowly: with 49 questions, one question is worth about 0.02.
- **Question types differ.**
  - Vector search is best on factual questions (recall@5 1.000 vs 0.875 for BM25).
  - BM25 is best on paraphrases (0.762 vs 0.667).
  - All modes find exact keywords, and reranking lifts all three to 1.000.
  - Answers spread over several chunks are hardest (0.59–0.77).
- **Putting the heading path in front of each chunk helps a little.** Turning it off lowers hybrid nDCG@10 from 0.844 to 0.808 (without reranking).
- **Caveat:** labels were completed by looking at what these retrievers found, which can favour them. The hand review also looked at the top unlabelled results to correct for that.

#### Which reranker?

Four cross-encoders, each reranking the top 30 hybrid candidates on the GPU:

| Reranker | Parameters | Peak GPU memory | MRR | nDCG@10 | recall@5 | recall@10 | Added ms/query |
| :- | -: | -: | -: | -: | -: | -: | -: |
| none (hybrid only) | | | 0.839 | 0.844 | 0.850 | 0.918 | |
| **`cross-encoder/ms-marco-MiniLM-L6-v2`** (default) | 23M | 216 MiB | **0.932** | 0.884 | 0.879 | 0.929 | **+61** |
| `mixedbread-ai/mxbai-rerank-xsmall-v1` | 71M | 363 MiB | 0.916 | **0.892** | 0.886 | 0.932 | +90 |
| `BAAI/bge-reranker-base` | 278M | 1,327 MiB | 0.884 | 0.851 | 0.872 | 0.898 | +386 |
| `BAAI/bge-reranker-v2-m3` | 568M | 2,520 MiB | 0.915 | 0.891 | **0.903** | **0.949** | +1,234 |

**Conclusion: the bigger models aren't worth it on this corpus.**

- **The smallest model has the best MRR** at the lowest cost.
- **The largest model, `bge-reranker-v2-m3`, is 20× slower** (1.2 s per query). It buys about +0.02 in recall and +0.007 in nDCG@10 over MiniLM, which is one question, and it ranks the right chunk first *less* often.
- **`bge-reranker-base` is the weakest of the four.** It even lowers recall@10 below no reranking at all.
- **`mxbai-rerank-xsmall` is a close alternative** with the best nDCG@10.

All four fit easily in 8 GB, so the choice is about speed, not memory. MiniLM stays the default.

### Answers

`eval` also answers every question the way `ask` would, then measures the answers:

- **Citation validity:** the share of citations that point at a chunk the model was actually given.
- **Faithfulness:** a judge model splits each answer into claims and checks each one against the chunks the answer cites. The score is the share of claims supported, averaged over answers. The judge prompt is [`prompts/judge.md`](src/rag_eval_lab/prompts/judge.md).
- **Abstention precision and recall**, over the 11 unanswerable questions:
  - precision: when it says "not found", is it right?
  - recall: does it catch every unanswerable question?
- **Latency, tokens and cost**, per question and in total.

The judge is set in `[judge]` in `rag.toml`, apart from the answer model, and every report names it. When the judge also wrote the answers, the report warns that it may grade them too kindly.

Every failed question gets exactly **one failure type**: the earliest stage of the pipeline that went wrong. Every other problem found is still recorded.

| Type | Meaning | Worked example |
| :- | :- | :- |
| `retrieval_miss` | No labelled chunk among the top 30 candidates | [q017](docs/failure-examples.md#retrieval_miss-the-right-chunk-was-never-a-candidate) |
| `ranking_miss` | A labelled chunk was a candidate, but not in the top k given to the model | [q041](docs/failure-examples.md#ranking_miss-a-candidate-but-ranked-too-low) |
| `false_abstain` | The model had a labelled chunk but said "not found" | [q027](docs/failure-examples.md#false_abstain-the-answer-was-there-but-the-model-said-not-found) |
| `false_answer` | The question is unanswerable, but the model answered | [q058](docs/failure-examples.md#false_answer-answering-a-question-the-documents-dont-cover) |
| `invalid_citation` | The answer cites a chunk it was never given | [q047](docs/failure-examples.md#invalid_citation-citing-a-chunk-the-model-was-never-given) |
| `unsupported_claim` | The judge found a claim the cited chunks don't support | [q048](docs/failure-examples.md#unsupported_claim-a-claim-the-cited-chunk-doesnt-make) |

### Comparing configurations

`eval --compare` runs the same questions under two config files and prints every metric and failure count side by side. A config file can extend another (`extends = "../rag.toml"`) and change only what differs. [`configs/no-rerank.toml`](configs/no-rerank.toml) and [`configs/llama.toml`](configs/llama.toml) are three lines each.

Both comparisons below ran 60 questions at temperature 0, judged by `qwen3:8b`, on one 8 GB GPU.

#### Reranking on and off

```bash
uv run rag eval --compare rag.toml configs/no-rerank.toml   # about 20 minutes
```

| | A: hybrid + rerank | B: hybrid |
| :- | -: | -: |
| recall@5 / MRR | 0.879 / 0.932 | 0.850 / 0.839 |
| answered / said not found | 45 / 15 | 45 / 15 |
| citation validity | 1.000 | 1.000 |
| faithfulness | 0.950 | 0.941 |
| abstention precision / recall | 0.733 / 1.000 | 0.733 / 1.000 |
| passed | **51** | 50 |
| `retrieval_miss` | 1 | 1 |
| `ranking_miss` | **1** | 3 |
| `false_abstain` | 3 | **1** |
| `false_answer` | 0 | 0 |
| `invalid_citation` | 0 | 0 |
| `unsupported_claim` | 4 | 5 |
| seconds per question | 10.0 | 10.3 |

- **Reranking fixes two ranking misses** (q019 and q027) and passes one more question overall.
- **It also brings more false abstains (3 vs 1).** An earlier run at the model's default temperature showed this too (3 vs 0), and it holds at temperature 0, though smaller. The cause is the answer model, not worse chunks:
  - **q027:** reranking moved the right chunk from candidate 21 to first place, and `qwen3:8b` still said "not found". A ranking miss became a false abstain ([worked example](docs/failure-examples.md#false_abstain-the-answer-was-there-but-the-model-said-not-found)).
  - **q006:** both sides gave the model the same top four chunks in the same order, with both labelled chunks at ranks 1 and 2. Only the fifth chunk differed. With reranking the model said "not found"; without it, it answered correctly.
  - **q046** is a false abstain on both sides.
- **Every unanswerable question was caught** on both sides, with no `false_answer`.
- **The `unsupported_claim` difference is noise:** two runs of the same configuration differ by about as much (see [Repeatable runs](#repeatable-runs)).

#### Comparing models

```bash
uv run rag eval --compare rag.toml configs/llama.toml       # about 25 minutes
```

Retrieval is identical on both sides, so every difference comes from the answer model.

| | A: `qwen3:8b` | B: `llama3.1:8b` |
| :- | -: | -: |
| answered / said not found | 45 / 15 | 51 / 9 |
| answers that cite no chunk | 1 | 12 |
| citation validity | 1.000 | 1.000 |
| faithfulness | **0.954** | 0.725 |
| faithfulness of the answers that cite a chunk¹ | 0.975 | 0.949 |
| abstention precision / recall | 0.733 / **1.000** | **1.000** / 0.818 |
| passed | **51** | 43 |
| `retrieval_miss` | 1 | 1 |
| `ranking_miss` | 1 | 1 |
| `false_abstain` | 3 | **0** |
| `false_answer` | **0** | 2 |
| `invalid_citation` | 0 | 0 |
| `unsupported_claim` | **4** | 13 |
| seconds per question (answer and judge) | 11.7 | **9.0** |

¹ Worked out from the results file; `eval` doesn't print it.

- **`qwen3:8b` is the better answer model here:** 51 questions passed against 43.
- **The two models err in opposite directions on "not found".** `llama3.1:8b` never says "not found" when it has the answer (0 false abstains against 3), but it answers 2 of the 11 unanswerable questions anyway ([q058](docs/failure-examples.md#false_answer-answering-a-question-the-documents-dont-cover)).
- **Most of the faithfulness gap is missing citations.**
  - 12 of `llama3.1:8b`'s 51 answers cite no chunk. With no cited chunk there is nothing to check the answer against, so it scores 0.
  - Among answers that do cite a chunk, the two models are close: 0.949 against 0.975.
  - Some uncited answers are correct but come from the model's own knowledge, as in q017, where retrieval missed the right chunk ([worked example](docs/failure-examples.md#retrieval_miss-the-right-chunk-was-never-a-candidate)). That is what grounding is meant to prevent, so scoring them 0 is on purpose.
- **The judge also wrote A's answers**, so it may grade A too kindly. That matters for the small faithfulness gap among cited answers. It doesn't affect the counts that need no judge: false abstains, false answers and uncited answers.
- **The two models don't fit on the GPU together**, so `eval` answers every question first and then judges every answer. Each model is loaded once per side instead of being swapped for every question ([decision 018](docs/decisions/018-two-pass-evaluation.md)).

### The failure report

`rag report` turns a results file into one HTML page:

```bash
uv run rag report runs/<results-file>.json                  # writes the .html next to it
uv run rag report runs/<results-file>.json -o report.html   # or somewhere else
```

The page has the setup, the summary table, the count per failure type, the reranking before/after table, and a card for every failed question. Each card shows the question, the expected chunks (and whether they were among the candidates or given to the model), the chunks the model got with their ranks and scores, the answer with every citation marked, the judge's verdict on each claim, and why the question got its failure type. For a comparison, it also lists the questions that ended differently. Chunk text is read from the index at report time and marked if it changed since the run.

The page is static: no scripts, nothing loaded from elsewhere, light and dark themes, and no details about the machine it ran on. [Here is the report](https://tenlean.github.io/rag-eval-lab/examples/report.html) for the model comparison above. See [decision 017](docs/decisions/017-html-report.md).

### Repeatable runs

`eval` answers and judges at temperature 0 with a fixed seed, set in `[eval.sampling]` in `rag.toml`, and every report states the sampling used. `ask` keeps the model's own defaults. `eval` also unloads the Ollama models before answering and again before judging, because Ollama keeps recent prompts in a cache, and reusing one changes the arithmetic just enough to change some replies, even at temperature 0. See [decision 016](docs/decisions/016-repeatable-eval-runs.md).

The check was four plain `rag eval` runs of the reranking configuration (`rag.toml`):

| Run | How it started | Layers on the GPU | Answers worded differently from run 1 | Failed | Faithfulness |
| :- | :- | -: | -: | -: | -: |
| 1 | model not loaded | 32 of 37 | – | 9 | 0.954 |
| 2 | right after run 1, prompts still cached (no reset yet) | 32 of 37 | 11 | 8 | 0.961 |
| 3 | model unloaded by `eval` | 33 of 37 | 12 | 8 | 0.961 |
| 4 | model unloaded by `eval` | 32 of 37 | **0** | 9 | 0.954 |

- **Runs 1 and 4 match exactly:** every answer and every judge verdict is the same. Before the temperature was fixed, two runs had 30 of 60 answers worded differently.
- **All four runs:**
  - retrieved the same chunks;
  - gave the same answered / "not found" decision for every question;
  - failed the same questions (q017, q041, q006, q027, q046, q011, q030, q034), plus q009 in runs 1 and 4.
- **Run 3 still differed**, because Ollama put one more layer on the GPU. It splits the model between GPU and CPU according to the memory free at load time, and a different split changes the arithmetic. The table above shows how much that moves the results: one question, and about 0.007 faithfulness.
- **Every run now records the share of each model in GPU memory**, and a comparison warns when the same model had a different share on each side. Ollama reports the share, not the layer count, so the share stands in for it.
- **Later runs of `rag.toml` moved a little too.** Since two-pass evaluation changed the order of the model calls, `rag.toml` ran twice more, as side A of the comparisons above. Neither matched run 4 word for word; which part comes from the new order and which from the GPU share wasn't measured.
  - with 82% of the answer model on the GPU: 7 answers worded differently from run 4, and 2 different verdicts;
  - with 84%: 18 answers worded differently, and 4 different verdicts.

  In all of them, the retrieval, every answered / "not found" decision and every failure type except `unsupported_claim` were the same. Only the `unsupported_claim` verdicts moved, by a few questions.

### Known limitations

- **The judge grades its own answers.** `qwen3:8b` judges every run, including the ones where it wrote the answers, so it may judge those too kindly, and every report says so. A stronger judge than the answer model, such as a larger local model or Claude (`[judge] provider = "anthropic"`), would make faithfulness more trustworthy. It isn't used here: only one 8B model fits on this machine's 8 GB GPU at a time, and there is no API key.
- **Runs repeat only on the same setup:** the same model build, Ollama version and GPU, and the same share of the model on the GPU. Small differences in `unsupported_claim` between two runs are noise.
- **One label set, 60 questions.** One question is worth about 0.02 in recall, so small differences between configurations are within noise.
- **Claude runs aren't repeatable.** Claude models accept no temperature or seed, so their reports say "the model's defaults (reruns may differ)".

## Development

```bash
uv run pytest                                                     # tests (offline, fake models)
uv run pytest -m model                                            # only the real-model check (downloads it)
uv run ruff check . && uv run ruff format --check . && uv run mypy src  # lint and types
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

## License

[MIT](LICENSE)
