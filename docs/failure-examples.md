# Failure examples

One worked example of each failure type, taken from real `rag eval` runs on
the [uv documentation](../data/README.md). Each failed question gets exactly
one type: the earliest stage of the pipeline that went wrong (see
[decision 014](decisions/014-failure-classification.md)).

Unless a section says otherwise, the examples come from the comparison in the
README: `qwen3:8b` (A) against `llama3.1:8b` (B) as the answer model, both
judged by `qwen3:8b`, with hybrid retrieval and reranking, at temperature 0.
Retrieval is identical on both sides. The full run is published as an
[HTML report](https://tenlean.github.io/rag-eval-lab/examples/report.html),
and each example links to its card there.

| Type | Example | Stage that failed |
| :- | :- | :- |
| [`retrieval_miss`](#retrieval_miss-the-right-chunk-was-never-a-candidate) | q017, both models | first-stage retrieval |
| [`ranking_miss`](#ranking_miss-a-candidate-but-ranked-too-low) | q041, both models | reranking and the top-k cut-off |
| [`false_abstain`](#false_abstain-the-answer-was-there-but-the-model-said-not-found) | q027, `qwen3:8b` | the answer model |
| [`false_answer`](#false_answer-answering-a-question-the-documents-dont-cover) | q058, `llama3.1:8b` | the answer model |
| [`invalid_citation`](#invalid_citation-citing-a-chunk-the-model-was-never-given) | q047, `qwen3:8b`, an earlier run | the answer model |
| [`unsupported_claim`](#unsupported_claim-a-claim-the-cited-chunk-doesnt-make) | q048, `llama3.1:8b` | the answer model, caught by the judge |

## `retrieval_miss`: the right chunk was never a candidate

**q017** (paraphrase): *I installed uv with pip. How do I get a newer version?*
[Report card](https://tenlean.github.io/rag-eval-lab/examples/report.html#a-q017)

The labelled chunk, `getting-started/installation.md#11` (*Installing uv >
Upgrading uv*), ends with exactly the answer:

> When another installation method is used, self-updates are disabled. Use the
> package manager's upgrade method instead. For example, with pip:
> `$ pip install --upgrade uv`

It wasn't among the top 30 hybrid candidates. What came back instead was about
uv's *pip interface*:

| Rank | Chunk | First-stage rank |
| -: | :- | -: |
| 1 | `pip/compatibility.md#7` | 20 |
| 2 | `pip/compatibility.md#0` | 7 |
| 3 | `index.md#8` | 1 |
| 4 | `pip/compatibility.md#11` | 9 |
| 5 | `concepts/resolution.md#43` | 8 |

`qwen3:8b` said "not found", which is the right reply to what it was given.
`llama3.1:8b` replied "You can get a newer version of uv by running
`pip install --upgrade uv`", which is correct, but came from its own
knowledge: none of its chunks says so, and it cited none.

**Why it was classified this way:** "None of the labelled chunks
(getting-started/installation.md#11) was among the top 30 candidates, so no
reranking or cut-off could have helped."

**What it shows:** the question says "installed with pip" and "newer
version", while the chunk says "upgrading" and "self update". The word "pip"
pulls both retrievers towards the many pages about `uv pip`. Reranking can't
fix this, because it only reorders the 30 candidates; rewriting the query
before retrieval might. The failure type is still `retrieval_miss` for
`llama3.1:8b`, because the earliest stage that went wrong is retrieval, but
its uncited answer is recorded too, as `unsupported_claim` under "Also
found" on its card.

## `ranking_miss`: a candidate, but ranked too low

**q041** (multi-chunk): *How can I make a script resolve the same dependency
versions when I run it a year from now?*
[Report card](https://tenlean.github.io/rag-eval-lab/examples/report.html#a-q041)

Two chunks are labelled: `guides/scripts.md#11` (*Locking dependencies*:
`uv lock --script`) and `guides/scripts.md#12` (*Improving reproducibility*:
`exclude-newer` in the script's metadata). The first wasn't a candidate. The
second was candidate 13 of 30, and only the top 5 reach the model. The model
got chunks about the resolver and about running scripts in general:

| Rank | Chunk | First-stage rank |
| -: | :- | -: |
| 1 | `reference/internals/resolver.md#20` | 19 |
| 2 | `reference/internals/resolver.md#26` | 5 |
| 3 | `guides/scripts.md#3` | 3 |
| 4 | `guides/scripts.md#4` | 7 |
| 5 | `reference/internals/metadata.md#6` | 2 |

`qwen3:8b` answered with general advice about declaring dependencies in a
project or inline metadata, citing `guides/scripts.md#3`. The judge found
**all four claims supported**: faithfulness 1.0.

**Why it was classified this way:** "guides/scripts.md#12 was #13 of 30
candidates, but only the top 5 reach the model."

**What it shows:** an answer can be perfectly faithful to its chunks and still
not answer the question. Faithfulness alone would score this as a success. The
failure type catches it because retrieval is checked before the answer. A
larger k, or a reranker that matches "a year from now" to "released before a
specific date", would help.

## `false_abstain`: the answer was there, but the model said "not found"

**q027** (paraphrase): *Why does `uv pip install` complain about a missing
environment when pip would just install globally?*
[Report card](https://tenlean.github.io/rag-eval-lab/examples/report.html#a-q027)

Here reranking did its job: it moved `pip/compatibility.md#11` (*Virtual
environments by default*) from candidate 21 to first place. That chunk answers
the question directly:

> uv will always install packages into the currently active virtual
> environment, or search for a virtual environment named .venv in the current
> directory or any parent directory (even if it is not activated).
>
> This differs from pip, which will install packages into a global environment
> if no virtual environment is active […]

`qwen3:8b` replied:

> The documents do not cover why `uv pip install` complains about a missing
> environment when pip would just install globally.

**Why it was classified this way:** "The model said the documents don't
answer this, but it was given pip/compatibility.md#11, which the labels say
contain the answer."

**What it shows:** the chunk never uses the words "complain" or "missing", and
`qwen3:8b` seems to want the question's own wording before it commits to an
answer. With the same five chunks, `llama3.1:8b` (B) answered correctly and
passed. `qwen3:8b` has 3 false abstains in this run; `llama3.1:8b` has none.
Without reranking, the chunk stays at 21, outside the top 5, and q027 is a
`ranking_miss` instead: reranking fixed the retrieval, and the failure moved
on to the next stage.

## `false_answer`: answering a question the documents don't cover

**q058** (unanswerable): *How do I cache uv's downloads in Bitbucket
Pipelines?*
[Report card](https://tenlean.github.io/rag-eval-lab/examples/report.html#b-q058)

The documents describe caching in GitHub Actions and GitLab CI, but not
Bitbucket. The model got general chunks about the cache and package indexes.
`llama3.1:8b` replied, citing nothing:

> To cache uv's downloads in Bitbucket Pipelines, you can use the
> `--cache-dir` option to specify a directory where uv will store its cache.
> […] Note that the documents don't cover how to configure Bitbucket Pipelines
> to use this cache, so you may need to consult Bitbucket's documentation for
> that information.

**Why it was classified this way:** "The documents don't answer this
question, but the model answered instead of saying so."

**What it shows:** the model noticed the gap ("the documents don't cover…")
and answered anyway, instead of replying `not_found` as the prompt asks.
`qwen3:8b` (A) said "not found" and named the CI systems the documents do
cover. `llama3.1:8b` made 2 false answers out of 11 unanswerable questions,
`qwen3:8b` none.

## `invalid_citation`: citing a chunk the model was never given

**q047** (multi-chunk): *Does uv compile .pyc files when it installs
packages, and how do I turn that on?*

Neither temperature-0 run produced an invalid citation, so this example comes
from an earlier comparison: reranking off, `qwen3:8b` at its default
temperature (0.6), before `eval` fixed the sampling. It isn't in the published
report.

The model got `pip/compatibility.md#20` (*Bytecode compilation*) first, and
it holds the whole answer. The reply was right, and close to word for word:

> uv does not compile .py files to .pyc files during installation by default,
> unlike pip [c:compatibility.md#20]. To enable bytecode compilation during
> installs, you can pass the --compile-bytecode flag to uv pip install or uv
> pip sync, or set the UV_COMPILE_BYTECODE environment variable to 1
> [c:compatibility.md#20].

But it cited `compatibility.md#20`, dropping the `pip/` folder from the id.
No chunk has that id, so the citation points at nothing the model was given.

**Why it was classified this way:** "The answer cites compatibility.md#20,
which it was never given."

**What it shows:** citation checking is exact on purpose. A reader can't
follow `compatibility.md#20` back to a source, and a looser match (on the
file name alone, say) would also accept citations of chunks the model never
saw. With no valid citation left, the judge had nothing to check the claims
against, so the card also lists `unsupported_claim`. Shorter ids, such as a
number per chunk in the prompt, would leave the model less to copy wrong.

## `unsupported_claim`: a claim the cited chunk doesn't make

**q048** (multi-chunk): *What's the difference between `uv init --app` and
`uv init --lib`?*
[Report card](https://tenlean.github.io/rag-eval-lab/examples/report.html#b-q048)

`llama3.1:8b` answered in three claims, citing `concepts/projects/init.md#0`
for each. The judge accepted the first two (`--lib` makes a library; the
default is an application) and rejected the third:

> The default project for an application includes a build system and places
> source files in a dedicated `src/<project_name>/` directory, whereas a
> library project does not.

The cited chunk says the opposite:

> In both cases, uv prefers to define a build system and place source files
> in a dedicated src/<project_name>/ directory.

**Why it was classified this way:** "1 of 3 claims aren't supported by the
cited chunks, e.g. \"The default project for an application includes a build
system […]\": The chunk states that uv prefers to define a build system and
place source files in a dedicated `src/<project_name>/` directory for both
applications and libraries, but it does not explicitly say that a library
project does not include a build system."

**What it shows:** the model invented a contrast because the question asked
for a difference. The answer scores 0.667 faithfulness.

The more common form of `unsupported_claim` for `llama3.1:8b` is simpler: an
answer that **cites nothing**. 9 of its 13 `unsupported_claim`s are like q005,
where the answer is correct and close to word for word from the top chunk, but
has no citation, so none of its claims can be checked and it scores 0. That
is most of the gap in faithfulness between the two models (see the README).

## Borderline cases

The failure type is one rule applied to one judge's verdicts, so some cases
are arguable. Two from the same run:

- **q046** (`false_abstain`, `qwen3:8b`): *What are the oldest Windows and
  macOS versions that uv supports?* The model gave the macOS part, said the
  documents don't give the Windows version, and labelled the reply
  `not_found`. It had the macOS chunk, so it counts as a false abstain, but
  the Windows chunk was candidate 7 and was reranked out of the top 5: half of
  this is a ranking miss.
- **q009** (`unsupported_claim`, `qwen3:8b`): the judge rejected "It is also
  recommended for Docker builds to enhance cold-start performance in AWS
  Lambda deployments", citing a Lambda Dockerfile that sets
  `UV_COMPILE_BYTECODE=1` with the comment "to improve cold-start
  performance". That is a strict reading; another judge might accept it.
