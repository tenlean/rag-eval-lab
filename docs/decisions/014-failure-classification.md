# 014: Failure classification

## Context

R9.1 asks for every failed question to get exactly one primary failure type
out of six: `retrieval_miss`, `ranking_miss`, `false_abstain`, `false_answer`,
`invalid_citation` and `unsupported_claim`. A question can have several
problems at once, for example a ranking miss *and* a made-up citation, so a
rule is needed to pick one, and it has to be easy to explain.

## Decision

- **The primary type is the earliest pipeline stage that went wrong:**
  retrieval, then ranking, then the decision to answer or abstain, then the
  citations, then the claims. A later stage can't be blamed for working from
  bad input: if the labelled chunks never reached the model, the model's
  answer is a symptom, not the cause.
- **Every problem found is also listed** (`problems`), so the report can show
  that a ranking miss also produced an unsupported claim.
- **Each classification has a reason** in plain words, e.g.
  "concepts/cache.md#11 was #14 of 30 candidates, but only the top 5 reach the
  model".
- **The rules**, for a question with labelled chunks (answerable):
  - `retrieval_miss`: none of the labelled chunks is among the first-stage
    top N candidates.
  - `ranking_miss`: a labelled chunk is among the N candidates, but none is
    among the k chunks given to the model.
  - `false_abstain`: a labelled chunk was given to the model, and it said
    "not found".
  - and for an unanswerable question, `false_answer`: the model answered.
  - Then, for any answered question: `invalid_citation` if it cites a chunk it
    wasn't given, and `unsupported_claim` if the judge found a claim its
    cited chunks don't support (including an answer that cites nothing).
- **N is always `rerank.candidates`**, even with reranking off: the answer
  evaluation fetches N first-stage results and keeps the top k, reranked or
  not. So `ranking_miss` means the same thing in both configurations: "a
  better ranker could have fixed this".
- **A question fails only if none of its labelled chunks reaches the model.**
  A multi-chunk question that gets some of its chunks isn't a failure here;
  recall@k still shows the shortfall.
- **Questions whose answer couldn't be generated** (a reply breaking the
  schema, a refusal, a timeout) get no type. They are counted as errors,
  left out of the metrics, and listed with the error.

## Alternatives considered

- **Most severe first** (e.g. `unsupported_claim` before `ranking_miss`,
  because a hallucination is worse for a user than a gap). Closer to user
  impact, but "severe" is a judgement call that's hard to defend, and it hides
  the root cause: the fix for a ranking miss is in retrieval, not the prompt.
- **Several types per question, no primary.** Nothing is lost, but counts no
  longer add up to the number of failed questions, and SPEC asks for exactly
  one.
- **Answer correctness against the reference answer** as a seventh type.
  Useful, but it needs another LLM judgement, and SPEC's six types don't
  include it.

## Consequences

- Retrieval failures can hide answer-stage problems in the counts. The
  `problems` list keeps them, and the report can show them.
- A labelled chunk missing from the labels (another chunk also has the
  answer) turns a correct answer into a retrieval or ranking "failure". The
  hand review in M3 looked at unlabelled top results to reduce this.
- `unsupported_claim` depends on the judge (decision 013). The other five
  types are deterministic.
