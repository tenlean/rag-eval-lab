# 013: Faithfulness judge

## Context

R8.2 asks for faithfulness: is each claim in an answer supported by the chunk
it cites? It must be judged by an LLM, with the judge prompt in the repo. R11.4
asks for the judge to have its own provider and model, and for every report to
say which judge was used, because a weaker judge gives less trustworthy scores.
Only local models are available for this project's benchmarks, so the judge
will in practice be a small local model.

## Decision

- **A `[judge]` section** names the judge's provider and model, apart from
  `[generation]`. Its other settings (Ollama's context size, Claude's effort
  and prices) come from that provider's section, so `[judge] provider =
  "anthropic"` works without repeating them. The default is `qwen3:8b` through
  Ollama: the only model pulled when this was built.
- **One call per answer.** The judge gets the chunks the answer validly cites,
  the question, and the answer with its citations. It splits the answer into
  claims and returns JSON: for each claim, the claim, a one-sentence reason,
  and `supported: true/false`. The prompt is
  `src/rag_eval_lab/prompts/judge.md`, and its hash is saved with each run.
- **Reason before verdict.** The schema puts `reason` before `supported`, so
  the model writes its justification before committing to an answer. With
  constrained JSON output, the field order is the order of generation.
- **Claims are checked against all the cited chunks**, not just the one next
  to the claim. Models often cite once per sentence group or paragraph, and a
  per-sentence check would mark those answers unfaithful when they are not.
- **Faithfulness = supported claims / claims**, per answer, averaged over
  answers (each answer counts equally).
- **An answer that cites no chunk it was given isn't sent to the judge.**
  Nothing supports it, so its faithfulness is 0. An answer where the judge
  finds no claims has undefined faithfulness and is left out of the average.
- **Reports name the judge**, and say so when the judge is the same model
  that wrote the answers, since a model may grade its own writing too kindly.

## Alternatives considered

- **Per-sentence attribution:** check each sentence only against the chunks
  cited in that sentence. Stricter and closer to the letter of R8.2, but it
  penalizes a common, honest citation style and needs reliable sentence
  splitting. Recorded as a possible stricter mode.
- **One call per claim:** a separate, simpler question for each claim ("does
  this chunk support this statement?"). Easier for a small judge, but it needs
  a separate step to extract claims, and several times as many calls.
- **No LLM: word overlap or an NLI model** between each sentence and its
  chunk. Cheap and deterministic, but overlap misses paraphrase, and an NLI
  model is one more model to download and explain. SPEC asks for an LLM judge.
- **A 1–5 faithfulness score per answer.** Simpler output, but harder to
  explain and to turn into a failure type; per-claim verdicts also give the
  report a concrete unsupported claim to show.

## Consequences

- Faithfulness is only as good as the judge. With `qwen3:8b` judging its own
  answers, scores are probably optimistic; the report says so every time. A
  stronger judge is one line in `[judge]`.
- Checking against all cited chunks means an answer can attach a citation to
  the wrong sentence without losing points.
- Each answered question costs a second model call. Locally that roughly
  doubles evaluation time; with Claude it adds cost, which runs record.
- Claim splitting is done by the judge, so the number of claims per answer can
  vary between judges and between runs.
