# 011: Answer format, citations and abstention

## Context

R6 asks for answers that use only the retrieved chunks, cite chunk IDs inline
(`[c:guide.md#12]`), say "not found in the documents" instead of guessing,
and have every citation checked afterwards. The same format has to work for
a small local model (qwen3:8b through Ollama) and for Claude, and M6 has to
be able to score abstention precision and recall from it automatically.

## Decision

- **The model replies with JSON: `{"status": "answered" | "not_found",
  "answer": "..."}`.** Both providers enforce the schema while generating:
  Ollama through its `format` parameter, Claude through structured outputs
  (`output_config.format`). Whether the model abstained is a field, not a
  phrase to search for.
- **Citations stay inline in the answer text** as `[c:<chunk id>]`, one id
  per bracket. That is what R6.1 asks for, and it keeps each citation next to
  the sentence it supports, which M6's faithfulness check needs. The parser
  also accepts `[c:a, c:b]` and `[c:a; b]`, because models sometimes write
  them that way.
- **Citations are checked against the chunks actually sent.** Each distinct
  cited id is recorded with `valid: true/false`. Invalid ones stay in the
  answer and are flagged (R6.3); an answer that cites nothing is flagged as
  well, since it can't be checked.
- **The prompt gives each chunk its id and heading path** in a
  `<chunk id="..." heading="...">` element, followed by the question. The
  system prompt lives in `src/rag_eval_lab/prompts/answer.md`, and its hash
  is stored with every answer, so results from different prompt versions can
  be told apart.
- **No chunks, no call.** If retrieval returns nothing, the answer is
  `not_found` without asking the model.
- **Every answer is a record** (R6.4): question, status, text, citations, the
  chunk ids with a hash of each text, the retrieval mode, k and reranker, the
  prompt hash, and the model call (provider, model, tokens, latency, cost).

## Alternatives considered

- **Plain text, with a fixed "not found" sentence.** Simplest, but detecting
  abstention by string matching is fragile: an 8B model paraphrases it, or
  mixes it with a partial answer.
- **Claude's built-in Citations feature** (documents with
  `citations: {enabled: true}`). Its citations point at exact character
  ranges, which is stronger than chunk ids, but it only exists for Claude, and
  it can't be combined with structured outputs. The two providers would then
  produce different formats.
- **A separate list of citations in the JSON**, e.g. `"sources": [...]`.
  Easier to parse, but loses which sentence each source supports.
- **Abstaining on a retrieval-score threshold.** Cheap, but scores aren't
  comparable across modes or questions, and a high-scoring chunk on a related
  topic still may not contain the answer. Only a model that reads the chunk
  can tell.

## Consequences

- A reply that doesn't match the schema raises an `AnswerError` that quotes
  it. With constrained generation on both providers this shouldn't happen,
  but a provider without schema support would hit it.
- A citation is a claim that a chunk supports a sentence. Checking that it is
  a chunk the model saw (R6.3) is cheap and done here; checking that the
  chunk really supports the sentence (faithfulness, R8.2) needs an LLM judge
  and comes in M6.
- Chunk ids that contain `]`, `,` or `;` would break the citation parser.
  Ids are `<path>#<index>`, and no path in the corpus contains those.
