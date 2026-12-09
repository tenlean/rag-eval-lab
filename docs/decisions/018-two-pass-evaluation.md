# 018: Answering and judging in two passes

## Context

M7 compares `qwen3:8b` and `llama3.1:8b` as answer models, both judged by
`qwen3:8b`. Each needs about 6 GB, and the GPU has 8 GB, so they can't be
loaded together. `eval` used to judge each answer right after writing it.
With different answer and judge models, Ollama would then unload one and load
the other twice per question: 120 model loads of several seconds each for
60 questions, and a different GPU/CPU split each time (see decision 016).

## Decision

`evaluate_answers` runs two passes:

1. **Answer pass:** retrieve and answer every question with the answer model.
2. **Judge pass:** judge every answer and classify every question with the
   judge.

Before each pass, both models are unloaded, so each pass starts with an empty
prompt cache and the GPU free for the one model it needs. Each model is then
loaded once per run, and its share of GPU memory is recorded after its pass.
The same two passes run when one model does both jobs, so there is one code
path.

## Alternatives considered

- **Two passes only when the models differ.** Saves one model load when
  `qwen3:8b` both answers and judges, but gives two code paths, and the judge
  pass would then start with the answer pass's prompts in Ollama's cache.
- **Keep one pass and let Ollama swap.** No code change, but much slower and
  less repeatable.
- **Run the judge on the CPU.** Both models could stay loaded, but an 8B
  model is many times slower on the CPU than on the GPU.

## Consequences

- Progress is printed per pass (`answer [12/60] ...`, then
  `judge [12/60] ...`). A question's failure type is only known in the second
  pass.
- The answers and their chunk texts are kept in memory between the passes.
  That's a few hundred kilobytes for 60 questions.
- If the judge's provider becomes unavailable during the judge pass, the
  answers already written are lost with the run, as before.
