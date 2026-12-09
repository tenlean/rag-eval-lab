# 016: Repeatable eval runs

## Context

`qwen3:8b` samples at temperature 0.6 by default, and `eval` didn't set a
temperature for the answer model or the judge. Running the same configuration
twice in M6 gave identical retrieval and the same answered/not-found decision
on every question, but 30 of the 60 answers were worded differently, and the
judge's verdicts moved with them: `unsupported_claim` went from 7 to 2 and
faithfulness from 0.913 to 0.959. A difference of that size between two
configurations in `eval --compare` could be sampling noise, so it couldn't be
trusted.

## Decision

- **`[eval.sampling]` sets the temperature and seed** the answer model and the
  judge use during `eval`. `rag.toml` sets temperature 0 (always the most
  likely next token) and seed 42 (fixing any randomness left). A key that's
  left out keeps the model's own default.
- **Only `eval` uses it.** `ask` keeps the model's defaults, which the model's
  authors tuned for answer quality.
- **Ollama gets both as request options.** Current Claude models reject a
  temperature and have no seed, so the Anthropic provider never sends them.
- **Each run starts with the Ollama models unloaded.** Temperature 0 alone
  wasn't enough: two back-to-back runs still gave 11 different answers out of
  60. Ollama's server (llama.cpp's `llama-server`) keeps recent prompts in a
  RAM cache while the model is loaded. The second run restored the first
  run's prompts from that cache and computed only their last token, while the
  first run computed every prompt in full. The arithmetic differs slightly
  between the two, enough to tip some greedy choices. Replaying q002's exact
  request gave one reply with the model freshly loaded and the other with its
  prompt cached. So `eval` now calls `reset()` on both models before the first
  question; for Ollama that unloads the model, which empties the cache.
- **Every model reports the sampling it actually used**, the results file
  saves it with the run, and every summary and comparison prints it, e.g.
  "Sampling: temperature 0, seed 42 for the answers and the judge." A Claude
  run says "the model's defaults (reruns may differ)" instead of claiming a
  setting that wasn't applied.

## Alternatives considered

- **Average several runs at the model's default temperature.** It measures the
  configuration as `ask` uses it, with error bars, but costs 12 minutes per
  run per configuration on this GPU. Fixed sampling makes one run enough to
  compare configurations, and averaging stays possible later.
- **Put the setting in `[generation]`, so `ask` uses it too.** `ask` and
  `eval` would then behave the same, but `ask` would lose the sampling the
  model is tuned for, for no benefit to a single answer.
- **Turn the prompt cache off** (`--cache-ram 0`). That's a flag for the
  server, which Ollama starts itself and doesn't expose, and it would slow
  down every other use of Ollama on the machine. Unloading costs one model
  load (a few seconds) per run.
- **Set the temperature in each provider's section.** The same model would
  then sample the same way as answer model and as judge, but it's a property
  of the run, not of the model, so it lives with the other `eval` settings.

## Consequences

- Two runs that start the same way give the same answers and verdicts, so a
  difference in `eval --compare` comes from the configuration. Of four runs
  of `rag.toml`, the two that started with the model unloaded and 32 of 37
  layers on the GPU matched on all 60 answers and every verdict (the README
  has the table).
- Greedy decoding can differ from what users of `ask` see: an answer that
  sampling would sometimes get right is now either always right or always
  wrong. `eval` measures the most likely behaviour, not the spread.
- Repeatability holds for the same model build, Ollama version and GPU, and
  the same number of layers on the GPU. On an 8 GB card Ollama decides that
  number from the memory free when the model loads. One run got 33 layers
  instead of 32, which changed the wording of 12 answers and flipped one
  question between `unsupported_claim` and passed. Pinning the layer count
  (Ollama's `num_gpu`) would remove that, but the model would fail to load
  whenever less memory is free, so it isn't done here.
- `eval` unloads the model from Ollama when it starts, so another program
  using the same model at that moment has to wait for it to load again.
- Claude runs stay unrepeatable; their reports say so.
