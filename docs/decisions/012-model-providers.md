# 012: Model providers

## Context

R11 asks for one `ChatModel` interface with two implementations, Claude
(Anthropic API) and a local model (Ollama), selected by config or flag, with
every call's tokens, latency and cost recorded, and clear errors when a
provider isn't available. SPEC says the whole system must run for free on a
local model; Claude is optional.

## Decision

- **A small interface.** `ChatModel.complete(system, user, schema)` returns a
  `ChatResponse`: the reply text, plus a `ModelCall` record (provider,
  requested model, model that actually answered, input and output tokens,
  cache tokens, latency, cost). Answering, and later the judge, depend only on
  this.
- **Official SDKs, imported in one place each.** `providers/ollama_provider.py`
  uses `ollama`, and `providers/anthropic_provider.py` uses `anthropic`. A
  test parses every source file and fails if any other module imports either
  SDK (R11.1). `create_chat_model` imports the selected provider lazily, so a
  local-only run never loads the Anthropic SDK.
- **The model lives in the provider's own section.** `[generation] provider`
  picks the provider; `[ollama] model` and `[anthropic] model` name the
  models. `--provider anthropic` therefore also switches to Claude's model,
  and `--model` overrides whichever provider is selected (R11.2).
- **Defaults:** Ollama with `qwen3:8b`, free and already pulled on the dev
  machine; Claude is configured as `claude-sonnet-5-5` at `effort = "low"`.
  The provider sections are optional, so `ingest`, `eval` and `review`, which
  never generate, don't need them.
- **Cost from configured prices.** Claude's price per million tokens (input,
  output, cache write, cache read) is set per model in `rag.toml`, not in
  code. A model without prices gets an unknown cost (`null`), never $0. Local
  calls cost $0 (R11.3).
- **Refusal fallback on.** For Claude the provider opts into server-side
  fallbacks (`fallbacks: "default"`): if Claude's safety classifiers decline
  a request, the API retries it on a model Anthropic picks. The record's
  `served_by` names the model that answered, and each model's tokens are
  priced separately. `anthropic.fallbacks = false` turns it off.
- **Clear errors (R11.5).** Each failure becomes a message saying what to do:
  - no `ANTHROPIC_API_KEY` (checked up front, since the SDK would only fail at
    the first request with a cryptic `TypeError`);
  - a rejected key, an unknown model, rate limits, timeouts, network errors;
  - Ollama not running (`ollama serve`), or the model not pulled
    (`ollama pull <model>`).
- **Ollama's context window is set explicitly** (`context_tokens = 8192`).
  Ollama silently drops the start of a prompt that doesn't fit, which would
  silently remove chunks.

## Alternatives considered

- **One OpenAI-compatible client for both.** Ollama serves an
  OpenAI-compatible API, and Anthropic offers a compatibility endpoint. It
  would save one module, but loses Claude-specific features (structured
  outputs, effort, fallbacks, cache-token usage) and adds a third SDK.
- **A framework such as LangChain or LiteLLM.** Many providers for free, but
  a large dependency to explain, and the interesting parts (cost, errors,
  schema enforcement) would be hidden in someone else's code.
- **Raw HTTP with `httpx`.** No SDK to learn, but the SDKs already give typed
  responses, typed errors and retries with backoff.
- **Model names as defaults in code.** Shorter config, but CLAUDE.md forbids
  hard-coding model names, and it would hide which model a run used.

## Consequences

- A live check against the Claude API needs a key. The provider is fully
  tested with a fake client that returns real SDK response objects and raises
  real SDK errors, so no test spends money.
- Cost is an estimate from token counts and configured prices. It doesn't
  include discounts such as batch pricing, and goes stale if prices change.
- qwen3:8b needs about 5.5 GB of GPU memory, next to about 0.6 GB for the
  embedding model and reranker; together they fit in 8 GB.
- Adding a provider means one module implementing `ChatModel` and one branch
  in `create_chat_model`.
