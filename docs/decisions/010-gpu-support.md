# 010: GPU support

## Context

Decision 004 installed the CPU-only PyTorch build to keep the install small
(about 1.2 GB instead of 5–6 GB). M4 adds cross-encoder rerankers, which are
much heavier than the embedding model. The main development machine has an
NVIDIA RTX 2070 SUPER (8 GB, compute capability 7.5), and the owner asked for
the GPU to be used when present, falling back to the CPU automatically.

## Decision

- **Install PyTorch from PyPI**, which on Linux and Windows is a CUDA build
  (CUDA 13.2 for PyTorch 2.15.0, including `sm_75` for Turing GPUs) that also
  runs on machines without a GPU. macOS gets the usual CPU/MPS build. This
  supersedes the CPU-only part of decision 004.
- **Pick the device at run time.** `[compute] device` in `rag.toml` is
  `"auto"` by default: CUDA if `torch.cuda.is_available()`, otherwise the CPU.
  `"cpu"` and `"cuda"` force one; asking for CUDA without a usable GPU is an
  error, not a silent fallback.
- **Report the device.** Every eval run records and prints the device each
  model ran on, because latency numbers mean nothing without it.

## Alternatives considered

- **Keep CPU-only by default, with CUDA as an opt-in dependency group.** The
  install stays small for everyone else, but uv re-syncs the environment on
  every `uv run` using the default groups, which would silently swap the CUDA
  build back to the CPU one unless every command carried extra flags.
- **Two lockfiles or two projects.** Doubles the maintenance for one setting.
- **ONNX Runtime with the CUDA provider.** Faster start-up, but a second
  inference stack to explain and keep in sync with sentence-transformers.

## Consequences

- The virtual environment grows to about 5.6 GB on Linux, including on CI
  runners and on machines without a GPU. The uv cache in CI absorbs most of
  the repeated download.
- GPU and CPU give numerically slightly different embeddings and scores, so
  results from different devices can differ in the last decimal places, and
  occasionally swap two near-tied chunks. Runs record the device for this
  reason.
- Tests never need a GPU: device selection is tested by faking
  `torch.cuda.is_available()`.
