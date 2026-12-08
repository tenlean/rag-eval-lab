"""Load Hugging Face models from the local cache first, downloading only on a miss.

Trying the cache first means queries never wait on, or need, the network once
a model has been downloaded.
"""

from collections.abc import Callable

from rag_eval_lab.devices import GPU_MEMORY_HINT, GpuOutOfMemoryError


class ModelLoadError(Exception):
    """Raised when a model is neither cached nor downloadable."""


def load_cache_first[ModelT](
    constructor: Callable[..., ModelT], name: str, device: str, kind: str
) -> ModelT:
    """Build `constructor(name, device=...)` from the cache, or download it if missing.

    `kind` names the model in error messages, e.g. "embedding" or "reranker".
    """
    # Hide the "Loading weights" bar; transformers ships this function without type hints.
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()  # type: ignore[no-untyped-call]
    import torch

    try:
        return constructor(name, device=device, local_files_only=True)
    except OSError:
        pass  # not cached yet
    except torch.OutOfMemoryError as error:
        raise GpuOutOfMemoryError(
            f"Not enough free GPU memory to load the {kind} model {name!r}. {GPU_MEMORY_HINT}"
        ) from error
    try:
        return constructor(name, device=device)
    except torch.OutOfMemoryError as error:
        raise GpuOutOfMemoryError(
            f"Not enough free GPU memory to load the {kind} model {name!r}. {GPU_MEMORY_HINT}"
        ) from error
    except OSError as error:
        raise ModelLoadError(
            f"Could not load {kind} model {name!r}. The first run downloads it from "
            f"Hugging Face, so check your internet connection and the model name in "
            f"rag.toml. ({error})"
        ) from error
