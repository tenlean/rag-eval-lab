"""Choose where neural models run: an NVIDIA GPU when usable, otherwise the CPU.

See docs/decisions/010-gpu-support.md.
"""

import sys

from rag_eval_lab.config import DeviceSetting


class DeviceError(Exception):
    """Raised when a GPU is required but none is usable."""


class GpuOutOfMemoryError(DeviceError):
    """Raised when a model doesn't fit in the GPU memory that is currently free."""


GPU_MEMORY_HINT = (
    "Another program may be using the GPU (check `nvidia-smi`, e.g. a local LLM server). "
    'Free some GPU memory, or set [compute] device = "cpu" in rag.toml.'
)


def resolve_device(requested: DeviceSetting) -> str:
    """Turn the configured setting into a concrete device: "cuda" or "cpu"."""
    if requested == "cpu":
        return "cpu"
    # Imported here because loading PyTorch takes seconds.
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise DeviceError(
            'rag.toml asks for device = "cuda", but PyTorch cannot use a GPU here '
            "(no NVIDIA GPU, driver too old, or a CPU-only PyTorch build). "
            'Use device = "auto" to fall back to the CPU.'
        )
    return "cpu"


def describe_device(device: str) -> str:
    """A human-readable device name for reports, e.g. "cuda (NVIDIA GeForce RTX 2070 SUPER)"."""
    if device != "cuda":
        return device
    import torch

    return f"cuda ({torch.cuda.get_device_name(0)})"


def release_cached_gpu_memory() -> None:
    """Hand back GPU memory PyTorch has cached but isn't using.

    PyTorch keeps freed GPU memory for reuse. After reranking every question in
    every mode that is several hundred MB, enough to stop a local model server
    such as Ollama from fitting its model on an 8 GB GPU. Does nothing if
    PyTorch was never loaded or there is no GPU.
    """
    if "torch" not in sys.modules:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
