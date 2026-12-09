"""Tests for choosing where neural models run (decision 010)."""

import sys
from pathlib import Path

import pytest
import torch
from fakes import FakeEmbedder, FakeReranker
from helpers import make_settings

from rag_eval_lab import loading
from rag_eval_lab.config import ComputeSettings, DeviceSetting, Settings
from rag_eval_lab.devices import (
    DeviceError,
    GpuOutOfMemoryError,
    describe_device,
    release_cached_gpu_memory,
    resolve_device,
)
from rag_eval_lab.hub import load_cache_first
from rag_eval_lab.loading import ModelLoader


def fake_gpu(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)


@pytest.mark.parametrize(
    ("requested", "gpu", "expected"),
    [("auto", True, "cuda"), ("auto", False, "cpu"), ("cpu", True, "cpu"), ("cuda", True, "cuda")],
)
def test_device_resolution(
    monkeypatch: pytest.MonkeyPatch, requested: DeviceSetting, gpu: bool, expected: str
) -> None:
    """ "auto" uses the GPU when usable and falls back to the CPU; explicit settings win."""
    fake_gpu(monkeypatch, gpu)

    assert resolve_device(requested) == expected


def test_requiring_cuda_without_a_gpu_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gpu(monkeypatch, False)

    with pytest.raises(DeviceError, match='Use device = "auto"'):
        resolve_device("cuda")


def test_cpu_is_described_plainly() -> None:
    assert describe_device("cpu") == "cpu"


def test_loader_builds_the_embedder_once_on_the_resolved_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def create(settings: object, device: str) -> FakeEmbedder:
        calls.append(device)
        return FakeEmbedder()

    monkeypatch.setattr(loading, "create_embedder", create)
    settings = make_settings(tmp_path).model_copy(update={"compute": ComputeSettings(device="cpu")})
    models = ModelLoader(settings)

    assert models.devices() == {}  # nothing loaded yet, nothing reported
    first = models.embedder()
    assert models.embedder() is first
    assert calls == ["cpu"]
    assert models.devices() == {"embedding": "cpu"}


# --- Running out of GPU memory ------------------------------------------------


def test_out_of_memory_while_loading_is_a_clear_error() -> None:
    def no_room(name: str, device: str, local_files_only: bool = False) -> None:
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")

    expected = r"Not enough free GPU memory to load the reranker model 'big/model'\..*nvidia-smi"
    with pytest.raises(GpuOutOfMemoryError, match=expected):
        load_cache_first(no_room, "big/model", "cuda", "reranker")


def gpu_settings(tmp_path: Path, device: DeviceSetting) -> Settings:
    return make_settings(tmp_path).model_copy(update={"compute": ComputeSettings(device=device)})


def fits_only_on_cpu(settings: object, device: str) -> FakeReranker:
    if device == "cuda":
        raise GpuOutOfMemoryError("Not enough free GPU memory.")
    return FakeReranker()


def test_auto_falls_back_to_the_cpu_when_a_model_does_not_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Decision 010: "auto" uses the GPU when it can, the CPU otherwise, and says so."""
    fake_gpu(monkeypatch, True)
    monkeypatch.setattr(loading, "create_reranker", fits_only_on_cpu)
    models = ModelLoader(gpu_settings(tmp_path, "auto"))

    models.reranker()

    assert models.devices() == {"reranker": "cpu"}
    assert "Using the CPU for the reranker model instead" in caplog.text


def test_forcing_cuda_never_falls_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_gpu(monkeypatch, True)
    monkeypatch.setattr(loading, "create_reranker", fits_only_on_cpu)
    models = ModelLoader(gpu_settings(tmp_path, "cuda"))

    with pytest.raises(GpuOutOfMemoryError):
        models.reranker()


def test_releasing_gpu_memory_without_pytorch_loaded_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU-only run never pays for importing PyTorch just to release memory."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    release_cached_gpu_memory()

    assert "torch" not in sys.modules
