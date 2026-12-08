"""Tests for choosing where neural models run (decision 010)."""

from pathlib import Path

import pytest
import torch
from fakes import FakeEmbedder
from helpers import make_settings

from rag_eval_lab import loading
from rag_eval_lab.config import ComputeSettings, DeviceSetting
from rag_eval_lab.devices import DeviceError, describe_device, resolve_device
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
