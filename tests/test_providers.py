"""Tests for choosing a provider (R11.1, R11.2, R11.4, R11.5)."""

import ast
from pathlib import Path

import pytest

from rag_eval_lab.config import Sampling, Settings
from rag_eval_lab.providers import create_chat_model, create_judge_model
from rag_eval_lab.providers.anthropic_provider import AnthropicChatModel
from rag_eval_lab.providers.base import ProviderUnavailableError
from rag_eval_lab.providers.ollama_provider import OllamaChatModel

SOURCE_DIR = Path(__file__).resolve().parent.parent / "src" / "rag_eval_lab"
PROVIDER_SDKS = {"anthropic", "ollama"}
PROVIDER_MODULES = {
    SOURCE_DIR / "providers" / "anthropic_provider.py",
    SOURCE_DIR / "providers" / "ollama_provider.py",
}


def settings(provider: str, **sections: dict[str, object]) -> Settings:
    return Settings.model_validate(
        {"embedding": {"model": "m"}, "generation": {"provider": provider}, **sections}
    )


def test_provider_is_chosen_by_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """R11.2: the same code gets a different provider from a config change alone."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    sections = {"ollama": {"model": "local"}, "anthropic": {"model": "claude"}}

    local = create_chat_model(settings("ollama", **sections))
    claude = create_chat_model(settings("anthropic", **sections))

    assert isinstance(local, OllamaChatModel)
    assert (local.provider, local.model) == ("ollama", "local")
    assert isinstance(claude, AnthropicChatModel)
    assert (claude.provider, claude.model) == ("anthropic", "claude")


@pytest.mark.parametrize("provider", ["ollama", "anthropic"])
def test_selected_provider_needs_its_section(provider: str) -> None:
    """R11.5: a provider with no model configured is a clear error."""
    with pytest.raises(ProviderUnavailableError, match=rf"no \[{provider}\] section"):
        create_chat_model(settings(provider))


def test_judge_model_is_chosen_apart_from_the_answer_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R11.4: Claude can answer while a local model judges, or the other way round,
    and the judge keeps its provider's other settings."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    config = settings(
        "anthropic",
        ollama={"model": "local", "context_tokens": 4096},
        anthropic={"model": "claude"},
        judge={"provider": "ollama", "model": "local-judge"},
    )

    answerer = create_chat_model(config)
    judge = create_judge_model(config)

    assert (answerer.provider, answerer.model) == ("anthropic", "claude")
    assert isinstance(judge, OllamaChatModel)
    assert (judge.provider, judge.model) == ("ollama", "local-judge")
    assert judge._settings.context_tokens == 4096


def test_judge_provider_does_not_need_its_own_section(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    config = settings(
        "ollama", ollama={"model": "local"}, judge={"provider": "anthropic", "model": "claude"}
    )

    judge = create_judge_model(config)

    assert (judge.provider, judge.model) == ("anthropic", "claude")


def test_sampling_reaches_local_models_but_not_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    """R8.4: eval's temperature and seed reach both local models; Claude models accept
    neither, so a Claude model reports its default sampling instead of pretending."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fixed = Sampling(temperature=0.0, seed=42)
    local = settings("ollama", ollama={"model": "local"}, judge={"model": "local"})
    claude = settings("anthropic", anthropic={"model": "claude"}, judge={"model": "local"})

    assert create_chat_model(local, fixed).sampling == fixed
    assert create_judge_model(local, fixed).sampling == fixed
    assert create_chat_model(local).sampling == Sampling()
    assert create_chat_model(claude, fixed).sampling == Sampling()


def test_claude_has_no_gpu_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    model = create_chat_model(settings("anthropic", anthropic={"model": "claude"}))

    assert model.placement() is None


def test_missing_judge_section_is_a_clear_error() -> None:
    with pytest.raises(ProviderUnavailableError, match=r"no \[judge\] section"):
        create_judge_model(settings("ollama", ollama={"model": "local"}))


def test_judge_without_an_api_key_explains_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """R11.5: a Claude judge needs a key just like a Claude answer model."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config = settings("ollama", judge={"provider": "anthropic", "model": "claude"})

    with pytest.raises(ProviderUnavailableError, match="ANTHROPIC_API_KEY isn't set"):
        create_judge_model(config)


def test_only_provider_modules_import_a_provider_sdk() -> None:
    """R11.1: nothing outside the provider modules imports anthropic or ollama."""
    offenders = []
    for path in SOURCE_DIR.rglob("*.py"):
        if path in PROVIDER_MODULES:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            if any(name.split(".")[0] in PROVIDER_SDKS for name in names):
                offenders.append(f"{path.relative_to(SOURCE_DIR)}:{node.lineno}")

    assert offenders == []
