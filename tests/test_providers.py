"""Tests for choosing a provider (R11.1, R11.2, R11.5)."""

import ast
from pathlib import Path

import pytest

from rag_eval_lab.config import Settings
from rag_eval_lab.providers import create_chat_model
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
