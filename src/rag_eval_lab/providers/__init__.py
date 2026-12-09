"""Model providers: Claude through the Anthropic API, and local models through Ollama.

`create_chat_model` (answers) and `create_judge_model` (faithfulness checks)
are the only ways the rest of the system gets a model. The provider modules are
imported only when selected, so a local-only setup never loads the Anthropic
SDK and vice versa.
"""

from rag_eval_lab.config import AnthropicSettings, OllamaSettings, ProviderName, Settings
from rag_eval_lab.providers.base import ChatModel, ProviderUnavailableError


def create_chat_model(settings: Settings) -> ChatModel:
    """The answer model: `generation.provider`, configured from that provider's section."""
    provider = settings.generation.provider
    section = settings.ollama if provider == "ollama" else settings.anthropic
    if section is None:
        raise ProviderUnavailableError(
            f"generation.provider is {provider!r}, but rag.toml has no [{provider}] section "
            "naming its model."
        )
    return _create(provider, section.model, settings)


def create_judge_model(settings: Settings) -> ChatModel:
    """The judge (R11.4): `judge.provider` and `judge.model`, with the rest of the
    provider's settings taken from its section, or its defaults if there is none."""
    if settings.judge is None:
        raise ProviderUnavailableError(
            "rag.toml has no [judge] section naming the model that checks answers for faithfulness."
        )
    return _create(settings.judge.provider, settings.judge.model, settings)


def _create(provider: ProviderName, model: str, settings: Settings) -> ChatModel:
    if provider == "ollama":
        from rag_eval_lab.providers.ollama_provider import OllamaChatModel

        ollama = settings.ollama or OllamaSettings(model=model)
        return OllamaChatModel(ollama.model_copy(update={"model": model}), settings.generation)
    from rag_eval_lab.providers.anthropic_provider import AnthropicChatModel

    anthropic = settings.anthropic or AnthropicSettings(model=model)
    return AnthropicChatModel(anthropic.model_copy(update={"model": model}), settings.generation)
