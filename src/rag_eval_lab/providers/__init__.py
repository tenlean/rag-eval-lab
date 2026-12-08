"""Model providers: Claude through the Anthropic API, and local models through Ollama.

`create_chat_model` is the only way the rest of the system gets a model. The
provider modules are imported only when selected, so a local-only setup never
loads the Anthropic SDK and vice versa.
"""

from rag_eval_lab.config import Settings
from rag_eval_lab.providers.base import ChatModel, ProviderUnavailableError


def create_chat_model(settings: Settings) -> ChatModel:
    """The model for `generation.provider`, configured from that provider's section."""
    generation = settings.generation
    if generation.provider == "ollama":
        if settings.ollama is None:
            raise _missing_section("ollama")
        from rag_eval_lab.providers.ollama_provider import OllamaChatModel

        return OllamaChatModel(settings.ollama, generation)
    if settings.anthropic is None:
        raise _missing_section("anthropic")
    from rag_eval_lab.providers.anthropic_provider import AnthropicChatModel

    return AnthropicChatModel(settings.anthropic, generation)


def _missing_section(provider: str) -> ProviderUnavailableError:
    return ProviderUnavailableError(
        f"generation.provider is {provider!r}, but rag.toml has no [{provider}] section "
        "naming its model."
    )
