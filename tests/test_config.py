"""Tests for loading settings from rag.toml (N2)."""

from pathlib import Path

import pytest

from rag_eval_lab.config import ConfigError, Sampling, load_settings

REPO_ROOT = Path(__file__).resolve().parent.parent


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "rag.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_repository_config_is_valid() -> None:
    """The rag.toml committed to the repo must always load (N2)."""
    settings = load_settings(REPO_ROOT / "rag.toml")

    assert settings.chunking.chunk_size > settings.chunking.chunk_overlap


def test_values_are_read_from_file(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        '[paths]\nindex_dir = "out"\n[chunking]\nchunk_size = 300\nchunk_overlap = 20\n'
        '[embedding]\nmodel = "some/model"\n',
    )

    settings = load_settings(path)

    assert settings.paths.index_dir == Path("out")
    assert settings.chunking.chunk_size == 300
    assert settings.chunking.chunk_overlap == 20


def test_missing_optional_sections_use_defaults(tmp_path: Path) -> None:
    settings = load_settings(write_config(tmp_path, '[embedding]\nmodel = "some/model"\n'))

    assert settings.chunking.chunk_size == 1000
    assert settings.embedding.batch_size == 32


def test_embedding_model_must_be_configured(tmp_path: Path) -> None:
    """The model name lives only in rag.toml, never as a default in code."""
    with pytest.raises(ConfigError, match="embedding"):
        load_settings(write_config(tmp_path, ""))


def test_overrides_replace_file_values_and_ignore_none(tmp_path: Path) -> None:
    """CLI flags override the file; unset flags (None) leave it alone (N2)."""
    path = write_config(
        tmp_path,
        '[chunking]\nchunk_size = 300\nchunk_overlap = 20\n[embedding]\nmodel = "some/model"\n',
    )

    settings = load_settings(path, {"chunking": {"chunk_size": 500, "chunk_overlap": None}})

    assert settings.chunking.chunk_size == 500
    assert settings.chunking.chunk_overlap == 20


def test_overlap_must_be_smaller_than_size(tmp_path: Path) -> None:
    path = write_config(tmp_path, "[chunking]\nchunk_size = 100\nchunk_overlap = 100\n")

    with pytest.raises(ConfigError, match="chunk_overlap"):
        load_settings(path)


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    """A typo in rag.toml should fail loudly, not fall back to a default."""
    path = write_config(tmp_path, "[chunking]\nchunk_sise = 300\n")

    with pytest.raises(ConfigError, match="chunk_sise"):
        load_settings(path)


def test_missing_file_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.toml")


def test_malformed_toml_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Could not parse"):
        load_settings(write_config(tmp_path, "[chunking\n"))


def test_generation_settings_are_read_per_provider(tmp_path: Path) -> None:
    """R11.2: the provider is a config value, and each provider names its own model."""
    path = write_config(
        tmp_path,
        '[embedding]\nmodel = "some/model"\n'
        '[generation]\nprovider = "anthropic"\nmax_tokens = 1000\n'
        '[ollama]\nmodel = "local-model"\n'
        '[anthropic]\nmodel = "claude-model"\neffort = "medium"\n'
        '[anthropic.prices."claude-model"]\ninput = 1.0\noutput = 5.0\n'
        "cache_write = 1.25\ncache_read = 0.1\n",
    )

    settings = load_settings(path)

    assert settings.generation.provider == "anthropic"
    assert settings.generation.max_tokens == 1000
    assert settings.ollama is not None and settings.ollama.model == "local-model"
    assert settings.anthropic is not None and settings.anthropic.effort == "medium"
    assert settings.anthropic.prices["claude-model"].output == 5.0


def test_generation_sections_are_optional_for_retrieval_only_use(tmp_path: Path) -> None:
    """ingest, eval and review never call a model, so they don't need provider settings."""
    settings = load_settings(write_config(tmp_path, '[embedding]\nmodel = "some/model"\n'))

    assert settings.generation.provider == "ollama"
    assert settings.ollama is None


def test_unknown_provider_is_rejected(tmp_path: Path) -> None:
    path = write_config(
        tmp_path, '[embedding]\nmodel = "some/model"\n[generation]\nprovider = "openai"\n'
    )

    with pytest.raises(ConfigError, match="provider"):
        load_settings(path)


def test_judge_has_its_own_provider_and_model(tmp_path: Path) -> None:
    """R11.4: the judge is configured apart from the answer model."""
    path = write_config(
        tmp_path,
        '[embedding]\nmodel = "some/model"\n'
        '[generation]\nprovider = "anthropic"\n'
        '[judge]\nprovider = "ollama"\nmodel = "judge-model"\n',
    )

    judge = load_settings(path).judge

    assert judge is not None
    assert (judge.provider, judge.model) == ("ollama", "judge-model")


def test_eval_sampling_is_configurable(tmp_path: Path) -> None:
    """R8.4: eval runs can fix the temperature and seed, so a rerun gives the same results."""
    path = write_config(
        tmp_path,
        '[embedding]\nmodel = "some/model"\n[eval.sampling]\ntemperature = 0.0\nseed = 7\n',
    )

    sampling = load_settings(path).eval.sampling

    assert (sampling.temperature, sampling.seed) == (0.0, 7)


def test_eval_sampling_defaults_to_the_models_own(tmp_path: Path) -> None:
    settings = load_settings(write_config(tmp_path, '[embedding]\nmodel = "some/model"\n'))

    assert settings.eval.sampling == Sampling()
    assert (Sampling().temperature, Sampling().seed) == (None, None)


def test_negative_temperature_is_rejected(tmp_path: Path) -> None:
    path = write_config(
        tmp_path, '[embedding]\nmodel = "some/model"\n[eval.sampling]\ntemperature = -0.1\n'
    )

    with pytest.raises(ConfigError, match="temperature"):
        load_settings(path)


def test_repository_config_makes_eval_repeatable() -> None:
    """R8.5: the committed rag.toml fixes the temperature and seed for eval runs."""
    sampling = load_settings(REPO_ROOT / "rag.toml").eval.sampling

    assert sampling.temperature == 0.0
    assert sampling.seed is not None


def test_extends_takes_settings_from_another_file_and_changes_some(tmp_path: Path) -> None:
    """A variant config names only what differs; tables merge key by key."""
    write_config(
        tmp_path,
        '[embedding]\nmodel = "some/model"\n'
        '[rerank]\nenabled = true\nmodel = "some/reranker"\ncandidates = 40\n',
    )
    variants = tmp_path / "configs"
    variants.mkdir()
    variant = variants / "no-rerank.toml"
    variant.write_text('extends = "../rag.toml"\n[rerank]\nenabled = false\n', encoding="utf-8")

    settings = load_settings(variant)

    assert settings.embedding.model == "some/model"
    assert settings.rerank.enabled is False
    assert (settings.rerank.model, settings.rerank.candidates) == ("some/reranker", 40)


def test_extends_can_chain(tmp_path: Path) -> None:
    write_config(tmp_path, '[embedding]\nmodel = "some/model"\n[retrieval]\nk = 3\n')
    (tmp_path / "middle.toml").write_text(
        'extends = "rag.toml"\n[retrieval]\nmode = "bm25"\n', encoding="utf-8"
    )
    (tmp_path / "top.toml").write_text(
        'extends = "middle.toml"\n[retrieval]\nk = 7\n', encoding="utf-8"
    )

    retrieval = load_settings(tmp_path / "top.toml").retrieval

    assert (retrieval.mode, retrieval.k) == ("bm25", 7)


def test_extends_loop_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "a.toml").write_text('extends = "b.toml"\n', encoding="utf-8")
    (tmp_path / "b.toml").write_text('extends = "a.toml"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="in a loop"):
        load_settings(tmp_path / "a.toml")


def test_extends_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, 'extends = "base.toml"\n')

    with pytest.raises(ConfigError, match=r"not found: .*base\.toml"):
        load_settings(path)


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs").glob("*.toml")), ids=str)
def test_example_configs_are_valid(path: Path) -> None:
    """The variant configs in configs/ must keep loading as rag.toml changes."""
    load_settings(path)
