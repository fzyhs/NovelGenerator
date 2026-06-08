import pytest

from src.adapters.embedding import (
    BaseEmbeddingAdapter,
    EmbeddingAdapterFactory,
    LocalEmbeddingAdapter,
    OllamaEmbeddingAdapter,
    OpenAIEmbeddingAdapter,
)
from src.core.models import EmbeddingConfig


def test_factory_create_openai():
    config = EmbeddingConfig(
        provider="openai",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model_name="text-embedding-ada-002",
    )
    adapter = EmbeddingAdapterFactory.create(config)
    assert isinstance(adapter, OpenAIEmbeddingAdapter)
    assert adapter.config is config


def test_factory_create_ollama():
    config = EmbeddingConfig(
        provider="ollama",
        api_key="",
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
    )
    adapter = EmbeddingAdapterFactory.create(config)
    assert isinstance(adapter, OllamaEmbeddingAdapter)
    assert adapter.config is config


def test_factory_local_registered():
    """LocalEmbeddingAdapter 应该已注册为 'local'"""
    assert "local" in EmbeddingAdapterFactory._registry
    assert EmbeddingAdapterFactory._registry["local"] is LocalEmbeddingAdapter


def test_factory_local_requires_sentence_transformers():
    """如果 sentence-transformers 未安装，应该抛出 ImportError"""
    config = EmbeddingConfig(
        provider="local",
        model_name="all-MiniLM-L6-v2",
    )
    try:
        adapter = EmbeddingAdapterFactory.create(config)
        assert isinstance(adapter, LocalEmbeddingAdapter)
    except ImportError as e:
        assert "sentence-transformers" in str(e)


def test_factory_none_provider():
    """provider='none' 不在工厂注册表中，应该抛出 ValueError"""
    config = EmbeddingConfig(provider="none")
    with pytest.raises(ValueError, match="Unknown provider: none"):
        EmbeddingAdapterFactory.create(config)


def test_factory_unknown_provider():
    config = EmbeddingConfig(
        provider="unknown",
        api_key="key",
        base_url="http://localhost",
        model_name="model",
    )
    with pytest.raises(ValueError, match="Unknown provider: unknown"):
        EmbeddingAdapterFactory.create(config)


def test_factory_register_custom():
    class CustomAdapter(BaseEmbeddingAdapter):
        async def embed_documents(self, texts):
            return [[0.0] * 3 for _ in texts]

        async def embed_query(self, query):
            return [0.0] * 3

    EmbeddingAdapterFactory.register("custom", CustomAdapter)
    config = EmbeddingConfig(
        provider="custom",
        api_key="",
        base_url="",
        model_name="custom-model",
    )
    adapter = EmbeddingAdapterFactory.create(config)
    assert isinstance(adapter, CustomAdapter)


def test_embedding_config_defaults():
    """EmbeddingConfig 所有字段都有默认值"""
    config = EmbeddingConfig()
    assert config.provider == ""
    assert config.api_key == ""
    assert config.base_url == ""
    assert config.model_name == ""
