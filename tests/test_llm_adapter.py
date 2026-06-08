# -*- coding: utf-8 -*-
import pytest

from src.adapters.llm import (
    BaseLLMAdapter,
    DeepSeekAdapter,
    GeminiAdapter,
    LLMAdapterFactory,
    OllamaAdapter,
    OpenAIAdapter,
)
from src.core.models import LLMConfig


def make_config(provider: str = "openai") -> LLMConfig:
    return LLMConfig(
        provider=provider,
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model_name="gpt-4",
    )


def test_factory_register_and_create():
    config = make_config("openai")
    adapter = LLMAdapterFactory.create(config)
    assert isinstance(adapter, OpenAIAdapter)
    assert adapter.config is config


def test_factory_unknown_provider():
    config = make_config(provider="unknown")
    with pytest.raises(ValueError, match="Unknown provider: unknown"):
        LLMAdapterFactory.create(config)


def test_all_providers_registered():
    assert "openai" in LLMAdapterFactory._registry
    assert "deepseek" in LLMAdapterFactory._registry
    assert "gemini" in LLMAdapterFactory._registry
    assert "ollama" in LLMAdapterFactory._registry


def test_deepseek_is_openai_subclass():
    assert issubclass(DeepSeekAdapter, OpenAIAdapter)


def test_ollama_is_openai_subclass():
    assert issubclass(OllamaAdapter, OpenAIAdapter)


def test_adapter_hierarchy():
    assert issubclass(OpenAIAdapter, BaseLLMAdapter)
    assert issubclass(GeminiAdapter, BaseLLMAdapter)
    assert issubclass(DeepSeekAdapter, BaseLLMAdapter)
    assert issubclass(OllamaAdapter, BaseLLMAdapter)


def test_adapter_preserves_url():
    """适配器应该直接使用用户输入的 URL，不做修改"""
    config = LLMConfig(
        provider="openai",
        api_key="sk-test",
        base_url="https://api.deepseek.com/v1",
        model_name="deepseek-chat",
    )
    adapter = OpenAIAdapter(config)
    # 验证 URL 被正确传递（openai 客户端可能会添加尾部斜杠）
    assert "api.deepseek.com/v1" in str(adapter._client.base_url)
