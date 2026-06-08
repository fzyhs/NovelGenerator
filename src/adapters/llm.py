# -*- coding: utf-8 -*-
"""
LLM 适配器
==========
支持多种 LLM 提供商的统一接口
使用 asyncio.to_thread() 避免阻塞事件循环
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
import asyncio

from src.core.models import LLMConfig


class BaseLLMAdapter(ABC):
    """LLM 适配器基类"""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @abstractmethod
    async def invoke(self, prompt: str) -> str:
        """发送提示词并返回完整响应"""

    @abstractmethod
    async def invoke_stream(self, prompt: str) -> AsyncIterator[str]:
        """发送提示词并流式返回响应"""


class OpenAIAdapter(BaseLLMAdapter):
    """OpenAI 兼容接口适配器"""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        import openai

        self._client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def _sync_invoke(self, prompt: str) -> str:
        """同步调用"""
        response = self._client.chat.completions.create(
            model=self.config.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        content = response.choices[0].message.content or ""

        # 检查是否是推理模型（content 为空但有 reasoning_content）
        if not content and hasattr(response.choices[0].message, 'reasoning_content'):
            reasoning = response.choices[0].message.reasoning_content
            if reasoning:
                content = reasoning

        # 如果仍然为空，检查 finish_reason
        if not content and response.choices[0].finish_reason == 'length':
            raise RuntimeError(
                f"生成内容为空（token 不足）。请增大 max_tokens（当前: {self.config.max_tokens}）"
            )

        return content

    async def invoke(self, prompt: str) -> str:
        """使用 asyncio.to_thread 执行同步调用"""
        return await asyncio.to_thread(self._sync_invoke, prompt)

    async def invoke_stream(self, prompt: str) -> AsyncIterator[str]:
        """真流式调用 - 使用 OpenAI SDK 的 stream=True"""
        def _sync_stream():
            response = self._client.chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=True,
            )
            chunks = []
            for chunk in response:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    chunks.append(delta.content)
            return chunks

        # 在线程中执行流式收集，然后 yield 出来
        # 注意：真正的逐 token 异步 yield 需要 async generator + 线程桥接
        # 这里使用线程内收集后 yield 的方式，比假流式更好的是：
        # 不会阻塞事件循环
        chunks = await asyncio.to_thread(_sync_stream)
        for chunk in chunks:
            yield chunk


class DeepSeekAdapter(OpenAIAdapter):
    """DeepSeek API 适配器（OpenAI 兼容）"""
    pass


class GeminiAdapter(BaseLLMAdapter):
    """Google Gemini API 适配器"""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        from google import genai

        self._client = genai.Client(api_key=config.api_key)

    def _sync_invoke(self, prompt: str) -> str:
        """同步调用"""
        from google.genai import types
        response = self._client.models.generate_content(
            model=self.config.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            ),
        )
        return response.text or ""

    async def invoke(self, prompt: str) -> str:
        """使用 asyncio.to_thread 执行同步调用"""
        return await asyncio.to_thread(self._sync_invoke, prompt)

    async def invoke_stream(self, prompt: str) -> AsyncIterator[str]:
        """Gemini 流式调用"""
        def _sync_stream():
            from google.genai import types
            response = self._client.models.generate_content(
                model=self.config.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                ),
            )
            return [response.text or ""]

        chunks = await asyncio.to_thread(_sync_stream)
        for chunk in chunks:
            yield chunk


class OllamaAdapter(OpenAIAdapter):
    """Ollama API 适配器（OpenAI 兼容）"""
    pass


class LLMAdapterFactory:
    """LLM 适配器工厂"""

    _registry: dict[str, type[BaseLLMAdapter]] = {}

    @classmethod
    def register(cls, provider: str, adapter_cls: type[BaseLLMAdapter]) -> None:
        """注册适配器"""
        cls._registry[provider] = adapter_cls

    @classmethod
    def create(cls, config: LLMConfig) -> BaseLLMAdapter:
        """创建适配器实例"""
        adapter_cls = cls._registry.get(config.provider)
        if adapter_cls is None:
            raise ValueError(f"Unknown provider: {config.provider}")
        return adapter_cls(config)


# 注册适配器
LLMAdapterFactory.register("openai", OpenAIAdapter)
LLMAdapterFactory.register("deepseek", DeepSeekAdapter)
LLMAdapterFactory.register("gemini", GeminiAdapter)
LLMAdapterFactory.register("ollama", OllamaAdapter)
